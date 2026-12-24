//! A compact-support deformation in a direct human's bind/object-local metres.
use super::{coords, error, range, Checked, Vertex};
use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BendSpace {
    ObjectLocalM,
}
#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BendFalloff {
    QuarticSphere,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PointBend {
    pub id: String,
    pub space: BendSpace,
    pub anchor_m: Vec3,
    pub axis: Vec3,
    pub radius_m: f32,
    pub angle_deg: f32,
    pub falloff: BendFalloff,
}

impl PointBend {
    pub(crate) const ANGLE_RANGE_DEG: (f32, f32) = (-180., 180.);

    #[cfg(feature = "desktop")]
    pub(crate) fn initial_static(
        anchor_m: Vec3,
        axis: Vec3,
        radius_m: f32,
        angle_deg: f32,
    ) -> Self {
        Self {
            // One controller per owner, not a global ID or a shape preset.
            id: "bend".to_owned(),
            space: BendSpace::ObjectLocalM,
            anchor_m,
            axis,
            radius_m,
            angle_deg,
            falloff: BendFalloff::QuarticSphere,
        }
    }

    pub(super) fn validate(&self, path: &str) -> Checked<()> {
        if self.id.is_empty()
            || self.id.len() > 64
            || !self
                .id
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.' | b'-'))
        {
            return Err(error(
                "invalid_point_bend",
                &format!("{path}.id"),
                "controller ID must be 1..=64 ASCII letters, digits, _, . or -",
            ));
        }
        coords(self.anchor_m, &format!("{path}.anchor_m"))?;
        let len = self.axis.length_squared();
        if !len.is_finite() || (len - 1.).abs() > 0.0001 {
            return Err(error(
                "invalid_point_bend",
                &format!("{path}.axis"),
                "expected a finite unit axis",
            ));
        }
        range(self.radius_m, 0.001, 2.35, &format!("{path}.radius_m"))?;
        let (min_angle, max_angle) = Self::ANGLE_RANGE_DEG;
        range(
            self.angle_deg,
            min_angle,
            max_angle,
            &format!("{path}.angle_deg"),
        )?;
        Ok(())
    }

    pub(crate) fn kernel(&self) -> Option<BendKernel> {
        (self.angle_deg != 0.).then(|| BendKernel {
            anchor: self.anchor_m,
            axis: self.axis.normalize(),
            r2: self.radius_m * self.radius_m,
            theta: self.angle_deg.to_radians(),
        })
    }
}

pub(crate) struct BendKernel {
    anchor: Vec3,
    axis: Vec3,
    r2: f32,
    theta: f32,
}
impl BendKernel {
    pub(crate) fn apply(&self, local: Vec3, origin: Vec3, vertex: &mut Vertex) {
        let d = local - self.anchor;
        let d2 = d.length_squared();
        if d2 >= self.r2 {
            return;
        } // exact pass-through: do not even renormalize the normal
        let t = 1. - d2 / self.r2;
        let rotation = Quat::from_axis_angle(self.axis, self.theta * t * t);
        let grad = (-4. * self.theta * t / self.r2) * d;
        // J = R (I + (axis × d) gradᵀ). grad is radial, so grad·(axis × d) = 0.
        // Thus inverse-transpose normals need only this rank-one correction.
        let normal = vertex.normal;
        vertex.normal =
            (rotation * (normal - grad * self.axis.cross(d).dot(normal))).normalize_or(normal);
        vertex.position = self.anchor + rotation * d + origin;
    }
}
