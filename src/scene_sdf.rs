//! Declarative Signed Distance Field (SDF) geometry bridge to
//! `rozz_modeling::sdf_mesh`, enabling smooth organic booleans from JSON,
//! `.rozz` scripts, MCP, CPU raster/trace, GPU Vulkan, and GLB export.
use crate::scene::{error, Checked, Mesh, Placement, Vertex};
use glam::Vec3;
use rozz_modeling::{sdf_mesh, SdfOp, SdfPrimitive, SdfStep};
use serde::{Deserialize, Serialize};

pub const MAX_SDF_STEPS: usize = 16;

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(tag = "shape", rename_all = "snake_case", deny_unknown_fields)]
pub enum SdfShape {
    Sphere {
        center: Vec3,
        radius: f32,
    },
    RoundedBox {
        center: Vec3,
        half_extents: Vec3,
        radius: f32,
    },
    Cylinder {
        center: Vec3,
        radius: f32,
        half_height: f32,
    },
    Torus {
        center: Vec3,
        major_radius: f32,
        minor_radius: f32,
    },
    Capsule {
        a: Vec3,
        b: Vec3,
        radius: f32,
    },
}

impl SdfShape {
    fn to_kernel(&self) -> SdfPrimitive {
        match *self {
            Self::Sphere { center, radius } => SdfPrimitive::Sphere { center, radius },
            Self::RoundedBox {
                center,
                half_extents,
                radius,
            } => SdfPrimitive::RoundedBox {
                center,
                half_extents,
                radius,
            },
            Self::Cylinder {
                center,
                radius,
                half_height,
            } => SdfPrimitive::Cylinder {
                center,
                radius,
                half_height,
            },
            Self::Torus {
                center,
                major_radius,
                minor_radius,
            } => SdfPrimitive::Torus {
                center,
                major_radius,
                minor_radius,
            },
            Self::Capsule { a, b, radius } => SdfPrimitive::Capsule { a, b, radius },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SdfOpKind {
    Union,
    Subtract,
    Intersect,
    SmoothUnion,
    SmoothSubtract,
    SmoothIntersect,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SdfStepSpec {
    pub op: SdfOpKind,
    #[serde(default)]
    pub k: f32,
    pub shape: SdfShape,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SdfSpec {
    pub base: SdfShape,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub operations: Vec<SdfStepSpec>,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    pub resolution: u32,
}

impl SdfSpec {
    pub(crate) fn retained_bytes(&self) -> usize {
        self.operations.capacity() * std::mem::size_of::<SdfStepSpec>()
    }

    pub(crate) fn budget(&self, path: &str) -> Checked<(usize, usize)> {
        if !(8..=64).contains(&self.resolution) {
            return Err(error(
                "invalid_sdf",
                &format!("{path}.resolution"),
                "SDF resolution must be in 8..=64",
            ));
        }
        if self.operations.len() > MAX_SDF_STEPS {
            return Err(error(
                "budget_exceeded",
                &format!("{path}.operations"),
                "SDF accepts at most 16 boolean operations",
            ));
        }
        if !self.bounds_min.is_finite()
            || !self.bounds_max.is_finite()
            || (self.bounds_max - self.bounds_min).min_element() <= 1e-4
        {
            return Err(error(
                "invalid_sdf",
                &format!("{path}.bounds"),
                "SDF bounds must be finite with positive extent",
            ));
        }
        // Conservative upper bound for a surface crossing an N^3 grid.
        let n = self.resolution as usize;
        let max_verts = (6 * n * n).min(65_536);
        let max_tris = (12 * n * n).min(131_072);
        Ok((max_verts, max_tris))
    }

    pub(crate) fn generate(&self, placement: &Placement, path: &str) -> Checked<Mesh> {
        let steps: Vec<SdfStep> = self
            .operations
            .iter()
            .map(|s| SdfStep {
                op: match s.op {
                    SdfOpKind::Union => SdfOp::Union,
                    SdfOpKind::Subtract => SdfOp::Subtract,
                    SdfOpKind::Intersect => SdfOp::Intersect,
                    SdfOpKind::SmoothUnion => SdfOp::SmoothUnion { k: s.k },
                    SdfOpKind::SmoothSubtract => SdfOp::SmoothSubtract { k: s.k },
                    SdfOpKind::SmoothIntersect => SdfOp::SmoothIntersect { k: s.k },
                },
                shape: s.shape.to_kernel(),
            })
            .collect();
        let built = sdf_mesh(
            self.base.to_kernel(),
            &steps,
            self.bounds_min,
            self.bounds_max,
            self.resolution,
        )
        .map_err(|e| error(e.code, &format!("{path}.{}", e.path), e.message))?;
        let vertices = built
            .positions
            .into_iter()
            .zip(built.normals)
            .map(|(p, n)| Vertex {
                position: p + placement.position,
                normal: n,
            })
            .collect();
        Ok(Mesh {
            material: placement.material,
            double_sided: false,
            vertex_rgb: None,
            paint: None,
            normal_paint: None,
            metallic_roughness: None,
            uv: Vec::new(),
            vertices,
            indices: built.indices,
        })
    }
}
