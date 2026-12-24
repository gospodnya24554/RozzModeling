//! Exact stock-top sample kernel. Preview owns the actor, revision, actual
//! stable mesh slots, input and player state. The skin pass accepts only keys.
use super::{asset, Animator, StockTopKey, StockTopLoop, Transform, CAP, STOCK_HUMAN_SHAPE};
use crate::{
    scene::{Geometry, Mesh, Object, Vertex},
    stock_garment::{self, Garment, GarmentVertex, StockTopMeshLayout},
};
use glam::Vec3;
use std::fmt;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum HeldStockTopPose {
    Bind,
    Walk40,
    Run45,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum HeldStockTopError {
    Profile,
    Slots,
    Key,
    Pose,
}

impl fmt::Display for HeldStockTopError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str(match self {
            Self::Profile => "The held stock top needs the original unmodified stock human.",
            Self::Slots => "The retained body and stock top meshes no longer match their bind.",
            Self::Key => "The requested key is not on this stock top loop.",
            Self::Pose => "This held stock top pose could not be evaluated.",
        })
    }
}

impl std::error::Error for HeldStockTopError {}

/// One evaluator for a single validated Preview. Creation is deliberately
/// lazy at its owner; handles cannot be reused for another pair of meshes.
pub(crate) struct HeldStockTop {
    animator: Animator,
    garment: Garment<'static>,
    staged_top: Vec<Vertex>,
    initialized: bool,
}

impl HeldStockTop {
    pub(crate) fn supports(actor: &Object) -> bool {
        // This is a geometry profile only. Preview separately proves the
        // descriptor/object ID, document and actual owners of its two slots.
        !actor.id.is_empty()
            && actor.geometry.facial_form().is_none()
            && actor.position == Vec3::ZERO
            && actor.base_color_texture.is_none()
            && actor.normal_texture.is_none()
            && actor.metallic_roughness_texture.is_none()
            && matches!(
                &actor.geometry,
                Geometry::Human {
                    height, build, shoulder_width, age,
                    point_bend: None, joint_pose: None, custom_joint: None, motion:None, ..
                } if [*height, *build, *shoulder_width, *age] == STOCK_HUMAN_SHAPE
            )
    }

    pub(crate) fn new(
        actor: &Object,
        garment: Garment<'static>,
    ) -> Result<Self, HeldStockTopError> {
        if !Self::supports(actor) {
            return Err(HeldStockTopError::Profile);
        }
        // Garment is a borrowed, already authenticated RZV1 handle, not a
        // user-file path or unvalidated public pair of weight/index buffers.
        let animator = Animator::new(actor).map_err(|_| HeldStockTopError::Profile)?;
        if animator.joint_count() != stock_garment::JOINTS
            || animator.mesh.vertices.len() != asset().weights.len()
            || !unmapped(&animator.mesh)
            || animator
                .mesh
                .vertices
                .iter()
                .any(|v| !bounded(v.position) || !unit(v.normal.length_squared()))
        {
            return Err(HeldStockTopError::Profile);
        }

        // First access validates both immutable exact-source grids once.
        StockTopLoop::Walk.grid()?;
        Ok(Self {
            animator,
            garment,
            staged_top: vec![
                Vertex {
                    position: Vec3::ZERO,
                    normal: Vec3::Y,
                };
                stock_garment::VERTICES
            ],
            initialized: false,
        })
    }

    pub(crate) fn memory_bytes(&self) -> usize {
        self.animator.memory_bytes() + self.staged_top.capacity() * size_of::<Vertex>()
    }

    /// These must be the two actual owned, distinct sinks of the same
    /// Preview for the evaluator's whole lifetime. They start at true bind.
    /// Material changes on the same pair are permitted; replaces are not.
    #[cfg(test)]
    pub(crate) fn apply(
        &mut self,
        pose: HeldStockTopPose,
        body: &mut Mesh,
        garment: &mut Mesh,
    ) -> Result<(), HeldStockTopError> {
        self.apply_in_view(pose, body, garment, &StockTopMeshLayout::PLAIN)
    }

    pub(crate) fn apply_in_view(
        &mut self,
        pose: HeldStockTopPose,
        body: &mut Mesh,
        garment: &mut Mesh,
        layout: &StockTopMeshLayout,
    ) -> Result<(), HeldStockTopError> {
        match pose {
            HeldStockTopPose::Bind => {
                self.check_ready_sinks(body, garment, layout)?;
                // Bind is the two untouched input streams, not key zero, a
                // synthesized identity skin, or a recalculated normal.
                let aliases = if layout.is_painted() {
                    for (out, src) in self.staged_top.iter_mut().zip(self.garment.vertices()) {
                        *out = bind_vertex(src);
                    }
                    layout
                        .stage_aliases(&self.staged_top)
                        .map_err(|_| HeldStockTopError::Pose)?
                } else {
                    None
                };
                body.vertices.copy_from_slice(&self.animator.mesh.vertices);
                if let Some(aliases) = aliases {
                    let (canonical, tail) = garment.vertices.split_at_mut(stock_garment::VERTICES);
                    canonical.copy_from_slice(&self.staged_top);
                    tail.copy_from_slice(&aliases);
                } else {
                    for (out, src) in garment.vertices.iter_mut().zip(self.garment.vertices()) {
                        *out = bind_vertex(src);
                    }
                }
                self.initialized = true;
                Ok(())
            }
            HeldStockTopPose::Walk40 => self.apply_loop_key_in_view(
                StockTopLoop::Walk
                    .grid()?
                    .key(40)
                    .ok_or(HeldStockTopError::Key)?,
                body,
                garment,
                layout,
            ),
            HeldStockTopPose::Run45 => self.apply_loop_key_in_view(
                StockTopLoop::Run
                    .grid()?
                    .key(45)
                    .ok_or(HeldStockTopError::Key)?,
                body,
                garment,
                layout,
            ),
        }
    }

    /// The caller owns the exact active actor/Preview/loop and submits this
    /// only for a new key. Keep the same actual mesh sinks across calls.
    #[cfg(test)]
    pub(crate) fn apply_loop_key(
        &mut self,
        key: StockTopKey,
        body: &mut Mesh,
        garment: &mut Mesh,
    ) -> Result<(), HeldStockTopError> {
        self.apply_loop_key_in_view(key, body, garment, &StockTopMeshLayout::PLAIN)
    }

    pub(crate) fn apply_loop_key_in_view(
        &mut self,
        key: StockTopKey,
        body: &mut Mesh,
        garment: &mut Mesh,
        layout: &StockTopMeshLayout,
    ) -> Result<(), HeldStockTopError> {
        let loop_kind = key.loop_kind();
        let seconds = loop_kind.grid()?.seconds_for(key)?;
        self.check_ready_sinks(body, garment, layout)?;
        let (_, world) = self.animator.motion(loop_kind.clip(), seconds);
        self.apply_animated_pose(&world, body, garment, layout)?;
        self.initialized = true;
        Ok(())
    }

    fn check_ready_sinks(
        &self,
        body: &Mesh,
        garment: &Mesh,
        layout: &StockTopMeshLayout,
    ) -> Result<(), HeldStockTopError> {
        if !self.animator.has_bind_topology(body)
            || !unmapped(body)
            || !layout.check_mesh(self.garment, garment)
            || (!self.initialized && !self.same_raw_bind(body, garment, layout))
        {
            return Err(HeldStockTopError::Slots);
        }
        Ok(())
    }

    fn same_raw_bind(&self, body: &Mesh, garment: &Mesh, layout: &StockTopMeshLayout) -> bool {
        let (canonical, tail) = garment.vertices.split_at(stock_garment::VERTICES);
        if !body
            .vertices
            .iter()
            .zip(&self.animator.mesh.vertices)
            .all(|(a, b)| same_vertex(*a, *b))
            || !canonical
                .iter()
                .zip(self.garment.vertices())
                .all(|(a, b)| same_vertex(*a, bind_vertex(b)))
        {
            return false;
        }
        match layout.stage_aliases(canonical) {
            Ok(None) => true,
            Ok(Some(expected)) => tail.iter().zip(expected).all(|(&a, b)| same_vertex(a, b)),
            Err(_) => false,
        }
    }

    // Call only after check_ready_sinks. Tests inject an invalid palette directly
    // to ensure staging fails closed even after a prior successful action.
    fn apply_animated_pose(
        &mut self,
        world: &[Transform; CAP],
        body: &mut Mesh,
        garment: &mut Mesh,
        layout: &StockTopMeshLayout,
    ) -> Result<(), HeldStockTopError> {
        if !world[..stock_garment::JOINTS]
            .iter()
            .all(|j| bounded(j.p) && unit(j.q.length_squared()))
        {
            return Err(HeldStockTopError::Pose);
        }
        let offset = self.animator.skin_offsets(world);
        if !offset[..stock_garment::JOINTS].iter().all(|&v| bounded(v)) {
            return Err(HeldStockTopError::Pose);
        }

        // One native palette; raw authored garment weights with no
        // renormalization, and raw legacy body weights/operation order.
        for (out, src) in self.staged_top.iter_mut().zip(self.garment.vertices()) {
            let mut p = Vec3::ZERO;
            let mut n = Vec3::ZERO;
            let bind_p = Vec3::from_array(src.position);
            let bind_n = Vec3::from_array(src.normal);
            for (&j, &w) in src.joints.iter().zip(&src.weights) {
                if w != 0. {
                    let i = usize::from(j);
                    p += (world[i].q * bind_p + offset[i]) * w;
                    n += (world[i].q * bind_n) * w;
                }
            }
            if !bounded(p) {
                return Err(HeldStockTopError::Pose);
            }
            *out = Vertex {
                position: p,
                normal: n.try_normalize().ok_or(HeldStockTopError::Pose)?,
            };
        }
        if !valid_top_winding(self.garment, &self.staged_top) {
            return Err(HeldStockTopError::Pose);
        }

        // No second skin pass or mutable live alias while validating. Check
        // and copy exactly the source P/N bits from the single canonical pose.
        let aliases = layout
            .stage_aliases(&self.staged_top)
            .map_err(|_| HeldStockTopError::Pose)?;

        // Commit only after all fallible stages. The body is the fixed,
        // bounded canonical bind and the pose uses checked rigid transforms.
        // Neither indices nor materials nor viewport state are writable here.
        self.animator
            .skin_from_palette::<false>(world, &offset, &mut body.vertices, &[]);
        let (canonical, tail) = garment.vertices.split_at_mut(stock_garment::VERTICES);
        canonical.copy_from_slice(&self.staged_top);
        if let Some(aliases) = aliases {
            tail.copy_from_slice(&aliases);
        }
        Ok(())
    }
}

fn bind_vertex(v: GarmentVertex) -> Vertex {
    Vertex {
        position: Vec3::from_array(v.position),
        normal: Vec3::from_array(v.normal),
    }
}

fn same_vertex(a: Vertex, b: Vertex) -> bool {
    a.position.to_array().map(f32::to_bits) == b.position.to_array().map(f32::to_bits)
        && a.normal.to_array().map(f32::to_bits) == b.normal.to_array().map(f32::to_bits)
}

fn unmapped(mesh: &Mesh) -> bool {
    mesh.uv.is_empty()
        && mesh.paint.is_none()
        && mesh.normal_paint.is_none()
        && mesh.metallic_roughness.is_none()
}

fn unit(n2: f32) -> bool {
    n2.is_finite() && (n2 - 1.).abs() <= 2e-4
}

fn bounded(v: Vec3) -> bool {
    // Exact 1.76m stock human at the origin. Far below the f32 overflow
    // boundary even after the legacy four weighted terms are accumulated.
    v.is_finite() && v.abs().max_element() <= 4.
}

fn valid_top_winding(garment: Garment<'_>, vertices: &[Vertex]) -> bool {
    garment.triangles().all(|face| {
        let [a, b, c] = face.map(|i| vertices[usize::from(i)]);
        let an = (b.position - a.position)
            .as_dvec3()
            .cross((c.position - a.position).as_dvec3());
        let normal = (a.normal + b.normal + c.normal).as_dvec3();
        an.is_finite() && an.length_squared() > 1e-14 && an.dot(normal) > 0.
    })
}

#[cfg(test)]
#[path = "rig_held_stock_top_tests.rs"]
mod tests;
