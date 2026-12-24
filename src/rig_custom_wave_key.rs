//! One bounded native Wave sample with an explicit weighted leaf. Not a clip writer.
use super::{
    super::{animation_times, asset, Animator, Clip, Transform, CAP},
    error, CustomSkin,
};
use crate::scene::{Generated, Mesh, Object, Scene, SceneError, Vertex};
use glam::Vec3;
use serde::Serialize;

const FPS: u32 = 30;
const ARG: &str = "--custom-wave-key";

#[derive(Serialize)]
pub(crate) struct WaveKeyPreview {
    scope: &'static str,
    key: u32,
    fps: u32,
    #[serde(rename = "time_s")]
    seconds: f32,
}

impl WaveKeyPreview {
    pub(crate) fn last_index() -> u32 {
        // The stock sampler appends a duplicate loop endpoint; do not offer it as
        // a separate authoring sample.
        Clip::Wave.key_count(FPS) - 2
    }

    fn select(key: u32) -> Result<Self, SceneError> {
        if key > Self::last_index() {
            return Err(error(
                "usage",
                ARG,
                "expected a non-closing stock Wave key from 0 through 77",
            ));
        }
        let times = animation_times(Clip::Wave, FPS).map_err(|_| {
            error(
                "custom_wave_preview_scope",
                ARG,
                "stock Wave sampler unavailable",
            )
        })?;
        Ok(Self {
            scope: "cpu_single_wave_key",
            key,
            fps: FPS,
            seconds: times[key as usize],
        })
    }
}

impl CustomSkin<'_> {
    pub(crate) fn preview_wave_key(
        &self,
        scene: &Scene,
        actor: &Object,
        key: u32,
    ) -> Result<(Generated, WaveKeyPreview), SceneError> {
        let sample = WaveKeyPreview::select(key)?;
        if !self.joint.is_stock_weighted_leaf()
            || scene
                .custom_joint_owner()
                .is_none_or(|owner| !std::ptr::eq(owner, actor))
            || actor
                .geometry
                .custom_joint()
                .is_none_or(|joint| !std::ptr::eq(joint, self.joint))
        {
            return Err(error(
                "custom_wave_preview_scope",
                ARG,
                "select the exact persisted stock_weighted_leaf_v1 joint on this actor",
            ));
        }
        scene.require_no_saved_joint_pose()?;
        scene.validate_custom_pose_preview_profile(&actor.id)?;
        // The evaluator, raw skin pass and append-actor draw order are the
        // ones used by ordinary Wave. No duplicate stock sampler.
        let anim = Animator::new(actor)?;
        let mut mesh = anim.mesh.clone();
        let (_, joints) = anim.motion(Clip::Wave, sample.seconds);
        anim.skin_from_world::<false>(&joints, &mut mesh.vertices, &[]);
        if self.joint.angle_deg != 0. {
            self.overlay_at_wave_key(&anim, &joints, &mut mesh)?;
        }

        let mut world = scene.generate_excluding(&[actor.id.as_str()])?;
        world.meshes.push(mesh);
        Ok((world, sample))
    }

    pub(super) fn overlay_at_wave_key(
        &self,
        anim: &Animator,
        joints: &[Transform; CAP],
        mesh: &mut Mesh,
    ) -> Result<(), SceneError> {
        let rotation = self.rotation();
        let parent = joints[self.parent].q;
        let mut staged = Vec::with_capacity(self.splits.len());
        for split in &self.splits {
            let index = usize::from(split.vertex);
            let bind = &anim.mesh.vertices[index];
            let d = bind.position - self.pivot;
            // Match native f32 raw stock skinning, not the normalized GLB
            // weight convention. The rest of the donor row is unchanged.
            let take = split.fractions().1;
            let position = mesh.vertices[index].position + (parent * (rotation * d - d)) * take;
            let row = asset().weights[index];
            let mut normal_sum = Vec3::ZERO;
            for (joint, weight) in row.ids.into_iter().zip(row.weights) {
                if weight != 0. {
                    normal_sum += (joints[usize::from(joint)].q * bind.normal) * weight;
                }
            }
            // The old normal is a blend of *all* influences. Correct its
            // unnormalized sum, rather than rotating the normalized result.
            let new_sum = normal_sum + (parent * (rotation * bind.normal - bind.normal)) * take;
            let bad_vertex = || {
                error(
                    "custom_wave_preview_geometry",
                    &format!("custom_joint.vertices[{index}]"),
                    "the composed Wave position or normal is invalid",
                )
            };
            let normal = new_sum.try_normalize().ok_or_else(bad_vertex)?;
            if !position.is_finite() || !normal.is_finite() {
                return Err(bad_vertex());
            }
            staged.push((split.vertex, Vertex { position, normal }));
        }
        check_wave_faces(mesh, &staged)?;
        for (i, value) in staged {
            mesh.vertices[usize::from(i)] = value;
        }
        Ok(())
    }
}

fn check_wave_faces(mesh: &Mesh, staged: &[(u16, Vertex)]) -> Result<(), SceneError> {
    for (i, face) in mesh.indices.as_chunks::<3>().0.iter().enumerate() {
        let replacement = face.map(|v| staged.binary_search_by_key(&v, |x| u32::from(x.0)).ok());
        if replacement.iter().all(Option::is_none) {
            continue;
        }
        let reference = face.map(|v| mesh.vertices[v as usize].position.as_dvec3());
        let posed = std::array::from_fn(|j| {
            replacement[j].map_or(reference[j], |k| staged[k].1.position.as_dvec3())
        });
        let face_normal = |[a, b, c]: [glam::DVec3; 3]| (b - a).cross(c - a);
        let n = face_normal(reference);
        let p = face_normal(posed);
        let area = n.length_squared();
        if !n.is_finite()
            || !p.is_finite()
            || area <= 0.
            || p.length_squared() < area * 0.0001
            || n.dot(p) <= 0.
        {
            return Err(error(
                "custom_wave_preview_geometry",
                &format!("custom_joint.triangles[{i}]"),
                "the sampled Wave offset folds or collapses an affected face",
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "rig_custom_wave_key_tests.rs"]
mod tests;
