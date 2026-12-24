//! Explicit standard Wave plus one immutable saved leaf. No replacement clip path.
use super::{
    super::{animation_times, append_glb_sample, Animator, Clip, Transform, CAP},
    error, CustomSkin,
};
use crate::{
    glb_anim::{self, Joint, SkeletonExport, SkinVertex},
    scene::{Mesh, Object, Scene, SceneError},
};
use std::io;

const ARG: &str = "--custom-wave-export";
const FPS: u32 = 30;
const KEYS: usize = 79;
const NAME: &str = "WaveWithCustomLeaf";
// Sum of the largest 128 vertex incidences in this pinned topology.
const MAX_INCIDENT: usize = 1016;

pub(crate) struct PreparedWaveLeaf {
    animator: Animator,
    skin: Vec<SkinVertex>,
    joints: Vec<Joint>,
    times: Vec<f32>,
}

impl PreparedWaveLeaf {
    pub(crate) fn clip_name(&self) -> &'static str {
        NAME
    }

    pub(crate) fn fps(&self) -> u32 {
        FPS
    }

    pub(crate) fn key_count(&self) -> usize {
        self.times.len()
    }

    pub(crate) fn write(&self, out: impl io::Write) -> io::Result<()> {
        glb_anim::write_glb(
            &SkeletonExport {
                mesh: &self.animator.mesh,
                origin: self.animator.origin,
                skin: &self.skin,
                joints: &self.joints,
                times: &self.times,
                clip_name: NAME,
            },
            out,
        )
    }
}

impl CustomSkin<'_> {
    pub(crate) fn prepare_wave_export(
        &self,
        scene: &Scene,
        actor: &Object,
    ) -> Result<PreparedWaveLeaf, SceneError> {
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
                "custom_wave_export_scope",
                ARG,
                "select the exact persisted stock_weighted_leaf_v1 joint on this actor",
            ));
        }
        scene.require_no_saved_joint_pose()?;
        let animator = Animator::new(actor)?;
        let times = animation_times(Clip::Wave, FPS).map_err(|_| {
            error(
                "custom_wave_export_scope",
                ARG,
                "stock Wave sampler unavailable",
            )
        })?;
        if times.len() != KEYS {
            return Err(error(
                "custom_wave_export_scope",
                ARG,
                "this export requires the pinned 79-key stock Wave grid",
            ));
        }

        let mut joints = animator.glb_bind_joints(times.len());
        let mut preview_work = if self.joint.angle_deg == 0. {
            // At zero the exact donor sum makes the new skin equivalent to
            // stock, so there is no extra deformation to preflight.
            None
        } else {
            let affected = self.wave_face_neighborhood(&animator.mesh)?;
            Some((animator.mesh.clone(), affected))
        };
        for (i, &seconds) in times.iter().enumerate() {
            let (local, w) = animator.motion(Clip::Wave, seconds);
            if let Some((mesh, affected)) = &mut preview_work {
                // Reuse one mesh. Every face touched by a split has its
                // full Wave-posed neighborhood, refreshed even at the
                // duplicate closing key. No frame renderer or morph data.
                animator.skin_from_world::<true>(&w, &mut mesh.vertices, affected);
                self.validate_wave_export_sample(i, &animator, &w, mesh)?;
            }
            append_glb_sample(&mut joints, &local);
        }
        joints.push(self.saved_leaf_glb_joint(&animator, times.len()));
        let skin = self.split_glb_skin();
        Ok(PreparedWaveLeaf {
            animator,
            skin,
            joints,
            times,
        })
    }

    fn validate_wave_export_sample(
        &self,
        i: usize,
        animator: &Animator,
        world: &[Transform; CAP],
        mesh: &mut Mesh,
    ) -> Result<(), SceneError> {
        self.overlay_at_wave_key(animator, world, mesh)
            .map_err(|e| SceneError {
                code: "custom_wave_export_geometry",
                path: format!("keys[{i}].{}", e.path),
                message: e.message,
            })
    }

    fn wave_face_neighborhood(&self, mesh: &Mesh) -> Result<Vec<bool>, SceneError> {
        let mut affected = vec![false; mesh.vertices.len()];
        let mut faces = 0;
        for face in mesh.indices.as_chunks::<3>().0 {
            if face.iter().any(|&index| {
                self.splits
                    .binary_search_by_key(&index, |s| u32::from(s.vertex))
                    .is_ok()
            }) {
                faces += 1;
                if faces > MAX_INCIDENT {
                    return Err(error(
                        "custom_wave_export_geometry",
                        "custom_joint",
                        "support exceeds the incident-face budget of this canonical topology",
                    ));
                }
                for &index in face {
                    affected[index as usize] = true;
                }
            }
        }
        Ok(affected)
    }
}

#[cfg(test)]
#[path = "rig_custom_wave_export_tests.rs"]
mod tests;
