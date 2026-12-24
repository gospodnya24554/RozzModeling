//! Existing-joint FK: one transient CPU sample or one explicit authored hold.
use super::{asset, Animator, Clip, Transform, CAP, NONE};
use crate::scene::{Generated, Mesh, Object, Scene, SceneError};
use glam::{Quat, Vec3};
use serde::Serialize;

#[derive(Clone, Copy)]
pub(crate) struct ManualPose<'a> {
    name: &'a str,
    axis: Vec3,
    degrees: f32,
}

fn error(code: &'static str, path: impl Into<String>, message: &'static str) -> SceneError {
    SceneError {
        code,
        path: path.into(),
        message: message.into(),
    }
}

impl<'a> ManualPose<'a> {
    pub(crate) fn parse(name: &'a str, axis: &str, angle: &str) -> Result<Self, SceneError> {
        if !(1..=64).contains(&name.len()) {
            return Err(error(
                "invalid_joint_rotation",
                "--pose-joint",
                "expected an exact joint name in 1..=64 UTF-8 bytes",
            ));
        }
        let invalid_axis = || {
            error(
                "invalid_joint_rotation",
                "--pose-axis",
                "expected a finite unit vector X,Y,Z",
            )
        };
        let mut parts = axis.split(',');
        let mut xyz = [0.0_f32; 3];
        for value in &mut xyz {
            *value = parts
                .next()
                .and_then(|n| n.trim().parse::<f32>().ok())
                .ok_or_else(invalid_axis)?;
        }
        let axis = Vec3::from_array(xyz);
        if parts.next().is_some() || !axis.is_finite() || (axis.length_squared() - 1.).abs() > 1e-4
        {
            return Err(invalid_axis());
        }
        let degrees = angle
            .parse::<f32>()
            .ok()
            .filter(|a| (-15.0..=15.0).contains(a))
            .ok_or_else(|| {
                error(
                    "invalid_joint_rotation",
                    "--pose-angle-deg",
                    "expected finite degrees in -15..=15",
                )
            })?;
        Ok(Self {
            name,
            axis: axis.normalize(),
            degrees,
        })
    }
}

#[derive(Serialize)]
pub(crate) struct JointPoseReport<'a> {
    actor: &'a str,
    joint: &'static str,
    joint_index: usize,
    clip: &'static str,
    time_seconds: f32,
    axis: Vec3,
    angle_deg: f32,
    composition: &'static str,
    direct_weighted_vertices: usize,
    subtree_weighted_vertices: usize,
    fold_check_applied: bool,
    saved: bool,
    geometry_export_supported: bool,
}

pub(crate) struct PreparedPose<'a> {
    pub(super) local: [Transform; CAP],
    pub(crate) mesh: Mesh,
    pub(crate) report: JointPoseReport<'a>,
}

pub(crate) fn saved_pose_world<'a>(
    scene: &Scene,
    actor: &'a Object,
) -> Result<(Generated, JointPoseReport<'a>), SceneError> {
    let prepared = Animator::new(actor)?.evaluate_saved_pose(actor)?;
    let mut world = scene.generate_excluding(&[actor.id.as_str()])?;
    world.meshes.push(prepared.mesh);
    Ok((world, prepared.report))
}

impl Animator {
    pub(crate) fn mesh_at_manual_pose<'a>(
        &self,
        actor: &'a str,
        clip: Clip,
        seconds: f32,
        pose: ManualPose<'_>,
    ) -> Result<(Mesh, JointPoseReport<'a>), SceneError> {
        let prepared = self.evaluate_joint_sample(actor, clip, seconds, pose, false)?;
        Ok((prepared.mesh, prepared.report))
    }

    pub(crate) fn evaluate_saved_pose<'a>(
        &self,
        actor: &'a Object,
    ) -> Result<PreparedPose<'a>, SceneError> {
        let pose = actor.geometry.joint_pose().ok_or_else(|| {
            error(
                "unknown_joint_pose",
                &actor.id,
                "the selected actor has no saved joint pose",
            )
        })?;
        if self.has_point_bend {
            return Err(error(
                "joint_pose_conflict",
                "joint_pose",
                "the selected actor also owns a point bend",
            ));
        }
        pose.validate("joint_pose")?;
        let manual = ManualPose {
            name: &pose.joint,
            axis: pose.axis.normalize(),
            degrees: pose.angle_deg,
        };
        self.evaluate_joint_sample(&actor.id, pose.base_clip, pose.base_seconds, manual, true)
    }

    fn evaluate_joint_sample<'a>(
        &self,
        actor: &'a str,
        clip: Clip,
        seconds: f32,
        pose: ManualPose<'_>,
        saved: bool,
    ) -> Result<PreparedPose<'a>, SceneError> {
        // A legacy manual FK hold has no authored time grid or follower palette.
        // Never reinterpret a separate track as an ordinary stock bind.
        if self.layer.is_some() {
            return Err(super::manual_layer_conflict());
        }
        let rig = asset();
        let name_path = if saved {
            "joint_pose.joint"
        } else {
            "--pose-joint"
        };
        let joint = rig
            .bones
            .iter()
            .position(|b| b.name == pose.name)
            .ok_or_else(|| {
                error(
                    "unknown_joint",
                    name_path,
                    "no such canonical joint; see inspect-rig for exact names",
                )
            })?;
        let mut subtree = [false; CAP];
        for (i, bone) in rig.bones.iter().enumerate() {
            subtree[i] = i == joint || (bone.parent != NONE && subtree[usize::from(bone.parent)]);
        }
        let mut direct_count = 0;
        let mut subtree_count = 0;
        let affected = rig
            .weights
            .iter()
            .map(|skin| {
                let mut direct = false;
                let mut moves = false;
                for (&id, &w) in skin.ids.iter().zip(&skin.weights) {
                    if w > 0. {
                        direct |= usize::from(id) == joint;
                        moves |= subtree[usize::from(id)];
                    }
                }
                direct_count += usize::from(direct);
                subtree_count += usize::from(moves);
                moves
            })
            .collect::<Vec<_>>();
        if subtree_count == 0 {
            return Err(error(
                "joint_without_skin",
                name_path,
                "no vertex has a positive weight on this joint or its descendants",
            ));
        }
        let report = JointPoseReport {
            actor,
            joint: rig.bones[joint].name,
            joint_index: joint,
            clip: clip.name(),
            time_seconds: seconds,
            axis: pose.axis,
            angle_deg: pose.degrees,
            composition: "post_clip_joint_local",
            direct_weighted_vertices: direct_count,
            subtree_weighted_vertices: subtree_count,
            fold_check_applied: pose.degrees != 0.,
            saved,
            geometry_export_supported: saved,
        };

        let (mut local, mut world) = self.motion(clip, seconds);
        let mut result = self.mesh.clone();
        self.skin_from_world::<false>(&world, &mut result.vertices, &[]);
        if pose.degrees == 0. {
            return Ok(PreparedPose {
                local,
                mesh: result,
                report,
            });
        }
        let before = result
            .vertices
            .iter()
            .map(|v| v.position)
            .collect::<Vec<_>>();
        let delta = Quat::from_axis_angle(pose.axis, pose.degrees.to_radians());
        local[joint].q = (local[joint].q * delta).normalize();
        for (i, bone) in rig.bones.iter().enumerate() {
            if !subtree[i] {
                continue;
            }
            let t = local[i];
            if bone.parent == NONE {
                world[i].q = t.q;
            } else {
                let parent = world[usize::from(bone.parent)];
                world[i] = Transform {
                    // A rotation leaves the selected pivot exactly in place.
                    p: if i == joint {
                        world[i].p
                    } else {
                        parent.p + parent.q * t.p
                    },
                    q: (parent.q * t.q).normalize(),
                };
            }
        }
        self.skin_from_world::<true>(&world, &mut result.vertices, &affected);
        check_triangles(&result, &before, &affected).map_err(|mut e| {
            if saved {
                e.path = format!("joint_pose.{}", e.path);
            }
            e
        })?;
        Ok(PreparedPose {
            local,
            mesh: result,
            report,
        })
    }
}

fn check_triangles(result: &Mesh, before: &[Vec3], affected: &[bool]) -> Result<(), SceneError> {
    for (i, &triangle) in result.indices.as_chunks::<3>().0.iter().enumerate() {
        let ids = triangle.map(|v| v as usize);
        if !ids.iter().any(|&v| affected[v]) {
            continue;
        }
        let [a, b, c] = ids.map(|v| before[v].as_dvec3());
        let [p, q, r] = ids.map(|v| result.vertices[v].position.as_dvec3());
        let baseline = (b - a).cross(c - a);
        let changed = (q - p).cross(r - p);
        let area = baseline.length_squared();
        // Compare against the same sampled clip, not the bind mesh. This
        // rejects obvious local folds and collapse, not general intersections.
        if !baseline.is_finite()
            || !changed.is_finite()
            || area <= 0.
            || changed.length_squared() < area * 0.0001
            || baseline.dot(changed) <= 0.
        {
            return Err(error("joint_pose_geometry",format!("triangles[{i}]"),
                "manual rotation folds or collapses an affected triangle relative to the sampled clip"));
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "rig_manual_tests.rs"]
mod tests;
