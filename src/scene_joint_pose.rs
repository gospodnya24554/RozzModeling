//! One authored sample of an existing canonical joint, not a new skeleton.
use super::{error, Checked};
use crate::rig::Clip;
use glam::Vec3;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SavedJointPose {
    pub(crate) joint: String,
    pub(crate) axis: Vec3,
    pub(crate) angle_deg: f32,
    pub(crate) base_clip: Clip,
    pub(crate) base_seconds: f32,
}

impl SavedJointPose {
    pub(crate) fn validate(&self, path: &str) -> Checked<()> {
        let invalid = |field: &str, why: &str| {
            error("invalid_joint_rotation", &format!("{path}.{field}"), why)
        };
        if !(1..=64).contains(&self.joint.len()) {
            return Err(invalid(
                "joint",
                "expected an exact joint name in 1..=64 UTF-8 bytes",
            ));
        }
        if !self.axis.is_finite() || (self.axis.length_squared() - 1.).abs() > 1e-4 {
            return Err(invalid("axis", "expected a finite unit vector"));
        }
        if !(-15.0..=15.0).contains(&self.angle_deg) {
            return Err(invalid("angle_deg", "expected finite degrees in -15..=15"));
        }
        if !(0.0..self.base_clip.duration()).contains(&self.base_seconds) {
            return Err(error(
                "invalid_joint_pose_time",
                &format!("{path}.base_seconds"),
                "expected a finite sample from zero up to but not including the base clip duration",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::SavedJointPose;
    use crate::{
        rig::{Animator, Clip},
        scene::Scene,
    };
    use glam::Vec3;
    use serde_json::{json, Value};

    const ID: &str = "adult_manikin";

    fn fixture() -> Scene {
        Scene::parse(include_str!("../examples/human.scene.json")).unwrap()
    }

    fn pose() -> Value {
        json!({
            "joint":"lowerarm01.R", "axis":[0,0,1], "angle_deg":15,
            "base_clip":"wave", "base_seconds":0.48749998211860657
        })
    }

    fn batch(pose: Value) -> String {
        json!({"version":1,"commands":[{"op":"set_joint_pose","id":ID,"pose":pose}]}).to_string()
    }

    #[test]
    fn authored_pose_survives_real_reopen_without_moving_the_bind_surface() {
        let mut scene = fixture();
        let clean = serde_json::to_string(&scene).unwrap();
        let original = scene.generate().unwrap();
        scene.apply_json(&batch(pose())).unwrap();
        let mut reopened = Scene::parse(&serde_json::to_string(&scene).unwrap()).unwrap();
        assert_eq!(scene, reopened);
        let actor = reopened.saved_pose_owner().unwrap();
        let authored = actor.geometry.joint_pose().unwrap();
        let snapshot = Animator::new(actor)
            .unwrap()
            .evaluate_saved_pose(actor)
            .unwrap();
        assert_eq!(authored.joint, "lowerarm01.R");
        assert_eq!(authored.angle_deg, 15.);
        let bind = reopened.generate().unwrap();
        assert_eq!(bind.meshes, original.meshes);
        assert_eq!(snapshot.mesh.indices, bind.meshes[0].indices);
        assert_ne!(snapshot.mesh.vertices, bind.meshes[0].vertices);
        reopened
            .apply_json(
                &json!({"version":1,"commands":[{"op":"clear_joint_pose","id":ID}]}).to_string(),
            )
            .unwrap();
        assert_eq!(serde_json::to_string(&reopened).unwrap(), clean);
    }

    #[test]
    fn invalid_pose_does_not_install_a_partially_applied_command_batch() {
        let mut scene = fixture();
        let clean = scene.clone();
        for (field, value, code) in [
            ("joint", json!("tongue03"), "joint_without_skin"),
            ("axis", json!([1, 0, 1]), "invalid_joint_rotation"),
            ("base_seconds", json!(2.6), "invalid_joint_pose_time"),
        ] {
            let mut invalid = pose();
            invalid[field] = value;
            let command = json!({"version":1,"commands":[
                {"op":"modify_object","id":ID,"position":[1.25,0.375,-0.625]},
                {"op":"set_joint_pose","id":ID,"pose":invalid}
            ]});
            let err = scene.apply_json(&command.to_string()).unwrap_err();
            assert_eq!(err.code, code);
            assert!(err
                .path
                .starts_with("commands[1].objects[0].geometry.joint_pose."));
            assert_eq!(scene, clean);
        }
    }

    #[test]
    fn finite_signed_bounds_and_canonical_time_window_are_explicit() {
        let mut authored = SavedJointPose {
            joint: "lowerarm01.R".into(),
            axis: Vec3::Z,
            angle_deg: -15.,
            base_clip: Clip::Wave,
            base_seconds: 0.,
        };
        authored.validate("joint_pose").unwrap();
        authored.angle_deg = 15.;
        authored.validate("joint_pose").unwrap();
        authored.angle_deg = -15.01;
        assert_eq!(
            authored.validate("joint_pose").unwrap_err().code,
            "invalid_joint_rotation"
        );
        authored.angle_deg = f32::NAN;
        assert_eq!(
            authored.validate("joint_pose").unwrap_err().code,
            "invalid_joint_rotation"
        );
        authored.angle_deg = 0.;
        authored.base_seconds = f32::INFINITY;
        assert_eq!(
            authored.validate("joint_pose").unwrap_err().code,
            "invalid_joint_pose_time"
        );
        authored.base_seconds = authored.base_clip.duration();
        assert_eq!(
            authored.validate("joint_pose").unwrap_err().code,
            "invalid_joint_pose_time"
        );
    }
}
