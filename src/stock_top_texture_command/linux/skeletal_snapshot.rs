//! Linux-only external actor/view routes share the portable snapshot evaluator.
#[path = "external_actor_placement.rs"]
mod actor_placement;
#[path = "actor_pose_scope.rs"]
mod actor_pose_scope;
#[path = "external_rig.rs"]
mod external_rig;
#[path = "skeletal_snapshot_profile.rs"]
mod profile;

#[path = "../portable/skeletal_key.rs"]
mod key;

use super::{checked_descriptors, direct_path, has_literal_suffix, usage, LocalLeaf, PinnedInput};
use crate::Result;

pub(super) use key::run;
pub(super) fn run_external(command: &str, args: &[String]) -> Result<String> {
    external_rig::run(command, args)
}

#[cfg(feature = "desktop")]
pub(super) fn run_external_view(args: &[String]) -> Result<String> {
    external_rig::viewer::run(args)
}

#[cfg(all(test, feature = "desktop"))]
mod tests {
    use super::key::run_with;
    use crate::skeletal_snapshot_depth_tests::fixture;
    use std::{
        fs,
        path::PathBuf,
        time::{SystemTime, UNIX_EPOCH},
    };

    #[test]
    fn skeletal_snapshot_publication_checks_source_and_competing_leaf_after_staging() {
        struct Room(PathBuf);
        impl Drop for Room {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let room = Room(std::env::temp_dir().join(format!(
            "rozz-skeletal-publication-{}-{nonce}",
            std::process::id()
        )));
        fs::create_dir(&room.0).unwrap();
        let asset = room.0.join("rig.glb");
        let out = room.0.join("key.scene.json");
        let authored = fixture();
        fs::write(&asset, &authored).unwrap();
        let args = [
            "--asset",
            asset.to_str().unwrap(),
            "--key",
            "1",
            "--out",
            out.to_str().unwrap(),
        ]
        .map(str::to_owned);

        let changed = run_with(&args, || {
            assert_eq!(fs::read_dir(&room.0).unwrap().count(), 1);
            fs::write(&asset, b"other source written after staging").unwrap();
            Ok(())
        })
        .unwrap_err();
        assert_eq!(
            (changed.code, changed.path.as_str()),
            ("input_changed", "--asset")
        );
        assert!(!out.exists());
        assert_eq!(
            fs::read(&asset).unwrap(),
            b"other source written after staging"
        );

        fs::write(&asset, &authored).unwrap();
        let contested = run_with(&args, || {
            assert_eq!(fs::read_dir(&room.0).unwrap().count(), 1);
            fs::write(&out, b"a competing user output").unwrap();
            Ok(())
        })
        .unwrap_err();
        assert_eq!(
            (contested.code, contested.path.as_str()),
            ("output_conflict", "--out")
        );
        assert_eq!(fs::read(&out).unwrap(), b"a competing user output");
        assert_eq!(fs::read(&asset).unwrap(), authored);
        assert_eq!(fs::read_dir(&room.0).unwrap().count(), 2);
    }
}
