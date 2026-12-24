//! Linux dispatch for the common portable rig and separate Linux workflows.
#[path = "external_actor_project.rs"]
mod actor;
#[path = "../rig_clip_options.rs"]
mod clip_options;
#[path = "external_person_place.rs"]
mod person_place;
use clip_options::{clip_arity, clip_value, report_wide};
#[path = "../portable_external_rig.rs"]
mod portable;
use portable::{embedded_glb, require_persisted_mode};
#[path = "../rig_playback.rs"]
mod playback;
#[cfg(feature = "desktop")]
#[path = "external_rig_view.rs"]
pub(super) mod viewer;

use super::{
    super::{direct_path, has_literal_suffix, usage, DescriptorFiles, LocalLeaf, PinnedInput},
    profile,
};
use crate::{error, scene::MAX_SCENE_BYTES, Result};

fn descriptor_files(command: &'static str) -> Result<DescriptorFiles> {
    DescriptorFiles::open().map_err(|why| error("external_rig_descriptor_support", command, why))
}

pub(super) fn run(command: &str, args: &[String]) -> Result<String> {
    use actor::pose_route::{EDIT, PREVIEW};
    match command {
        EDIT => actor::pose_route::run_with(EDIT, args, || Ok(())),
        PREVIEW => actor::pose_route::run_with(PREVIEW, args, || Ok(())),
        "place-external-actor" | "extract-external-actor" => {
            actor::run_with(command, args, || Ok(()))
        }
        playback::COMMAND => playback::run(args),
        person_place::COMMAND => person_place::run(args),
        _ => portable::run(command, args),
    }
}

#[cfg(all(test, feature = "desktop"))]
#[path = "external_rig_tests.rs"]
mod tests;
