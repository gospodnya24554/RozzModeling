//! Portable envelope CLI and direct raw playback on the checked NTFS backend.
use super::{
    direct_path, has_literal_suffix, profile, usage, DescriptorFiles, LocalLeaf, PinnedInput,
};
use crate::Result;

#[path = "../rig_clip_options.rs"]
mod clip_options;
use clip_options::{clip_arity, clip_value, report_wide};

#[path = "../rig_playback.rs"]
mod playback;
#[path = "../portable_external_rig.rs"]
mod portable;

fn descriptor_files(_: &'static str) -> Result<DescriptorFiles> {
    // All operations are relative to the already pinned directory handle.
    Ok(DescriptorFiles)
}

pub(in super::super) fn run_portable(command: &str, args: &[String]) -> Result<String> {
    portable::run(command, args)
}

pub(in super::super) fn run(args: &[String]) -> Result<String> {
    playback::run(args)
}
