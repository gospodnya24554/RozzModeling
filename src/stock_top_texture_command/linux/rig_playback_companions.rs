//! Only the existing Linux actor/envelope entry points can reach this module.
use super::super::{
    actor, embedded_glb,
    profile::{playback_cache::SavedPoseRig, WeightMode},
    require_persisted_mode, MAX_SCENE_BYTES,
};
use super::{error, publish_sequence, Args, Output, PreparedClip, Result};

#[derive(Clone, Copy)]
pub(super) enum Kind {
    Actor,
    Package,
}

pub(super) fn select(actor: bool) -> (Kind, &'static str, usize) {
    if actor {
        (Kind::Actor, actor::FLAG, actor::LIMIT)
    } else {
        (Kind::Package, "--scene", MAX_SCENE_BYTES)
    }
}

pub(super) fn publish(
    kind: Kind,
    args: &Args<'_>,
    output: Output<'_, '_>,
    bytes: Vec<u8>,
    verify: impl FnOnce() -> Result<()>,
) -> Result<String> {
    let input_bytes = bytes.len();
    match kind {
        Kind::Actor => {
            let name = args
                .clip
                .expect("actor playback requires an authored clip name");
            let actor = actor::split(&bytes)?;
            let (clip, layout) = if actor.pose.is_some() {
                let (rig, layout) = SavedPoseRig::open(actor.asset, name)?;
                actor.check_saved(&rig)?;
                // Validate the overlay but keep the original authored APNG grid.
                (rig.into_base(), layout)
            } else {
                PreparedClip::from_glb(actor.asset, name)?
            };
            if !clip.is_walk_run_pair() {
                return Err(error(
                    "external_rig_clip",
                    "animations",
                    "actor project requires the exact Walk and Run pair",
                ));
            }
            publish_sequence(
                args,
                output,
                clip,
                input_bytes,
                Some((layout, Some(actor.translation))),
                verify,
            )
        }
        Kind::Package => {
            let (asset, mode) = embedded_glb(&bytes)?;
            drop(bytes);
            let clip = if mode == WeightMode::BlendFour {
                PreparedClip::with_name_and_mode(&asset, args.clip, mode)?
            } else if args.clip.is_none() {
                PreparedClip::new(&asset)?
            } else {
                PreparedClip::with_name(&asset, args.clip)?
            };
            require_persisted_mode(mode, clip.wide_vertices)?;
            publish_sequence(args, output, clip, input_bytes, None, verify)
        }
    }
}
