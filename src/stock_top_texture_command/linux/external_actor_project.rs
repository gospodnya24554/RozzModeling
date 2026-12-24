//! One sealed GLB, one absolute world translation, and one optional closed pose slot.
#[path = "external_actor_pose_route.rs"]
pub(super) mod pose_route;
use super::super::{
    actor_placement::Translation,
    actor_pose_scope::{self as saved, ActorClip, ArmJoint, ArmZ, LocalZ, SavedPose, Selection},
};
use super::{
    direct_path, has_literal_suffix,
    profile::{
        playback_cache::{DirectViewRig, SavedPoseRig, ViewClipSlot},
        DIRECT_MAX_INPUT,
    },
    usage, DescriptorFiles, LocalLeaf, PinnedInput,
};
use crate::{error, Result};
use serde_json::json;
use std::{io::Write, path::Path};

const MAGIC_V1: &[u8; 8] = b"RZACTR1\0";
const MAGIC_V2: &[u8; 8] = b"RZACTR2\0";
const MAGIC_V3: &[u8; 8] = b"RZACTR3\0";
const HEADER_V1: usize = 24;
const HEADER_V2: usize = 40;
const HEADER_V3: usize = 44;
pub(super) const LIMIT: usize = DIRECT_MAX_INPUT + HEADER_V3;
pub(super) const FLAG: &str = super::playback::ACTOR_FLAG;

pub(super) struct ActorProject<'a> {
    pub(super) asset: &'a [u8],
    pub(super) translation: Translation,
    pub(super) pose: Option<SavedPose>,
}

pub(super) fn split(bytes: &[u8]) -> Result<ActorProject<'_>> {
    let bad =
        || {
            error("invalid_actor_project", FLAG,
              "expected one bounded RZACTR1, RZACTR2 or RZACTR3 header followed by exactly one GLB")
        };
    let magic = bytes.get(..8);
    let extent = match magic {
        Some(magic) if magic == MAGIC_V3 => HEADER_V3,
        Some(magic) if magic == MAGIC_V2 => HEADER_V2,
        _ => HEADER_V1,
    };
    // A longer version uses a longer header, not a larger GLB budget.
    // Preserve R128/R129 typed oversized-input precedence.
    let max = DIRECT_MAX_INPUT + extent;
    if bytes.len() > max {
        return Err(error(
            "input_too_large",
            FLAG,
            format!("maximum {max} bytes"),
        ));
    }
    if extent == HEADER_V1 && magic != Some(MAGIC_V1) {
        return Err(bad());
    }
    let (header, asset) = bytes.split_at_checked(extent).ok_or_else(bad)?;
    let word = |at| u32::from_le_bytes(header[at..at + 4].try_into().expect("fixed header word"));
    let len = word(8) as usize;
    if len == 0 || len > DIRECT_MAX_INPUT || len != asset.len() {
        return Err(bad());
    }
    let xyz = std::array::from_fn(|i| f32::from_bits(word(12 + i * 4)));
    let pose = match extent {
        HEADER_V2 => {
            if word(24) != saved::LEGACY.key as u32
                || word(28) != ArmJoint::Lower.node() as u32
                || word(32) != saved::TIME_BITS
            {
                return Err(bad());
            }
            Some(SavedPose {
                selection: saved::LEGACY,
                time_bits: saved::TIME_BITS,
                arm: ArmZ {
                    angles: [LocalZ::default(), LocalZ::from_word(word(36), false)?],
                },
            })
        }
        HEADER_V3 => {
            let code = ActorClip::from_tag(word(24)).ok_or_else(bad)?;
            let selection = Selection::new(code, word(28) as usize).map_err(|_| bad())?;
            let time_bits = word(32);
            let seconds = f32::from_bits(time_bits);
            let arm = ArmZ {
                angles: [
                    LocalZ::from_word(word(36), true)?,
                    LocalZ::from_word(word(40), true)?,
                ],
            };
            let pose = SavedPose {
                selection,
                time_bits,
                arm,
            };
            if !seconds.is_finite() || seconds < 0. || !arm.has_edit() || pose.legacy_v2() {
                return Err(bad());
            }
            Some(pose)
        }
        _ => None,
    };
    Ok(ActorProject {
        asset,
        translation: Translation::from_words(xyz)?,
        pose,
    })
}

impl ActorProject<'_> {
    pub(super) fn publish(
        self,
        dest: &LocalLeaf<'_>,
        descriptors: &DescriptorFiles,
        verify: impl FnOnce() -> Result<()>,
    ) -> Result<usize> {
        let mut h = [0; HEADER_V3];
        let (magic, extent) = match self.pose {
            Some(pose) if pose.legacy_v2() => {
                h[24..28].copy_from_slice(&(saved::LEGACY.key as u32).to_le_bytes());
                h[28..32].copy_from_slice(&(ArmJoint::Lower.node() as u32).to_le_bytes());
                h[32..36].copy_from_slice(&saved::TIME_BITS.to_le_bytes());
                h[36..40]
                    .copy_from_slice(&pose.arm.for_joint(ArmJoint::Lower).degrees().to_le_bytes());
                (MAGIC_V2, HEADER_V2)
            }
            Some(pose) => {
                debug_assert!(pose.arm.has_edit());
                h[24..28].copy_from_slice(&pose.selection.clip.tag().to_le_bytes());
                h[28..32].copy_from_slice(&(pose.selection.key as u32).to_le_bytes());
                h[32..36].copy_from_slice(&pose.time_bits.to_le_bytes());
                for (chunk, angle) in h[36..44]
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(pose.arm.angles)
                {
                    *chunk = angle.degrees().to_le_bytes();
                }
                (MAGIC_V3, HEADER_V3)
            }
            None => (MAGIC_V1, HEADER_V1),
        };
        h[..8].copy_from_slice(magic);
        h[8..12].copy_from_slice(&(self.asset.len() as u32).to_le_bytes());
        for (chunk, value) in h[12..24]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(self.translation.words())
        {
            *chunk = value.to_le_bytes();
        }
        let count = extent + self.asset.len();
        dest.publish_with(
            descriptors,
            |staged| {
                staged
                    .write_all(&h[..extent])
                    .and_then(|_| staged.write_all(self.asset))
                    .map_err(|why| error("output_io", "--out", why))?;
                Ok(count)
            },
            verify,
        )?;
        Ok(count)
    }

    pub(super) fn arm_for_selected(&self, rig: &SavedPoseRig<'_>, at: Selection) -> Result<ArmZ> {
        let Some(pose) = self.pose else {
            return Ok(ArmZ::default());
        };
        if pose.selection != at {
            return Err(error(
                "actor_pose_scope",
                "--key",
                "the requested frame is not the saved pose selection",
            ));
        }
        if rig.time_word(at)? != pose.time_bits {
            return Err(error(
                "invalid_actor_project",
                FLAG,
                "saved time word does not match the embedded authored key",
            ));
        }
        Ok(pose.arm)
    }

    /// Check the entire saved mesh before exposing it or extracting from a
    /// v2/v3 envelope. Ordinary playback still uses unchanged original tracks.
    pub(super) fn check_saved(&self, rig: &SavedPoseRig<'_>) -> Result<()> {
        if let Some(record) = self.pose {
            let arm = self.arm_for_selected(rig, record.selection)?;
            let mut scratch = rig.view().base().scratch();
            let mut pose = rig.at_authored(record.selection, arm, &mut scratch)?;
            self.translation.apply(&mut pose.meshes)?;
        }
        Ok(())
    }
}

pub(super) fn checked_path<'a>(
    value: &'a str,
    flag: &'static str,
    suffix: &str,
) -> Result<&'a Path> {
    let path = direct_path(value, flag)?;
    if value.starts_with("--") || !has_literal_suffix(path, value, suffix) {
        return Err(usage(
            flag,
            "expected a direct local path with the required suffix",
        ));
    }
    Ok(path)
}

pub(super) fn run_with(
    command: &str,
    args: &[String],
    before_link: impl FnOnce() -> Result<()>,
) -> Result<String> {
    let (command, extract) = match command {
        "extract-external-actor" => ("extract-external-actor", true),
        "place-external-actor" => ("place-external-actor", false),
        _ => return Err(usage("external-actor", "unknown actor command")),
    };
    let help = || {
        usage(
            command,
            if extract {
                "expected --actor-project FILE.rzactor --out NEW.glb"
            } else {
                "expected (--asset FILE.glb or --actor-project FILE.rzactor) --translate X,Y,Z --out NEW.rzactor"
            },
        )
    };
    if args.len() != if extract { 4 } else { 6 } {
        return Err(help());
    }
    let (mut input, mut out, mut pos) = (None, None, None);
    for [flag, value] in args.as_chunks::<2>().0 {
        match flag.as_str() {
            "--asset" if !extract && input.is_none() => {
                input = Some(("--asset", checked_path(value, "--asset", ".glb")?));
            }
            FLAG if input.is_none() => {
                input = Some((FLAG, checked_path(value, FLAG, ".rzactor")?));
            }
            "--out" if out.is_none() => {
                out = Some(checked_path(
                    value,
                    "--out",
                    if extract { ".glb" } else { ".rzactor" },
                )?);
            }
            "--translate" if !extract && pos.is_none() => {
                pos = Some(Translation::parse(value)?);
            }
            _ => return Err(help()),
        }
    }
    let (flag, path) = input.ok_or_else(help)?;
    let out = out.ok_or_else(help)?;
    if !extract && pos.is_none() {
        return Err(help());
    }
    let dest = LocalLeaf::pin(out, "--out")?;
    dest.check_new()?;
    let descriptors = DescriptorFiles::open()
        .map_err(|e| error("external_rig_descriptor_support", command, e))?;
    let source = LocalLeaf::pin(path, flag)?;
    let PinnedInput { bytes, file, stamp } = source.read_pinned(
        &descriptors,
        if flag == FLAG {
            LIMIT
        } else {
            DIRECT_MAX_INPUT
        },
    )?;
    let mut project = if flag == FLAG {
        split(&bytes)?
    } else {
        ActorProject {
            asset: &bytes,
            translation: Translation::default(),
            pose: None,
        }
    };
    let bounded = if project.pose.is_some() {
        Some(SavedPoseRig::open(project.asset, "Walk")?.0)
    } else {
        None
    };
    let ordinary;
    let rig = if let Some(bounded) = &bounded {
        project.check_saved(bounded)?;
        bounded.view()
    } else {
        ordinary = DirectViewRig::from_glb(project.asset, "Walk")?;
        &ordinary
    };
    if let Some(placement) = pos {
        // Absolute replacement, independent of the saved local joint pose.
        project.translation = placement;
        if let Some(bounded) = &bounded {
            project.check_saved(bounded)?;
        }
    }
    if rig
        .timeline(ViewClipSlot::Other)
        .is_none_or(|t| t.name != "Run")
    {
        return Err(error(
            "external_rig_clip",
            "animations",
            "actor project requires the exact Walk and Run pair",
        ));
    }
    let mut scratch = rig.base().scratch();
    for slot in [ViewClipSlot::Initial, ViewClipSlot::Other] {
        let timeline = rig.timeline(slot).expect("checked pair");
        let mut pose = rig.pose(slot, timeline.time(0), &mut scratch)?;
        project.translation.apply(&mut pose.meshes)?;
    }
    let verify = || {
        before_link()?;
        source
            .verify_snapshot(&file, stamp, bytes.len())
            .map_err(|_| source.changed())
    };
    let translation = project.translation.words();
    let embedded_bytes = project.asset.len();
    let saved_pose = project.pose;
    let n = if extract {
        dest.publish(&descriptors, project.asset, verify)?;
        project.asset.len()
    } else {
        project.publish(&dest, &descriptors, verify)?
    };
    let mut report = json!({"ok":true,"command":command,"scope":"embedded_single_actor_placement","translation":translation,"translation_baked":false,"clips":["Walk","Run"],"first_poses_validated":2,"embedded_bytes":embedded_bytes,"output_bytes":n,"out":out});
    if let Some(pose) = saved_pose {
        if pose.legacy_v2() {
            report["saved_pose_local_z_deg"] = json!(pose.arm.for_joint(ArmJoint::Lower).degrees());
        } else {
            report["saved_pose"] = json!({"clip":pose.selection.clip.name(), "key":pose.selection.key,
                "time_seconds":f64::from(f32::from_bits(pose.time_bits)),
                "upperarm_local_z_deg":pose.arm.for_joint(ArmJoint::Upper).degrees(),
                "lowerarm_local_z_deg":pose.arm.for_joint(ArmJoint::Lower).degrees()});
        }
        report["pose_baked"] = json!(false);
    }
    Ok(report.to_string())
}

#[cfg(test)]
#[path = "external_actor_project_tests.rs"]
mod tests;
