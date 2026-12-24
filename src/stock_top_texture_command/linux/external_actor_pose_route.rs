//! Two explicit file operations on one closed, source-owned pose.
use super::super::super::{
    actor_pose_scope::{self as saved, ActorClip, ArmJoint, ArmZ, LocalZ, SavedPose, Selection},
    profile::playback_cache::SavedPoseRig,
};
use super::super::{playback::first_view, usage, DescriptorFiles, LocalLeaf, PinnedInput};
use super::{checked_path, split, FLAG, LIMIT};
use crate::{error, render::Renderer, scene::Generated, Result};
use serde_json::json;
use std::{fs::File, io::Write, path::Path};

pub(in super::super) const EDIT: &str = "pose-external-actor";
pub(in super::super) const PREVIEW: &str = "render-external-actor-pose";
const MAX_EDGE: u32 = 640;
const MAX_AREA: u32 = 230_400;

enum Operation {
    Set {
        at: Selection,
        joints: [Option<LocalZ>; 2],
        replace_selection: bool,
    },
    Clear,
    Render(Selection, u32, u32),
}

struct Args<'a> {
    project: &'a Path,
    out: &'a Path,
    operation: Operation,
}

fn dimension(flag: &'static str, value: &str) -> Result<u32> {
    value
        .parse::<u32>()
        .ok()
        .filter(|v| (1..=MAX_EDGE).contains(v) && value.bytes().all(|b| b.is_ascii_digit()))
        .ok_or_else(|| error("actor_pose_budget", flag, "expected integer 1..=640"))
}

impl<'a> Args<'a> {
    fn parse(command: &'static str, args: &'a [String]) -> Result<Self> {
        let preview = command == PREVIEW;
        let expected = || {
            usage(
                command,
                if preview {
                    "expected --actor-project FILE.rzactor --clip Walk|Run --key N --width W --height H --out NEW.png"
                } else {
                    "expected --actor-project FILE.rzactor --out NEW.rzactor and either --clear or --clip Walk|Run --key N with one/two --joint-z NAME=ANGLE (or one --joint NAME --local-z-deg ANGLE)"
                },
            )
        };
        if (preview && args.len() != 12) || (!preview && !(5..=13).contains(&args.len())) {
            return Err(expected());
        }
        let (mut project, mut out, mut clip, mut key, mut single_joint, mut single_angle) =
            (None, None, None, None, None, None);
        let (mut width, mut height, mut clear, mut replace_selection) = (None, None, false, false);
        let mut joints = [None; 2];
        let mut args = args.iter();
        while let Some(flag) = args.next() {
            if flag == "--clear" && !preview && !clear {
                clear = true;
                continue;
            }
            if flag == "--replace-selection" && !preview && !replace_selection {
                replace_selection = true;
                continue;
            }
            let value = args.next().ok_or_else(expected)?;
            match flag.as_str() {
                FLAG if project.is_none() => project = Some(checked_path(value, FLAG, ".rzactor")?),
                "--out" if out.is_none() => {
                    out = Some(checked_path(
                        value,
                        "--out",
                        if preview { ".png" } else { ".rzactor" },
                    )?)
                }
                "--clip" if clip.is_none() => clip = Some(ActorClip::parse(value)?),
                "--key" if key.is_none() => key = Some(Selection::key_arg(value)?),
                "--joint" if !preview && single_joint.is_none() => {
                    single_joint = Some(ArmJoint::parse(value, "--joint")?)
                }
                "--local-z-deg" if !preview && single_angle.is_none() => {
                    single_angle = Some(LocalZ::parse(value, "--local-z-deg")?)
                }
                "--joint-z" if !preview => {
                    let (name, angle) = value
                        .split_once('=')
                        .ok_or_else(|| usage("--joint-z", "expected NAME=ANGLE"))?;
                    let joint = ArmJoint::parse(name, "--joint-z")?;
                    let target = &mut joints[joint.slot()];
                    if target.is_some() {
                        return Err(error(
                            "actor_pose_scope",
                            "--joint-z",
                            "duplicate joint correction",
                        ));
                    }
                    *target = Some(LocalZ::parse(angle, "--joint-z")?);
                }
                "--width" if preview && width.is_none() => {
                    width = Some(dimension("--width", value)?)
                }
                "--height" if preview && height.is_none() => {
                    height = Some(dimension("--height", value)?)
                }
                _ => return Err(expected()),
            }
        }
        let select = || Selection::new(clip.ok_or_else(expected)?, key.ok_or_else(expected)?);
        let operation = if preview {
            let (w, h) = (width.ok_or_else(expected)?, height.ok_or_else(expected)?);
            if w * h > MAX_AREA {
                return Err(error(
                    "actor_pose_budget",
                    "--width",
                    "frame area exceeds 230400 pixels",
                ));
            }
            Operation::Render(select()?, w, h)
        } else if clear {
            if clip.is_some()
                || key.is_some()
                || single_joint.is_some()
                || single_angle.is_some()
                || joints.iter().any(Option::is_some)
                || replace_selection
            {
                return Err(expected());
            }
            Operation::Clear
        } else {
            match (single_joint, single_angle) {
                (Some(j), Some(a)) if joints.iter().all(Option::is_none) => {
                    joints[j.slot()] = Some(a)
                }
                (None, None) if joints.iter().any(Option::is_some) => {}
                _ => return Err(expected()),
            }
            Operation::Set {
                at: select()?,
                joints,
                replace_selection,
            }
        };
        Ok(Self {
            project: project.ok_or_else(expected)?,
            out: out.ok_or_else(expected)?,
            operation,
        })
    }
}

/// Shade from the untouched first pose of the selected clip. The authored
/// key edit and world translation cannot move the camera or light.
pub(super) fn world(
    actor: &super::ActorProject<'_>,
    rig: &SavedPoseRig<'_>,
    at: Selection,
) -> Result<Generated> {
    let clip = rig.view().base();
    debug_assert_eq!(clip.animation, at.clip.name());
    let mut scratch = clip.scratch();
    let (camera, light) = {
        let origin = clip.pose(clip.time(0), &mut scratch)?;
        first_view(clip, &origin)
    };
    let arm = actor.arm_for_selected(rig, at)?;
    let mut pose = rig.at_authored(at, arm, &mut scratch)?;
    actor.translation.apply(&mut pose.meshes)?;
    Ok(Generated {
        meshes: pose.meshes,
        camera,
        light,
    })
}

fn summarize(r: &mut serde_json::Value, at: Selection, word: u32, arm: ArmZ) {
    r["clip"] = json!(at.clip.name());
    r["key"] = json!(at.key);
    r["time_seconds"] = json!(f64::from(f32::from_bits(word)));
    r["pose_saved"] = json!(arm.has_edit());
    if at == saved::LEGACY && !arm.for_joint(ArmJoint::Upper).has_edit() {
        // Keep the issued report shape for the old single-forearm pose.
        r["joint"] = json!(ArmJoint::Lower.name());
        r["local_z_deg"] = json!(arm.for_joint(ArmJoint::Lower).degrees());
    } else {
        r["joint_offsets"] = json!(ArmJoint::ALL
            .map(|j| json!({"joint":j.name(), "local_z_deg":arm.for_joint(j).degrees()})));
    }
}

fn png(staged: &mut File, w: u32, h: u32, colors: &[u32]) -> Result<usize> {
    let fault = |e| error("actor_pose_png", "--out", e);
    let io = |e| error("output_io", "--out", e);
    let mut encoder = png::Encoder::new(&mut *staged, w, h);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    let mut writer = encoder.write_header().map_err(fault)?;
    let mut stream = writer.stream_writer().map_err(fault)?;
    let mut row = vec![0; w as usize * 3];
    for line in colors.chunks_exact(w as usize) {
        for (src, dst) in line.iter().zip(row.as_chunks_mut::<3>().0) {
            dst.copy_from_slice(&src.to_be_bytes()[1..]);
        }
        stream.write_all(&row).map_err(io)?;
    }
    stream.finish().map_err(fault)?;
    writer.finish().map_err(fault)?;
    Ok(staged.metadata().map_err(io)?.len() as usize)
}

pub(in super::super) fn run_with(
    command: &'static str,
    args: &[String],
    before_link: impl FnOnce() -> Result<()>,
) -> Result<String> {
    let args = Args::parse(command, args)?;
    let dest = LocalLeaf::pin(args.out, "--out")?;
    dest.check_new()?;
    let descriptors = DescriptorFiles::open()
        .map_err(|why| error("external_rig_descriptor_support", command, why))?;
    let source = LocalLeaf::pin(args.project, FLAG)?;
    let PinnedInput { bytes, file, stamp } = source.read_pinned(&descriptors, LIMIT)?;
    let mut actor = split(&bytes)?;
    let at = match args.operation {
        Operation::Set { at, .. } | Operation::Render(at, _, _) => at,
        Operation::Clear => actor.pose.map_or(saved::LEGACY, |p| p.selection),
    };
    let (rig, _) = SavedPoseRig::open(actor.asset, at.clip.name())?;
    let time_bits = rig.time_word(at)?;
    let verify = || {
        before_link()?;
        source
            .verify_snapshot(&file, stamp, bytes.len())
            .map_err(|_| source.changed())
    };
    let mut report = json!({
        "ok": true, "command": command, "scope":"embedded_single_actor_saved_pose",
        "axis":"+Z","translation":actor.translation.words(),"pose_baked":false,"out":args.out
    });
    let count = match args.operation {
        Operation::Render(_, w, h) => {
            let scene = world(&actor, &rig, at)?;
            let mut renderer = Renderer::new();
            let pixels = renderer
                .render(&scene, &scene.camera, w, h)
                .map_err(|why| error("render", "--out", why))?;
            report["camera"] = json!(scene.camera);
            report["light"] = json!(scene.light);
            report["width"] = json!(w);
            report["height"] = json!(h);
            summarize(
                &mut report,
                at,
                time_bits,
                actor.arm_for_selected(&rig, at)?,
            );
            let mut count = 0;
            dest.publish_with(
                &descriptors,
                |staged| {
                    count = png(staged, w, h, pixels)?;
                    Ok(count)
                },
                verify,
            )?;
            count
        }
        Operation::Clear => {
            actor.check_saved(&rig)?;
            let arm = ArmZ::default();
            let mut scratch = rig.view().base().scratch();
            let mut pose = rig.at_authored(at, arm, &mut scratch)?;
            actor.translation.apply(&mut pose.meshes)?;
            actor.pose = None;
            summarize(&mut report, at, time_bits, arm);
            actor.publish(&dest, &descriptors, verify)?
        }
        Operation::Set {
            joints,
            replace_selection,
            ..
        } => {
            actor.check_saved(&rig)?;
            let previous = actor.pose;
            let different = previous.is_some_and(|p| p.selection != at);
            if different != replace_selection {
                return Err(error(
                    "actor_pose_scope",
                    "--replace-selection",
                    if different {
                        "supply --replace-selection to discard the saved pose and select a different authored key"
                    } else {
                        "--replace-selection requires a different saved authored key"
                    },
                ));
            }
            let mut arm = if let Some(current) = previous.filter(|p| p.selection == at) {
                current.arm
            } else {
                ArmZ::default()
            };
            for joint in ArmJoint::ALL {
                if let Some(angle) = joints[joint.slot()] {
                    rig.check_joint(at, joint)?;
                    arm.angles[joint.slot()] = angle;
                }
            }
            // Even a zero edit must identify a valid drawable exact key.
            let mut scratch = rig.view().base().scratch();
            let mut pose = rig.at_authored(at, arm, &mut scratch)?;
            actor.translation.apply(&mut pose.meshes)?;
            actor.pose = arm.has_edit().then_some(SavedPose {
                selection: at,
                time_bits,
                arm,
            });
            summarize(&mut report, at, time_bits, arm);
            if let Some(old) = previous.filter(|_| different) {
                report["previous_selection_replaced"] = json!({"clip":old.selection.clip.name(),
                    "key":old.selection.key,"old_offsets_discarded":true});
            }
            actor.publish(&dest, &descriptors, verify)?
        }
    };
    report["output_bytes"] = json!(count);
    Ok(report.to_string())
}

#[cfg(test)]
#[path = "external_actor_pose_route_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "external_actor_arm_r130_green_tests.rs"]
mod arm_r130_tests;
