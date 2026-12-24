//! Shared checked external-rig envelope import, sample, and export.
use super::{
    clip_arity, clip_value, descriptor_files, direct_path, has_literal_suffix,
    profile::{self, PortableUse, Sampling, WeightMode},
    report_wide, usage, LocalLeaf, PinnedInput,
};
use crate::{error, scene::MAX_SCENE_BYTES, Result, SceneError};
use base64::{display::Base64Display, engine::general_purpose::STANDARD, Engine};
use serde::{Deserialize, Deserializer};
use serde_json::json;
use std::{
    io::{BufWriter, Write},
    path::Path,
};

pub(super) const MAX_GLB: usize = 1024 * 1024;
pub(super) const MAX_BASE64: usize = MAX_GLB.div_ceil(3) * 4;
pub(super) const PREFIX: &str = "{\"version\":1,\"kind\":\"external_rig\",\"glb_base64\":\"";
const PREFIX_WIDE: &str =
    "{\"version\":2,\"kind\":\"external_rig\",\"weight_mode\":\"blend_four\",\"glb_base64\":\"";
pub(super) const SUFFIX: &str = "\"}\n";
const BLEND_FOUR: &str = "--blend-four-weights";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Operation {
    Import,
    Sample,
    Export,
}
impl Operation {
    fn new(command: &str) -> Result<Self> {
        match command {
            "import-external-rig" => Ok(Self::Import),
            "sample-external-rig" => Ok(Self::Sample),
            "export-external-rig" => Ok(Self::Export),
            _ => Err(usage("external-rig", "unknown external rig command")),
        }
    }
    fn command(self) -> &'static str {
        match self {
            Self::Import => "import-external-rig",
            Self::Sample => "sample-external-rig",
            Self::Export => "export-external-rig",
        }
    }
    fn input(self) -> (&'static str, &'static str, usize) {
        match self {
            Self::Import => ("--asset", ".glb", MAX_GLB),
            Self::Sample | Self::Export => ("--scene", ".rig.scene.json", MAX_SCENE_BYTES),
        }
    }
    fn usage(self) -> SceneError {
        let expected = match self {
            Self::Import => "expected --asset FILE.glb --out NEW.rig.scene.json",
            Self::Sample => {
                "expected --scene FILE.rig.scene.json (--key N or --time T) --out NEW.scene.json"
            }
            Self::Export => "expected --scene FILE.rig.scene.json --out NEW.glb",
        };
        usage(self.command(), expected)
    }
}

struct Args<'a> {
    input: &'a Path,
    out: &'a Path,
    sampling: Sampling,
    clip: Option<&'a str>,
    mode: WeightMode,
}

impl<'a> Args<'a> {
    fn parse(op: Operation, args: &'a [String]) -> Result<Self> {
        let arity = match op {
            Operation::Sample => clip_arity(args, 6),
            Operation::Import => {
                args.len() == 4
                    || (matches!(args.len(), 5 | 6) && args.iter().any(|a| a == BLEND_FOUR))
            }
            Operation::Export => args.len() == 4,
        };
        if !arity {
            return Err(op.usage());
        }
        let (input_flag, input_suffix, _) = op.input();
        let output_suffix = match op {
            Operation::Import => ".rig.scene.json",
            Operation::Sample => ".scene.json",
            Operation::Export => ".glb",
        };
        let (mut input, mut out, mut sampling, mut clip) = (None, None, None, None);
        let mut mode = WeightMode::BlendTwo;
        let mut args = args.iter();
        while let Some(flag) = args.next() {
            if op == Operation::Import && flag == BLEND_FOUR {
                if mode == WeightMode::BlendFour {
                    return Err(usage(BLEND_FOUR, "duplicate option"));
                }
                mode = WeightMode::BlendFour;
                continue;
            }
            let value = args.next().ok_or_else(|| op.usage())?;
            if op == Operation::Sample && flag == "--clip" {
                clip_value(&mut clip, value)?;
                continue;
            }
            if op == Operation::Sample && matches!(flag.as_str(), "--key" | "--time") {
                if sampling.is_some() {
                    return Err(op.usage());
                }
                sampling = Some(if flag == "--key" {
                    Sampling::Key(
                        value
                            .parse::<usize>()
                            .ok()
                            .filter(|_| value.bytes().all(|v| v.is_ascii_digit()))
                            .ok_or_else(|| usage("--key", "expected a nonnegative key index"))?,
                    )
                } else {
                    Sampling::Time(
                        value
                            .parse::<f64>()
                            .ok()
                            .filter(|v| v.is_finite())
                            .ok_or_else(|| usage("--time", "expected finite seconds"))?,
                    )
                });
                continue;
            }
            let (slot, name, suffix) = match flag.as_str() {
                flag if flag == input_flag => (&mut input, input_flag, input_suffix),
                "--out" => (&mut out, "--out", output_suffix),
                _ => return Err(op.usage()),
            };
            if slot.is_some() {
                return Err(usage(name, "duplicate option"));
            }
            let path = direct_path(value, name)?;
            if value.starts_with("--")
                || !has_literal_suffix(path, value, suffix)
                || (op == Operation::Sample
                    && name == "--out"
                    && has_literal_suffix(path, value, ".rig.scene.json"))
            {
                return Err(usage(
                    name,
                    "expected a direct local path with the required suffix",
                ));
            }
            *slot = Some(path);
        }
        Ok(Self {
            input: input.ok_or_else(|| op.usage())?,
            out: out.ok_or_else(|| op.usage())?,
            sampling: if op == Operation::Sample {
                sampling.ok_or_else(|| op.usage())?
            } else {
                Sampling::Key(0)
            },
            clip,
            mode,
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Envelope<'a> {
    version: u32,
    #[serde(borrow)]
    kind: &'a str,
    #[serde(default, borrow, deserialize_with = "present_mode")]
    weight_mode: Option<&'a str>,
    #[serde(borrow)]
    glb_base64: &'a str,
}

fn present_mode<'de, D: Deserializer<'de>>(
    input: D,
) -> std::result::Result<Option<&'de str>, D::Error> {
    <&str>::deserialize(input).map(Some)
}

fn bad_envelope(why: &'static str) -> SceneError {
    error("invalid_external_rig", "--scene", why)
}

pub(super) fn embedded_glb(bytes: &[u8]) -> Result<(Vec<u8>, WeightMode)> {
    // Neither positional Serde structs, lexical Base64 escapes, nor an
    // unbounded owned payload string are accepted by this envelope.
    if bytes.len() > MAX_SCENE_BYTES
        || bytes.iter().find(|c| !c.is_ascii_whitespace()) != Some(&b'{')
    {
        return Err(bad_envelope(
            "expected one bounded external rig JSON object",
        ));
    }
    let envelope: Envelope<'_> = serde_json::from_slice(bytes)
        .map_err(|_| bad_envelope("expected version, kind and unescaped glb_base64"))?;
    let mode = match (envelope.kind, envelope.version, envelope.weight_mode) {
        ("external_rig", 1, None) => WeightMode::BlendTwo,
        ("external_rig", 2, Some("blend_four")) => WeightMode::BlendFour,
        (_, _, None) => return Err(bad_envelope("expected external_rig version 1")),
        _ => {
            return Err(bad_envelope(
                "expected external_rig version 2 with blend_four",
            ))
        }
    };
    let base64 = envelope.glb_base64;
    let n = base64.len();
    if n == 0 || n > MAX_BASE64 || !n.is_multiple_of(4) {
        return Err(bad_envelope("embedded GLB exceeds its Base64 extent"));
    }
    let pad = if base64.ends_with("==") {
        2
    } else {
        usize::from(base64.ends_with('='))
    };
    let len = n / 4 * 3 - pad;
    if len > MAX_GLB {
        return Err(bad_envelope("embedded GLB exceeds 1 MiB"));
    }
    // STANDARD requires canonical padding and zero trailing bits.
    STANDARD
        .decode(base64)
        .map(|bytes| (bytes, mode))
        .map_err(|_| bad_envelope("expected canonical Standard Base64"))
}

pub(super) fn require_persisted_mode(mode: WeightMode, wide_vertices: [usize; 2]) -> Result<()> {
    if mode == WeightMode::BlendFour && wide_vertices == [0, 0] {
        return Err(bad_envelope(
            "blend_four requires authored three- or four-weight vertices",
        ));
    }
    Ok(())
}

pub(super) fn run(command: &str, args: &[String]) -> Result<String> {
    run_with(command, args, || Ok(()))
}

pub(super) fn run_with(
    command: &str,
    args: &[String],
    before_link: impl FnOnce() -> Result<()>,
) -> Result<String> {
    let op = Operation::new(command)?;
    let args = Args::parse(op, args)?;
    let destination = LocalLeaf::pin(args.out, "--out")?;
    destination.check_new()?;
    let descriptors = descriptor_files(op.command())?;
    let (flag, _, limit) = op.input();
    let source = LocalLeaf::pin(args.input, flag)?;
    let PinnedInput { bytes, file, stamp } = source.read_pinned(&descriptors, limit)?;
    let len = bytes.len();
    let (asset, mode) = if op == Operation::Import {
        (bytes, args.mode)
    } else {
        let asset = embedded_glb(&bytes)?;
        drop(bytes);
        asset
    };
    // One embedded profile parse. Import/extract validate the first pose of
    // each clip; sampling validates the requested selected geometry.
    let portable = op != Operation::Sample;
    let request = if portable {
        PortableUse::Package
    } else {
        PortableUse::Sample {
            sampling: args.sampling,
            clip: args.clip,
        }
    };
    let snapshot = profile::prepare_portable(&asset, request, mode)?;
    if op != Operation::Import {
        require_persisted_mode(mode, snapshot.wide_vertices)?;
    }
    let verify = || {
        before_link()?;
        source
            .verify_snapshot(&file, stamp, len)
            .map_err(|_| source.changed())
    };
    let io = |e| error("output_io", "--out", e);
    let mut report = json!({
        "ok": true, "command": op.command(),
        "scope": if portable { "portable_external_rig" } else { "external_rig_static_sample" },
        "animation": snapshot.animation, "keys": snapshot.keys, "joints": snapshot.joints,
        "vertices": snapshot.vertices, "triangles": snapshot.triangles,
        "blended_vertices": snapshot.blended_vertices, "embedded_bytes": asset.len(),
        "rig_saved": portable, "animation_saved": portable, "out": args.out
    });
    if let Some(order) = snapshot.material_order {
        report["primitives"] = json!(2);
        report["material_order"] = json!(order);
    }
    if let Some(roots) = snapshot.mesh_root_order {
        report["mesh_root_order"] = json!(roots);
    }
    let double_sided = snapshot
        .scene
        .objects
        .iter()
        .filter(|o| o.double_sided)
        .count();
    if double_sided != 0 {
        report["double_sided_primitives"] = json!(double_sided);
    }
    if snapshot.vertex_color_rows != 0 {
        report["vertex_color_rows"] = json!(snapshot.vertex_color_rows);
    }
    report_wide(&mut report, snapshot.wide_vertices);
    if let Some(clips) = snapshot.clips {
        report["clips"] = json!(clips);
        if portable {
            // Packaging doesn't select a clip. Keep the singleton receipt
            // unchanged, but never advertise a default for a multi-clip rig.
            let report = report.as_object_mut().expect("constructed object receipt");
            report.remove("animation");
            report.remove("keys");
        }
    }
    let output_bytes = match op {
        Operation::Import => {
            drop(snapshot.scene);
            let prefix = if snapshot.wide_vertices == [0, 0] {
                PREFIX
            } else {
                PREFIX_WIDE
            };
            let size = prefix.len() + asset.len().div_ceil(3) * 4 + SUFFIX.len();
            if size > MAX_SCENE_BYTES {
                return Err(error("budget_exceeded", "--out", "project exceeds 2 MiB"));
            }
            destination.publish_with(
                &descriptors,
                |staged| {
                    let mut writer = BufWriter::new(staged);
                    write!(
                        writer,
                        "{prefix}{}{SUFFIX}",
                        Base64Display::new(&asset, &STANDARD)
                    )
                    .map_err(io)?;
                    writer.flush().map_err(io)?;
                    Ok(size)
                },
                verify,
            )?;
            size
        }
        Operation::Sample => {
            let [lo, hi] = snapshot.sample_interval;
            report["key"] = json!((lo == hi).then_some(lo));
            report["interval"] = json!([lo, hi]);
            report["time_seconds"] = json!(snapshot.sample_time);
            drop(asset);
            let newline = snapshot.compact < MAX_SCENE_BYTES;
            let size = snapshot.compact + usize::from(newline);
            destination.publish_with(
                &descriptors,
                |staged| {
                    let mut writer = BufWriter::new(staged);
                    serde_json::to_writer(&mut writer, &snapshot.scene).map_err(|e| {
                        error(
                            if e.is_io() {
                                "output_io"
                            } else {
                                "output_json"
                            },
                            "--out",
                            e,
                        )
                    })?;
                    if newline {
                        writer.write_all(b"\n").map_err(io)?;
                    }
                    writer.flush().map_err(io)?;
                    Ok(size)
                },
                verify,
            )?;
            size
        }
        Operation::Export => {
            drop(snapshot.scene);
            destination.publish_with(
                &descriptors,
                |staged| {
                    staged.write_all(&asset).map_err(io)?;
                    Ok(asset.len())
                },
                verify,
            )?;
            asset.len()
        }
    };
    report["output_bytes"] = json!(output_bytes);
    Ok(report.to_string())
}
