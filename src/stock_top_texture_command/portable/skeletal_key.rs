//! Authored-key static snapshot. Both hosts use the same parser, evaluator and publication checks.
use super::{
    checked_descriptors, direct_path, has_literal_suffix, profile, usage, LocalLeaf, PinnedInput,
};
use crate::{error, scene::MAX_SCENE_BYTES, Result};
use profile::WeightMode;
use serde_json::json;
use std::{
    io::{BufWriter, Write},
    path::Path,
};

const COMMAND: &str = "import-skeletal-snapshot";
const BLEND_FLAG: &str = "--blend-two-weights";

struct Args<'a> {
    asset: &'a Path,
    key: usize,
    out: &'a Path,
    weights: WeightMode,
}

impl<'a> Args<'a> {
    fn parse(args: &'a [String]) -> Result<Self> {
        // Only accept the extra flag between complete pairs. A flag-like
        // argument in the legacy six words is still an ordinary value.
        let (args, weights) = match args {
            [a, b, c, d, e, f] => ([a, b, c, d, e, f], WeightMode::Rigid),
            [flag, a, b, c, d, e, f] if flag == BLEND_FLAG => {
                ([a, b, c, d, e, f], WeightMode::BlendTwo)
            }
            [a, b, flag, c, d, e, f] if flag == BLEND_FLAG => {
                ([a, b, c, d, e, f], WeightMode::BlendTwo)
            }
            [a, b, c, d, flag, e, f] if flag == BLEND_FLAG => {
                ([a, b, c, d, e, f], WeightMode::BlendTwo)
            }
            [a, b, c, d, e, f, flag] if flag == BLEND_FLAG => {
                ([a, b, c, d, e, f], WeightMode::BlendTwo)
            }
            _ => {
                return Err(usage(
                    COMMAND,
                    "expected --asset FILE.glb --key N --out NEW.scene.json",
                ))
            }
        };
        let (mut asset, mut key, mut out) = (None, None, None);
        for &[flag, value] in args.as_chunks::<2>().0 {
            if flag == "--key" {
                if key.is_some() {
                    return Err(usage("--key", "duplicate option"));
                }
                key = Some(
                    value
                        .parse::<usize>()
                        .ok()
                        .filter(|_| value.bytes().all(|v| v.is_ascii_digit()))
                        .ok_or_else(|| {
                            usage("--key", "expected a nonnegative authored key ordinal")
                        })?,
                );
                continue;
            }
            let (slot, name, suffix) = match flag.as_str() {
                "--asset" => (&mut asset, "--asset", ".glb"),
                "--out" => (&mut out, "--out", ".scene.json"),
                _ => return Err(usage(COMMAND, "expected only --asset, --key and --out")),
            };
            if slot.is_some() {
                return Err(usage(name, "duplicate option"));
            }
            let path = direct_path(value, name)?;
            if value.starts_with("--") || !has_literal_suffix(path, value, suffix) {
                return Err(usage(
                    name,
                    "expected a direct local path with the required suffix",
                ));
            }
            *slot = Some(path);
        }
        Ok(Self {
            asset: asset.ok_or_else(|| usage("--asset", "provide one local .glb"))?,
            key: key.ok_or_else(|| usage("--key", "provide an authored key ordinal"))?,
            out: out.ok_or_else(|| usage("--out", "provide a new .scene.json"))?,
            weights,
        })
    }
}

pub(in crate::stock_top_texture_command) fn run(args: &[String]) -> Result<String> {
    run_with(args, || Ok(()))
}

pub(super) fn run_with(
    args: &[String],
    before_link: impl FnOnce() -> Result<()>,
) -> Result<String> {
    let args = Args::parse(args)?;
    let destination = LocalLeaf::pin(args.out, "--out")?;
    destination.check_new()?;
    let descriptors = checked_descriptors("skeletal_snapshot_descriptor_support", COMMAND)?;
    let source = LocalLeaf::pin(args.asset, "--asset")?;
    let PinnedInput { bytes, file, stamp } =
        source.read_pinned(&descriptors, profile::MAX_INPUT)?;
    let input_bytes = bytes.len();
    let snapshot = profile::prepare(&bytes, args.key, args.weights)?;
    drop(bytes);

    let newline = snapshot.compact < MAX_SCENE_BYTES;
    let output_bytes = snapshot.compact + usize::from(newline);
    destination.publish_with(
        &descriptors,
        |staged| {
            let mut writer = BufWriter::new(staged);
            serde_json::to_writer(&mut writer, &snapshot.scene).map_err(|why| {
                error(
                    if why.is_io() {
                        "output_io"
                    } else {
                        "output_json"
                    },
                    "--out",
                    why,
                )
            })?;
            let io = |why| error("output_io", "--out", why);
            if newline {
                writer.write_all(b"\n").map_err(io)?;
            }
            writer.flush().map_err(io)?;
            Ok(output_bytes)
        },
        || {
            before_link()?;
            source
                .verify_snapshot(&file, stamp, input_bytes)
                .map_err(|_| source.changed())
        },
    )?;
    let mut receipt = json!({
        "ok": true, "command": COMMAND, "scope": "static_skeletal_key",
        "animation": snapshot.animation, "key": args.key, "time_seconds": snapshot.time,
        "keys": snapshot.keys, "joints": snapshot.joints, "vertices": snapshot.vertices,
        "triangles": snapshot.triangles, "rig_saved": false, "animation_saved": false,
        "out": args.out, "output_bytes": output_bytes
    });
    if args.weights == WeightMode::BlendTwo {
        receipt["scope"] = json!("static_skeletal_key_blend_two_weights");
        receipt["blended_vertices"] = json!(snapshot.blended_vertices);
    }
    Ok(receipt.to_string())
}
