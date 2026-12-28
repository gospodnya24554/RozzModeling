//! Explicit finite native terrain contact; not a simulator or editor mode.
#[path = "terrain_placement/contact.rs"]
mod contact;

use super::{checked_descriptors, direct_path, has_literal_suffix, usage, LocalLeaf, PinnedInput};
use crate::{
    error,
    scene::{Geometry, Scene, MAX_SCENE_BYTES},
    Result,
};
use glam::Vec3;
use serde_json::json;
use std::{
    io::{BufWriter, Write},
    path::Path,
};

const COMMAND: &str = "place-on-terrain";
const MAX_CLEARANCE: f32 = 32.;
const MAX_COORD: f32 = 8192.;

struct Args<'a> {
    scene: &'a Path,
    terrain: &'a str,
    object: &'a str,
    x: f32,
    z: f32,
    clearance: f32,
    out: &'a Path,
}

impl<'a> Args<'a> {
    fn parse(args: &'a [String]) -> Result<Self> {
        let (pairs, tail) = args.as_chunks::<2>();
        if !tail.is_empty() || !(6..=7).contains(&pairs.len()) {
            return Err(usage(COMMAND, "provide --scene FILE.json --terrain ID --object ID --x X --z Z [--clearance M] --out NEW.scene.json"));
        }
        let (mut scene, mut terrain, mut object, mut x, mut z, mut clearance, mut out) =
            (None, None, None, None, None, None, None);
        for [flag, value] in pairs {
            match flag.as_str() {
                "--scene" => set(&mut scene, path(value, "--scene", ".json")?, "--scene")?,
                "--terrain" => set(&mut terrain, id(value, "--terrain")?, "--terrain")?,
                "--object" => set(&mut object, id(value, "--object")?, "--object")?,
                "--x" => set(&mut x, number(value, "--x", -MAX_COORD, MAX_COORD)?, "--x")?,
                "--z" => set(&mut z, number(value, "--z", -MAX_COORD, MAX_COORD)?, "--z")?,
                "--clearance" => set(
                    &mut clearance,
                    number(value, "--clearance", 0., MAX_CLEARANCE)?,
                    "--clearance",
                )?,
                "--out" => set(&mut out, path(value, "--out", ".scene.json")?, "--out")?,
                _ => return Err(usage(COMMAND, "unexpected placement option")),
            }
        }
        Ok(Self {
            scene: scene.ok_or_else(|| usage("--scene", "provide a native project"))?,
            terrain: terrain.ok_or_else(|| usage("--terrain", "provide an exact terrain ID"))?,
            object: object.ok_or_else(|| usage("--object", "provide an exact Box ID"))?,
            x: x.ok_or_else(|| usage("--x", "provide an authored X coordinate"))?,
            z: z.ok_or_else(|| usage("--z", "provide an authored Z coordinate"))?,
            clearance: clearance.unwrap_or(0.),
            out: out.ok_or_else(|| usage("--out", "provide a new .scene.json"))?,
        })
    }
}

fn set<T>(slot: &mut Option<T>, value: T, flag: &'static str) -> Result<()> {
    if slot.replace(value).is_some() {
        return Err(usage(flag, "duplicate option"));
    }
    Ok(())
}

fn path<'a>(value: &'a str, flag: &'static str, suffix: &'static str) -> Result<&'a Path> {
    let path = direct_path(value, flag)?;
    if value.starts_with("--") || !has_literal_suffix(path, value, suffix) {
        return Err(error(
            "usage",
            flag,
            format_args!("expected a direct local {suffix} filename"),
        ));
    }
    Ok(path)
}

fn id<'a>(value: &'a str, flag: &'static str) -> Result<&'a str> {
    if value.is_empty() {
        return Err(usage(flag, "expected an exact object ID"));
    }
    Ok(value)
}

fn number(value: &str, flag: &'static str, low: f32, high: f32) -> Result<f32> {
    value
        .parse::<f32>()
        .ok()
        .filter(|v| (low..=high).contains(v))
        .ok_or_else(|| {
            error(
                "usage",
                flag,
                format_args!("expected a finite f32 number in {low}..={high}"),
            )
        })
}

fn chosen(scene: &Scene, id: &str, flag: &'static str) -> Result<usize> {
    scene
        .objects
        .iter()
        .position(|o| o.id == id)
        .ok_or_else(|| error("unknown_id", flag, "object not found"))
}

fn round_up(n: f64) -> f32 {
    let rounded = n as f32;
    if f64::from(rounded) < n {
        rounded.next_up()
    } else {
        rounded
    }
}

fn box_height(y: f64, size_y: f32, clearance: f32) -> Result<(f32, f32)> {
    let half = size_y * 0.5;
    let desired_base = y + f64::from(clearance);
    // Compute the emitted, rounded f32 bottom as cuboid does. Round the
    // floor then the center upwards; verify again at the actual f32 base.
    let mut center = round_up(f64::from(round_up(desired_base)) + f64::from(half));
    if f64::from(center - half) < desired_base {
        center = center.next_up();
    }
    let base = center - half;
    if !(-MAX_COORD..=MAX_COORD).contains(&center)
        || !base.is_finite()
        || f64::from(base) < desired_base
    {
        return Err(error(
            "terrain_placement_precision",
            "--object",
            "contact cannot be represented within the native Box position bounds",
        ));
    }
    Ok((center, base))
}

pub(in super::super) fn run(args: &[String]) -> Result<String> {
    run_with(args, || Ok(()))
}

fn run_with(args: &[String], before_link: impl FnOnce() -> Result<()>) -> Result<String> {
    let args = Args::parse(args)?;
    let output = LocalLeaf::pin(args.out, "--out")?;
    output.check_new()?;
    let descriptors = checked_descriptors("terrain_placement_descriptor_support", COMMAND)?;
    let source = LocalLeaf::pin(args.scene, "--scene")?;
    let PinnedInput { bytes, file, stamp } = source.read_pinned(&descriptors, MAX_SCENE_BYTES)?;
    let input_bytes = bytes.len();
    let text =
        std::str::from_utf8(&bytes).map_err(|why| error("input_encoding", "--scene", why))?;
    let mut scene = Scene::parse(text.strip_prefix('\u{feff}').unwrap_or(text))?;
    drop(bytes);

    let terrain = chosen(&scene, args.terrain, "--terrain")?;
    let target = chosen(&scene, args.object, "--object")?;
    let Geometry::Terrain(terrain_desc) = &scene.objects[terrain].geometry else {
        return Err(error(
            "terrain_placement_scope",
            "--terrain",
            "select a direct finite native Terrain",
        ));
    };
    let Geometry::Box { size } = &scene.objects[target].geometry else {
        return Err(error(
            "terrain_placement_scope",
            "--object",
            "select a direct axis-aligned Box",
        ));
    };
    let (min_chunk, columns) = (terrain_desc.min_chunk, terrain_desc.chunks[0] as usize);
    // Use the ordinary tessellator and saved camera, including both its LOD
    // and seam topology. Copy only this one small terrain descriptor;
    // never re-generate unrelated geometry to sample the selected terrain.
    let terrain_only = Scene {
        version: scene.version,
        camera: scene.camera,
        light: scene.light,
        objects: vec![scene.objects[terrain].clone()],
        images: Vec::new(),
        stock_athletic_top: None,
        trace_media: None,
        point_lights: Vec::new(),
        glass: Vec::new(),
        instances: Vec::new(),
    };
    let generated = terrain_only.generate()?;
    let hit = contact::find(&generated.meshes, args.x, args.z)?;
    drop(generated);
    let [cx, cz] = [
        min_chunk[0] + (hit.mesh % columns) as i32,
        min_chunk[1] + (hit.mesh / columns) as i32,
    ];
    let (y, base) = box_height(hit.y, size.y, args.clearance)?;
    let position = Vec3::new(args.x, y, args.z);
    scene.objects[target].position = position;
    scene.validate()?;
    let compact = scene.compact_save_size()?;
    let newline = compact < MAX_SCENE_BYTES;
    let output_bytes = compact + usize::from(newline);
    output.publish_with(
        &descriptors,
        |staged| {
            let mut writer = BufWriter::new(staged);
            serde_json::to_writer(&mut writer, &scene).map_err(|why| {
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
    Ok(json!({
        "ok": true, "command": COMMAND, "scope":"finite_native_terrain_box_center",
        "terrain": args.terrain, "object": args.object, "position": position,
        "surface": {"height_y": hit.y, "chunk": [cx, cz], "mesh": hit.mesh,
                    "triangle": hit.triangle, "barycentric": hit.weights, "matches": hit.matches},
        "requested_clearance": args.clearance, "actual_base_y": base,
        "actual_clearance": f64::from(base) - hit.y,
        "out": args.out, "output_bytes": output_bytes
    })
    .to_string())
}

#[cfg(all(test, target_os = "linux", feature = "desktop"))]
#[path = "terrain_placement/tests.rs"]
mod tests;
