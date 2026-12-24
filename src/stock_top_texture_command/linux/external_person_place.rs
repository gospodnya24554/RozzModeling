//! One closed native CPU Walk capture in an authored finite place.
use super::{
    super::{
        super::{direct_path, has_literal_suffix, usage, DescriptorFiles, LocalLeaf, O_NONBLOCK},
        actor_placement::Translation,
        profile::{
            playback_cache::{ApngPoseSequence, DirectPreparedClip},
            DIRECT_MAX_INPUT,
        },
    },
    playback::{grid, Bounded},
};
use crate::{
    error,
    height_atlas::person_place::{self as place, Bounds, Place, HEIGHT, WIDTH},
    render::Renderer,
    scene::{Generated, Scene},
    Result,
};
use serde::Deserialize;
use serde_json::{json, value::RawValue};
use std::{
    io::{BufWriter, Write},
    path::Path,
};

#[path = "external_person_place_interior.rs"]
mod interior;

pub(super) const COMMAND: &str = "render-person-place";
const FRAMES: usize = 29;
const FPS: u16 = 24;
const MAX_SHOT: usize = 64 * 1024;
const MAX_OUTPUT: usize = 24 * 1024 * 1024;
const OUTDOOR_CONTEXT: usize = 8;
const ACTOR: usize = 40;

#[cfg(all(test, feature = "desktop"))]
type FrameObserver<'a> = dyn FnMut(usize, &Generated, &[u8], &[f32]) -> Result<()> + 'a;

struct Args<'a> {
    asset: &'a Path,
    scene: &'a Path,
    atlas: &'a Path,
    out: &'a Path,
}

impl<'a> Args<'a> {
    fn parse(args: &'a [String]) -> Result<Self> {
        let expected = || {
            usage(COMMAND, "expected --asset BO_TRAVEL.glb --scene SHOT.json --height-atlas MAP.rzhf --out NEW.png")
        };
        if args.len() != 8 {
            return Err(expected());
        }
        let (mut asset, mut scene, mut atlas, mut out) = (None, None, None, None);
        for [flag, value] in args.as_chunks::<2>().0 {
            let (slot, name, suffix) = match flag.as_str() {
                "--asset" => (&mut asset, "--asset", ".glb"),
                "--scene" => (&mut scene, "--scene", ".json"),
                "--height-atlas" => (&mut atlas, "--height-atlas", ".rzhf"),
                "--out" => (&mut out, "--out", ".png"),
                _ => return Err(expected()),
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
            asset: asset.ok_or_else(expected)?,
            scene: scene.ok_or_else(expected)?,
            atlas: atlas.ok_or_else(expected)?,
            out: out.ok_or_else(expected)?,
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Shot<'a> {
    version: u32,
    #[serde(borrow)]
    scene: &'a RawValue,
    actor_translation: [f64; 3],
    demand_targets: [[f32; 2]; 2],
    corridor_xz: [[f32; 2]; 2],
    floor_y: f32,
}

impl<'a> Shot<'a> {
    fn parse(bytes: &'a [u8]) -> Result<Self> {
        let invalid = |why| error("person_place_descriptor", "--scene", why);
        let text = std::str::from_utf8(bytes)
            .map_err(|why| error("person_place_descriptor", "--scene", why))?;
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        if !text.trim_start().starts_with('{') {
            return Err(invalid("expected one named v1 shot object"));
        }
        let shot: Self = serde_json::from_str(text)
            .map_err(|why| error("person_place_descriptor", "--scene", why))?;
        if shot.version != 1
            || !shot.scene.get().trim_start().starts_with('{')
            || !shot.floor_y.is_finite()
        {
            return Err(invalid(
                "expected a v1 shot with a named native scene and finite datum",
            ));
        }
        Ok(shot)
    }
}

fn checked_translation(xyz: [f64; 3]) -> Result<Translation> {
    let words = xyz.map(|v| v as f32);
    if xyz
        .iter()
        .zip(words)
        .any(|(&n, f)| !n.is_finite() || n.abs() > 32. || (n != 0. && f == 0.))
    {
        return Err(error(
            "person_place_translation",
            "actor_translation",
            "expected a finite representable XYZ inside +/-32 m",
        ));
    }
    Translation::from_words(words)
}

#[derive(Clone, Copy)]
struct FrameGuard {
    all: Bounds,
    corridor: Bounds,
    floor: f32,
    static_meshes: usize,
    source_flag: &'static str,
    bounds_failure: &'static str,
}

fn check_frame(world: &Generated, at: usize, guard: FrameGuard) -> Result<f32> {
    let bad = |code, reason| error(code, guard.source_flag, format!("frame {at}: {reason}"));
    if world.meshes.len() != guard.static_meshes + ACTOR {
        return Err(bad(
            "person_place_actor_scope",
            "expected forty actor primitives after the fixed place",
        ));
    }
    let mut min_shoe = f32::INFINITY;
    for (mesh, primitive) in world.meshes[guard.static_meshes..].iter().enumerate() {
        let sole_or_body = matches!(mesh, 3 | 14 | 18);
        let shoe = mesh == 3 || (14..=21).contains(&mesh);
        for row in &primitive.vertices {
            let p = row.position;
            if !guard.all.contains([p.x, p.z]) {
                return Err(bad("person_place_footprint", guard.bounds_failure));
            }
            if shoe && !guard.corridor.contains([p.x, p.z]) {
                return Err(bad(
                    "person_place_footprint",
                    "an authored shoe row leaves the checked level corridor",
                ));
            }
            if sole_or_body {
                min_shoe = min_shoe.min(p.y);
            }
        }
    }
    let clearance = min_shoe - guard.floor;
    if !(0. ..=0.002).contains(&clearance) {
        return Err(bad(
            "person_place_support",
            "original shoe support must remain at or within 2 mm above the exact datum",
        ));
    }
    Ok(clearance)
}

struct Frames {
    intervals: Vec<[usize; 2]>,
    support_clearance_m: Vec<f32>,
}

fn encode<const N: usize>(
    sink: impl Write,
    mut sequence: ApngPoseSequence<'_, '_, N>,
    guard: FrameGuard,
    #[cfg(all(test, feature = "desktop"))] mut observe: Option<&mut FrameObserver<'_>>,
) -> Result<Frames> {
    let (camera, _) = sequence.view();
    let mut renderer = Renderer::new();
    #[cfg(all(test, feature = "desktop"))]
    if observe.is_some() {
        renderer.enable_replay_phases();
    }
    let mut rgb = vec![0; (WIDTH * HEIGHT * 3) as usize];
    let mut frames = Frames {
        intervals: Vec::with_capacity(FRAMES),
        support_clearance_m: Vec::with_capacity(FRAMES),
    };
    let png_error = |why| error("person_place_png", "--out", why);
    let mut encoder = png::Encoder::new(sink, WIDTH, HEIGHT);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    encoder.set_animated(FRAMES as u32, 1).map_err(png_error)?;
    encoder.set_frame_delay(1, FPS).map_err(png_error)?;
    encoder
        .set_dispose_op(png::DisposeOp::None)
        .map_err(png_error)?;
    encoder
        .set_blend_op(png::BlendOp::Source)
        .map_err(png_error)?;
    encoder.validate_sequence(true);
    let mut writer = encoder.write_header().map_err(png_error)?;
    while let Some((world, interval)) = sequence.next_frame(
        #[cfg(all(test, feature = "desktop"))]
        [renderer.memory_bytes(), rgb.capacity()],
    )? {
        let frame = frames.intervals.len();
        frames
            .support_clearance_m
            .push(check_frame(world, frame, guard)?);
        let packed = renderer
            .render(world, &camera, WIDTH, HEIGHT)
            .map_err(|why| error("render", "--out", why))?;
        for (src, dst) in packed.iter().zip(rgb.as_chunks_mut::<3>().0) {
            dst.copy_from_slice(&src.to_be_bytes()[1..]);
        }
        #[cfg(all(test, feature = "desktop"))]
        if let Some(observe) = observe.as_mut() {
            observe(frame, world, &rgb, renderer.replay_frame().1)?;
        }
        writer.write_image_data(&rgb).map_err(png_error)?;
        frames.intervals.push(interval);
    }
    if frames.intervals.len() != FRAMES {
        return Err(error(
            "person_place_clock",
            "--asset",
            "incomplete authored Walk grid",
        ));
    }
    writer.finish().map_err(png_error)?;
    Ok(frames)
}

struct Walk<'a> {
    clip: DirectPreparedClip<'a>,
    times: Vec<f64>,
    end: f64,
}

impl<'a> Walk<'a> {
    fn open(bytes: &'a [u8]) -> Result<Self> {
        let clip = DirectPreparedClip::from_person_place_bo(bytes)?;
        let times = grid(&clip, FPS)?;
        let (start, end) = clip.extent();
        if times.len() != FRAMES || start != 0. || times[FRAMES - 1] >= end {
            return Err(error(
                "person_place_clock",
                "--asset",
                "expected 29 grid frames before the authored end",
            ));
        }
        Ok(Self { clip, times, end })
    }
}

struct RenderShot {
    world: Generated,
    translation: Translation,
    guard: FrameGuard,
}

/// One authored pose arena, one CPU renderer/encoder, and one atomic
/// destination for either static context provider. No rendering in a provider.
fn publish_walk(
    walk: &Walk<'_>,
    shot: RenderShot,
    output: &LocalLeaf<'_>,
    descriptors: &DescriptorFiles,
    before_link: impl FnOnce() -> Result<()>,
    #[cfg(all(test, feature = "desktop"))] observe: Option<&mut FrameObserver<'_>>,
) -> Result<(Frames, usize)> {
    let (camera, light) = (shot.world.camera, shot.world.light);
    let sequence = ApngPoseSequence::new(&walk.clip, &walk.times, |_| (camera, light))?
        .placed(shot.translation)?
        .with_static_place(shot.world)?;
    let mut saved = None;
    output.publish_with(
        descriptors,
        |staged| {
            let mut sink = Bounded {
                inner: BufWriter::new(staged),
                max: MAX_OUTPUT,
                written: 0,
                refused: false,
            };
            let frames = encode(
                &mut sink,
                sequence,
                shot.guard,
                #[cfg(all(test, feature = "desktop"))]
                observe,
            );
            if sink.refused {
                return Err(error(
                    "person_place_output_budget",
                    "--out",
                    "APNG exceeds 24 MiB",
                ));
            }
            let frames = frames?;
            sink.flush()
                .map_err(|why| error("output_io", "--out", why))?;
            saved = Some((frames, sink.written));
            Ok(sink.written)
        },
        before_link,
    )?;
    Ok(saved.expect("published complete frames"))
}

pub(super) fn run(args: &[String]) -> Result<String> {
    run_with(
        args,
        || Ok(()),
        #[cfg(all(test, feature = "desktop"))]
        None,
    )
}

fn run_with(
    args: &[String],
    before_link: impl FnOnce() -> Result<()>,
    #[cfg(all(test, feature = "desktop"))] observe: Option<&mut FrameObserver<'_>>,
) -> Result<String> {
    if args
        .as_chunks::<2>()
        .0
        .iter()
        .any(|[flag, _]| flag == interior::FLAG)
    {
        return interior::run_with(
            args,
            before_link,
            #[cfg(all(test, feature = "desktop"))]
            observe,
        );
    }
    let args = Args::parse(args)?;
    let output = LocalLeaf::pin(args.out, "--out")?;
    output.check_new()?;
    let descriptors = DescriptorFiles::open()
        .map_err(|why| error("person_place_descriptor_support", COMMAND, why))?;
    let actor_leaf = LocalLeaf::pin(args.asset, "--asset")?;
    let scene_leaf = LocalLeaf::pin(args.scene, "--scene")?;
    let atlas_leaf = LocalLeaf::pin(args.atlas, "--height-atlas")?;
    let actor_input = actor_leaf.read_pinned(&descriptors, DIRECT_MAX_INPUT)?;
    let scene_input = scene_leaf.read_pinned(&descriptors, MAX_SHOT)?;
    let atlas_io = |why| error("input_io", "--height-atlas", why);
    let atlas_inode = atlas_leaf.path_handle().map_err(atlas_io)?;
    let atlas_stamp = atlas_leaf.regular_stamp(&atlas_inode)?;
    let atlas_file = descriptors
        .reopen(&atlas_inode, O_NONBLOCK)
        .map_err(atlas_io)?;
    atlas_leaf.verify_snapshot(&atlas_file, atlas_stamp, atlas_stamp.len as usize)?;

    let shot = Shot::parse(&scene_input.bytes)?;
    let translation = checked_translation(shot.actor_translation)?;
    let corridor = Bounds::checked(shot.corridor_xz)?;
    let scene: Scene = serde_json::from_str(shot.scene.get())
        .map_err(|why| error("invalid_json", "--scene", why))?;
    let walk = Walk::open(&actor_input.bytes)?;
    let Place {
        world,
        union_bounds,
        union_tiles,
        landmark_ids,
        demands,
        startup_header_bytes,
        positioned_reads,
        logical_bytes,
        pin,
    } = place::stage(
        &scene,
        args.atlas,
        atlas_file,
        shot.demand_targets,
        corridor,
        shot.floor_y,
    )?;
    let (camera, light) = (world.camera, world.light);
    let (frames, bytes) = publish_walk(
        &walk,
        RenderShot {
            world,
            translation,
            guard: FrameGuard {
                all: union_bounds,
                corridor,
                floor: shot.floor_y,
                static_meshes: OUTDOOR_CONTEXT,
                source_flag: "--scene",
                bounds_failure: "actor geometry leaves the admitted terrain union",
            },
        },
        &output,
        &descriptors,
        || {
            before_link()?;
            actor_leaf
                .verify_snapshot(
                    &actor_input.file,
                    actor_input.stamp,
                    actor_input.bytes.len(),
                )
                .map_err(|_| actor_leaf.changed())?;
            scene_leaf
                .verify_snapshot(
                    &scene_input.file,
                    scene_input.stamp,
                    scene_input.bytes.len(),
                )
                .map_err(|_| scene_leaf.changed())?;
            atlas_leaf
                .verify_snapshot(&atlas_inode, atlas_stamp, atlas_stamp.len as usize)
                .map_err(|_| atlas_leaf.changed())?;
            pin.check()
        },
        #[cfg(all(test, feature = "desktop"))]
        observe,
    )?;
    Ok(json!({
        "ok": true, "command": COMMAND, "scope": "r2_bo_travel_finite_place_v1",
        "backend": "software", "animation": "Walk", "camera": camera, "light": light,
        "actor_translation": translation.words(), "floor_y": shot.floor_y,
        "width": WIDTH, "height": HEIGHT, "fps": FPS, "plays": 1,
        "frames": frames.intervals.len(), "authored_end_seconds": walk.end,
        "times_seconds": walk.times, "intervals": frames.intervals,
        "support_clearance_m": frames.support_clearance_m,
        "packets": demands, "union_tiles": union_tiles, "landmark_ids": landmark_ids,
        "meshes": {"terrain": 6, "landmarks": 2, "actor": ACTOR},
        "atlas_startup_header_bytes": startup_header_bytes,
        "atlas_positioned_reads": positioned_reads, "atlas_logical_bytes": logical_bytes,
        "render_world_draws": FRAMES, "renderers": 1, "output_bytes": bytes, "out": args.out
    })
    .to_string())
}

#[cfg(all(test, feature = "desktop"))]
#[path = "external_person_place_tests.rs"]
mod tests;
