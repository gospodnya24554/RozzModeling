//! Sealed external rig playback to one standard, guarded animated PNG.
use super::super::actor_placement::Translation;
use super::{
    clip_arity, clip_value, direct_path, has_literal_suffix,
    profile::{
        playback_cache::{ApngPoseSequence, Pose, PreparedClip},
        DirectLayout, DIRECT_MAX_INPUT,
    },
    report_wide, usage, DescriptorFiles, LocalLeaf, PinnedInput,
};
use crate::{
    error,
    import::ImportReport,
    render::Renderer,
    scene::{Camera, Light, Scene},
    Result, SceneError,
};
use serde_json::json;
use std::{
    io::{self, Write},
    path::Path,
};

#[cfg(all(test, feature = "desktop"))]
use super::profile::playback_cache::buffer_tests as probe;

pub(super) const COMMAND: &str = "play-external-rig";
const MAX_FRAMES: usize = 64;
const MAX_EDGE: u32 = 640;
const MAX_AREA: u32 = 230_400;
const MAX_OUTPUT: usize = 48 * 1024 * 1024;

// The Linux envelope and placed actor have distinct admission rules. Neither
// loader is compiled into the Windows playback command.
#[cfg(not(windows))]
#[path = "linux/rig_playback_companions.rs"]
mod companions;

#[derive(Clone, Copy)]
enum InputKind {
    Asset,
    #[cfg(not(windows))]
    Companion(companions::Kind),
}

struct Input<'a> {
    path: &'a Path,
    flag: &'static str,
    limit: usize,
    kind: InputKind,
}
impl<'a> Input<'a> {
    fn select(path: &'a Path, direct: bool, actor: bool) -> Result<Self> {
        if direct && !actor {
            return Ok(Self {
                path,
                flag: "--asset",
                limit: DIRECT_MAX_INPUT,
                kind: InputKind::Asset,
            });
        }
        #[cfg(not(windows))]
        {
            let (kind, flag, limit) = companions::select(actor);
            Ok(Self {
                path,
                flag,
                limit,
                kind: InputKind::Companion(kind),
            })
        }
        #[cfg(windows)]
        Err(error(
            "external_rig_platform",
            COMMAND,
            "only direct --asset playback is supported on local Windows NTFS",
        ))
    }
}
pub(super) const ACTOR_FLAG: &str = "--actor-project";

struct Args<'a> {
    input: Input<'a>,
    out: &'a Path,
    fps: u16,
    width: u32,
    height: u32,
    clip: Option<&'a str>,
}
impl<'a> Args<'a> {
    fn parse(args: &'a [String]) -> Result<Self> {
        let actor = args
            .as_chunks::<2>()
            .0
            .iter()
            .any(|pair| pair[0] == ACTOR_FLAG);
        let direct = actor
            || args
                .as_chunks::<2>()
                .0
                .iter()
                .any(|pair| pair[0] == "--asset");
        let expected = || {
            usage(
                COMMAND,
                if actor {
                    "expected --actor-project FILE.rzactor --clip Walk|Run --fps N --width W --height H --out NEW.png"
                } else if direct {
                    "expected --asset FILE.glb --clip NAME --fps N --width W --height H --out NEW.png"
                } else {
                    "expected --scene FILE.rig.scene.json --fps N --width W --height H --out NEW.png"
                },
            )
        };
        if direct && !matches!(args.len(), 10 | 12) || !direct && !clip_arity(args, 10) {
            return Err(expected());
        }
        let (mut input, mut out, mut fps, mut width, mut height) = (None, None, None, None, None);
        let mut clip = None;
        for [flag, value] in args.as_chunks::<2>().0 {
            let (slot, flag, suffix) = match flag.as_str() {
                "--clip" => {
                    clip_value(&mut clip, value)?;
                    continue;
                }
                "--scene" if !direct => (&mut input, "--scene", ".rig.scene.json"),
                ACTOR_FLAG if actor => (&mut input, ACTOR_FLAG, ".rzactor"),
                "--asset" if direct && !actor => (&mut input, "--asset", ".glb"),
                "--out" => (&mut out, "--out", ".png"),
                "--fps" | "--width" | "--height" => {
                    let (slot, flag, max) = match flag.as_str() {
                        "--fps" => (&mut fps, "--fps", 60),
                        "--width" => (&mut width, "--width", MAX_EDGE),
                        _ => (&mut height, "--height", MAX_EDGE),
                    };
                    if slot.is_some() {
                        return Err(usage(flag, "duplicate option"));
                    }
                    *slot = Some(
                        value
                            .parse::<u32>()
                            .ok()
                            .filter(|v| {
                                (1..=max).contains(v) && value.bytes().all(|v| v.is_ascii_digit())
                            })
                            .ok_or_else(|| {
                                error(
                                    "external_playback_budget",
                                    flag,
                                    format!("expected integer 1..={max}"),
                                )
                            })?,
                    );
                    continue;
                }
                _ => return Err(expected()),
            };
            if slot.is_some() {
                return Err(usage(flag, "duplicate option"));
            }
            let path = direct_path(value, flag)?;
            if value.starts_with("--") || !has_literal_suffix(path, value, suffix) {
                return Err(usage(
                    flag,
                    "expected a direct local path with the required suffix",
                ));
            }
            *slot = Some(path);
        }
        let input = input.ok_or_else(expected)?;
        let args = Self {
            input: Input::select(input, direct, actor)?,
            out: out.ok_or_else(expected)?,
            fps: fps.ok_or_else(expected)? as u16,
            width: width.ok_or_else(expected)?,
            height: height.ok_or_else(expected)?,
            clip,
        };
        if args.width * args.height > MAX_AREA {
            return Err(error(
                "external_playback_budget",
                "--width",
                "frame area exceeds 230400 pixels",
            ));
        }
        if direct && args.clip.is_none() {
            return Err(error(
                "external_rig_clip",
                "--clip",
                "select one exact authored clip name",
            ));
        }
        Ok(args)
    }
}

pub(super) fn grid<const N: usize>(clip: &PreparedClip<'_, N>, fps: u16) -> Result<Vec<f64>> {
    let (start, end) = clip.extent();
    let mut times = Vec::with_capacity(MAX_FRAMES);
    for frame in 0..=MAX_FRAMES {
        let at = start + frame as f64 / f64::from(fps);
        if at > end {
            break;
        }
        if frame == MAX_FRAMES {
            return Err(error(
                "external_playback_budget",
                "--fps",
                "clip grid exceeds 64 frames",
            ));
        }
        if times.last().is_some_and(|&last| at <= last) {
            return Err(error(
                "external_playback_grid",
                "--fps",
                "clip time cannot represent this increasing grid",
            ));
        }
        times.push(at);
    }
    if times.len() < 2 {
        return Err(error(
            "external_playback_grid",
            "--fps",
            "clip grid needs at least two frames",
        ));
    }
    Ok(times)
}

pub(super) struct Bounded<W> {
    pub(super) inner: W,
    pub(super) max: usize,
    pub(super) written: usize,
    pub(super) refused: bool,
}
impl<W: Write> Write for Bounded<W> {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if self.refused || data.len() > self.max - self.written {
            self.refused = true;
            return Err(io::Error::other("APNG output cap"));
        }
        let n = self.inner.write(data)?;
        self.written += n;
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

struct Rendered {
    camera: Camera,
    light: Light,
    intervals: Vec<[usize; 2]>,
    renderer_bytes: usize,
}

pub(super) fn first_view<const N: usize>(
    clip: &PreparedClip<'_, N>,
    pose: &Pose,
) -> (Camera, Light) {
    let mut scene = Scene::demo();
    crate::frame_import(
        &mut scene,
        &ImportReport {
            objects: pose.meshes.len(),
            vertices: clip.vertices(),
            triangles: clip.triangles(),
            min: pose.min.to_array(),
            max: pose.max.to_array(),
            warnings: Vec::new(),
        },
    );
    (scene.camera, scene.light)
}

fn png_error(why: png::EncodingError) -> SceneError {
    error("external_playback_png", "--out", why)
}

fn render_apng<const N: usize>(
    sink: impl Write,
    clip: &PreparedClip<'_, N>,
    times: &[f64],
    args: &Args<'_>,
    placement: Option<Translation>,
) -> Result<Rendered> {
    let sequence = ApngPoseSequence::new(clip, times, |pose| first_view(clip, pose))?;
    let mut sequence = match placement {
        Some(placement) => sequence.placed(placement)?,
        None => sequence,
    };
    let (camera, light) = sequence.view();
    let mut intervals = Vec::with_capacity(times.len());
    let mut renderer = Renderer::new();
    #[cfg(all(test, feature = "desktop"))]
    if probe::enabled() {
        renderer.enable_replay_phases();
    }
    let mut rgb = vec![0; (args.width * args.height * 3) as usize];

    let mut encoder = png::Encoder::new(sink, args.width, args.height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    encoder
        .set_animated(times.len() as u32, 1)
        .map_err(png_error)?;
    encoder.set_frame_delay(1, args.fps).map_err(png_error)?;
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
        intervals.push(interval);
        #[cfg(all(test, feature = "desktop"))]
        let raster_start = probe::clock();
        let pixels = renderer
            .render(world, &camera, args.width, args.height)
            .map_err(|why| error("render", "--out", why))?;
        #[cfg(all(test, feature = "desktop"))]
        let raster_elapsed = raster_start.map(|clock| clock.elapsed());
        for (src, dst) in pixels.iter().zip(rgb.as_chunks_mut::<3>().0) {
            dst.copy_from_slice(&src.to_be_bytes()[1..]);
        }
        // The locked Writer completes/propagates each compressed frame here.
        // No animation-sized compressed buffer or best-effort stream footer.
        #[cfg(all(test, feature = "desktop"))]
        probe::raster_done(&world.meshes, &renderer, &rgb, raster_elapsed);
        writer.write_image_data(&rgb).map_err(png_error)?;
    }
    writer.finish().map_err(png_error)?;
    Ok(Rendered {
        camera,
        light,
        intervals,
        renderer_bytes: renderer.memory_bytes(),
    })
}

pub(super) fn run(args: &[String]) -> Result<String> {
    run_with(args, MAX_OUTPUT, || Ok(()))
}

fn run_with(
    args: &[String],
    output_limit: usize,
    before_link: impl FnOnce() -> Result<()>,
) -> Result<String> {
    let args = Args::parse(args)?;
    let out = LocalLeaf::pin(args.out, "--out")?;
    out.check_new()?;
    let source = LocalLeaf::pin(args.input.path, args.input.flag)?;
    #[cfg(not(windows))]
    let descriptors = DescriptorFiles::open()
        .map_err(|why| error("external_rig_descriptor_support", COMMAND, why))?;
    #[cfg(windows)]
    let descriptors = DescriptorFiles;
    let PinnedInput { bytes, file, stamp } = source.read_pinned(&descriptors, args.input.limit)?;
    let input_bytes = bytes.len();
    let output = Output {
        leaf: &out,
        descriptors: &descriptors,
        limit: output_limit,
    };
    let verify = || {
        before_link()?;
        source
            .verify_snapshot(&file, stamp, input_bytes)
            .map_err(|_| source.changed())
    };
    match args.input.kind {
        InputKind::Asset => {
            let name = args
                .clip
                .expect("direct playback requires an authored clip name");
            let (clip, layout) = PreparedClip::from_glb(&bytes, name)?;
            publish_sequence(
                &args,
                output,
                clip,
                input_bytes,
                Some((layout, None)),
                verify,
            )
        }
        #[cfg(not(windows))]
        InputKind::Companion(kind) => companions::publish(kind, &args, output, bytes, verify),
    }
}

struct Output<'borrow, 'path> {
    leaf: &'borrow LocalLeaf<'path>,
    descriptors: &'borrow DescriptorFiles,
    limit: usize,
}

fn publish_sequence<const N: usize>(
    args: &Args<'_>,
    output: Output<'_, '_>,
    clip: PreparedClip<'_, N>,
    input_bytes: usize,
    direct: Option<(DirectLayout, Option<Translation>)>,
    verify: impl FnOnce() -> Result<()>,
) -> Result<String> {
    let times = grid(&clip, args.fps)?;
    let placement = direct.as_ref().and_then(|(_, translation)| *translation);
    let mut finished = None;
    output.leaf.publish_with(
        output.descriptors,
        |staged| {
            let mut sink = Bounded {
                inner: staged,
                max: output.limit,
                written: 0,
                refused: false,
            };
            let rendered = render_apng(&mut sink, &clip, &times, args, placement);
            if sink.refused {
                return Err(error(
                    "external_playback_budget",
                    "--out",
                    "APNG exceeds its output byte cap",
                ));
            }
            finished = Some((rendered?, sink.written));
            Ok(sink.written)
        },
        verify,
    )?;
    let (rendered, output_bytes) =
        finished.expect("successful publication wrote a complete sequence");
    let mut report = json!({
        "ok": true, "command":COMMAND,
        "scope":if placement.is_some() {"external_actor_project_apng"} else if direct.is_some() {"external_rig_direct_apng"} else {"external_rig_apng"},
        "backend":"software",
        "animation":clip.animation, "joints":clip.joints(), "keys":clip.keys(),
        "vertices":clip.vertices(), "triangles":clip.triangles(), "blended_vertices":clip.blended_vertices,
        "frames":times.len(), "fps":args.fps, "width":args.width, "height":args.height, "plays":1,
        "times_seconds":times, "intervals":rendered.intervals,
        "camera":rendered.camera, "light":rendered.light, "renderer_buffer_bytes":rendered.renderer_bytes,
        "work": {"profile_parses":1, "timeline_rows_validated":clip.validated_timeline_rows,
            "track_rows_validated":clip.validated_track_rows, "vertex_rows_validated":clip.vertices(),
            "bind_rows_validated":clip.joints(), "index_rows_validated":clip.triangles()*3,
            "renderers":1},
        "out":args.out, "output_bytes":output_bytes,
    });
    let work = &mut report["work"];
    if let Some((layout, placement)) = direct {
        work["source_reads"] = json!(1);
        work["source_bytes"] = json!(input_bytes);
        work["base64_decodes"] = json!(0);
        if let Some(translation) = placement {
            report["translation"] = json!(translation.words());
        }
        report["nodes"] = json!(layout.nodes);
        report["primitives"] = json!(layout.mesh_root_order.len());
        report["material_slots"] = json!(layout.material_slots);
        report["material_order"] = json!(layout.material_order);
        report["mesh_root_order"] = json!(layout.mesh_root_order);
        report["accessors"] = json!(layout.accessors);
        report["buffer_views"] = json!(layout.views);
        report["weight_mode"] = json!("blend_four");
    } else {
        work["package_reads"] = json!(1);
        work["package_bytes"] = json!(input_bytes);
        work["base64_decodes"] = json!(1);
    }
    if let Some(order) = clip.material_order {
        report["primitives"] = json!(2);
        report["material_order"] = json!(order);
    }
    if let Some(roots) = clip.mesh_root_order {
        report["mesh_root_order"] = json!(roots);
    }
    let double_sided = clip.double_sided_primitives();
    if double_sided != 0 {
        report["double_sided_primitives"] = json!(double_sided);
    }
    let vertex_color_rows = clip.vertex_color_rows();
    if vertex_color_rows != 0 {
        report["vertex_color_rows"] = json!(vertex_color_rows);
    }
    report_wide(&mut report, clip.wide_vertices);
    if let Some(clips) = clip.clips {
        report["clips"] = json!(clips);
    }
    Ok(report.to_string())
}

#[cfg(all(test, feature = "desktop", not(windows)))]
#[path = "linux/external_rig_playback_tests.rs"]
mod tests;
