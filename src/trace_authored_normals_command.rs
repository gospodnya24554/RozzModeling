//! The historical guarded output alias uses the canonical tracer as well.
use crate::{
    error, geometry, ms, output,
    scene::{Scene, SceneError},
    stock_top_texture_command::TraceFiles,
    trace::{
        self,
        authored_normals::{self, FLAG, PROFILE},
        TraceError, Tracer,
    },
    trace_options, Options, Result, TraceFormat,
};
use serde_json::json;
use std::{collections::BTreeSet, time::Instant};

pub(crate) fn check_flags(opts: &Options<'_>, seen: &BTreeSet<&str>) -> Result<()> {
    if opts.scene.is_none()
        || !seen.contains("--scene")
        || seen.iter().any(|flag| {
            !matches!(
                *flag,
                FLAG | "--scene"
                    | "--out"
                    | "--width"
                    | "--height"
                    | "--samples"
                    | "--seed"
                    | "--sky-strength"
                    | "--sun-angle"
                    | "--exposure"
                    | "--hdr"
                    | "--exr"
                    | "--denoise"
                    | "--adaptive-error"
                    | "--lens-radius"
                    | "--focus-distance"
                    | trace::LINEAR_BASE_COLOR_FLAG
            )
        })
    {
        return Err(trace_error(TraceError::AuthoredNormalSettings, false));
    }
    Ok(())
}

pub(super) fn trace_error(e: TraceError, frame: bool) -> SceneError {
    match e {
        TraceError::AuthoredNormalScope | TraceError::DoubleSided | TraceError::VertexColor => {
            error("trace_normal_scope", "geometry", e)
        }
        TraceError::AuthoredNormalSettings => error("trace_normal_settings", FLAG, e),
        TraceError::AuthoredNormalFrame => error("trace_normal_frame", "geometry", e),
        TraceError::AuthoredNormalLimit => error(
            "trace_normal_limit",
            if frame { "frame" } else { "geometry" },
            e,
        ),
        _ if frame => error("trace_image", "frame", e),
        _ => error("trace_scene", "geometry", e),
    }
}

pub(crate) fn run(opts: &Options<'_>) -> Result<String> {
    let source = opts
        .scene
        .ok_or_else(|| trace_error(TraceError::AuthoredNormalSettings, false))?;
    let out = opts.destination()?;
    let options = trace_options(opts);
    let files = TraceFiles::open(source, out)?;
    let bytes = files.scene_bytes();
    let text = std::str::from_utf8(bytes).map_err(|why| error("input_encoding", "--scene", why))?;
    let scene = Scene::parse(text.strip_prefix('\u{feff}').unwrap_or(text))?;
    if scene.objects.iter().any(|o| o.normal_texture.is_some()) {
        authored_normals::check_settings(&options).map_err(|why| trace_error(why, true))?;
        authored_normals::check_scene(&scene).map_err(|why| trace_error(why, false))?;
    }
    trace::masked::preflight(&scene, &options, false).map_err(crate::mask_trace_error)?;
    let start = Instant::now();
    let (world, owners) = if scene.trace_media.is_some() {
        let (world, owners) = scene.generate_for_system_trace()?;
        (world, Some(owners))
    } else {
        (scene.generate()?, None)
    };
    let generation_ms = ms(start.elapsed());
    let at = Instant::now();
    let tracer = owners
        .as_deref()
        .map_or_else(
            || Tracer::new(&world),
            |owners| Tracer::new_system(&world, &scene, owners),
        )
        .map_err(|why| trace_error(why, false))?;
    drop(scene);
    let bvh_build_ms = ms(at.elapsed());
    let geometry = geometry(&world);
    let camera = world.camera;
    drop(world);
    let tracer_bytes = tracer.memory_bytes();
    let at = Instant::now();
    let encode_error = |why| error("output_io", "--out", why);
    let (render_ms, encode_ms, traced_samples, output_bytes, mask_bvh_visits) = match opts
        .trace_format
    {
        TraceFormat::Png => {
            let frame = tracer
                .render_with(&camera, options)
                .map_err(|why| trace_error(why, true))?;
            let render_ms = ms(at.elapsed());
            drop(tracer);
            let start = Instant::now();
            let bytes = files.publish(|f| {
                output::encode_png(f, opts.width, opts.height, &frame.pixels).map_err(encode_error)
            })?;
            (
                render_ms,
                ms(start.elapsed()),
                frame.traced_samples,
                bytes,
                frame.mask_bvh_visits,
            )
        }
        format => {
            let frame = tracer
                .render_hdr(&camera, options)
                .map_err(|why| trace_error(why, true))?;
            let render_ms = ms(at.elapsed());
            drop(tracer);
            let start = Instant::now();
            let bytes = files.publish(|f| {
                let (w, h, p) = (opts.width, opts.height, &frame.pixels);
                match format {
                    TraceFormat::Hdr => trace::hdr_writer(w, h, p).map_err(encode_error)?(f),
                    TraceFormat::Exr => trace::exr_writer(w, h, p).map_err(encode_error)?(f),
                    TraceFormat::Png => unreachable!(),
                }
                .map_err(encode_error)
            })?;
            (
                render_ms,
                ms(start.elapsed()),
                frame.traced_samples,
                bytes,
                frame.mask_bvh_visits,
            )
        }
    };
    let mut report = json!({
        "ok": true, "command": "trace", "out": out, "output_bytes": output_bytes, "geometry": geometry,
        "generation_ms": generation_ms, "backend": "path_trace_cpu", "trace_pipeline":"unified_cpu", "width": opts.width, "height": opts.height, "samples": opts.samples,
        "denoise": opts.denoise, "seed": opts.seed, "format": opts.trace_format.output().0, "traced_samples": traced_samples,
        "bvh_build_ms": bvh_build_ms, "render_ms": render_ms, "encode_ms": encode_ms,
        "tracer_bytes": tracer_bytes, "rss_bytes": output::rss_bytes(), "trace_profile": PROFILE
    });
    if let Some(visits) = mask_bvh_visits {
        report["mask_bvh_visits"] = json!(visits);
    }
    Ok(report.to_string())
}
