//! Bounded fixed-sample checkpoints over the shared CPU trace transport.
use crate::{
    error, mask_trace_error, output, read_json,
    scene::{Geometry, Scene, SceneError, MAX_SCENE_BYTES},
    trace::{
        available_workers, masked,
        progressive::{self, Profile},
        TraceError, TraceOptions,
    },
    Result,
};
use serde_json::json;
use std::{
    collections::HashSet,
    fs, io,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU8, Ordering},
    time::SystemTime,
};

struct Args<'a> {
    scene: &'a Path,
    out: &'a Path,
    preview: Option<&'a Path>,
    opaque_hint: bool,
    options: TraceOptions,
}

impl<'a> Args<'a> {
    fn parse(args: &'a [String]) -> Result<Self> {
        let mut scene = None;
        let mut out = None;
        let mut preview = None;
        let mut opaque_hint = false;
        let mut options = TraceOptions {
            width: 640,
            height: 360,
            samples: progressive::FINAL,
            ..TraceOptions::default()
        };
        let mut seen = HashSet::new();
        let mut it = args.iter().map(String::as_str);
        while let Some(flag) = it.next() {
            if !matches!(
                flag,
                "--scene"
                    | "--out"
                    | "--preview-dir"
                    | "--width"
                    | "--height"
                    | "--seed"
                    | "--denoise"
                    | "--opaque-base-color"
            ) {
                return Err(error(
                    "unsupported_progressive",
                    flag,
                    "expected --scene, --out, optional --preview-dir, --width, --height, --seed and --denoise",
                ));
            }
            if !seen.insert(flag) {
                return Err(error("usage", flag, "duplicate option"));
            }
            if flag == "--opaque-base-color" {
                opaque_hint = true;
                continue;
            }
            if flag == "--denoise" {
                options.denoise = true;
                continue;
            }
            let value = it
                .next()
                .filter(|s| !s.is_empty() && !s.starts_with("--"))
                .ok_or_else(|| error("usage", flag, "expected a value"))?;
            let bad_number = || error("usage", flag, "expected an unsigned integer");
            let as_number = || {
                if value.bytes().all(|b| b.is_ascii_digit()) {
                    Ok(value)
                } else {
                    Err(bad_number())
                }
            };
            match flag {
                "--scene" => scene = Some(Path::new(value)),
                "--out" => out = Some(Path::new(value)),
                "--preview-dir" => preview = Some(Path::new(value)),
                "--width" => options.width = as_number()?.parse().map_err(|_| bad_number())?,
                "--height" => options.height = as_number()?.parse().map_err(|_| bad_number())?,
                "--seed" => options.seed = as_number()?.parse().map_err(|_| bad_number())?,
                _ => unreachable!(),
            }
        }
        let scene =
            scene.ok_or_else(|| error("usage", "--scene", "provide a saved native scene"))?;
        let out = out.ok_or_else(|| error("usage", "--out", "provide a .png path"))?;
        if !out
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("png"))
        {
            return Err(error(
                "output_format",
                "--out",
                "progressive final requires .png",
            ));
        }
        if !progressive::bounded(options.width, options.height) {
            return Err(error(
                "progressive_budget",
                "--width/--height",
                "expected 1..=1024 per side and at most 262144 pixels",
            ));
        }
        Ok(Self {
            scene,
            out,
            preview,
            opaque_hint,
            options,
        })
    }
}

fn resolve_leaf(p: &Path) -> Result<PathBuf> {
    let leaf = p.file_name().ok_or_else(|| {
        error(
            "output_conflict",
            p.display(),
            "expected a named file or directory",
        )
    })?;
    let parent = p
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let parent = parent
        .canonicalize()
        .map_err(|e| error("output_io", p.display(), e))?;
    if !parent.is_dir() {
        return Err(error(
            "output_io",
            p.display(),
            "the containing directory must already exist",
        ));
    }
    Ok(parent.join(leaf))
}

#[derive(PartialEq, Eq)]
struct Stamp {
    len: u64,
    modified: SystemTime,
    #[cfg(unix)]
    unix: (u64, u64, i64, i64),
}

fn output_stamp(path: &Path) -> Result<Option<Stamp>> {
    let m = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(error("output_io", path.display(), e)),
    };
    if !m.is_file() || m.permissions().readonly() {
        return Err(error(
            "output_conflict",
            path.display(),
            "refusing to replace a symlink, non-file or read-only file",
        ));
    }
    #[cfg(unix)]
    use std::os::unix::fs::MetadataExt;
    Ok(Some(Stamp {
        len: m.len(),
        modified: m
            .modified()
            .map_err(|e| error("output_io", path.display(), e))?,
        #[cfg(unix)]
        unix: (m.dev(), m.ino(), m.ctime(), m.ctime_nsec()),
    }))
}

fn fresh_directory(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(error("output_io", path.display(), e)),
        Ok(_) => Err(error(
            "output_conflict",
            path.display(),
            "preview directory must not already exist",
        )),
    }
}

struct Cancel {
    marker: Option<PathBuf>,
    found: AtomicU8,
}

impl Cancel {
    fn new(preview: Option<&Path>) -> Self {
        Self {
            marker: preview.map(|p| p.join("CANCEL")),
            found: AtomicU8::new(0),
        }
    }

    fn observed(&self) -> u8 {
        let Some(path) = &self.marker else {
            return 0;
        };
        let old = self.found.load(Ordering::Acquire);
        if old != 0 {
            return old;
        }
        let now = match fs::symlink_metadata(path) {
            Ok(m) if m.is_file() => 1,
            Ok(_) => 2,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                return self.found.load(Ordering::Acquire)
            }
            Err(_) => 3,
        };
        self.found
            .compare_exchange(0, now, Ordering::AcqRel, Ordering::Acquire)
            .err()
            .unwrap_or(now)
    }

    fn stopped(&self) -> bool {
        self.observed() != 0
    }

    fn check(&self) -> Result<()> {
        match self.observed() {
            0 => Ok(()),
            1 => Err(error(
                "progressive_cancelled",
                "preview/CANCEL",
                "cancelled before replacing the final frame",
            )),
            2 => Err(error(
                "output_io",
                "preview/CANCEL",
                "cancellation marker must be a regular file",
            )),
            _ => Err(error(
                "output_io",
                "preview/CANCEL",
                "could not inspect cancellation marker",
            )),
        }
    }
}

fn write_error(e: Box<dyn std::error::Error>, path: &Path) -> SceneError {
    match e.downcast::<SceneError>() {
        Ok(problem) => *problem,
        Err(e) => error("output_io", path.display(), e),
    }
}

fn has_water(geometry: &Geometry) -> bool {
    match geometry {
        Geometry::Water { .. } => true,
        Geometry::Modified { source, .. } => has_water(source),
        _ => false,
    }
}

fn profile_error(profile: Profile) -> SceneError {
    error(
        "unsupported_progressive",
        "scene",
        match profile {
            Profile::Untextured => "expected an opaque untextured scene",
            Profile::OpaqueBaseColor => {
                "the compatibility spelling --opaque-base-color needs an attached texture or a canonical effect"
            }
            Profile::System => "unsupported texture or material in bounded CPU trace",
        },
    )
}

pub(super) fn run(args: &[String]) -> Result<String> {
    run_with(args, |_| Ok(()))
}

fn run_with(args: &[String], mut rendezvous: impl FnMut(u32) -> Result<()>) -> Result<String> {
    let args = Args::parse(args)?;
    let input = args
        .scene
        .canonicalize()
        .map_err(|e| error("input_io", args.scene.display(), e))?;
    let out = resolve_leaf(args.out)?;
    let preview = args.preview.map(resolve_leaf).transpose()?;
    if input == out
        || output::same_file(&input, &out).map_err(|why| error("output_io", out.display(), why))?
        || preview.as_ref().is_some_and(|p| out.starts_with(p))
    {
        return Err(error(
            "output_conflict",
            out.display(),
            "final output aliases the input or the preview directory",
        ));
    }
    let before = output_stamp(&out)?;
    if let Some(p) = &preview {
        fresh_directory(p)?;
    }

    let scene = Scene::parse(&read_json(&input, MAX_SCENE_BYTES)?)?;
    scene.require_no_authored_rig_pose()?;
    let has_color = scene.objects.iter().any(|o| o.base_color_texture.is_some());
    let extra_maps = scene.objects.iter().any(|o| {
        o.normal_texture.is_some()
            || o.metallic_roughness_texture.is_some()
            || o.base_color_texture
                .is_some_and(|b| b.alpha_cutoff.is_some() || !b.filter.is_nearest())
    });
    let system_effect = args.options.denoise || scene.trace_media.is_some() || extra_maps;
    let profile =
        if args.opaque_hint && has_color && !system_effect && scene.stock_athletic_top.is_none() {
            // Previously valid calls keep their exact profile label and scalar
            // transport. The old spelling never disables other valid effects.
            Profile::OpaqueBaseColor
        } else if has_color || system_effect {
            Profile::System
        } else if args.opaque_hint {
            return Err(profile_error(Profile::OpaqueBaseColor));
        } else if !scene.images.is_empty() {
            return Err(profile_error(Profile::Untextured));
        } else {
            Profile::Untextured
        };
    if scene.objects.iter().any(|o| has_water(&o.geometry)) {
        return Err(error(
            "unsupported_progressive",
            "scene",
            "water geometry is outside the fixed profile",
        ));
    }
    if profile == Profile::System {
        masked::preflight(&scene, &args.options, false).map_err(mask_trace_error)?;
    }
    let (world, owners) = if profile == Profile::System {
        scene.generate_for_system_trace()?
    } else {
        (scene.generate()?, Vec::new())
    };
    if world.has_double_sided() {
        return Err(error(
            "unsupported_double_sided_backend",
            "geometry",
            crate::scene::DOUBLE_SIDED_BACKEND,
        ));
    }
    if world.has_vertex_rgb() {
        return Err(error(
            "unsupported_vertex_color_backend",
            "geometry",
            crate::scene::packed_rgb::BACKEND,
        ));
    }
    let prepared = if profile == Profile::System {
        progressive::PreparedTracer::new_system(&world, &scene, &owners)
    } else {
        progressive::PreparedTracer::new(&world, profile)
    }
    .map_err(|e| match e {
        TraceError::Texture => profile_error(profile),
        _ => error("trace_scene", "geometry", e),
    })?;
    let camera = world.camera;
    drop((world, scene, owners));
    let mut stage =
        progressive::Progressive::new(&prepared, &camera, args.options, available_workers())
            .map_err(|e| error("trace_image", "frame", e))?;
    if let Some(p) = &preview {
        let mut builder = fs::DirBuilder::new();
        builder.recursive(false); // The dir must be new; never create its parents.
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.create(p).map_err(|e| {
            let code = if e.kind() == io::ErrorKind::AlreadyExists {
                "output_conflict"
            } else {
                "output_io"
            };
            error(code, p.display(), e)
        })?;
    }
    let cancel = Cancel::new(preview.as_deref());
    let (width, height) = (args.options.width, args.options.height);
    let mut stages = Vec::with_capacity(progressive::STAGES.len());
    for spp in progressive::STAGES {
        if stage.advance(&|| cancel.stopped()) != Some(spp) {
            cancel.check()?;
            if stage.mask_exhausted() {
                return Err(mask_trace_error(TraceError::MaskWork));
            }
            return Err(error("trace_image", "frame", "incomplete progressive pass"));
        }
        stages.push(json!({"samples": spp, "traced_samples": stage.traced_samples()}));
        if spp == progressive::FINAL {
            let packed = stage.image().map_err(frame_error)?;
            output::write_png_guarded(&out, width, height, packed, false, || {
                // Encoded and synced, but not renamed. This is the last
                // cancel / concurrent destination-change check.
                rendezvous(spp)?;
                cancel.check()?;
                if !output_stamp(&out).is_ok_and(|s| s == before) {
                    return Err(error(
                        "output_changed",
                        out.display(),
                        "the final path changed during tracing",
                    )
                    .into());
                }
                cancel.check()?;
                Ok(())
            })
            .map_err(|e| write_error(e, &out))?;
        } else {
            if let Some(p) = &preview {
                let packed = stage.image().map_err(frame_error)?;
                let path = p.join(format!("{spp:04}.png"));
                output::write_png_guarded(&path, width, height, packed, true, || {
                    cancel.check()?;
                    Ok(())
                })
                .map_err(|e| write_error(e, &path))?;
            }
            rendezvous(spp)?;
        }
    }
    let bytes = stage.workspace();
    let mut receipt = json!({
        "ok": true, "command": "trace-progressive", "backend": "path_trace_cpu",
        "profile": profile.label(), "out": out, "preview_dir": preview,
        "width": width, "height": height, "samples": progressive::FINAL, "seed": args.options.seed,
        "stages": stages, "traced_samples": stage.traced_samples(),
        "workspace": {
            "state_bytes": bytes.state_bytes,
            "packed_frame_bytes": bytes.packed_frame_bytes,
            "total_bytes": bytes.state_bytes + bytes.packed_frame_bytes,
        },
    });
    if profile != Profile::Untextured {
        receipt["tracer_bytes"] = json!(prepared.memory_bytes());
    }
    if profile == Profile::System {
        receipt["denoise"] = json!(args.options.denoise);
    }
    Ok(receipt.to_string())
}

fn frame_error(e: TraceError) -> SceneError {
    if matches!(
        e,
        TraceError::MaskFrame
            | TraceError::MaskGeometry
            | TraceError::MaskWork
            | TraceError::MaskScope
    ) {
        mask_trace_error(e)
    } else {
        error("trace_image", "frame", e)
    }
}

#[cfg(test)]
#[path = "trace_progressive_job_tests.rs"]
mod tests;
