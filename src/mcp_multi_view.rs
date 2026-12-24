//! Read-only multi-angle preview helper for AI scene inspection in a single MCP
//! round-trip (front, right, back, left by default). Reuses the existing CPU
//! renderer, cached scene world, and total PNG byte cap.
use super::{
    bad_arg, base64, cached_world, encode_png_limited, preview_camera, problem, CachedWorld,
    Checked, GpuCache, Images, Object, Session, MAX_PNG_BYTES,
};
use crate::{render::Renderer, scene::Generated};
use serde_json::{json, Value};

const DEFAULT_ANGLES: [f32; 4] = [0.0, 90.0, 180.0, -90.0];
const DEFAULT_WIDTH: u32 = 320;
const DEFAULT_HEIGHT: u32 = 180;
const MAX_EDGE: u32 = 384;

/// Fast single-pass geometry health check (§12): detects damaged normals and
/// degenerate or flipped triangles without modifying the scene.
pub(super) fn geometry_health(world: &Generated) -> Value {
    let mut non_finite_normals = 0u64;
    let mut zero_length_normals = 0u64;
    let mut non_unit_normals = 0u64;
    let mut degenerate_triangles = 0u64;
    let mut inverted_normal_triangles = 0u64;

    for mesh in &world.meshes {
        for v in &mesh.vertices {
            let n = v.normal;
            if !n.is_finite() {
                non_finite_normals += 1;
                continue;
            }
            let len_sq = n.length_squared();
            if len_sq < 1e-6 {
                zero_length_normals += 1;
            } else if (len_sq.sqrt() - 1.0).abs() > 0.05 {
                non_unit_normals += 1;
            }
        }
        for tri in mesh.indices.as_chunks::<3>().0 {
            let (Some(a), Some(b), Some(c)) = (
                mesh.vertices.get(tri[0] as usize),
                mesh.vertices.get(tri[1] as usize),
                mesh.vertices.get(tri[2] as usize),
            ) else {
                degenerate_triangles += 1;
                continue;
            };
            let cross = (b.position - a.position).cross(c.position - a.position);
            if cross.length_squared() <= 1e-12 {
                degenerate_triangles += 1;
                continue;
            }
            let avg_n = a.normal + b.normal + c.normal;
            if avg_n.is_finite() && avg_n.length_squared() > 1e-6 && avg_n.dot(cross) < 0.0 {
                inverted_normal_triangles += 1;
            }
        }
    }
    let clean = non_finite_normals == 0
        && zero_length_normals == 0
        && non_unit_normals == 0
        && degenerate_triangles == 0
        && inverted_normal_triangles == 0;
    json!({
        "clean": clean,
        "non_finite_normals": non_finite_normals,
        "zero_length_normals": zero_length_normals,
        "non_unit_normals": non_unit_normals,
        "degenerate_triangles": degenerate_triangles,
        "inverted_normal_triangles": inverted_normal_triangles,
    })
}

/// Fast single-pass visual defect check (§12) over rendered sRGB pixels.
fn frame_diagnostics(pixels: &[u32]) -> Value {
    if pixels.is_empty() {
        return json!({
            "mean_luma": 0.0,
            "luma_stddev": 0.0,
            "clipped_white_ratio": 0.0,
            "deep_shadow_ratio": 0.0,
            "warnings": ["empty_frame"],
        });
    }
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut clipped = 0u64;
    let mut dark = 0u64;
    for &px in pixels {
        let [_, r, g, b] = px.to_be_bytes();
        let luma = (0.2126 * r as f64 + 0.7152 * g as f64 + 0.0722 * b as f64) / 255.0;
        sum += luma;
        sum_sq += luma * luma;
        if r.max(g).max(b) >= 252 {
            clipped += 1;
        }
        if r.max(g).max(b) <= 10 {
            dark += 1;
        }
    }
    let n = pixels.len() as f64;
    let mean = sum / n;
    let var = (sum_sq / n - mean * mean).max(0.0);
    let stddev = var.sqrt();
    let clipped_ratio = clipped as f64 / n;
    let dark_ratio = dark as f64 / n;
    let mut warnings = Vec::new();
    if mean < 0.08 {
        warnings.push("underexposed");
    }
    if mean > 0.92 {
        warnings.push("overexposed");
    }
    if clipped_ratio > 0.25 {
        warnings.push("high_clipping");
    }
    if dark_ratio > 0.75 {
        warnings.push("mostly_black");
    }
    if stddev < 0.015 {
        warnings.push("flat_frame");
    }
    json!({
        "mean_luma": (mean * 1000.0).round() / 1000.0,
        "luma_stddev": (stddev * 1000.0).round() / 1000.0,
        "clipped_white_ratio": (clipped_ratio * 1000.0).round() / 1000.0,
        "deep_shadow_ratio": (dark_ratio * 1000.0).round() / 1000.0,
        "warnings": warnings,
    })
}

pub(super) fn angle_schema() -> Value {
    json!({
        "type": "array",
        "minItems": 2,
        "maxItems": 4,
        "items": { "type": "number", "minimum": -180, "maximum": 180 },
        "description": "Two to four yaw angles in degrees around the camera target (default [0, 90, 180, -90])."
    })
}

pub(super) fn dimension_schema(key: &str) -> Value {
    json!({
        "type": "integer",
        "minimum": 32,
        "maximum": MAX_EDGE,
        "default": if key == "width" { DEFAULT_WIDTH } else { DEFAULT_HEIGHT }
    })
}

fn edge(args: &Object, key: &str, default: u32) -> Checked<u32> {
    match args.get(key) {
        None => Ok(default),
        Some(v) => v
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .filter(|n| (32..=MAX_EDGE).contains(n))
            .ok_or_else(|| bad_arg(key, "expected an integer from 32 to 384")),
    }
}

fn angles(args: &Object) -> Checked<Vec<f32>> {
    let Some(raw) = args.get("yaw_degrees") else {
        return Ok(DEFAULT_ANGLES.to_vec());
    };
    let arr = raw
        .as_array()
        .filter(|a| (2..=4).contains(&a.len()))
        .ok_or_else(|| bad_arg("yaw_degrees", "expected 2 to 4 yaw angles in degrees"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let deg = item
            .as_f64()
            .filter(|v| v.is_finite() && (-180.0..=180.0).contains(v))
            .ok_or_else(|| bad_arg("yaw_degrees", "each yaw angle must be in -180..=180"))?;
        out.push(deg as f32);
    }
    Ok(out)
}

pub(super) fn render(
    session: &Session,
    id: &str,
    args: &Object,
    cache: &mut Option<CachedWorld>,
    renderer: &mut Renderer,
    mut gpu: Option<&mut GpuCache>,
) -> Checked<(Value, Images)> {
    session.scene.require_no_authored_rig_pose()?;
    let width = edge(args, "width", DEFAULT_WIDTH)?;
    let height = edge(args, "height", DEFAULT_HEIGHT)?;
    let yaws = angles(args)?;
    let world = cached_world(cache, session, id)?;
    let use_gpu = gpu.is_some();
    let mut images: Images = Default::default();
    let mut used_bytes = 0usize;
    let mut views = Vec::with_capacity(yaws.len());
    let mut last_gpu_meta = None;
    for (idx, &yaw) in yaws.iter().enumerate() {
        let camera = preview_camera(world.camera, yaw);
        let (diagnostics, png, gpu_meta) = if let Some(gpu_cache) = gpu.as_deref_mut() {
            let frame = gpu_cache.render(
                id,
                session.revision,
                world,
                &camera,
                width,
                height,
                "preview_angles",
            )?;
            let remaining = MAX_PNG_BYTES.saturating_sub(used_bytes);
            let diagnostics = frame_diagnostics(&frame.pixels);
            let png = encode_png_limited(width, height, &frame.pixels, remaining)
                .map_err(|e| problem("image_budget", "preview_angles", e.to_string()))?;
            (diagnostics, png, Some(frame.meta))
        } else {
            let pixels = renderer
                .render(world, &camera, width, height)
                .map_err(|e| problem("render", "preview_angles", e.to_string()))?;
            let remaining = MAX_PNG_BYTES.saturating_sub(used_bytes);
            let diagnostics = frame_diagnostics(pixels);
            let png = encode_png_limited(width, height, pixels, remaining)
                .map_err(|e| problem("image_budget", "preview_angles", e.to_string()))?;
            (diagnostics, png, None)
        };
        used_bytes += png.len();
        let mut view = json!({
            "yaw_deg": yaw,
            "png_bytes": png.len(),
            "camera": camera,
            "diagnostics": diagnostics,
        });
        if let Some(meta) = gpu_meta {
            view["gpu"] = meta.clone();
            last_gpu_meta = Some(meta);
        }
        views.push(view);
        images[idx] = Some(base64(&png));
    }
    let mut data = session.status(id);
    data["width"] = json!(width);
    data["height"] = json!(height);
    data["backend"] = json!(if use_gpu { "gpu" } else { "cpu" });
    if let Some(meta) = last_gpu_meta {
        data["gpu"] = meta;
    }
    data["total_png_bytes"] = json!(used_bytes);
    data["geometry_health"] = geometry_health(world);
    data["views"] = Value::Array(views);
    Ok((data, images))
}
