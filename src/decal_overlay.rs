//! Pure-Rust tattoo / scar / makeup / dirt / emblem decal compositor.
//!
//! Composites transparent PNG overlays (or ink-on-white flash sheets via
//! `white_to_alpha`) directly onto an object's `base_color_texture` (and
//! optionally shifts the green roughness channel of `metallic_roughness_texture`)
//! while leaving tangent-space normal maps completely intact so real skin pores
//! and micro-wrinkles show cleanly through tattoos and decals.

use crate::{
    scene::{Geometry, Scene},
    texture::{BaseColorFilter, Binding, Image, MAX_BYTES, MAX_IMAGES},
};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufWriter, Cursor},
    path::Path,
};

const MAX_DECAL_BYTES: usize = 16 * 1024 * 1024;
const MAX_TEX_EDGE: u32 = 8192;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BlendMode {
    Normal,
    #[default]
    Multiply,
    Screen,
}

impl BlendMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "normal" | "over" => Ok(Self::Normal),
            "multiply" | "ink" => Ok(Self::Multiply),
            "screen" | "glow" => Ok(Self::Screen),
            other => Err(format!(
                "unknown decal blend mode '{other}'; expected normal, multiply, or screen"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Multiply => "multiply",
            Self::Screen => "screen",
        }
    }
}

#[derive(Debug, Clone)]
pub struct DecalOpts {
    pub object_id: String,
    pub u: f32,
    pub v: f32,
    pub scale: f32,
    pub rotation_deg: f32,
    pub opacity: f32,
    pub blend: BlendMode,
    pub tint: [f32; 3],
    pub roughness_shift: f32,
    pub white_to_alpha: bool,
    pub white_threshold: f32,
}

impl Default for DecalOpts {
    fn default() -> Self {
        Self {
            object_id: String::new(),
            u: 0.5,
            v: 0.5,
            scale: 0.25,
            rotation_deg: 0.0,
            opacity: 0.9,
            blend: BlendMode::Multiply,
            tint: [1.0, 1.0, 1.0],
            roughness_shift: 0.0,
            white_to_alpha: false,
            white_threshold: 0.85,
        }
    }
}

impl DecalOpts {
    pub fn validate(&self) -> Result<(), String> {
        if self.object_id.trim().is_empty() {
            return Err("object_id must not be empty".into());
        }
        if !self.u.is_finite() || !(0.0..=1.0).contains(&self.u) {
            return Err("u must be a finite number in [0, 1]".into());
        }
        if !self.v.is_finite() || !(0.0..=1.0).contains(&self.v) {
            return Err("v must be a finite number in [0, 1]".into());
        }
        if !self.scale.is_finite() || !(0.005..=4.0).contains(&self.scale) {
            return Err("scale must be a finite number in [0.005, 4.0]".into());
        }
        if !self.rotation_deg.is_finite() || !(-180.0..=180.0).contains(&self.rotation_deg) {
            return Err("rotation_deg must be in [-180, 180]".into());
        }
        if !self.opacity.is_finite() || !(0.0..=1.0).contains(&self.opacity) {
            return Err("opacity must be in [0, 1]".into());
        }
        if self
            .tint
            .iter()
            .any(|c| !c.is_finite() || !(0.0..=2.0).contains(c))
        {
            return Err("tint channels must be finite numbers in [0, 2]".into());
        }
        if !self.roughness_shift.is_finite() || !(-0.5..=0.5).contains(&self.roughness_shift) {
            return Err("roughness_shift must be in [-0.5, 0.5]".into());
        }
        if !self.white_threshold.is_finite() || !(0.1..=0.99).contains(&self.white_threshold) {
            return Err("white_threshold must be in [0.1, 0.99]".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct DecalReport {
    pub object_id: String,
    pub base_width: u32,
    pub base_height: u32,
    pub decal_width: u32,
    pub decal_height: u32,
    pub pixels_touched: usize,
    pub blend: &'static str,
    pub white_to_alpha: bool,
    pub roughness_updated: bool,
    pub created_base_texture: bool,
    pub image_slot: usize,
    pub encoded_bytes: usize,
}

impl DecalReport {
    pub fn to_json(&self) -> Value {
        json!({
            "object_id": self.object_id,
            "base_size": [self.base_width, self.base_height],
            "decal_size": [self.decal_width, self.decal_height],
            "pixels_touched": self.pixels_touched,
            "blend": self.blend,
            "white_to_alpha": self.white_to_alpha,
            "roughness_updated": self.roughness_updated,
            "created_base_texture": self.created_base_texture,
            "image_slot": self.image_slot,
            "encoded_bytes": self.encoded_bytes,
        })
    }
}

struct RgbaBuf {
    w: u32,
    h: u32,
    data: Vec<u8>, // tightly packed RGBA8
}

fn decode_png_rgba8(bytes: &[u8], label: &str) -> Result<RgbaBuf, String> {
    if bytes.len() > MAX_DECAL_BYTES {
        return Err(format!(
            "{label} PNG exceeds {} MiB",
            MAX_DECAL_BYTES / (1024 * 1024)
        ));
    }
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .map_err(|e| format!("failed to read {label} PNG header: {e}"))?;
    let info = reader.info();
    let (w, h) = (info.width, info.height);
    if w == 0 || h == 0 || w > MAX_TEX_EDGE || h > MAX_TEX_EDGE {
        return Err(format!(
            "{label} PNG dimensions {w}x{h} outside 1..={MAX_TEX_EDGE}"
        ));
    }
    let out_size = reader.output_buffer_size();
    let mut raw = vec![0u8; out_size];
    let frame = reader
        .next_frame(&mut raw)
        .map_err(|e| format!("failed to decode {label} PNG pixels: {e}"))?;
    let src = &raw[..frame.buffer_size()];
    let count = (w as usize) * (h as usize);
    let mut rgba = Vec::with_capacity(count * 4);
    match frame.color_type {
        png::ColorType::Rgba => {
            if src.len() < count * 4 {
                return Err(format!("truncated {label} RGBA buffer"));
            }
            rgba.extend_from_slice(&src[..count * 4]);
        }
        png::ColorType::Rgb => {
            if src.len() < count * 3 {
                return Err(format!("truncated {label} RGB buffer"));
            }
            for px in src[..count * 3].as_chunks::<3>().0 {
                rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
        }
        png::ColorType::GrayscaleAlpha => {
            if src.len() < count * 2 {
                return Err(format!("truncated {label} GrayAlpha buffer"));
            }
            for px in src[..count * 2].as_chunks::<2>().0 {
                rgba.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
            }
        }
        png::ColorType::Grayscale => {
            if src.len() < count {
                return Err(format!("truncated {label} Gray buffer"));
            }
            for &g in &src[..count] {
                rgba.extend_from_slice(&[g, g, g, 255]);
            }
        }
        other => {
            return Err(format!("unsupported {label} PNG color type: {other:?}"));
        }
    }
    Ok(RgbaBuf { w, h, data: rgba })
}

fn encode_png_rgba8(buf: &RgbaBuf) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(BufWriter::new(&mut out), buf.w, buf.h);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Default);
        let mut writer = encoder
            .write_header()
            .map_err(|e| format!("failed to write PNG header: {e}"))?;
        writer
            .write_image_data(&buf.data)
            .map_err(|e| format!("failed to encode PNG data: {e}"))?;
    }
    if out.len() > MAX_BYTES {
        return Err(format!(
            "composited PNG exceeds {} MiB budget ({} bytes)",
            MAX_BYTES / (1024 * 1024),
            out.len()
        ));
    }
    Ok(out)
}

fn linear_to_srgb_u8(c: f32) -> u8 {
    let x = c.clamp(0.0, 1.0);
    let s = if x <= 0.0031308 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

fn sample_bilinear_rgba(buf: &RgbaBuf, u: f32, v: f32) -> [f32; 4] {
    let fx = u * (buf.w as f32) - 0.5;
    let fy = v * (buf.h as f32) - 0.5;
    let x0 = fx.floor() as i32;
    let y0 = fy.floor() as i32;
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let fetch = |x: i32, y: i32| -> [f32; 4] {
        if x < 0 || y < 0 || x >= buf.w as i32 || y >= buf.h as i32 {
            return [0.0; 4];
        }
        let i = ((y as usize) * (buf.w as usize) + (x as usize)) * 4;
        [
            buf.data[i] as f32 / 255.0,
            buf.data[i + 1] as f32 / 255.0,
            buf.data[i + 2] as f32 / 255.0,
            buf.data[i + 3] as f32 / 255.0,
        ]
    };
    let c00 = fetch(x0, y0);
    let c10 = fetch(x0 + 1, y0);
    let c01 = fetch(x0, y0 + 1);
    let c11 = fetch(x0 + 1, y0 + 1);
    let mut out = [0.0f32; 4];
    for ch in 0..4 {
        let top = c00[ch] + (c10[ch] - c00[ch]) * tx;
        let bot = c01[ch] + (c11[ch] - c01[ch]) * tx;
        out[ch] = top + (bot - top) * ty;
    }
    out
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(c: f32) -> f32 {
    let x = c.clamp(0.0, 1.0);
    if x <= 0.0031308 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

fn apply_white_to_alpha(sample: &mut [f32; 4], threshold: f32) {
    // Convert ink-on-white flash sheets cleanly into alpha-masked decals.
    let luma = 0.2126 * sample[0] + 0.7152 * sample[1] + 0.0722 * sample[2];
    let max_c = sample[0].max(sample[1]).max(sample[2]);
    let min_c = sample[0].min(sample[1]).min(sample[2]);
    let sat = if max_c > 1e-4 {
        (max_c - min_c) / max_c
    } else {
        0.0
    };
    // Pure white / pale gray paper fades smoothly to zero alpha while saturated
    // or dark ink strokes remain crisp.
    let whiteness = luma * (1.0 - sat * 0.75);
    let lo = (threshold - 0.28).max(0.05);
    let t = ((whiteness - lo) / (threshold - lo).max(0.01)).clamp(0.0, 1.0);
    let smooth = t * t * (3.0 - 2.0 * t);
    sample[3] *= 1.0 - smooth;
}

fn composite_into(
    base: &mut RgbaBuf,
    mr_opt: Option<&mut RgbaBuf>,
    decal: &RgbaBuf,
    opts: &DecalOpts,
) -> usize {
    let bw = base.w as f32;
    let bh = base.h as f32;
    let aspect = decal.h as f32 / decal.w.max(1) as f32;
    let half_u = (opts.scale * 0.5).max(1e-4);
    let half_v = (opts.scale * aspect * (bw / bh.max(1.0)) * 0.5).max(1e-4);
    let rad = opts.rotation_deg.to_radians();
    let (sin_r, cos_r) = rad.sin_cos();

    // Conservative pixel bounding box for fast compositing even on 4K textures.
    let extent = half_u.max(half_v * (bh / bw.max(1.0))) * 1.45;
    let min_x = (((opts.u - extent) * bw).floor() as i32 - 2).max(0) as u32;
    let max_x = (((opts.u + extent) * bw).ceil() as i32 + 2).min(base.w as i32) as u32;
    let min_y = (((opts.v - extent * (bw / bh.max(1.0))) * bh).floor() as i32 - 2).max(0) as u32;
    let max_y =
        (((opts.v + extent * (bw / bh.max(1.0))) * bh).ceil() as i32 + 2).min(base.h as i32) as u32;

    let mut mr = mr_opt;
    let mut touched = 0usize;
    let do_mr = mr.is_some() && opts.roughness_shift.abs() > 1e-4;

    for y in min_y..max_y {
        let pv = (y as f32 + 0.5) / bh;
        let dv_world = pv - opts.v;
        for x in min_x..max_x {
            let pu = (x as f32 + 0.5) / bw;
            let du_world = pu - opts.u;

            // Rotate into decal local space (accounting for base aspect ratio).
            let dx = du_world;
            let dy = dv_world * (bh / bw.max(1.0));
            let lx = dx * cos_r + dy * sin_r;
            let ly = -dx * sin_r + dy * cos_r;
            let du = lx / (2.0 * half_u) + 0.5;
            let dv = ly / (2.0 * half_u * aspect) + 0.5;
            if !(0.0..=1.0).contains(&du) || !(0.0..=1.0).contains(&dv) {
                continue;
            }

            let mut ds = sample_bilinear_rgba(decal, du, dv);
            if opts.white_to_alpha {
                apply_white_to_alpha(&mut ds, opts.white_threshold);
            }
            let a = (ds[3] * opts.opacity).clamp(0.0, 1.0);
            if a < 1.0 / 510.0 {
                continue;
            }
            touched += 1;

            let idx = ((y as usize) * (base.w as usize) + (x as usize)) * 4;
            for (ch, &ds_ch) in ds.iter().enumerate().take(3) {
                let b_lin = srgb_to_linear(base.data[idx + ch] as f32 / 255.0);
                let d_lin = srgb_to_linear((ds_ch * opts.tint[ch]).clamp(0.0, 1.0));
                let blended = match opts.blend {
                    BlendMode::Normal => d_lin,
                    BlendMode::Multiply => b_lin * d_lin,
                    BlendMode::Screen => 1.0 - (1.0 - b_lin) * (1.0 - d_lin),
                };
                let out_lin = b_lin * (1.0 - a) + blended * a;
                base.data[idx + ch] =
                    (linear_to_srgb(out_lin) * 255.0).round().clamp(0.0, 255.0) as u8;
            }

            if do_mr {
                if let Some(mr_buf) = mr.as_deref_mut() {
                    let mx = ((x as u64 * mr_buf.w as u64) / base.w as u64) as usize;
                    let my = ((y as u64 * mr_buf.h as u64) / base.h as u64) as usize;
                    let mi = (my * mr_buf.w as usize + mx) * 4;
                    let cur_r = mr_buf.data[mi + 1] as f32 / 255.0;
                    let next_r = (cur_r + opts.roughness_shift * a).clamp(0.04, 1.0);
                    mr_buf.data[mi + 1] = (next_r * 255.0).round() as u8;
                }
            }
        }
    }
    touched
}

fn has_uvs(geometry: &Geometry) -> bool {
    match geometry {
        Geometry::Mesh { uv, .. }
        | Geometry::MeshPacked { uv, .. }
        | Geometry::MeshCompact { uv, .. }
        | Geometry::MeshCompactUv { uv, .. } => !uv.is_empty(),
        Geometry::Modified { source, .. } => has_uvs(source),
        _ => false,
    }
}

/// Apply a tattoo / scar / dirt / emblem PNG decal onto a scene object's base
/// color PNG (and optional ORM roughness channel), preserving normal maps intact.
pub fn apply_decal_to_scene(
    scene: &mut Scene,
    opts: &DecalOpts,
    decal_png: &[u8],
) -> Result<DecalReport, String> {
    opts.validate()?;
    let decal = decode_png_rgba8(decal_png, "decal")?;

    let obj_idx = scene
        .objects
        .iter()
        .position(|o| o.id == opts.object_id)
        .ok_or_else(|| {
            let ids: Vec<&str> = scene
                .objects
                .iter()
                .take(12)
                .map(|o| o.id.as_str())
                .collect();
            format!(
                "object '{}' not found in scene (available: {})",
                opts.object_id,
                ids.join(", ")
            )
        })?;

    if !has_uvs(&scene.objects[obj_idx].geometry) {
        return Err(format!(
            "object '{}' has no UV0 coordinates; run auto-uv0 or import a UV-mapped .glb first",
            opts.object_id
        ));
    }

    let mut created_base_texture = false;
    let (mut base, existing_binding) =
        if let Some(binding) = scene.objects[obj_idx].base_color_texture {
            let img = scene.images.get(binding.image).ok_or_else(|| {
                "object base_color_texture points to missing image slot".to_owned()
            })?;
            (decode_png_rgba8(img.bytes(), "base_color")?, Some(binding))
        } else {
            created_base_texture = true;
            let c = scene.objects[obj_idx].material.base_color;
            let px = [
                linear_to_srgb_u8(c.x),
                linear_to_srgb_u8(c.y),
                linear_to_srgb_u8(c.z),
                255u8,
            ];
            let size = 512u32;
            let data = px.repeat((size * size) as usize);
            (
                RgbaBuf {
                    w: size,
                    h: size,
                    data,
                },
                None,
            )
        };

    let mr_slot = scene.objects[obj_idx]
        .metallic_roughness_texture
        .map(|m| m.image);
    let mut mr_buf = if let (Some(slot), true) = (mr_slot, opts.roughness_shift.abs() > 1e-4) {
        let img = scene
            .images
            .get(slot)
            .ok_or_else(|| "metallic_roughness_texture points to missing image slot".to_owned())?;
        Some(decode_png_rgba8(img.bytes(), "metallic_roughness")?)
    } else {
        None
    };

    let pixels_touched = composite_into(&mut base, mr_buf.as_mut(), &decal, opts);
    let base_png = encode_png_rgba8(&base)?;
    let encoded_bytes = base_png.len();
    let new_image = Image::new(base_png).map_err(|e| format!("{}: {}", e.0, e.1))?;

    // Check if the previous base slot is shared by another object; if shared,
    // allocate a fresh slot so we don't accidentally tattoo an unrelated mesh!
    let base_slot = if let Some(b) = existing_binding {
        let shared = scene.objects.iter().enumerate().any(|(i, o)| {
            i != obj_idx
                && (o.base_color_texture.is_some_and(|x| x.image == b.image)
                    || o.metallic_roughness_texture
                        .is_some_and(|x| x.image == b.image)
                    || o.normal_texture
                        .as_ref()
                        .is_some_and(|x| x.image == b.image))
        });
        if shared {
            if scene.images.len() >= MAX_IMAGES {
                return Err(format!(
                    "scene image budget exceeded ({MAX_IMAGES} images max)"
                ));
            }
            let slot = scene.images.len();
            scene.images.push(new_image);
            slot
        } else {
            scene.images[b.image] = new_image;
            b.image
        }
    } else {
        if scene.images.len() >= MAX_IMAGES {
            return Err(format!(
                "scene image budget exceeded ({MAX_IMAGES} images max)"
            ));
        }
        let slot = scene.images.len();
        scene.images.push(new_image);
        slot
    };

    scene.objects[obj_idx].base_color_texture = Some(match existing_binding {
        Some(mut b) => {
            b.image = base_slot;
            b
        }
        None => Binding {
            image: base_slot,
            filter: BaseColorFilter::Linear,
            alpha_factor: 1.0,
            alpha_cutoff: None,
        },
    });
    if created_base_texture {
        // When synthesizing a base texture from scalar base_color, reset scalar
        // tint to white so the color is not double-multiplied.
        scene.objects[obj_idx].material.base_color = glam::Vec3::ONE;
    }

    let mut roughness_updated = false;
    if let (Some(mr), Some(slot)) = (mr_buf, mr_slot) {
        if pixels_touched > 0 {
            let mr_png = encode_png_rgba8(&mr)?;
            let new_mr = Image::new(mr_png).map_err(|e| format!("{}: {}", e.0, e.1))?;
            let shared_mr = scene.objects.iter().enumerate().any(|(i, o)| {
                i != obj_idx
                    && (o.base_color_texture.is_some_and(|x| x.image == slot)
                        || o.metallic_roughness_texture
                            .is_some_and(|x| x.image == slot)
                        || o.normal_texture.as_ref().is_some_and(|x| x.image == slot))
            });
            if shared_mr {
                if scene.images.len() >= MAX_IMAGES {
                    return Err(format!(
                        "scene image budget exceeded ({MAX_IMAGES} images max)"
                    ));
                }
                let next_slot = scene.images.len();
                scene.images.push(new_mr);
                if let Some(m) = scene.objects[obj_idx].metallic_roughness_texture.as_mut() {
                    m.image = next_slot;
                }
            } else {
                scene.images[slot] = new_mr;
            }
            roughness_updated = true;
        }
    }

    scene.validate().map_err(|e| e.to_string())?;
    Ok(DecalReport {
        object_id: opts.object_id.clone(),
        base_width: base.w,
        base_height: base.h,
        decal_width: decal.w,
        decal_height: decal.h,
        pixels_touched,
        blend: opts.blend.name(),
        white_to_alpha: opts.white_to_alpha,
        roughness_updated,
        created_base_texture,
        image_slot: base_slot,
        encoded_bytes,
    })
}

/// CLI handler for `rozzmodeling apply-decal ...`.
pub fn run_cli(args: &[String]) -> Option<Result<String, crate::scene::SceneError>> {
    let cmd = args.first()?.as_str();
    if cmd != "apply-decal" {
        return None;
    }
    let err = |code: &'static str, path: &str, msg: String| crate::scene::SceneError {
        code,
        path: path.to_owned(),
        message: msg,
    };
    let mut scene_path: Option<&str> = None;
    let mut decal_path: Option<&str> = None;
    let mut out_path: Option<&str> = None;
    let mut opts = DecalOpts::default();
    let mut i = 1usize;
    while i < args.len() {
        let next = |idx: usize| args.get(idx + 1).map(String::as_str);
        match args[i].as_str() {
            "--scene" => {
                scene_path = next(i);
                i += 2;
            }
            "--object" => {
                let Some(v) = next(i) else {
                    return Some(Err(err("usage", "--object", "expected object id".into())));
                };
                opts.object_id = v.to_owned();
                i += 2;
            }
            "--decal" => {
                decal_path = next(i);
                i += 2;
            }
            "--out" => {
                out_path = next(i);
                i += 2;
            }
            "--u" => {
                let Some(v) = next(i).and_then(|s| s.parse::<f32>().ok()) else {
                    return Some(Err(err("usage", "--u", "expected float in 0..=1".into())));
                };
                opts.u = v;
                i += 2;
            }
            "--v" => {
                let Some(v) = next(i).and_then(|s| s.parse::<f32>().ok()) else {
                    return Some(Err(err("usage", "--v", "expected float in 0..=1".into())));
                };
                opts.v = v;
                i += 2;
            }
            "--scale" => {
                let Some(v) = next(i).and_then(|s| s.parse::<f32>().ok()) else {
                    return Some(Err(err(
                        "usage",
                        "--scale",
                        "expected float in 0.005..=4".into(),
                    )));
                };
                opts.scale = v;
                i += 2;
            }
            "--rot" | "--rotation-deg" => {
                let Some(v) = next(i).and_then(|s| s.parse::<f32>().ok()) else {
                    return Some(Err(err(
                        "usage",
                        "--rot",
                        "expected degrees in -180..=180".into(),
                    )));
                };
                opts.rotation_deg = v;
                i += 2;
            }
            "--opacity" => {
                let Some(v) = next(i).and_then(|s| s.parse::<f32>().ok()) else {
                    return Some(Err(err(
                        "usage",
                        "--opacity",
                        "expected float in 0..=1".into(),
                    )));
                };
                opts.opacity = v;
                i += 2;
            }
            "--blend" => {
                let Some(v) = next(i) else {
                    return Some(Err(err(
                        "usage",
                        "--blend",
                        "expected normal|multiply|screen".into(),
                    )));
                };
                match BlendMode::parse(v) {
                    Ok(m) => opts.blend = m,
                    Err(e) => return Some(Err(err("usage", "--blend", e))),
                }
                i += 2;
            }
            "--tint" => {
                let Some(raw) = next(i) else {
                    return Some(Err(err("usage", "--tint", "expected R,G,B".into())));
                };
                let parts: Vec<f32> = raw
                    .split(',')
                    .filter_map(|p| p.trim().parse().ok())
                    .collect();
                if parts.len() != 3 {
                    return Some(Err(err(
                        "usage",
                        "--tint",
                        "expected 3 comma-separated floats R,G,B".into(),
                    )));
                }
                opts.tint = [parts[0], parts[1], parts[2]];
                i += 2;
            }
            "--roughness-shift" => {
                let Some(v) = next(i).and_then(|s| s.parse::<f32>().ok()) else {
                    return Some(Err(err(
                        "usage",
                        "--roughness-shift",
                        "expected float in -0.5..=0.5".into(),
                    )));
                };
                opts.roughness_shift = v;
                i += 2;
            }
            "--white-to-alpha" => {
                opts.white_to_alpha = true;
                i += 1;
            }
            "--white-threshold" => {
                let Some(v) = next(i).and_then(|s| s.parse::<f32>().ok()) else {
                    return Some(Err(err(
                        "usage",
                        "--white-threshold",
                        "expected float in 0.1..=0.99".into(),
                    )));
                };
                opts.white_threshold = v;
                i += 2;
            }
            other => {
                return Some(Err(err(
                    "usage",
                    other,
                    "apply-decal --scene IN.json --object ID --decal PNG [--u 0.5] [--v 0.5] [--scale 0.25] [--rot 0] [--opacity 0.9] [--blend multiply|normal|screen] [--tint R,G,B] [--roughness-shift S] [--white-to-alpha] [--white-threshold 0.85] --out OUT.json".into(),
                )));
            }
        }
    }
    let (Some(scene_p), Some(decal_p), Some(out_p)) = (scene_path, decal_path, out_path) else {
        return Some(Err(err(
            "usage",
            "apply-decal",
            "--scene, --object, --decal, and --out are required".into(),
        )));
    };
    Some((|| {
        let text =
            fs::read_to_string(scene_p).map_err(|e| err("input_io", scene_p, e.to_string()))?;
        let mut scene = Scene::parse(&text)?;
        let decal_bytes = fs::read(decal_p).map_err(|e| err("input_io", decal_p, e.to_string()))?;
        let report = apply_decal_to_scene(&mut scene, &opts, &decal_bytes)
            .map_err(|e| err("decal_overlay", decal_p, e))?;
        let out_file = Path::new(out_p);
        crate::output::write_atomic(out_file, |file| {
            let mut w = BufWriter::new(file);
            serde_json::to_writer(&mut w, &scene)?;
            std::io::Write::flush(&mut w)?;
            Ok(())
        })
        .map_err(|e| err("output_io", out_p, e.to_string()))?;
        Ok(json!({
            "ok": true,
            "command": "apply-decal",
            "out": out_p,
            "decal": report.to_json(),
        })
        .to_string())
    })())
}
