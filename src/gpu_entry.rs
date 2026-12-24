use crate::{
    error,
    gpu::{GpuRenderer, Prepared, StripReadback},
    ms, output,
    scene::{Camera, Light, SceneError},
    Options, Result,
};
use serde_json::{json, Value};
use std::{
    env, fs,
    io::{self, Write},
    path::Path,
    time::{Duration, Instant},
};

pub(super) fn run(opts: &Options<'_>, prepared: Prepared<'_>) -> Result<Value> {
    let world = prepared.scene;
    let initialization = Instant::now();
    let mut renderer = GpuRenderer::new().map_err(|e| error("gpu_init", "adapter", e))?;
    if world.has_metallic_roughness() && !renderer.supports_normal_png() {
        return Err(error(
            "unsupported_texture_backend",
            "adapter",
            crate::gpu::MR_CAPABILITY,
        ));
    }
    if world.has_normal_maps() && !renderer.supports_normal_png() {
        return Err(error(
            "unsupported_texture_backend",
            "adapter",
            crate::gpu::NORMAL_CAPABILITY,
        ));
    }
    if world.textured() && !renderer.supports_opaque_png() {
        return Err(error(
            "unsupported_texture_backend",
            "adapter",
            crate::gpu::TEXTURE_CAPABILITY,
        ));
    }
    if let Some(angle) = opts.shadow_angle {
        renderer
            .set_shadow_angle_degrees(angle)
            .map_err(|e| error("gpu_capability", "--shadow-angle", e))?;
    }
    if opts.exposure_ev != 0.0 {
        renderer.set_exposure_ev(opts.exposure_ev);
    }
    let sim_t = if opts.sim_time != 0.0 {
        opts.sim_time
    } else {
        opts.pose_time
    };
    if sim_t != 0.0 {
        renderer.set_sim_time(sim_t);
    }
    let env_hdr_info = if let Some(hdr_path) = opts.env_hdr {
        let hdri = crate::env_hdri::Hdri::load(hdr_path)?;
        let (colors, _sun_dir, _sun_col) = hdri.gpu_env_colors();
        let mips = renderer.set_env_hdri(&hdri);
        Some(json!({
            "path": hdr_path,
            "zenith": colors[0],
            "horizon": colors[1],
            "ground": colors[2],
            "pmrem_mips": mips,
        }))
    } else {
        None
    };
    let gi_cascade_info = if opts.gi_cascade {
        let (report, avg, vram_bytes) = renderer
            .solve_and_upload_gi(&world, 32, 18)
            .map_err(|e| error("gi_cascade", "--gi-cascade", e))?;
        Some(json!({
            "mode": "lumen_lite_3d_gi_and_reflections",
            "grid_dim": report.grid_dim,
            "vram_bytes": vram_bytes,
            "total_ms": report.total_ms,
            "voxels_occupied": report.voxels_occupied,
            "rays_traced": report.rays_traced,
            "bounce_rgb": avg.map(|v| (v * 1000.0).round() / 1000.0),
        }))
    } else {
        None
    };
    let gpu_init_ms = ms(initialization.elapsed());
    let upload = Instant::now();
    renderer
        .upload_prepared(prepared)
        .map_err(|e| error("gpu_upload", "scene", e))?;
    renderer
        .wait()
        .map_err(|e| error("gpu_upload", "device", e))?;
    let upload_ms = ms(upload.elapsed());
    let (width, height) = (opts.width, opts.height);
    let mut report = if opts.command == "bench" {
        let draw = |renderer: &mut GpuRenderer| -> Result<()> {
            if opts.uncached_shadows {
                renderer.invalidate_shadows();
            }
            renderer
                .draw(&world.camera, &world.light, width, height)
                .map_err(|e| error("gpu_draw", "frame", e))?;
            renderer.wait().map_err(|e| error("gpu_draw", "device", e))
        };
        let warmup = Instant::now();
        for _ in 0..opts.warmup {
            draw(&mut renderer)?;
        }
        let warmup_ms = ms(warmup.elapsed());
        let rss_before = output::rss_bytes();
        let bytes_before = renderer.allocated_bytes();
        let mut samples = Vec::with_capacity(opts.frames as usize);
        let start = Instant::now();
        for _ in 0..opts.frames {
            let frame = Instant::now();
            draw(&mut renderer)?;
            samples.push(frame.elapsed());
        }
        let elapsed = start.elapsed();
        samples.sort_unstable();
        let percentile = |p: usize| ms(samples[(samples.len() * p).div_ceil(100) - 1]);
        let total: Duration = samples.iter().sum();
        json!({
            "frames": opts.frames, "warmup": opts.warmup, "warmup_ms": warmup_ms,
            "elapsed_ms": ms(elapsed), "fps": f64::from(opts.frames) / elapsed.as_secs_f64(),
            "min_ms": ms(samples[0]), "max_ms": ms(samples[samples.len()-1]),
            "mean_ms": ms(total) / f64::from(opts.frames), "p50_ms": percentile(50), "p95_ms": percentile(95),
            "measurement": "synchronized offscreen draw, no readback", "uncached_shadows": opts.uncached_shadows,
            "renderer_bytes_after_warmup": bytes_before, "rss_bytes_after_warmup": rss_before,
            "executable_bytes": env::current_exe().and_then(fs::metadata).ok().map(|m| m.len()),
            "debug_assertions": cfg!(debug_assertions),
        })
    } else if opts.gpu_png_strip_readback {
        let (render_ms, png_ms, staging) = capture_strip_png(
            &mut renderer,
            &world.camera,
            &world.light,
            [width, height],
            opts.destination()?,
            opts.asset_output_new(),
        )?;
        json!({
            "render_ms": render_ms,
            "png_ms": png_ms,
            "measurement": "offscreen draw and strip readback",
            "gpu_png_strip_readback": {
                "row_pitch_bytes": staging.pitch,
                "rows_per_strip": staging.rows,
                "strip_count": staging.count,
                "staging_buffer_bytes": staging.bytes,
                "full_frame_padded_bytes": staging.full_bytes,
            },
        })
    } else if opts.taa_samples > 1 {
        let (render_ms, png_ms) = capture_taa_png(
            &mut renderer,
            &world.camera,
            &world.light,
            [width, height],
            opts.taa_samples,
            opts.destination()?,
            opts.asset_output_new(),
        )?;
        json!({
            "render_ms": render_ms,
            "png_ms": png_ms,
            "taa_samples": opts.taa_samples,
            "effective_samples_per_pixel": renderer.sample_count().saturating_mul(opts.taa_samples),
            "measurement": "halton sub-pixel temporal accumulation and readback",
        })
    } else {
        let (render_ms, png_ms) = capture_png(
            &mut renderer,
            &world.camera,
            &world.light,
            [width, height],
            opts.destination()?,
            opts.asset_output_new(),
        )?;
        json!({"render_ms":render_ms,"png_ms":png_ms,"measurement":"offscreen draw and readback"})
    };
    report["backend"] = json!("wgpu");
    report["samples_per_pixel"] = json!(renderer.sample_count());
    let shadow_angle = renderer.shadow_angle_degrees();
    report["shadow_angle_degrees"] = json!(shadow_angle);
    report["shadow_filter"] = json!(if shadow_angle > 0.0 {
        "contact_hardening"
    } else {
        "fixed_pcf"
    });
    report["adapter"] = json!(renderer.adapter_name());
    report["adapter_is_software"] = json!(renderer.is_software());
    report["gpu_init_ms"] = json!(gpu_init_ms);
    report["upload_ms"] = json!(upload_ms);
    report["width"] = json!(width);
    report["height"] = json!(height);
    report["renderer_bytes"] = json!(renderer.allocated_bytes());
    report["rss_bytes"] = json!(output::rss_bytes());
    if let Some(info) = env_hdr_info {
        report["env_hdr"] = info;
    }
    if let Some(info) = gi_cascade_info {
        report["gi_cascade"] = info;
    }
    Ok(report)
}

fn halton(mut index: u32, base: u32) -> f32 {
    let mut f = 1.0f32;
    let mut r = 0.0f32;
    let bf = base as f32;
    while index > 0 {
        f /= bf;
        r += f * (index % base) as f32;
        index /= base;
    }
    r
}

#[inline]
fn srgb_to_lin_byte(b: u8) -> f32 {
    let c = f32::from(b) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn lin_to_srgb_byte(c: f32) -> u8 {
    let v = c.clamp(0.0, 1.0);
    let s = if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

fn capture_taa_png(
    renderer: &mut GpuRenderer,
    camera: &Camera,
    light: &Light,
    [width, height]: [u32; 2],
    samples: u32,
    path: &Path,
    new_only: bool,
) -> Result<(f64, f64)> {
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| error("usage", "--taa-samples", "frame pixel count overflow"))?;
    let row_bytes = width as usize * 4;
    let mut accum = vec![0.0f32; pixels * 4];
    let started = Instant::now();
    for i in 0..samples {
        let jx = (halton(i + 1, 2) - 0.5) * 2.0 / width as f32;
        let jy = (halton(i + 1, 3) - 0.5) * 2.0 / height as f32;
        renderer.set_camera_jitter_ndc(jx, jy);
        renderer
            .with_rgba(
                camera,
                light,
                width,
                height,
                |mapped, pitch| -> Result<()> {
                    for y in 0..height as usize {
                        let row = &mapped[y * pitch..y * pitch + row_bytes];
                        let dst = &mut accum[y * width as usize * 4..(y + 1) * width as usize * 4];
                        for x in 0..width as usize {
                            let s = x * 4;
                            dst[s] += srgb_to_lin_byte(row[s]);
                            dst[s + 1] += srgb_to_lin_byte(row[s + 1]);
                            dst[s + 2] += srgb_to_lin_byte(row[s + 2]);
                            dst[s + 3] += f32::from(row[s + 3]) / 255.0;
                        }
                    }
                    Ok(())
                },
            )
            .map_err(|e| error("gpu_render", "taa_frame", e))??;
    }
    renderer.set_camera_jitter_ndc(0.0, 0.0);
    let render_time = started.elapsed();
    let inv = 1.0 / samples as f32;
    let mut out = vec![0u8; pixels * 4];
    for i in 0..pixels {
        let s = i * 4;
        out[s] = lin_to_srgb_byte(accum[s] * inv);
        out[s + 1] = lin_to_srgb_byte(accum[s + 1] * inv);
        out[s + 2] = lin_to_srgb_byte(accum[s + 2] * inv);
        out[s + 3] = (accum[s + 3] * inv * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
    }
    let encode = Instant::now();
    output::write_rgba_png_mode(path, width, height, &out, new_only)
        .map_err(|e| error("output_io", path.display(), e))?;
    Ok((ms(render_time), ms(encode.elapsed())))
}

fn capture_png(
    renderer: &mut GpuRenderer,
    camera: &Camera,
    light: &Light,
    [width, height]: [u32; 2],
    path: &Path,
    new_only: bool,
) -> Result<(f64, f64)> {
    let start = Instant::now();
    let png = renderer
        .with_rgba(
            camera,
            light,
            width,
            height,
            |mapped, pitch| -> Result<Duration> {
                let encode = Instant::now();
                write_pitched_rgba_png(path, width, height, mapped, pitch, new_only)
                    .map_err(|e| error("output_io", path.display(), e))?;
                Ok(encode.elapsed())
            },
        )
        .map_err(|e| error("gpu_render", "frame", e))??;
    // The mapped view must stay valid during encoding, but don't charge
    // compression or file writing to the draw/readback measurement.
    Ok((ms(start.elapsed().saturating_sub(png)), ms(png)))
}

fn capture_strip_png(
    renderer: &mut GpuRenderer,
    camera: &Camera,
    light: &Light,
    [width, height]: [u32; 2],
    path: &Path,
    new_only: bool,
) -> Result<(f64, f64, StripReadback)> {
    let started = Instant::now();
    let mut render_time = Duration::ZERO;
    let mut receipt = None;
    output::write_atomic_mode(path, new_only, |file| {
        let mut encoder = png::Encoder::new(file, width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
        let mut writer = encoder.write_header()?;
        let mut stream = writer.stream_writer()?;
        let row_bytes = width as usize * 4;
        let mut row_time = Duration::ZERO;
        let gpu_started = Instant::now();
        let capture = renderer.with_rgba_strips(
            camera,
            light,
            [width, height],
            |mapped, pitch| -> io::Result<()> {
                let encode = Instant::now();
                let result = mapped
                    .chunks_exact(pitch)
                    .try_for_each(|row| stream.write_all(&row[..row_bytes]));
                row_time += encode.elapsed();
                result
            },
        );
        render_time = gpu_started.elapsed().saturating_sub(row_time);
        let capture = capture.map_err(|e| error("gpu_render", "frame", e))??;
        stream.finish()?;
        writer.finish()?;
        receipt = Some(capture);
        Ok(())
    })
    .map_err(|why| match why.downcast::<SceneError>() {
        Ok(problem) => *problem,
        Err(other) => error("output_io", path.display(), other),
    })?;
    let png_time = started.elapsed().saturating_sub(render_time);
    Ok((
        ms(render_time),
        ms(png_time),
        receipt.expect("finished PNG has a strip readback receipt"),
    ))
}

fn write_pitched_rgba_png(
    path: &Path,
    width: u32,
    height: u32,
    mapped: &[u8],
    pitch: usize,
    new_only: bool,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let shape = "mapped RGBA stride or pixel count does not match image dimensions";
    let row_bytes = (width as usize).checked_mul(4).ok_or(shape)?;
    if row_bytes == 0
        || height == 0
        || pitch < row_bytes
        || pitch.checked_mul(height as usize) != Some(mapped.len())
    {
        return Err(shape.into());
    }
    if pitch == row_bytes {
        return output::write_rgba_png_mode(path, width, height, mapped, new_only);
    }
    output::write_atomic_mode(path, new_only, |file| {
        let mut encoder = png::Encoder::new(file, width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
        let mut writer = encoder.write_header()?;
        let mut stream = writer.stream_writer()?;
        for row in mapped.chunks_exact(pitch) {
            stream.write_all(&row[..row_bytes])?;
        }
        stream.finish()?;
        writer.finish()?;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn writes_srgb_rgba_without_channel_swapping_and_rejects_bad_shape() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("rozz-gpu-png-{}-{nonce}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("fixture.png");
        assert!(output::write_rgba_png(&path, 1, 1, &[1, 2]).is_err());
        assert!(!path.exists());
        output::write_rgba_png(&path, 1, 1, &[17, 34, 68, 255]).unwrap();
        let bytes = fs::read(&path).unwrap();
        let mut reader = png::Decoder::new(bytes.as_slice()).read_info().unwrap();
        let mut pixel = [0; 4];
        reader.next_frame(&mut pixel).unwrap();
        assert_eq!(pixel, [17, 34, 68, 255]);
        assert!(reader.info().srgb.is_some());
        fs::remove_dir_all(&dir).unwrap();
    }
}

#[cfg(test)]
#[path = "gpu_png_readback_tests.rs"]
mod png_readback_tests;
