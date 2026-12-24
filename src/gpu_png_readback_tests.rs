use super::*;
use crate::output::write_rgba_png;
use crate::scene::Scene;
use std::{
    path::PathBuf,
    sync::atomic::{AtomicU32, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

struct Temp(PathBuf);

impl Temp {
    fn new() -> Self {
        static SERIAL: AtomicU32 = AtomicU32::new(0);
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let serial = SERIAL.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rozz-gpu-capture-{}-{nonce}-{serial}",
            std::process::id()
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }

    fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn pitched_rgba_ignores_padding_and_preserves_atomic_output() {
    let dir = Temp::new();
    let path = dir.join("pitched.png");
    let expected = [
        17, 34, 68, 255, 2, 3, 5, 7, 101, 127, 199, 233, 13, 57, 81, 11,
    ];
    let rgba = [
        17, 34, 68, 255, 2, 3, 5, 7, 0xab, 0xcd, 0xef, 0x55, 101, 127, 199, 233, 13, 57, 81, 11,
        0x12, 0x34, 0x56, 0x78,
    ];
    write_pitched_rgba_png(&path, 2, 2, &rgba, 12, false)
        .expect("valid mapped rows have harmless padding");
    let actual = fs::read(&path).unwrap();
    let mut decoder = png::Decoder::new(actual.as_slice()).read_info().unwrap();
    assert!(decoder.info().srgb.is_some());
    assert_eq!(decoder.info().color_type, png::ColorType::Rgba);
    let mut decoded = [0; 16];
    assert_eq!(decoder.next_frame(&mut decoded).unwrap().buffer_size(), 16);
    assert_eq!(decoded, expected);
    let packed = dir.join("packed.png");
    write_rgba_png(&packed, 2, 2, &expected).unwrap();
    assert_eq!(fs::read(packed).unwrap(), actual);

    for (w, h, bytes, stride) in [
        (2, 2, &rgba[..23], 12),
        (2, 2, &rgba[..], 7),
        (0, 2, &[][..], 0),
        (2, 0, &[][..], 8),
        (2, 2, &rgba[..], usize::MAX),
    ] {
        assert!(write_pitched_rgba_png(&path, w, h, bytes, stride, false).is_err());
        assert_eq!(fs::read(&path).unwrap(), actual);
    }
    assert_eq!(fs::read_dir(dir.0.as_path()).unwrap().count(), 2);
}

#[test]
#[ignore = "requires a native wgpu adapter; Mesa llvmpipe is sufficient"]
fn gpu_live_png_rows_are_borrowed_with_original_pitch() -> std::result::Result<(), String> {
    let dir = Temp::new();
    let world = Scene::demo().generate().map_err(|e| e.to_string())?;
    let (camera, light) = (&world.camera, &world.light);
    let mut renderer = GpuRenderer::new()?;
    renderer.set_shadow_angle_degrees(0.)?;
    renderer.upload(&world)?;

    for (width, stride, packed_capacity) in [(65, 512, 9620), (64, 256, 9472)] {
        let height = 37;
        let owned = renderer.render(camera, light, width, height)?;
        assert_eq!(owned.capacity(), packed_capacity);
        let before = renderer.allocated_bytes();
        let old = dir.join(&format!("packed-{width}.png"));
        let new = dir.join(&format!("mapped-{width}.png"));
        write_rgba_png(&old, width, height, &owned).map_err(|e| e.to_string())?;
        renderer.with_rgba(camera, light, width, height, |mapped, pitch| {
            assert_eq!(
                pitch,
                stride,
                "GPU PNG must borrow readback rows: legacy repack stages {} bytes",
                owned.capacity()
            );
            assert_eq!(mapped.len(), stride * height as usize);
            for (mapped, packed) in mapped
                .chunks_exact(pitch)
                .zip(owned.chunks_exact(width as usize * 4))
            {
                assert_eq!(&mapped[..packed.len()], packed);
            }
            write_pitched_rgba_png(&new, width, height, mapped, pitch, false)
                .map_err(|e| e.to_string())
        })??;
        assert_eq!(fs::read(old).unwrap(), fs::read(new).unwrap());
        assert_eq!(renderer.allocated_bytes(), before);
        eprintln!("width={width} height={height} actual_pitch={stride} legacy_host_capacity={packed_capacity}");
    }
    Ok(())
}

#[test]
#[ignore = "requires a native wgpu adapter; Mesa llvmpipe is sufficient"]
fn gpu_live_png_refusal_allows_resubmission_on_same_renderer() -> std::result::Result<(), String> {
    let dir = Temp::new();
    let world = Scene::demo().generate().map_err(|e| e.to_string())?;
    let (camera, light) = (&world.camera, &world.light);
    let mut renderer = GpuRenderer::new()?;
    renderer.set_shadow_angle_degrees(0.)?;
    renderer.upload(&world)?;
    let blocked = dir.join("occupied.png");
    fs::create_dir(&blocked).unwrap();
    fs::write(blocked.join("witness"), b"keep").unwrap();

    let (width, height) = (65, 37);
    let refused = capture_png(
        &mut renderer,
        camera,
        light,
        [width, height],
        &blocked,
        false,
    )
    .unwrap_err();
    assert_eq!(refused.code, "output_io");
    assert_eq!(refused.path, blocked.display().to_string());
    assert_eq!(fs::read(blocked.join("witness")).unwrap(), b"keep");
    assert_eq!(fs::read_dir(dir.0.as_path()).unwrap().count(), 1);

    let valid = dir.join("retry.png");
    fs::write(&valid, b"previous complete file").unwrap();
    let interrupted = renderer.with_rgba(camera, light, width, height, |mapped, _| {
        output::write_atomic(&valid, |file| {
            file.write_all(&mapped[..16])?;
            Err(std::io::Error::from(std::io::ErrorKind::Interrupted).into())
        })
    })?;
    assert!(interrupted.is_err());
    assert_eq!(fs::read(&valid).unwrap(), b"previous complete file");

    let mut invalid = *camera;
    invalid.target = invalid.eye;
    let rejected = capture_png(
        &mut renderer,
        &invalid,
        light,
        [width, height],
        &valid,
        false,
    )
    .unwrap_err();
    assert_eq!(
        (rejected.code, rejected.path.as_str()),
        ("gpu_render", "frame")
    );
    assert_eq!(fs::read(&valid).unwrap(), b"previous complete file");

    capture_png(&mut renderer, camera, light, [width, height], &valid, false)
        .map_err(|e| e.to_string())?;
    let prior = renderer.render(camera, light, width, height)?;
    let packed = dir.join("expected.png");
    write_rgba_png(&packed, width, height, &prior).map_err(|e| e.to_string())?;
    assert_eq!(fs::read(valid).unwrap(), fs::read(packed).unwrap());
    Ok(())
}

#[test]
#[ignore = "requires a native wgpu adapter; Mesa llvmpipe is sufficient"]
fn gpu_live_strip_readback_releases_mapping_on_late_abort_and_reuses_targets(
) -> std::result::Result<(), String> {
    let dir = Temp::new();
    let world = Scene::demo().generate().map_err(|e| e.to_string())?;
    let (camera, light) = (&world.camera, &world.light);
    let extent = [513, 456];
    let [width, height] = extent;
    let mut renderer = GpuRenderer::new()?;
    renderer.set_shadow_angle_degrees(0.)?;
    renderer.upload(&world)?;
    let legacy = dir.join("legacy.png");
    capture_png(&mut renderer, camera, light, extent, &legacy, false).map_err(|e| e.to_string())?;
    let full_logical_bytes = renderer.allocated_bytes();

    let target = dir.join("strip.png");
    fs::write(&target, b"existing complete output").unwrap();
    let mut seen = 0;
    let interrupted = output::write_atomic(&target, |file| {
        renderer.with_rgba_strips(camera, light, extent, |mapped, pitch| {
            assert_eq!(pitch, 2304);
            assert_eq!(mapped.len(), if seen == 0 { 2304 * 455 } else { 2304 });
            file.write_all(&mapped[..16])?;
            seen += 1;
            if seen < 2 {
                Ok(())
            } else {
                Err(std::io::Error::from(std::io::ErrorKind::Interrupted))
            }
        })??;
        Ok(())
    });
    assert!(interrupted.is_err());
    assert_eq!(seen, 2, "the interruption happened after a completed strip");
    assert_eq!(fs::read(&target).unwrap(), b"existing complete output");
    assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 2);

    let mut invalid = *camera;
    invalid.target = invalid.eye;
    let rejected =
        capture_strip_png(&mut renderer, &invalid, light, extent, &target, false).unwrap_err();
    assert_eq!(
        (rejected.code, rejected.path.as_str()),
        ("gpu_render", "frame")
    );
    assert_eq!(fs::read(&target).unwrap(), b"existing complete output");

    let (_, _, readback) = capture_strip_png(&mut renderer, camera, light, extent, &target, false)
        .map_err(|e| e.to_string())?;
    assert_eq!(
        (
            readback.pitch,
            readback.rows,
            readback.count,
            readback.bytes,
            readback.full_bytes
        ),
        (2304, 455, 2, 1_048_320, 1_050_624)
    );
    assert_eq!(full_logical_bytes - renderer.allocated_bytes(), 2304);

    let decoded = |path| {
        let bytes = fs::read(path).unwrap();
        let mut decoder = png::Decoder::new(bytes.as_slice()).read_info().unwrap();
        assert_eq!(decoder.info().color_type, png::ColorType::Rgba);
        assert!(decoder.info().srgb.is_some());
        let mut raw = vec![0; (width * height * 4) as usize];
        assert_eq!(
            decoder.next_frame(&mut raw).unwrap().buffer_size(),
            raw.len()
        );
        raw
    };
    assert_eq!(decoded(&target), decoded(&legacy));
    let owned = renderer.render(camera, light, width, height)?;
    assert_eq!(owned, decoded(&legacy));
    assert_eq!(renderer.allocated_bytes(), full_logical_bytes);
    assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 2);
    Ok(())
}
