//! Actual native readback. These tests are ignored without a software adapter.
use super::*;
use crate::{
    scene::{Material, Mesh, Vertex},
    texture::{self, make_test_image, Image, NormalPaint, Paint},
};
use glam::Vec2;

fn rect([x0, y0, x1, y1]: [f32; 4], z: f32, color: Vec3) -> Mesh {
    Mesh {
        vertices: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
            .map(|[x, y]| Vertex {
                position: Vec3::new(x, y, z),
                normal: Vec3::Z,
            })
            .into(),
        uv: vec![Vec2::Y, Vec2::ONE, Vec2::X, Vec2::ZERO],
        indices: vec![0, 1, 2, 0, 2, 3],
        material: Material {
            base_color: color,
            roughness: 0.8,
            metallic: 0.,
        },
        double_sided: false,
        vertex_rgb: None,
        paint: None,
        normal_paint: None,
        metallic_roughness: None,
    }
}

fn png(alphas: [u8; 4]) -> Image {
    make_test_image(2, 2, 4, &alphas.map(|a| [255, 255, 255, a]).concat())
}

pub(super) fn world(receiver: bool) -> Generated {
    let mut m = rect([-1., -1., 1., 1.], 0., Vec3::new(0.8, 0.13, 0.04));
    m.paint = Some(Paint {
        filter: crate::texture::BaseColorFilter::Nearest,
        image: png([255, 254, 0, 128]),
        alpha_factor: 0.5,
        alpha_cutoff: Some(0.5),
    });
    let mut meshes = vec![m];
    if receiver {
        meshes.push(rect(
            [-4., -2.5, 4., 2.5],
            -0.8,
            Vec3::new(0.23, 0.24, 0.26),
        ));
    }
    Generated {
        meshes,
        camera: Camera {
            eye: Vec3::new(0., 0., 6.),
            target: Vec3::ZERO,
            fov_y_deg: 48.,
        },
        light: Light {
            direction: Vec3::new(2.5, 0., 1.),
            color: Vec3::ONE,
            intensity: 4.,
        },
    }
}

const RES: u32 = 161;

pub(super) fn draw(gpu: &mut GpuRenderer, w: &Generated) -> Result<Vec<u8>> {
    gpu.render(&w.camera, &w.light, RES, RES)
}

pub(super) fn receiver_pixels(frame: &[u8]) -> [[u8; 4]; 4] {
    let half = 6.8 * 24_f32.to_radians().tan();
    [(-2.5, 0.5), (-1.5, 0.5), (-2.5, -0.5), (-1.5, -0.5)].map(|(x, y)| {
        let x = (RES as f32 * 0.5 * (1. + x / half) - 0.5).round() as usize;
        let y = (RES as f32 * 0.5 * (1. - y / half) - 0.5).round() as usize;
        let i = 4 * (y * RES as usize + x);
        frame[i..i + 4].try_into().unwrap()
    })
}

pub(super) fn blocker_probes(gpu: &mut GpuRenderer, w: &Generated) -> Result<[[u8; 4]; 2]> {
    gpu.wait()?;
    let b = gpu.batch.as_ref().expect("resident mesh");
    let light = b.light_space(w.light.direction.normalize()).clip;
    let coords = [Vec3::new(-0.5, 0.5, 0.), Vec3::new(0.5, 0.5, 0.)].map(|p| {
        let clip = light.transform_point3(p - b.center);
        let [x, y] = ((clip.truncate() * glam::Vec2::new(0.5, -0.5) + glam::Vec2::splat(0.5))
            * SHADOW_SIZE as f32)
            .floor()
            .as_uvec2()
            .to_array();
        wgpu::Origin3d { x, y, z: 0 }
    });
    let blocker = gpu
        .soft_shadow
        .as_ref()
        .expect("actual soft pass")
        .blockers
        .texture();
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test-only two blocker texels"),
        size: 512,
        usage: Buf::MAP_READ | Buf::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    for (i, origin) in coords.into_iter().enumerate() {
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: blocker,
                mip_level: 0,
                origin,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: i as u64 * 256,
                    bytes_per_row: Some(256),
                    rows_per_image: Some(1),
                },
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
    }
    let submission = gpu
        .queue
        .submit([enc.finish()])
        .ok_or("blocker read did not submit")?;
    let slice = buffer.slice(..);
    let (tx, rx) = mpsc::sync_channel(1);
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    gpu.poll(Some(submission))?;
    rx.recv_timeout(TIMEOUT)
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    let read = slice
        .get_mapped_range()
        .map_err(|e| format!("wgpu blocker read: {e}"))?;
    let out = [
        read[..4].try_into().unwrap(),
        read[256..260].try_into().unwrap(),
    ];
    drop(read);
    buffer.unmap();
    Ok(out)
}

#[test]
#[ignore = "requires native adapter with soft blockers; Mesa llvmpipe GL is sufficient"]
fn gpu_live_masked_soft_attachment_keeps_real_holes_clear() -> Result<()> {
    let mut gpu = GpuRenderer::new()?;
    let mut w = world(false);
    gpu.set_shadow_angle_degrees(0.)?;
    gpu.upload(&w)?;
    let _ = draw(&mut gpu, &w)?;
    assert!(!gpu.shadow_has_blockers);
    gpu.set_shadow_angle_degrees(4.)?;
    let _ = draw(&mut gpu, &w)?;
    assert!(gpu.shadow_has_blockers);
    let [covered, hole] = blocker_probes(&mut gpu, &w)?;
    assert_ne!(
        covered, [255; 4],
        "alpha255 at exact .5 cutoff must write blocker"
    );
    assert_eq!(
        hole, [255; 4],
        "alpha254 at exact .5 cutoff must leave real blocker clear"
    );
    // Same world/geometry, only cutoff changed. A stale blocker texel fails.
    w.meshes[0].paint.as_mut().unwrap().alpha_cutoff = Some(0.49);
    gpu.upload(&w)?;
    let _ = draw(&mut gpu, &w)?;
    let [after, filled] = blocker_probes(&mut gpu, &w)?;
    assert_eq!(after, covered);
    assert_ne!(
        filled, [255; 4],
        "lower cutoff must populate the former hole"
    );
    // OPAQUE uses the old geometry-only sunlight programs, even if alpha=0.
    let p = w.meshes[0].paint.as_mut().unwrap();
    p.alpha_cutoff = None;
    p.image = png([0; 4]);
    gpu.upload(&w)?;
    let _ = draw(&mut gpu, &w)?;
    assert_eq!(blocker_probes(&mut gpu, &w)?, [covered, filled]);
    Ok(())
}

#[test]
#[ignore = "requires native adapter with real shadow draws; Mesa llvmpipe GL is sufficient"]
fn gpu_live_mask_shadows_refresh_for_each_edit_and_reject_normal_updates() -> Result<()> {
    let mut gpu = GpuRenderer::new()?;
    let mut w = world(true);
    gpu.set_shadow_angle_degrees(0.)?;
    let mut previous = None;
    for edit in 0..5 {
        let mesh = &mut w.meshes[0];
        let tex = mesh.paint.as_mut().unwrap();
        match edit {
            1 => tex.alpha_cutoff = Some(0.3),
            2 => tex.alpha_factor = 1.0,
            3 => mesh.uv.iter_mut().for_each(|u| u.x += 0.5),
            4 => tex.image = png([0, 255, 128, 255]),
            _ => {}
        }
        gpu.upload(&w)?;
        let current = draw(&mut gpu, &w)?;
        let probes = receiver_pixels(&current);
        if let Some(old) = previous {
            assert_ne!(probes, old, "receiver probes stuck after edit {edit}");
        }
        previous = Some(probes);
        assert_eq!(draw(&mut gpu, &w)?, current);
        gpu.invalidate_shadows();
        assert_eq!(
            draw(&mut gpu, &w)?,
            current,
            "warm vs cold after edit {edit}"
        );
    }
    let fixed = draw(&mut gpu, &w)?;
    gpu.set_shadow_angle_degrees(4.)?;
    let soft = draw(&mut gpu, &w)?;
    gpu.invalidate_shadows();
    assert_eq!(draw(&mut gpu, &w)?, soft);
    gpu.set_shadow_angle_degrees(0.)?;
    assert_eq!(draw(&mut gpu, &w)?, fixed);
    let mut bad = w.clone();
    let normal = &mut bad.meshes[1];
    normal.normal_paint = Some(Box::new(NormalPaint {
        image: make_test_image(1, 1, 3, &[128, 128, 255]),
        scale: crate::tangent_normal::Scale::new(1.).unwrap(),
        tangents: vec![Vec3::X.extend(0.0); 4].into(),
    }));
    assert_eq!(gpu.upload(&bad).unwrap_err(), texture::NORMAL_PROFILE.1);
    assert_eq!(draw(&mut gpu, &w)?, fixed);
    bad = w.clone();
    bad.meshes[0].uv[0] = Vec2::splat(129.);
    assert!(gpu.upload(&bad).is_err());
    assert_eq!(draw(&mut gpu, &w)?, fixed);
    Ok(())
}
