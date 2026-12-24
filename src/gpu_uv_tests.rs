//! Instrumented native comparison with the exact historical long/zero UV
//! buffer. The shipped renderer never allocates these readback resources.
use super::*;
use crate::{
    scene::Scene,
    tangent_normal::Scale,
    texture::{make_test_image, NormalPaint, Paint},
};
use glam::Vec2;

const SIDE: u32 = 161;

fn map_bytes(
    gpu: &GpuRenderer,
    staging: &wgpu::Buffer,
    encoder: wgpu::CommandEncoder,
) -> Result<Vec<u8>> {
    let submission = gpu.queue.submit([encoder.finish()]);
    check(&gpu.fault)?;
    let submission = submission.ok_or("GPU UV witness copy did not submit")?;
    let slice = staging.slice(..);
    let (send, recv) = mpsc::sync_channel(1);
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = send.send(r);
    });
    gpu.poll(Some(submission))?;
    recv.recv_timeout(TIMEOUT)
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    let view = slice.get_mapped_range().map_err(|e| e.to_string())?;
    let result = view.to_vec();
    drop(view);
    staging.unmap();
    Ok(result)
}

fn uv_data(gpu: &GpuRenderer) -> Result<Vec<u8>> {
    let resident = gpu.batch.as_ref().unwrap().paint.as_ref().unwrap();
    let (uv, staged) = resident.uv_witness_buffer();
    assert_eq!(staged, uv.size(), "actual queue UV write length");
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test read actual GPU UV stream"),
        size: uv.size(),
        usage: Buf::COPY_DST | Buf::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(uv, 0, &staging, 0, uv.size());
    map_bytes(gpu, &staging, encoder)
}

fn blocker_bytes(gpu: &GpuRenderer) -> Result<Vec<u8>> {
    let blocker = gpu.soft_shadow.as_ref().unwrap().blockers.texture();
    let pitch = SHADOW_SIZE * 4;
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test read entire actual GPU RGBA blocker map"),
        size: u64::from(pitch) * u64::from(SHADOW_SIZE),
        usage: Buf::COPY_DST | Buf::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        blocker.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(pitch),
                rows_per_image: Some(SHADOW_SIZE),
            },
        },
        blocker.size(),
    );
    map_bytes(gpu, &staging, encoder)
}

fn reference(gpu: &mut GpuRenderer, scene: &Generated) -> Result<()> {
    let mut staging = Prepared::new(scene)?;
    staging.paint.as_mut().unwrap().r63_full_uv_reference(scene);
    gpu.upload_prepared(staging)
}

fn install_camera_depth(gpu: &mut GpuRenderer) {
    gpu.test_camera_depth = Some(
        texture(
            &gpu.device,
            "test sparse camera depth",
            [SIDE; 2],
            DEPTH,
            Tex::TEXTURE_BINDING,
            1,
        )
        .create_view(&Default::default()),
    );
}

struct FrameWitness {
    color: Vec<u8>,
    camera_depth: Option<Vec<u32>>,
    sun_depth: Vec<u32>,
    blockers: Option<Vec<u8>>,
    owned: u64,
    pitch_readback: u64,
}

fn observe(
    gpu: &mut GpuRenderer,
    world: &Generated,
    angle: f32,
    samples: u32,
) -> Result<FrameWitness> {
    gpu.set_shadow_angle_degrees(angle)?;
    let color = gpu.render(&world.camera, &world.light, SIDE, SIDE)?;
    assert_eq!(gpu.sample_count(), samples);
    assert_eq!(gpu.shadow_angle_degrees(), angle);
    let camera_depth = if samples == 1 {
        Some(mask_normal_tests::sample_real_depth(gpu)?)
    } else {
        None
    };
    let sun_depth =
        mask_normal_tests::sample_depth_view(gpu, &gpu.shadow, [SHADOW_SIZE / 2 - SIDE / 2; 2])?;
    assert!(
        sun_depth.iter().any(|&d| f32::from_bits(d) < 1.),
        "sampled an actual directional cast, not a clear depth map"
    );
    let blockers = if angle > 0. {
        let bytes = blocker_bytes(gpu)?;
        assert!(bytes.as_chunks::<4>().0.iter().any(|p| p != &[255; 4]));
        Some(bytes)
    } else {
        None
    };
    let readback = gpu.targets.as_ref().unwrap().readback.as_ref().unwrap();
    let pitch_readback = readback.size();
    assert_eq!(pitch_readback, 768 * u64::from(SIDE));
    Ok(FrameWitness {
        color,
        camera_depth,
        sun_depth,
        blockers,
        owned: gpu.allocated_bytes(),
        pitch_readback,
    })
}

fn compare(a: &FrameWitness, b: &FrameWitness, saved: u64) {
    assert!(a.color == b.color, "full hardware RGBA");
    assert!(
        a.camera_depth == b.camera_depth,
        "every recovered 1x camera depth"
    );
    assert!(
        a.sun_depth == b.sun_depth,
        "actual sunlight depth attachment probes"
    );
    assert!(
        a.blockers == b.blockers,
        "every byte in actual RGBA blocker texture"
    );
    assert_eq!(a.pitch_readback, b.pitch_readback);
    assert_eq!(a.owned - b.owned, saved);
}

fn card() -> crate::scene::Mesh {
    let mut card = mask_tests::world(false).meshes.remove(0);
    card.paint = Some(Paint {
        filter: crate::texture::BaseColorFilter::Nearest,
        image: make_test_image(
            2,
            2,
            4,
            &[
                240, 40, 220, 255, 130, 218, 236, 254, 32, 160, 224, 0, 190, 88, 249, 128,
            ],
        ),
        alpha_factor: 0.5,
        alpha_cutoff: Some(0.5),
    });
    card
}

fn island() -> Generated {
    let mut d = Scene::demo().generate().unwrap();
    assert_eq!(
        d.meshes.iter().map(|m| m.vertices.len()).sum::<usize>(),
        33_709
    );
    let direction = (d.camera.target - d.camera.eye).normalize();
    let right = direction.cross(Vec3::Y).normalize();
    let up = right.cross(direction);
    let center = d.camera.eye + direction * 6. + right * 1.38 + up * 0.22;
    let mut card = card();
    for v in &mut card.vertices {
        v.position = center + right * (v.position.x * 0.60) + up * (v.position.y * 0.58);
        v.normal = -direction;
    }
    d.meshes.insert(d.meshes.len() / 2, card);
    d
}

fn roles(total: usize) -> Generated {
    let mut d = mask_tests::world(true);
    let rear = d.meshes.pop().unwrap();
    d.meshes.clear();
    let mapped = card();
    let normal = |sign| {
        Box::new(NormalPaint {
            image: mapped.paint.as_ref().unwrap().image.clone(),
            scale: Scale::new(0.65).unwrap(),
            tangents: vec![Vec3::X.extend(sign); 4].into(),
        })
    };
    for (i, (base, masked, norm, mr)) in [
        (false, false, false, false),
        (true, false, false, false),
        (true, true, false, false),
        (false, false, true, false),
        (true, false, true, false),
        (true, true, true, false),
        (false, false, false, true),
        (true, false, true, true),
        (false, false, false, false),
    ]
    .into_iter()
    .enumerate()
    {
        let mut m = mapped.clone();
        if !base {
            m.paint = None;
        }
        if base && !masked {
            m.paint.as_mut().unwrap().alpha_cutoff = None;
        }
        m.normal_paint = norm.then(|| normal(if i % 2 == 0 { -1. } else { 1. }));
        m.metallic_roughness = mr.then(|| mapped.paint.as_ref().unwrap().image.clone());
        for vertex in &mut m.vertices {
            vertex.position = vertex.position * 0.29 + Vec3::new((i as f32 - 4.) * 0.54, 0., 0.);
        }
        for uv in &mut m.uv {
            *uv += Vec2::new(-2., 3.);
        }
        d.meshes.push(m);
    }
    // Equal-depth plain/material faces preserve the source order and the
    // host's exact first covered owner. A wrong sorting of runs changes color.
    let mut same = d.meshes[2].clone();
    same.paint = None;
    same.material.base_color = Vec3::Y;
    d.meshes.insert(3, same);
    let mut rear = rear;
    let prior_vertices = d.meshes.iter().map(|m| m.vertices.len()).sum::<usize>();
    let terminal = total - prior_vertices - 1;
    let final_point = rear.vertices[3];
    rear.vertices.resize(terminal + 1, final_point);
    for i in &mut rear.indices {
        if *i == 3 {
            *i = terminal as u32;
        }
    }
    d.meshes.push(rear);
    d
}

#[test]
fn sparse_prefix_exact_absolute_draw_order_below_and_above_u16_ceiling() {
    for total in [65_536, 65_537] {
        let d = roles(total);
        let prepared = Prepared::new(&d).unwrap();
        let layout = prepared.layout.as_ref().unwrap();
        let plan = prepared.paint.as_ref().unwrap();
        let mut raw = vec![0xaa; layout.bytes as usize];
        pack_geometry(
            &d,
            layout,
            plan.order(),
            Vec3::ZERO,
            wgpu::WriteOnly::from_mut(&mut raw[..]),
        );
        let (vertices, indices) = raw.split_at(layout.vertex_bytes as usize);
        let expected_bases = [28, 16, 20, 32, 0, 4, 8, 24, 12, 36, 40];
        let mut want = Vec::<u32>::new();
        for (mesh, base) in d.meshes.iter().zip(expected_bases) {
            want.extend(mesh.indices.iter().map(|&i| i + base));
            let offset = base as usize * size_of::<PackedVertex>();
            let xyz = mesh.vertices[0].position.to_array();
            assert_eq!(&vertices[offset..offset + 12], bytemuck::bytes_of(&xyz));
        }
        assert!(want.contains(&(total as u32 - 1)));
        if total == 65_536 {
            assert_eq!(layout.index_format, wgpu::IndexFormat::Uint16);
            let expected: Vec<u16> = want.iter().map(|&i| u16::try_from(i).unwrap()).collect();
            assert_eq!(indices, bytemuck::cast_slice::<u16, u8>(&expected));
        } else {
            assert_eq!(layout.index_format, wgpu::IndexFormat::Uint32);
            assert_eq!(indices, bytemuck::cast_slice::<u32, u8>(&want));
        }
    }
}

#[test]
#[ignore = "requires software Mesa llvmpipe with actual 4x and contact shadows"]
fn gpu_live_uv_prefix_island_checks_resident_and_staging_sizes() -> Result<()> {
    let mut gpu = GpuRenderer::new()?;
    assert!(gpu.is_software() && gpu.msaa_supported && gpu.soft_supported);
    let world = island();
    reference(&mut gpu, &world)?;
    let legacy = observe(&mut gpu, &world, 4., 4)?;
    let old_len = uv_data(&gpu)?.len();
    assert_eq!(old_len, 269_704);
    gpu.upload(&world)?;
    let sparse = observe(&mut gpu, &world, 4., 4)?;
    compare(&legacy, &sparse, 269_672);
    let quad = world.meshes.iter().find(|m| m.paint.is_some()).unwrap();
    let packed = uv_data(&gpu)?;
    eprintln!(
        "GPU Island UV allocation and queue staging: {old_len} -> {} bytes",
        packed.len()
    );
    assert_eq!(
        packed,
        bytemuck::cast_slice::<_, u8>(&quad.uv.iter().map(|v| v.to_array()).collect::<Vec<_>>())
    );
    Ok(())
}

#[test]
#[ignore = "requires actual software Mesa framebuffer/depth and blocker readback"]
fn gpu_live_uv_prefix_modes_indices_and_invalid_edits_preserve_old_state() -> Result<()> {
    for (total, width, samples) in [
        (65_536, wgpu::IndexFormat::Uint16, 1),
        (65_537, wgpu::IndexFormat::Uint32, 4),
    ] {
        let mut gpu = GpuRenderer::new()?;
        assert!(gpu.is_software() && gpu.msaa_supported && gpu.soft_supported);
        gpu.msaa_supported = samples == 4;
        if samples == 1 {
            install_camera_depth(&mut gpu);
        }
        let world = roles(total);
        let skip = world
            .meshes
            .iter()
            .filter(|m| {
                m.paint.is_none() && m.normal_paint.is_none() && m.metallic_roughness.is_none()
            })
            .map(|m| m.vertices.len())
            .sum::<usize>() as u64
            * 8;

        for angle in [0., 4.] {
            reference(&mut gpu, &world)?;
            let old = observe(&mut gpu, &world, angle, samples)?;
            assert_eq!(uv_data(&gpu)?.len(), 8 * total);
            gpu.upload(&world)?;
            assert_eq!(gpu.batch.as_ref().unwrap().layout.index_format, width);
            let current = observe(&mut gpu, &world, angle, samples)?;
            compare(&old, &current, skip);
            assert_eq!(uv_data(&gpu)?.len(), (total * 8) - skip as usize);
        }

        // Invalid updates never move resident streams or publish new pixels.
        let good = observe(&mut gpu, &world, 4., samples)?;
        let mut invalid = world.clone();
        invalid.meshes[2].uv[0] = Vec2::splat(129.);
        assert!(gpu.upload(&invalid).unwrap_err().contains("UV0"));
        invalid = world.clone();
        invalid.meshes[2].indices[0] = 65_536;
        assert!(gpu.upload(&invalid).is_err());
        compare(&good, &observe(&mut gpu, &world, 4., samples)?, 0);

        // One previously masked card becomes plain. Camera/lighting edits use
        // its new resident buffers without changing shader profiles.
        let mut edit = world.clone();
        edit.meshes[2].paint = None;
        edit.camera.eye.x += 0.11;
        edit.light.direction.x += 0.13;
        gpu.upload(&edit)?;
        let hot = observe(&mut gpu, &edit, 4., samples)?;
        let length = uv_data(&gpu)?.len();
        assert_eq!(length + 4 * 8, total * 8 - skip as usize);
        assert_ne!(hot.color, good.color);
        gpu.invalidate_shadows();
        compare(&hot, &observe(&mut gpu, &edit, 4., samples)?, 0);
        reference(&mut gpu, &edit)?;
        compare(&observe(&mut gpu, &edit, 4., samples)?, &hot, skip + 4 * 8);
    }
    Ok(())
}
