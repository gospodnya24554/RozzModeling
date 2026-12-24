//! True offscreen native 1x camera depth and RGBA blocker readback.
use super::*;
use crate::{
    tangent_normal::Scale,
    texture::{self, make_test_image, NormalPaint},
};
use std::borrow::Cow;

const SIZE: u32 = 161;
const READ_DEPTH: &str = r"
@group(0) @binding(0) var depth_in: texture_depth_2d;
@group(0) @binding(1) var nearest_depth: sampler_comparison;

@vertex fn triangle(@builtin(vertex_index) id: u32) -> @builtin(position) vec4f {
    let p = vec2f(f32((id << 1u) & 2u), f32(id & 2u)) * 2.0 - 1.0;
    return vec4f(p, 0.0, 1.0);
}
@fragment fn serialize(@builtin(position) p: vec4f) -> @location(0) vec4f {
    // Naga's GLSL target forbids textureLoad for depth. Recover the stored
    // positive normal f32 from a nearest hardware reference comparison.
    // Camera depths under test are well within the normal range or clear zero.
    let uv = p.xy / vec2f(textureDimensions(depth_in));
    var lo = 0x00800000u;
    var hi = 0x3f800000u;
    if textureSampleCompareLevel(depth_in, nearest_depth, uv, bitcast<f32>(lo)) < 0.5 {
        return vec4f(0.0);
    }
    for (var i = 0u; i < 30u && lo < hi; i++) {
        let mid = lo + (hi - lo + 1u) / 2u;
        if textureSampleCompareLevel(depth_in, nearest_depth, uv, bitcast<f32>(mid)) > 0.5 {
            lo = mid;
        } else {
            hi = mid - 1u;
        }
    }
    return vec4f(vec4u(lo & 255u, (lo >> 8u) & 255u, (lo >> 16u) & 255u, lo >> 24u)) / 255.0;
}
";

pub(super) fn sample_real_depth(gpu: &GpuRenderer) -> Result<Vec<u32>> {
    let depth = gpu.test_camera_depth.as_ref().expect("test surface");
    sample_depth_view(gpu, depth, [0, 0])
}

pub(super) fn sample_depth_view(
    gpu: &GpuRenderer,
    depth: &wgpu::TextureView,
    [x, y]: [u32; 2],
) -> Result<Vec<u32>> {
    let display = texture(
        &gpu.device,
        "test RGBA8 exact Camera Depth32Float bits",
        [SIZE; 2],
        Format::Rgba8Unorm,
        Tex::COPY_SRC,
        1,
    );
    let view = display.create_view(&Default::default());
    let shader = gpu
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("test-only camera depth reader"),
            source: wgpu::ShaderSource::Wgsl(if [x, y] == [0, 0] {
                Cow::Borrowed(READ_DEPTH)
            } else {
                Cow::Owned(READ_DEPTH.replace("p.xy /", &format!("(p.xy + vec2f({x}.0, {y}.0)) /")))
            }),
        });
    let pipeline = gpu
        .device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("read actual depth attachment"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("triangle"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("serialize"),
                compilation_options: Default::default(),
                targets: &[Some(Format::Rgba8Unorm.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
    let sampler = gpu.device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("test depth comparison at texel centers"),
        compare: Some(wgpu::CompareFunction::LessEqual),
        mag_filter: wgpu::FilterMode::Nearest,
        min_filter: wgpu::FilterMode::Nearest,
        ..Default::default()
    });
    let bindings = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("camera depth test readback"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(depth),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
        ],
    });
    check(&gpu.fault)?;
    let stride = (4 * SIZE).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test camera depth bytes"),
        size: u64::from(stride) * u64::from(SIZE),
        usage: Buf::COPY_DST | Buf::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("test serialize stored camera depth"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bindings, &[]);
        pass.draw(0..3, 0..1);
    }
    encoder.copy_texture_to_buffer(
        display.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
        },
        display.size(),
    );
    let submission = gpu.queue.submit([encoder.finish()]);
    check(&gpu.fault)?;
    let submission = submission.ok_or("depth copy did not submit")?;
    let slice = buffer.slice(..);
    let (tx, rx) = mpsc::sync_channel(1);
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    gpu.poll(Some(submission))?;
    rx.recv_timeout(TIMEOUT)
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    let read = slice.get_mapped_range().map_err(|e| e.to_string())?;
    let depth = read
        .chunks_exact(stride as usize)
        .flat_map(|row| row[..(4 * SIZE) as usize].as_chunks::<4>().0)
        .map(|&b| u32::from_le_bytes(b))
        .collect();
    drop(read);
    buffer.unmap();
    Ok(depth)
}

fn clear_calibrates_depth_comparison(gpu: &mut GpuRenderer, known: f32) -> Result<()> {
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("test depth compare calibration clear"),
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: gpu.test_camera_depth.as_ref().unwrap(),
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(known),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
    }
    let submitted = gpu.queue.submit([encoder.finish()]);
    check(&gpu.fault)?;
    gpu.poll(Some(submitted.ok_or("depth calibration did not submit")?))?;
    let recovered = sample_real_depth(gpu)?;
    assert_eq!(recovered.len(), (SIZE * SIZE) as usize);
    assert!(
        recovered.iter().all(|&b| b == known.to_bits()),
        "GL depth comparison did not recover the known depth {:?}: first sample {:?}",
        known,
        recovered.first().map(|&b| f32::from_bits(b))
    );
    Ok(())
}

fn pixel(x: f32, y: f32) -> usize {
    let half = 6. * 24_f32.to_radians().tan();
    let sx = (SIZE as f32 * 0.5 * (1. + x / half) - 0.5).round() as usize;
    let sy = (SIZE as f32 * 0.5 * (1. - y / half) - 0.5).round() as usize;
    SIZE as usize * sy + sx
}

fn paint(world: &mut Generated) {
    let mesh = &mut world.meshes[0];
    mesh.normal_paint = Some(Box::new(NormalPaint {
        image: mesh.paint.as_ref().unwrap().image.clone(),
        scale: Scale::new(0.65).unwrap(),
        tangents: vec![Vec3::X.extend(1.); 4].into(),
    }));
}

#[test]
#[ignore = "uses native Mesa llvmpipe, actual stored 1x Depth32Float and blocker attachments"]
fn gpu_live_mask_normal_real_depth_shadow_and_alias_budget() -> Result<()> {
    let mut gpu = GpuRenderer::new()?;
    gpu.msaa_supported = false;
    gpu.test_camera_depth = Some(
        texture(
            &gpu.device,
            "test-only sampled Depth32Float",
            [SIZE; 2],
            DEPTH,
            Tex::TEXTURE_BINDING,
            1,
        )
        .create_view(&Default::default()),
    );
    for known in [0.0_f32, 0.02 / 6.0, 0.123_456_79] {
        clear_calibrates_depth_comparison(&mut gpu, known)?;
    }
    let open = mask_tests::world(false);
    let mut mapped = open.clone();
    paint(&mut mapped);
    let covered = pixel(-0.5, 0.5);
    let hole = pixel(0.5, 0.5);
    for angle in [0., 4.] {
        gpu.set_shadow_angle_degrees(angle)?;
        gpu.upload(&open)?;
        let prior = mask_tests::draw(&mut gpu, &open)?;
        let old_depth = sample_real_depth(&gpu)?;
        assert_eq!(gpu.sample_count(), 1);
        assert_eq!(old_depth.len(), (SIZE * SIZE) as usize);
        assert!((f32::from_bits(old_depth[covered]) - 0.02 / 6.0).abs() <= 1e-7);
        assert_eq!(old_depth[hole], 0);
        assert!(gpu.masked_normal_cameras.is_none());
        let before = gpu.allocated_bytes();
        let blockers = (angle > 0.)
            .then(|| mask_tests::blocker_probes(&mut gpu, &open))
            .transpose()?;
        if let Some([a, b]) = blockers {
            assert_ne!(a, [255; 4]);
            assert_eq!(b, [255; 4]);
        }

        gpu.upload(&mapped)?;
        assert!(gpu.normal_cameras.is_none());
        assert!(gpu.masked_normal_cameras.is_some());
        let actual = mask_tests::draw(&mut gpu, &mapped)?;
        assert_eq!(gpu.allocated_bytes() - before, 4 * 16 + 2 * 2 * 4);
        assert_ne!(
            &actual[4 * covered..4 * covered + 4],
            &prior[4 * covered..4 * covered + 4]
        );
        assert_eq!(
            &actual[4 * hole..4 * hole + 4],
            &prior[4 * hole..4 * hole + 4]
        );
        assert_eq!(sample_real_depth(&gpu)?, old_depth);
        if let Some(depth) = blockers {
            assert_eq!(mask_tests::blocker_probes(&mut gpu, &mapped)?, depth);
        }

        let mut invalid = mapped.clone();
        invalid.meshes[0].normal_paint.as_mut().unwrap().tangents =
            vec![Vec3::X.extend(0.); 4].into();
        assert_eq!(gpu.upload(&invalid).unwrap_err(), texture::NORMAL_PROFILE.1);
        assert!(gpu.masked_normal_cameras.is_some());
        assert_eq!(mask_tests::draw(&mut gpu, &mapped)?, actual);
        assert_eq!(sample_real_depth(&gpu)?, old_depth);

        let mut with_receiver = mask_tests::world(true);
        paint(&mut with_receiver);
        gpu.upload(&with_receiver)?;
        let _ = mask_tests::draw(&mut gpu, &with_receiver)?;
        let forward = sample_real_depth(&gpu)?;
        assert!(f32::from_bits(forward[covered]) > f32::from_bits(forward[hole]));
        assert!(f32::from_bits(forward[hole]) > 0.);
        with_receiver.meshes.reverse();
        gpu.upload(&with_receiver)?;
        let _ = mask_tests::draw(&mut gpu, &with_receiver)?;
        assert_eq!(sample_real_depth(&gpu)?, forward);

        let mut opaque = open.clone();
        opaque.meshes[0].paint.as_mut().unwrap().alpha_cutoff = None;
        gpu.upload(&opaque)?;
        assert!(gpu.masked_normal_cameras.is_none());
        let _ = mask_tests::draw(&mut gpu, &opaque)?;
        let filled = sample_real_depth(&gpu)?;
        assert!(f32::from_bits(filled[hole]) > 0.);
    }
    Ok(())
}

#[test]
#[ignore = "uses native soft attachment and shadow cache on software Mesa"]
fn gpu_live_mask_normal_receiver_edits_distinguish_real_coverage_from_normal_data() -> Result<()> {
    let mut gpu = GpuRenderer::new()?;
    let old = mask_tests::world(true);
    gpu.set_shadow_angle_degrees(4.)?;
    gpu.upload(&old)?;
    let a = mask_tests::draw(&mut gpu, &old)?;
    let expected = mask_tests::receiver_pixels(&a);
    let original_blockers = mask_tests::blocker_probes(&mut gpu, &old)?;
    let mut changed = old.clone();
    paint(&mut changed);
    gpu.upload(&changed)?;
    let b = mask_tests::draw(&mut gpu, &changed)?;
    assert_ne!(a, b, "tangent normals must change some color");
    assert_eq!(mask_tests::receiver_pixels(&b), expected);
    assert_eq!(
        mask_tests::blocker_probes(&mut gpu, &changed)?,
        original_blockers
    );
    let normal = changed.meshes[0].normal_paint.as_mut().unwrap();
    normal.image = make_test_image(1, 1, 4, &[16, 218, 220, 0]);
    normal.scale = Scale::new(1.25).unwrap();
    gpu.upload(&changed)?;
    let c = mask_tests::draw(&mut gpu, &changed)?;
    assert_ne!(b, c, "map edit must alter accepted shading");
    assert_eq!(mask_tests::receiver_pixels(&c), expected);
    assert_eq!(
        mask_tests::blocker_probes(&mut gpu, &changed)?,
        original_blockers
    );
    gpu.invalidate_shadows();
    assert_eq!(mask_tests::draw(&mut gpu, &changed)?, c);
    let mut last = expected;
    for edit in 0..3 {
        let mesh = &mut changed.meshes[0];
        let p = mesh.paint.as_mut().unwrap();
        match edit {
            0 => p.alpha_cutoff = Some(0.49),
            1 => p.alpha_factor = 1.,
            _ => mesh.uv.iter_mut().for_each(|uv| uv.x += 0.5),
        }
        gpu.upload(&changed)?;
        let current = mask_tests::draw(&mut gpu, &changed)?;
        let receiver = mask_tests::receiver_pixels(&current);
        assert_ne!(receiver, last, "coverage stuck after edit {edit}");
        last = receiver;
        gpu.invalidate_shadows();
        assert_eq!(mask_tests::draw(&mut gpu, &changed)?, current);
    }
    Ok(())
}
