use super::*;
use std::sync::mpsc;

#[test]
fn native_sdr_format_selection_never_accepts_unorm_or_hdr() {
    let mut caps = wgpu::SurfaceCapabilities {
        formats: vec![Format::Bgra8Unorm, Format::Rgba16Float],
        ..Default::default()
    };
    assert_eq!(choose_format(&caps), None);
    caps.formats.push(Format::Rgba8UnormSrgb);
    assert_eq!(choose_format(&caps), Some(Format::Rgba8UnormSrgb));
    caps.formats.push(Format::Bgra8UnormSrgb);
    assert_eq!(choose_format(&caps), Some(Format::Bgra8UnormSrgb));
}

fn image(device: &wgpu::Device, extent: [u32; 2], format: Format, usage: Tex) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("offscreen surface-test fixture only"),
        size: wgpu::Extent3d {
            width: extent[0],
            height: extent[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

fn append_readback(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    texture: &wgpu::Texture,
) -> wgpu::Buffer {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test readback, not native presentation"),
        size: 256 * u64::from(texture.height()),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: None,
            },
        },
        texture.size(),
    );
    buffer
}

fn read(renderer: &mut GpuRenderer, buffer: &wgpu::Buffer, width: u32) -> Vec<u8> {
    let (tx, rx) = mpsc::sync_channel(1);
    buffer.map_async(wgpu::MapMode::Read, .., move |r| {
        let _ = tx.send(r);
    });
    renderer.wait().unwrap();
    rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
    let value = buffer
        .get_mapped_range(..)
        .unwrap()
        .as_chunks::<256>()
        .0
        .iter()
        .flat_map(|row| row[..width as usize * 4].iter().copied())
        .collect();
    buffer.unmap();
    value
}

#[test]
#[ignore = "requires an available offscreen wgpu adapter; not a native window/throughput check"]
fn gpu_surface_lab_blit_is_srgb_exact_in_both_formats_and_shares_forward_encoder() {
    let mut r = GpuRenderer::new().unwrap();
    let colors: [u8; 16] = [
        17, 39, 231, 127, 211, 101, 63, 0, 0, 128, 255, 255, 19, 237, 42, 128,
    ];
    let input = image(
        &r.device,
        [2, 2],
        COLOR,
        Tex::COPY_DST | Tex::TEXTURE_BINDING,
    );
    r.queue.write_texture(
        input.as_image_copy(),
        &colors,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(8),
            rows_per_image: None,
        },
        input.size(),
    );
    let input_view = input.create_view(&Default::default());
    for format in [Format::Rgba8UnormSrgb, Format::Bgra8UnormSrgb] {
        let output = image(
            &r.device,
            [2, 2],
            format,
            Tex::RENDER_ATTACHMENT | Tex::COPY_SRC,
        );
        let mut encoder = r.device.create_command_encoder(&Default::default());
        let mut blit = Blit::new(&r.device, format);
        let view = output.create_view(&Default::default());
        blit.encode(&r.device, &mut encoder, &input_view, &view, [2, 2]);
        let buffer = append_readback(&r.device, &mut encoder, &output);
        r.queue.submit([encoder.finish()]).unwrap();
        let pixels = read(&mut r, &buffer, 2);
        let mut want = colors;
        for rgba in want.as_chunks_mut::<4>().0 {
            rgba[3] = 255;
            if format == Format::Bgra8UnormSrgb {
                rgba.swap(0, 2);
            }
        }
        assert_eq!(pixels, want, "{format:?}");
    }

    let world = crate::trace::studio_scene().generate().unwrap();
    r.upload(&world).unwrap();
    r.msaa_supported = false;
    r.set_shadow_angle_degrees(0.0).unwrap();
    let (w, h) = (61u32, 43u32);
    let expected = r.render(&world.camera, &world.light, w, h).unwrap();
    let output = image(
        &r.device,
        [w, h],
        Format::Rgba8UnormSrgb,
        Tex::RENDER_ATTACHMENT | Tex::COPY_SRC,
    );
    let out = output.create_view(&Default::default());
    let mut blit = Blit::new(&r.device, Format::Rgba8UnormSrgb);
    let mut buffer = None;
    r.submit(
        &world.camera,
        &world.light,
        w,
        h,
        false,
        Some(&mut |device, enc, input| {
            blit.encode(device, enc, input, &out, [w, h]);
            // Only the test target is copied, never the source of the live pass.
            buffer = Some(append_readback(device, enc, &output));
        }),
    )
    .unwrap();
    let live_target = r.targets.as_ref().unwrap();
    assert!(live_target.for_surface && live_target.readback.is_none());
    assert_eq!(
        live_target.image.usage(),
        Tex::RENDER_ATTACHMENT | Tex::TEXTURE_BINDING
    );
    assert_eq!(read(&mut r, &buffer.unwrap(), w), expected);
}
