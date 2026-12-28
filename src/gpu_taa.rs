//! Real-time ping-pong TAA pass for the interactive native window viewport.
//! Reprojects the previous linear HDR frame via reversed-Z depth and clamps it
//! inside the current 3x3 YCoCg variance AABB to eliminate ghosting while
//! melting hair-card shimmer and sub-pixel edges into silky smooth AA.
use bytemuck::{Pod, Zeroable};
use glam::Mat4;

const HDR_FMT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct TaaUniform {
    inv_curr_vp: [[f32; 4]; 4],
    prev_vp: [[f32; 4]; 4],
    info: [f32; 4], // x=has_history, y=alpha, z=inv_w, w=inv_h
}

struct TaaHistory {
    size: [u32; 2],
    views: [wgpu::TextureView; 2],
    ping: usize,
    prev_vp: Mat4,
    has_history: bool,
    frame_idx: u32,
}

pub(super) struct RealTimeTaa {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    uniform: wgpu::Buffer,
    history: Option<TaaHistory>,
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

impl RealTimeTaa {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rozz-taa-wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("gpu_taa.wgsl").into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rozz-taa-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let p_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rozz-taa-pl"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("rozz-taa-pipe"),
            layout: Some(&p_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_taa"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_taa"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FMT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rozz-taa-samp"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rozz-taa-uni"),
            size: std::mem::size_of::<TaaUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            layout,
            pipeline,
            sampler,
            uniform,
            history: None,
        }
    }

    pub(super) fn next_jitter_ndc(&mut self, width: u32, height: u32) -> [f32; 2] {
        let idx = self.history.as_ref().map_or(0, |h| h.frame_idx);
        let jx = (halton((idx % 8) + 1, 2) - 0.5) * 2.0 / width.max(1) as f32;
        let jy = (halton((idx % 8) + 1, 3) - 0.5) * 2.0 / height.max(1) as f32;
        [jx, jy]
    }

    fn ensure_history(&mut self, device: &wgpu::Device, size: [u32; 2]) -> &mut TaaHistory {
        let needs_new = self.history.as_ref().is_none_or(|h| h.size != size);
        if needs_new {
            let make = |lbl: &str| {
                device
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some(lbl),
                        size: wgpu::Extent3d {
                            width: size[0],
                            height: size[1],
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: HDR_FMT,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                            | wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                        texture_binding_view_dimension: None,
                    })
                    .create_view(&wgpu::TextureViewDescriptor::default())
            };
            self.history = Some(TaaHistory {
                size,
                views: [make("rozz-taa-hist-0"), make("rozz-taa-hist-1")],
                ping: 0,
                prev_vp: Mat4::IDENTITY,
                has_history: false,
                frame_idx: 0,
            });
        }
        self.history.as_mut().unwrap()
    }

    /// Resolve current linear HDR frame into ping-pong TAA history and return the blended view.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn resolve<'a>(
        &'a mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        curr_hdr: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        size: [u32; 2],
        curr_vp: Mat4,
    ) -> &'a wgpu::TextureView {
        let _ = self.ensure_history(device, size);
        let (read_idx, write_idx, prev_vp, has_history) = {
            let h = self.history.as_ref().unwrap();
            (h.ping, 1 - h.ping, h.prev_vp, h.has_history)
        };
        let uni = TaaUniform {
            inv_curr_vp: curr_vp.inverse().to_cols_array_2d(),
            prev_vp: prev_vp.to_cols_array_2d(),
            info: [
                if has_history { 1.0 } else { 0.0 },
                0.14,
                1.0 / size[0].max(1) as f32,
                1.0 / size[1].max(1) as f32,
            ],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uni));

        let bind = {
            let h = self.history.as_ref().unwrap();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rozz-taa-bg"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(curr_hdr),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&h.views[read_idx]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(depth),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.uniform.as_entire_binding(),
                    },
                ],
            })
        };
        {
            let h = self.history.as_ref().unwrap();
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rozz-taa-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &h.views[write_idx],
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.draw(0..3, 0..1);
        }
        let h = self.history.as_mut().unwrap();
        h.ping = write_idx;
        h.prev_vp = curr_vp;
        h.has_history = true;
        h.frame_idx = h.frame_idx.wrapping_add(1);
        &h.views[write_idx]
    }
}
