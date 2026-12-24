//! Depth-sorted BLEND refractive glass pass with:
//!   - Dedicated Front-culled back-face thickness pass (true optical depth per pixel)
//!   - Exponential Beer-Lambert absorption + total internal reflection edge bounce
//!   - Projected additive chromatic caustic focal pools beneath glass objects!
use crate::scene::{Generated, GlassBinding, Scene};
use bytemuck::{bytes_of, Pod, Zeroable};
use glam::Vec3;
use std::mem::size_of;
use wgpu::{BufferUsages as Buf, TextureFormat as Format, TextureUsages as Tex};

const COLOR_HDR: Format = Format::Rgba16Float;
const BACK_FMT: Format = Format::Rgba16Float;
const DEPTH: Format = Format::Depth32Float;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlassVertex {
    position: [f32; 3],
    normal: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlassParams {
    tint_trans: [f32; 4],
    ior_alpha_disp_r: [f32; 4],
    center_rad: [f32; 4],
}

struct GlassDraw {
    vbuf: wgpu::Buffer,
    ibuf: wgpu::Buffer,
    index_count: u32,
    center: Vec3,
    bind: wgpu::BindGroup,
    #[allow(dead_code)]
    params_buf: wgpu::Buffer,
}

pub(super) struct GlassMeshCpu {
    vertices: Vec<GlassVertex>,
    indices: Vec<u32>,
    center: Vec3,
    radius: f32,
    params: GlassParams,
}

pub(super) struct GlassPlan {
    draws: Vec<GlassMeshCpu>,
}

impl GlassPlan {
    pub(super) fn from_scene(scene: &Scene, generated: &Generated) -> Self {
        if scene.glass.is_empty() {
            return Self { draws: Vec::new() };
        }
        let mut draws = Vec::new();
        let mut cache = crate::scene::TerrainCache::default();
        for g in &scene.glass {
            let Some(obj) = scene.objects.iter().find(|o| o.id == g.object) else {
                continue;
            };
            let mut meshes = Vec::new();
            let placement = crate::scene::Placement::from(obj);
            if placement
                .tessellate(
                    &obj.geometry,
                    &mut meshes,
                    &obj.id,
                    &scene.camera,
                    &mut cache,
                )
                .is_err()
            {
                continue;
            }
            for m in meshes {
                if m.vertices.is_empty() || m.indices.is_empty() {
                    continue;
                }
                let mut sum = Vec3::ZERO;
                let mut min_p = Vec3::splat(f32::INFINITY);
                let mut max_p = Vec3::splat(f32::NEG_INFINITY);
                let verts: Vec<GlassVertex> = m
                    .vertices
                    .iter()
                    .map(|v| {
                        sum += v.position;
                        min_p = min_p.min(v.position);
                        max_p = max_p.max(v.position);
                        GlassVertex {
                            position: v.position.to_array(),
                            normal: v.normal.normalize_or(Vec3::Y).to_array(),
                        }
                    })
                    .collect();
                let center = sum / verts.len() as f32;
                let half = (max_p - min_p) * 0.5;
                let radius = half.y.max(half.x.max(half.z)).max(0.05);
                let _ = generated;
                draws.push(GlassMeshCpu {
                    vertices: verts,
                    indices: m.indices,
                    center,
                    radius,
                    params: glass_params(g, center, radius),
                });
            }
        }
        Self { draws }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.draws.is_empty()
    }
}

fn glass_params(g: &GlassBinding, center: Vec3, radius: f32) -> GlassParams {
    GlassParams {
        tint_trans: [g.tint.x, g.tint.y, g.tint.z, g.transmission],
        ior_alpha_disp_r: [g.ior, g.alpha, g.dispersion, g.roughness],
        center_rad: [center.x, center.y, center.z, radius],
    }
}

pub(super) struct GlassRenderer {
    scene_bgl: wgpu::BindGroupLayout,
    back_bgl: wgpu::BindGroupLayout,
    params_bgl: wgpu::BindGroupLayout,
    shader: wgpu::ShaderModule,
    sampler: wgpu::Sampler,
    pipelines: [Option<wgpu::RenderPipeline>; 2],
    caustic_pipelines: [Option<wgpu::RenderPipeline>; 2],
    back_pipe: Option<wgpu::RenderPipeline>,
    scene_copy: Option<(wgpu::Texture, wgpu::TextureView, [u32; 2])>,
    back_dist: Option<(wgpu::Texture, wgpu::TextureView, [u32; 2])>,
    draws: Vec<GlassDraw>,
}

impl GlassRenderer {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("glass shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("gpu_glass.wgsl").into()),
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("glass linear sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let back_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("glass back bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("glass scene bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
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
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let params_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("glass params bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        Self {
            scene_bgl,
            back_bgl,
            params_bgl,
            shader,
            sampler,
            pipelines: [None, None],
            caustic_pipelines: [None, None],
            back_pipe: None,
            scene_copy: None,
            back_dist: None,
            draws: Vec::new(),
        }
    }

    pub(super) fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        plan: &GlassPlan,
        center_shift: Vec3,
    ) {
        self.draws.clear();
        for d in &plan.draws {
            let shifted: Vec<GlassVertex> = d
                .vertices
                .iter()
                .map(|v| GlassVertex {
                    position: [
                        v.position[0] - center_shift.x,
                        v.position[1] - center_shift.y,
                        v.position[2] - center_shift.z,
                    ],
                    normal: v.normal,
                })
                .collect();
            let vbuf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("glass vbuf"),
                size: (shifted.len() * size_of::<GlassVertex>()) as u64,
                usage: Buf::VERTEX | Buf::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&vbuf, 0, bytemuck::cast_slice(&shifted));
            let ibuf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("glass ibuf"),
                size: (d.indices.len() * size_of::<u32>()) as u64,
                usage: Buf::INDEX | Buf::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&ibuf, 0, bytemuck::cast_slice(&d.indices));
            let sc = d.center - center_shift;
            let mut p = d.params;
            p.center_rad = [sc.x, sc.y, sc.z, d.radius];
            let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("glass params"),
                size: size_of::<GlassParams>() as u64,
                usage: Buf::UNIFORM | Buf::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&params_buf, 0, bytes_of(&p));
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("glass params bg"),
                layout: &self.params_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                }],
            });
            self.draws.push(GlassDraw {
                vbuf,
                ibuf,
                index_count: d.indices.len() as u32,
                center: sc,
                bind,
                params_buf,
            });
        }
    }

    pub(super) fn has_draws(&self) -> bool {
        !self.draws.is_empty()
    }

    fn ensure_back_pipe(&mut self, device: &wgpu::Device) -> &wgpu::RenderPipeline {
        if self.back_pipe.is_none() {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("glass back layout"),
                bind_group_layouts: &[Some(&self.back_bgl)],
                immediate_size: 0,
            });
            let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("glass back thickness pipe"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &self.shader,
                    entry_point: Some("vs_glass"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: size_of::<GlassVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &[
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x3,
                                offset: 0,
                                shader_location: 0,
                            },
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x3,
                                offset: 12,
                                shader_location: 1,
                            },
                        ],
                    })],
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: Some(wgpu::Face::Front),
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &self.shader,
                    entry_point: Some("fs_glass_back"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: BACK_FMT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });
            self.back_pipe = Some(pipe);
        }
        self.back_pipe.as_ref().unwrap()
    }

    fn ensure_pipelines(&mut self, device: &wgpu::Device, samples: u32) {
        let idx = usize::from(samples > 1);
        if self.pipelines[idx].is_none() {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("glass pipeline layout"),
                bind_group_layouts: &[Some(&self.scene_bgl), Some(&self.params_bgl)],
                immediate_size: 0,
            });
            let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("glass blend pipeline"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &self.shader,
                    entry_point: Some("vs_glass"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: size_of::<GlassVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &[
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x3,
                                offset: 0,
                                shader_location: 0,
                            },
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x3,
                                offset: 12,
                                shader_location: 1,
                            },
                        ],
                    })],
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: samples,
                    ..Default::default()
                },
                fragment: Some(wgpu::FragmentState {
                    module: &self.shader,
                    entry_point: Some("fs_glass"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: COLOR_HDR,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });
            self.pipelines[idx] = Some(pipe);
        }
        if self.caustic_pipelines[idx].is_none() {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("glass caustic layout"),
                bind_group_layouts: &[Some(&self.scene_bgl), Some(&self.params_bgl)],
                immediate_size: 0,
            });
            let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("glass caustic pipe"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &self.shader,
                    entry_point: Some("vs_caustic"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: size_of::<GlassVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &[
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x3,
                                offset: 0,
                                shader_location: 0,
                            },
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x3,
                                offset: 12,
                                shader_location: 1,
                            },
                        ],
                    })],
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: samples,
                    ..Default::default()
                },
                fragment: Some(wgpu::FragmentState {
                    module: &self.shader,
                    entry_point: Some("fs_caustic"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: COLOR_HDR,
                        blend: Some(wgpu::BlendState {
                            color: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::SrcAlpha,
                                dst_factor: wgpu::BlendFactor::One,
                                operation: wgpu::BlendOperation::Add,
                            },
                            alpha: wgpu::BlendComponent::REPLACE,
                        }),
                        write_mask: wgpu::ColorWrites::COLOR,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });
            self.caustic_pipelines[idx] = Some(pipe);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        uniform: &wgpu::Buffer,
        resolved_tex: &wgpu::Texture,
        color_view: &wgpu::TextureView,
        resolve_target: Option<&wgpu::TextureView>,
        depth_view: &wgpu::TextureView,
        env_view: &wgpu::TextureView,
        env_sampler: &wgpu::Sampler,
        eye_shifted: Vec3,
        edge: [u32; 2],
        samples: u32,
    ) {
        if self.draws.is_empty() {
            return;
        }
        if self
            .scene_copy
            .as_ref()
            .is_none_or(|(_, _, sz)| *sz != edge)
        {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("glass scene copy"),
                size: wgpu::Extent3d {
                    width: edge[0],
                    height: edge[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: COLOR_HDR,
                usage: Tex::COPY_DST | Tex::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&Default::default());
            self.scene_copy = Some((tex, view, edge));
        }
        if self.back_dist.as_ref().is_none_or(|(_, _, sz)| *sz != edge) {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("glass back thickness"),
                size: wgpu::Extent3d {
                    width: edge[0],
                    height: edge[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: BACK_FMT,
                usage: Tex::RENDER_ATTACHMENT | Tex::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&Default::default());
            self.back_dist = Some((tex, view, edge));
        }

        // Ensure all pipelines upfront before borrowing scene_copy / back_dist views.
        self.ensure_back_pipe(device);
        self.ensure_pipelines(device, samples);

        // 1. Copy opaque linear HDR buffer for screen-space Snell refraction.
        {
            let (copy_tex, _, _) = self.scene_copy.as_ref().unwrap();
            encoder.copy_texture_to_texture(
                resolved_tex.as_image_copy(),
                copy_tex.as_image_copy(),
                wgpu::Extent3d {
                    width: edge[0],
                    height: edge[1],
                    depth_or_array_layers: 1,
                },
            );
        }

        // 2. Render Front-culled back-face distances for true optical thickness!
        let back_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("glass back bg"),
            layout: &self.back_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            }],
        });
        {
            let (_, back_view, _) = self.back_dist.as_ref().unwrap();
            let mut bpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("glass back thickness pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: back_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            bpass.set_pipeline(self.back_pipe.as_ref().unwrap());
            bpass.set_bind_group(0, &back_bg, &[]);
            for d in &self.draws {
                bpass.set_vertex_buffer(0, d.vbuf.slice(..));
                bpass.set_index_buffer(d.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                bpass.draw_indexed(0..d.index_count, 0, 0..1);
            }
        }

        // 3. Render additive projected chromatic caustics + depth-sorted BLEND glass!
        let (_, copy_view, _) = self.scene_copy.as_ref().unwrap();
        let (_, back_view, _) = self.back_dist.as_ref().unwrap();
        let scene_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("glass scene bg"),
            layout: &self.scene_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(copy_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(env_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(env_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(back_view),
                },
            ],
        });

        let mut order: Vec<usize> = (0..self.draws.len()).collect();
        order.sort_by(|&a, &b| {
            let da = (self.draws[a].center - eye_shifted).length_squared();
            let db = (self.draws[b].center - eye_shifted).length_squared();
            db.total_cmp(&da)
        });

        let idx = usize::from(samples > 1);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("glass blend pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                depth_slice: None,
                resolve_target,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: if resolve_target.is_some() {
                        wgpu::StoreOp::Discard
                    } else {
                        wgpu::StoreOp::Store
                    },
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_bind_group(0, &scene_bg, &[]);
        // Real Jacobian light-space refractive caustics first (3 RGB dispersion instances per mesh!)
        pass.set_pipeline(self.caustic_pipelines[idx].as_ref().unwrap());
        for &di in &order {
            let d = &self.draws[di];
            pass.set_bind_group(1, &d.bind, &[]);
            pass.set_vertex_buffer(0, d.vbuf.slice(..));
            pass.set_index_buffer(d.ibuf.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..d.index_count, 0, 0..3);
        }
        // Depth-sorted refractive glass bodies second
        pass.set_pipeline(self.pipelines[idx].as_ref().unwrap());
        for di in order {
            let d = &self.draws[di];
            pass.set_bind_group(1, &d.bind, &[]);
            pass.set_vertex_buffer(0, d.vbuf.slice(..));
            pass.set_index_buffer(d.ibuf.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..d.index_count, 0, 0..1);
        }
    }
}
