//! Hardware GPU instancing for RozzModeling.
//! Renders up to 4096 instances of any procedural or textured/MASK/normal/MR GLB mesh in 1 draw call.
use crate::scene::Scene;
use bytemuck::{bytes_of, Pod, Zeroable};
use glam::{Vec3, Vec4};
use std::mem::size_of;
use wgpu::{BufferUsages as Buf, TextureFormat as Format};

const COLOR_HDR: Format = Format::Rgba16Float;
const DEPTH: Format = Format::Depth32Float;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InstVertex {
    pos: [f32; 3],
    nrm: [f32; 3],
    uv: [f32; 2],
    tangent: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InstData {
    pos_scale: [f32; 4],
    yaw_tint: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InstMat {
    albedo_rough: [f32; 4],
    metal_mask_pad: [f32; 4], // x=metallic, y=mask_cut, z=has_tex, w=has_normal
    extra: [f32; 4],          // x=has_mr, y=normal_scale
}

struct InstGroupCpu {
    vertices: Vec<InstVertex>,
    indices: Vec<u32>,
    instances: Vec<InstData>,
    mat: InstMat,
    image: Option<(u32, u32, Vec<u8>)>,
    normal_img: Option<(u32, u32, Vec<u8>)>,
    mr_img: Option<(u32, u32, Vec<u8>)>,
}

pub(super) struct InstPlan {
    groups: Vec<InstGroupCpu>,
}

impl InstPlan {
    pub(super) fn from_scene(scene: &Scene) -> Self {
        if scene.instances.is_empty() {
            return Self { groups: Vec::new() };
        }
        let mut groups = Vec::new();
        let mut cache = crate::scene::TerrainCache::default();
        for g in &scene.instances {
            if g.transforms.is_empty() {
                continue;
            }
            let Some(obj) = scene.objects.iter().find(|o| o.id == g.source_object) else {
                continue;
            };
            let mut meshes = Vec::new();
            if crate::scene::Placement::from(obj)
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
            let Some(m) = meshes.into_iter().next() else {
                continue;
            };
            if m.vertices.is_empty() || m.indices.is_empty() {
                continue;
            }
            let mut min_p = Vec3::splat(f32::INFINITY);
            let mut max_p = Vec3::splat(f32::NEG_INFINITY);
            for v in &m.vertices {
                min_p = min_p.min(v.position);
                max_p = max_p.max(v.position);
            }
            let pivot = Vec3::new(
                (min_p.x + max_p.x) * 0.5,
                min_p.y,
                (min_p.z + max_p.z) * 0.5,
            );
            let authored_tangents: Option<&[Vec4]> =
                obj.normal_texture.as_deref().map(|n| n.tangents.as_ref());
            let vertices: Vec<InstVertex> = m
                .vertices
                .iter()
                .enumerate()
                .map(|(idx, v)| {
                    let n = v.normal.normalize_or(Vec3::Y);
                    let tan = authored_tangents
                        .and_then(|ts| ts.get(idx).copied())
                        .unwrap_or_else(|| {
                            let fb = if n.x.abs() < 0.9 { Vec3::X } else { Vec3::Z };
                            (fb - n * n.dot(fb)).normalize_or(Vec3::X).extend(1.0)
                        });
                    InstVertex {
                        pos: (v.position - pivot).to_array(),
                        nrm: n.to_array(),
                        uv: m
                            .uv
                            .get(idx)
                            .copied()
                            .unwrap_or(glam::Vec2::ZERO)
                            .to_array(),
                        tangent: tan.to_array(),
                    }
                })
                .collect();
            let instances: Vec<InstData> = g
                .transforms
                .iter()
                .map(|t| InstData {
                    pos_scale: [t.position.x, t.position.y, t.position.z, t.scale],
                    yaw_tint: [t.yaw_deg.to_radians(), t.tint.x, t.tint.y, t.tint.z],
                })
                .collect();
            let mut image = None;
            let mut mask_cut = 0.0f32;
            let mut has_tex = 0.0f32;
            if let Some(bt) = &obj.base_color_texture {
                if let Some(img) = scene.images.get(bt.image) {
                    if let Ok((w, h, rgba)) = img.rgba8() {
                        image = Some((w, h, rgba));
                        has_tex = 1.0;
                        if let Some(cut) = bt.alpha_cutoff {
                            mask_cut = cut as f32 / 255.0;
                        }
                    }
                }
            }
            let mut normal_img = None;
            let mut has_normal = 0.0f32;
            let mut normal_scale = 1.0f32;
            if let Some(nt) = obj.normal_texture.as_deref() {
                if let Some(img) = scene.images.get(nt.image) {
                    if let Ok((w, h, rgba)) = img.rgba8() {
                        normal_img = Some((w, h, rgba));
                        has_normal = 1.0;
                        normal_scale = nt.scale;
                    }
                }
            }
            let mut mr_img = None;
            let mut has_mr = 0.0f32;
            if let Some(mrt) = &obj.metallic_roughness_texture {
                if let Some(img) = scene.images.get(mrt.image) {
                    if let Ok((w, h, rgba)) = img.rgba8() {
                        mr_img = Some((w, h, rgba));
                        has_mr = 1.0;
                    }
                }
            }
            groups.push(InstGroupCpu {
                vertices,
                indices: m.indices,
                instances,
                mat: InstMat {
                    albedo_rough: [
                        obj.material.base_color.x,
                        obj.material.base_color.y,
                        obj.material.base_color.z,
                        obj.material.roughness,
                    ],
                    metal_mask_pad: [obj.material.metallic, mask_cut, has_tex, has_normal],
                    extra: [has_mr, normal_scale, 0.0, 0.0],
                },
                image,
                normal_img,
                mr_img,
            });
        }
        Self { groups }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.groups.is_empty()
    }
}

struct InstGroupGpu {
    vbuf: wgpu::Buffer,
    ibuf: wgpu::Buffer,
    inst_buf: wgpu::Buffer,
    index_count: u32,
    inst_count: u32,
    bind: wgpu::BindGroup,
    #[allow(dead_code)]
    tex: wgpu::Texture,
    #[allow(dead_code)]
    normal_tex: wgpu::Texture,
    #[allow(dead_code)]
    mr_tex: wgpu::Texture,
    #[allow(dead_code)]
    mat_buf: wgpu::Buffer,
}

pub(super) struct InstRenderer {
    scene_bgl: wgpu::BindGroupLayout,
    shadow_bgl: wgpu::BindGroupLayout,
    mat_bgl: wgpu::BindGroupLayout,
    shader: wgpu::ShaderModule,
    tex_sampler: wgpu::Sampler,
    pipelines: [Option<wgpu::RenderPipeline>; 2],
    shadow_pipes: [Option<wgpu::RenderPipeline>; 2],
    groups: Vec<InstGroupGpu>,
}

fn upload_tex(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    format: wgpu::TextureFormat,
    data: &(u32, u32, Vec<u8>),
) -> wgpu::Texture {
    let (tw, th, rgba) = data;
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: *tw,
            height: *th,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(*tw * 4),
            rows_per_image: Some(*th),
        },
        wgpu::Extent3d {
            width: *tw,
            height: *th,
            depth_or_array_layers: 1,
        },
    );
    tex
}

impl InstRenderer {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("instanced shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("gpu_instances.wgsl").into()),
        });
        let tex_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("instanced albedo sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });
        let shadow_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("instanced shadow bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("instanced scene bgl"),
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
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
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
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let tex_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let mat_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("instanced mat bgl"),
            entries: &[
                tex_entry(0),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                tex_entry(3),
                tex_entry(4),
            ],
        });
        Self {
            scene_bgl,
            shadow_bgl,
            mat_bgl,
            shader,
            tex_sampler,
            pipelines: [None, None],
            shadow_pipes: [None, None],
            groups: Vec::new(),
        }
    }

    pub(super) fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        plan: &InstPlan,
        center_shift: Vec3,
    ) {
        self.groups.clear();
        let white = (1, 1, vec![255u8, 255, 255, 255]);
        let flat_n = (1, 1, vec![128u8, 128, 255, 255]);
        for g in &plan.groups {
            let vbuf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("inst vbuf"),
                size: (g.vertices.len() * size_of::<InstVertex>()) as u64,
                usage: Buf::VERTEX | Buf::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&vbuf, 0, bytemuck::cast_slice(&g.vertices));
            let ibuf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("inst ibuf"),
                size: (g.indices.len() * size_of::<u32>()) as u64,
                usage: Buf::INDEX | Buf::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&ibuf, 0, bytemuck::cast_slice(&g.indices));
            let shifted: Vec<InstData> = g
                .instances
                .iter()
                .map(|i| InstData {
                    pos_scale: [
                        i.pos_scale[0] - center_shift.x,
                        i.pos_scale[1] - center_shift.y,
                        i.pos_scale[2] - center_shift.z,
                        i.pos_scale[3],
                    ],
                    yaw_tint: i.yaw_tint,
                })
                .collect();
            let inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("inst transforms"),
                size: (shifted.len() * size_of::<InstData>()) as u64,
                usage: Buf::VERTEX | Buf::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&inst_buf, 0, bytemuck::cast_slice(&shifted));
            let tex = upload_tex(
                device,
                queue,
                "inst base tex",
                wgpu::TextureFormat::Rgba8UnormSrgb,
                g.image.as_ref().unwrap_or(&white),
            );
            let normal_tex = upload_tex(
                device,
                queue,
                "inst normal tex",
                wgpu::TextureFormat::Rgba8Unorm,
                g.normal_img.as_ref().unwrap_or(&flat_n),
            );
            let mr_tex = upload_tex(
                device,
                queue,
                "inst mr tex",
                wgpu::TextureFormat::Rgba8Unorm,
                g.mr_img.as_ref().unwrap_or(&white),
            );
            let tview = tex.create_view(&Default::default());
            let nview = normal_tex.create_view(&Default::default());
            let mrview = mr_tex.create_view(&Default::default());
            let mat_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("inst mat"),
                size: size_of::<InstMat>() as u64,
                usage: Buf::UNIFORM | Buf::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&mat_buf, 0, bytes_of(&g.mat));
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("inst mat bg"),
                layout: &self.mat_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&tview),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.tex_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: mat_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&nview),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&mrview),
                    },
                ],
            });
            self.groups.push(InstGroupGpu {
                vbuf,
                ibuf,
                inst_buf,
                index_count: g.indices.len() as u32,
                inst_count: g.instances.len() as u32,
                bind,
                tex,
                normal_tex,
                mr_tex,
                mat_buf,
            });
        }
    }

    pub(super) fn has_draws(&self) -> bool {
        !self.groups.is_empty()
    }

    fn vertex_buffers() -> [Option<wgpu::VertexBufferLayout<'static>>; 2] {
        [
            Some(wgpu::VertexBufferLayout {
                array_stride: size_of::<InstVertex>() as u64,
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
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x2,
                        offset: 24,
                        shader_location: 2,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x4,
                        offset: 32,
                        shader_location: 3,
                    },
                ],
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: size_of::<InstData>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &[
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x4,
                        offset: 0,
                        shader_location: 4,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x4,
                        offset: 16,
                        shader_location: 5,
                    },
                ],
            }),
        ]
    }

    pub(super) fn draw_shadow(
        &mut self,
        device: &wgpu::Device,
        pass: &mut wgpu::RenderPass<'_>,
        uniform: &wgpu::Buffer,
        soft: bool,
    ) {
        if self.groups.is_empty() {
            return;
        }
        let s_idx = usize::from(soft);
        if self.shadow_pipes[s_idx].is_none() {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("inst shadow layout"),
                bind_group_layouts: &[Some(&self.shadow_bgl)],
                immediate_size: 0,
            });
            let frag_targets = [Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })];
            let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("inst shadow pipe"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &self.shader,
                    entry_point: Some("vs_shadow_inst"),
                    compilation_options: Default::default(),
                    buffers: &Self::vertex_buffers(),
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: soft.then(|| wgpu::FragmentState {
                    module: &self.shader,
                    entry_point: Some("fs_shadow_blocker"),
                    compilation_options: Default::default(),
                    targets: &frag_targets,
                }),
                multiview_mask: None,
                cache: None,
            });
            self.shadow_pipes[s_idx] = Some(pipe);
        }
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("inst shadow bg"),
            layout: &self.shadow_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            }],
        });
        pass.set_pipeline(self.shadow_pipes[s_idx].as_ref().unwrap());
        pass.set_bind_group(0, &bg, &[]);
        for g in &self.groups {
            pass.set_vertex_buffer(0, g.vbuf.slice(..));
            pass.set_vertex_buffer(1, g.inst_buf.slice(..));
            pass.set_index_buffer(g.ibuf.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..g.index_count, 0, 0..g.inst_count);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw(
        &mut self,
        device: &wgpu::Device,
        pass: &mut wgpu::RenderPass<'_>,
        uniform: &wgpu::Buffer,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        env_view: &wgpu::TextureView,
        env_sampler: &wgpu::Sampler,
        gi_view: &wgpu::TextureView,
        samples: u32,
    ) {
        if self.groups.is_empty() {
            return;
        }
        let idx = usize::from(samples > 1);
        if self.pipelines[idx].is_none() {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("inst pipeline layout"),
                bind_group_layouts: &[Some(&self.scene_bgl), Some(&self.mat_bgl)],
                immediate_size: 0,
            });
            let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("inst forward pipe"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &self.shader,
                    entry_point: Some("vs_inst"),
                    compilation_options: Default::default(),
                    buffers: &Self::vertex_buffers(),
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(true),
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
                    entry_point: Some("fs_inst"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: COLOR_HDR,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });
            self.pipelines[idx] = Some(pipe);
        }
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("inst scene bg"),
            layout: &self.scene_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(shadow_sampler),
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
                    resource: wgpu::BindingResource::TextureView(gi_view),
                },
            ],
        });
        pass.set_pipeline(self.pipelines[idx].as_ref().unwrap());
        pass.set_bind_group(0, &bg, &[]);
        for g in &self.groups {
            pass.set_bind_group(1, &g.bind, &[]);
            pass.set_vertex_buffer(0, g.vbuf.slice(..));
            pass.set_vertex_buffer(1, g.inst_buf.slice(..));
            pass.set_index_buffer(g.ibuf.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..g.index_count, 0, 0..g.inst_count);
        }
    }
}
