//! Multi-pass TRUE HDR GPU post-process shared by offscreen PNG and live native
//! Surface viewports:
//!   - 2-level separable Gaussian HDR bloom pyramid (W/2 tight + W/4 wide veil
//!     with 4-tap Karis firefly suppression — zero ringing, zero double edges!).
//!   - Depth-based XeGTAO contact AO, crevice micro-contrast, Vogel Bokeh DOF,
//!     height-layered aerial haze, screen-space volumetric sun shafts, silky
//!     Kodak filmic halation, AgX Punchy tone mapping, and subtle vignette.
use super::COLOR;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use std::cell::RefCell;

const BLOOM_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

const BLOOM_WGSL: &str = r#"
struct BloomStep {
    // xy = sample step in UV (1/w, 0) or (0, 1/h)
    dir: vec4f,
}

@group(0) @binding(0) var b_src: texture_2d<f32>;
@group(0) @binding(1) var b_samp: sampler;
@group(0) @binding(2) var<uniform> b_step: BloomStep;

struct BloomPoint {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
}

@vertex fn vs_bloom(@builtin(vertex_index) index: u32) -> BloomPoint {
    let p = vec2f(f32((index << 1u) & 2u), f32(index & 2u)) * 2.0 - 1.0;
    let uv = vec2f(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return BloomPoint(vec4f(p, 0.0, 1.0), uv);
}

fn b_luma(c: vec3f) -> f32 {
    return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

fn b_threshold(c: vec3f) -> vec3f {
    let clamped = min(max(c, vec3f(0.0)), vec3f(6.0));
    let y = b_luma(clamped);
    let threshold = 1.05;
    let knee = 0.45;
    let soft = clamp((y - threshold + knee) / (2.0 * knee), 0.0, 1.0);
    let contrib = max(y - threshold, 0.0) + soft * soft * knee * 0.5;
    return clamped * (contrib / max(y, 0.0001));
}

// 4-tap Karis-weighted box prefilter into W/2 x H/2: eliminates 1-px fireflies
// and guarantees smooth, ghost-free Gaussian bloom even on razor-thin backlit metal rims.
@fragment fn fs_bloom_prefilter(in: BloomPoint) -> @location(0) vec4f {
    let o = b_step.dir.xy * 0.5;
    let c0 = b_threshold(textureSampleLevel(b_src, b_samp, clamp(in.uv + vec2f(-o.x, -o.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb);
    let c1 = b_threshold(textureSampleLevel(b_src, b_samp, clamp(in.uv + vec2f( o.x, -o.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb);
    let c2 = b_threshold(textureSampleLevel(b_src, b_samp, clamp(in.uv + vec2f(-o.x,  o.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb);
    let c3 = b_threshold(textureSampleLevel(b_src, b_samp, clamp(in.uv + vec2f( o.x,  o.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb);
    let w0 = 1.0 / (1.0 + b_luma(c0));
    let w1 = 1.0 / (1.0 + b_luma(c1));
    let w2 = 1.0 / (1.0 + b_luma(c2));
    let w3 = 1.0 / (1.0 + b_luma(c3));
    let out_c = (c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3) / max(w0 + w1 + w2 + w3, 1e-4);
    return vec4f(out_c, 1.0);
}

// Smooth 4-tap tent downsample from W/2 -> W/4.
@fragment fn fs_bloom_down(in: BloomPoint) -> @location(0) vec4f {
    let o = b_step.dir.xy * 0.5;
    let c0 = textureSampleLevel(b_src, b_samp, clamp(in.uv + vec2f(-o.x, -o.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb;
    let c1 = textureSampleLevel(b_src, b_samp, clamp(in.uv + vec2f( o.x, -o.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb;
    let c2 = textureSampleLevel(b_src, b_samp, clamp(in.uv + vec2f(-o.x,  o.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb;
    let c3 = textureSampleLevel(b_src, b_samp, clamp(in.uv + vec2f( o.x,  o.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb;
    return vec4f((c0 + c1 + c2 + c3) * 0.25, 1.0);
}

// Exact normalized 9-tap linearly interpolated Gaussian blur (equivalent to 17-tap, sigma ~ 3.0).
// Mathematically zero ringing, zero ghosting, zero stipple.
@fragment fn fs_bloom_blur(in: BloomPoint) -> @location(0) vec4f {
    let d = b_step.dir.xy;
    var acc = textureSampleLevel(b_src, b_samp, in.uv, 0.0).rgb * 0.13298;
    let o1 = d * 1.3913;
    let o2 = d * 3.2609;
    let o3 = d * 5.1304;
    let o4 = d * 7.0000;
    acc += (textureSampleLevel(b_src, b_samp, clamp(in.uv + o1, vec2f(0.0), vec2f(1.0)), 0.0).rgb
          + textureSampleLevel(b_src, b_samp, clamp(in.uv - o1, vec2f(0.0), vec2f(1.0)), 0.0).rgb) * 0.23232;
    acc += (textureSampleLevel(b_src, b_samp, clamp(in.uv + o2, vec2f(0.0), vec2f(1.0)), 0.0).rgb
          + textureSampleLevel(b_src, b_samp, clamp(in.uv - o2, vec2f(0.0), vec2f(1.0)), 0.0).rgb) * 0.13532;
    acc += (textureSampleLevel(b_src, b_samp, clamp(in.uv + o3, vec2f(0.0), vec2f(1.0)), 0.0).rgb
          + textureSampleLevel(b_src, b_samp, clamp(in.uv - o3, vec2f(0.0), vec2f(1.0)), 0.0).rgb) * 0.05110;
    acc += (textureSampleLevel(b_src, b_samp, clamp(in.uv + o4, vec2f(0.0), vec2f(1.0)), 0.0).rgb
          + textureSampleLevel(b_src, b_samp, clamp(in.uv - o4, vec2f(0.0), vec2f(1.0)), 0.0).rgb) * 0.01478;
    return vec4f(acc, 1.0);
}
"#;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(super) struct PostParams {
    sun_info: [f32; 4],
    sun_tint: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct BloomStep {
    dir: [f32; 4],
}

impl PostParams {
    pub(super) fn from_camera_sun(
        camera_clip: Mat4,
        forward: Vec3,
        sun_dir: Vec3,
        radiance: Vec3,
        exposure_ev: f32,
    ) -> Self {
        let dot_fwd = sun_dir.dot(forward);
        let (sun_uv, sun_vis) = if dot_fwd > 0.12 {
            let clip = camera_clip * Vec4::new(sun_dir.x, sun_dir.y, sun_dir.z, 0.0);
            if clip.w.abs() > 1e-4 {
                let ndc_x = clip.x / clip.w;
                let ndc_y = clip.y / clip.w;
                let uv_x = ndc_x * 0.5 + 0.5;
                let uv_y = 0.5 - ndc_y * 0.5;
                let off_screen = ((uv_x - 0.5).abs().max((uv_y - 0.5).abs()) - 0.5).max(0.0);
                let edge_fade = (1.0 - off_screen * 1.4).clamp(0.0, 1.0);
                let angle_fade = ((dot_fwd - 0.12) / 0.45).clamp(0.0, 1.0);
                let elev_fade = ((sun_dir.y + 0.02) / 0.18).clamp(0.0, 1.0);
                ([uv_x, uv_y], edge_fade * angle_fade * elev_fade)
            } else {
                ([0.5, 0.5], 0.0)
            }
        } else {
            ([0.5, 0.5], 0.0)
        };
        let peak = radiance.x.max(radiance.y).max(radiance.z).max(1e-4);
        let tint = radiance / peak;
        Self {
            sun_info: [
                sun_uv[0],
                sun_uv[1],
                sun_vis,
                2.0_f32.powf(exposure_ev.clamp(-4.0, 4.0)),
            ],
            sun_tint: [tint.x, tint.y, tint.z, 0.0042],
        }
    }
}

struct Variant {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
}

struct BloomTargets {
    full_size: [u32; 2],
    a_main: wgpu::TextureView,
    a_tmp: wgpu::TextureView,
    b_main: wgpu::TextureView,
    b_tmp: wgpu::TextureView,
    step_full: wgpu::Buffer,
    step_h_a: wgpu::Buffer,
    step_v_a: wgpu::Buffer,
    step_down_b: wgpu::Buffer,
    step_h_b: wgpu::Buffer,
    step_v_b: wgpu::Buffer,
}

fn make_bloom_tex(device: &wgpu::Device, label: &str, w: u32, h: u32) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: w.max(1),
                height: h.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: BLOOM_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
        .create_view(&Default::default())
}

fn make_step_buf(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    dx: f32,
    dy: f32,
) -> wgpu::Buffer {
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size_of::<BloomStep>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let val = BloomStep {
        dir: [dx, dy, 0.0, 0.0],
    };
    queue.write_buffer(&buf, 0, bytemuck::bytes_of(&val));
    buf
}

impl BloomTargets {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, full_size: [u32; 2]) -> Self {
        let [fw, fh] = [full_size[0].max(1), full_size[1].max(1)];
        let [aw, ah] = [(fw / 2).max(1), (fh / 2).max(1)];
        let [bw, bh] = [(aw / 2).max(1), (ah / 2).max(1)];
        Self {
            full_size,
            a_main: make_bloom_tex(device, "bloom tight A", aw, ah),
            a_tmp: make_bloom_tex(device, "bloom tight tmp", aw, ah),
            b_main: make_bloom_tex(device, "bloom wide B", bw, bh),
            b_tmp: make_bloom_tex(device, "bloom wide tmp", bw, bh),
            step_full: make_step_buf(
                device,
                queue,
                "bloom step full",
                1.0 / fw as f32,
                1.0 / fh as f32,
            ),
            step_h_a: make_step_buf(device, queue, "bloom step h a", 1.0 / aw as f32, 0.0),
            step_v_a: make_step_buf(device, queue, "bloom step v a", 0.0, 1.0 / ah as f32),
            step_down_b: make_step_buf(
                device,
                queue,
                "bloom step down b",
                1.0 / aw as f32,
                1.0 / ah as f32,
            ),
            step_h_b: make_step_buf(device, queue, "bloom step h b", 1.0 / bw as f32, 0.0),
            step_v_b: make_step_buf(device, queue, "bloom step v b", 0.0, 1.0 / bh as f32),
        }
    }
}

pub(super) struct PostProcessor {
    sampler: wgpu::Sampler,
    uniform: wgpu::Buffer,
    single: Variant,
    multi: Variant,
    bloom_layout: wgpu::BindGroupLayout,
    bloom_prefilter: wgpu::RenderPipeline,
    bloom_down: wgpu::RenderPipeline,
    bloom_blur: wgpu::RenderPipeline,
    bloom_targets: RefCell<Option<BloomTargets>>,
}

fn build_bloom_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    pipe_layout: &wgpu::PipelineLayout,
    label: &str,
    entry: &str,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(pipe_layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_bloom"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(entry),
            targets: &[Some(wgpu::ColorTargetState {
                format: BLOOM_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

fn build_variant(device: &wgpu::Device, label: &str, source: &str, multisampled: bool) -> Variant {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let tex_float = wgpu::BindingType::Texture {
        sample_type: wgpu::TextureSampleType::Float { filterable: true },
        view_dimension: wgpu::TextureViewDimension::D2,
        multisampled: false,
    };
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: tex_float,
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: tex_float,
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: tex_float,
                count: None,
            },
        ],
    });
    let pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&pipe_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_post"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_post"),
            targets: &[Some(wgpu::ColorTargetState {
                format: COLOR,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    Variant { layout, pipeline }
}

impl PostProcessor {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let template = include_str!("gpu_post.wgsl");
        let single_src = template.replace("/*DEPTH_TYPE*/", "texture_depth_2d");
        let multi_src = template.replace("/*DEPTH_TYPE*/", "texture_depth_multisampled_2d");
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("post process linear"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("post process params"),
            size: size_of::<PostParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bloom_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gaussian bloom"),
            source: wgpu::ShaderSource::Wgsl(BLOOM_WGSL.into()),
        });
        let bloom_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gaussian bloom layout"),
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
            ],
        });
        let bloom_pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gaussian bloom pipe layout"),
            bind_group_layouts: &[Some(&bloom_layout)],
            immediate_size: 0,
        });
        let bloom_prefilter = build_bloom_pipeline(
            device,
            &bloom_shader,
            &bloom_pipe_layout,
            "bloom prefilter",
            "fs_bloom_prefilter",
        );
        let bloom_down = build_bloom_pipeline(
            device,
            &bloom_shader,
            &bloom_pipe_layout,
            "bloom down",
            "fs_bloom_down",
        );
        let bloom_blur = build_bloom_pipeline(
            device,
            &bloom_shader,
            &bloom_pipe_layout,
            "bloom blur",
            "fs_bloom_blur",
        );
        Self {
            sampler,
            uniform,
            single: build_variant(device, "post process 1x", &single_src, false),
            multi: build_variant(device, "post process msaa", &multi_src, true),
            bloom_layout,
            bloom_prefilter,
            bloom_down,
            bloom_blur,
            bloom_targets: RefCell::new(None),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_bloom_pass(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::RenderPipeline,
        label: &str,
        src: &wgpu::TextureView,
        dst: &wgpu::TextureView,
        step_buf: &wgpu::Buffer,
    ) {
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.bloom_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(src),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: step_buf.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(label),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: dst,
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
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.draw(0..3, 0..1);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        target: &wgpu::TextureView,
        full_size: [u32; 2],
        multisampled: bool,
        params: PostParams,
    ) {
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&params));

        let mut bt_slot = self.bloom_targets.borrow_mut();
        if bt_slot.as_ref().is_none_or(|b| b.full_size != full_size) {
            *bt_slot = Some(BloomTargets::new(device, queue, full_size));
        }
        let bt = bt_slot.as_ref().unwrap();

        // 2-level separable Gaussian HDR bloom pyramid (tight W/2 + wide W/4).
        self.run_bloom_pass(
            device,
            encoder,
            &self.bloom_prefilter,
            "bloom prefilter",
            source,
            &bt.a_main,
            &bt.step_full,
        );
        self.run_bloom_pass(
            device,
            encoder,
            &self.bloom_blur,
            "bloom tight H",
            &bt.a_main,
            &bt.a_tmp,
            &bt.step_h_a,
        );
        self.run_bloom_pass(
            device,
            encoder,
            &self.bloom_blur,
            "bloom tight V",
            &bt.a_tmp,
            &bt.a_main,
            &bt.step_v_a,
        );
        self.run_bloom_pass(
            device,
            encoder,
            &self.bloom_down,
            "bloom down B",
            &bt.a_main,
            &bt.b_main,
            &bt.step_down_b,
        );
        self.run_bloom_pass(
            device,
            encoder,
            &self.bloom_blur,
            "bloom wide H",
            &bt.b_main,
            &bt.b_tmp,
            &bt.step_h_b,
        );
        self.run_bloom_pass(
            device,
            encoder,
            &self.bloom_blur,
            "bloom wide V",
            &bt.b_tmp,
            &bt.b_main,
            &bt.step_v_b,
        );

        let variant = if multisampled {
            &self.multi
        } else {
            &self.single
        };
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("post process bind"),
            layout: &variant.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(source),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(depth),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&bt.a_main),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&bt.b_main),
                },
            ],
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("post process"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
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
        pass.set_pipeline(&variant.pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.draw(0..3, 0..1);
    }
}
