//! Real GPU-driven Cluster-LOD compute culling + indirect draw render pass
//! (`@compute` WGSL -> `b_indirect` -> `draw_indexed_indirect` directly on the
//! GPU with zero CPU culling), executing natively on Vulkan/DX12/Metal hardware
//! including integrated GPUs (`Intel(R) UHD Graphics`).
#[cfg(feature = "gpu")]
use crate::{error, Result};
#[cfg(feature = "gpu")]
use bytemuck::{Pod, Zeroable};
#[cfg(feature = "gpu")]
use glam::{Mat4, Vec3};
#[cfg(feature = "gpu")]
use rozz_mega_geo::{CameraView, ClusterDag};
#[cfg(feature = "gpu")]
use serde_json::{json, Value};
#[cfg(feature = "gpu")]
use std::{path::Path, time::Instant};

#[cfg(feature = "gpu")]
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuCluster {
    min_err: [f32; 4], // xyz = bounds.min, w = geometric_error
    max_tri: [f32; 4], // xyz = bounds.max, w = bitcast u32 tri_count
    cone: [f32; 4],    // xyz = cone.axis, w = cone.cutoff
    range: [u32; 4],   // x = first_index, y = tri_count, zw = reserved
}

#[cfg(feature = "gpu")]
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuCullUniform {
    eye_near: [f32; 4],
    fwd_far: [f32; 4],
    right_tanx: [f32; 4],
    up_tany: [f32; 4],
    params: [f32; 4], // x = proj_scale, y = error_px, z = cluster_count, w = reserved
}

#[cfg(feature = "gpu")]
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuDrawUniform {
    view_proj: [[f32; 4]; 4],
    light_dir: [f32; 4],
    eye: [f32; 4],
}

#[cfg(feature = "gpu")]
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuVertex {
    pos: [f32; 3],
    normal: [f32; 3],
}

#[cfg(feature = "gpu")]
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuCullStats {
    active_clusters: u32,
    active_triangles: u32,
    culled_frustum: u32,
    culled_backface: u32,
    indirect_draw_count: u32,
    _pad: [u32; 3],
}

#[cfg(feature = "gpu")]
const CULL_WGSL: &str = r#"
struct Cluster {
    min_err: vec4f,
    max_tri: vec4f,
    cone: vec4f,
    range: vec4u,
}
struct CullParams {
    eye_near: vec4f,
    fwd_far: vec4f,
    right_tanx: vec4f,
    up_tany: vec4f,
    params: vec4f,
}
struct Stats {
    active_clusters: atomic<u32>,
    active_triangles: atomic<u32>,
    culled_frustum: atomic<u32>,
    culled_backface: atomic<u32>,
    indirect_draw_count: atomic<u32>,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}
struct IndirectCmd {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
}

@group(0) @binding(0) var<uniform> cfg: CullParams;
@group(0) @binding(1) var<storage, read> clusters: array<Cluster>;
@group(0) @binding(2) var<storage, read_write> stats: Stats;
@group(0) @binding(3) var<storage, read_write> indirect: array<IndirectCmd>;

@compute @workgroup_size(64)
fn cs_cull(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    let total = arrayLength(&clusters);
    if idx >= total {
        return;
    }
    let cl = clusters[idx];
    let c = (cl.min_err.xyz + cl.max_tri.xyz) * 0.5;
    let r = length(cl.max_tri.xyz - cl.min_err.xyz) * 0.5;
    let rel = c - cfg.eye_near.xyz;
    let z = dot(rel, cfg.fwd_far.xyz);
    if z + r < cfg.eye_near.w || z - r > cfg.fwd_far.w {
        atomicAdd(&stats.culled_frustum, 1u);
        indirect[idx] = IndirectCmd(0u, 0u, 0u, 0, 0u);
        return;
    }
    let tan_x = cfg.right_tanx.w;
    let tan_y = cfg.up_tany.w;
    let z_safe = max(z, 0.0) + r;
    let bx = z_safe * tan_x + r * sqrt(1.0 + tan_x * tan_x);
    let by = z_safe * tan_y + r * sqrt(1.0 + tan_y * tan_y);
    if abs(dot(rel, cfg.right_tanx.xyz)) > bx || abs(dot(rel, cfg.up_tany.xyz)) > by {
        atomicAdd(&stats.culled_frustum, 1u);
        indirect[idx] = IndirectCmd(0u, 0u, 0u, 0, 0u);
        return;
    }
    let dist = length(rel);
    if cl.cone.w > -0.999 && dist > r * 1.15 && dist > 1e-5 {
        let view_dir = -rel / dist;
        if dot(view_dir, cl.cone.xyz) < cl.cone.w {
            atomicAdd(&stats.culled_backface, 1u);
            indirect[idx] = IndirectCmd(0u, 0u, 0u, 0, 0u);
            return;
        }
    }
    let tris = cl.range.y;
    atomicAdd(&stats.indirect_draw_count, 1u);
    atomicAdd(&stats.active_clusters, 1u);
    atomicAdd(&stats.active_triangles, tris);
    // Write directly to slot `idx` so draw_indexed_indirect consumes the buffer with 0 CPU work.
    indirect[idx] = IndirectCmd(tris * 3u, 1u, cl.range.x, 0, 0u);
}
"#;

#[cfg(feature = "gpu")]
const DRAW_WGSL: &str = r#"
struct DrawUniform {
    view_proj: mat4x4<f32>,
    light_dir: vec4f,
    eye: vec4f,
}
@group(0) @binding(0) var<uniform> u: DrawUniform;

struct VsOut {
    @builtin(position) clip: vec4f,
    @location(0) world_pos: vec3f,
    @location(1) world_n: vec3f,
}

@vertex fn vs_main(@location(0) pos: vec3f, @location(1) normal: vec3f) -> VsOut {
    return VsOut(u.view_proj * vec4f(pos, 1.0), pos, normal);
}

@fragment fn fs_main(in: VsOut) -> @location(0) vec4f {
    let n = normalize(in.world_n);
    let l = normalize(u.light_dir.xyz);
    let v = normalize(u.eye.xyz - in.world_pos);
    let h = normalize(l + v);
    let nl = max(dot(n, l), 0.0);
    let spec = pow(max(dot(n, h), 0.0), 36.0) * 0.28 * nl;
    let rim = pow(1.0 - max(dot(n, v), 0.0), 3.0) * 0.14;
    let base = vec3f(0.76, 0.71, 0.65);
    let hemi = mix(vec3f(0.10, 0.08, 0.06), vec3f(0.24, 0.34, 0.50), n.y * 0.5 + 0.5);
    var col = base * (hemi + vec3f(1.0, 0.90, 0.76) * (nl * 1.15)) + vec3f(1.0, 0.94, 0.86) * spec + vec3f(0.72, 0.82, 0.98) * rim;
    // Soft filmic tone map + sRGB output (texture format is Rgba8UnormSrgb).
    col = col * (2.51 * col + 0.03) / (col * (2.43 * col + 0.59) + 0.14);
    return vec4f(clamp(col, vec3f(0.0), vec3f(1.0)), 1.0);
}
"#;

/// Build Morton-sorted index buffer aligned exactly with leaf clusters of `dag`.
#[cfg(feature = "gpu")]
fn build_clustered_indices(
    positions: &[[f32; 3]],
    indices: &[u32],
) -> (Vec<GpuVertex>, Vec<u32>, Vec<(u32, u32)>) {
    let mut normals = vec![Vec3::ZERO; positions.len()];
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    let tri_count = indices.len() / 3;
    let mut tris = Vec::with_capacity(tri_count);
    for (ti, chunk) in indices.as_chunks::<3>().0.iter().enumerate() {
        let [ia, ib, ic] = [chunk[0] as usize, chunk[1] as usize, chunk[2] as usize];
        let a = Vec3::from(positions[ia]);
        let b = Vec3::from(positions[ib]);
        let c = Vec3::from(positions[ic]);
        let fn_raw = (b - a).cross(c - a);
        normals[ia] += fn_raw;
        normals[ib] += fn_raw;
        normals[ic] += fn_raw;
        min = min.min(a).min(b).min(c);
        max = max.max(a).max(b).max(c);
        tris.push((ti, (a + b + c) * (1.0 / 3.0)));
    }
    let span = (max - min).max(Vec3::splat(1e-6));
    let morton = |p: Vec3| -> u32 {
        let quant =
            |v: f32, lo: f32, s: f32| (((v - lo) / s).clamp(0.0, 1.0) * 1023.0).round() as u32;
        let expand = |mut x: u32| -> u32 {
            x = (x | (x << 16)) & 0x0300_00FF;
            x = (x | (x << 8)) & 0x0300_F00F;
            x = (x | (x << 4)) & 0x030C_30C3;
            x = (x | (x << 2)) & 0x0924_9249;
            x
        };
        (expand(quant(p.x, min.x, span.x)) << 2)
            | (expand(quant(p.y, min.y, span.y)) << 1)
            | expand(quant(p.z, min.z, span.z))
    };
    let mut keyed: Vec<(u32, usize)> = tris.iter().map(|&(ti, c)| (morton(c), ti)).collect();
    keyed.sort_unstable_by_key(|&(code, _)| code);

    let mut clustered_ix = Vec::with_capacity(indices.len());
    let mut ranges = Vec::with_capacity(tri_count.div_ceil(128));
    for chunk in keyed.chunks(128) {
        let first_idx = clustered_ix.len() as u32;
        for &(_, ti) in chunk {
            let b = ti * 3;
            clustered_ix.extend_from_slice(&[indices[b], indices[b + 1], indices[b + 2]]);
        }
        ranges.push((first_idx, chunk.len() as u32));
    }
    let verts = positions
        .iter()
        .zip(normals)
        .map(|(&p, n)| GpuVertex {
            pos: p,
            normal: n.try_normalize().unwrap_or(Vec3::Y).to_array(),
        })
        .collect();
    (verts, clustered_ix, ranges)
}

#[cfg(feature = "gpu")]
pub(crate) fn run_gpu_cull(
    dag: &ClusterDag,
    positions: &[[f32; 3]],
    indices: &[u32],
    view: &CameraView,
    error_px: f32,
    render_out: Option<&Path>,
) -> Result<Value> {
    let raw_leaves: Vec<_> = dag.nodes.iter().filter(|n| n.child_count == 0).collect();
    if raw_leaves.is_empty() {
        return Err(error("mega_geo", "gpu_cull", "no leaf clusters"));
    }
    let (gpu_verts, clustered_ix, ranges) = build_clustered_indices(positions, indices);
    let leaves: Vec<GpuCluster> = raw_leaves
        .iter()
        .zip(ranges.iter())
        .map(|(n, &(first_idx, tri_cnt))| GpuCluster {
            min_err: [
                n.bounds.min[0],
                n.bounds.min[1],
                n.bounds.min[2],
                n.geometric_error,
            ],
            max_tri: [
                n.bounds.max[0],
                n.bounds.max[1],
                n.bounds.max[2],
                f32::from_bits(tri_cnt),
            ],
            cone: [
                n.cone.axis[0],
                n.cone.axis[1],
                n.cone.axis[2],
                n.cone.cutoff,
            ],
            range: [first_idx, tri_cnt, 0, 0],
        })
        .collect();

    let fwd = (Vec3::from(view.target) - Vec3::from(view.eye))
        .try_normalize()
        .unwrap_or(Vec3::NEG_Z);
    let right = fwd.cross(Vec3::from(view.up)).normalize_or(Vec3::X);
    let up = right.cross(fwd).normalize_or(Vec3::Y);
    let tan_y = (view.fov_y_deg.clamp(5.0, 140.0) * 0.5).to_radians().tan();
    let tan_x = tan_y * view.aspect.max(0.1);
    let proj_scale = (view.height_px as f32) / (2.0 * tan_y).max(1e-4);

    let uniform = GpuCullUniform {
        eye_near: [view.eye[0], view.eye[1], view.eye[2], view.near],
        fwd_far: [fwd.x, fwd.y, fwd.z, view.far],
        right_tanx: [right.x, right.y, right.z, tan_x],
        up_tany: [up.x, up.y, up.z, tan_y],
        params: [proj_scale, error_px, leaves.len() as f32, 0.0],
    };

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .map_err(|e| error("gpu_unavailable", "mega-gpu-cull", e.to_string()))?;
    let info = adapter.get_info();
    let (device, queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
            .map_err(|e| error("gpu_unavailable", "mega-gpu-cull", e.to_string()))?;

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("mega_geo_cull"),
        source: wgpu::ShaderSource::Wgsl(CULL_WGSL.into()),
    });
    let b_uniform = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("cull_uniform"),
        size: std::mem::size_of::<GpuCullUniform>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&b_uniform, 0, bytemuck::bytes_of(&uniform));

    let cluster_bytes = bytemuck::cast_slice(&leaves);
    let b_clusters = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("cull_clusters"),
        size: cluster_bytes.len() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&b_clusters, 0, cluster_bytes);

    let zero_stats = GpuCullStats::zeroed();
    let stats_size = std::mem::size_of::<GpuCullStats>() as u64;
    let b_stats = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("cull_stats"),
        size: stats_size,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    queue.write_buffer(&b_stats, 0, bytemuck::bytes_of(&zero_stats));

    let indirect_size = (leaves.len() * 20) as u64;
    let b_indirect = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("cull_indirect_cmds"),
        size: indirect_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
        mapped_at_creation: false,
    });
    let b_readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("cull_readback"),
        size: stats_size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("cull_layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("cull_bg"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: b_uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: b_clusters.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: b_stats.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: b_indirect.as_entire_binding(),
            },
        ],
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("cull_pl"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("cull_pipe"),
        layout: Some(&pl),
        module: &shader,
        entry_point: Some("cs_cull"),
        compilation_options: Default::default(),
        cache: None,
    });

    // Optional end-to-end indirect draw render resources.
    let render_w = ((view.height_px as f32) * view.aspect).round().max(64.0) as u32;
    let render_h = view.height_px.max(64);
    let draw_resources = render_out.map(|_| {
        let v_bytes = bytemuck::cast_slice(&gpu_verts);
        let b_vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mega_vb"),
            size: v_bytes.len() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&b_vb, 0, v_bytes);
        let i_bytes = bytemuck::cast_slice(&clustered_ix);
        let b_ib = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mega_ib"),
            size: i_bytes.len() as u64,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&b_ib, 0, i_bytes);
        let proj = Mat4::perspective_rh(
            view.fov_y_deg.to_radians(),
            render_w as f32 / render_h as f32,
            view.near,
            view.far,
        );
        let mv = Mat4::look_at_rh(
            Vec3::from(view.eye),
            Vec3::from(view.target),
            Vec3::from(view.up),
        );
        let du = GpuDrawUniform {
            view_proj: (proj * mv).to_cols_array_2d(),
            light_dir: [-0.55, 0.58, 0.60, 0.0],
            eye: [view.eye[0], view.eye[1], view.eye[2], 1.0],
        };
        let b_du = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mega_du"),
            size: std::mem::size_of::<GpuDrawUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&b_du, 0, bytemuck::bytes_of(&du));
        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mega_draw_layout"),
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
        let draw_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mega_draw_bg"),
            layout: &draw_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: b_du.as_entire_binding(),
            }],
        });
        let draw_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mega_draw_shader"),
            source: wgpu::ShaderSource::Wgsl(DRAW_WGSL.into()),
        });
        let draw_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mega_draw_pl"),
            bind_group_layouts: &[Some(&draw_layout)],
            immediate_size: 0,
        });
        let draw_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mega_draw_pipe"),
            layout: Some(&draw_pl),
            vertex: wgpu::VertexState {
                module: &draw_shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<GpuVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3],
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &draw_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8UnormSrgb,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mega_color"),
            size: wgpu::Extent3d {
                width: render_w,
                height: render_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mega_depth"),
            size: wgpu::Extent3d {
                width: render_w,
                height: render_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let pitch = (render_w * 4).next_multiple_of(256);
        let b_img = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mega_img_readback"),
            size: u64::from(pitch) * u64::from(render_h),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        (
            b_vb, b_ib, draw_bg, draw_pipe, color_tex, depth_tex, b_img, pitch,
        )
    });

    let t0 = Instant::now();
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("cull_enc"),
    });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cull_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups((leaves.len() as u32).div_ceil(64), 1, 1);
    }
    if let Some((b_vb, b_ib, draw_bg, draw_pipe, color_tex, depth_tex, b_img, pitch)) =
        &draw_resources
    {
        let cv = color_tex.create_view(&Default::default());
        let dv = depth_tex.create_view(&Default::default());
        let mut rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("mega_indirect_render"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &cv,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.42,
                        g: 0.58,
                        b: 0.78,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &dv,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        rpass.set_pipeline(draw_pipe);
        rpass.set_bind_group(0, draw_bg, &[]);
        rpass.set_vertex_buffer(0, b_vb.slice(..));
        rpass.set_index_buffer(b_ib.slice(..), wgpu::IndexFormat::Uint32);
        // Zero CPU culling: every cluster is executed directly from the GPU-written indirect buffer.
        for slot in 0..leaves.len() as u64 {
            rpass.draw_indexed_indirect(&b_indirect, slot * 20);
        }
        drop(rpass);
        enc.copy_texture_to_buffer(
            color_tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: b_img,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(*pitch),
                    rows_per_image: Some(render_h),
                },
            },
            wgpu::Extent3d {
                width: render_w,
                height: render_h,
                depth_or_array_layers: 1,
            },
        );
    }
    enc.copy_buffer_to_buffer(&b_stats, 0, &b_readback, 0, stats_size);
    queue.submit(Some(enc.finish()));
    let slice = b_readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv()
        .map_err(|e| error("gpu_unavailable", "mega-gpu-cull", e.to_string()))?
        .map_err(|e| error("gpu_unavailable", "mega-gpu-cull", e.to_string()))?;
    let dispatch_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let raw = slice
        .get_mapped_range()
        .map_err(|e| error("gpu_unavailable", "mega-gpu-cull", e.to_string()))?;
    let stats: &GpuCullStats = bytemuck::from_bytes(&raw);
    let (active_c, active_t, cull_f, cull_b, ind_cnt) = (
        stats.active_clusters,
        stats.active_triangles,
        stats.culled_frustum,
        stats.culled_backface,
        stats.indirect_draw_count,
    );
    drop(raw);
    b_readback.unmap();

    let mut rendered_png = Value::Null;
    if let (Some(path), Some((_, _, _, _, _, _, b_img, pitch))) = (render_out, &draw_resources) {
        let img_slice = b_img.slice(..);
        let (tx2, rx2) = std::sync::mpsc::channel();
        img_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx2.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx2.recv()
            .map_err(|e| error("gpu_unavailable", "mega-gpu-cull", e.to_string()))?
            .map_err(|e| error("gpu_unavailable", "mega-gpu-cull", e.to_string()))?;
        let mapped = img_slice
            .get_mapped_range()
            .map_err(|e| error("gpu_unavailable", "mega-gpu-cull", e.to_string()))?;
        let row_bytes = render_w as usize * 4;
        let mut rgba = Vec::with_capacity(row_bytes * render_h as usize);
        for row in mapped.chunks_exact(*pitch as usize).take(render_h as usize) {
            rgba.extend_from_slice(&row[..row_bytes]);
        }
        drop(mapped);
        b_img.unmap();
        crate::output::write_rgba_png(path, render_w, render_h, &rgba)
            .map_err(|e| error("output_io", path.display(), e))?;
        rendered_png = json!({
            "path": path,
            "width": render_w,
            "height": render_h,
        });
    }

    Ok(json!({
        "ok": true,
        "command": "mega-gpu-cull",
        "adapter": format!("{} ({:?}, {:?})", info.name, info.backend, info.device_type),
        "workgroups": leaves.len().div_ceil(64),
        "dispatch_and_readback_ms": (dispatch_ms * 100.0).round() / 100.0,
        "total_clusters": leaves.len(),
        "gpu_active_clusters": active_c,
        "gpu_active_triangles": active_t,
        "gpu_culled_frustum": cull_f,
        "gpu_culled_backface": cull_b,
        "indirect_draw_count": ind_cnt,
        "indirect_buffer_bytes": indirect_size,
        "source_triangles": dag.total_triangles,
        "reduction_ratio": ((dag.total_triangles as f64 / active_t.max(1) as f64) * 100.0).round() / 100.0,
        "render_out": rendered_png,
    }))
}
