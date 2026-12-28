//! Optional native GPU forward renderer. Upload immutable world-space meshes only
//! when geometry/materials change. Camera moves update one small uniform; a
//! directional shadow map survives camera, exposure and image size changes.
//! `draw` queues work without reading pixels; `with_rgba` adds synchronous capture.
#[path = "gpu_glass.rs"]
mod glass;
#[path = "gpu_instances.rs"]
mod instances;
#[path = "gpu_media.rs"]
mod media;
use crate::scene::{Camera, Generated, Light, MAX_MESHES, MAX_TRIANGLES, MAX_VERTICES};
use bytemuck::{bytes_of, Pod, Zeroable};
use glam::{Mat4, Vec3};
use std::{
    collections::VecDeque,
    mem::size_of,
    sync::{mpsc, Arc, OnceLock},
    time::Duration,
};
use wgpu::{BufferUsages as Buf, TextureFormat as Format, TextureUsages as Tex};

#[cfg(test)]
#[path = "gpu_mask_normal_tests.rs"]
mod mask_normal_tests;
#[cfg(test)]
#[path = "gpu_mask_tests.rs"]
mod mask_tests;
#[cfg(test)]
#[path = "gpu_metallic_tests.rs"]
mod metallic_tests;
#[cfg(test)]
#[path = "gpu_normal_tests.rs"]
mod normal_tests;
#[path = "gpu_paint.rs"]
mod paint;
#[path = "gpu_post.rs"]
mod post;
#[path = "gpu_strip_readback.rs"]
mod strip_readback;
#[path = "gpu_taa.rs"]
mod taa;
pub(crate) use strip_readback::StripReadback;
#[cfg(all(feature = "desktop", any(windows, target_os = "linux")))]
#[path = "gpu_surface.rs"]
pub(crate) mod surface;
#[cfg(test)]
#[path = "gpu_uv_tests.rs"]
mod uv_tests;
pub(crate) const TEXTURE_CAPABILITY: &str = paint::CAPABILITY;
pub(crate) const NORMAL_CAPABILITY: &str = paint::NORMAL_CAPABILITY;
pub(crate) const MR_CAPABILITY: &str = paint::MR_CAPABILITY;

const SHADOW_SIZE: u32 = 4096;
const MAX_EDGE: u32 = 8192;
const MAX_PIXELS: u32 = MAX_EDGE * 4320;
// An 8192×4320 RGBA8 readback is ~135 MiB; the buffer cap leaves headroom for staging.
const MAX_BUFFER: u64 = 160 << 20;
const MAX_IN_FLIGHT: usize = 3;
const TIMEOUT: Duration = Duration::from_secs(30);
const COLOR: Format = Format::Rgba8UnormSrgb;
const COLOR_HDR: Format = Format::Rgba16Float;
const DEPTH: Format = Format::Depth32Float;
const AA_SAMPLES: u32 = 4;
const AA_EXTRA_BUDGET: u64 = 32 << 20;
const AA_EXTRA_BPP: u64 = 8 * AA_SAMPLES as u64 - 4;
const BLOCKER_DEPTH: Format = Format::Rgba8Unorm;
const DEFAULT_SHADOW_ANGLE: f32 = 1.5;
type Result<T> = std::result::Result<T, String>;
type PresentPass<'a> = dyn FnMut(&wgpu::Device, &mut wgpu::CommandEncoder, &wgpu::TextureView) + 'a;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Capture {
    None,
    Full,
    Strips,
}

fn validate_frame_size([width, height]: [u32; 2]) -> Result<()> {
    if !(1..=MAX_EDGE).contains(&width)
        || !(1..=MAX_EDGE).contains(&height)
        || u64::from(width) * u64::from(height) > u64::from(MAX_PIXELS)
    {
        return Err("GPU image exceeds 8192 per edge or 8192 x 4320 pixels".into());
    }
    Ok(())
}

fn validate_shadow_angle(degrees: f32) -> Result<f32> {
    if (0.0..=5.0).contains(&degrees) {
        Ok(degrees)
    } else {
        Err("GPU shadow half-angle must be finite and between 0 and 5 degrees".into())
    }
}

fn sample_count(supported: bool, capture: bool, width: u32, height: u32) -> u32 {
    if supported
        && capture
        && u64::from(width) * u64::from(height) <= AA_EXTRA_BUDGET / AA_EXTRA_BPP
    {
        AA_SAMPLES
    } else {
        1
    }
}

// 28 bytes rather than 44 with all floats. Only positions need f32
// precision; signed normals and linear material values have bounded ranges.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PackedVertex {
    position: [f32; 3],
    normal_rough: [i16; 4],
    albedo_metal: [u16; 4],
}

struct Layout {
    vertex_bytes: u64,
    index_format: wgpu::IndexFormat,
    count: u32,
    bytes: u64,
}

impl Layout {
    fn new(vertices: u64, indices: u64) -> Result<Self> {
        if !(1..=MAX_VERTICES as u64).contains(&vertices)
            || !(1..=3 * MAX_TRIANGLES as u64).contains(&indices)
        {
            return Err("empty or oversized GPU geometry".into());
        }
        let vertex_bytes = vertices * size_of::<PackedVertex>() as u64;
        let (index_format, stride) = if vertices <= u16::MAX as u64 + 1 {
            (wgpu::IndexFormat::Uint16, 2)
        } else {
            (wgpu::IndexFormat::Uint32, 4)
        };
        // COPY_DST writes require four-byte alignment, including an odd
        // number of 16-bit indices. The pad is never included in draw count.
        let bytes = (vertex_bytes + indices * stride).next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT);
        if bytes > MAX_BUFFER {
            return Err("packed GPU geometry exceeds buffer budget".into());
        }
        Ok(Self {
            vertex_bytes,
            index_format,
            count: indices as u32,
            bytes,
        })
    }

    fn for_scene(scene: &Generated) -> Result<Option<Self>> {
        if scene.meshes.is_empty() {
            return Ok(None);
        }
        if scene.meshes.len() > MAX_MESHES {
            return Err("too many GPU meshes".into());
        }
        Self::new(
            scene.meshes.iter().map(|m| m.vertices.len() as u64).sum(),
            scene.meshes.iter().map(|m| m.indices.len() as u64).sum(),
        )
        .map(Some)
    }

    fn fits(&self, buffer: &wgpu::Buffer) -> bool {
        (self.bytes..=self.bytes * 4).contains(&buffer.size())
    }
}

fn pack_geometry(
    scene: &Generated,
    layout: &Layout,
    order: Option<&paint::VertexOrder>,
    center: Vec3,
    output: wgpu::WriteOnly<'_, [u8]>,
) {
    let (vertices, indices) = output.split_at(layout.vertex_bytes as usize);
    let packed = (0..scene.meshes.len()).flat_map(|i| {
        let m = &scene.meshes[paint::VertexOrder::at(order, i)];
        let mat = &m.material;
        let albedo_metal = mat
            .base_color
            .extend(mat.metallic)
            .to_array()
            .map(|c| (c.clamp(0.0, 1.0) * 65535.0).round() as u16);
        let roughness = (mat.roughness * 32767.0).round() as i16;
        m.vertices.iter().map(move |v| {
            let [nx, ny, nz] = (v.normal.normalize() * 32767.0)
                .to_array()
                .map(|x| x.round() as i16);
            bytemuck::cast(PackedVertex {
                position: (v.position - center).to_array(),
                normal_rough: [nx, ny, nz, roughness],
                albedo_metal,
            })
        })
    });
    vertices
        .into_chunks::<{ size_of::<PackedVertex>() }>()
        .0
        .write_iter(packed);

    // Select the stream width once, outside the inner loop.
    let mut next = 0;
    let absolute = scene.meshes.iter().enumerate().flat_map(|(i, m)| {
        let base = order.map_or(next, |o| o.bases[i]);
        next += m.vertices.len() as u32;
        m.indices.iter().map(move |&i| base + i)
    });
    if layout.index_format == wgpu::IndexFormat::Uint16 {
        let (data, mut padding) = indices.split_at(layout.count as usize * 2);
        data.into_chunks::<2>()
            .0
            .write_iter(absolute.map(|i| (i as u16).to_ne_bytes()));
        padding.fill(0);
    } else {
        indices
            .into_chunks::<4>()
            .0
            .write_iter(absolute.map(u32::to_ne_bytes));
    }
}

struct Batch {
    buffer: wgpu::Buffer,
    paint: Option<paint::Resident>,
    layout: Layout,
    center: Vec3,
    half: Vec3,
}

struct ShadowProjection {
    clip: Mat4,
    right_texel: Vec3,
    down_texel: Vec3,
    depth_range: f32,
}

impl Batch {
    fn upload(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Generated,
        old: Option<&Self>,
        layout: Layout,
        order: Option<&paint::VertexOrder>,
    ) -> Result<Self> {
        // Validate before overwriting any currently displayed geometry.
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for m in &scene.meshes {
            let mat = &m.material;
            if !mat.base_color.is_finite()
                || !(0.0..=1.0).contains(&mat.roughness)
                || !(0.0..=1.0).contains(&mat.metallic)
            {
                return Err("invalid GPU material".into());
            }
            if m.indices.len() % 3 != 0 || m.indices.iter().any(|&i| i as usize >= m.vertices.len())
            {
                return Err("invalid GPU triangle indices".into());
            }
            for v in &m.vertices {
                if !v.position.is_finite() || v.normal.try_normalize().is_none() {
                    return Err("invalid GPU vertex".into());
                }
                min = min.min(v.position);
                max = max.max(v.position);
            }
        }
        let half = (max - min) * 0.5;
        if !half.is_finite() {
            return Err("GPU scene bounds overflow".into());
        }
        // Work near zero before either projection: subtracting large world
        // translations in a shader clip matrix loses the bits small shadows need.
        let center = min + half;
        // Reuse a recent allocation, but don't retain a large world for a
        // subsequent tiny scene. One buffer keeps both regions contiguous.
        let buffer = match old {
            Some(b) if layout.fits(&b.buffer) => b.buffer.clone(),
            _ => device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("packed indexed world"),
                size: layout.bytes,
                usage: Buf::VERTEX | Buf::INDEX | Buf::COPY_DST,
                mapped_at_creation: false,
            }),
        };
        // Fill the queue's transfer allocation directly, without allocating
        // an extra host-side copy of either the vertices or the index stream.
        let mut staging = queue
            .write_buffer_with(&buffer, 0, wgpu::BufferSize::new(layout.bytes).unwrap())
            .ok_or("GPU geometry staging allocation failed")?;
        pack_geometry(scene, &layout, order, center, staging.slice(..));
        drop(staging);
        Ok(Self {
            buffer,
            layout,
            center,
            half,
            paint: None,
        })
    }

    fn bind_geometry(&self, pass: &mut wgpu::RenderPass<'_>) {
        let l = &self.layout;
        pass.set_vertex_buffer(0, self.buffer.slice(..l.vertex_bytes));
        pass.set_index_buffer(self.buffer.slice(l.vertex_bytes..l.bytes), l.index_format);
    }

    fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.bind_geometry(pass);
        pass.draw_indexed(0..self.layout.count, 0, 0..1);
    }

    fn allocated_bytes(&self) -> u64 {
        self.buffer.size()
            + self
                .paint
                .as_ref()
                .map_or(0, paint::Resident::allocated_bytes)
    }

    // Fit an orthographic light frustum to the eight world AABB corners via
    // projected half-extents. Unlike a camera fit, the map never shimmers on pan.
    fn light_space(&self, sun: Vec3) -> ShadowProjection {
        let right = (-sun).cross(up_for(sun)).normalize();
        let up = sun.cross(right);
        let span = |axis: Vec3| (axis.abs().dot(self.half) * 1.02).max(0.01);
        let (x, y, z) = (span(right), span(up), span(sun));
        let view = Mat4::look_to_rh(sun * (z + 1.0), -sun, up);
        let near = 0.01;
        let far = 2.0 * z + 2.0;
        let projection = Mat4::orthographic_rh(-x, x, -y, y, near, far);
        ShadowProjection {
            clip: projection * view,
            right_texel: right * (2.0 * x / SHADOW_SIZE as f32),
            down_texel: up * (-2.0 * y / SHADOW_SIZE as f32),
            depth_range: far - near,
        }
    }
}

fn up_for(ray: Vec3) -> Vec3 {
    if ray.cross(Vec3::Y).length_squared() < 1e-8 {
        Vec3::Z
    } else {
        Vec3::Y
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Frame {
    camera_clip: [[f32; 4]; 4],
    light_clip: [[f32; 4]; 4],
    eye: [f32; 4],
    sun: [f32; 4],
    radiance: [f32; 4],
    forward: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    shadow_u: [f32; 4],
    shadow_v: [f32; 4],
    env_zenith: [f32; 4],
    env_horizon: [f32; 4],
    env_ground: [f32; 4],
    gi_bounce: [f32; 4],
    gi_origin: [f32; 4], // xyz = field.min - batch.center, w = 1.0 / field.max_span
    env_params: [f32; 4], // x = has_env_hdri, y = gi_mode (0=off,1=global,2=3d), z = has_env_tex, w = env_max_mip
    media: media::Media,
    point_pos_rad: [[f32; 4]; 16],
    point_col_int: [[f32; 4]; 16],
    point_emissive: [[f32; 4]; 4],
    point_count: [u32; 4],
}

impl Frame {
    fn new(camera: &Camera, light: &Light, aspect: f32, batch: Option<&Batch>) -> Result<Self> {
        let forward = (camera.target - camera.eye)
            .try_normalize()
            .ok_or("invalid camera direction")?;
        let sun = light
            .direction
            .try_normalize()
            .ok_or("invalid sun direction")?;
        let radiance = light.color * light.intensity;
        if !radiance.is_finite()
            || radiance.min_element() < 0.0
            || light.intensity < 0.0
            || !(camera.fov_y_deg > 0.0 && camera.fov_y_deg < 180.0)
        {
            return Err("invalid field of view or light".into());
        }
        let fov = camera.fov_y_deg.to_radians();
        let right = forward.cross(up_for(forward)).normalize();
        let up = right.cross(forward);
        let scale = (0.5 * fov).tan();
        let eye = camera.eye - batch.map_or(Vec3::ZERO, |b| b.center);
        let view = Mat4::look_to_rh(eye, forward, up);
        let camera_clip = Mat4::perspective_infinite_reverse_rh(fov, aspect, 0.02) * view;
        let shadow = batch.map_or(
            ShadowProjection {
                clip: Mat4::IDENTITY,
                right_texel: Vec3::ZERO,
                down_texel: Vec3::ZERO,
                depth_range: 0.0,
            },
            |b| b.light_space(sun),
        );
        if !camera_clip.is_finite()
            || !shadow.clip.is_finite()
            || !shadow.right_texel.is_finite()
            || !shadow.down_texel.is_finite()
            || !shadow.depth_range.is_finite()
        {
            return Err("GPU projection overflow".into());
        }
        Ok(Self {
            camera_clip: camera_clip.to_cols_array_2d(),
            light_clip: shadow.clip.to_cols_array_2d(),
            eye: eye.extend(1.0).to_array(),
            sun: sun
                .extend(shadow.right_texel.length().max(shadow.down_texel.length()))
                .to_array(),
            radiance: radiance
                .extend(batch.map_or(0.0, |b| b.center.y))
                .to_array(),
            forward: forward.extend(0.0).to_array(),
            right: (right * (scale * aspect)).extend(0.0).to_array(),
            up: (up * scale).extend(0.0).to_array(),
            shadow_u: shadow.right_texel.extend(shadow.depth_range).to_array(),
            shadow_v: shadow.down_texel.extend(0.0).to_array(),
            env_zenith: [0.0; 4],
            env_horizon: [0.0; 4],
            env_ground: [0.0; 4],
            gi_bounce: [0.0; 4],
            gi_origin: [0.0; 4],
            env_params: [0.0; 4],
            media: media::Media::zeroed(),
            point_pos_rad: [[0.0; 4]; 16],
            point_col_int: [[0.0; 4]; 16],
            point_emissive: [[0.0; 4]; 4],
            point_count: [0; 4],
        })
    }
}

fn texture(
    device: &wgpu::Device,
    label: &str,
    edge: [u32; 2],
    format: Format,
    usage: Tex,
    sample_count: u32,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: edge[0],
            height: edge[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: Tex::RENDER_ATTACHMENT | usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

struct Targets {
    image: wgpu::Texture,
    color: wgpu::TextureView,
    resolved_tex: wgpu::Texture,
    resolved: wgpu::TextureView,
    for_surface: bool,
    attachments: Attachments,
    readback: Option<wgpu::Buffer>,
    pitch: u32,
}

struct Attachments {
    samples: u32,
    depth: wgpu::TextureView,
    color_msaa: Option<wgpu::TextureView>,
}

impl Attachments {
    fn new(device: &wgpu::Device, edge: [u32; 2], samples: u32) -> Self {
        // Keep depth readable for single-pass contact AO; allow LoadOp::Load on
        // MSAA HDR color so depth-sorted BLEND glass composes cleanly at 4x MSAA.
        let msaa_usage = Tex::empty();
        Self {
            samples,
            depth: texture(
                device,
                "reversed depth",
                edge,
                DEPTH,
                Tex::TEXTURE_BINDING,
                samples,
            )
            .create_view(&Default::default()),
            color_msaa: (samples > 1).then(|| {
                texture(
                    device,
                    "multisample HDR color",
                    edge,
                    COLOR_HDR,
                    msaa_usage,
                    samples,
                )
                .create_view(&Default::default())
            }),
        }
    }
}

impl Targets {
    fn new(device: &wgpu::Device, edge: [u32; 2], samples: u32, for_surface: bool) -> Self {
        let usage = if for_surface {
            Tex::TEXTURE_BINDING
        } else {
            Tex::COPY_SRC
        };
        let image = texture(device, "sRGB image", edge, COLOR, usage, 1);
        let resolved_tex = texture(
            device,
            "HDR forward resolve",
            edge,
            COLOR_HDR,
            Tex::TEXTURE_BINDING | Tex::COPY_SRC,
            1,
        );
        Self {
            color: image.create_view(&Default::default()),
            resolved: resolved_tex.create_view(&Default::default()),
            resolved_tex,
            image,
            for_surface,
            attachments: Attachments::new(device, edge, samples),
            readback: None,
            pitch: (4 * edge[0]).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT),
        }
    }

    fn ensure_readback(&mut self, device: &wgpu::Device, bytes: u64) {
        // There is just one slot even when switching capture styles.
        if self
            .readback
            .as_ref()
            .is_some_and(|buffer| buffer.size() != bytes)
        {
            self.readback = None;
        }
        self.readback.get_or_insert_with(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("image capture"),
                size: bytes,
                usage: Buf::COPY_DST | Buf::MAP_READ,
                mapped_at_creation: false,
            })
        });
    }

    fn capture(&mut self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder) {
        self.ensure_readback(
            device,
            u64::from(self.pitch) * u64::from(self.image.height()),
        );
        let buffer = self.readback.as_ref().unwrap();
        encoder.copy_texture_to_buffer(
            self.image.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.pitch),
                    rows_per_image: None,
                },
            },
            self.image.size(),
        );
    }
}

fn depth_attachment(
    view: &wgpu::TextureView,
    shadow: bool,
) -> wgpu::RenderPassDepthStencilAttachment<'_> {
    wgpu::RenderPassDepthStencilAttachment {
        view,
        depth_ops: Some(wgpu::Operations {
            load: wgpu::LoadOp::Clear(if shadow { 1.0 } else { 0.0 }),
            store: wgpu::StoreOp::Store,
        }),
        stencil_ops: None,
    }
}

struct Pass {
    pipeline: wgpu::RenderPipeline,
    bindings: wgpu::BindGroup,
}

// Validate masked shader variants without allocating the blocker attachment
// until the renderer actually needs a soft-shadow capture.
struct PassProgram {
    pipeline: wgpu::RenderPipeline,
    frame_layout: wgpu::BindGroupLayout,
    name: &'static str,
}

#[derive(Clone, Copy)]
struct MaterialLayouts<'a> {
    image: &'a wgpu::BindGroupLayout,
    mask: Option<&'a wgpu::BindGroupLayout>,
    normal: bool,
    metallic: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Sun,
    SunWithBlockers,
    Opaque,
    OpaqueSoft,
    Sky,
}

impl Pass {
    fn new(
        device: &wgpu::Device,
        shader: &wgpu::ShaderModule,
        stage: Stage,
        bindings: &[wgpu::BindGroupEntry<'_>],
        fault: &OnceLock<String>,
        samples: u32,
    ) -> Result<Self> {
        Self::make(device, shader, stage, bindings, fault, samples, None)
    }

    fn make(
        device: &wgpu::Device,
        shader: &wgpu::ShaderModule,
        stage: Stage,
        bindings: &[wgpu::BindGroupEntry<'_>],
        fault: &OnceLock<String>,
        samples: u32,
        material: Option<MaterialLayouts<'_>>,
    ) -> Result<Self> {
        let program = PassProgram::compile(device, shader, stage, samples, material)?;
        check(fault)?;
        let pass = program.bind(device, bindings);
        check(fault)?;
        Ok(pass)
    }

    fn set(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bindings, &[]);
    }
}

impl PassProgram {
    fn compile(
        device: &wgpu::Device,
        shader: &wgpu::ShaderModule,
        stage: Stage,
        samples: u32,
        material: Option<MaterialLayouts<'_>>,
    ) -> Result<Self> {
        let (mut vs, mut fs, compare) = match stage {
            Stage::Sun => ("vs_shadow", None, wgpu::CompareFunction::Less),
            Stage::SunWithBlockers => (
                "vs_shadow",
                Some("fs_blocker_depth"),
                wgpu::CompareFunction::Less,
            ),
            Stage::Opaque => (
                "vs_surface",
                Some("fs_surface"),
                wgpu::CompareFunction::Greater,
            ),
            Stage::OpaqueSoft => (
                "vs_surface",
                Some("fs_soft_surface"),
                wgpu::CompareFunction::Greater,
            ),
            Stage::Sky => (
                "vs_sky",
                Some("fs_sky"),
                wgpu::CompareFunction::GreaterEqual,
            ),
        };
        let is_shadow = matches!(stage, Stage::Sun | Stage::SunWithBlockers);
        if let Some(mat) = material {
            (vs, fs) = match (stage, mat.mask.is_some(), mat.normal, mat.metallic) {
                (Stage::Opaque, false, false, false) => {
                    ("vs_surface_mapped", Some("fs_surface_mapped"))
                }
                (Stage::OpaqueSoft, false, false, false) => {
                    ("vs_surface_mapped", Some("fs_soft_surface_mapped"))
                }
                (Stage::Opaque, true, false, false) => {
                    ("vs_surface_mapped", Some("fs_surface_masked"))
                }
                (Stage::OpaqueSoft, true, false, false) => {
                    ("vs_surface_mapped", Some("fs_soft_surface_masked"))
                }
                (Stage::Sun, true, false, false) => ("vs_shadow_masked", Some("fs_shadow_masked")),
                (Stage::SunWithBlockers, true, false, false) => {
                    ("vs_shadow_masked", Some("fs_blocker_masked"))
                }
                (Stage::Opaque, false, true, false) => {
                    ("vs_surface_normal", Some("fs_surface_normal"))
                }
                (Stage::OpaqueSoft, false, true, false) => {
                    ("vs_surface_normal", Some("fs_soft_surface_normal"))
                }
                (Stage::Opaque, true, true, false) => {
                    ("vs_surface_normal", Some("fs_surface_masked_normal"))
                }
                (Stage::OpaqueSoft, true, true, false) => {
                    ("vs_surface_normal", Some("fs_soft_surface_masked_normal"))
                }
                (Stage::Opaque, false, false, true) => {
                    ("vs_surface_mapped", Some("fs_surface_metallic"))
                }
                (Stage::OpaqueSoft, false, false, true) => {
                    ("vs_surface_mapped", Some("fs_soft_surface_metallic"))
                }
                (Stage::Opaque, false, true, true) => {
                    ("vs_surface_normal", Some("fs_surface_normal_metallic"))
                }
                (Stage::OpaqueSoft, false, true, true) => {
                    ("vs_surface_normal", Some("fs_soft_surface_normal_metallic"))
                }
                (Stage::Opaque, true, false, true) => {
                    ("vs_surface_mapped", Some("fs_mask_metallic"))
                }
                (Stage::OpaqueSoft, true, false, true) => {
                    ("vs_surface_mapped", Some("fs_soft_mask_metallic"))
                }
                (Stage::Opaque, true, true, true) => {
                    ("vs_surface_normal", Some("fs_mask_normal_metallic"))
                }
                (Stage::OpaqueSoft, true, true, true) => {
                    ("vs_surface_normal", Some("fs_soft_mask_normal_metallic"))
                }
                _ => return Err("unsupported GPU material pass".into()),
            };
        }
        let attrs = wgpu::vertex_attr_array![0 => Float32x3, 1 => Snorm16x4, 2 => Unorm16x4];
        let uv = wgpu::vertex_attr_array![3 => Float32x2];
        let tangent = wgpu::vertex_attr_array![4 => Float32x4];
        let normal = material.is_some_and(|m| m.normal);
        let vertex_layout = [
            Some(wgpu::VertexBufferLayout {
                array_stride: size_of::<PackedVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: if is_shadow { &attrs[..1] } else { &attrs },
            }),
            material.map(|_| wgpu::VertexBufferLayout {
                array_stride: size_of::<[f32; 2]>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &uv,
            }),
            normal.then_some(wgpu::VertexBufferLayout {
                array_stride: size_of::<[f32; 4]>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &tangent,
            }),
        ];
        // Expose a single explicit image layout (group 1) to both shadow
        // variants and sample counts. Never share auto-layout bind groups.
        let mapped_scene = material.map(|_| mapped_scene_layout(device, stage));
        let layout = mapped_scene
            .as_ref()
            .zip(material)
            .map(|(scene, material)| {
                let groups = [Some(scene), Some(material.image), material.mask];
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("textured scene and material"),
                    bind_group_layouts: &groups[..if material.mask.is_some() { 3 } else { 2 }],
                    immediate_size: 0,
                })
            });
        let color_targets = [Some(
            if is_shadow { BLOCKER_DEPTH } else { COLOR_HDR }.into(),
        )];
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(vs),
            layout: layout.as_ref(),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some(vs),
                compilation_options: Default::default(),
                buffers: if stage == Stage::Sky {
                    &[]
                } else {
                    &vertex_layout[..1 + usize::from(material.is_some()) + usize::from(normal)]
                },
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH,
                depth_write_enabled: Some(stage != Stage::Sky),
                depth_compare: Some(compare),
                stencil: Default::default(),
                bias: if is_shadow {
                    wgpu::DepthBiasState {
                        constant: 2,
                        slope_scale: 1.5,
                        clamp: 0.0,
                    }
                } else {
                    Default::default()
                },
            }),
            multisample: wgpu::MultisampleState {
                count: samples,
                alpha_to_coverage_enabled: samples > 1
                    && !is_shadow
                    && material.is_some_and(|m| m.mask.is_some()),
                ..Default::default()
            },
            fragment: fs.map(|entry| wgpu::FragmentState {
                module: shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                targets: if stage == Stage::Sun {
                    &[]
                } else {
                    &color_targets
                },
            }),
            multiview_mask: None,
            cache: None,
        });
        let frame_layout = mapped_scene.unwrap_or_else(|| pipeline.get_bind_group_layout(0));
        Ok(Self {
            pipeline,
            frame_layout,
            name: vs,
        })
    }

    fn bind(&self, device: &wgpu::Device, entries: &[wgpu::BindGroupEntry<'_>]) -> Pass {
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(self.name),
            layout: &self.frame_layout,
            entries,
        });
        Pass {
            pipeline: self.pipeline.clone(),
            bindings,
        }
    }
}

fn mapped_scene_layout(device: &wgpu::Device, stage: Stage) -> wgpu::BindGroupLayout {
    use wgpu::{BindingType as Type, ShaderStages as Visibility};
    let texture = |binding, sample_type| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: Visibility::FRAGMENT,
        ty: Type::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    let uniform = wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: Visibility::VERTEX_FRAGMENT,
        ty: Type::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(size_of::<Frame>() as u64),
        },
        count: None,
    };
    let shadow_tex = texture(1, wgpu::TextureSampleType::Depth);
    let shadow_samp = wgpu::BindGroupLayoutEntry {
        binding: 2,
        visibility: Visibility::FRAGMENT,
        ty: Type::Sampler(wgpu::SamplerBindingType::Comparison),
        count: None,
    };
    let blocker = texture(3, wgpu::TextureSampleType::Float { filterable: false });
    let env_tex = texture(4, wgpu::TextureSampleType::Float { filterable: true });
    let env_samp = wgpu::BindGroupLayoutEntry {
        binding: 5,
        visibility: Visibility::FRAGMENT,
        ty: Type::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    };
    let gi_tex = wgpu::BindGroupLayoutEntry {
        binding: 6,
        visibility: Visibility::FRAGMENT,
        ty: Type::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D3,
            multisampled: false,
        },
        count: None,
    };
    let gi_cache_tex = wgpu::BindGroupLayoutEntry {
        binding: 7,
        visibility: Visibility::FRAGMENT,
        ty: Type::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D3,
            multisampled: false,
        },
        count: None,
    };
    let entries_sun = [uniform];
    let entries_opaque = [
        uniform,
        shadow_tex,
        shadow_samp,
        env_tex,
        env_samp,
        gi_tex,
        gi_cache_tex,
    ];
    let entries_soft = [
        uniform,
        shadow_tex,
        shadow_samp,
        blocker,
        env_tex,
        env_samp,
        gi_tex,
        gi_cache_tex,
    ];
    let slice: &[wgpu::BindGroupLayoutEntry] = match stage {
        Stage::Sun | Stage::SunWithBlockers => &entries_sun,
        Stage::OpaqueSoft => &entries_soft,
        Stage::Sky => &[uniform, env_tex, env_samp],
        _ => &entries_opaque,
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("textured frame"),
        // A sun pipeline renders into these attachments; do not also bind
        // those very same resources as sampled textures in the light pass.
        entries: slice,
    })
}

struct MainPasses {
    opaque: Pass,
    sky: Pass,
}

fn scene_entries<'a>(
    uniform: &'a wgpu::Buffer,
    shadow: &'a wgpu::TextureView,
    sampler: &'a wgpu::Sampler,
    env_view: &'a wgpu::TextureView,
    env_sampler: &'a wgpu::Sampler,
    gi_view: &'a wgpu::TextureView,
    gi_cache_view: &'a wgpu::TextureView,
) -> [wgpu::BindGroupEntry<'a>; 7] {
    [
        wgpu::BindGroupEntry {
            binding: 0,
            resource: uniform.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: 1,
            resource: wgpu::BindingResource::TextureView(shadow),
        },
        wgpu::BindGroupEntry {
            binding: 2,
            resource: wgpu::BindingResource::Sampler(sampler),
        },
        wgpu::BindGroupEntry {
            binding: 4,
            resource: wgpu::BindingResource::TextureView(env_view),
        },
        wgpu::BindGroupEntry {
            binding: 5,
            resource: wgpu::BindingResource::Sampler(env_sampler),
        },
        wgpu::BindGroupEntry {
            binding: 6,
            resource: wgpu::BindingResource::TextureView(gi_view),
        },
        wgpu::BindGroupEntry {
            binding: 7,
            resource: wgpu::BindingResource::TextureView(gi_cache_view),
        },
    ]
}

impl MainPasses {
    fn new(
        device: &wgpu::Device,
        shader: &wgpu::ShaderModule,
        entries: &[wgpu::BindGroupEntry<'_>],
        fault: &OnceLock<String>,
        samples: u32,
    ) -> Result<Self> {
        let sky_entries = [
            entries[0].clone(),
            entries[entries.len() - 4].clone(),
            entries[entries.len() - 3].clone(),
        ];
        Ok(Self {
            opaque: Pass::new(
                device,
                shader,
                if entries.len() == 8 {
                    Stage::OpaqueSoft
                } else {
                    Stage::Opaque
                },
                entries,
                fault,
                samples,
            )?,
            sky: Pass::new(device, shader, Stage::Sky, &sky_entries, fault, samples)?,
        })
    }
}

struct MaskPipelines {
    layout: paint::MaskLayout,
    sunlight_programs: [Option<PassProgram>; 2],
    sunlight: [Option<Pass>; 2],
}

impl MaskPipelines {
    fn new(
        device: &wgpu::Device,
        shader: &wgpu::ShaderModule,
        images: &paint::Bindings,
        soft: bool,
    ) -> Result<Self> {
        let layout = paint::MaskLayout::new(device)?;
        let bindings = Some(MaterialLayouts {
            image: &images.layout,
            mask: Some(&layout.layout),
            normal: false,
            metallic: false,
        });
        let mut sunlight_programs = [None, None];
        for (s, sunlight_program) in sunlight_programs
            .iter_mut()
            .enumerate()
            .take(1 + usize::from(soft))
        {
            let stage = if s == 0 {
                Stage::Sun
            } else {
                Stage::SunWithBlockers
            };
            *sunlight_program = Some(PassProgram::compile(device, shader, stage, 1, bindings)?);
        }
        Ok(Self {
            layout,
            sunlight_programs,
            sunlight: [None, None],
        })
    }

    fn prepare(
        &mut self,
        device: &wgpu::Device,
        entries: &[wgpu::BindGroupEntry<'_>],
        soft: bool,
        fault: &OnceLock<String>,
    ) -> Result<()> {
        let sun = usize::from(soft);
        if self.sunlight[sun].is_none() {
            self.sunlight[sun] = Some(
                self.sunlight_programs[sun]
                    .as_ref()
                    .ok_or("GPU masked sunlight shader unavailable")?
                    .bind(device, &entries[..1]),
            );
        }
        check(fault)
    }
}

// Instantiate only the material classes present in the candidate scene.
// Validate all supported sample/filter programs during the atomic upload;
// the pass's frame binding is created only when its slot is drawn.
struct CameraPrograms {
    programs: [Option<PassProgram>; 4],
    camera: [Option<Pass>; 4],
}

impl CameraPrograms {
    fn new(
        device: &wgpu::Device,
        shader: &wgpu::ShaderModule,
        antialias: bool,
        soft: bool,
        material: MaterialLayouts<'_>,
    ) -> Result<Self> {
        let mut programs = [None, None, None, None];
        for (slot, program) in programs.iter_mut().enumerate() {
            if (!soft && slot >= 2) || (!antialias && slot % 2 == 1) {
                continue;
            }
            let stage = if slot < 2 {
                Stage::Opaque
            } else {
                Stage::OpaqueSoft
            };
            *program = Some(PassProgram::compile(
                device,
                shader,
                stage,
                if slot % 2 == 0 { 1 } else { AA_SAMPLES },
                Some(material),
            )?);
        }
        Ok(Self {
            programs,
            camera: [None, None, None, None],
        })
    }

    fn prepare(
        &mut self,
        device: &wgpu::Device,
        entries: &[wgpu::BindGroupEntry<'_>],
        slot: usize,
        fault: &OnceLock<String>,
    ) -> Result<()> {
        if self.camera[slot].is_none() {
            self.camera[slot] = Some(
                self.programs[slot]
                    .as_ref()
                    .ok_or("GPU material camera shader unavailable")?
                    .bind(device, entries),
            );
        }
        check(fault)
    }
}

struct DataPipelines {
    layout: wgpu::BindGroupLayout,
    passes: CameraPrograms,
}

impl DataPipelines {
    fn metallic(
        device: &wgpu::Device,
        shader: &wgpu::ShaderModule,
        antialias: bool,
        soft: bool,
        normal: bool,
        mask: Option<&wgpu::BindGroupLayout>,
    ) -> Result<Self> {
        let layout = paint::Bindings::metallic_layout(device, normal);
        let passes = CameraPrograms::new(
            device,
            shader,
            antialias,
            soft,
            MaterialLayouts {
                image: &layout,
                mask,
                normal,
                metallic: true,
            },
        )?;
        Ok(Self { layout, passes })
    }
}

struct CandidatePaint {
    batch: Batch,
    mask: Option<MaskPipelines>,
    mask_cameras: Option<Box<CameraPrograms>>,
    normal_layout: Option<wgpu::BindGroupLayout>,
    normal_cameras: Option<Box<CameraPrograms>>,
    masked_normal_cameras: Option<Box<CameraPrograms>>,
    mr: [Option<DataPipelines>; 4],
}

/// Validate the bounded scene on CPU before the CLI requests any adapter.
pub(crate) struct Prepared<'a> {
    pub(crate) scene: &'a Generated,
    media: media::Media,
    point_lights: Vec<crate::scene::PointLight>,
    glass_plan: Option<glass::GlassPlan>,
    inst_plan: Option<instances::InstPlan>,
    layout: Option<Layout>,
    paint: Option<paint::Plan<'a>>,
}
impl<'a> Prepared<'a> {
    pub(crate) fn new(scene: &'a Generated) -> Result<Self> {
        if scene.has_double_sided() {
            return Err(crate::scene::DOUBLE_SIDED_BACKEND.into());
        }
        if scene.has_vertex_rgb() {
            return Err(crate::scene::packed_rgb::BACKEND.into());
        }
        let layout = Layout::for_scene(scene)?;
        let paint = paint::Plan::new(scene)?;
        Ok(Self {
            scene,
            layout,
            paint,
            media: media::Media::zeroed(),
            point_lights: Vec::new(),
            glass_plan: None,
            inst_plan: None,
        })
    }

    pub(crate) fn with_point_lights(mut self, lights: &[crate::scene::PointLight]) -> Self {
        self.point_lights = lights.iter().copied().take(16).collect();
        self
    }

    pub(crate) fn with_scene_extras(mut self, authored: &crate::scene::Scene) -> Self {
        if !authored.glass.is_empty() {
            let plan = glass::GlassPlan::from_scene(authored, self.scene);
            if !plan.is_empty() {
                self.glass_plan = Some(plan);
            }
        }
        if !authored.instances.is_empty() {
            let plan = instances::InstPlan::from_scene(authored);
            if !plan.is_empty() {
                self.inst_plan = Some(plan);
            }
        }
        self
    }
}

struct SoftShadow {
    blockers: wgpu::TextureView,
    sun: Pass,
    quality: [Option<MainPasses>; 2],
}

impl SoftShadow {
    fn new(
        device: &wgpu::Device,
        shader: &wgpu::ShaderModule,
        entries: &[wgpu::BindGroupEntry<'_>],
        fault: &OnceLock<String>,
    ) -> Result<Self> {
        // A portable linear color mirror packs 24 depth bits. GLES can read
        // this without textureLoad(sampler2DShadow) or renderable float color.
        let blockers = texture(
            device,
            "sun blocker depths",
            [SHADOW_SIZE; 2],
            BLOCKER_DEPTH,
            Tex::TEXTURE_BINDING
                | if cfg!(test) {
                    Tex::COPY_SRC
                } else {
                    Tex::empty()
                },
            1,
        )
        .create_view(&Default::default());
        let sun = Pass::new(
            device,
            shader,
            Stage::SunWithBlockers,
            &entries[..1],
            fault,
            1,
        )?;
        Ok(Self {
            blockers,
            sun,
            quality: [None, None],
        })
    }

    fn prepare(
        &mut self,
        device: &wgpu::Device,
        shader: &wgpu::ShaderModule,
        entries: [wgpu::BindGroupEntry<'_>; 7],
        fault: &OnceLock<String>,
        samples: u32,
    ) -> Result<()> {
        let slot = &mut self.quality[usize::from(samples > 1)];
        if slot.is_none() {
            let [a, b, c, d, e, f, g] = entries;
            let entries = [
                a,
                b,
                c,
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.blockers),
                },
                d,
                e,
                f,
                g,
            ];
            *slot = Some(MainPasses::new(device, shader, &entries, fault, samples)?);
        }
        Ok(())
    }
}

fn check(fault: &OnceLock<String>) -> Result<()> {
    match fault.get() {
        Some(error) => Err(error.clone()),
        None => Ok(()),
    }
}

/// A device, its immutable pipelines, and one resident scene and image size.
pub struct GpuRenderer {
    media: media::Media,
    point_lights: Vec<crate::scene::PointLight>,
    exposure_ev: f32,
    sim_time: f32,
    camera_jitter_ndc: [f32; 2],
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter: String,
    software: bool,
    fault: Arc<OnceLock<String>>,
    uniform: wgpu::Buffer,
    shadow: wgpu::TextureView,
    sampler: wgpu::Sampler,
    shader: wgpu::ShaderModule,
    msaa_supported: bool,
    soft_supported: bool,
    paint_supported: bool,
    normals_supported: bool,
    paint_bindings: Option<paint::Bindings>,
    paint_passes: [Option<Pass>; 4],
    mask_pipelines: Option<MaskPipelines>,
    mask_cameras: Option<Box<CameraPrograms>>,
    normal_layout: Option<wgpu::BindGroupLayout>,
    normal_cameras: Option<Box<CameraPrograms>>,
    masked_normal_cameras: Option<Box<CameraPrograms>>,
    mr_pipelines: [Option<DataPipelines>; 4],
    shadow_angle: f32,
    env_map_view: wgpu::TextureView,
    env_sampler: wgpu::Sampler,
    env_max_mip: f32,
    has_env_texture: bool,
    env_override: Option<[[f32; 3]; 3]>,
    gi_volume_view: wgpu::TextureView,
    gi_cache_view: wgpu::TextureView,
    gi_volume_bounds: Option<([f32; 3], f32, f32)>, // (min_world, inv_span, voxel_step_world)
    gi_bounce_override: Option<[f32; 3]>,
    last_shadow_angle: f32,
    shadow_key: Option<[f32; 4]>,
    shadow_has_blockers: bool,
    soft_shadow: Option<SoftShadow>,
    sun: Pass,
    preview: MainPasses,
    antialiased: Option<MainPasses>,
    post: post::PostProcessor,
    taa: taa::RealTimeTaa,
    glass: glass::GlassRenderer,
    instances: instances::InstRenderer,
    batch: Option<Batch>,
    targets: Option<Targets>,
    #[cfg(test)]
    test_camera_depth: Option<wgpu::TextureView>,
    pending: VecDeque<wgpu::SubmissionIndex>,
}

impl GpuRenderer {
    /// Select a native adapter. WGPU_BACKEND may restrict the backend for diagnostics.
    pub fn new() -> Result<Self> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|e| format!("no wgpu adapter: {e}"))?;
        Self::for_adapter(adapter)
    }

    fn for_adapter(adapter: wgpu::Adapter) -> Result<Self> {
        let info = adapter.get_info();
        let hdr_features = adapter.get_texture_format_features(COLOR_HDR);
        if !hdr_features
            .allowed_usages
            .contains(Tex::RENDER_ATTACHMENT | Tex::TEXTURE_BINDING)
            || !hdr_features
                .flags
                .contains(wgpu::TextureFormatFeatureFlags::FILTERABLE)
        {
            return Err(
                "GPU adapter does not support renderable filterable Rgba16Float HDR targets".into(),
            );
        }
        let color_caps = hdr_features.flags;
        let depth_caps = adapter.get_texture_format_features(DEPTH).flags;
        let msaa_supported = color_caps
            .contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE)
            && color_caps.sample_count_supported(AA_SAMPLES)
            && depth_caps.sample_count_supported(AA_SAMPLES);
        let soft_supported = adapter
            .get_texture_format_features(BLOCKER_DEPTH)
            .allowed_usages
            .contains(Tex::RENDER_ATTACHMENT | Tex::TEXTURE_BINDING);
        let can_sample = |format| {
            let caps = adapter.get_texture_format_features(format);
            caps.allowed_usages
                .contains(Tex::TEXTURE_BINDING | Tex::COPY_DST)
                && caps
                    .flags
                    .contains(wgpu::TextureFormatFeatureFlags::FILTERABLE)
        };
        let paint_supported = can_sample(paint::FORMAT);
        let normals_supported = can_sample(paint::NORMAL_FORMAT);
        let adapter_limits = adapter.limits();
        let limits = wgpu::Limits {
            max_texture_dimension_2d: adapter_limits
                .max_texture_dimension_2d
                .min(MAX_EDGE)
                .max(4096),
            max_buffer_size: adapter_limits.max_buffer_size.min(MAX_BUFFER).max(64 << 20),
            ..wgpu::Limits::downlevel_webgl2_defaults()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("RozzModeling"),
            required_limits: limits,
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            ..Default::default()
        }))
        .map_err(|e| format!("wgpu device creation: {e}"))?;

        // Make asynchronous driver/validation failures visible to CLI callers
        // rather than panicking, continuing to submit, or returning stale pixels.
        let fault = Arc::new(OnceLock::new());
        let errors = fault.clone();
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
            let _ = errors.set(format!("wgpu: {e}"));
        }));
        let lost = fault.clone();
        device.set_device_lost_callback(move |reason, message| {
            let _ = lost.set(format!("wgpu device lost ({reason:?}): {message}"));
        });

        let shader = device.create_shader_module(wgpu::include_wgsl!("gpu.wgsl"));
        check(&fault)?;
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera and light"),
            size: size_of::<Frame>() as u64,
            usage: Buf::UNIFORM | Buf::COPY_DST,
            mapped_at_creation: false,
        });
        let shadow = texture(
            &device,
            "sun depth",
            [SHADOW_SIZE; 2],
            DEPTH,
            Tex::TEXTURE_BINDING,
            1,
        )
        .create_view(&Default::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow PCF"),
            compare: Some(wgpu::CompareFunction::LessEqual),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let env_fallback = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("env fallback 1x1"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: Format::Rgba16Float,
            usage: Tex::TEXTURE_BINDING | Tex::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &env_fallback,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[0u8; 8],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(8),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let env_map_view = env_fallback.create_view(&Default::default());
        let env_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("env equirect PMREM"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let gi_fallback = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("GI fallback 1x1x1"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: Format::Rgba16Float,
            usage: Tex::TEXTURE_BINDING | Tex::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &gi_fallback,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[0u8; 8],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(8),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let gi_volume_view = gi_fallback.create_view(&Default::default());
        let gi_cache_view = gi_fallback.create_view(&Default::default());
        let entries = scene_entries(
            &uniform,
            &shadow,
            &sampler,
            &env_map_view,
            &env_sampler,
            &gi_volume_view,
            &gi_cache_view,
        );
        let sun = Pass::new(&device, &shader, Stage::Sun, &entries[..1], &fault, 1)?;
        let preview = MainPasses::new(&device, &shader, &entries, &fault, 1)?;
        let post = post::PostProcessor::new(&device);
        let taa = taa::RealTimeTaa::new(&device);
        let glass = glass::GlassRenderer::new(&device);
        let instances = instances::InstRenderer::new(&device);
        Ok(Self {
            media: media::Media::zeroed(),
            point_lights: Vec::new(),
            exposure_ev: 0.0,
            sim_time: 0.0,
            camera_jitter_ndc: [0.0, 0.0],
            device,
            queue,
            fault,
            uniform,
            shadow,
            sampler,
            shader,
            msaa_supported,
            soft_supported,
            paint_supported,
            normals_supported,
            paint_bindings: None,
            paint_passes: [None, None, None, None],
            mask_pipelines: None,
            mask_cameras: None,
            normal_layout: None,
            normal_cameras: None,
            masked_normal_cameras: None,
            mr_pipelines: [None, None, None, None],
            shadow_angle: DEFAULT_SHADOW_ANGLE,
            env_map_view,
            env_sampler,
            env_max_mip: 0.0,
            has_env_texture: false,
            env_override: None,
            gi_volume_view,
            gi_cache_view,
            gi_volume_bounds: None,
            gi_bounce_override: None,
            last_shadow_angle: 0.0,
            shadow_has_blockers: false,
            soft_shadow: None,
            sun,
            preview,
            antialiased: None,
            post,
            taa,
            glass,
            instances,
            adapter: format!("{} ({:?}, {:?})", info.name, info.backend, info.device_type),
            software: info.device_type == wgpu::DeviceType::Cpu,
            batch: None,
            targets: None,
            #[cfg(test)]
            test_camera_depth: None,
            shadow_key: None,
            pending: VecDeque::with_capacity(MAX_IN_FLIGHT),
        })
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter
    }

    pub fn is_software(&self) -> bool {
        self.software
    }

    pub fn supports_opaque_png(&self) -> bool {
        self.paint_supported
    }

    pub fn supports_normal_png(&self) -> bool {
        self.normals_supported
    }

    /// Actual samples per pixel in the most recent offscreen draw or capture.
    pub fn sample_count(&self) -> u32 {
        self.targets.as_ref().map_or(1, |t| t.attachments.samples)
    }

    /// Upload a real Radiance `.hdr` environment as a roughness-prefiltered
    /// RGBA16F equirectangular mip pyramid (PMREM-lite) for hardware-filtered IBL.
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    pub fn set_env_hdri(&mut self, hdri: &crate::env_hdri::Hdri) -> u32 {
        let (colors, _sun_dir, _sun_col) = hdri.gpu_env_colors();
        self.env_override = Some(colors);
        let mips = hdri.prefiltered_mips_rgba16f(256, 5);
        if mips.is_empty() {
            return 0;
        }
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("env HDRI PMREM"),
            size: wgpu::Extent3d {
                width: mips[0].width,
                height: mips[0].height,
                depth_or_array_layers: 1,
            },
            mip_level_count: mips.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: Format::Rgba16Float,
            usage: Tex::TEXTURE_BINDING | Tex::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        for (level, mip) in mips.iter().enumerate() {
            let bytes: &[u8] = bytemuck::cast_slice(&mip.rgba16f);
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: level as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(mip.width * 8),
                    rows_per_image: Some(mip.height),
                },
                wgpu::Extent3d {
                    width: mip.width,
                    height: mip.height,
                    depth_or_array_layers: 1,
                },
            );
        }
        self.env_map_view = tex.create_view(&Default::default());
        self.env_max_mip = (mips.len() - 1) as f32;
        self.has_env_texture = true;
        // Refresh cached frame bind groups so every pass samples the new HDRI texture view.
        self.rebuild_frame_passes();
        mips.len() as u32
    }

    fn rebuild_frame_passes(&mut self) {
        let entries = scene_entries(
            &self.uniform,
            &self.shadow,
            &self.sampler,
            &self.env_map_view,
            &self.env_sampler,
            &self.gi_volume_view,
            &self.gi_cache_view,
        );
        if let Ok(preview) = MainPasses::new(&self.device, &self.shader, &entries, &self.fault, 1) {
            self.preview = preview;
        }
        self.antialiased = None;
        self.soft_shadow = None;
        self.paint_passes = [None, None, None, None];
        self.mask_cameras = None;
        self.normal_cameras = None;
        self.masked_normal_cameras = None;
        self.mr_pipelines = [None, None, None, None];
    }

    /// Solve a 32³ Radiance Cascades Lumen-lite GI + Surface Cache volume for `world`
    /// and upload both 3D `Rgba16Float` volumes (`512 KiB` VRAM, zero RT cores).
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    pub(crate) fn solve_and_upload_gi(
        &mut self,
        world: &Generated,
        grid_dim: usize,
        base_rays: usize,
    ) -> std::result::Result<(rozz_gi_cascade::CascadeReport, [f32; 3], usize), String> {
        let mut pos = Vec::new();
        let mut ix = Vec::new();
        let mut tri_colors = Vec::new();
        for mesh in &world.meshes {
            let base = pos.len() as u32;
            for v in &mesh.vertices {
                pos.push(v.position.to_array());
            }
            let col = mesh.material.base_color.to_array();
            for tri in mesh.indices.as_chunks::<3>().0 {
                ix.extend_from_slice(&[base + tri[0], base + tri[1], base + tri[2]]);
                tri_colors.push(col);
            }
        }
        let cfg = rozz_gi_cascade::CascadeConfig {
            grid_dim,
            levels: 3,
            base_rays,
            sun_dir: world.light.direction.to_array(),
            sun_color: world.light.color.to_array(),
            sun_intensity: world.light.intensity,
            ..Default::default()
        };
        let field = rozz_gi_cascade::solve_cascades(&pos, &ix, &tri_colors, &cfg)?;
        let mut sum = [0.0f64; 3];
        let mut cnt = 0usize;
        for (&occ, &irr) in field.occupied.iter().zip(&field.irradiance) {
            if occ != 0 {
                sum[0] += irr[0] as f64;
                sum[1] += irr[1] as f64;
                sum[2] += irr[2] as f64;
                cnt += 1;
            }
        }
        let avg = if cnt > 0 {
            [
                (sum[0] / cnt as f64) as f32,
                (sum[1] / cnt as f64) as f32,
                (sum[2] / cnt as f64) as f32,
            ]
        } else {
            [0.08, 0.09, 0.11]
        };
        self.set_gi_field(&field, avg);
        let vram = field.grid_dim * field.grid_dim * field.grid_dim * 16;
        Ok((field.report, avg, vram))
    }

    /// Upload a full 3D Radiance Cascades GI irradiance volume (`Rgba16Float`,
    /// hardware trilinear lookup) for real spatially-varying Lumen-lite color bleed.
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    pub fn set_gi_field(&mut self, field: &rozz_gi_cascade::CascadeField, fallback_rgb: [f32; 3]) {
        self.gi_bounce_override = Some(fallback_rgb);
        let n = field.grid_dim as u32;
        if n < 2 || field.max_span <= 1e-4 {
            return;
        }
        let smoothed = field.smoothed_irradiance();
        let mut texels = Vec::with_capacity(smoothed.len() * 4);
        let one = crate::env_hdri::f32_to_f16(1.0);
        for &[r, g, b] in &smoothed {
            texels.push(crate::env_hdri::f32_to_f16(r));
            texels.push(crate::env_hdri::f32_to_f16(g));
            texels.push(crate::env_hdri::f32_to_f16(b));
            texels.push(one);
        }
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("GI Radiance Cascades 3D"),
            size: wgpu::Extent3d {
                width: n,
                height: n,
                depth_or_array_layers: n,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: Format::Rgba16Float,
            usage: Tex::TEXTURE_BINDING | Tex::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let bytes: &[u8] = bytemuck::cast_slice(&texels);
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(n * 8),
                rows_per_image: Some(n),
            },
            wgpu::Extent3d {
                width: n,
                height: n,
                depth_or_array_layers: n,
            },
        );
        self.gi_volume_view = tex.create_view(&Default::default());
        // Upload 3D Lumen-lite surface cache (rgb = lit direct radiance, a = occupancy).
        let mut cache_texels = Vec::with_capacity(field.surface_cache.len() * 4);
        for &[r, g, b, a] in &field.surface_cache {
            cache_texels.push(crate::env_hdri::f32_to_f16(r));
            cache_texels.push(crate::env_hdri::f32_to_f16(g));
            cache_texels.push(crate::env_hdri::f32_to_f16(b));
            cache_texels.push(crate::env_hdri::f32_to_f16(a));
        }
        let cache_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("GI Lumen Surface Cache 3D"),
            size: wgpu::Extent3d {
                width: n,
                height: n,
                depth_or_array_layers: n,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: Format::Rgba16Float,
            usage: Tex::TEXTURE_BINDING | Tex::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let cache_bytes: &[u8] = bytemuck::cast_slice(&cache_texels);
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &cache_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            cache_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(n * 8),
                rows_per_image: Some(n),
            },
            wgpu::Extent3d {
                width: n,
                height: n,
                depth_or_array_layers: n,
            },
        );
        self.gi_cache_view = cache_tex.create_view(&Default::default());
        self.gi_volume_bounds = Some((field.min, 1.0 / field.max_span, field.max_span / n as f32));
        self.rebuild_frame_passes();
    }

    /// Set the directional emitter's angular half-angle, in degrees. Zero
    /// restores fixed PCF. Only image captures use contact hardening.
    pub fn set_exposure_ev(&mut self, ev: f32) {
        if ev.is_finite() {
            self.exposure_ev = ev.clamp(-4.0, 4.0);
        }
    }

    pub fn set_sim_time(&mut self, seconds: f32) {
        if seconds.is_finite() {
            self.sim_time = seconds.max(0.0);
        }
    }

    pub fn set_camera_jitter_ndc(&mut self, jx: f32, jy: f32) {
        self.camera_jitter_ndc = [
            if jx.is_finite() { jx } else { 0.0 },
            if jy.is_finite() { jy } else { 0.0 },
        ];
    }

    pub fn set_shadow_angle_degrees(&mut self, degrees: f32) -> Result<()> {
        let degrees = validate_shadow_angle(degrees)?;
        if degrees > 0.0 && !self.soft_supported {
            return Err(
                "this adapter cannot render the blocker depth map; use --shadow-angle 0".into(),
            );
        }
        self.shadow_angle = degrees;
        Ok(())
    }

    /// Actual contact-hardening half-angle in the most recent frame, or zero.
    pub fn shadow_angle_degrees(&self) -> f32 {
        self.last_shadow_angle
    }

    /// Logical sizes of retained GPU buffers and textures, including optional
    /// capture storage. Not driver residency, RSS, or peak transfer memory.
    pub fn allocated_bytes(&self) -> u64 {
        let extra = if self.sample_count() > 1 {
            AA_EXTRA_BPP
        } else {
            0
        };
        self.uniform.size()
            + u64::from(SHADOW_SIZE).pow(2) * 4
            + if self.soft_shadow.is_some() {
                u64::from(SHADOW_SIZE).pow(2) * 4
            } else {
                0
            }
            + self.batch.as_ref().map_or(0, Batch::allocated_bytes)
            + self.targets.as_ref().map_or(0, |t| {
                (8 + extra) * t.image.width() as u64 * t.image.height() as u64
                    + t.readback.as_ref().map_or(0, wgpu::Buffer::size)
            })
    }

    /// Replace the resident scene. Uploading invalidates shadows; camera or
    /// lighting-only edits should instead be passed to draw/render directly.
    #[cfg(test)]
    pub fn upload(&mut self, scene: &Generated) -> Result<()> {
        self.upload_prepared(Prepared::new(scene)?)
    }

    pub(crate) fn upload_prepared(
        &mut self,
        Prepared {
            scene,
            layout,
            paint,
            media,
            point_lights,
            glass_plan,
            inst_plan,
        }: Prepared<'_>,
    ) -> Result<()> {
        check(&self.fault)?;
        if scene.has_metallic_roughness() && !self.normals_supported {
            return Err(paint::MR_CAPABILITY.into());
        }
        if scene.has_normal_maps() && !self.normals_supported {
            return Err(paint::NORMAL_CAPABILITY.into());
        }
        if scene.textured() && !self.paint_supported {
            return Err(paint::CAPABILITY.into());
        }
        if let Some(plan) = paint {
            self.upload_painted(scene, layout.expect("nonempty painted scene"), plan)?;
            let center = self.batch.as_ref().map_or(Vec3::ZERO, |b| b.center);
            self.media = media.anchored(center);
            self.point_lights = point_lights;
            if let Some(gp) = &glass_plan {
                self.glass.upload(&self.device, &self.queue, gp, center);
            }
            if let Some(ip) = &inst_plan {
                self.instances.upload(&self.device, &self.queue, ip, center);
            }
            return Ok(());
        }
        if self
            .batch
            .as_ref()
            .zip(layout.as_ref())
            .is_some_and(|(old, new)| old.paint.is_none() && new.fits(&old.buffer))
        {
            // Ordered queue writes see prior draws finish before changing the
            // resident buffer. The CPU can pack the next pose without draining
            // the whole device; still bound outstanding transfers.
            self.throttle()?;
        } else {
            // Don't let alternating allocation sizes keep old geometry alive.
            self.wait()?;
        }
        self.batch = layout
            .map(|l| {
                Batch::upload(
                    &self.device,
                    &self.queue,
                    scene,
                    self.batch.as_ref(),
                    l,
                    None,
                )
            })
            .transpose()?;
        self.invalidate_shadows();
        self.pending.extend(self.queue.submit([]));
        check(&self.fault)?;
        self.release_combined_material_programs(false);
        let center = self.batch.as_ref().map_or(Vec3::ZERO, |b| b.center);
        self.media = media.anchored(center);
        self.point_lights = point_lights;
        if let Some(gp) = &glass_plan {
            self.glass.upload(&self.device, &self.queue, gp, center);
        }
        if let Some(ip) = &inst_plan {
            self.instances.upload(&self.device, &self.queue, ip, center);
        }
        Ok(())
    }

    fn release_combined_material_programs(&mut self, keep_mask: bool) {
        self.masked_normal_cameras = None;
        // These layouts are shared with old material classes if present.
        // Do not hold either resource after a combined-only material is gone.
        if self.normal_cameras.is_none() {
            self.normal_layout = None;
        }
        if !keep_mask && self.mask_cameras.is_none() {
            self.mask_pipelines = None;
        }
    }

    fn upload_painted(
        &mut self,
        scene: &Generated,
        layout: Layout,
        plan: paint::Plan<'_>,
    ) -> Result<()> {
        self.wait()?;
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let memory = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let internal = self.device.push_error_scope(wgpu::ErrorFilter::Internal);
        let replacement = self
            .paint_bindings
            .is_none()
            .then(|| paint::Bindings::new(&self.device));
        let bindings = self
            .paint_bindings
            .as_ref()
            .or(replacement.as_ref())
            .unwrap();

        // Never write a reuse buffer while creation or decoding of new scene
        // resources can still fail. Only install the new batch after submit.
        let mixed = plan.normal_variant(true);
        let keep_mask = plan.masked();
        let candidate = (|| -> Result<CandidatePaint> {
            let mask = if plan.masked() && self.mask_pipelines.is_none() {
                Some(MaskPipelines::new(
                    &self.device,
                    &self.shader,
                    bindings,
                    self.soft_supported,
                )?)
            } else {
                None
            };
            let active_mask = self.mask_pipelines.as_ref().or(mask.as_ref());
            let cutoff = active_mask.map(|p| &p.layout.layout);

            let camera = |material| {
                CameraPrograms::new(
                    &self.device,
                    &self.shader,
                    self.msaa_supported,
                    self.soft_supported,
                    material,
                )
                .map(Box::new)
            };
            let mask_cameras = if plan.mask_camera() && self.mask_cameras.is_none() {
                Some(camera(MaterialLayouts {
                    image: &bindings.layout,
                    mask: cutoff,
                    normal: false,
                    metallic: false,
                })?)
            } else {
                None
            };

            let normal = plan.normal_variant(false);
            let normal_layout = ((normal || mixed) && self.normal_layout.is_none())
                .then(|| paint::Bindings::normal_layout(&self.device));
            let active_normal = self.normal_layout.as_ref().or(normal_layout.as_ref());
            let normal_cameras = if normal && self.normal_cameras.is_none() {
                Some(camera(MaterialLayouts {
                    image: active_normal.unwrap(),
                    mask: None,
                    normal: true,
                    metallic: false,
                })?)
            } else {
                None
            };
            let masked_normal_cameras = if mixed && self.masked_normal_cameras.is_none() {
                Some(camera(MaterialLayouts {
                    image: active_normal.unwrap(),
                    mask: cutoff,
                    normal: true,
                    metallic: false,
                })?)
            } else {
                None
            };

            let mut mr = [None, None, None, None];
            for (i, candidate) in mr.iter_mut().enumerate() {
                if plan.metallic_variant(i) && self.mr_pipelines[i].is_none() {
                    *candidate = Some(DataPipelines::metallic(
                        &self.device,
                        &self.shader,
                        self.msaa_supported,
                        self.soft_supported,
                        i % 2 == 1,
                        if i >= 2 { cutoff } else { None },
                    )?);
                }
            }
            let mr_layouts = [0usize, 1, 2, 3].map(|i| {
                self.mr_pipelines[i]
                    .as_ref()
                    .or(mr[i].as_ref())
                    .map(|p| &p.layout)
            });
            let mut batch =
                Batch::upload(&self.device, &self.queue, scene, None, layout, plan.order())?;
            batch.paint = Some(paint::Resident::upload(
                &self.device,
                &self.queue,
                scene,
                plan,
                paint::ResidentLayouts {
                    images: bindings,
                    mask: active_mask.map(|p| &p.layout),
                    normal: active_normal,
                    metallic: mr_layouts,
                },
            )?);
            Ok(CandidatePaint {
                batch,
                mask,
                mask_cameras,
                normal_layout,
                normal_cameras,
                masked_normal_cameras,
                mr,
            })
        })();
        let submission = self.queue.submit([]);
        let errs = [internal.pop(), memory.pop(), validation.pop()];
        self.poll(submission.clone())?;
        for fut in errs {
            if let Some(err) = pollster::block_on(fut) {
                return Err(format!("GPU PNG texture upload: {err}"));
            }
        }
        if submission.is_none() {
            return Err("GPU PNG texture upload did not submit".into());
        }
        let CandidatePaint {
            batch,
            mask,
            mask_cameras,
            normal_layout,
            normal_cameras,
            masked_normal_cameras,
            mr,
        } = candidate?;
        self.batch = Some(batch);
        if let Some(mask) = mask {
            self.mask_pipelines = Some(mask);
        }
        if let Some(mask_cameras) = mask_cameras {
            self.mask_cameras = Some(mask_cameras);
        }
        if let Some(normal_layout) = normal_layout {
            self.normal_layout = Some(normal_layout);
        }
        if let Some(normal_cameras) = normal_cameras {
            self.normal_cameras = Some(normal_cameras);
        }
        if !mixed {
            self.release_combined_material_programs(keep_mask);
        } else if let Some(masked_normal_cameras) = masked_normal_cameras {
            self.masked_normal_cameras = Some(masked_normal_cameras);
        }
        for (resident, new) in self.mr_pipelines.iter_mut().zip(mr) {
            if let Some(pipeline) = new {
                *resident = Some(pipeline);
            }
        }
        if let Some(replacement) = replacement {
            self.paint_bindings = Some(replacement);
        }
        self.invalidate_shadows();
        Ok(())
    }

    /// Force a fresh shadow pass without replacing any resources.
    pub fn invalidate_shadows(&mut self) {
        self.shadow_key = None;
    }

    fn poll(&self, submission_index: Option<wgpu::SubmissionIndex>) -> Result<()> {
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index,
                timeout: Some(TIMEOUT),
            })
            .map_err(|e| format!("wgpu poll: {e}"))?;
        check(&self.fault)
    }

    fn throttle(&mut self) -> Result<()> {
        if self.pending.len() >= MAX_IN_FLIGHT {
            self.poll(self.pending.front().cloned())?;
            self.pending.pop_front();
        }
        Ok(())
    }

    /// Wait for all submitted work. Include this in throughput measurements.
    pub fn wait(&mut self) -> Result<()> {
        self.poll(None)?;
        self.pending.clear();
        Ok(())
    }

    /// Queue a frame entirely on-device. Up to three submissions can overlap.
    pub fn draw(&mut self, camera: &Camera, light: &Light, width: u32, height: u32) -> Result<()> {
        self.submit(camera, light, width, height, false, None)
    }

    #[cfg(all(feature = "desktop", any(windows, target_os = "linux")))]
    fn present_retained(&mut self, extent: [u32; 2], present: &mut PresentPass<'_>) -> Result<()> {
        check(&self.fault)?;
        self.throttle()?;
        let targets = self
            .targets
            .as_ref()
            .filter(|target| {
                target.for_surface && [target.image.width(), target.image.height()] == extent
            })
            .ok_or("no current GPU viewport to present")?;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        present(&self.device, &mut encoder, &targets.color);
        let submitted = self
            .queue
            .submit([encoder.finish()])
            .ok_or("GPU compositor submission rejected")?;
        self.pending.push_back(submitted);
        check(&self.fault)
    }

    fn submit(
        &mut self,
        camera: &Camera,
        light: &Light,
        width: u32,
        height: u32,
        capture: bool,
        present: Option<&mut PresentPass<'_>>,
    ) -> Result<()> {
        let mode = if capture {
            Capture::Full
        } else {
            Capture::None
        };
        self.submit_frame(camera, light, [width, height], mode, present)
    }

    fn submit_frame(
        &mut self,
        camera: &Camera,
        light: &Light,
        [width, height]: [u32; 2],
        mode: Capture,
        present: Option<&mut PresentPass<'_>>,
    ) -> Result<()> {
        check(&self.fault)?;
        let for_surface = present.is_some();
        let capture = mode != Capture::None;
        if capture && for_surface {
            return Err("native presentation never captures pixels".into());
        }
        validate_frame_size([width, height])?;
        let mut frame = Frame::new(
            camera,
            light,
            width as f32 / height as f32,
            self.batch.as_ref(),
        )?;
        if self.camera_jitter_ndc[0] != 0.0 || self.camera_jitter_ndc[1] != 0.0 {
            let jitter = Mat4::from_translation(Vec3::new(
                self.camera_jitter_ndc[0],
                self.camera_jitter_ndc[1],
                0.0,
            ));
            frame.camera_clip =
                (jitter * Mat4::from_cols_array_2d(&frame.camera_clip)).to_cols_array_2d();
        } else if for_surface {
            let [jx, jy] = self.taa.next_jitter_ndc(width, height);
            let jitter = Mat4::from_translation(Vec3::new(jx, jy, 0.0));
            frame.camera_clip =
                (jitter * Mat4::from_cols_array_2d(&frame.camera_clip)).to_cols_array_2d();
        }
        frame.media = self.media;
        let center = self.batch.as_ref().map_or(Vec3::ZERO, |b| b.center);
        let n_pl = self.point_lights.len().min(16);
        frame.point_count = [n_pl as u32, 0, 0, self.sim_time.to_bits()];
        for (i, pl) in self.point_lights.iter().take(n_pl).enumerate() {
            let p = pl.position - center;
            frame.point_pos_rad[i] = [p.x, p.y, p.z, pl.radius];
            frame.point_col_int[i] = [pl.color.x, pl.color.y, pl.color.z, pl.intensity];
            frame.point_emissive[i / 4][i % 4] = pl.emissive_radius;
        }
        if let Some([z, h, g]) = self.env_override {
            frame.env_zenith = [z[0], z[1], z[2], 0.0];
            frame.env_horizon = [h[0], h[1], h[2], 0.0];
            frame.env_ground = [g[0], g[1], g[2], 0.0];
            frame.env_params[0] = 1.0;
            frame.env_params[2] = if self.has_env_texture { 1.0 } else { 0.0 };
            frame.env_params[3] = self.env_max_mip;
        }
        if let Some(gb) = self.gi_bounce_override {
            frame.gi_bounce = [gb[0], gb[1], gb[2], 0.0];
            if let Some((min_w, inv_span, voxel_step)) = self.gi_volume_bounds {
                let c = self.batch.as_ref().map_or(Vec3::ZERO, |b| b.center);
                frame.gi_origin = [min_w[0] - c.x, min_w[1] - c.y, min_w[2] - c.z, inv_span];
                frame.gi_bounce[3] = voxel_step;
                frame.env_params[1] = 2.0; // real 3D Radiance Cascades volume
            } else {
                frame.env_params[1] = 1.0;
            }
        }
        let samples = sample_count(
            self.msaa_supported && self.batch.is_some(),
            capture,
            width,
            height,
        );
        let use_soft = capture
            && self.soft_supported
            && self.shadow_angle > 0.0
            && self.batch.is_some()
            && light.intensity > 0.0
            && light.color.max_element() > 0.0;
        if use_soft {
            frame.shadow_v[3] = self.shadow_angle.to_radians().tan();
            let entries = scene_entries(
                &self.uniform,
                &self.shadow,
                &self.sampler,
                &self.env_map_view,
                &self.env_sampler,
                &self.gi_volume_view,
                &self.gi_cache_view,
            );
            if self.soft_shadow.is_none() {
                self.soft_shadow = Some(SoftShadow::new(
                    &self.device,
                    &self.shader,
                    &entries,
                    &self.fault,
                )?);
            }
            self.soft_shadow.as_mut().unwrap().prepare(
                &self.device,
                &self.shader,
                entries,
                &self.fault,
                samples,
            )?;
        } else if samples > 1 && self.antialiased.is_none() {
            let entries = scene_entries(
                &self.uniform,
                &self.shadow,
                &self.sampler,
                &self.env_map_view,
                &self.env_sampler,
                &self.gi_volume_view,
                &self.gi_cache_view,
            );
            self.antialiased = Some(MainPasses::new(
                &self.device,
                &self.shader,
                &entries,
                &self.fault,
                samples,
            )?);
        }
        let mapped_slot = 2 * usize::from(use_soft) + usize::from(samples > 1);
        if let Some(material) = self.batch.as_ref().and_then(|b| b.paint.as_ref()) {
            let prepare_mask = material.mask_camera()
                && self.mask_cameras.as_ref().unwrap().camera[mapped_slot].is_none();
            let prepare_normal = material.normal_variant(false)
                && self.normal_cameras.as_ref().unwrap().camera[mapped_slot].is_none();
            let prepare_masked_normal = material.normal_variant(true)
                && self.masked_normal_cameras.as_ref().unwrap().camera[mapped_slot].is_none();
            let prepare_mr = [0usize, 1, 2, 3].map(|i| {
                material.metallic_variant(i)
                    && self.mr_pipelines[i].as_ref().unwrap().passes.camera[mapped_slot].is_none()
            });
            if self.paint_passes[mapped_slot].is_none()
                || material.masked()
                || prepare_mask
                || prepare_normal
                || prepare_masked_normal
                || prepare_mr.into_iter().any(|needed| needed)
            {
                let [a, b, c, d, e, f, g] = scene_entries(
                    &self.uniform,
                    &self.shadow,
                    &self.sampler,
                    &self.env_map_view,
                    &self.env_sampler,
                    &self.gi_volume_view,
                    &self.gi_cache_view,
                );
                let mut entries = vec![a, b, c];
                if let Some(soft) = self.soft_shadow.as_ref().filter(|_| use_soft) {
                    entries.push(wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&soft.blockers),
                    });
                }
                entries.push(d);
                entries.push(e);
                entries.push(f);
                entries.push(g);
                if self.paint_passes[mapped_slot].is_none() {
                    self.paint_passes[mapped_slot] = Some(Pass::make(
                        &self.device,
                        &self.shader,
                        if use_soft {
                            Stage::OpaqueSoft
                        } else {
                            Stage::Opaque
                        },
                        &entries,
                        &self.fault,
                        samples,
                        Some(MaterialLayouts {
                            image: &self.paint_bindings.as_ref().unwrap().layout,
                            mask: None,
                            normal: false,
                            metallic: false,
                        }),
                    )?);
                }
                if material.masked() {
                    self.mask_pipelines.as_mut().unwrap().prepare(
                        &self.device,
                        &entries,
                        use_soft,
                        &self.fault,
                    )?;
                }
                for (needed, passes) in [
                    (prepare_mask, &mut self.mask_cameras),
                    (prepare_normal, &mut self.normal_cameras),
                    (prepare_masked_normal, &mut self.masked_normal_cameras),
                ] {
                    if needed {
                        passes.as_mut().unwrap().prepare(
                            &self.device,
                            &entries,
                            mapped_slot,
                            &self.fault,
                        )?;
                    }
                }
                for (i, needed) in prepare_mr.into_iter().enumerate() {
                    if needed {
                        self.mr_pipelines[i].as_mut().unwrap().passes.prepare(
                            &self.device,
                            &entries,
                            mapped_slot,
                            &self.fault,
                        )?;
                    }
                }
            }
        }
        if self.targets.as_ref().is_some_and(|t| {
            t.image.width() != width || t.image.height() != height || t.for_surface != for_surface
        }) {
            // Prevent rapid alternating resizes from queuing large old images.
            self.wait()?;
            self.targets = None;
        }
        if self
            .targets
            .as_ref()
            .is_some_and(|t| t.attachments.samples != samples)
        {
            self.wait()?;
            // Keep the resolved image and capture buffer when only sample count changes.
            self.targets.as_mut().unwrap().attachments =
                Attachments::new(&self.device, [width, height], samples);
        }
        self.throttle()?;
        let targets = self.targets.get_or_insert_with(|| {
            Targets::new(&self.device, [width, height], samples, for_surface)
        });
        check(&self.fault)?;
        self.queue.write_buffer(&self.uniform, 0, bytes_of(&frame));
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let soft = self.soft_shadow.as_ref().filter(|_| use_soft);
        let masked = self.mask_pipelines.as_ref();
        let mut refresh_shadow = false;
        if let Some(batch) = &self.batch {
            if self.shadow_key != Some(frame.sun) || (use_soft && !self.shadow_has_blockers) {
                let depth_attachment_color = [soft.map(|q| wgpu::RenderPassColorAttachment {
                    view: &q.blockers,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                        store: wgpu::StoreOp::Store,
                    },
                })];
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("directional shadow"),
                    color_attachments: if use_soft {
                        &depth_attachment_color
                    } else {
                        &[]
                    },
                    depth_stencil_attachment: Some(depth_attachment(&self.shadow, true)),
                    ..Default::default()
                });
                let plain = soft.map_or(&self.sun, |q| &q.sun);
                if let Some(paint) = batch.paint.as_ref().filter(|p| p.masked()) {
                    let shadow_shader = masked.unwrap().sunlight[usize::from(use_soft)]
                        .as_ref()
                        .unwrap();
                    batch.bind_geometry(&mut pass);
                    paint.draw_shadow(&mut pass, plain, shadow_shader);
                } else {
                    plain.set(&mut pass);
                    batch.draw(&mut pass);
                }
                if self.instances.has_draws() {
                    self.instances
                        .draw_shadow(&self.device, &mut pass, &self.uniform, use_soft);
                }
                refresh_shadow = true;
            }
        }
        {
            let main = if let Some(soft) = soft {
                soft.quality[usize::from(samples > 1)].as_ref().unwrap()
            } else if samples > 1 {
                self.antialiased.as_ref().unwrap()
            } else {
                &self.preview
            };
            let msaa = targets.attachments.color_msaa.as_ref();
            let camera_depth = depth_attachment(&targets.attachments.depth, false);
            #[cfg(test)]
            let camera_depth = match self.test_camera_depth.as_ref() {
                Some(view) => wgpu::RenderPassDepthStencilAttachment {
                    view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                },
                None => camera_depth,
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("forward rendering"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: msaa.unwrap_or(&targets.resolved),
                    depth_slice: None,
                    resolve_target: msaa.map(|_| &targets.resolved),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: if msaa.is_some() && !self.glass.has_draws() {
                            wgpu::StoreOp::Discard
                        } else {
                            wgpu::StoreOp::Store
                        },
                    },
                })],
                depth_stencil_attachment: Some(camera_depth),
                ..Default::default()
            });
            if let Some(batch) = &self.batch {
                if let Some(paint) = &batch.paint {
                    batch.bind_geometry(&mut pass);
                    paint.draw(
                        &mut pass,
                        &main.opaque,
                        self.paint_passes[mapped_slot].as_ref().unwrap(),
                        self.mask_cameras
                            .as_ref()
                            .and_then(|p| p.camera[mapped_slot].as_ref()),
                        [
                            self.normal_cameras.as_ref(),
                            self.masked_normal_cameras.as_ref(),
                        ]
                        .map(|p| p.and_then(|p| p.camera[mapped_slot].as_ref())),
                        [0usize, 1, 2, 3].map(|i| {
                            self.mr_pipelines[i]
                                .as_ref()
                                .and_then(|p| p.passes.camera[mapped_slot].as_ref())
                        }),
                    );
                } else {
                    main.opaque.set(&mut pass);
                    batch.draw(&mut pass);
                }
            }
            if self.instances.has_draws() {
                self.instances.draw(
                    &self.device,
                    &mut pass,
                    &self.uniform,
                    &self.shadow,
                    &self.sampler,
                    &self.env_map_view,
                    &self.env_sampler,
                    &self.gi_volume_view,
                    samples,
                );
            }
            main.sky.set(&mut pass);
            pass.draw(0..3, 0..1);
        }
        if self.glass.has_draws() {
            let msaa = targets.attachments.color_msaa.as_ref();
            self.glass.draw(
                &self.device,
                &mut encoder,
                &self.uniform,
                &targets.resolved_tex,
                msaa.unwrap_or(&targets.resolved),
                msaa.map(|_| &targets.resolved),
                &targets.attachments.depth,
                &self.env_map_view,
                &self.env_sampler,
                Vec3::new(frame.eye[0], frame.eye[1], frame.eye[2]),
                [targets.image.width(), targets.image.height()],
                samples,
            );
        }
        let curr_vp = Mat4::from_cols_array_2d(&frame.camera_clip);
        let post_params = post::PostParams::from_camera_sun(
            curr_vp,
            Vec3::new(frame.forward[0], frame.forward[1], frame.forward[2]),
            Vec3::new(frame.sun[0], frame.sun[1], frame.sun[2]),
            Vec3::new(frame.radiance[0], frame.radiance[1], frame.radiance[2]),
            self.exposure_ev,
        );
        let hdr_for_post = if for_surface {
            self.taa.resolve(
                &self.device,
                &self.queue,
                &mut encoder,
                &targets.resolved,
                &targets.attachments.depth,
                [targets.image.width(), targets.image.height()],
                curr_vp,
            )
        } else {
            &targets.resolved
        };
        self.post.apply(
            &self.device,
            &self.queue,
            &mut encoder,
            hdr_for_post,
            &targets.attachments.depth,
            &targets.color,
            [targets.image.width(), targets.image.height()],
            samples > 1,
            post_params,
        );
        if mode == Capture::Full {
            targets.capture(&self.device, &mut encoder);
        }
        // Render into the acquired swapchain image on the same queue and in
        // this encoder. The native source image is never COPY_SRC/MAP_READ.
        if let Some(present) = present {
            present(&self.device, &mut encoder, &targets.color);
        }
        let submission = self.queue.submit([encoder.finish()]);
        check(&self.fault)?;
        self.pending
            .push_back(submission.ok_or("GPU submission failed")?);
        if refresh_shadow {
            self.shadow_key = Some(frame.sun);
            self.shadow_has_blockers = use_soft;
        }
        self.last_shadow_angle = if use_soft { self.shadow_angle } else { 0.0 };
        Ok(())
    }

    /// Consume top-to-bottom sRGB RGBA8 directly from the padded readback.
    /// Consume synchronously; do not poll or submit GPU work inside `read`.
    pub(crate) fn with_rgba<T>(
        &mut self,
        camera: &Camera,
        light: &Light,
        width: u32,
        height: u32,
        read: impl FnOnce(&[u8], usize) -> T,
    ) -> Result<T> {
        self.submit(camera, light, width, height, true, None)?;
        let targets = self.targets.as_ref().unwrap();
        let pitch = targets.pitch as usize;
        let buffer = targets.readback.as_ref().unwrap().clone();
        let bytes = buffer.size();
        self.with_readback_range(buffer, bytes, |mapped| read(mapped, pitch))
    }

    fn with_readback_range<T>(
        &mut self,
        buffer: wgpu::Buffer,
        bytes: u64,
        read: impl FnOnce(&[u8]) -> T,
    ) -> Result<T> {
        let (tx, rx) = mpsc::sync_channel(1);
        buffer.map_async(wgpu::MapMode::Read, 0..bytes, move |result| {
            let _ = tx.send(result);
        });
        let mapping = ReadbackMapping(buffer);
        self.wait()?;
        rx.recv_timeout(TIMEOUT)
            .map_err(|e| format!("wgpu capture callback: {e}"))?
            .map_err(|e| format!("wgpu capture mapping: {e}"))?;
        let result = {
            let data = mapping
                .0
                .get_mapped_range(0..bytes)
                .map_err(|e| format!("wgpu capture read: {e}"))?;
            read(&data)
        }; // Drop the mapped view before the guard unmaps the buffer.
        Ok(result)
    }

    /// Owned tightly packed snapshot for diagnostics that compare frames.
    #[cfg(test)]
    pub fn render(
        &mut self,
        camera: &Camera,
        light: &Light,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>> {
        self.with_rgba(camera, light, width, height, |data, pitch| {
            let row_bytes = width as usize * 4;
            let mut pixels = Vec::with_capacity(row_bytes * height as usize);
            for row in data.chunks_exact(pitch) {
                pixels.extend_from_slice(&row[..row_bytes]);
            }
            pixels
        })
    }
}

struct ReadbackMapping(wgpu::Buffer);

impl Drop for ReadbackMapping {
    fn drop(&mut self) {
        self.0.unmap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a native wgpu adapter; Mesa llvmpipe is sufficient"]
    fn gpu_live_opaque_png_replacement_retains_the_previous_frame_on_rejection() -> Result<()> {
        use crate::{
            scene::{Material, Mesh, Vertex},
            texture::{make_test_image, Paint},
        };
        use glam::Vec2;
        let color = |rgb: [u8; 3]| {
            make_test_image(
                2,
                1,
                4,
                &[rgb[0], rgb[1], rgb[2], 0, rgb[0], rgb[1], rgb[2], 255],
            )
        };
        let mesh = Mesh {
            vertices: [[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]]
                .map(|[x, y]| Vertex {
                    position: Vec3::new(x, y, 0.),
                    normal: Vec3::Z,
                })
                .into(),
            indices: vec![0, 1, 2, 0, 2, 3],
            uv: vec![Vec2::Y, Vec2::ONE, Vec2::X, Vec2::ZERO],
            material: Material {
                base_color: Vec3::ONE,
                roughness: 0.7,
                metallic: 0.,
            },
            double_sided: false,
            vertex_rgb: None,
            normal_paint: None,
            metallic_roughness: None,
            paint: Some(Paint {
                filter: crate::texture::BaseColorFilter::Nearest,
                image: color([244, 10, 20]),
                alpha_factor: 0.0,
                alpha_cutoff: None,
            }),
        };
        let mut world = Generated {
            meshes: vec![mesh],
            camera: Camera {
                eye: Vec3::new(0., 0., 3.),
                target: Vec3::ZERO,
                fov_y_deg: 45.,
            },
            light: Light {
                direction: Vec3::Z,
                color: Vec3::ONE,
                intensity: 2.,
            },
        };
        let mut gpu = GpuRenderer::new()?;
        gpu.set_shadow_angle_degrees(0.0)?;
        gpu.upload(&world)?;
        let frame = |gpu: &mut GpuRenderer| gpu.render(&world.camera, &world.light, 64, 64);
        let red = frame(&mut gpu)?;
        let rgba = |f: &[u8]| -> [u8; 4] {
            let i = 4 * (32 * 64 + 21);
            f[i..i + 4].try_into().unwrap()
        };
        assert!(
            rgba(&red)[0] > rgba(&red)[2] + 40,
            "expected opaque red: {:?}",
            rgba(&red)
        );
        let retained = gpu.allocated_bytes();
        let mut invalid = world.clone();
        invalid.meshes[0].uv[0] = Vec2::new(129., 0.);
        assert!(gpu.upload(&invalid).is_err());
        assert_eq!(frame(&mut gpu)?, red);
        invalid.meshes[0].uv[0] = Vec2::Y;
        invalid.meshes[0].paint.as_mut().unwrap().alpha_cutoff = Some(-0.5);
        assert!(gpu.upload(&invalid).is_err());
        assert_eq!(frame(&mut gpu)?, red);
        world.meshes[0].paint.as_mut().unwrap().image = color([10, 20, 244]);
        gpu.upload(&world)?;
        let blue = frame(&mut gpu)?;
        assert!(
            rgba(&blue)[2] > rgba(&blue)[0] + 40,
            "expected opaque blue: {:?}",
            rgba(&blue)
        );
        assert_eq!(gpu.allocated_bytes(), retained);
        world.meshes[0].paint = None;
        gpu.upload(&world)?;
        let plain = frame(&mut gpu)?;
        assert_ne!(blue, plain);
        assert_eq!(retained - gpu.allocated_bytes(), 4 * 8 + 2 * 4);
        Ok(())
    }

    #[test]
    fn batch_size_and_index_threshold_are_bounded() {
        assert_eq!(size_of::<PackedVertex>(), 28);
        assert_eq!(Layout::new(3, 3).unwrap().bytes, 3 * 28 + 8);
        assert_eq!(
            Layout::new(65536, 3).unwrap().index_format,
            wgpu::IndexFormat::Uint16
        );
        assert_eq!(
            Layout::new(65537, 3).unwrap().index_format,
            wgpu::IndexFormat::Uint32
        );
        assert!(Layout::new(u64::MAX, 3).is_err());
        assert!(Layout::new(3, u64::MAX).is_err());
        assert!(Layout::new(5_000_000, 3).is_err());
        assert!(Layout::new(crate::scene::MAX_VERTICES as u64 + 1, 3).is_err());
        assert!(Layout::new(3, 3 * crate::scene::MAX_TRIANGLES as u64 + 3).is_err());
    }

    #[test]
    fn legal_near_vertical_views_keep_the_same_screen_right() {
        for z in [0.045, 0.044] {
            let forward = -Vec3::new(0.0, 10.0, z).normalize();
            assert!(forward.cross(up_for(forward)).x > 0.0);
        }
        assert_ne!(up_for(Vec3::Y), Vec3::Y);
    }

    #[test]
    fn shadow_angle_rejects_nonfinite_and_out_of_range_values() {
        assert_eq!(validate_shadow_angle(0.0), Ok(0.0));
        assert_eq!(validate_shadow_angle(5.0), Ok(5.0));
        for angle in [-0.001, 5.001, f32::NAN, f32::INFINITY] {
            assert!(validate_shadow_angle(angle).is_err());
        }
    }

    #[test]
    fn frame_rejects_degenerate_input_and_reverses_depth() {
        let s = crate::scene::Scene::demo();
        let mut camera = Camera {
            eye: Vec3::ZERO,
            target: -Vec3::Z,
            fov_y_deg: 60.0,
        };
        let frame = Frame::new(&camera, &s.light, 1.5, None).unwrap();
        let projection = Mat4::from_cols_array_2d(&frame.camera_clip);
        assert!((projection.project_point3(-Vec3::Z * 0.02).z - 1.0).abs() < 1e-5);
        assert!(projection.project_point3(-Vec3::Z * 1000.0).z < 0.001);
        let bad_sun = Light {
            direction: Vec3::ZERO,
            ..s.light
        };
        assert!(Frame::new(&camera, &bad_sun, 1.0, None).is_err());
        camera.target = camera.eye;
        assert!(Frame::new(&camera, &s.light, 1.0, None).is_err());
    }

    #[test]
    fn capture_antialiasing_is_optional_and_respects_extra_memory_budget() {
        assert_eq!(sample_count(true, true, 1280, 720), 4);
        assert_eq!(sample_count(true, true, 1920, 1080), 1);
        assert_eq!(sample_count(false, true, 1280, 720), 1);
        assert_eq!(sample_count(true, false, 1280, 720), 1);
    }

    #[test]
    fn both_packed_index_formats_are_rebased_and_padded() {
        use crate::scene::{Material, Mesh, Vertex};
        let s = crate::scene::Scene::demo();
        let center = Vec3::splat(4096.0);
        let point = Vertex {
            position: center + Vec3::X * 0.125,
            normal: Vec3::Y,
        };
        let material = Material {
            base_color: Vec3::new(0.5, 0.0, 1.0),
            roughness: 0.5,
            metallic: 0.5,
        };
        for n in [3, 65_538] {
            let fixture = Generated {
                camera: s.camera,
                light: s.light,
                meshes: vec![
                    Mesh {
                        double_sided: false,
                        vertex_rgb: None,
                        normal_paint: None,
                        metallic_roughness: None,
                        paint: None,
                        uv: Vec::new(),
                        vertices: vec![point; n - 3],
                        indices: vec![],
                        material,
                    },
                    Mesh {
                        double_sided: false,
                        vertex_rgb: None,
                        normal_paint: None,
                        metallic_roughness: None,
                        paint: None,
                        uv: Vec::new(),
                        vertices: vec![point; 3],
                        indices: vec![2, 0, 1],
                        material,
                    },
                ],
            };
            let layout = Layout::new(n as u64, 3).unwrap();
            let mut bytes = vec![0xaa; layout.bytes as usize];
            pack_geometry(
                &fixture,
                &layout,
                None,
                center,
                wgpu::WriteOnly::from_mut(&mut bytes[..]),
            );
            let (vertices, indices) = bytes.split_at(layout.vertex_bytes as usize);
            let expected = PackedVertex {
                position: [0.125, 0.0, 0.0],
                normal_rough: [0, 32767, 0, 16384],
                albedo_metal: [32768, 0, 65535, 32768],
            };
            assert_eq!(&vertices[..size_of::<PackedVertex>()], bytes_of(&expected));
            assert_eq!(
                &vertices[vertices.len() - size_of::<PackedVertex>()..],
                bytes_of(&expected)
            );
            if n == 3 {
                assert_eq!(indices, bytemuck::cast_slice::<u16, u8>(&[2, 0, 1, 0]));
            } else {
                assert_eq!(
                    indices,
                    bytemuck::cast_slice::<u32, u8>(&[n as u32 - 1, n as u32 - 3, n as u32 - 2])
                );
            }
        }
    }

    #[test]
    #[ignore = "requires a native wgpu adapter; Mesa llvmpipe is sufficient"]
    fn gpu_live_small_plane_at_4096m_matches_plane_at_origin() -> Result<()> {
        use crate::scene::{Material, Mesh, Vertex};

        let mut world = Generated {
            camera: Camera {
                eye: Vec3::new(0.0, 0.125, 0.25),
                target: Vec3::ZERO,
                fov_y_deg: 25.0,
            },
            light: Light {
                direction: Vec3::new(-0.52, 0.82, 0.62),
                color: Vec3::ONE,
                intensity: 4.0,
            },
            meshes: vec![Mesh {
                double_sided: false,
                vertex_rgb: None,
                normal_paint: None,
                metallic_roughness: None,
                paint: None,
                uv: Vec::new(),
                vertices: [
                    [-0.0625, 0.0, -0.0625],
                    [-0.0625, 0.0, 0.0625],
                    [0.0625, 0.0, 0.0625],
                    [0.0625, 0.0, -0.0625],
                ]
                .into_iter()
                .map(|p| Vertex {
                    position: p.into(),
                    normal: Vec3::Y,
                })
                .collect(),
                indices: vec![0, 1, 2, 0, 2, 3],
                material: Material {
                    base_color: Vec3::splat(0.7),
                    roughness: 1.0,
                    metallic: 0.0,
                },
            }],
        };
        let mut gpu = GpuRenderer::new()?;
        gpu.upload(&world)?;
        let origin = gpu.render(&world.camera, &world.light, 256, 256)?;

        let offset = Vec3::splat(4096.0);
        world.camera.eye += offset;
        world.camera.target += offset;
        for v in &mut world.meshes[0].vertices {
            v.position += offset;
        }
        gpu.upload(&world)?;
        let translated = gpu.render(&world.camera, &world.light, 256, 256)?;
        assert!(origin == translated, "translated render changed");
        Ok(())
    }

    #[test]
    #[ignore = "requires a native wgpu adapter; Mesa llvmpipe is sufficient"]
    fn gpu_live_shadow_and_capture() -> Result<()> {
        use crate::scene::{Material, Mesh, Vertex};
        let mut renderer = GpuRenderer::new()?;
        renderer.set_shadow_angle_degrees(0.0)?;
        let camera = Camera {
            eye: Vec3::ZERO,
            target: -Vec3::Z,
            fov_y_deg: 90.0,
        };
        let mut light = Light {
            direction: Vec3::new(1.5, 0., 1.),
            color: Vec3::ONE,
            intensity: 4.0,
        };
        let face = |center: Vec3, radius: f32| Mesh {
            double_sided: false,
            vertex_rgb: None,
            normal_paint: None,
            metallic_roughness: None,
            paint: None,
            uv: Vec::new(),
            vertices: [Vec3::new(-1., -1., 0.), Vec3::new(1., -1., 0.), Vec3::Y]
                .into_iter()
                .map(|v| Vertex {
                    position: center + v * radius,
                    normal: Vec3::Z,
                })
                .collect(),
            indices: vec![0, 1, 2],
            material: Material {
                base_color: Vec3::ONE,
                roughness: 0.8,
                metallic: 0.0,
            },
        };
        let mut world = Generated {
            camera,
            light,
            meshes: vec![face(-Vec3::Z * 4., 3.5)],
        };
        renderer.upload(&world)?;
        renderer.draw(&camera, &light, 65, 65)?;
        let before = renderer.allocated_bytes();
        let lit = renderer.render(&camera, &light, 65, 65)?;
        assert_eq!(lit.len(), 65 * 65 * 4);
        let extra = if renderer.sample_count() > 1 {
            65 * 65 * AA_EXTRA_BPP
        } else {
            0
        };
        assert_eq!(renderer.allocated_bytes() - before, 512 * 65 + extra);
        assert!(lit.iter().skip(3).step_by(4).all(|&a| a == 255));
        if renderer.msaa_supported {
            assert_eq!(renderer.sample_count(), 4);
            renderer.msaa_supported = false;
            let aliased = renderer.render(&camera, &light, 65, 65)?;
            assert!(
                lit != aliased,
                "multisample resolve must modify silhouettes"
            );
            assert_eq!(renderer.sample_count(), 1);
            assert_eq!(renderer.allocated_bytes(), before + 512 * 65);
            renderer.msaa_supported = true;
        }

        // The second mesh lies outside the camera but occludes the center
        // from the sun. This also tests rebasing indices in a single batch.
        world.meshes.push(face(Vec3::new(3., 0., -2.), 0.45));
        renderer.upload(&world)?;
        let shaded = renderer.render(&camera, &light, 65, 65)?;
        let middle = 4 * (65 * 32 + 32);
        assert!(lit[middle].saturating_sub(shaded[middle]) > 20);
        let retained = renderer.allocated_bytes();
        for _ in 0..6 {
            renderer.draw(&camera, &light, 65, 65)?;
            assert!(renderer.pending.len() <= MAX_IN_FLIGHT);
        }
        assert_eq!(renderer.sample_count(), 1);
        assert_eq!(renderer.render(&camera, &light, 65, 65)?, shaded);
        assert_eq!(renderer.allocated_bytes(), retained);

        world.meshes[0].indices[0] = 99;
        assert!(renderer.upload(&world).is_err());
        assert!(renderer.draw(&camera, &light, u32::MAX, 1).is_err());
        assert_eq!(renderer.render(&camera, &light, 65, 65)?, shaded);
        light.direction = Vec3::Z;
        let moved = renderer.render(&camera, &light, 65, 65)?;
        assert!(moved[middle].saturating_sub(shaded[middle]) > 20);

        // Stable-size animations can pack while an earlier frame is still
        // queued. Several alternating poses must resolve to the last pose,
        // with no growth of the outstanding transfer/render queue.
        world.meshes[0].indices[0] = 0;
        let mut recolor = world.clone();
        recolor.meshes[0].material.base_color = Vec3::X;
        renderer.draw(&camera, &light, 65, 65)?; // Restore single-sample attachments first.
        renderer.wait()?;
        renderer.upload(&world)?;
        renderer.draw(&camera, &light, 65, 65)?;
        renderer.upload(&recolor)?;
        assert_eq!(renderer.pending.len(), MAX_IN_FLIGHT);
        for i in 0..8 {
            renderer.draw(&camera, &light, 65, 65)?;
            renderer.upload(if i % 2 == 0 { &world } else { &recolor })?;
            assert!(renderer.pending.len() <= MAX_IN_FLIGHT);
        }
        let queued = renderer.render(&camera, &light, 65, 65)?;
        assert_ne!(queued, moved);
        renderer.upload(&recolor)?;
        renderer.wait()?;
        assert_eq!(renderer.render(&camera, &light, 65, 65)?, queued);
        Ok(())
    }

    #[test]
    #[ignore = "requires a native wgpu adapter; Mesa llvmpipe is sufficient"]
    fn gpu_live_distant_blockers_have_a_wider_penumbra() -> Result<()> {
        use crate::scene::{Material, Mesh, Vertex};
        let camera = Camera {
            eye: Vec3::ZERO,
            target: -Vec3::Z,
            fov_y_deg: 36.0,
        };
        let light = Light {
            direction: Vec3::new(1.5, 0.0, 1.0),
            color: Vec3::ONE,
            intensity: 5.0,
        };
        let rect = |center: Vec3, radius: Vec3| Mesh {
            double_sided: false,
            vertex_rgb: None,
            normal_paint: None,
            metallic_roughness: None,
            paint: None,
            uv: Vec::new(),
            vertices: [[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]]
                .map(|p| Vertex {
                    position: center + Vec3::from(p) * radius,
                    normal: Vec3::Z,
                })
                .to_vec(),
            indices: vec![0, 1, 2, 0, 2, 3],
            material: Material {
                base_color: Vec3::splat(0.65),
                roughness: 1.0,
                metallic: 0.0,
            },
        };
        let mut world = Generated {
            camera,
            light,
            meshes: vec![rect(Vec3::new(0., 0., -5.), Vec3::splat(2.0))],
        };
        let mut gpu = GpuRenderer::new()?;
        if !gpu.soft_supported {
            eprintln!("adapter does not support a renderable blocker depth mirror");
            return Ok(());
        }
        const SIDE: u32 = 513;
        let brightness =
            |pixels: &[u8], x: usize| pixels[4 * (usize::try_from(SIDE).unwrap() * 256 + x)];
        let band = |pixels: &[u8], dark: u8, light: u8| -> usize {
            let span = light.saturating_sub(dark) as u16;
            (280..350)
                .filter(|&x| {
                    let value = brightness(pixels, x).saturating_sub(dark) as u16;
                    value * 6 > span && value * 6 < 5 * span
                })
                .count()
        };
        gpu.set_shadow_angle_degrees(5.0)?;
        gpu.upload(&world)?;
        let unoccluded = gpu.render(&camera, &light, SIDE, SIDE)?;
        let light_value = brightness(&unoccluded, 320);
        let mut widths = Vec::new();
        for height in [0.75, 3.0] {
            let blocker = rect(
                Vec3::new(1.5 * height, 0., -5. + height),
                Vec3::new(0.45, 0.7, 1.0),
            );
            world.meshes.truncate(1);
            world.meshes.push(blocker);
            gpu.upload(&world)?;
            let image = gpu.render(&camera, &light, SIDE, SIDE)?;
            assert_eq!(gpu.shadow_angle_degrees(), 5.0);
            let dark = brightness(&image, 256);
            assert!(dark < light_value.saturating_sub(20));
            widths.push(band(&image, dark, light_value));
            assert!(gpu.shadow_has_blockers);
        }
        assert!(
            widths[1] >= widths[0] + 3,
            "near/far transition widths: {widths:?}"
        );
        let with_blocker_map = gpu.allocated_bytes();
        gpu.set_shadow_angle_degrees(0.0)?;
        let sharp = gpu.render(&camera, &light, SIDE, SIDE)?;
        assert_eq!(gpu.shadow_angle_degrees(), 0.0);
        assert_eq!(gpu.allocated_bytes(), with_blocker_map);
        let dark = brightness(&sharp, 256);
        assert!(band(&sharp, dark, light_value) < widths[1]);
        Ok(())
    }
}
