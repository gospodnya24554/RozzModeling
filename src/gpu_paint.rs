//! Bounded resident base-color assets for the native GPU. The project remains
//! the owner of encoded PNGs; upload borrows the checked decoded bytes.
use crate::{
    scene::{Generated, Mesh},
    texture::{self, BaseColorFilter, Image, Pixels},
};
use std::{mem::size_of, ops::Range};
use wgpu::{BufferUsages as Buf, TextureUsages as Tex};

pub(super) const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
pub(super) const NORMAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const UV_LIMIT: f32 = 128.0;
const COLOR_ROLE: u8 = 1;
const NORMAL_ROLE: u8 = 2;
const MASK_ROLE: u8 = 4;
const MR_ROLE: u8 = 8;
const LINEAR_COLOR_ROLE: u8 = 16;
// Nearest and linear have different samplers but share one sRGB upload.
const COLOR_ROLES: u8 = COLOR_ROLE | LINEAR_COLOR_ROLE;
const RAW_ROLES: u8 = NORMAL_ROLE | MR_ROLE;
pub(super) const MR_CAPABILITY: &str =
    "this adapter cannot sample a raw linear RGBA8 metallic-roughness map";
const MR_UV: &str = "GPU metallic-roughness maps require finite UV0 per vertex in [-128,128]; use the CPU backend for larger repeats";
const MR_FACTORS: &str =
    "GPU metallic-roughness map requires valid triangle indices and finite [0,1] factors";
pub(super) const CAPABILITY: &str = "this adapter cannot sample a native sRGB RGBA8 PNG";
pub(super) const NORMAL_CAPABILITY: &str =
    "this adapter cannot sample a raw linear RGBA8 normal map";
const UV: &str =
    "GPU PNG requires finite UV0 per vertex in [-128,128]; use the CPU backend for larger repeats";
const NORMAL_UV: &str = "GPU normal maps require finite UV0 per vertex in [-128,128]; use the CPU backend for larger repeats";
const ROLE_BUDGET: &str =
    "GPU PNG color and raw-data roles exceed the combined 32M texel texture budget";

fn transfer_copies(role: u8) -> usize {
    usize::from(role & COLOR_ROLES != 0) + usize::from(role & RAW_ROLES != 0)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Role {
    image: Option<usize>,
    filter: BaseColorFilter,
    threshold: Option<u16>,
    normal: Option<usize>,
    mr: Option<usize>,
}

impl Role {
    fn mr_class(self) -> usize {
        usize::from(self.normal.is_some()) + 2 * usize::from(self.threshold.is_some())
    }
}
struct Run {
    indices: Range<u32>,
    role: Role,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VertexInputs {
    Tangent,
    Uv,
    Plain,
}

impl VertexInputs {
    fn of(mesh: &Mesh) -> Self {
        if mesh.normal_paint.is_some() {
            Self::Tangent
        } else if mesh.paint.is_some() || mesh.metallic_roughness.is_some() {
            Self::Uv
        } else {
            Self::Plain
        }
    }
}

pub(super) struct VertexOrder {
    /// Tangent-bearing meshes are first, then the rest of UV0, then plain meshes.
    /// Each class is stable. Absolute indices retain the source mesh draw order.
    pub(super) ordered: Vec<usize>,
    pub(super) bases: Vec<u32>,
    tangent_count: usize,
}

impl VertexOrder {
    fn new(scene: &Generated, uv_vertices: usize, tangent_count: usize) -> Result<Self, String> {
        let mut ordered = Vec::with_capacity(scene.meshes.len());
        for kind in [VertexInputs::Tangent, VertexInputs::Uv, VertexInputs::Plain] {
            ordered.extend(
                scene
                    .meshes
                    .iter()
                    .enumerate()
                    .filter_map(|(i, m)| (VertexInputs::of(m) == kind).then_some(i)),
            );
        }
        let order = Self::from_order(scene, ordered, tangent_count);
        for (mesh, &base) in scene.meshes.iter().zip(&order.bases) {
            // Batch::upload checks each local index against its mesh length.
            // These ranges ensure its rebased fetch fits the bound streams.
            let begin = base as usize;
            let end = begin + mesh.vertices.len();
            let valid = match VertexInputs::of(mesh) {
                VertexInputs::Tangent => end <= tangent_count,
                VertexInputs::Uv => begin >= tangent_count && end <= uv_vertices,
                VertexInputs::Plain => begin >= uv_vertices,
            };
            if !valid {
                return Err("GPU vertex fetch would exceed its resident attribute prefix".into());
            }
        }
        Ok(order)
    }

    fn from_order(scene: &Generated, ordered: Vec<usize>, tangent_count: usize) -> Self {
        let mut bases = vec![0; ordered.len()];
        let mut vertex = 0;
        for &i in &ordered {
            bases[i] = vertex;
            vertex += scene.meshes[i].vertices.len() as u32;
        }
        Self {
            ordered,
            bases,
            tangent_count,
        }
    }

    pub(super) fn at(order: Option<&Self>, i: usize) -> usize {
        order.map_or(i, |o| o.ordered[i])
    }
}

struct Asset<'a> {
    pixels: &'a Pixels,
    role: u8,
}

pub(super) struct Plan<'a> {
    images: Vec<Asset<'a>>,
    runs: Vec<Run>,
    uv_bytes: u64,
    uv_meshes: usize,
    #[cfg(test)]
    r63_long_uv: bool,
    masked: bool,
    order: Option<VertexOrder>,
    mr_variants: [bool; 4],
}

impl<'a> Plan<'a> {
    pub(super) fn masked(&self) -> bool {
        self.masked
    }
    pub(super) fn order(&self) -> Option<&VertexOrder> {
        self.order.as_ref()
    }
    #[cfg(test)]
    pub(super) fn r63_full_uv_reference(&mut self, scene: &Generated) {
        // Exact historical mixed layout: only normal maps cause reordering;
        // every plain vertex physically gets two zero floats in the old GPU stream.
        let tangent_count = self.order.as_ref().map_or(0, |o| o.tangent_count);
        self.order = (tangent_count != 0).then(|| {
            let mut ordered = Vec::with_capacity(scene.meshes.len());
            for normal in [true, false] {
                ordered.extend(
                    scene
                        .meshes
                        .iter()
                        .enumerate()
                        .filter_map(|(i, m)| (m.normal_paint.is_some() == normal).then_some(i)),
                );
            }
            VertexOrder::from_order(scene, ordered, tangent_count)
        });
        self.uv_bytes = scene
            .meshes
            .iter()
            .map(|m| m.vertices.len() as u64)
            .sum::<u64>()
            * 8;
        self.r63_long_uv = true;
    }
    pub(super) fn metallic_variant(&self, class: usize) -> bool {
        self.mr_variants[class]
    }
    pub(super) fn mask_camera(&self) -> bool {
        self.runs
            .iter()
            .any(|r| r.role.threshold.is_some() && r.role.normal.is_none() && r.role.mr.is_none())
    }
    pub(super) fn normal_variant(&self, masked: bool) -> bool {
        self.runs.iter().any(|r| {
            r.role.normal.is_some() && r.role.mr.is_none() && r.role.threshold.is_some() == masked
        })
    }

    pub(super) fn new(scene: &'a Generated) -> Result<Option<Self>, String> {
        if !scene.textured() {
            return Ok(None);
        }
        // Charge the complete unique input and both output texture roles
        // before starting any decoder, including callers who construct a raw Generated.
        let mut images: Vec<(&Image, u8)> = Vec::new();
        let mut input = texture::Budget::default();
        let mut assign = |image: &'a Image, role: u8| -> Result<usize, String> {
            if let Some(i) = images.iter().position(|&(other, _)| other == image) {
                images[i].1 |= role;
                return Ok(i);
            }
            input.charge_image(image).map_err(|e| e.1)?;
            images.push((image, role));
            Ok(images.len() - 1)
        };
        let mut runs: Vec<Run> = Vec::new();
        let mut index = 0u32;
        let mut masked = false;
        let mut tangent_count = 0;
        let mut uv_meshes = 0;
        let mut uv_vertices = 0;
        let mut mr_variants = [false; 4];
        for m in &scene.meshes {
            let normal = &m.normal_paint;
            let mr = &m.metallic_roughness;
            if m.paint.as_ref().is_some_and(|p| {
                !p.filter.is_nearest()
                    && (m.double_sided
                        || p.alpha_cutoff.is_some()
                        || normal.is_some()
                        || mr.is_some())
            }) {
                return Err(texture::LINEAR_PROFILE.1.into());
            }
            let has_uv = VertexInputs::of(m) != VertexInputs::Plain;
            if has_uv
                && (m.uv.is_empty()
                    || m.indices.is_empty()
                    || m.uv.len() != m.vertices.len()
                    || m.uv
                        .iter()
                        .any(|u| !u.is_finite() || u.abs().max_element() > UV_LIMIT))
            {
                return Err(if mr.is_some() {
                    MR_UV
                } else if normal.is_some() {
                    NORMAL_UV
                } else {
                    UV
                }
                .into());
            }
            if has_uv {
                uv_meshes += 1;
                uv_vertices += m.vertices.len();
            }
            let mut role = Role {
                image: None,
                filter: BaseColorFilter::Nearest,
                threshold: None,
                normal: None,
                mr: None,
            };
            if let Some(p) = &m.paint {
                if !texture::valid_alpha(p.alpha_factor, p.alpha_cutoff) {
                    return Err(texture::INVALID.1.into());
                }
                role.filter = p.filter;
                role.threshold = p.mask().map(texture::Mask::first_visible_byte);
                masked |= role.threshold.is_some();
                let kind = match role.filter {
                    BaseColorFilter::Nearest => COLOR_ROLE,
                    BaseColorFilter::Linear => LINEAR_COLOR_ROLE,
                };
                let mask = if role.threshold.is_some() {
                    MASK_ROLE
                } else {
                    0
                };
                role.image = Some(assign(&p.image, kind | mask)?);
            }
            if let Some(n) = normal {
                tangent_count += n.tangents.len();
                if tangent_count > texture::MAX_TANGENT_VERTICES {
                    return Err(texture::NORMAL_COUNT.1.into());
                }
                texture::validate_normal_frames(m.vertices.len(), &m.indices, &n.tangents, |i| {
                    m.vertices[i].normal
                })
                .map_err(|e| e.1)?;
                role.normal = Some(assign(&n.image, NORMAL_ROLE)?);
            }
            if let Some(image) = mr {
                if !(0.0..=1.0).contains(&m.material.roughness)
                    || !(0.0..=1.0).contains(&m.material.metallic)
                    || !m.indices.len().is_multiple_of(3)
                    || m.indices.iter().any(|&i| i as usize >= m.vertices.len())
                {
                    return Err(MR_FACTORS.into());
                }
                role.mr = Some(assign(image, MR_ROLE)?);
                mr_variants[role.mr_class()] = true;
            }
            let end = index + m.indices.len() as u32;
            if end != index {
                if let Some(last) = runs.last_mut().filter(|last| last.role == role) {
                    last.indices.end = end;
                } else {
                    runs.push(Run {
                        indices: index..end,
                        role,
                    });
                }
            }
            index = end;
        }
        let mut role_texels = 0;
        for &(image, kind) in &images {
            role_texels += image.gpu_texels().map_err(|e| e.1)? * transfer_copies(kind);
            if role_texels > input.max_role_texels() {
                return Err(ROLE_BUDGET.into());
            }
        }
        let images = images
            .into_iter()
            .map(|(image, role)| {
                if role & COLOR_ROLES != 0 {
                    image
                        .validate_role(role & MASK_ROLE != 0)
                        .map_err(|e| e.1)?;
                }
                if role & NORMAL_ROLE != 0 {
                    image.validate_normal_role().map_err(|e| e.1)?;
                }
                Ok(Asset {
                    pixels: image.pixels().map_err(|e| e.1)?,
                    role,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let order = (tangent_count != 0 || uv_meshes != scene.meshes.len())
            .then(|| VertexOrder::new(scene, uv_vertices, tangent_count))
            .transpose()?;
        Ok(Some(Self {
            images,
            runs,
            masked,
            order,
            mr_variants,
            uv_bytes: uv_vertices as u64 * size_of::<[f32; 2]>() as u64,
            uv_meshes,
            #[cfg(test)]
            r63_long_uv: false,
        }))
    }
}

pub(super) struct Bindings {
    pub(super) layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
}

impl Bindings {
    fn layout_for(device: &wgpu::Device, normal: bool, mr: bool) -> wgpu::BindGroupLayout {
        let sampled = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let mut entries = vec![
            sampled(0),
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                // Filtering accepts Nearest (for binary masks / legacy 1-mip)
                // and Linear + trilinear mipmap + anisotropic repeat samplers.
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ];
        if normal {
            entries.push(sampled(2));
        }
        if mr {
            entries.push(sampled(3));
        }
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(if mr {
                "sRGB color and raw metallic-roughness PNG material"
            } else if normal {
                "sRGB color and raw normal PNG material"
            } else {
                "PNG color material"
            }),
            entries: &entries,
        })
    }

    pub(super) fn normal_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
        Self::layout_for(device, true, false)
    }

    pub(super) fn metallic_layout(device: &wgpu::Device, normal: bool) -> wgpu::BindGroupLayout {
        Self::layout_for(device, normal, true)
    }

    fn bind(
        &self,
        device: &wgpu::Device,
        color: &wgpu::TextureView,
        normal: Option<(&wgpu::TextureView, &wgpu::BindGroupLayout)>,
    ) -> wgpu::BindGroup {
        self.bind_with_sampler(device, color, normal, &self.sampler)
    }

    fn bind_with_sampler(
        &self,
        device: &wgpu::Device,
        color: &wgpu::TextureView,
        normal: Option<(&wgpu::TextureView, &wgpu::BindGroupLayout)>,
        sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        let mut entries = vec![
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(color),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ];
        let layout = if let Some((view, layout)) = normal {
            entries.push(wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(view),
            });
            layout
        } else {
            &self.layout
        };
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("resident PNG material"),
            layout,
            entries: &entries,
        })
    }

    fn bind_metallic(
        &self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        base: &wgpu::TextureView,
        normal: Option<&wgpu::TextureView>,
        data: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        let sampled = |binding, view| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        };
        let mut entries = vec![
            sampled(0, base),
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ];
        if let Some(view) = normal {
            entries.push(sampled(2, view));
        }
        entries.push(sampled(3, data));
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("resident metallic-roughness PNG material"),
            layout,
            entries: &entries,
        })
    }

    fn pbr_anisotropic_sampler(device: &wgpu::Device) -> wgpu::Sampler {
        device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("PBR trilinear anisotropic 16x repeat"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            lod_min_clamp: 0.0,
            lod_max_clamp: 32.0,
            anisotropy_clamp: 16,
            ..Default::default()
        })
    }

    fn repeat_sampler(device: &wgpu::Device, filter: BaseColorFilter) -> wgpu::Sampler {
        let (mode, label) = match filter {
            BaseColorFilter::Nearest => (wgpu::FilterMode::Nearest, "base color nearest repeat"),
            BaseColorFilter::Linear => (wgpu::FilterMode::Linear, "base color linear repeat"),
        };
        device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some(label),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: mode,
            min_filter: mode,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            lod_min_clamp: 0.0,
            lod_max_clamp: 0.0,
            ..Default::default()
        })
    }

    pub(super) fn new(device: &wgpu::Device) -> Self {
        let sampler = Self::repeat_sampler(device, BaseColorFilter::Nearest);
        let layout = Self::layout_for(device, false, false);
        Self { layout, sampler }
    }
}

/// An optional uniform binding shared by camera and both light-space
/// pipelines. Only binary-mask scenes allocate the tiny per-threshold buffer.
pub(super) struct MaskLayout {
    pub(super) layout: wgpu::BindGroupLayout,
    stride: u32,
}

impl MaskLayout {
    const SLOTS: usize = 257;
    const ENTRY_BYTES: u64 = 16;

    pub(super) fn new(device: &wgpu::Device) -> Result<Self, String> {
        let stride = device
            .limits()
            .min_uniform_buffer_offset_alignment
            .max(Self::ENTRY_BYTES as u32);
        if u64::from(stride) * Self::SLOTS as u64 > 128 * 1024 {
            return Err("adapter mask uniform alignment exceeds the GPU budget".into());
        }
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("binary alpha byte cutoff"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(Self::ENTRY_BYTES),
                },
                count: None,
            }],
        });
        Ok(Self { layout, stride })
    }

    fn upload(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Thresholds {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("GPU mask thresholds 0 through 256"),
            size: u64::from(self.stride) * Self::SLOTS as u64,
            usage: Buf::UNIFORM | Buf::COPY_DST,
            mapped_at_creation: false,
        });
        let stride = self.stride as usize / size_of::<u32>();
        let mut data = vec![0_u32; stride * Self::SLOTS];
        for (cutoff, slot) in data.chunks_exact_mut(stride).enumerate() {
            slot[0] = cutoff as u32;
        }
        queue.write_buffer(&buffer, 0, bytemuck::cast_slice(&data));
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("resident GPU mask cutoffs"),
            layout: &self.layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &buffer,
                    offset: 0,
                    size: wgpu::BufferSize::new(Self::ENTRY_BYTES),
                }),
            }],
        });
        Thresholds {
            buffer,
            bindings,
            stride: self.stride,
        }
    }
}

struct Thresholds {
    buffer: wgpu::Buffer,
    bindings: wgpu::BindGroup,
    stride: u32,
}

impl Thresholds {
    fn set(&self, pass: &mut wgpu::RenderPass<'_>, threshold: u16) {
        pass.set_bind_group(2, &self.bindings, &[u32::from(threshold) * self.stride]);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MipKind {
    None,
    SrgbColor,
    TangentNormal,
    LinearData,
}

fn srgb_to_linear_u8(v: u8) -> f32 {
    static LUT: std::sync::LazyLock<[f32; 256]> = std::sync::LazyLock::new(|| {
        std::array::from_fn(|i| {
            let x = i as f32 / 255.0;
            if x <= 0.04045 {
                x / 12.92
            } else {
                ((x + 0.055) / 1.055).powf(2.4)
            }
        })
    });
    LUT[v as usize]
}

fn linear_to_srgb_u8(x: f32) -> u8 {
    static LUT: std::sync::LazyLock<[u8; 4096]> = std::sync::LazyLock::new(|| {
        std::array::from_fn(|i| {
            let c = i as f32 / 4095.0;
            let s = if c <= 0.003_130_8 {
                c * 12.92
            } else {
                1.055 * c.powf(1.0 / 2.4) - 0.055
            };
            (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
        })
    });
    let idx = (x.clamp(0.0, 1.0) * 4095.0 + 0.5) as usize;
    LUT[idx.min(4095)]
}

fn mip_count(width: u32, height: u32, kind: MipKind) -> u32 {
    if matches!(kind, MipKind::None) {
        1
    } else {
        32 - width.max(height).leading_zeros()
    }
}

/// Seamless box-filter mipmap downsample for RGBA8 textures.
/// - `SrgbColor`: averages RGB in linear light so mips do not darken.
/// - `TangentNormal`: averages unpacked XYZ directions and renormalizes.
/// - `LinearData`: linear channel average (ideal for ORM / roughness / metal).
fn downsample_rgba(
    src: &[u8],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    kind: MipKind,
) -> Vec<u8> {
    let mut dst = vec![0u8; dw * dh * 4];
    let x_taps = if sw == dw {
        1
    } else {
        2 + usize::from(sw > dw * 2)
    };
    let y_taps = if sh == dh {
        1
    } else {
        2 + usize::from(sh > dh * 2)
    };
    let inv = 1.0 / (x_taps * y_taps) as f32;
    for dy in 0..dh {
        let sy0 = if sh == dh { dy } else { dy * 2 };
        for dx in 0..dw {
            let sx0 = if sw == dw { dx } else { dx * 2 };
            let mut acc = [0.0f32; 4];
            for oy in 0..y_taps {
                let sy = (sy0 + oy) % sh;
                for ox in 0..x_taps {
                    let sx = (sx0 + ox) % sw;
                    let i = (sy * sw + sx) * 4;
                    match kind {
                        MipKind::SrgbColor => {
                            acc[0] += srgb_to_linear_u8(src[i]);
                            acc[1] += srgb_to_linear_u8(src[i + 1]);
                            acc[2] += srgb_to_linear_u8(src[i + 2]);
                            acc[3] += f32::from(src[i + 3]) / 255.0;
                        }
                        MipKind::TangentNormal => {
                            acc[0] += f32::from(src[i]) / 127.5 - 1.0;
                            acc[1] += f32::from(src[i + 1]) / 127.5 - 1.0;
                            acc[2] += f32::from(src[i + 2]) / 127.5 - 1.0;
                            acc[3] += f32::from(src[i + 3]) / 255.0;
                        }
                        MipKind::LinearData | MipKind::None => {
                            acc[0] += f32::from(src[i]);
                            acc[1] += f32::from(src[i + 1]);
                            acc[2] += f32::from(src[i + 2]);
                            acc[3] += f32::from(src[i + 3]);
                        }
                    }
                }
            }
            let o = (dy * dw + dx) * 4;
            match kind {
                MipKind::SrgbColor => {
                    dst[o] = linear_to_srgb_u8(acc[0] * inv);
                    dst[o + 1] = linear_to_srgb_u8(acc[1] * inv);
                    dst[o + 2] = linear_to_srgb_u8(acc[2] * inv);
                    dst[o + 3] = (acc[3] * inv * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                }
                MipKind::TangentNormal => {
                    let nx = acc[0] * inv;
                    let ny = acc[1] * inv;
                    let nz = acc[2] * inv;
                    let len = (nx * nx + ny * ny + nz * nz).sqrt();
                    let (ux, uy, uz) = if len > 1e-4 {
                        (nx / len, ny / len, nz / len)
                    } else {
                        (0.0, 0.0, 1.0)
                    };
                    dst[o] = ((ux * 0.5 + 0.5) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                    dst[o + 1] = ((uy * 0.5 + 0.5) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                    dst[o + 2] = ((uz * 0.5 + 0.5) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                    dst[o + 3] = (acc[3] * inv * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                }
                MipKind::LinearData | MipKind::None => {
                    for c in 0..4 {
                        dst[o + c] = (acc[c] * inv + 0.5).clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }
    }
    dst
}

struct GpuImage {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

impl GpuImage {
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        [width, height]: [u32; 2],
        bytes: &[u8],
        format: wgpu::TextureFormat,
        mip_kind: MipKind,
    ) -> Self {
        let levels = mip_count(width, height, mip_kind);
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(if format == NORMAL_FORMAT {
                "raw linear PNG data"
            } else {
                "sRGB base-color PNG"
            }),
            size,
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: Tex::TEXTURE_BINDING | Tex::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        queue.write_texture(
            texture.as_image_copy(),
            bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            size,
        );
        if levels > 1 {
            let mut prev_w = width as usize;
            let mut prev_h = height as usize;
            let mut prev_bytes = bytes.to_vec();
            for level in 1..levels {
                let nw = (prev_w / 2).max(1);
                let nh = (prev_h / 2).max(1);
                let next_bytes = downsample_rgba(&prev_bytes, prev_w, prev_h, nw, nh, mip_kind);
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &texture,
                        mip_level: level,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    &next_bytes,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(nw as u32 * 4),
                        rows_per_image: Some(nh as u32),
                    },
                    wgpu::Extent3d {
                        width: nw as u32,
                        height: nh as u32,
                        depth_or_array_layers: 1,
                    },
                );
                prev_w = nw;
                prev_h = nh;
                prev_bytes = next_bytes;
            }
        }
        Self {
            view: texture.create_view(&Default::default()),
            texture,
        }
    }

    fn allocated_bytes(&self) -> u64 {
        let mut w = self.texture.width();
        let mut h = self.texture.height();
        let mut total = 0u64;
        for _ in 0..self.texture.mip_level_count() {
            total += u64::from(w) * u64::from(h) * 4;
            w = (w / 2).max(1);
            h = (h / 2).max(1);
        }
        total
    }
}

struct ResidentImage {
    color: Option<GpuImage>,
    raw: Option<GpuImage>,
    bindings: Option<wgpu::BindGroup>,
    linear_bindings: Option<wgpu::BindGroup>,
}

impl ResidentImage {
    fn binding(&self, filter: BaseColorFilter) -> &wgpu::BindGroup {
        match filter {
            BaseColorFilter::Nearest => self.bindings.as_ref().unwrap(),
            BaseColorFilter::Linear => self.linear_bindings.as_ref().unwrap(),
        }
    }
}

pub(super) struct ResidentLayouts<'a> {
    pub(super) images: &'a Bindings,
    pub(super) mask: Option<&'a MaskLayout>,
    pub(super) normal: Option<&'a wgpu::BindGroupLayout>,
    pub(super) metallic: [Option<&'a wgpu::BindGroupLayout>; 4],
}

pub(super) struct Resident {
    uv: wgpu::Buffer,
    #[cfg(test)]
    uv_staging_bytes: u64,
    images: Vec<ResidentImage>,
    runs: Vec<Run>,
    thresholds: Option<Thresholds>,
    tangents: Option<wgpu::Buffer>,
    normal_draws: Vec<Option<wgpu::BindGroup>>,
    normal_variants: [bool; 2],
    mask_camera: bool,
    mr_draws: Vec<Option<wgpu::BindGroup>>,
    mr_variants: [bool; 4],
    white: Option<GpuImage>,
}

fn write_uv(scene: &Generated, plan: &Plan<'_>, output: wgpu::WriteOnly<'_, [u8]>) {
    let order = plan.order();
    let output = output.into_chunks::<8>().0;
    #[cfg(test)]
    if plan.r63_long_uv {
        let coords = (0..scene.meshes.len()).flat_map(|i| {
            let mesh = &scene.meshes[VertexOrder::at(order, i)];
            let mapped = VertexInputs::of(mesh) != VertexInputs::Plain;
            (0..mesh.vertices.len()).map(move |j| {
                bytemuck::cast(if mapped {
                    mesh.uv[j].to_array()
                } else {
                    [0.0_f32; 2]
                })
            })
        });
        output.write_iter(coords);
        return;
    }
    let values = (0..plan.uv_meshes).flat_map(|i| {
        let mesh = &scene.meshes[VertexOrder::at(order, i)];
        mesh.uv.iter().map(|uv| bytemuck::cast(uv.to_array()))
    });
    output.write_iter(values);
}

impl Resident {
    #[cfg(test)]
    pub(super) fn uv_witness_buffer(&self) -> (&wgpu::Buffer, u64) {
        (&self.uv, self.uv_staging_bytes)
    }

    pub(super) fn upload(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Generated,
        plan: Plan<'_>,
        ResidentLayouts {
            images: bindings,
            mask,
            normal: normal_layout,
            metallic: mr_layouts,
        }: ResidentLayouts<'_>,
    ) -> Result<Self, String> {
        let uv = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("resident PNG UV0 prefix"),
            size: plan.uv_bytes,
            usage: Buf::COPY_DST
                | Buf::VERTEX
                | if cfg!(test) {
                    Buf::COPY_SRC
                } else {
                    Buf::empty()
                },
            mapped_at_creation: false,
        });
        let mut dst = queue
            .write_buffer_with(&uv, 0, wgpu::BufferSize::new(plan.uv_bytes).unwrap())
            .ok_or("GPU UV staging allocation failed")?;
        #[cfg(test)]
        let uv_staging_bytes = dst.slice(..).len() as u64;
        write_uv(scene, &plan, dst.slice(..));
        drop(dst);
        let tangents = plan
            .order()
            .filter(|o| o.tangent_count != 0)
            .map(|o| {
                let size = (o.tangent_count * 16) as u64;
                let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("compact exact authored tangent XYZ and signed scale"),
                    size,
                    usage: Buf::COPY_DST | Buf::VERTEX,
                    mapped_at_creation: false,
                });
                let mut staging = queue
                    .write_buffer_with(&buffer, 0, wgpu::BufferSize::new(size).unwrap())
                    .ok_or("GPU normal tangent staging allocation failed")?;
                let entries = o
                    .ordered
                    .iter()
                    .map(|&i| &scene.meshes[i])
                    .map_while(|m| m.normal_paint.as_deref())
                    .flat_map(|n| {
                        n.tangents.iter().map(move |t| {
                            bytemuck::cast(t.truncate().extend(t.w * n.scale.value()).to_array())
                        })
                    });
                staging.slice(..).into_chunks::<16>().0.write_iter(entries);
                drop(staging);
                Ok::<_, String>(buffer)
            })
            .transpose()?;

        let normal_variants = [false, true].map(|masked| plan.normal_variant(masked));
        let mask_camera = plan.mask_camera();
        let mut images = Vec::with_capacity(plan.images.len());
        let mut scratch = Vec::new();
        let mut color_mip = vec![false; plan.images.len()];
        let mut raw_mip = vec![MipKind::None; plan.images.len()];
        let mut has_opaque_pbr = false;
        for run in &plan.runs {
            let role = run.role;
            if (role.normal.is_some() || role.mr.is_some()) && role.threshold.is_none() {
                has_opaque_pbr = true;
                if let Some(i) = role.image {
                    color_mip[i] = true;
                }
                if let Some(i) = role.normal {
                    raw_mip[i] = MipKind::TangentNormal;
                }
                if let Some(i) = role.mr {
                    // Preserve TangentNormal if the same PNG is shared for both roles.
                    if matches!(raw_mip[i], MipKind::None) {
                        raw_mip[i] = MipKind::LinearData;
                    }
                }
            }
        }
        let pbr_sampler = has_opaque_pbr.then(|| Bindings::pbr_anisotropic_sampler(device));
        let linear_sampler = plan
            .images
            .iter()
            .any(|asset| asset.role & LINEAR_COLOR_ROLE != 0)
            .then(|| Bindings::repeat_sampler(device, BaseColorFilter::Linear));
        for (idx, asset) in plan.images.into_iter().enumerate() {
            let extent = asset.pixels.gpu_extent();
            let bytes = asset.pixels.gpu_rgba(&mut scratch).map_err(|e| e.1)?;
            let c_mip = if color_mip[idx] {
                MipKind::SrgbColor
            } else {
                MipKind::None
            };
            let color = (asset.role & COLOR_ROLES != 0)
                .then(|| GpuImage::new(device, queue, extent, bytes, FORMAT, c_mip));
            let raw = (asset.role & RAW_ROLES != 0)
                .then(|| GpuImage::new(device, queue, extent, bytes, NORMAL_FORMAT, raw_mip[idx]));
            let nearest = (asset.role & COLOR_ROLE != 0)
                .then(|| bindings.bind(device, &color.as_ref().unwrap().view, None));
            let linear = (asset.role & LINEAR_COLOR_ROLE != 0).then(|| {
                bindings.bind_with_sampler(
                    device,
                    &color.as_ref().unwrap().view,
                    None,
                    linear_sampler.as_ref().unwrap(),
                )
            });
            images.push(ResidentImage {
                color,
                raw,
                bindings: nearest,
                linear_bindings: linear,
            });
        }
        let thresholds = mask
            .filter(|_| plan.masked)
            .map(|layout| layout.upload(device, queue));

        let mut white = None;
        let mut normal_draws = Vec::new();
        if let Some(layout) = normal_layout.filter(|_| normal_variants.into_iter().any(|v| v)) {
            normal_draws.reserve_exact(plan.runs.len());
            let mut shared = std::collections::HashMap::<_, wgpu::BindGroup>::new();
            for run in &plan.runs {
                let masked_run = run.role.threshold.is_some();
                normal_draws.push(run.role.normal.filter(|_| run.role.mr.is_none()).map(
                    |normal| {
                        shared
                            .entry((run.role.image, normal, masked_run))
                            .or_insert_with(|| {
                                let base = if let Some(i) = run.role.image {
                                    images[i].color.as_ref().unwrap()
                                } else {
                                    white.get_or_insert_with(|| {
                                        GpuImage::new(
                                            device,
                                            queue,
                                            [1, 1],
                                            &[255; 4],
                                            FORMAT,
                                            MipKind::None,
                                        )
                                    })
                                };
                                let raw = images[normal].raw.as_ref().unwrap();
                                let samp = if !masked_run {
                                    pbr_sampler.as_ref().unwrap()
                                } else {
                                    &bindings.sampler
                                };
                                bindings.bind_with_sampler(
                                    device,
                                    &base.view,
                                    Some((&raw.view, layout)),
                                    samp,
                                )
                            })
                            .clone()
                    },
                ));
            }
        }
        let mut mr_draws = Vec::new();
        if plan.mr_variants.into_iter().any(|x| x) {
            mr_draws.reserve_exact(plan.runs.len());
            let mut shared = std::collections::HashMap::<_, wgpu::BindGroup>::new();
            for run in &plan.runs {
                let role = run.role;
                let masked_run = role.threshold.is_some();
                mr_draws.push(role.mr.map(|id| {
                    shared
                        .entry((role.image, role.normal, id, masked_run))
                        .or_insert_with(|| {
                            let base = if let Some(i) = role.image {
                                images[i].color.as_ref().unwrap()
                            } else {
                                white.get_or_insert_with(|| {
                                    GpuImage::new(
                                        device,
                                        queue,
                                        [1, 1],
                                        &[255; 4],
                                        FORMAT,
                                        MipKind::None,
                                    )
                                })
                            };
                            let normal = role.normal.map(|i| &images[i].raw.as_ref().unwrap().view);
                            let data = &images[id].raw.as_ref().unwrap().view;
                            let samp = if !masked_run {
                                pbr_sampler.as_ref().unwrap()
                            } else {
                                &bindings.sampler
                            };
                            bindings.bind_metallic(
                                device,
                                mr_layouts[role.mr_class()].unwrap(),
                                &base.view,
                                normal,
                                data,
                                samp,
                            )
                        })
                        .clone()
                }));
            }
        }
        Ok(Self {
            uv,
            #[cfg(test)]
            uv_staging_bytes,
            images,
            runs: plan.runs,
            thresholds,
            tangents,
            normal_draws,
            normal_variants,
            mask_camera,
            mr_draws,
            mr_variants: plan.mr_variants,
            white,
        })
    }

    pub(super) fn allocated_bytes(&self) -> u64 {
        self.uv.size()
            + self.thresholds.as_ref().map_or(0, |t| t.buffer.size())
            + self.tangents.as_ref().map_or(0, wgpu::Buffer::size)
            + self.white.as_ref().map_or(0, GpuImage::allocated_bytes)
            + self
                .images
                .iter()
                .flat_map(|i| [i.color.as_ref(), i.raw.as_ref()])
                .flatten()
                .map(GpuImage::allocated_bytes)
                .sum::<u64>()
    }

    pub(super) fn mask_camera(&self) -> bool {
        self.mask_camera
    }
    pub(super) fn normal_variant(&self, masked: bool) -> bool {
        self.normal_variants[usize::from(masked)]
    }

    pub(super) fn metallic_variant(&self, class: usize) -> bool {
        self.mr_variants[class]
    }

    pub(super) fn masked(&self) -> bool {
        self.thresholds.is_some()
    }

    pub(super) fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        plain: &super::Pass,
        textured: &super::Pass,
        masked: Option<&super::Pass>,
        normal: [Option<&super::Pass>; 2],
        metallic: [Option<&super::Pass>; 4],
    ) {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Camera {
            Plain,
            Color,
            Mask,
            Normal { masked: bool },
            Metallic { class: usize },
        }

        let mut previous = None;
        for (i, run) in self.runs.iter().enumerate() {
            let role = run.role;
            let mode = if role.mr.is_some() {
                Camera::Metallic {
                    class: role.mr_class(),
                }
            } else if role.normal.is_some() {
                Camera::Normal {
                    masked: role.threshold.is_some(),
                }
            } else if role.threshold.is_some() {
                Camera::Mask
            } else if role.image.is_some() {
                Camera::Color
            } else {
                Camera::Plain
            };
            if previous != Some(mode) {
                match mode {
                    Camera::Plain => plain.set(pass),
                    Camera::Color => textured.set(pass),
                    Camera::Mask => masked.expect("prepared masked camera pass").set(pass),
                    Camera::Normal { masked } => normal[usize::from(masked)]
                        .expect("prepared authored-normal camera pass")
                        .set(pass),
                    Camera::Metallic { class } => metallic[class]
                        .expect("prepared metallic-roughness camera pass")
                        .set(pass),
                }
                if mode != Camera::Plain {
                    pass.set_vertex_buffer(1, self.uv.slice(..));
                }
                if matches!(
                    mode,
                    Camera::Normal { .. } | Camera::Metallic { class: 1 | 3 }
                ) {
                    pass.set_vertex_buffer(2, self.tangents.as_ref().unwrap().slice(..));
                }
                previous = Some(mode);
            }
            let material = match mode {
                Camera::Plain => None,
                Camera::Metallic { .. } => Some(self.mr_draws[i].as_ref().unwrap()),
                Camera::Normal { .. } => Some(self.normal_draws[i].as_ref().unwrap()),
                Camera::Mask | Camera::Color => {
                    Some(self.images[role.image.unwrap()].binding(role.filter))
                }
            };
            if let Some(material) = material {
                pass.set_bind_group(1, material, &[]);
            }
            if let Some(threshold) = run.role.threshold {
                self.thresholds.as_ref().unwrap().set(pass, threshold);
            }
            pass.draw_indexed(run.indices.clone(), 0, 0..1);
        }
    }

    pub(super) fn draw_shadow(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        plain: &super::Pass,
        masked: &super::Pass,
    ) {
        let mut i = 0;
        let mut previous = None;
        while let Some(run) = self.runs.get(i) {
            i += 1;
            if let Some(threshold) = run.role.threshold {
                if previous != Some(true) {
                    masked.set(pass);
                    pass.set_vertex_buffer(1, self.uv.slice(..));
                }
                previous = Some(true);
                pass.set_bind_group(
                    1,
                    self.images[run.role.image.unwrap()]
                        .bindings
                        .as_ref()
                        .unwrap(),
                    &[],
                );
                self.thresholds.as_ref().unwrap().set(pass, threshold);
                pass.draw_indexed(run.indices.clone(), 0, 0..1);
            } else {
                if previous != Some(false) {
                    plain.set(pass);
                }
                previous = Some(false);
                // Every adjacent opaque run shares one shadow draw, even if
                // its camera material has no texture or a different texture.
                let mut end = run.indices.end;
                while let Some(next) = self.runs.get(i).filter(|r| r.role.threshold.is_none()) {
                    end = next.indices.end;
                    i += 1;
                }
                pass.draw_indexed(run.indices.start..end, 0, 0..1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        scene::{Material, Mesh, Scene, Vertex},
        texture::{make_test_image, Paint},
    };
    use glam::{Vec2, Vec3};

    fn triangle(paint: Option<Paint>) -> Mesh {
        Mesh {
            vertices: [Vec3::ZERO, Vec3::X, Vec3::Y]
                .map(|position| Vertex {
                    position,
                    normal: Vec3::Z,
                })
                .into(),
            indices: vec![0, 1, 2],
            uv: vec![Vec2::ZERO, Vec2::X, Vec2::Y],
            material: Material {
                base_color: Vec3::ONE,
                metallic: 0.,
                roughness: 0.8,
            },
            paint,
            double_sided: false,
            vertex_rgb: None,
            normal_paint: None,
            metallic_roughness: None,
        }
    }

    #[test]
    fn mip_chain_preserves_linear_srgb_and_normal_unit_length() {
        assert_eq!(mip_count(160, 160, MipKind::SrgbColor), 8);
        assert_eq!(mip_count(1, 1, MipKind::SrgbColor), 1);
        assert_eq!(mip_count(160, 160, MipKind::None), 1);
        // sRGB black + white averaged in linear light is ~188, NOT 128!
        let bw = [0, 0, 0, 255, 255, 255, 255, 255];
        let srgb_mid = downsample_rgba(&bw, 2, 1, 1, 1, MipKind::SrgbColor);
        assert!((185..=190).contains(&srgb_mid[0]), "got {}", srgb_mid[0]);
        assert_eq!(srgb_mid[3], 255);
        // Tilted left/right normals cancel XY and renormalize to +Z (128, 128, 255).
        let normals = [255, 128, 192, 255, 0, 128, 192, 255];
        let nm = downsample_rgba(&normals, 2, 1, 1, 1, MipKind::TangentNormal);
        assert!((126..=130).contains(&nm[0]) && (126..=130).contains(&nm[1]) && nm[2] >= 254);
    }

    #[test]
    fn linear_base_color_splits_camera_runs_but_not_srgb_storage() {
        let base = Scene::demo();
        let image = make_test_image(2, 1, 4, &[108, 192, 255, 0, 174, 28, 240, 32]);
        let p = Paint {
            filter: BaseColorFilter::Linear,
            image,
            alpha_factor: 0.125,
            alpha_cutoff: None,
        };
        let nearest = Paint {
            filter: BaseColorFilter::Nearest,
            image: Image::new(p.image.bytes().to_vec()).unwrap(),
            ..p.clone()
        };
        let mut world = Generated {
            meshes: vec![
                triangle(Some(p.clone())),
                triangle(Some(nearest.clone())),
                triangle(Some(nearest)),
                triangle(Some(p.clone())),
            ],
            camera: base.camera,
            light: base.light,
        };
        let plan = Plan::new(&world).unwrap().unwrap();
        assert_eq!(plan.images.len(), 1);
        assert_eq!(plan.images[0].role, COLOR_ROLE | LINEAR_COLOR_ROLE);
        assert_eq!(transfer_copies(plan.images[0].role), 1);
        assert!(!plan.masked());
        assert_eq!(
            plan.runs
                .iter()
                .map(|r| (r.indices.clone(), r.role.image, r.role.filter))
                .collect::<Vec<_>>(),
            [
                (0..3, Some(0), BaseColorFilter::Linear),
                (3..9, Some(0), BaseColorFilter::Nearest),
                (9..12, Some(0), BaseColorFilter::Linear),
            ]
        );

        let last = &mut world.meshes[3];
        last.paint.as_mut().unwrap().alpha_cutoff = Some(0.5);
        assert_eq!(Plan::new(&world).err().unwrap(), texture::LINEAR_PROFILE.1);
        let last = &mut world.meshes[3];
        last.paint.as_mut().unwrap().alpha_cutoff = None;
        last.metallic_roughness = Some(p.image.clone());
        assert_eq!(Plan::new(&world).err().unwrap(), texture::LINEAR_PROFILE.1);
        let last = &mut world.meshes[3];
        last.metallic_roughness = None;
        last.normal_paint = Some(Box::new(texture::NormalPaint {
            image: p.image,
            scale: crate::tangent_normal::Scale::new(1.0).unwrap(),
            tangents: vec![Vec3::X.extend(1.); 3].into(),
        }));
        assert_eq!(Plan::new(&world).err().unwrap(), texture::LINEAR_PROFILE.1);
    }

    #[test]
    fn normal_layout_keeps_draw_order_but_only_reserves_authored_tangents() {
        let base = Scene::demo();
        let dual = make_test_image(1, 1, 4, &[128, 192, 255, 17]);
        let paint = Paint {
            filter: crate::texture::BaseColorFilter::Nearest,
            image: dual.clone(),
            alpha_factor: 1.,
            alpha_cutoff: None,
        };
        let normal = |sign, scale| {
            Box::new(texture::NormalPaint {
                image: dual.clone(),
                scale: crate::tangent_normal::Scale::new(scale).unwrap(),
                tangents: vec![Vec3::X.extend(sign); 3].into(),
            })
        };
        let mut both = triangle(Some(paint.clone()));
        both.normal_paint = Some(normal(-1., 0.625));
        let masked = triangle(Some(Paint {
            alpha_cutoff: Some(0.5),
            ..paint
        }));
        let mut normal_only = triangle(None);
        normal_only.normal_paint = Some(normal(1., 1.));
        let world = Generated {
            meshes: vec![triangle(None), both, masked, normal_only],
            camera: base.camera,
            light: base.light,
        };
        let plan = Plan::new(&world).unwrap().unwrap();
        let order = plan.order.as_ref().unwrap();
        assert_eq!(order.ordered, [1, 3, 2, 0]);
        assert_eq!(order.bases, [9, 0, 6, 3]);
        assert_eq!(order.tangent_count, 6);
        assert_eq!(plan.uv_meshes, 3);
        assert_eq!(plan.uv_bytes, 9 * 8);
        assert_eq!(plan.images.len(), 1);
        assert_eq!(plan.images[0].role, COLOR_ROLE | NORMAL_ROLE | MASK_ROLE);
        assert_eq!(
            plan.runs
                .iter()
                .map(|r| (
                    r.indices.clone(),
                    r.role.image,
                    r.role.normal,
                    r.role.threshold
                ))
                .collect::<Vec<_>>(),
            [
                (0..3, None, None, None),
                (3..6, Some(0), Some(0), None),
                (6..9, Some(0), None, Some(128)),
                (9..12, None, Some(0), None)
            ]
        );
        let mut invalid = world.clone();
        invalid.meshes[3].uv[0].x = 129.;
        assert_eq!(Plan::new(&invalid).err().unwrap(), NORMAL_UV);
        let mut mixed = world.clone();
        mixed.meshes[1].paint.as_mut().unwrap().alpha_cutoff = Some(0.5);
        let plan = Plan::new(&mixed).unwrap().unwrap();
        assert!(plan.normal_variant(false));
        assert!(plan.normal_variant(true));
        assert!(plan.mask_camera());
        assert_eq!(plan.order().unwrap().bases, [9, 0, 6, 3]);
        assert_eq!(plan.runs[1].role.threshold, Some(128));
        assert_eq!(plan.runs[1].role.normal, Some(0));
        assert_eq!(transfer_copies(plan.images[0].role), 2);
        // Adjacent equivalent views but different cutoffs must not coalesce.
        let mut second = mixed.meshes[1].clone();
        second.paint.as_mut().unwrap().alpha_cutoff = Some(0.49);
        mixed.meshes.insert(2, second);
        let plan = Plan::new(&mixed).unwrap().unwrap();
        assert_eq!(plan.runs[1].role.threshold, Some(128));
        assert_eq!(plan.runs[2].role.threshold, Some(125));
        assert_eq!(plan.runs[1].indices, 3..6);
        assert_eq!(plan.runs[2].indices, 6..9);
        assert_eq!(plan.images.len(), 1);
    }

    #[test]
    fn metallic_roughness_preflights_one_color_and_one_shared_raw_upload() {
        let base = Scene::demo();
        let image = make_test_image(1, 1, 4, &[233, 40, 196, 0]);
        let mut mesh = triangle(Some(Paint {
            filter: crate::texture::BaseColorFilter::Nearest,
            image: image.clone(),
            alpha_factor: 1.,
            alpha_cutoff: None,
        }));
        mesh.normal_paint = Some(Box::new(texture::NormalPaint {
            image: image.clone(),
            scale: crate::tangent_normal::Scale::new(0.625).unwrap(),
            tangents: vec![Vec3::X.extend(-1.); 3].into(),
        }));
        mesh.metallic_roughness = Some(image);
        let world = Generated {
            meshes: vec![mesh],
            camera: base.camera,
            light: base.light,
        };
        let plan = Plan::new(&world).unwrap().unwrap();
        assert_eq!(plan.images.len(), 1);
        let role = plan.runs[0].role;
        assert_eq!(
            (role.image, role.normal, role.mr),
            (Some(0), Some(0), Some(0))
        );
        assert_eq!(transfer_copies(plan.images[0].role), 2);
        assert!(plan.metallic_variant(1));
        assert!(!plan.metallic_variant(0));
        assert!(!plan.normal_variant(false));
        assert!(!plan.normal_variant(true));
        let mut bad = world.clone();
        bad.meshes[0].material.metallic = f32::NAN;
        assert_eq!(Plan::new(&bad).err().unwrap(), MR_FACTORS);
        bad = world.clone();
        bad.meshes[0].normal_paint = None;
        bad.meshes[0].paint.as_mut().unwrap().alpha_cutoff = Some(0.5);
        let admitted = Plan::new(&bad).unwrap().unwrap();
        assert!(admitted.masked() && admitted.metallic_variant(2));
        assert!(!admitted.mask_camera());
    }

    #[test]
    fn resident_plan_deduplicates_exact_images_keeps_draw_order_and_counts_uv() {
        let base = Scene::demo();
        let img = make_test_image(1, 1, 3, &[128, 64, 32]);
        let a = Paint {
            filter: crate::texture::BaseColorFilter::Nearest,
            image: img,
            alpha_factor: 1.,
            alpha_cutoff: None,
        };
        let b = Paint {
            filter: crate::texture::BaseColorFilter::Nearest,
            image: Image::new(a.image.bytes().to_vec()).unwrap(),
            ..a.clone()
        };
        let c = Paint {
            filter: crate::texture::BaseColorFilter::Nearest,
            image: make_test_image(1, 1, 4, &[128, 60, 42, 1]),
            ..a.clone()
        };
        let mut world = Generated {
            meshes: vec![
                triangle(Some(a.clone())),
                triangle(Some(b)),
                triangle(None),
                triangle(Some(c)),
                triangle(Some(a)),
            ],
            camera: base.camera,
            light: base.light,
        };
        let plan = Plan::new(&world).unwrap().unwrap();
        assert_eq!(plan.images.len(), 2);
        assert_eq!(plan.uv_bytes, 12 * 8);
        assert_eq!(plan.order().unwrap().bases, [0, 3, 12, 6, 9]);
        let mut r63 = Plan::new(&world).unwrap().unwrap();
        r63.r63_full_uv_reference(&world);
        assert_eq!(r63.uv_bytes, 15 * 8);
        assert_eq!(
            plan.runs
                .iter()
                .map(|r| (r.indices.clone(), r.role.image))
                .collect::<Vec<_>>(),
            vec![
                (0..6, Some(0)),
                (6..9, None),
                (9..12, Some(1)),
                (12..15, Some(0))
            ]
        );
        let rgba = plan.images[0]
            .pixels
            .gpu_rgba(&mut Vec::new())
            .unwrap()
            .to_vec();
        assert_eq!(rgba, [128, 64, 32, 255]);
        assert_eq!(
            plan.images[1].pixels.gpu_rgba(&mut Vec::new()).unwrap(),
            [128, 60, 42, 1]
        );
        world.meshes[3].paint.as_mut().unwrap().alpha_cutoff = Some(0.5);
        let masked = Plan::new(&world).unwrap().unwrap();
        assert!(masked.masked());
        assert_eq!(
            masked
                .runs
                .iter()
                .filter_map(|run| { run.role.threshold.map(|byte| (run.indices.clone(), byte)) })
                .collect::<Vec<_>>(),
            [(9..12, 128)]
        );
    }
}
