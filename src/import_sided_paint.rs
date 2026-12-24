//! Narrow material overlay for opt-in double-sided OPAQUE or MASK base color.
//! The ordinary GLB and existing scalar/RGB profile do not parse this.
use super::super::{error, invalid, present, texture_error, Document, Raw, Result};
use crate::{
    scene::Material,
    texture::{self, Binding},
};
use glam::Vec3;
use serde::{de::IgnoredAny, Deserialize};

fn unsupported(path: &'static str, why: &'static str) -> super::super::super::ImportError {
    error("unsupported_double_sided", path, why)
}

#[derive(Clone, Copy)]
struct ExactF32(f32);

impl<'de> Deserialize<'de> for ExactF32 {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let raw = <&Raw>::deserialize(d)?;
        // Read author's JSON number directly into f32, including signed zero
        // and values between a binary32 midpoint and the next larger number.
        raw.get()
            .parse::<f32>()
            .ok()
            .filter(|value| value.is_finite())
            .map(Self)
            .ok_or_else(|| serde::de::Error::custom("expected a finite PBR number"))
    }
}

fn one() -> ExactF32 {
    ExactF32(1.0)
}

fn white() -> [ExactF32; 4] {
    [one(); 4]
}

fn repeat() -> u32 {
    10497
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Metadata<'a> {
    #[serde(borrow)]
    materials: Vec<&'a Raw>,
    #[serde(borrow)]
    nodes: Vec<&'a Raw>,
    images: [Png; 1],
    textures: [Texture; 1],
    samplers: [Sampler; 1],
}

#[derive(Deserialize)]
struct NodeRole {
    #[serde(default, deserialize_with = "present")]
    camera: Option<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Png {
    mime_type: String,
    buffer_view: usize,
    #[serde(rename = "name")]
    _name: Option<IgnoredAny>,
    #[serde(rename = "extras")]
    _extras: Option<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Texture {
    source: usize,
    sampler: usize,
    #[serde(rename = "name")]
    _name: Option<IgnoredAny>,
    #[serde(rename = "extras")]
    _extras: Option<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Sampler {
    min_filter: u32,
    mag_filter: u32,
    #[serde(default = "repeat")]
    wrap_s: u32,
    #[serde(default = "repeat")]
    wrap_t: u32,
    #[serde(rename = "name")]
    _name: Option<IgnoredAny>,
    #[serde(rename = "extras")]
    _extras: Option<IgnoredAny>,
}

#[derive(Deserialize)]
enum AlphaMode {
    #[serde(rename = "OPAQUE")]
    Opaque,
    #[serde(rename = "MASK")]
    Mask,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct MaterialFields {
    #[serde(default)]
    double_sided: bool,
    #[serde(default, deserialize_with = "present")]
    alpha_mode: Option<AlphaMode>,
    #[serde(default, deserialize_with = "present")]
    alpha_cutoff: Option<ExactF32>,
    #[serde(default)]
    pbr_metallic_roughness: Factors,
    #[serde(rename = "emissiveFactor", default, deserialize_with = "present")]
    emissive_factor: Option<[ExactF32; 3]>,
    #[serde(rename = "name")]
    _name: Option<IgnoredAny>,
    #[serde(rename = "extras")]
    _extras: Option<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Factors {
    #[serde(default = "white")]
    base_color_factor: [ExactF32; 4],
    #[serde(default = "one")]
    roughness_factor: ExactF32,
    #[serde(default = "one")]
    metallic_factor: ExactF32,
    #[serde(default, deserialize_with = "present")]
    base_color_texture: Option<TextureInfo>,
}

impl Default for Factors {
    fn default() -> Self {
        Self {
            base_color_factor: white(),
            roughness_factor: one(),
            metallic_factor: one(),
            base_color_texture: None,
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct TextureInfo {
    index: usize,
    #[serde(default)]
    tex_coord: u32,
}

pub(super) struct PaintedAsset<'a> {
    pub(super) png: &'a [u8],
    pub(super) materials: Vec<Surface>,
}

#[derive(Clone, Copy)]
pub(super) struct Surface {
    pub(super) material: Material,
    pub(super) double_sided: bool,
    pub(super) base_paint: Option<Binding>,
}

fn surface(raw: &Raw) -> Result<Surface> {
    let bad_roles = || {
        unsupported(
            "material",
            "expected OPAQUE scalar factors or a double-sided OPAQUE or MASK base PNG",
        )
    };
    let m: MaterialFields = serde_json::from_str(raw.get()).map_err(|_| bad_roles())?;
    let f = m.pbr_metallic_roughness;
    let [r, g, b, alpha] = f.base_color_factor.map(|x| x.0);
    let roughness = f.roughness_factor.0;
    let metallic = f.metallic_factor.0;
    if ![r, g, b, alpha, metallic]
        .into_iter()
        .all(|v| (0.0..=1.0).contains(&v))
        || !(0.04..=1.0).contains(&roughness)
    {
        return Err(invalid("material", "PBR factors are out of scene range"));
    }
    if m.emissive_factor
        .is_some_and(|e| e.map(|x| x.0) != [0.0; 3])
    {
        return Err(bad_roles());
    }
    let alpha_cutoff = match m.alpha_mode {
        Some(AlphaMode::Mask) if f.base_color_texture.is_some() => {
            Some(m.alpha_cutoff.map_or(0.5, |value| value.0))
        }
        None | Some(AlphaMode::Opaque) if m.alpha_cutoff.is_none() => None,
        _ => return Err(bad_roles()),
    };
    let base_paint = if let Some(v) = f.base_color_texture {
        if !m.double_sided || v.tex_coord != 0 || v.index != 0 {
            return Err(bad_roles());
        }
        if !texture::valid_alpha(alpha, alpha_cutoff) {
            return Err(texture_error(texture::INVALID));
        }
        Some(Binding {
            filter: crate::texture::BaseColorFilter::Nearest,
            image: v.index,
            alpha_factor: alpha,
            alpha_cutoff,
        })
    } else {
        if alpha != 1.0 {
            return Err(bad_roles());
        }
        None
    };
    Ok(Surface {
        material: Material {
            base_color: Vec3::new(r, g, b),
            roughness,
            metallic,
        },
        double_sided: m.double_sided,
        base_paint,
    })
}

pub(super) fn inspect<'a>(meta: &[u8], bin: &'a [u8], doc: &Document) -> Result<PaintedAsset<'a>> {
    let malformed_texture = || {
        unsupported(
            "textures",
            "expected one embedded base PNG with explicit nearest sampling and repeat wrapping",
        )
    };
    let Metadata {
        materials,
        nodes,
        images: [image],
        textures: [binding],
        samplers: [sampler],
    } = serde_json::from_slice(meta).map_err(|_| malformed_texture())?;
    if image.mime_type != "image/png"
        || binding.source != 0
        || binding.sampler != 0
        || (
            sampler.min_filter,
            sampler.mag_filter,
            sampler.wrap_s,
            sampler.wrap_t,
        ) != (9728, 9728, 10497, 10497)
    {
        return Err(malformed_texture());
    }
    for raw in nodes {
        let n: NodeRole =
            serde_json::from_str(raw.get()).map_err(|_| invalid("nodes", "invalid static node"))?;
        if n.camera.is_some() {
            return Err(unsupported(
                "nodes",
                "camera nodes are not part of this profile",
            ));
        }
    }
    let view = doc
        .buffer_views
        .get(image.buffer_view)
        .ok_or_else(|| texture_error(texture::INVALID))?;
    if view.target.is_some()
        || view.byte_stride.is_some()
        || doc
            .accessors
            .iter()
            .any(|a| a.buffer_view == Some(image.buffer_view))
    {
        return Err(texture_error(texture::INVALID));
    }
    // Document::validate already bounded every view against the declared BIN.
    let png = &bin[view.byte_offset..view.byte_offset + view.byte_length];
    texture::Budget::default()
        .charge(png)
        .map_err(texture_error)?;
    let materials = materials
        .into_iter()
        .map(surface)
        .collect::<Result<Vec<_>>>()?;
    Ok(PaintedAsset { png, materials })
}
