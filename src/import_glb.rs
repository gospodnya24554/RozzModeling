//! Self-contained glTF 2.0 geometry subset. Container and accessor rules:
//! https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html
use super::{error, too_large, Build, Result, MAX_OBJECTS, MAX_TRIANGLES, MAX_VERTICES};
use crate::{
    scene::Material,
    texture::{self, Binding, Fault, Image},
};
fn texture_error(e: Fault) -> super::ImportError {
    error(e.0, "textures", e.1)
}
use crate::tangent_normal as tangent;
use glam::{DMat3, DMat4, DQuat, DVec3, Vec2, Vec3, Vec4};
use serde::{de::IgnoredAny, Deserialize};
use std::{
    borrow::Cow,
    collections::{BTreeMap, HashSet},
};

#[path = "import_linear_color.rs"]
mod linear_color;
#[path = "import_gltf_text.rs"]
mod text;
#[path = "import_vertex_rgb.rs"]
mod vertex_rgb;

const MAX_JSON: usize = crate::glb::MAX_TEXT_METADATA;
const MAX_NODES: usize = 1024;
const MAX_TABLE: usize = 4096;

fn invalid(path: &str, why: &'static str) -> super::ImportError {
    error("invalid_glb", path, why)
}

fn unsupported(path: &str, why: &'static str) -> super::ImportError {
    error("unsupported_glb", path, why)
}

fn word(bytes: &[u8], at: usize) -> u32 {
    let mut data = [0; 4];
    data.copy_from_slice(&bytes[at..at + 4]);
    u32::from_le_bytes(data)
}

fn chunks<'a>(bytes: &'a [u8], build: &mut Build) -> Result<(&'a [u8], &'a [u8])> {
    if bytes.len() < 20
        || !bytes.starts_with(b"glTF")
        || word(bytes, 4) != 2
        || word(bytes, 8) as usize != bytes.len()
    {
        return Err(invalid(
            "header",
            "expected a complete binary glTF 2.0 container",
        ));
    }
    let mut json = None;
    let mut bin = None;
    let mut rest = &bytes[12..];
    let mut ordinal = 0;
    while !rest.is_empty() {
        if rest.len() < 8 {
            return Err(invalid("chunks", "truncated chunk header"));
        }
        let len = word(rest, 0) as usize;
        let contents = &rest[8..];
        if !len.is_multiple_of(4) || len > contents.len() {
            return Err(invalid("chunks", "unaligned or truncated chunk"));
        }
        let data = &contents[..len];
        match (&rest[4..8], ordinal) {
            (b"JSON", 0) if len != 0 && len <= MAX_JSON => json = Some(data),
            (b"JSON", 0) => return Err(invalid("JSON", "empty JSON or JSON over 2 MiB")),
            (b"BIN\0", 1) if len != 0 => bin = Some(data),
            (b"JSON" | b"BIN\0", _) | (_, 0) => {
                return Err(invalid(
                    "chunks",
                    "GLB needs a JSON chunk first and BIN second",
                ));
            }
            _ => build.warning("Unrecognized trailing GLB chunks were ignored."),
        }
        rest = &contents[len..];
        ordinal += 1;
    }
    Ok((
        json.ok_or_else(|| invalid("JSON", "missing JSON chunk"))?,
        bin.ok_or_else(|| invalid("BIN", "missing embedded geometry buffer"))?,
    ))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Document {
    asset: Asset,
    buffers: Vec<Buffer>,
    buffer_views: Vec<View>,
    accessors: Vec<Accessor>,
    meshes: Vec<Mesh>,
    nodes: Vec<Node>,
    #[serde(default)]
    scenes: Vec<Graph>,
    scene: Option<usize>,
    #[serde(default)]
    materials: Vec<Pbr>,
    #[serde(default)]
    extensions_required: Vec<IgnoredAny>,
    #[serde(default)]
    extensions_used: Vec<IgnoredAny>,
    #[serde(default)]
    skins: Vec<IgnoredAny>,
    #[serde(default)]
    animations: Vec<IgnoredAny>,
    #[serde(default)]
    images: Vec<GltfImage>,
    #[serde(default)]
    textures: Vec<GltfTexture>,
    #[serde(default)]
    samplers: Vec<Sampler>,
    #[serde(default)]
    cameras: Vec<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Asset {
    version: String,
    min_version: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Buffer {
    uri: Option<String>,
    byte_length: usize,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct View {
    buffer: usize,
    byte_length: usize,
    #[serde(default)]
    byte_offset: usize,
    byte_stride: Option<usize>,
    target: Option<u32>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Accessor {
    buffer_view: Option<usize>,
    #[serde(default)]
    byte_offset: usize,
    component_type: u32,
    #[serde(default)]
    normalized: bool,
    count: usize,
    #[serde(rename = "type")]
    shape: String,
    sparse: Option<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GltfImage {
    uri: Option<IgnoredAny>,
    mime_type: Option<String>,
    buffer_view: Option<usize>,
    extensions: Option<IgnoredAny>,
}
#[derive(Deserialize)]
struct GltfTexture {
    source: Option<usize>,
    sampler: Option<usize>,
    extensions: Option<IgnoredAny>,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Sampler {
    min_filter: Option<u32>,
    mag_filter: Option<u32>,
    wrap_s: Option<u32>,
    wrap_t: Option<u32>,
    extensions: Option<IgnoredAny>,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct TextureInfo {
    index: Option<usize>,
    tex_coord: Option<u32>,
    extensions: Option<IgnoredAny>,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct NormalTextureInfo {
    index: Option<usize>,
    tex_coord: Option<u32>,
    #[serde(default = "one")]
    scale: f32,
    extensions: Option<IgnoredAny>,
}
fn normal_texture_field<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<Option<NormalTextureInfo>, D::Error> {
    NormalTextureInfo::deserialize(d).map(Some)
}
#[derive(Deserialize)]
struct Mesh {
    name: Option<String>,
    primitives: Vec<Primitive>,
    weights: Option<IgnoredAny>,
}

#[derive(Deserialize)]
struct Primitive {
    attributes: BTreeMap<String, usize>,
    indices: Option<usize>,
    material: Option<usize>,
    mode: Option<u32>,
    targets: Option<IgnoredAny>,
}

#[derive(Deserialize)]
struct Node {
    name: Option<String>,
    mesh: Option<usize>,
    skin: Option<usize>,
    weights: Option<IgnoredAny>,
    #[serde(default)]
    children: Vec<usize>,
    matrix: Option<[f64; 16]>,
    translation: Option<[f64; 3]>,
    rotation: Option<[f64; 4]>,
    scale: Option<[f64; 3]>,
}

#[derive(Deserialize)]
struct Graph {
    #[serde(default)]
    nodes: Vec<usize>,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Pbr {
    extensions: Option<IgnoredAny>,
    #[serde(default)]
    pbr_metallic_roughness: Factors,
    #[serde(default, deserialize_with = "normal_texture_field")]
    normal_texture: Option<NormalTextureInfo>,
    occlusion_texture: Option<IgnoredAny>,
    emissive_texture: Option<IgnoredAny>,
    emissive_factor: Option<[f32; 3]>,
    alpha_mode: Option<String>,
    #[serde(default, deserialize_with = "texture::cutoff_field")]
    alpha_cutoff: Option<f32>,
    #[serde(default)]
    double_sided: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Factors {
    extensions: Option<IgnoredAny>,
    #[serde(default = "white")]
    base_color_factor: [f32; 4],
    #[serde(default = "one")]
    roughness_factor: f32,
    #[serde(default = "one")]
    metallic_factor: f32,
    base_color_texture: Option<TextureInfo>,
    #[serde(default, deserialize_with = "metallic_roughness_texture_field")]
    metallic_roughness_texture: Option<TextureInfo>,
}

fn metallic_roughness_texture_field<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<Option<TextureInfo>, D::Error> {
    TextureInfo::deserialize(d).map(Some)
}

const fn one() -> f32 {
    1.0
}
const fn white() -> [f32; 4] {
    [1.0; 4]
}

impl Default for Factors {
    fn default() -> Self {
        Self {
            extensions: None,
            base_color_factor: white(),
            roughness_factor: one(),
            metallic_factor: one(),
            base_color_texture: None,
            metallic_roughness_texture: None,
        }
    }
}

impl Pbr {
    fn mask_cutoff(&self) -> Result<Option<f32>> {
        match self.alpha_mode.as_deref() {
            None | Some("OPAQUE") => Ok(None),
            Some("MASK") if self.pbr_metallic_roughness.base_color_texture.is_some() => {
                let cutoff = self.alpha_cutoff.unwrap_or(0.5);
                if !texture::valid_alpha(
                    self.pbr_metallic_roughness.base_color_factor[3],
                    Some(cutoff),
                ) {
                    return Err(texture_error(texture::INVALID));
                }
                Ok(Some(cutoff))
            }
            _ => Err(texture_error(texture::UNSUPPORTED)),
        }
    }

    fn material(&self, build: &mut Build) -> Result<Material> {
        self.material_with_sides(build, false)
    }

    fn material_with_sides(
        &self,
        build: &mut Build,
        preserve_double_sided: bool,
    ) -> Result<Material> {
        let f = &self.pbr_metallic_roughness;
        if self.normal_texture.is_some()
            && self
                .alpha_mode
                .as_deref()
                .is_some_and(|a| !matches!(a, "OPAQUE" | "MASK"))
        {
            return Err(texture_error(texture::NORMAL_PROFILE));
        }
        let mapped = f.metallic_roughness_texture.is_some();
        if mapped && self.alpha_mode.as_deref().is_some_and(|a| a != "OPAQUE") {
            return Err(texture_error(texture::METALLIC_ROUGHNESS_PROFILE));
        }
        if self.occlusion_texture.is_some()
            || self.emissive_texture.is_some()
            || self.extensions.is_some()
            || f.extensions.is_some()
            || self.emissive_factor.is_some_and(|c| c != [0.; 3])
            || (self.double_sided && !preserve_double_sided)
        {
            return Err(texture_error(texture::UNSUPPORTED));
        }
        if !f
            .base_color_factor
            .into_iter()
            .chain([f.metallic_factor, f.roughness_factor])
            .all(|v| (0.0..=1.0).contains(&v))
        {
            return Err(invalid(
                "material",
                "PBR factors must be finite and in [0, 1]",
            ));
        }
        if !mapped && f.roughness_factor < 0.04 {
            build.warning("GLB roughness below 0.04 was raised to the scene's 0.04 minimum.");
        }
        let [r, g, b, _] = f.base_color_factor;
        Ok(Material {
            base_color: Vec3::new(r, g, b),
            roughness: if mapped {
                f.roughness_factor
            } else {
                f.roughness_factor.max(0.04)
            },
            metallic: f.metallic_factor,
        })
    }
}

impl Node {
    fn local(&self) -> Result<DMat4> {
        let matrix = if let Some(m) = self.matrix {
            if self.translation.is_some()
                || self.rotation.is_some()
                || self.scale.is_some()
                || m[3] != 0.
                || m[7] != 0.
                || m[11] != 0.
                || m[15] != 1.
            {
                return Err(invalid(
                    "nodes",
                    "expected an affine matrix or TRS, never both",
                ));
            }
            DMat4::from_cols_array(&m)
        } else {
            let rotation = DQuat::from_array(self.rotation.unwrap_or([0., 0., 0., 1.]));
            if !rotation.is_finite() || (rotation.length_squared() - 1.).abs() > 1e-4 {
                return Err(invalid("nodes.rotation", "expected a unit XYZW quaternion"));
            }
            DMat4::from_scale_rotation_translation(
                DVec3::from_array(self.scale.unwrap_or([1.; 3])),
                rotation.normalize(),
                DVec3::from_array(self.translation.unwrap_or([0.; 3])),
            )
        };
        let det = matrix.determinant();
        if !matrix.is_finite() || !det.is_finite() || det == 0. {
            return Err(invalid("nodes", "expected a finite nonsingular transform"));
        }
        Ok(matrix)
    }
}

const KHR_TEXTURE_TRANSFORM: &str = "KHR_texture_transform";
const UV_BAKED: &str =
    "KHR_texture_transform was baked into UV0; texture transform metadata was not retained.";
const MAX_BAKED_UV: f64 = 128.0;

fn unsupported_transform(why: &'static str) -> super::ImportError {
    error("unsupported_texture_transform", KHR_TEXTURE_TRANSFORM, why)
}

// Keep the ordinary parser's IgnoredAny behavior. Only the explicit binary
// profile inspects this small typed overlay, borrowing original JSON spans.
type Raw = serde_json::value::RawValue;

fn present<'de, D, T>(d: D) -> std::result::Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(d).map(Some)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct BakeMetadata<'a> {
    #[serde(borrow, default, deserialize_with = "present")]
    extensions_used: Option<&'a Raw>,
    #[serde(borrow, default, deserialize_with = "present")]
    extensions_required: Option<&'a Raw>,
    #[serde(borrow, default, deserialize_with = "present")]
    extensions: Option<&'a Raw>,
    #[serde(borrow, default)]
    materials: Vec<BakeMaterial<'a>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct BakeMaterial<'a> {
    #[serde(borrow)]
    pbr_metallic_roughness: Option<BakeFactors<'a>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct BakeFactors<'a> {
    #[serde(borrow)]
    base_color_texture: Option<BakeTexture<'a>>,
}

#[derive(Deserialize)]
struct BakeTexture<'a> {
    #[serde(borrow, default, deserialize_with = "present")]
    extensions: Option<&'a Raw>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BakeExtensions {
    #[serde(rename = "KHR_texture_transform")]
    transform: AuthoredUvTransform,
}

#[derive(Clone, Copy, Default)]
struct UvNumber(f64);

impl<'de> Deserialize<'de> for UvNumber {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        // Parse the original decimal directly to a finite f64.
        let token = <&Raw>::deserialize(d)?;
        token
            .get()
            .parse::<f64>()
            .ok()
            .filter(|value| value.is_finite())
            .map(Self)
            .ok_or_else(|| serde::de::Error::custom("expected a finite number"))
    }
}

fn unit_uv() -> [UvNumber; 2] {
    [UvNumber(1.0); 2]
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AuthoredUvTransform {
    #[serde(default)]
    offset: [UvNumber; 2],
    #[serde(default = "unit_uv")]
    scale: [UvNumber; 2],
    #[serde(default)]
    rotation: UvNumber,
    #[serde(default, deserialize_with = "present")]
    tex_coord: Option<u32>,
}

#[derive(Clone, Copy)]
struct UvTransform {
    offset: [f64; 2],
    scale: [f64; 2],
    sin: f64,
    cos: f64,
    identity: bool,
}

impl UvTransform {
    fn bake(self, uv: Vec2) -> Result<Vec2> {
        let [u, v] = uv.to_array().map(f64::from);
        let [u, v] = if self.identity {
            [u, v] // Retain original signed zero for an exact identity.
        } else {
            // Khronos: T * R * S on glTF's UV, with v=0 at the PNG top.
            // REPEAT applies in the sampler, after interpolation, not here.
            let [x, y] = [self.scale[0] * u, self.scale[1] * v];
            [
                self.cos * x - self.sin * y + self.offset[0],
                self.sin * x + self.cos * y + self.offset[1],
            ]
        };
        if ![u, v].into_iter().all(|n| n.abs() <= MAX_BAKED_UV) {
            return Err(unsupported_transform(
                "baked UV0 must be finite and in [-128,128]",
            ));
        }
        Ok(Vec2::new(u as f32, v as f32))
    }
}

fn only_texture_transform(list: &Raw) -> bool {
    serde_json::from_str::<[String; 1]>(list.get())
        .is_ok_and(|[name]| name == KHR_TEXTURE_TRANSFORM)
}

// Reject extension dictionaries anywhere except the explicitly claimed
// base-color TextureInfo slots. Ignore extras (arbitrary user metadata), and
// walk the bounded JSON without materializing another document tree.
struct ExtensionUses(usize);

#[derive(Deserialize)]
#[serde(field_identifier, rename_all = "snake_case")]
enum ExtensionProperty {
    Extensions,
    Extras,
    #[serde(other)]
    Other,
}

impl<'de> Deserialize<'de> for ExtensionUses {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        use serde::de::{Error, MapAccess, SeqAccess, Visitor};
        struct Count;
        impl<'de> Visitor<'de> for Count {
            type Value = ExtensionUses;

            fn expecting(&self, out: &mut std::fmt::Formatter) -> std::fmt::Result {
                out.write_str("bounded glTF JSON")
            }
            fn visit_bool<E: Error>(self, _: bool) -> std::result::Result<Self::Value, E> {
                Ok(ExtensionUses(0))
            }
            fn visit_i64<E: Error>(self, _: i64) -> std::result::Result<Self::Value, E> {
                Ok(ExtensionUses(0))
            }
            fn visit_u64<E: Error>(self, _: u64) -> std::result::Result<Self::Value, E> {
                Ok(ExtensionUses(0))
            }
            fn visit_f64<E: Error>(self, _: f64) -> std::result::Result<Self::Value, E> {
                Ok(ExtensionUses(0))
            }
            fn visit_str<E: Error>(self, _: &str) -> std::result::Result<Self::Value, E> {
                Ok(ExtensionUses(0))
            }
            fn visit_unit<E: Error>(self) -> std::result::Result<Self::Value, E> {
                Ok(ExtensionUses(0))
            }
            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut a: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut count = 0;
                while let Some(ExtensionUses(next)) = a.next_element()? {
                    count += next;
                }
                Ok(ExtensionUses(count))
            }
            fn visit_map<A: MapAccess<'de>>(
                self,
                mut a: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut count = 0;
                while let Some(field) = a.next_key()? {
                    match field {
                        ExtensionProperty::Extensions => {
                            a.next_value::<IgnoredAny>()?;
                            count += 1;
                        }
                        ExtensionProperty::Extras => {
                            a.next_value::<IgnoredAny>()?;
                        }
                        ExtensionProperty::Other => count += a.next_value::<ExtensionUses>()?.0,
                    }
                }
                Ok(ExtensionUses(count))
            }
        }
        d.deserialize_any(Count)
    }
}

fn bake_profile(json: &[u8], doc: &Document) -> Result<Vec<Option<UvTransform>>> {
    let extra: BakeMetadata<'_> = serde_json::from_slice(json)
        .map_err(|_| unsupported_transform("expected a declared base-color texture transform"))?;
    if !extra.extensions_used.is_some_and(only_texture_transform)
        || extra
            .extensions_required
            .is_some_and(|r| !only_texture_transform(r))
        || extra.extensions.is_some()
    {
        return Err(unsupported_transform(
            "declare only KHR_texture_transform in extensionsUsed and optionally extensionsRequired",
        ));
    }
    debug_assert_eq!(extra.materials.len(), doc.materials.len());
    let transforms = extra
        .materials
        .into_iter()
        .zip(&doc.materials)
        .map(|(meta, m)| {
            let f = &m.pbr_metallic_roughness;
            if m.normal_texture.as_ref().is_some_and(|i| i.extensions.is_some())
                || f.metallic_roughness_texture.as_ref().is_some_and(|i| i.extensions.is_some())
            {
                return Err(unsupported_transform(
                    "texture transforms are supported only on baseColorTexture",
                ));
            }
            let Some(payload) = meta
                .pbr_metallic_roughness
                .and_then(|p| p.base_color_texture)
                .and_then(|b| b.extensions)
            else {
                return Ok(None);
            };
            let BakeExtensions { transform } = serde_json::from_str(payload.get()).map_err(|_| {
                unsupported_transform("expected only a valid KHR_texture_transform on baseColorTexture")
            })?;
            let base = f.base_color_texture.as_ref().expect("same parsed material");
            if base.tex_coord.unwrap_or(0) != 0 || transform.tex_coord.unwrap_or(0) != 0 {
                return Err(unsupported_transform("both texture coordinate selectors must use UV0"));
            }
            if m.alpha_mode.as_deref().is_some_and(|v| v != "OPAQUE")
                || m.alpha_cutoff.is_some()
                || m.normal_texture.is_some()
                || f.metallic_roughness_texture.is_some()
                || m.occlusion_texture.is_some()
                || m.emissive_texture.is_some()
                || m.emissive_factor.is_some_and(|v| v != [0.0; 3])
                || m.extensions.is_some()
                || f.extensions.is_some()
                || m.double_sided
                || f.roughness_factor < 0.04
            {
                return Err(unsupported_transform(
                    "affected material must be plain single-sided OPAQUE with only a base-color map",
                ));
            }
            let sampler = base
                .index
                .and_then(|i| doc.textures.get(i))
                .and_then(|texture| texture.sampler)
                .and_then(|i| doc.samplers.get(i))
                .ok_or_else(|| unsupported_transform("base color needs an explicit nearest/repeat sampler"))?;
            if sampler.min_filter != Some(9728)
                || sampler.mag_filter != Some(9728)
                || sampler.wrap_s.is_some_and(|w| w != 10497)
                || sampler.wrap_t.is_some_and(|w| w != 10497)
            {
                return Err(unsupported_transform("base color needs an explicit nearest/repeat sampler"));
            }
            let offset = transform.offset.map(|n| n.0);
            let scale = transform.scale.map(|n| n.0);
            let (sin, cos) = transform.rotation.0.sin_cos();
            Ok(Some(UvTransform {
                offset,
                scale,
                sin,
                cos,
                identity: offset == [0.0; 2] && scale == [1.0; 2] && transform.rotation.0 == 0.0,
            }))
        })
        .collect::<Result<Vec<_>>>()?;
    let uses: ExtensionUses = serde_json::from_slice(json)
        .map_err(|_| unsupported_transform("cannot inspect extension use sites"))?;
    if uses.0 != transforms.iter().flatten().count() {
        return Err(unsupported_transform(
            "extension objects are only supported on the selected base-color texture role",
        ));
    }
    Ok(transforms)
}

struct Span<'a> {
    bytes: &'a [u8],
    stride: usize,
    width: usize,
    count: usize,
}

impl<'a> Span<'a> {
    fn checked(
        asset: &'a [u8],
        a: &Accessor,
        view: &View,
        width: usize,
        positions: bool,
        field: &str,
    ) -> Result<Self> {
        let component_alignment = match a.component_type {
            5121 => 1,
            5123 => 2,
            _ => 4,
        };
        let accessor_alignment = if positions { 4 } else { component_alignment };
        let stride = view.byte_stride.unwrap_or(width);
        let capacity = if positions {
            MAX_VERTICES
        } else {
            MAX_TRIANGLES * 3
        };
        if a.count == 0
            || a.count > capacity
            || positions && !stride.is_multiple_of(4)
            || !a.byte_offset.is_multiple_of(accessor_alignment)
            || !view.byte_offset.is_multiple_of(component_alignment)
            || stride < width
            || (positions && view.target.is_some_and(|v| v != 34962))
            || (!positions
                && (view.byte_stride.is_some() || view.target.is_some_and(|v| v != 34963)))
        {
            return Err(invalid(
                field,
                "invalid count, alignment, buffer target, stride or normalization",
            ));
        }
        let used = (a.count - 1)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(width))
            .ok_or_else(|| invalid(field, "accessor size overflow"))?;
        let end = a
            .byte_offset
            .checked_add(used)
            .filter(|&n| n <= view.byte_length)
            .ok_or_else(|| invalid(field, "accessor exceeds its buffer view"))?;
        // Buffer view ranges were already validated against the BIN chunk.
        let bytes = &asset[view.byte_offset + a.byte_offset..view.byte_offset + end];
        Ok(Self {
            bytes,
            stride,
            width,
            count: a.count,
        })
    }

    fn index(&self, i: usize) -> u32 {
        let off = i * self.stride;
        match self.width {
            1 => self.bytes[off] as u32,
            2 => u16::from_le_bytes([self.bytes[off], self.bytes[off + 1]]) as u32,
            _ => word(self.bytes, off),
        }
    }

    fn uv(&self, i: usize) -> Vec2 {
        let off = i * self.stride;
        let pair = match self.width {
            2 => [off, off + 1].map(|at| self.bytes[at] as f32 / 255.),
            4 => [off, off + 2]
                .map(|at| u16::from_le_bytes([self.bytes[at], self.bytes[at + 1]]) as f32 / 65535.),
            _ => [off, off + 4].map(|at| f32::from_bits(word(self.bytes, at))),
        };
        Vec2::from_array(pair)
    }

    fn vec3(&self, i: usize) -> Vec3 {
        let off = i * self.stride;
        Vec3::from_array([off, off + 4, off + 8].map(|at| f32::from_bits(word(self.bytes, at))))
    }
    fn vec4(&self, i: usize) -> Vec4 {
        let off = i * self.stride;
        Vec4::from_array(
            [off, off + 4, off + 8, off + 12].map(|at| f32::from_bits(word(self.bytes, at))),
        )
    }
}

impl Document {
    fn span<'a>(&self, asset: &'a [u8], id: usize, shape: &str) -> Result<Span<'a>> {
        let positions = shape != "SCALAR";
        let field = if positions { "attributes" } else { "indices" };
        let a = self
            .accessors
            .get(id)
            .ok_or_else(|| invalid(field, "accessor index is out of range"))?;
        let view = a
            .buffer_view
            .and_then(|i| self.buffer_views.get(i))
            .ok_or_else(|| invalid(field, "accessor requires an embedded buffer view"))?;
        let width = match (shape, a.shape.as_str(), a.component_type, a.normalized) {
            ("VEC3", "VEC3", 5126, false) => 12,
            ("VEC4", "VEC4", 5126, false) => 16,
            ("VEC2", "VEC2", 5126, false) => 8,
            ("VEC2", "VEC2", 5121, true) => 2,
            ("VEC2", "VEC2", 5123, true) => 4,
            ("SCALAR", "SCALAR", 5121, false) => 1,
            ("SCALAR", "SCALAR", 5123, false) => 2,
            ("SCALAR", "SCALAR", 5125, false) => 4,
            _ => {
                return Err(unsupported(
                    field,
                    "unsupported accessor shape, component or normalization",
                ))
            }
        };
        Span::checked(asset, a, view, width, positions, field)
    }

    fn validate<'a>(
        &self,
        bin: &'a [u8],
        build: &mut Build,
        textual: bool,
        bake: bool,
    ) -> Result<&'a [u8]> {
        if self.asset.version != "2.0"
            || self
                .asset
                .min_version
                .as_deref()
                .is_some_and(|v| v != "2.0")
        {
            return Err(unsupported(
                "asset.version",
                "only glTF 2.0 assets are supported",
            ));
        }
        if (!bake && !self.extensions_required.is_empty())
            || !self.animations.is_empty()
            || !self.skins.is_empty()
        {
            return Err(unsupported(
                "asset",
                "required extensions, animation and skinning cannot be imported",
            ));
        }
        if !bake && !self.extensions_used.is_empty() {
            build.warning(if textual {
                "Optional glTF extensions were ignored; only their core fallback is used."
            } else {
                "Optional GLB extensions were ignored; only their core glTF fallback is used."
            });
        }
        if !self.cameras.is_empty() {
            build.warning(if textual {
                "glTF cameras were not imported; the scene camera was retained."
            } else {
                "GLB cameras were not imported; the scene camera was retained."
            });
        }
        let expected_uri = textual.then_some("");
        if self.buffers.len() != 1 || self.buffers[0].uri.as_deref() != expected_uri {
            return Err(unsupported(
                "buffers",
                "expected one embedded binary buffer without a URI",
            ));
        }
        // At most three zero bytes are allowed beyond the buffer in the BIN chunk.
        let length = self.buffers[0].byte_length;
        let pad = bin
            .get(length..)
            .ok_or_else(|| invalid("buffers", "buffer length exceeds BIN data"))?;
        if length == 0
            || (textual && !pad.is_empty())
            || pad.len() > 3
            || pad.iter().any(|&b| b != 0)
        {
            return Err(invalid(
                "BIN",
                "invalid embedded buffer length or binary padding",
            ));
        }
        if self.nodes.len() > MAX_NODES
            || self.meshes.len() > MAX_OBJECTS
            || self.materials.len() > MAX_OBJECTS
            || self.scenes.len() > 32
            || self.buffer_views.len() > MAX_TABLE
            || self.accessors.len() > MAX_TABLE
        {
            return Err(too_large("asset tables"));
        }
        if self.accessors.iter().any(|a| a.sparse.is_some()) {
            return Err(unsupported(
                "accessors.sparse",
                "sparse accessors are not supported",
            ));
        }
        for view in &self.buffer_views {
            if view.buffer != 0
                || view.byte_length == 0
                || view
                    .byte_offset
                    .checked_add(view.byte_length)
                    .is_none_or(|end| end > length)
                || view
                    .byte_stride
                    .is_some_and(|s| !(4..=252).contains(&s) || s % 4 != 0)
            {
                return Err(invalid(
                    "bufferViews",
                    "buffer view lies outside BIN or has an invalid stride",
                ));
            }
        }
        Ok(&bin[..length])
    }

    /// Only call after sampler/texture index and role checks. A samplerless
    /// binding can reach this point solely through the unchanged legacy reader.
    fn color_filter(&self, binding: &GltfTexture) -> texture::BaseColorFilter {
        if binding
            .sampler
            .and_then(|i| self.samplers.get(i))
            .is_some_and(|s| s.mag_filter == Some(9729))
        {
            texture::BaseColorFilter::Linear
        } else {
            texture::BaseColorFilter::Nearest
        }
    }

    fn prepare_images(
        &self,
        asset: &[u8],
        build: &mut Build,
        transforms: &[Option<UvTransform>],
        keep_linear: bool,
    ) -> Result<usize> {
        let base = build.images.len();
        if base + self.images.len() > texture::MAX_IMAGES
            || self.textures.len() > texture::MAX_IMAGES * if keep_linear { 2 } else { 1 }
            || self.samplers.len() > texture::MAX_IMAGES
        {
            return Err(texture_error(texture::BUDGET));
        }
        let mut budget = texture::Budget::default();
        for existing in &build.images {
            budget.charge(existing.bytes()).map_err(texture_error)?;
        }
        let mut contents = Vec::with_capacity(self.images.len());
        for i in &self.images {
            if i.uri.is_some()
                || i.mime_type.as_deref() != Some("image/png")
                || i.extensions.is_some()
            {
                return Err(texture_error(texture::UNSUPPORTED));
            }
            let idx = i
                .buffer_view
                .ok_or_else(|| texture_error(texture::INVALID))?;
            let v = self
                .buffer_views
                .get(idx)
                .ok_or_else(|| texture_error(texture::INVALID))?;
            if v.byte_stride.is_some()
                || v.target.is_some()
                || self.accessors.iter().any(|a| a.buffer_view == Some(idx))
            {
                return Err(texture_error(texture::INVALID));
            }
            // All bufferView ranges were validated against the declared BIN span.
            let slice = &asset[v.byte_offset..v.byte_offset + v.byte_length];
            budget.charge(slice).map_err(texture_error)?;
            contents.push(slice);
        }
        for s in &self.samplers {
            if keep_linear {
                // No implementation-selected defaults, mixed magnification/minification,
                // mip levels, transforms or non-repeat wrapping in the new profile.
                if !matches!(
                    (s.min_filter, s.mag_filter),
                    (Some(9728), Some(9728)) | (Some(9729), Some(9729))
                ) || s.wrap_s.is_some_and(|w| w != 10497)
                    || s.wrap_t.is_some_and(|w| w != 10497)
                    || s.extensions.is_some()
                {
                    return Err(texture_error(texture::LINEAR_PROFILE));
                }
                continue;
            }
            if s.min_filter.is_some_and(|x| x != 9728)
                || s.mag_filter.is_some_and(|x| x != 9728)
                || s.wrap_s.is_some_and(|x| x != 10497)
                || s.wrap_t.is_some_and(|x| x != 10497)
                || s.extensions.is_some()
            {
                return Err(texture_error(texture::UNSUPPORTED));
            }
        }
        for t in &self.textures {
            if keep_linear && t.sampler.is_none() {
                return Err(texture_error(texture::LINEAR_PROFILE));
            }
            if t.extensions.is_some() {
                return Err(texture_error(texture::UNSUPPORTED));
            }
            if t.source.is_none_or(|x| x >= self.images.len())
                || t.sampler.is_some_and(|x| x >= self.samplers.len())
            {
                return Err(texture_error(texture::INVALID));
            }
        }
        let mut masks = [false; texture::MAX_IMAGES];
        let mut normals = [false; texture::MAX_IMAGES];
        for (index, material) in self.materials.iter().enumerate() {
            material.material(build)?;
            let cutoff = material.mask_cutoff()?;
            if let Some(b) = &material.pbr_metallic_roughness.base_color_texture {
                let baked = transforms.get(index).copied().flatten().is_some();
                if b.tex_coord.unwrap_or(0) != 0 || (b.extensions.is_some() && !baked) {
                    return Err(texture_error(texture::UNSUPPORTED));
                }
                let binding = b
                    .index
                    .and_then(|i| self.textures.get(i))
                    .ok_or_else(|| texture_error(texture::INVALID))?;
                if !self.color_filter(binding).is_nearest()
                    && (cutoff.is_some()
                        || material.alpha_cutoff.is_some()
                        || material.normal_texture.is_some()
                        || material
                            .pbr_metallic_roughness
                            .metallic_roughness_texture
                            .is_some())
                {
                    return Err(texture_error(texture::LINEAR_PROFILE));
                }
                if cutoff.is_some() {
                    masks[binding.source.unwrap()] = true;
                }
            }
            if let Some(b) = &material.pbr_metallic_roughness.metallic_roughness_texture {
                if b.tex_coord.unwrap_or(0) != 0 || b.extensions.is_some() {
                    return Err(texture_error(texture::METALLIC_ROUGHNESS_PROFILE));
                }
                let binding = b
                    .index
                    .and_then(|i| self.textures.get(i))
                    .ok_or_else(|| texture_error(texture::INVALID))?;
                if !self.color_filter(binding).is_nearest() {
                    return Err(texture_error(texture::LINEAR_PROFILE));
                }
            }
            if let Some(b) = &material.normal_texture {
                if b.tex_coord.unwrap_or(0) != 0
                    || b.extensions.is_some()
                    || tangent::Scale::new(b.scale).is_err()
                {
                    return Err(texture_error(texture::NORMAL_PROFILE));
                }
                let binding = b
                    .index
                    .and_then(|i| self.textures.get(i))
                    .ok_or_else(|| texture_error(texture::INVALID))?;
                if !self.color_filter(binding).is_nearest() {
                    return Err(texture_error(texture::LINEAR_PROFILE));
                }
                normals[binding.source.expect("validated source")] = true;
            }
        }
        for (i, bytes) in contents.into_iter().enumerate() {
            let image = Image::new(bytes.into()).map_err(texture_error)?;
            image.validate_role(masks[i]).map_err(texture_error)?;
            if normals[i] {
                image.validate_normal_role().map_err(texture_error)?;
            }
            build.images.push(image);
        }
        Ok(base)
    }

    fn flatten(
        &self,
        asset: &[u8],
        build: &mut Build,
        transforms: &[Option<UvTransform>],
        keep_linear: bool,
    ) -> Result<()> {
        let image_base = self.prepare_images(asset, build, transforms, keep_linear)?;
        let mut has_parent = vec![false; self.nodes.len()];
        let mut locals = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            if node.skin.is_some() || node.weights.is_some() {
                return Err(unsupported(
                    "nodes",
                    "skinned or morph-target nodes are not supported",
                ));
            }
            if node.mesh.is_some_and(|i| i >= self.meshes.len()) {
                return Err(invalid("nodes.mesh", "mesh index is out of range"));
            }
            for &child in &node.children {
                let assigned = has_parent
                    .get_mut(child)
                    .ok_or_else(|| invalid("nodes.children", "child index is out of range"))?;
                if std::mem::replace(assigned, true) {
                    return Err(invalid("nodes.children", "node has multiple parents"));
                }
            }
            locals.push(node.local()?);
        }
        let roots: Vec<_> = (0..has_parent.len()).filter(|&i| !has_parent[i]).collect();
        // A forest traversal with unique parentage can only miss a node if it
        // belongs to a cycle; detect cycles even in an unselected scene.
        let mut stack = roots.clone();
        let mut seen = 0;
        while let Some(i) = stack.pop() {
            seen += 1;
            stack.extend_from_slice(&self.nodes[i].children);
        }
        if seen != self.nodes.len() {
            return Err(invalid("nodes", "node hierarchy contains a cycle"));
        }
        for scene in &self.scenes {
            let mut selected = HashSet::with_capacity(scene.nodes.len().min(MAX_NODES));
            for &i in &scene.nodes {
                if has_parent.get(i) != Some(&false) || !selected.insert(i) {
                    return Err(invalid(
                        "scenes.nodes",
                        "scene roots must be distinct parentless nodes",
                    ));
                }
            }
        }
        let active = if self.scenes.is_empty() && self.scene.is_none() {
            build.warning("GLB has no scene list; all root nodes were imported.");
            roots.as_slice()
        } else {
            if self.scenes.len() > 1 {
                build.warning(
                    "Only the selected GLB scene was imported (first scene if unspecified).",
                );
            }
            &self
                .scenes
                .get(self.scene.unwrap_or(0))
                .ok_or_else(|| invalid("scene", "selected scene index is out of range"))?
                .nodes
        };
        let mut stack: Vec<_> = active.iter().rev().map(|&i| (i, DMat4::IDENTITY)).collect();
        while let Some((i, parent)) = stack.pop() {
            let node = &self.nodes[i];
            let global = parent * locals[i];
            let det = global.determinant();
            if !global.is_finite() || !det.is_finite() || det == 0. {
                return Err(invalid(
                    "nodes",
                    "global transform is singular or nonfinite",
                ));
            }
            if let Some(index) = node.mesh {
                let mesh = &self.meshes[index];
                if mesh.weights.is_some() {
                    return Err(unsupported(
                        "meshes.weights",
                        "morph targets are not supported",
                    ));
                }
                if mesh.primitives.is_empty() {
                    return Err(invalid("meshes.primitives", "mesh has no primitives"));
                }
                let name = node
                    .name
                    .as_deref()
                    .or(mesh.name.as_deref())
                    .unwrap_or("mesh");
                for p in &mesh.primitives {
                    let transform = p
                        .material
                        .and_then(|i| transforms.get(i).copied().flatten());
                    self.primitive(asset, p, name, global, (image_base, transform), build)?;
                }
            }
            stack.extend(node.children.iter().rev().map(|&child| (child, global)));
        }
        Ok(())
    }

    fn primitive(
        &self,
        asset: &[u8],
        p: &Primitive,
        name: &str,
        world: DMat4,
        (image_base, transform): (usize, Option<UvTransform>),
        build: &mut Build,
    ) -> Result<()> {
        if p.targets.is_some() {
            return Err(unsupported(
                "primitives.targets",
                "morph targets are not supported",
            ));
        }
        let source = self.span(
            asset,
            *p.attributes
                .get("POSITION")
                .ok_or_else(|| invalid("primitives.attributes", "POSITION accessor is required"))?,
            "VEC3",
        )?;
        let authored = if let Some(&normal) = p.attributes.get("NORMAL") {
            let normals = self.span(asset, normal, "VEC3")?;
            if normals.count != source.count
                || (0..normals.count).any(|i| !normals.vec3(i).is_normalized())
            {
                return Err(invalid(
                    "NORMAL",
                    "normal count must match positions and normals must be finite unit vectors",
                ));
            }
            Some(normals)
        } else {
            None
        };
        let flat = authored.is_none();
        let uv_source = p
            .attributes
            .get("TEXCOORD_0")
            .map(|&id| self.span(asset, id, "VEC2"))
            .transpose()?;
        if transform.is_some()
            && (uv_source.as_ref().is_none_or(|uv| uv.width != 8)
                || p.attributes
                    .keys()
                    .any(|name| name.starts_with("TEXCOORD_") && name != "TEXCOORD_0")
                || p.attributes.contains_key("TANGENT")
                || p.attributes.contains_key("COLOR_0"))
        {
            return Err(unsupported_transform(
                "affected primitive needs only authored FLOAT TEXCOORD_0 without vertex colors or tangents",
            ));
        }
        if let Some(uv) = &uv_source {
            if uv.count != source.count || (0..uv.count).any(|i| !uv.uv(i).is_finite()) {
                return Err(invalid(
                    "TEXCOORD_0",
                    "expected finite pairs parallel to POSITION",
                ));
            }
        }
        let normal_info = p
            .material
            .and_then(|i| self.materials.get(i))
            .and_then(|m| m.normal_texture.as_ref());
        let tangent_source = if normal_info.is_some() {
            if authored.is_none()
                || uv_source.is_none()
                || p.mode.unwrap_or(4) != 4
                || p.attributes.contains_key("COLOR_0")
            {
                return Err(texture_error(texture::NORMAL_PROFILE));
            }
            let id = p
                .attributes
                .get("TANGENT")
                .ok_or_else(|| texture_error(texture::NORMAL_PROFILE))?;
            let span = self.span(asset, *id, "VEC4")?;
            if span.count != source.count {
                return Err(invalid(
                    "TANGENT",
                    "expected float4 vectors parallel to POSITION",
                ));
            }
            if span.count > texture::MAX_TANGENT_VERTICES {
                return Err(texture_error(texture::NORMAL_COUNT));
            }
            let linear = DMat3::from_cols(
                world.x_axis.truncate(),
                world.y_axis.truncate(),
                world.z_axis.truncate(),
            );
            let transform = tangent::Transform::from_linear(linear)
                .map_err(|_| texture_error(texture::NORMAL_PROFILE))?;
            Some((span, transform))
        } else {
            None
        };
        for (attr, &id) in &p.attributes {
            match attr.as_str() {
                "POSITION" | "NORMAL" | "TEXCOORD_0" => continue,
                "TANGENT" if normal_info.is_some() => continue,
                a if a.starts_with("JOINTS_") || a.starts_with("WEIGHTS_") => {
                    return Err(unsupported("attributes", "skinning attributes are not supported"));
                }
                _ => build.warning("GLB vertex attributes other than position, normal and TEXCOORD_0 (such as extra UV sets, colors or tangents) were discarded."),
            }
            if self
                .accessors
                .get(id)
                .is_none_or(|a| a.count != source.count)
            {
                return Err(invalid(
                    "attributes",
                    "attribute accessor is missing or has the wrong count",
                ));
            }
        }
        let data = p
            .indices
            .map(|id| self.span(asset, id, "SCALAR"))
            .transpose()?;
        let count = data.as_ref().map_or(source.count, |s| s.count);
        let mode = p.mode.unwrap_or(4);
        let triangles = match mode {
            4 if count >= 3 && count % 3 == 0 => count / 3,
            5 | 6 if count >= 3 => count - 2,
            4..=6 => {
                return Err(invalid(
                    "indices",
                    "triangle topology has an invalid index count",
                ))
            }
            _ => {
                return Err(unsupported(
                    "primitives.mode",
                    "only triangle lists, strips and fans are supported",
                ))
            }
        };
        build.room(
            if flat { triangles * 3 } else { 0 },
            triangles,
            "primitives",
        )?;
        let mut used = vec![false; source.count];
        for i in 0..count {
            let value = if let Some(s) = &data {
                let v = s.index(i);
                let reserved = match s.width {
                    1 => u8::MAX as u32,
                    2 => u16::MAX as u32,
                    _ => u32::MAX,
                };
                if v == reserved {
                    return Err(invalid(
                        "indices",
                        "maximum component value is reserved in glTF",
                    ));
                }
                v as usize
            } else {
                i
            };
            if value >= source.count {
                return Err(invalid("indices", "index is outside POSITION accessor"));
            }
            used[value] = true;
        }
        let vertices = if flat {
            triangles * 3
        } else {
            used.iter().filter(|&&u| u).count()
        };
        build.room(vertices, triangles, "primitives")?;
        let mut left = DVec3::splat(f64::INFINITY);
        let mut right = DVec3::splat(f64::NEG_INFINITY);
        let mut transformed = Vec::with_capacity(source.count);
        for (i, &used) in used.iter().enumerate() {
            let p = world.transform_point3(source.vec3(i).as_dvec3());
            if !p.is_finite() {
                return Err(invalid(
                    "POSITION",
                    "nonfinite source position or transformed position",
                ));
            }
            if used {
                left = left.min(p);
                right = right.max(p);
            }
            transformed.push(p);
        }
        let limit = DVec3::splat(8192.);
        let min_origin = (right - limit).max(-limit);
        let max_origin = (left + limit).min(limit);
        if min_origin.cmpgt(max_origin).any() {
            return Err(invalid(
                "POSITION",
                "transformed geometry does not fit scene coordinates",
            ));
        }
        // Retain the node translation when possible; rebasing also preserves
        // positions exported in world space outside the local +/-8192 cube.
        let origin = world
            .w_axis
            .truncate()
            .clamp(min_origin, max_origin)
            .as_vec3();
        let anchor = origin.as_dvec3();
        let mirrored = world.determinant() < 0.;
        let needs_normal_transform = world.x_axis.truncate() != DVec3::X
            || world.y_axis.truncate() != DVec3::Y
            || world.z_axis.truncate() != DVec3::Z;
        let normal_matrix =
            (authored.is_some() && needs_normal_transform).then(|| world.inverse().transpose());
        let mut tangents = if tangent_source.is_some() {
            build.tangent_vertices = build
                .tangent_vertices
                .checked_add(vertices)
                .filter(|&n| n <= texture::MAX_TANGENT_VERTICES)
                .ok_or_else(|| texture_error(texture::NORMAL_COUNT))?;
            Vec::with_capacity(vertices)
        } else {
            Vec::new()
        };
        let mut normals = if flat {
            Vec::new()
        } else {
            Vec::with_capacity(vertices)
        };
        let mut uv = if uv_source.is_some() {
            Vec::with_capacity(vertices)
        } else {
            Vec::new()
        };
        let mut positions = Vec::with_capacity(vertices);
        let mut indices = Vec::with_capacity(triangles * 3);
        let mut remap = if flat {
            Vec::new()
        } else {
            vec![0; source.count]
        };
        if let Some(authored) = authored {
            for (i, &p) in transformed.iter().enumerate() {
                if used[i] {
                    remap[i] = positions.len() as u32;
                    positions.push((p - anchor).as_vec3());
                    let source_normal = authored.vec3(i);
                    let normal = if let Some((span, transform)) = &tangent_source {
                        let frame = tangent::Frame::authored(source_normal, span.vec4(i))
                            .and_then(|f| transform.apply(f))
                            .map_err(|_| texture_error(texture::NORMAL_PROFILE))?;
                        tangents.push(frame.tangent());
                        frame.normal()
                    } else if let Some(matrix) = normal_matrix {
                        let normal = matrix.transform_vector3(source_normal.as_dvec3());
                        // Scale out large/small magnitudes before normalization.
                        let scale = normal.abs().max_element();
                        (normal / scale)
                            .try_normalize()
                            .ok_or_else(|| {
                                invalid("NORMAL", "normal transform produced an invalid direction")
                            })?
                            .as_vec3()
                    } else {
                        source_normal
                    };
                    normals.push(normal);
                    if let Some(src) = &uv_source {
                        uv.push(src.uv(i));
                    }
                }
            }
        }
        // The entire span (or implicit 0..count) was validated above; the
        // immutable BIN still backs it. Replay in topology order without a
        // temporary usize per source element.
        let element = |i| data.as_ref().map_or(i, |span| span.index(i) as usize);
        for i in 0..triangles {
            let mut tri = match mode {
                4 => [element(3 * i), element(3 * i + 1), element(3 * i + 2)],
                5 if i % 2 == 1 => [element(i + 1), element(i), element(i + 2)],
                5 => [element(i), element(i + 1), element(i + 2)],
                _ => [element(0), element(i + 1), element(i + 2)],
            };
            if mirrored {
                tri.swap(1, 2);
            }
            for vertex in tri {
                if flat {
                    indices.push(positions.len() as u32);
                    positions.push((transformed[vertex] - anchor).as_vec3());
                    if let Some(src) = &uv_source {
                        uv.push(src.uv(vertex));
                    }
                } else {
                    indices.push(remap[vertex]);
                }
            }
        }
        let (material, binding, metallic_roughness_texture) = if let Some(index) = p.material {
            let m = self
                .materials
                .get(index)
                .ok_or_else(|| invalid("primitives.material", "material index is out of range"))?;
            let f = &m.pbr_metallic_roughness;
            let binding = if let Some(info) = &f.base_color_texture {
                if uv.is_empty() || p.attributes.contains_key("COLOR_0") {
                    return Err(texture_error(texture::UNSUPPORTED));
                }
                // All references were checked before the first image was decoded.
                let binding = &self.textures[info.index.unwrap()];
                let filter = self.color_filter(binding);
                if !filter.is_nearest()
                    && (p.mode.unwrap_or(4) != 4
                        || p.attributes.keys().any(|name| {
                            !matches!(name.as_str(), "POSITION" | "NORMAL" | "TEXCOORD_0")
                        }))
                {
                    return Err(texture_error(texture::LINEAR_PROFILE));
                }
                Some(Binding {
                    filter,
                    image: image_base + binding.source.unwrap(),
                    alpha_factor: f.base_color_factor[3],
                    alpha_cutoff: m.mask_cutoff()?,
                })
            } else {
                None
            };
            let metallic_roughness = if let Some(info) = &f.metallic_roughness_texture {
                if uv.is_empty() || p.attributes.contains_key("COLOR_0") {
                    return Err(texture_error(texture::METALLIC_ROUGHNESS_PROFILE));
                }
                Some(texture::MetallicRoughnessBinding {
                    image: image_base + self.textures[info.index.unwrap()].source.unwrap(),
                })
            } else {
                None
            };
            (m.material(build)?, binding, metallic_roughness)
        } else {
            (
                Material {
                    base_color: Vec3::ONE,
                    metallic: 1.,
                    roughness: 1.,
                },
                None,
                None,
            )
        };
        let normal_texture = if let Some(n) = normal_info {
            texture::validate_normal_frames(positions.len(), &indices, &tangents, |i| normals[i])
                .map_err(texture_error)?;
            Some(Box::new(texture::NormalBinding {
                image: image_base + self.textures[n.index.unwrap()].source.unwrap(),
                scale: n.scale,
                tangents: tangents.into(),
            }))
        } else {
            None
        };
        if let Some(transform) = transform {
            for pair in &mut uv {
                *pair = transform.bake(*pair)?;
            }
            build.warning(UV_BAKED);
        }
        build.mesh(name, origin, material, positions, indices, (normals, uv))?;
        let object = build.objects.last_mut().unwrap();
        object.base_color_texture = binding;
        object.normal_texture = normal_texture;
        object.metallic_roughness_texture = metallic_roughness_texture;
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Profile {
    Legacy,
    BakeUv,
    LinearColor,
}

pub(super) fn read_linear_base_color(bytes: &[u8], build: &mut Build) -> Result<()> {
    let (json, bin) = chunks(bytes, build)?;
    read_document(json, bin, build, false, Profile::LinearColor)
}

pub(super) fn read(bytes: &[u8], build: &mut Build) -> Result<()> {
    let (json, bin) = chunks(bytes, build)?;
    read_document(json, bin, build, false, Profile::Legacy)
}

pub(super) fn read_base_color_uv_transform(bytes: &[u8], build: &mut Build) -> Result<()> {
    let (json, bin) = chunks(bytes, build)?;
    read_document(json, bin, build, false, Profile::BakeUv)
}

pub(super) fn read_vertex_rgb(bytes: &[u8], build: &mut Build) -> Result<()> {
    vertex_rgb::read(bytes, build, true, false)
}

pub(super) fn read_double_sided(bytes: &[u8], build: &mut Build, vertex_rgb: bool) -> Result<()> {
    self::vertex_rgb::read(bytes, build, vertex_rgb, true)
}

pub(super) fn read_gltf(bytes: Cow<'_, [u8]>, build: &mut Build, keep_linear: bool) -> Result<()> {
    // The text envelope only unwraps one bounded inline buffer. The same
    // static material/texture admission used by binary GLB owns this opt-in.
    let (meta, bin) = text::decode(&bytes)?;
    // Neither sanitized buffer borrows the base64 input. On the file path,
    // keep the encoded source out of typed metadata/PNG/geometry construction.
    drop(bytes);
    let profile = if keep_linear {
        Profile::LinearColor
    } else {
        Profile::Legacy
    };
    read_document(&meta, &bin, build, true, profile).map_err(text::format_error)
}

fn read_document(
    json: &[u8],
    bin: &[u8],
    build: &mut Build,
    textual: bool,
    profile: Profile,
) -> Result<()> {
    let bake = profile == Profile::BakeUv;
    let keep_linear = profile == Profile::LinearColor;
    let doc: Document = serde_json::from_slice(json).map_err(|e| {
        error(
            "invalid_glb",
            "JSON",
            e.to_string().chars().take(240).collect::<String>(),
        )
    })?;
    if keep_linear && (!doc.extensions_used.is_empty() || !doc.extensions_required.is_empty()) {
        return Err(texture_error(texture::LINEAR_PROFILE));
    }
    let asset = doc.validate(bin, build, textual, bake)?;
    if keep_linear {
        if doc.samplers.len() > texture::MAX_IMAGES {
            return Err(texture_error(texture::BUDGET));
        }
        linear_color::declared_defaults(json)?;
    }
    let transforms = if bake {
        bake_profile(json, &doc)?
    } else {
        Vec::new()
    };
    doc.flatten(asset, build, &transforms, keep_linear)?;
    if keep_linear
        && !build
            .objects
            .iter()
            .any(|o| o.base_color_texture.is_some_and(|b| !b.filter.is_nearest()))
    {
        return Err(texture_error(texture::LINEAR_PROFILE));
    }
    if bake && !build.warnings.iter().any(|q| q == UV_BAKED) {
        return Err(unsupported_transform(
            "no supported transform is used by this scene",
        ));
    }
    Ok(())
}
