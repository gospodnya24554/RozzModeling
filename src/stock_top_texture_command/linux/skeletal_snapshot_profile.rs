//! Closed GLB profile for a static snapshot at one authored skeletal key.
#[path = "skeletal_playback_cache.rs"]
pub(super) mod playback_cache;

use crate::{
    error,
    import::ImportReport,
    scene::{packed_rgb, Geometry, Material, Object, Scene},
    Result, SceneError,
};
use glam::{DMat3, DMat4, DQuat, DVec3, DVec4, Vec3};
use serde::{
    de::{self, value::MapAccessDeserializer, DeserializeOwned, MapAccess, SeqAccess, Visitor},
    Deserialize, Deserializer, Serialize,
};
use serde_json::value::RawValue;
use std::{fmt, marker::PhantomData, ops::Deref, sync::Arc};

pub(super) const MAX_INPUT: usize = 4 * 1024 * 1024;
const MAX_JSON: usize = 128 * 1024;
const MAX_VERTICES: usize = 32_768;
const MAX_TRIANGLES: usize = 65_536;
const MAX_JOINTS: usize = 64;
const LEGACY_NODES: usize = MAX_JOINTS + 1;
const MAX_NODES: usize = MAX_JOINTS + 2;
const MAX_KEYS: usize = 256;
const MAX_TRACKS: usize = 2 * MAX_JOINTS;
const LEGACY_TABLE: usize = MAX_TRACKS + 7;
const MAX_TABLE: usize = MAX_TRACKS + 2 + 5 * 2;
// Source-only CPU playback profile. These are never used by native Scene,
// static snapshots, or the `.rig.scene.json` envelope's portable profile.
pub(in super::super) const DIRECT_MAX_INPUT: usize = 2 * 1024 * 1024;
const DIRECT_MAX_JOINTS: usize = 192;
const DIRECT_MAX_PARTS: usize = 48;
const DIRECT_MAX_NODES: usize = DIRECT_MAX_JOINTS + DIRECT_MAX_PARTS;
const DIRECT_MAX_ROOTS: usize = DIRECT_MAX_PARTS + 1;
const DIRECT_MAX_MATERIALS: usize = 24;
const DIRECT_MAX_TABLE: usize = 256;
const ROTATION_EPS: f64 = 1e-4;
const BIND_EPS: f64 = 2e-4;
const STRIDE_PATH: &str = "bufferViews.byteStride";

fn invalid(path: &str, why: impl fmt::Display) -> SceneError {
    error("invalid_skeletal_glb", path, why)
}
fn unsupported(path: &str, why: &'static str) -> SceneError {
    error("unsupported_skeletal_snapshot", path, why)
}
fn word(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(bytes[..4].try_into().expect("validated four-byte word"))
}
fn chunk<'a>(input: &'a [u8], tag: &[u8; 4], max: usize) -> Result<(&'a [u8], &'a [u8])> {
    let (header, bytes) = input
        .split_at_checked(8)
        .ok_or_else(|| invalid("chunks", "truncated GLB chunk header"))?;
    let len = word(header) as usize;
    if &header[4..] != tag || len == 0 || !len.is_multiple_of(4) || len > max {
        return Err(invalid("chunks", "expected bounded aligned JSON then BIN"));
    }
    bytes
        .split_at_checked(len)
        .ok_or_else(|| invalid("chunks", "truncated GLB chunk"))
}
fn chunks(bytes: &[u8], max_input: usize) -> Result<(&[u8], &[u8])> {
    let (header, rest) = bytes
        .split_at_checked(12)
        .ok_or_else(|| invalid("header", "truncated GLB header"))?;
    if bytes.len() > max_input
        || &header[..8] != b"glTF\x02\0\0\0"
        || word(&header[8..]) as usize != bytes.len()
    {
        return Err(invalid(
            "header",
            "expected one complete bounded GLB 2.0 container",
        ));
    }
    let (json, rest) = chunk(rest, b"JSON", MAX_JSON)?;
    let (bin, tail) = chunk(rest, b"BIN\0", max_input)?;
    if !tail.is_empty() {
        return Err(invalid("chunks", "unexpected data after BIN"));
    }
    Ok((json, bin))
}

// serde-derived structs accept positional arrays unless the JSON boundary
// explicitly selects map deserialization. Every GLB descriptor is a map.
#[derive(Deserialize)]
#[serde(bound(deserialize = "T: Deserialize<'de>"))]
struct Named<T>(#[serde(deserialize_with = "named")] T);
impl<T> Deref for Named<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}
fn named<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    input: D,
) -> std::result::Result<T, D::Error> {
    struct Object<T>(PhantomData<T>);
    impl<'de, T: Deserialize<'de>> Visitor<'de> for Object<T> {
        type Value = T;
        fn expecting(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
            out.write_str("a named GLB object")
        }
        fn visit_map<A: MapAccess<'de>>(self, map: A) -> std::result::Result<T, A::Error> {
            T::deserialize(MapAccessDeserializer::new(map))
        }
    }
    input.deserialize_map(Object(PhantomData))
}

// An optional GLB property can be absent, but null is not its declared type.
fn present<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    input: D,
) -> std::result::Result<Option<T>, D::Error> {
    T::deserialize(input).map(Some)
}

struct List<T, const N: usize>(Vec<T>);
impl<T, const N: usize> Default for List<T, N> {
    fn default() -> Self {
        Self(Vec::new())
    }
}
impl<T, const N: usize> Deref for List<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.0
    }
}
impl<'de, T: Deserialize<'de>, const N: usize> Deserialize<'de> for List<T, N> {
    fn deserialize<D: Deserializer<'de>>(input: D) -> std::result::Result<Self, D::Error> {
        struct Bounded<T, const N: usize>(PhantomData<T>);
        impl<'de, T: Deserialize<'de>, const N: usize> Visitor<'de> for Bounded<T, N> {
            type Value = List<T, N>;
            fn expecting(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(out, "a GLB array with at most {N} entries")
            }
            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut values = Vec::new();
                while values.len() < N {
                    let Some(value) = seq.next_element()? else {
                        return Ok(List(values));
                    };
                    values.push(value);
                }
                if seq.next_element::<de::IgnoredAny>()?.is_some() {
                    return Err(de::Error::custom(
                        "skeletal snapshot metadata count exceeds its bound",
                    ));
                }
                Ok(List(values))
            }
        }
        input.deserialize_seq(Bounded::<T, N>(PhantomData))
    }
}

type Objects<T, const N: usize> = List<Named<T>, N>;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Document<
    const P: usize,
    const T: usize,
    const C: usize,
    const M: usize,
    const N: usize,
    const R: usize,
    const J: usize,
    const S: usize,
    A,
> {
    asset: Named<Asset>,
    buffers: Objects<Buffer, 1>,
    buffer_views: Objects<View, T>,
    accessors: Objects<Accessor, T>,
    scenes: Objects<Graph<R>, 1>,
    #[serde(default, deserialize_with = "present")]
    scene: Option<usize>,
    nodes: Objects<Node<J>, N>,
    meshes: Objects<Mesh<P, A>, M>,
    skins: Objects<Skin<J>, 1>,
    animations: Objects<Animation, C>,
    #[serde(default)]
    materials: Objects<Surface, S>,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Asset {
    version: String,
    #[serde(default, deserialize_with = "present")]
    min_version: Option<String>,
    #[serde(rename = "generator")]
    #[serde(default, deserialize_with = "present")]
    _generator: Option<String>,
    #[serde(rename = "copyright")]
    #[serde(default, deserialize_with = "present")]
    _copyright: Option<String>,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Buffer {
    byte_length: usize,
    #[serde(rename = "name")]
    #[serde(default, deserialize_with = "present")]
    _name: Option<String>,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct View {
    buffer: usize,
    #[serde(default)]
    byte_offset: usize,
    byte_length: usize,
    #[serde(default, deserialize_with = "present")]
    byte_stride: Option<usize>,
    #[serde(default, deserialize_with = "present")]
    target: Option<u32>,
    #[serde(rename = "name")]
    #[serde(default, deserialize_with = "present")]
    _name: Option<String>,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Accessor {
    buffer_view: usize,
    #[serde(default)]
    byte_offset: usize,
    component_type: u32,
    #[serde(default)]
    normalized: bool,
    count: usize,
    #[serde(rename = "type")]
    shape: String,
    #[serde(default, deserialize_with = "present")]
    min: Option<List<f64, 16>>,
    #[serde(default, deserialize_with = "present")]
    max: Option<List<f64, 16>>,
    #[serde(rename = "name")]
    #[serde(default, deserialize_with = "present")]
    _name: Option<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Graph<const R: usize> {
    nodes: List<usize, R>,
    #[serde(rename = "name")]
    #[serde(default, deserialize_with = "present")]
    _name: Option<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Node<const J: usize> {
    #[serde(default, deserialize_with = "present")]
    mesh: Option<usize>,
    #[serde(default, deserialize_with = "present")]
    skin: Option<usize>,
    #[serde(default, deserialize_with = "present")]
    translation: Option<[f64; 3]>,
    #[serde(default, deserialize_with = "present")]
    rotation: Option<[f64; 4]>,
    #[serde(default, deserialize_with = "present")]
    scale: Option<[f64; 3]>,
    #[serde(default)]
    children: List<usize, J>,
    #[serde(default, deserialize_with = "present")]
    name: Option<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Mesh<const P: usize, A> {
    primitives: Objects<Primitive<A>, P>,
    #[serde(rename = "name")]
    #[serde(default, deserialize_with = "present")]
    _name: Option<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Primitive<A> {
    attributes: Named<A>,
    indices: usize,
    #[serde(default, deserialize_with = "present")]
    mode: Option<u32>,
    #[serde(default, deserialize_with = "present")]
    material: Option<usize>,
}
#[derive(Deserialize)]
#[serde(rename_all = "UPPERCASE", deny_unknown_fields)]
struct Attributes {
    position: usize,
    normal: usize,
    #[serde(rename = "JOINTS_0")]
    joints: usize,
    #[serde(rename = "WEIGHTS_0")]
    weights: usize,
}

#[derive(Deserialize)]
#[serde(rename_all = "UPPERCASE", deny_unknown_fields)]
struct PortableAttributes {
    position: usize,
    normal: usize,
    #[serde(rename = "JOINTS_0")]
    joints: usize,
    #[serde(rename = "WEIGHTS_0")]
    weights: usize,
    #[serde(rename = "COLOR_0", default, deserialize_with = "present")]
    rgb: Option<usize>,
}

trait VertexAttributes {
    fn core(&self) -> [usize; 4];
    fn rgb(&self) -> Option<usize> {
        None
    }
}

impl VertexAttributes for Attributes {
    fn core(&self) -> [usize; 4] {
        [self.position, self.normal, self.joints, self.weights]
    }
}

impl VertexAttributes for PortableAttributes {
    fn core(&self) -> [usize; 4] {
        [self.position, self.normal, self.joints, self.weights]
    }
    fn rgb(&self) -> Option<usize> {
        self.rgb
    }
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Skin<const J: usize> {
    joints: List<usize, J>,
    skeleton: usize,
    inverse_bind_matrices: usize,
    #[serde(rename = "name")]
    #[serde(default, deserialize_with = "present")]
    _name: Option<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Animation {
    name: String,
    channels: Objects<Channel, MAX_TRACKS>,
    samplers: Objects<Sampler, MAX_TRACKS>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Channel {
    sampler: usize,
    target: Named<Target>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Target {
    node: usize,
    path: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Sampler {
    input: usize,
    output: usize,
    #[serde(default, deserialize_with = "present")]
    interpolation: Option<String>,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Surface {
    #[serde(default, deserialize_with = "present")]
    pbr_metallic_roughness: Option<Named<Factors>>,
    #[serde(default, deserialize_with = "present")]
    alpha_mode: Option<String>,
    #[serde(default)]
    double_sided: bool,
    #[serde(rename = "name")]
    #[serde(default, deserialize_with = "present")]
    _name: Option<String>,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Factors {
    #[serde(default, deserialize_with = "present")]
    base_color_factor: Option<[NativeFactor; 4]>,
    #[serde(default, deserialize_with = "present")]
    roughness_factor: Option<NativeFactor>,
    #[serde(default, deserialize_with = "present")]
    metallic_factor: Option<NativeFactor>,
}

#[derive(Clone, Copy)]
struct NativeFactor {
    value: f32,
    exact_one: bool,
}

impl NativeFactor {
    const ONE: Self = Self {
        value: 1.,
        exact_one: true,
    };
}

fn is_exact_decimal_one(text: &str) -> bool {
    let (mantissa, exponent) = text.split_once(['e', 'E']).unwrap_or((text, "0"));
    let Ok(exponent) = exponent.parse::<i32>() else {
        return false;
    };
    let (mut seen_one, mut after_point) = (false, false);
    let (mut fraction, mut trailing_zeroes) = (0_i64, 0_i64);
    for digit in mantissa.bytes() {
        match digit {
            b'.' if !after_point => {
                after_point = true;
                continue;
            }
            b'1' if !seen_one => seen_one = true,
            b'0' => trailing_zeroes += i64::from(seen_one),
            _ => return false,
        }
        fraction += i64::from(after_point);
    }
    seen_one && i64::from(exponent) + trailing_zeroes - fraction == 0
}

impl<'de> Deserialize<'de> for NativeFactor {
    fn deserialize<D: Deserializer<'de>>(input: D) -> std::result::Result<Self, D::Error> {
        let raw: &RawValue = Deserialize::deserialize(input)?;
        let text = raw.get();
        if text.len() > 128 {
            return Err(de::Error::custom("oversized skeletal material factor"));
        }
        // Round directly to the native f32, not via a possibly rounded f64.
        let value: f32 = text.parse().map_err(de::Error::custom)?;
        if !value.is_finite() {
            return Err(de::Error::custom("skeletal material factor must be finite"));
        }
        Ok(Self {
            value,
            exact_one: value == 1. && is_exact_decimal_one(text),
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    Position,
    Normal,
    Joint,
    Weight,
    Color,
    Index,
    Bind,
    Time,
    Translation,
    Rotation,
}
impl Role {
    fn label(self) -> &'static str {
        match self {
            Self::Position => "POSITION",
            Self::Normal => "NORMAL",
            Self::Joint => "JOINTS_0",
            Self::Weight => "WEIGHTS_0",
            Self::Color => "COLOR_0",
            Self::Index => "indices",
            Self::Bind => "skins.inverseBindMatrices",
            Self::Time => "animations.time",
            Self::Translation => "animations.translation",
            Self::Rotation => "animations.rotation",
        }
    }
    fn layout(
        self,
        component: u32,
        joint_cap: usize,
    ) -> Option<(&'static str, usize, usize, usize, Option<u32>)> {
        let vertex = Some(34962);
        let layout = match (self, component) {
            (Self::Position | Self::Normal, 5126) => ("VEC3", 3, 4, MAX_VERTICES, vertex),
            (Self::Joint, 5121) => ("VEC4", 4, 1, MAX_VERTICES, vertex),
            (Self::Joint, 5123) => ("VEC4", 4, 2, MAX_VERTICES, vertex),
            (Self::Weight, 5126) => ("VEC4", 4, 4, MAX_VERTICES, vertex),
            (Self::Color, 5126) => ("VEC3", 3, 4, packed_rgb::MAX_ROWS, vertex),
            (Self::Index, 5123) => ("SCALAR", 1, 2, MAX_TRIANGLES * 3, Some(34963)),
            (Self::Index, 5125) => ("SCALAR", 1, 4, MAX_TRIANGLES * 3, Some(34963)),
            (Self::Bind, 5126) => ("MAT4", 16, 4, joint_cap, None),
            (Self::Time, 5126) => ("SCALAR", 1, 4, MAX_KEYS, None),
            (Self::Translation, 5126) => ("VEC3", 3, 4, MAX_KEYS, None),
            (Self::Rotation, 5126) => ("VEC4", 4, 4, MAX_KEYS, None),
            _ => return None,
        };
        Some(layout)
    }

    fn checked_layout(
        self,
        a: &Accessor,
        v: &View,
        joint_cap: usize,
    ) -> Result<(usize, usize, usize)> {
        let path = self.label();
        let Some((shape, lanes, width, max, target)) = self.layout(a.component_type, joint_cap)
        else {
            return Err(unsupported(
                path,
                "accessor component type is outside this profile",
            ));
        };
        if a.normalized
            || a.shape != shape
            || a.count == 0
            || a.count > max
            || v.target.is_some() && v.target != target
        {
            return Err(invalid(
                path,
                "wrong shape, count, normalization or buffer target",
            ));
        }
        let alignment = if target == Some(34962) { 4 } else { width };
        Ok((lanes, width, alignment))
    }
}

const VERTEX_ROLES: [Role; 4] = [Role::Position, Role::Normal, Role::Joint, Role::Weight];

#[derive(Clone, Copy)]
struct Span<'a> {
    bytes: &'a [u8],
    count: usize,
    lanes: usize,
    width: usize,
    stride: usize,
}
impl Span<'_> {
    fn lane(&self, row: usize, col: usize) -> &[u8] {
        let offset = row * self.stride + col * self.width;
        &self.bytes[offset..offset + self.width]
    }
    fn float<const N: usize>(&self, row: usize) -> [f32; N] {
        debug_assert_eq!((self.lanes, self.width), (N, 4));
        std::array::from_fn(|c| f32::from_bits(word(self.lane(row, c))))
    }
    fn uint(&self, row: usize, c: usize) -> u32 {
        let lane = self.lane(row, c);
        match self.width {
            1 => u32::from(lane[0]),
            2 => u32::from(u16::from_le_bytes(
                lane.try_into().expect("validated u16 component"),
            )),
            _ => word(lane),
        }
    }
    fn check_bounds(self, a: &Accessor, path: &str) -> Result<()> {
        for (min, bound) in [(true, &a.min), (false, &a.max)] {
            let Some(bound) = bound else {
                continue;
            };
            if bound.len() != self.lanes || bound.iter().any(|value| !value.is_finite()) {
                return Err(invalid(path, "invalid accessor min/max metadata"));
            }
            let float = a.component_type == 5126;
            for (c, &stated) in bound.iter().enumerate() {
                let mut extreme = if min {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                };
                for r in 0..self.count {
                    let actual = if float {
                        f64::from(f32::from_bits(word(self.lane(r, c))))
                    } else {
                        f64::from(self.uint(r, c))
                    };
                    if !actual.is_finite() {
                        return Err(invalid(path, "nonfinite accessor value"));
                    }
                    extreme = if min {
                        extreme.min(actual)
                    } else {
                        extreme.max(actual)
                    };
                }
                let stated = if float {
                    f64::from(stated as f32)
                } else {
                    stated
                };
                if extreme != stated {
                    return Err(invalid(path, "accessor min/max does not match BIN values"));
                }
            }
        }
        Ok(())
    }
}

struct Spans<'d, 'b, const T: usize> {
    views: &'d [Named<View>],
    accessors: &'d [Named<Accessor>],
    bin: &'b [u8],
    used_accessors: [bool; T],
    used_views: [bool; T],
    joint_cap: usize,
    has_stride: bool,
}
impl<'d, 'b, const T: usize> Spans<'d, 'b, T> {
    fn new(
        buffers: &[Named<Buffer>],
        views: &'d [Named<View>],
        accessors: &'d [Named<Accessor>],
        bin: &'b [u8],
        allow_interleaved: bool,
        joint_cap: usize,
    ) -> Result<Self> {
        let [buffer] = buffers else {
            return Err(invalid("buffers", "expected one embedded buffer"));
        };
        let (asset, tail) = bin
            .split_at_checked(buffer.byte_length)
            .ok_or_else(|| invalid("BIN", "declared buffer extends past BIN"))?;
        if asset.is_empty() || tail.len() > 3 || tail.iter().any(|&v| v != 0) {
            return Err(invalid("BIN", "invalid binary buffer length or padding"));
        }
        let mut ranges = Vec::with_capacity(views.len());
        let mut has_stride = false;
        for v in views {
            if let Some(stride) = v.byte_stride {
                if !allow_interleaved {
                    return Err(unsupported(
                        STRIDE_PATH,
                        "interleaved data is outside this profile",
                    ));
                }
                if !(4..=252).contains(&stride) || !stride.is_multiple_of(4) {
                    return Err(invalid(
                        STRIDE_PATH,
                        "expected a multiple of four in 4..=252",
                    ));
                }
                has_stride = true;
            }
            let end = v
                .byte_offset
                .checked_add(v.byte_length)
                .filter(|&v| v <= asset.len())
                .ok_or_else(|| invalid("bufferViews", "buffer view exceeds the embedded buffer"))?;
            if v.buffer != 0 || v.byte_length == 0 || !v.byte_offset.is_multiple_of(4) {
                return Err(invalid(
                    "bufferViews",
                    "expected aligned nonempty embedded views",
                ));
            }
            ranges.push((v.byte_offset, end));
        }
        ranges.sort_unstable();
        let mut prev = 0;
        for (start, end) in ranges {
            if start < prev || asset[prev..start].iter().any(|&v| v != 0) {
                return Err(invalid(
                    "bufferViews",
                    "overlap or nonzero padding between buffer views",
                ));
            }
            prev = end;
        }
        if asset[prev..].iter().any(|&v| v != 0) {
            return Err(invalid(
                "bufferViews",
                "nonzero data beyond the declared views",
            ));
        }
        Ok(Self {
            views,
            accessors,
            bin: asset,
            used_accessors: [false; T],
            used_views: [false; T],
            joint_cap,
            has_stride,
        })
    }

    fn take(&mut self, id: usize, role: Role) -> Result<Span<'b>> {
        self.take_checked(id, role, |span, a| {
            span.check_bounds(a, role.label())?;
            Ok(span)
        })
    }

    fn take_checked<U>(
        &mut self,
        id: usize,
        role: Role,
        check: impl FnOnce(Span<'b>, &Accessor) -> Result<U>,
    ) -> Result<U> {
        let path = role.label();
        let a = self
            .accessors
            .get(id)
            .ok_or_else(|| invalid(path, "accessor index is out of range"))?;
        let v = self
            .views
            .get(a.buffer_view)
            .ok_or_else(|| invalid(path, "buffer view index is out of range"))?;
        if v.byte_stride.is_some() {
            if role == Role::Color {
                return Err(unsupported(
                    path,
                    "COLOR_0 needs a dedicated tightly packed view",
                ));
            }
            return Err(unsupported(
                STRIDE_PATH,
                "only a complete primitive vertex record may use byteStride",
            ));
        }
        let (lanes, width, alignment) = role.checked_layout(a, v, self.joint_cap)?;
        let stride = lanes * width;
        let end = a
            .count
            .checked_mul(stride)
            .and_then(|n| a.byte_offset.checked_add(n))
            .filter(|&n| n <= v.byte_length)
            .ok_or_else(|| invalid(path, "accessor exceeds its buffer view"))?;
        if !a.byte_offset.is_multiple_of(alignment)
            || self.used_accessors[id]
            || self.used_views[a.buffer_view]
        {
            return Err(invalid(
                path,
                "accessor alignment or reuse violates its dedicated view",
            ));
        }
        let view = &self.bin[v.byte_offset..v.byte_offset + v.byte_length];
        if view[..a.byte_offset]
            .iter()
            .chain(&view[end..])
            .any(|&v| v != 0)
        {
            return Err(invalid(path, "nonzero data outside the accessor rows"));
        }
        let span = Span {
            bytes: &view[a.byte_offset..end],
            count: a.count,
            lanes,
            width,
            stride,
        };
        let result = check(span, a)?;
        self.used_accessors[id] = true;
        self.used_views[a.buffer_view] = true;
        Ok(result)
    }

    fn vertex_attributes(&mut self, ids: [usize; 4]) -> Result<[Span<'b>; 4]> {
        if self.has_stride {
            let interleaved = ids.iter().find_map(|&id| {
                let view = self.accessors.get(id)?.buffer_view;
                Some((view, self.views.get(view)?.byte_stride?))
            });
            if let Some((view, stride)) = interleaved {
                return self.take_vertex_record(ids, view, stride);
            }
        }
        Ok([
            self.take(ids[0], Role::Position)?,
            self.take(ids[1], Role::Normal)?,
            self.take(ids[2], Role::Joint)?,
            self.take(ids[3], Role::Weight)?,
        ])
    }

    fn vertex_rgb(&mut self, id: usize, positions: usize) -> Result<Arc<Vec<Vec3>>> {
        let path = Role::Color.label();
        self.take_checked(id, Role::Color, |span, descriptor| {
            if span.count < 3 || span.count != positions {
                return Err(invalid(
                    path,
                    "expected one linear RGB row per authored position",
                ));
            }
            let mut rows = Vec::new();
            rows.try_reserve_exact(span.count)
                .map_err(|why| error("external_rig_budget", path, why))?;
            let bounded = descriptor.min.is_some() || descriptor.max.is_some();
            let mut min = Vec3::splat(f32::INFINITY);
            let mut max = Vec3::splat(f32::NEG_INFINITY);
            for i in 0..span.count {
                let rgb = Vec3::from_array(span.float::<3>(i));
                if !packed_rgb::valid(rgb) {
                    return Err(invalid(path, "expected finite linear RGB in [0,1]"));
                }
                if bounded {
                    min = min.min(rgb);
                    max = max.max(rgb);
                }
                rows.push(rgb);
            }
            for (actual, stated) in [(min, &descriptor.min), (max, &descriptor.max)] {
                let Some(stated) = stated else { continue };
                if stated.len() != 3 || stated.iter().any(|v| !v.is_finite()) {
                    return Err(invalid(path, "invalid accessor min/max metadata"));
                }
                if !actual
                    .to_array()
                    .into_iter()
                    .eq(stated.iter().map(|&v| v as f32))
                {
                    return Err(invalid(path, "accessor min/max does not match BIN values"));
                }
            }
            Ok(Arc::new(rows))
        })
    }

    fn take_vertex_record(
        &mut self,
        ids: [usize; 4],
        view_id: usize,
        stride: usize,
    ) -> Result<[Span<'b>; 4]> {
        // `vertex_attributes` selected this validated view and stride, but
        // nothing owns its bytes yet. All four fields must prove one cohort.
        let v = &self.views[view_id];
        if self.used_views[view_id] {
            return Err(invalid(
                STRIDE_PATH,
                "vertex records cannot be shared across primitives",
            ));
        }
        let view = &self.bin[v.byte_offset..v.byte_offset + v.byte_length];
        let mut fields = [(0, 0); 4];
        let mut spans = [None; 4];
        let (mut count, mut logical_end) = (0, 0);
        for (i, (id, role)) in ids.into_iter().zip(VERTEX_ROLES).enumerate() {
            let path = role.label();
            let a = self
                .accessors
                .get(id)
                .ok_or_else(|| invalid(path, "accessor index is out of range"))?;
            if a.buffer_view != view_id {
                return Err(unsupported(
                    STRIDE_PATH,
                    "all four vertex attributes of an interleaved primitive must share its one view",
                ));
            }
            if self.used_accessors[id] || ids[..i].contains(&id) {
                return Err(invalid(path, "each vertex field requires its own accessor"));
            }
            let (lanes, width, alignment) = role.checked_layout(a, v, self.joint_cap)?;
            if i == 0 {
                count = a.count;
            } else if a.count != count {
                return Err(invalid(
                    path,
                    "interleaved vertex fields need the same row count",
                ));
            }
            let start = a.byte_offset;
            let aligned = start.is_multiple_of(alignment)
                && v.byte_offset
                    .checked_add(start)
                    .is_some_and(|abs| abs.is_multiple_of(alignment));
            let end = start
                .checked_add(lanes * width)
                .filter(|&end| aligned && end <= stride)
                .ok_or_else(|| invalid(path, "vertex field is unaligned or crosses its record"))?;
            let last_end = (count - 1)
                .checked_mul(stride)
                .and_then(|offset| offset.checked_add(end))
                .filter(|&r| r <= view.len())
                .ok_or_else(|| invalid(path, "interleaved accessor exceeds its buffer view"))?;
            fields[i] = (start, end);
            logical_end = logical_end.max(last_end);
            spans[i] = Some(Span {
                bytes: &view[start..last_end],
                count,
                lanes,
                width,
                stride,
            });
        }
        fields.sort_unstable();
        if fields.windows(2).any(|fields| fields[0].1 > fields[1].0) {
            return Err(invalid(
                STRIDE_PATH,
                "vertex fields overlap within a record",
            ));
        }
        // The last physical record needn't include its trailing padding.
        // Bytes not owned by an attribute, including anything after the
        // logical last element, still have to be zero in this closed profile.
        let padding_nonzero = |bytes: &[u8]| bytes.iter().any(|&v| v != 0);
        if view[logical_end..].iter().any(|&v| v != 0)
            || view[..logical_end].chunks(stride).any(|row| {
                let mut prev = 0;
                for (start, end) in fields {
                    if padding_nonzero(&row[prev..start]) {
                        return true;
                    }
                    prev = end;
                }
                padding_nonzero(&row[prev..])
            })
        {
            return Err(invalid(
                STRIDE_PATH,
                "nonzero padding outside the vertex fields",
            ));
        }
        let spans = spans.map(|span| span.expect("all four requested vertex fields"));
        for (&id, (span, role)) in ids.iter().zip(spans.into_iter().zip(VERTEX_ROLES)) {
            span.check_bounds(&self.accessors[id], role.label())?;
        }
        for id in ids {
            self.used_accessors[id] = true;
        }
        self.used_views[view_id] = true;
        Ok(spans)
    }

    fn complete(&self) -> Result<()> {
        if self.used_accessors[..self.accessors.len()].contains(&false)
            || self.used_views[..self.views.len()].contains(&false)
        {
            return Err(unsupported(
                "accessors",
                "unclaimed accessors or buffer views are outside this profile",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Tr {
    translation: DVec3,
    rotation: DQuat,
}
impl Tr {
    fn matrix(self) -> DMat4 {
        DMat4::from_rotation_translation(self.rotation, self.translation)
    }
}
fn translation(xyz: [f64; 3], path: &str) -> Result<DVec3> {
    let v = DVec3::from_array(xyz);
    if !v.is_finite() || v.abs().max_element() > 8192. {
        return Err(invalid(
            path,
            "expected finite translation within native coordinates",
        ));
    }
    Ok(v)
}
fn rotation(xyzw: [f64; 4], path: &str) -> Result<DQuat> {
    let q = DQuat::from_array(xyzw);
    if !q.is_finite() || (q.length_squared() - 1.).abs() > ROTATION_EPS {
        return Err(invalid(path, "expected a finite unit XYZW quaternion"));
    }
    Ok(q.normalize())
}

struct Skeleton<const N: usize> {
    joint: [bool; N],
    order: Vec<(usize, Option<usize>)>,
    locals: Vec<Tr>,
}
struct MeshRoots<const M: usize> {
    nodes: [usize; M],
    mesh_order: [usize; M],
}

fn skeleton<const J: usize, const N: usize, const M: usize>(
    nodes: &[Named<Node<J>>],
    scene_roots: &[usize],
    scene: Option<usize>,
    skin: &Skin<J>,
    mesh_count: usize,
) -> Result<(Skeleton<N>, MeshRoots<M>)> {
    if skin.joints.is_empty()
        || skin.joints.len() + mesh_count != nodes.len()
        || scene_roots.len() != mesh_count + 1
        || scene.unwrap_or(0) != 0
    {
        return Err(unsupported(
            "scene",
            if mesh_count == 1 {
                "expected one identity mesh root and one complete joint tree"
            } else if mesh_count == 2 {
                "expected two identity mesh roots and one complete joint tree"
            } else {
                "expected dedicated identity mesh roots and one complete joint tree"
            },
        ));
    }
    let mut joint = [false; N];
    for &i in skin.joints.iter() {
        if i >= nodes.len() || std::mem::replace(&mut joint[i], true) {
            return Err(invalid(
                "skins.joints",
                "joints must be unique valid node indices",
            ));
        }
    }
    let root = skin.skeleton;
    let bad_roots = || {
        invalid(
            "scenes.nodes",
            if mesh_count == 1 {
                "scene roots must be the mesh and the named joint root"
            } else {
                "scene roots must list each mesh root and the named joint root exactly once"
            },
        )
    };
    if !joint.get(root).copied().unwrap_or(false) || !scene_roots.contains(&root) {
        return Err(bad_roots());
    }
    let mut roots = MeshRoots {
        nodes: [0; M],
        mesh_order: [0; M],
    };
    let mut seen_roots = [false; N];
    let mut ordinal = 0;
    for &i in scene_roots {
        if i >= nodes.len() || std::mem::replace(&mut seen_roots[i], true) || joint[i] && i != root
        {
            return Err(bad_roots());
        }
        if i != root {
            roots.nodes[ordinal] = i;
            ordinal += 1;
        }
    }
    let mut used_parent = [false; N];
    let mut used_mesh = [false; M];
    let mut locals = Vec::with_capacity(nodes.len());
    for (i, node) in nodes.iter().enumerate() {
        if node.scale.is_some_and(|s| s != [1.; 3]) {
            return Err(unsupported(
                "nodes.scale",
                "only identity scale is supported",
            ));
        }
        let tr = Tr {
            translation: translation(node.translation.unwrap_or([0.; 3]), "nodes.translation")?,
            rotation: rotation(node.rotation.unwrap_or([0., 0., 0., 1.]), "nodes.rotation")?,
        };
        if !joint[i] {
            let Some(mesh) = node.mesh.filter(|&which| {
                which < mesh_count
                    && node.skin == Some(0)
                    && node.children.is_empty()
                    && tr.matrix() == DMat4::IDENTITY
            }) else {
                return Err(unsupported(
                    "nodes.mesh",
                    "the skinned mesh root must be identity and childless",
                ));
            };
            if std::mem::replace(&mut used_mesh[mesh], true) {
                return Err(invalid(
                    "nodes.mesh",
                    "each identity root requires a distinct mesh",
                ));
            }
        } else if node.mesh.is_some() || node.skin.is_some() {
            return Err(unsupported(
                "nodes",
                "joint nodes cannot carry additional meshes or skins",
            ));
        }
        locals.push(tr);
        for &child in node.children.iter() {
            if !joint.get(child).copied().unwrap_or(false)
                || child == root
                || std::mem::replace(&mut used_parent[child], true)
            {
                return Err(invalid(
                    "nodes.children",
                    "joint children must have one parent and cannot include the root",
                ));
            }
        }
    }
    // Only the validated, ordered scene roots authorize a mesh reference.
    for (mesh, node) in roots.mesh_order.iter_mut().zip(&roots.nodes[..mesh_count]) {
        *mesh = nodes[*node].mesh.expect("validated identity mesh root");
    }
    let mut order = Vec::with_capacity(skin.joints.len());
    let mut stack = vec![(root, None)];
    while let Some((i, parent)) = stack.pop() {
        order.push((i, parent));
        stack.extend(
            nodes[i]
                .children
                .iter()
                .rev()
                .map(|&child| (child, Some(i))),
        );
    }
    if order.len() != skin.joints.len() {
        return Err(invalid(
            "skins.skeleton",
            "joint tree contains a cycle or disconnected node",
        ));
    }
    Ok((
        Skeleton {
            joint,
            order,
            locals,
        },
        roots,
    ))
}

#[derive(Clone, Copy)]
pub(super) enum Sampling {
    Key(usize),
    Time(f64),
}

#[derive(Clone, Copy)]
struct Frame {
    interval: [usize; 2],
    time: f64,
    fraction: f64,
}

fn resolve_frame(times: Span<'_>, sampling: Sampling) -> Option<Frame> {
    let time_at = |i| f64::from(times.float::<1>(i)[0]);
    let exact = |i| Frame {
        interval: [i; 2],
        time: time_at(i),
        fraction: 0.,
    };
    match sampling {
        Sampling::Key(key) => (key < times.count).then(|| exact(key)),
        Sampling::Time(time) => {
            for upper in 0..times.count {
                let end = time_at(upper);
                if time == end {
                    return Some(exact(upper));
                }
                if time < end {
                    let lower = upper.checked_sub(1)?;
                    let start = time_at(lower);
                    return Some(Frame {
                        interval: [lower, upper],
                        time,
                        fraction: (time - start) / (end - start),
                    });
                }
            }
            None
        }
    }
}

fn validated_track<T: Copy>(
    count: usize,
    frame: Option<Frame>,
    read: impl Fn(usize) -> Result<T>,
    interpolate: impl FnOnce(T, T, f64) -> T,
) -> Result<Option<T>> {
    let (mut lower, mut upper) = (None, None);
    for row in 0..count {
        let value = read(row)?;
        if let Some(frame) = frame {
            if row == frame.interval[0] {
                lower = Some(value);
            } else if row == frame.interval[1] {
                upper = Some(value);
            }
        }
    }
    Ok(frame.map(|frame| {
        let lower = lower.expect("the validated timeline covers the selected row");
        if frame.interval[0] == frame.interval[1] {
            lower
        } else {
            interpolate(
                lower,
                upper.expect("the validated timeline covers the second row"),
                frame.fraction,
            )
        }
    }))
}

pub(super) fn valid_clip_name(name: &str) -> bool {
    name.len() <= 128 && !name.trim().is_empty() && !name.chars().any(char::is_control)
}

fn check_clip_name(animation: &Animation) -> Result<()> {
    if !valid_clip_name(&animation.name) {
        return Err(invalid(
            "animations.name",
            "expected one short named animation",
        ));
    }
    Ok(())
}

fn validated_timeline<'b, const T: usize>(
    animation: &Animation,
    spans: &mut Spans<'_, 'b, T>,
) -> Result<Span<'b>> {
    check_clip_name(animation)?;
    if animation.samplers.is_empty() || animation.channels.len() != animation.samplers.len() {
        return Err(invalid(
            "animations",
            "each track requires one dedicated sampler",
        ));
    }
    let times = spans.take(animation.samplers[0].input, Role::Time)?;
    let mut last = -1.;
    for i in 0..times.count {
        let [time] = times.float(i);
        if !time.is_finite() || time < 0. || time <= last {
            return Err(invalid(
                "animations.time",
                "expected finite nonnegative strictly increasing times",
            ));
        }
        last = time;
    }
    Ok(times)
}

#[derive(Clone, Copy)]
struct Track<'b> {
    node: usize,
    role: Role,
    output: Span<'b>,
}

impl Track<'_> {
    fn validate(self, frame: Option<Frame>, locals: &mut [Tr]) -> Result<()> {
        let local = &mut locals[self.node];
        if self.role == Role::Translation {
            if let Some(value) = validated_track(
                self.output.count,
                frame,
                |i| translation(self.output.float::<3>(i).map(f64::from), self.role.label()),
                DVec3::lerp,
            )? {
                local.translation = value;
            }
        } else if let Some(value) = validated_track(
            self.output.count,
            frame,
            |i| rotation(self.output.float::<4>(i).map(f64::from), self.role.label()),
            interpolate_rotation,
        )? {
            local.rotation = value;
        }
        Ok(())
    }

    // Only the private prepared clip can get here. All rows in the still
    // borrowed input were already checked, not just the requested endpoints.
    fn apply_checked(self, frame: Frame, locals: &mut [Tr]) {
        let [lo, hi] = frame.interval;
        let local = &mut locals[self.node];
        if self.role == Role::Translation {
            let get = |i| DVec3::from_array(self.output.float::<3>(i).map(f64::from));
            let a = get(lo);
            local.translation = if lo == hi {
                a
            } else {
                a.lerp(get(hi), frame.fraction)
            };
        } else {
            let get = |i| DQuat::from_array(self.output.float::<4>(i).map(f64::from)).normalize();
            let a = get(lo);
            local.rotation = if lo == hi {
                a
            } else {
                interpolate_rotation(a, get(hi), frame.fraction)
            };
        }
    }
}

fn interpolate_rotation(a: DQuat, b: DQuat, fraction: f64) -> DQuat {
    a.slerp(b, fraction).normalize()
}

fn visit_tracks<'b, const N: usize, const T: usize>(
    animation: &Animation,
    joints: &[bool; N],
    spans: &mut Spans<'_, 'b, T>,
    times: Span<'b>,
    mut consume: impl FnMut(Track<'b>) -> Result<()>,
) -> Result<()> {
    let timeline = animation.samplers[0].input;
    let mut used_sampler = [false; MAX_TRACKS];
    let mut used_track = [[false; 2]; N];
    for channel in animation.channels.iter() {
        let sampler = animation
            .samplers
            .get(channel.sampler)
            .ok_or_else(|| invalid("animations.samplers", "sampler index is out of range"))?;
        if sampler.input != timeline
            || sampler
                .interpolation
                .as_deref()
                .is_some_and(|mode| mode != "LINEAR")
        {
            return Err(unsupported(
                "animations.samplers",
                "all tracks must use one shared input and default/LINEAR interpolation",
            ));
        }
        let node = channel.target.node;
        let (role, track) = match channel.target.path.as_str() {
            "translation" => (Role::Translation, 0),
            "rotation" => (Role::Rotation, 1),
            _ => {
                return Err(unsupported(
                    "animations.target",
                    "only authored translation and rotation tracks are supported",
                ))
            }
        };
        if !joints.get(node).copied().unwrap_or(false) {
            return Err(invalid(
                "animations.target",
                "animation target is not a joint",
            ));
        }
        if std::mem::replace(&mut used_sampler[channel.sampler], true)
            || std::mem::replace(&mut used_track[node][track], true)
        {
            return Err(invalid(
                "animations.channels",
                "duplicate sampler or joint target",
            ));
        }
        let output = spans.take(sampler.output, role)?;
        if output.count != times.count {
            return Err(invalid(
                role.label(),
                "one output row is required at every authored key",
            ));
        }
        consume(Track { node, role, output })?;
    }
    Ok(())
}

fn apply_sample<const N: usize, const T: usize>(
    animation: &Animation,
    skeleton: &mut Skeleton<N>,
    spans: &mut Spans<'_, '_, T>,
    sampling: Sampling,
) -> Result<(Frame, usize)> {
    let times = validated_timeline(animation, spans)?;
    let frame = resolve_frame(times, sampling);
    visit_tracks(animation, &skeleton.joint, spans, times, |track| {
        track.validate(frame, &mut skeleton.locals)
    })?;
    Ok((require_frame(frame, times, sampling)?, times.count))
}

fn require_frame(frame: Option<Frame>, times: Span<'_>, sampling: Sampling) -> Result<Frame> {
    frame.ok_or_else(|| match sampling {
        Sampling::Key(_) => error(
            "skeletal_snapshot_key",
            "--key",
            format!("select an authored key in 0..{}", times.count),
        ),
        Sampling::Time(_) => {
            let first = times.float::<1>(0)[0];
            let last = times.float::<1>(times.count - 1)[0];
            error(
                "skeletal_snapshot_time",
                "--time",
                format!("sample within [{first}, {last}] seconds"),
            )
        }
    })
}

fn select_clip(
    animations: &[Named<Animation>],
    requested: Option<&str>,
    packaging: bool,
) -> Result<usize> {
    if let [a, b] = animations {
        check_clip_name(a)?;
        check_clip_name(b)?;
        if a.name == b.name {
            return Err(invalid(
                "animations.name",
                "external clip names must be distinct",
            ));
        }
        if requested.is_none() && !packaging {
            return Err(error(
                "external_rig_clip",
                "--clip",
                "select one exact authored clip name",
            ));
        }
    }
    match requested {
        None => Ok(0),
        Some(name) => animations
            .iter()
            .position(|a| a.name == name)
            .ok_or_else(|| {
                error(
                    "external_rig_clip",
                    "--clip",
                    "exact authored clip name not found",
                )
            }),
    }
}

#[derive(Serialize)]
pub(crate) struct ClipInfo {
    name: String,
    keys: usize,
    start_seconds: f64,
    end_seconds: f64,
}

struct ValidatedAnimation<'b> {
    times: Span<'b>,
    tracks: Vec<Track<'b>>,
    track_rows: usize,
}

fn clip_infos(
    animations: &[Named<Animation>],
    checked: &[ValidatedAnimation<'_>],
) -> Option<[ClipInfo; 2]> {
    match (animations, checked) {
        ([a, b], [x, y]) => Some([(a, x), (b, y)].map(|(clip, checked)| ClipInfo {
            name: clip.name.clone(),
            keys: checked.times.count,
            start_seconds: f64::from(checked.times.float::<1>(0)[0]),
            end_seconds: f64::from(checked.times.float::<1>(checked.times.count - 1)[0]),
        })),
        _ => None,
    }
}

fn validate_animations<'b, const N: usize, const T: usize>(
    animations: &[Named<Animation>],
    skeleton: &mut Skeleton<N>,
    spans: &mut Spans<'_, 'b, T>,
) -> Result<Vec<ValidatedAnimation<'b>>> {
    if let [a, b] = animations {
        let keys = [a, b]
            .into_iter()
            .filter_map(|clip| clip.samplers.first())
            .filter_map(|sampler| spans.accessors.get(sampler.input))
            .fold(0usize, |total, time| total.saturating_add(time.count));
        if keys > MAX_KEYS
            || a.channels.len() + b.channels.len() > MAX_TRACKS
            || a.samplers.len() + b.samplers.len() > MAX_TRACKS
        {
            return Err(error(
                "external_rig_budget",
                "animations",
                "combined clips exceed the key/track bounds",
            ));
        }
    }
    let mut validated = Vec::with_capacity(animations.len());
    for animation in animations {
        let times = validated_timeline(animation, spans)?;
        let mut tracks = Vec::with_capacity(animation.channels.len());
        let mut track_rows = 0;
        visit_tracks(animation, &skeleton.joint, spans, times, |track| {
            track.validate(None, &mut skeleton.locals)?;
            track_rows += track.output.count;
            tracks.push(track);
            Ok(())
        })?;
        validated.push(ValidatedAnimation {
            times,
            tracks,
            track_rows,
        });
    }
    Ok(validated)
}

fn linear(matrix: DMat4) -> DMat3 {
    DMat3::from_cols(
        matrix.x_axis.truncate(),
        matrix.y_axis.truncate(),
        matrix.z_axis.truncate(),
    )
}
fn checked_bind(binds: Span<'_>, i: usize) -> Result<DMat4> {
    let bind = DMat4::from_cols_array(&binds.float::<16>(i).map(f64::from));
    let m = linear(bind);
    let [x, y, z] = [m.x_axis, m.y_axis, m.z_axis];
    if !bind.is_finite()
        || bind.row(3) != DVec4::W
        || [x, y, z]
            .into_iter()
            .any(|v| (v.length_squared() - 1.).abs() > BIND_EPS)
        || [x.dot(y), x.dot(z), y.dot(z), m.determinant() - 1.]
            .into_iter()
            .any(|v| v.abs() > BIND_EPS)
    {
        return Err(invalid(
            Role::Bind.label(),
            "expected a finite proper rigid affine inverse bind",
        ));
    }
    Ok(bind)
}

fn global_matrices<const N: usize>(skeleton: &Skeleton<N>, locals: &[Tr]) -> [DMat4; N] {
    let mut global = [DMat4::IDENTITY; N];
    for &(node, parent) in &skeleton.order {
        let local = locals[node].matrix();
        global[node] = parent.map_or(local, |i| global[i] * local);
    }
    global
}

fn pose_joint(global: DMat4, bind: DMat4) -> Result<(DMat4, DMat3)> {
    // Use the supplied column-major matrix, not an inverse of the
    // default node pose. Skin slots need not be in node or parent order.
    let pose = global * bind;
    let normals = linear(pose).inverse().transpose();
    if !pose.is_finite() || !normals.is_finite() {
        return Err(invalid(
            Role::Bind.label(),
            "inverse bind produced a nonfinite pose",
        ));
    }
    Ok((pose, normals))
}

fn check_bind_count<const J: usize>(skin: &Skin<J>, binds: Span<'_>) -> Result<()> {
    if binds.count != skin.joints.len() {
        return Err(invalid(
            Role::Bind.label(),
            "expected one authored inverse bind per ordered skin joint",
        ));
    }
    Ok(())
}

fn palette<const J: usize, const N: usize>(
    skin: &Skin<J>,
    skeleton: &Skeleton<N>,
    binds: Span<'_>,
) -> Result<Vec<(DMat4, DMat3)>> {
    check_bind_count(skin, binds)?;
    let global = global_matrices(skeleton, &skeleton.locals);
    skin.joints
        .iter()
        .enumerate()
        .map(|(i, &joint)| pose_joint(global[joint], checked_bind(binds, i)?))
        .collect()
}

#[derive(Clone, Copy)]
struct RigSurface {
    material: Material,
    double_sided: bool,
}

fn material(surface: Option<&Surface>, portable_profile: bool) -> Result<RigSurface> {
    let double_sided = surface.is_some_and(|m| m.double_sided);
    if double_sided && !portable_profile
        || surface.is_some_and(|m| m.alpha_mode.as_deref().is_some_and(|a| a != "OPAQUE"))
    {
        return Err(unsupported(
            "materials",
            if portable_profile && double_sided {
                "an authored double-sided material must be plain OPAQUE"
            } else {
                "only a plain single-sided OPAQUE material is supported"
            },
        ));
    }
    let factors = surface.and_then(|m| m.pbr_metallic_roughness.as_ref());
    let [r, g, b, alpha] = factors
        .and_then(|f| f.base_color_factor)
        .unwrap_or([NativeFactor::ONE; 4]);
    let roughness = factors
        .and_then(|f| f.roughness_factor)
        .unwrap_or(NativeFactor::ONE)
        .value;
    let metallic = factors
        .and_then(|f| f.metallic_factor)
        .unwrap_or(NativeFactor::ONE)
        .value;
    // RGB/R/M are native f32 values, but opaque-only alpha must already
    // denote exactly one, not a decimal that happens to round up or down.
    if !alpha.exact_one
        || ![r.value, g.value, b.value, metallic]
            .into_iter()
            .all(|v| (0.0..=1.0).contains(&v))
        || !(0.04..=1.0).contains(&roughness)
    {
        return Err(unsupported(
            "materials",
            "expected RGB/metal in [0,1], roughness in [.04,1] and alpha one",
        ));
    }
    Ok(RigSurface {
        material: Material {
            base_color: Vec3::new(r.value, g.value, b.value),
            roughness,
            metallic,
        },
        double_sided,
    })
}

pub(super) struct Snapshot {
    pub(super) scene: Scene,
    pub(super) animation: String,
    pub(super) time: f32,
    pub(super) sample_time: f64,
    pub(super) sample_interval: [usize; 2],
    pub(super) keys: usize,
    pub(super) joints: usize,
    pub(super) vertices: usize,
    pub(super) triangles: usize,
    pub(super) blended_vertices: usize,
    pub(super) wide_vertices: [usize; 2],
    pub(super) vertex_color_rows: usize,
    pub(super) material_order: Option<[usize; 2]>,
    pub(super) mesh_root_order: Option<[usize; 2]>,
    pub(super) compact: usize,
    pub(super) clips: Option<[ClipInfo; 2]>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum WeightMode {
    Rigid,
    BlendTwo,
    BlendFour,
}

enum Influence {
    Single(usize),
    Two {
        lanes: [usize; 2],
        weights: [f64; 2],
        sum: f64,
    },
    Wide {
        lanes: [usize; 4],
        count: usize,
    },
}

fn influences(weights: [f32; 4], mode: WeightMode) -> Result<Influence> {
    if mode == WeightMode::Rigid {
        let Some(influence) = weights.iter().position(|&w| w == 1.) else {
            return Err(unsupported(
                "WEIGHTS_0",
                "each vertex needs exactly one unit influence",
            ));
        };
        if weights
            .iter()
            .enumerate()
            .any(|(slot, &w)| slot != influence && w != 0.)
        {
            return Err(unsupported(
                "WEIGHTS_0",
                "blended or nonfinite weights are outside this profile",
            ));
        }
        return Ok(Influence::Single(influence));
    }

    let mut lanes = [0; 4];
    let mut count = 0;
    for (lane, weight) in weights.into_iter().enumerate() {
        if !(0.0..=1.0).contains(&weight) {
            return Err(unsupported("WEIGHTS_0", "expected finite weights in [0,1]"));
        }
        if weight > 0. {
            if count == 2 && mode == WeightMode::BlendTwo {
                return Err(unsupported(
                    "WEIGHTS_0",
                    "at most two influences may be active",
                ));
            }
            lanes[count] = lane;
            count += 1;
        }
    }
    if count == 1 && weights[lanes[0]] == 1. {
        return Ok(Influence::Single(lanes[0]));
    }
    if count == 2 {
        let lanes = [lanes[0], lanes[1]];
        let weights = lanes.map(|lane| f64::from(weights[lane]));
        let sum = weights[0] + weights[1];
        if (sum - 1.).abs() <= 4e-7 {
            return Ok(Influence::Two {
                lanes,
                weights,
                sum,
            });
        }
    }
    if mode == WeightMode::BlendFour {
        if count >= 3 {
            let sum: f64 = lanes[..count].iter().map(|&i| f64::from(weights[i])).sum();
            if (sum - 1.).abs() <= 4e-7 {
                return Ok(Influence::Wide { lanes, count });
            }
        }
        return Err(unsupported(
            "WEIGHTS_0",
            "expected one exact unit influence or two to four positive weights summing to one within 4e-7",
        ));
    }
    Err(unsupported(
        "WEIGHTS_0",
        "expected one exact unit influence or two positive weights summing to one within 4e-7",
    ))
}

// Store only the compact positive, source-order lanes. A zero in the fourth
// weight distinguishes three from four; every stored joint was palette-checked.
struct WideInfluence {
    weights: [f32; 4],
    slots: [u8; 4],
}

impl WideInfluence {
    fn new(lanes: [usize; 4], count: usize, joints: [usize; 4], weights: [f32; 4]) -> Result<Self> {
        let mut row = Self {
            weights: [0.; 4],
            slots: [0; 4],
        };
        for (i, &lane) in lanes[..count].iter().enumerate() {
            let slot = joints[lane] as u8;
            if row.slots[..i].contains(&slot) {
                return Err(unsupported(
                    "JOINTS_0",
                    "active influences must refer to distinct joints",
                ));
            }
            row.slots[i] = slot;
            row.weights[i] = weights[lane];
        }
        Ok(row)
    }

    fn pose(&self, palette: &[(DMat4, DMat3)], p: DVec3, n: DVec3) -> Result<(Vec3, Vec3)> {
        let mut sum = f64::from(self.weights[0]);
        let (point_transform, normal_transform) = palette[usize::from(self.slots[0])];
        let mut point = point_transform.transform_point3(p) * sum;
        let mut normal = (normal_transform * n) * sum;
        // Same convention as the exact two-lane route: normalize using
        // homogeneous weight mass, but don't invert the blended matrix.
        for i in 1..4 {
            let weight = f64::from(self.weights[i]);
            if weight == 0. {
                break;
            }
            let (point_transform, normal_transform) = palette[usize::from(self.slots[i])];
            point += point_transform.transform_point3(p) * weight;
            normal += (normal_transform * n) * weight;
            sum += weight;
        }
        let magnitude = normal.length();
        if !magnitude.is_finite() || magnitude < sum * 1e-4 {
            return Err(invalid("NORMAL", "blended normal cancels or is nonfinite"));
        }
        Ok(((point / sum).as_vec3(), (normal / magnitude).as_vec3()))
    }
}

fn blend_two(
    transforms: [(DMat4, DMat3); 2],
    [a, b]: [f64; 2],
    sum: f64,
    p: DVec3,
    n: DVec3,
) -> Result<(Vec3, Vec3)> {
    let [(p0, n0), (p1, n1)] = transforms;
    // Keep source lane order. Each normal transform is the inverse
    // transpose for that joint, not the inverse of the blended position
    // transform. A singular position blend need not destroy the direction.
    let point = (p0.transform_point3(p) * a + p1.transform_point3(p) * b) / sum;
    let normal = (n0 * n) * a + (n1 * n) * b;
    let magnitude = normal.length();
    if !magnitude.is_finite() || magnitude < sum * 1e-4 {
        return Err(invalid("NORMAL", "blended normal cancels or is nonfinite"));
    }
    Ok((point.as_vec3(), (normal / magnitude).as_vec3()))
}

#[derive(Clone)]
struct MeshSpans<'b> {
    position: Span<'b>,
    normal: Span<'b>,
    joint: Span<'b>,
    weight: Span<'b>,
    index: Span<'b>,
    surface: RigSurface,
    vertex_rgb: Option<Arc<Vec<Vec3>>>,
}

struct OpenProfile<'d, 'b, const J: usize, const T: usize, const N: usize> {
    skin: &'d Skin<J>,
    animations: &'d [Named<Animation>],
    skeleton: Skeleton<N>,
    spans: Spans<'d, 'b, T>,
    meshes: Vec<MeshSpans<'b>>,
    inverse: Span<'b>,
    material_order: Option<[usize; 2]>,
    mesh_root_order: Option<[usize; 2]>,
}

struct ParsedProfile<
    'b,
    const P: usize,
    const T: usize,
    const C: usize,
    const M: usize,
    const N: usize,
    const R: usize,
    const J: usize,
    const S: usize,
    A,
> {
    doc: Document<P, T, C, M, N, R, J, S, A>,
    bin: &'b [u8],
}

type LegacyProfile<'b> =
    ParsedProfile<'b, 1, LEGACY_TABLE, 1, 1, LEGACY_NODES, 2, MAX_JOINTS, 1, Attributes>;
type PortableProfile<'b> =
    ParsedProfile<'b, 2, MAX_TABLE, 2, 2, MAX_NODES, 3, MAX_JOINTS, 2, PortableAttributes>;
type DirectProfile<'b> = ParsedProfile<
    'b,
    1,
    DIRECT_MAX_TABLE,
    2,
    DIRECT_MAX_PARTS,
    DIRECT_MAX_NODES,
    DIRECT_MAX_ROOTS,
    DIRECT_MAX_JOINTS,
    DIRECT_MAX_MATERIALS,
    PortableAttributes,
>;

pub(in super::super) struct DirectLayout {
    pub(in super::super) nodes: usize,
    pub(in super::super) mesh_root_order: Vec<usize>,
    pub(in super::super) material_order: Vec<usize>,
    pub(in super::super) material_slots: usize,
    pub(in super::super) views: usize,
    pub(in super::super) accessors: usize,
}

impl<'b> LegacyProfile<'b> {
    fn open(&self) -> Result<OpenProfile<'_, 'b, MAX_JOINTS, LEGACY_TABLE, LEGACY_NODES>> {
        self.open_with(false)
    }
}

impl<'b> PortableProfile<'b> {
    fn open(&self) -> Result<OpenProfile<'_, 'b, MAX_JOINTS, MAX_TABLE, MAX_NODES>> {
        self.open_with(true)
    }
}

fn combined_count<A: VertexAttributes>(
    geometries: &[&Primitive<A>],
    accessors: &[Named<Accessor>],
) -> Result<()> {
    let mut total = [0usize; 2];
    for primitive in geometries {
        for (i, accessor) in [primitive.attributes.core()[0], primitive.indices]
            .into_iter()
            .enumerate()
        {
            let row = accessors
                .get(accessor)
                .ok_or_else(|| invalid("meshes", "primitive accessor index is out of range"))?;
            total[i] = total[i].saturating_add(row.count);
        }
    }
    if total[0] > MAX_VERTICES || total[1] > 3 * MAX_TRIANGLES {
        return Err(error(
            "external_rig_budget",
            "meshes",
            "combined primitives exceed the vertex/triangle bounds",
        ));
    }
    Ok(())
}

enum PartRefs<'a, A> {
    One([&'a Primitive<A>; 1]),
    Two([&'a Primitive<A>; 2]),
}

impl<'a, A> PartRefs<'a, A> {
    fn ordered(&mut self) -> &mut [&'a Primitive<A>] {
        match self {
            Self::One(p) => p,
            Self::Two(p) => p,
        }
    }
}

impl<
        'b,
        const P: usize,
        const T: usize,
        const C: usize,
        const M: usize,
        const N: usize,
        const R: usize,
        const J: usize,
        const S: usize,
        A: VertexAttributes + DeserializeOwned,
    > ParsedProfile<'b, P, T, C, M, N, R, J, S, A>
{
    fn new(bytes: &'b [u8]) -> Result<Self> {
        Self::new_bounded(bytes, MAX_INPUT)
    }

    fn new_bounded(bytes: &'b [u8], max_input: usize) -> Result<Self> {
        let (json, bin) = chunks(bytes, max_input)?;
        let Named(doc): Named<Document<P, T, C, M, N, R, J, S, A>> = serde_json::from_slice(json)
            .map_err(|why| {
            invalid(
                "JSON",
                why.to_string().chars().take(240).collect::<String>(),
            )
        })?;
        Ok(Self { doc, bin })
    }

    fn open_with(&self, portable_profile: bool) -> Result<OpenProfile<'_, 'b, J, T, N>> {
        let doc = &self.doc;
        if doc.asset.version != "2.0"
            || doc.asset.min_version.as_deref().is_some_and(|v| v != "2.0")
        {
            return Err(unsupported("asset.version", "only glTF 2.0 is supported"));
        }
        let ([skin], [graph]) = (&*doc.skins, &*doc.scenes) else {
            return Err(unsupported(
                "asset",
                "expected one mesh, skin, named clip and scene",
            ));
        };
        if doc.animations.is_empty() || doc.meshes.is_empty() {
            return Err(unsupported(
                "asset",
                "expected one mesh, skin, named clip and scene",
            ));
        }
        let mut refs = match &*doc.meshes {
            [mesh] => match &*mesh.primitives {
                [a] => PartRefs::One([a]),
                [a, b] => PartRefs::Two([a, b]),
                _ => {
                    return Err(unsupported(
                        "meshes",
                        if P == 1 {
                            "expected one indexed primitive"
                        } else {
                            "expected one or two indexed primitives"
                        },
                    ))
                }
            },
            [first, second] => {
                let ([a], [b]) = (&*first.primitives, &*second.primitives) else {
                    return Err(unsupported(
                        "meshes",
                        "each shared-skin mesh requires one indexed primitive",
                    ));
                };
                PartRefs::Two([a, b])
            }
            _ => return Err(unsupported("asset", "expected at most two mesh roots")),
        };
        let primitives = refs.ordered();
        if primitives.iter().any(|p| p.mode.unwrap_or(4) != 4) {
            return Err(unsupported(
                "meshes.mode",
                "only ordered indexed triangles are supported",
            ));
        }
        let (mut surfaces, mut material_order) = match (&*primitives, &*doc.materials) {
            ([primitive], []) if primitive.material.is_none() => {
                (vec![material(None, portable_profile)?], None)
            }
            ([primitive], [only]) if primitive.material == Some(0) => {
                (vec![material(Some(only), portable_profile)?], None)
            }
            ([a, b], [_, _]) => {
                let order =
                    match (a.material, b.material) {
                        (Some(0), Some(1)) => [0, 1],
                        (Some(1), Some(0)) => [1, 0],
                        _ => return Err(invalid(
                            "materials",
                            "the two primitives must reference distinct explicit scalar materials",
                        )),
                    };
                let surfaces = order.map(|i| material(Some(&doc.materials[i]), portable_profile));
                let [a, b] = surfaces;
                (vec![a?, b?], Some(order))
            }
            _ => {
                return Err(invalid(
                    "materials",
                    "expected only the selected primitive's scalar material",
                ))
            }
        };
        if material_order.is_some() {
            // No aggregate late surprise: reject the sum before reading
            // per-row mesh views, let alone allocating copied pose arrays.
            combined_count(primitives, &doc.accessors)?;
        }
        let (skeleton, roots) =
            skeleton::<J, N, 2>(&doc.nodes, &graph.nodes, doc.scene, skin, doc.meshes.len())?;
        let mesh_root_order = if doc.meshes.len() == 2 {
            Some(roots.nodes)
        } else {
            None
        };
        if mesh_root_order.is_some() && roots.mesh_order[0] == 1 {
            // Both mesh references are distinct and in range. The emitted
            // mesh, material and all paint/attribute rows follow the same
            // scene-root order, independent of mesh definition order.
            primitives.swap(0, 1);
            surfaces.swap(0, 1);
            material_order
                .as_mut()
                .expect("two scalar material owners")
                .swap(0, 1);
        }
        self.open_spans(
            skin,
            skeleton,
            primitives,
            surfaces,
            portable_profile,
            [material_order, mesh_root_order],
        )
    }

    fn open_spans<'d>(
        &'d self,
        skin: &'d Skin<J>,
        skeleton: Skeleton<N>,
        primitives: &[&Primitive<A>],
        surfaces: Vec<RigSurface>,
        allow_interleaved: bool,
        [material_order, mesh_root_order]: [Option<[usize; 2]>; 2],
    ) -> Result<OpenProfile<'d, 'b, J, T, N>> {
        let doc = &self.doc;
        let mut spans = Spans::new(
            &doc.buffers,
            &doc.buffer_views,
            &doc.accessors,
            self.bin,
            allow_interleaved,
            J,
        )?;
        let mut meshes = Vec::with_capacity(primitives.len());
        let mut rgb_rows = 0;
        for (primitive, surface) in primitives.iter().zip(surfaces) {
            let [position, normal, joint, weight] =
                spans.vertex_attributes(primitive.attributes.core())?;
            let index = spans.take(primitive.indices, Role::Index)?;
            let vertex_rgb = if let Some(id) = primitive.attributes.rgb() {
                rgb_rows += position.count;
                if rgb_rows > packed_rgb::MAX_ROWS {
                    return Err(error(
                        "external_rig_budget",
                        "COLOR_0",
                        "combined vertex RGB rows exceed the existing bound",
                    ));
                }
                Some(spans.vertex_rgb(id, position.count)?)
            } else {
                None
            };
            meshes.push(MeshSpans {
                position,
                normal,
                joint,
                weight,
                index,
                surface,
                vertex_rgb,
            });
        }
        let inverse = spans.take(skin.inverse_bind_matrices, Role::Bind)?;
        for mesh in &meshes {
            let vertices = mesh.position.count;
            if vertices < 3
                || mesh.index.count < 3
                || !mesh.index.count.is_multiple_of(3)
                || [mesh.normal.count, mesh.joint.count, mesh.weight.count] != [vertices; 3]
            {
                return Err(invalid(
                    "meshes",
                    "expected full indexed triangles and parallel per-vertex attributes",
                ));
            }
        }
        Ok(OpenProfile {
            skin,
            animations: &doc.animations,
            skeleton,
            spans,
            meshes,
            inverse,
            material_order,
            mesh_root_order,
        })
    }
}

type DirectOpen<'d, 'b> =
    OpenProfile<'d, 'b, DIRECT_MAX_JOINTS, DIRECT_MAX_TABLE, DIRECT_MAX_NODES>;

impl<'b> DirectProfile<'b> {
    fn open_direct(&self) -> Result<(DirectOpen<'_, 'b>, DirectLayout)> {
        let doc = &self.doc;
        if doc.asset.version != "2.0"
            || doc.asset.min_version.as_deref().is_some_and(|v| v != "2.0")
        {
            return Err(unsupported("asset.version", "only glTF 2.0 is supported"));
        }
        let ([skin], [graph]) = (&*doc.skins, &*doc.scenes) else {
            return Err(unsupported(
                "asset",
                "expected one embedded skin and one scene",
            ));
        };
        let parts = doc.meshes.len();
        if parts == 0 || doc.animations.is_empty() || doc.materials.is_empty() {
            return Err(unsupported(
                "asset",
                "expected skinned meshes, explicit materials and named clips",
            ));
        }
        let (skeleton, roots) = skeleton::<DIRECT_MAX_JOINTS, DIRECT_MAX_NODES, DIRECT_MAX_PARTS>(
            &doc.nodes,
            &graph.nodes,
            doc.scene,
            skin,
            parts,
        )?;
        let mut primitives = Vec::with_capacity(parts);
        let mut material_order = Vec::with_capacity(parts);
        let mut used_materials = [false; DIRECT_MAX_MATERIALS];
        for &mesh in &roots.mesh_order[..parts] {
            let [primitive] = &*doc.meshes[mesh].primitives else {
                return Err(unsupported(
                    "meshes",
                    "each direct root requires one indexed primitive",
                ));
            };
            if primitive.mode.unwrap_or(4) != 4 {
                return Err(unsupported(
                    "meshes.mode",
                    "only ordered indexed triangles are supported",
                ));
            }
            let slot = primitive
                .material
                .filter(|&i| i < doc.materials.len())
                .ok_or_else(|| {
                    invalid(
                        "materials",
                        "each direct primitive requires a valid explicit material",
                    )
                })?;
            primitives.push(&**primitive);
            material_order.push(slot);
            used_materials[slot] = true;
        }
        if used_materials[..doc.materials.len()].contains(&false) {
            return Err(invalid(
                "materials",
                "unused material outside the direct profile",
            ));
        }
        combined_count(&primitives, &doc.accessors)?;
        let material_table = doc
            .materials
            .iter()
            .map(|m| material(Some(m), true))
            .collect::<Result<Vec<_>>>()?;
        let surfaces = material_order.iter().map(|&i| material_table[i]).collect();
        let open = self.open_spans(skin, skeleton, &primitives, surfaces, false, [None, None])?;
        Ok((
            open,
            DirectLayout {
                nodes: doc.nodes.len(),
                mesh_root_order: roots.nodes[..parts].to_vec(),
                material_order,
                material_slots: doc.materials.len(),
                views: doc.buffer_views.len(),
                accessors: doc.accessors.len(),
            },
        ))
    }
}

fn joint_slots(joint: Span<'_>, row: usize, total: usize) -> Result<[usize; 4]> {
    let slots = std::array::from_fn(|slot| joint.uint(row, slot) as usize);
    if slots.iter().any(|&slot| slot >= total) {
        return Err(invalid(
            "JOINTS_0",
            "joint slot is outside the skin palette",
        ));
    }
    Ok(slots)
}

fn raw_vertex(position: Span<'_>, normal: Span<'_>, row: usize) -> (DVec3, Vec3) {
    (
        DVec3::from_array(position.float::<3>(row).map(f64::from)),
        Vec3::from_array(normal.float::<3>(row)),
    )
}

fn check_vertex((p, n): (DVec3, Vec3)) -> Result<()> {
    if !p.is_finite() || !n.is_normalized() {
        return Err(invalid(
            "mesh attributes",
            "expected finite positions and authored unit normals",
        ));
    }
    Ok(())
}

fn pose_single((matrix, normal): (DMat4, DMat3), p: DVec3, n: Vec3) -> Result<(Vec3, Vec3)> {
    let p = matrix.transform_point3(p).as_vec3();
    let n = (normal * n.as_dvec3())
        .try_normalize()
        .ok_or_else(|| invalid("NORMAL", "pose produced an invalid normal"))?
        .as_vec3();
    Ok((p, n))
}

fn check_posed_position(p: Vec3) -> Result<()> {
    if !p.is_finite() || p.abs().max_element() > 8192. {
        return Err(invalid(
            "POSITION",
            "posed position does not fit native coordinates",
        ));
    }
    Ok(())
}

fn check_indices(index: Span<'_>, vertices: usize) -> Result<Vec<u32>> {
    let mut indices = Vec::with_capacity(index.count);
    for i in 0..index.count {
        let value = index.uint(i, 0);
        if value as usize >= vertices {
            return Err(invalid(
                "indices",
                "triangle index is outside the position rows",
            ));
        }
        indices.push(value);
    }
    Ok(indices)
}

fn distinct(a: usize, b: usize) -> Result<()> {
    if a == b {
        return Err(unsupported(
            "WEIGHTS_0",
            "two active influences must refer to distinct joints",
        ));
    }
    Ok(())
}

pub(super) fn prepare(bytes: &[u8], key: usize, mode: WeightMode) -> Result<Snapshot> {
    prepare_at(bytes, Sampling::Key(key), mode)
}

pub(super) fn prepare_at(bytes: &[u8], sampling: Sampling, mode: WeightMode) -> Result<Snapshot> {
    let parsed = LegacyProfile::new(bytes)?;
    native_snapshot(parsed.open()?, sampling, mode)
}

pub(super) enum PortableUse<'a> {
    Package,
    Sample {
        sampling: Sampling,
        clip: Option<&'a str>,
    },
}

pub(super) fn prepare_portable(
    bytes: &[u8],
    request: PortableUse<'_>,
    mode: WeightMode,
) -> Result<Snapshot> {
    let parsed = PortableProfile::new(bytes)?;
    let open = parsed.open()?;
    let (sampling, clip, packaging) = match request {
        PortableUse::Package => (Sampling::Key(0), None, true),
        PortableUse::Sample { sampling, clip } => (sampling, clip, false),
    };
    let selected = select_clip(open.animations, clip, packaging)?;
    if open.animations.len() == 1 {
        return native_snapshot(open, sampling, mode);
    }
    let OpenProfile {
        skin,
        animations,
        mut skeleton,
        mut spans,
        meshes,
        inverse,
        material_order,
        mesh_root_order,
    } = open;
    let checked = validate_animations(animations, &mut skeleton, &mut spans)?;
    spans.complete()?;
    let defaults = skeleton.locals.clone();
    let mut snapshot = |ordinal: usize, sampling: Sampling| {
        let clip = &checked[ordinal];
        let frame = require_frame(resolve_frame(clip.times, sampling), clip.times, sampling)?;
        skeleton.locals.copy_from_slice(&defaults);
        for &track in &clip.tracks {
            track.apply_checked(frame, &mut skeleton.locals);
        }
        let palette = palette(skin, &skeleton, inverse)?;
        bake_snapshot(
            &meshes,
            &palette,
            NativeSample {
                name: &animations[ordinal].name,
                frame,
                keys: clip.times.count,
            },
            mode,
            material_order,
        )
    };
    if packaging {
        // Verify both first native poses before publication, including exact
        // native JSON budgets. Do not retain both generated Scenes at once.
        drop(snapshot(1, Sampling::Key(0))?);
    }
    let mut result = snapshot(selected, sampling)?;
    result.clips = clip_infos(animations, &checked);
    result.mesh_root_order = mesh_root_order;
    Ok(result)
}

fn native_snapshot<const J: usize, const T: usize, const N: usize>(
    open: OpenProfile<'_, '_, J, T, N>,
    sampling: Sampling,
    mode: WeightMode,
) -> Result<Snapshot> {
    let OpenProfile {
        skin,
        animations,
        mut skeleton,
        mut spans,
        meshes,
        inverse,
        material_order,
        mesh_root_order,
    } = open;
    let animation = &animations[0];
    let (frame, keys) = apply_sample(animation, &mut skeleton, &mut spans, sampling)?;
    spans.complete()?;
    let palette = palette(skin, &skeleton, inverse)?;
    let mut result = bake_snapshot(
        &meshes,
        &palette,
        NativeSample {
            name: &animation.name,
            frame,
            keys,
        },
        mode,
        material_order,
    )?;
    result.mesh_root_order = mesh_root_order;
    Ok(result)
}

struct NativeSample<'a> {
    name: &'a str,
    frame: Frame,
    keys: usize,
}

fn bake_snapshot(
    meshes: &[MeshSpans<'_>],
    palette: &[(DMat4, DMat3)],
    NativeSample { name, frame, keys }: NativeSample<'_>,
    mode: WeightMode,
    material_order: Option<[usize; 2]>,
) -> Result<Snapshot> {
    let (mut vertices, mut triangles, mut blended_vertices) = (0, 0, 0);
    let mut wide_vertices = [0; 2];
    let mut vertex_color_rows = 0;
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    let mut objects = Vec::with_capacity(meshes.len());
    for (
        ordinal,
        MeshSpans {
            position,
            normal,
            joint,
            weight,
            index,
            surface,
            vertex_rgb,
        },
    ) in meshes.iter().cloned().enumerate()
    {
        vertices += position.count;
        triangles += index.count / 3;
        let mut positions = Vec::with_capacity(position.count);
        let mut normals = Vec::with_capacity(position.count);
        for i in 0..position.count {
            let row = weight.float::<4>(i);
            let influence = influences(row, mode)?;
            let slots = joint_slots(joint, i, palette.len())?;
            let (p, n) = raw_vertex(position, normal, i);
            check_vertex((p, n))?;
            let (p, n) = match influence {
                Influence::Single(lane) => pose_single(palette[slots[lane]], p, n)?,
                Influence::Two {
                    lanes,
                    weights,
                    sum,
                } => {
                    let [a, b] = lanes.map(|lane| slots[lane]);
                    distinct(a, b)?;
                    let result =
                        blend_two([palette[a], palette[b]], weights, sum, p, n.as_dvec3())?;
                    blended_vertices += 1;
                    result
                }
                Influence::Wide { lanes, count } => {
                    let result = WideInfluence::new(lanes, count, slots, row)?.pose(
                        palette,
                        p,
                        n.as_dvec3(),
                    )?;
                    blended_vertices += 1;
                    wide_vertices[count - 3] += 1;
                    result
                }
            };
            check_posed_position(p)?;
            min = min.min(p);
            max = max.max(p);
            positions.push(p);
            normals.push(n);
        }
        let indices = check_indices(index, position.count)?;
        let geometry = if let Some(rgb) = vertex_rgb {
            vertex_color_rows += rgb.len();
            Geometry::MeshCompactRgb {
                positions,
                indices,
                normals,
                rgb,
            }
        } else {
            Geometry::MeshCompact {
                positions,
                indices,
                normals,
                uv: Vec::new(),
            }
        };
        objects.push(Object {
            double_sided: surface.double_sided,
            id: if material_order.is_some() {
                format!("skeletal-snapshot-{}", ordinal + 1)
            } else {
                "skeletal-snapshot".into()
            },
            position: Vec3::ZERO,
            material: surface.material,
            geometry,
            base_color_texture: None,
            metallic_roughness_texture: None,
            normal_texture: None,
        });
    }
    let mut scene = Scene::demo();
    scene.objects = objects;
    let object_count = scene.objects.len();
    crate::frame_import(
        &mut scene,
        &ImportReport {
            objects: object_count,
            vertices,
            triangles,
            min: min.to_array(),
            max: max.to_array(),
            warnings: Vec::new(),
        },
    );
    scene.validate()?;
    let compact = scene.compact_save_size()?;
    Ok(Snapshot {
        scene,
        animation: name.to_owned(),
        time: frame.time as f32,
        sample_time: frame.time,
        sample_interval: frame.interval,
        keys,
        joints: palette.len(),
        vertices,
        triangles,
        blended_vertices,
        wide_vertices,
        vertex_color_rows,
        material_order,
        mesh_root_order: None,
        compact,
        clips: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skeletal_blended_normal_is_the_weighted_joint_direction() {
        let turn = DMat4::from_cols(
            DVec4::Y,
            -DVec4::X,
            DVec4::Z,
            DVec4::new(0.5, -0.25, 0., 1.),
        );
        let (p, n) = blend_two(
            [(DMat4::IDENTITY, DMat3::IDENTITY), (turn, linear(turn))],
            [0.25, 0.75],
            1.,
            DVec3::new(1., -0.5, 0.25),
            DVec3::new(0.6, 0., 0.8),
        )
        .unwrap();
        assert_eq!(p, Vec3::new(1., 0.4375, 0.25));
        let expected = DVec3::new(0.15, 0.45, 0.8).normalize().as_vec3();
        let inverse_of_blend = DVec3::new(0.24, 0.72, 0.8).normalize().as_vec3();
        assert!(n.distance(expected) < 1e-7);
        assert!(n.distance(inverse_of_blend) > 0.1);
    }

    #[test]
    fn skeletal_blended_normal_refuses_cancellation_not_a_singular_position_blend() {
        let turn = DMat4::from_cols(-DVec4::X, -DVec4::Y, DVec4::Z, DVec4::W);
        let transforms = [(DMat4::IDENTITY, DMat3::IDENTITY), (turn, linear(turn))];
        for weights in [[0.5, 0.5], [0.500025, 0.499975]] {
            let err = blend_two(transforms, weights, 1., DVec3::Z, DVec3::X).unwrap_err();
            assert_eq!(
                (err.code, err.path.as_str()),
                ("invalid_skeletal_glb", "NORMAL")
            );
        }
        let (p, n) = blend_two(transforms, [0.5, 0.5], 1., DVec3::Z, DVec3::Z).unwrap();
        assert_eq!((p, n), (Vec3::Z, Vec3::Z));
    }

    #[test]
    fn skeletal_material_alpha_denotes_one_before_rounding() {
        for text in ["1", "1.00", "100e-2", "0.00100e+3", "1000.000e-3"] {
            let value: NativeFactor = serde_json::from_str(text).unwrap();
            assert!(value.exact_one, "{text}");
        }
        for text in [
            "0.9999999999999999999",
            "1.0000000000000000001",
            "1000.000000001e-3",
        ] {
            let value: NativeFactor = serde_json::from_str(text).unwrap();
            assert_eq!(value.value, 1.);
            assert!(!value.exact_one, "{text}");
        }
    }
}
