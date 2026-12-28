//! Strict subset: one UV0 color map per opaque or cut-out material, embedded RGB(A)8 PNG.
//! Native bind indices share one copy of both the authored bytes and decoded pixels.
#[path = "stock_top_png.rs"]
mod stock_top_png;
pub(crate) use stock_top_png::StockTopPng;
#[cfg(all(
    test,
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
#[path = "texture_base_color_probe.rs"]
mod base_color_probe;
#[cfg(all(
    test,
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
#[cfg(feature = "desktop")]
pub(crate) use base_color_probe::measured_generic_inflate;
#[cfg(test)]
#[path = "stock_top_png_tests.rs"]
pub(crate) mod stock_top_png_tests;

use crate::tangent_normal as tangent;
use base64::{engine::general_purpose::STANDARD, Engine};
use glam::{DVec2, Vec3, Vec4};
use serde::{de::Error as _, Deserialize, Deserializer, Serialize, Serializer};
use std::sync::{Arc, LazyLock, OnceLock, Weak};

pub const MAX_IMAGES: usize = 64;
pub const MAX_BYTES: usize = 64 * 1024 * 1024;
pub(crate) const MAX_TEXELS: usize = 134_217_728;
pub(crate) const MAX_ONE: usize = 67_108_864;
pub(crate) const MAX_TANGENT_VERTICES: usize = 131_072;

#[derive(Debug, Clone, Copy)]
pub struct Fault(pub &'static str, pub &'static str);
pub const INVALID: Fault = Fault("invalid_texture", "invalid embedded PNG or texture binding");
pub const UNSUPPORTED: Fault = Fault(
    "unsupported_texture",
    "expected static embedded RGB8/RGBA8 PNG and OPAQUE or MASK UV0 repeat/nearest base color",
);
pub const BUDGET: Fault = Fault(
    "texture_budget",
    "texture count, encoded bytes or pixel dimensions exceed the scene budget",
);
const MASK_TRNS: Fault = Fault(
    "unsupported_texture",
    "masked PNG requires explicit RGBA8 or RGB8 without a tRNS transparency key",
);
pub(crate) const NORMAL_PROFILE: Fault = Fault(
    "unsupported_texture",
    "normal map requires OPAQUE or binary MASK triangles with a valid authored NORMAL/TANGENT frame, UV0 and forward RGB8/RGBA8 PNG data",
);
pub(crate) const METALLIC_ROUGHNESS_PROFILE: Fault = Fault(
    "unsupported_texture",
    "metallic-roughness texture requires an opaque static RGB8/RGBA8 PNG on UV0",
);
#[cfg(not(feature = "gpu"))]
pub(crate) const METALLIC_ROUGHNESS_GPU: &str =
    "GPU does not support metallic-roughness PNG maps; use the CPU backend";
pub(crate) const NORMAL_COUNT: Fault = Fault(
    "texture_budget",
    "authored normal frames exceed 131072 vertices per scene",
);
#[cfg(not(feature = "gpu"))]
pub(crate) const NORMAL_GPU: &str =
    "GPU does not support tangent-space normal maps; use the CPU backend";
#[cfg(not(feature = "gpu"))]
pub const BACKEND: &str = "textured materials currently require the CPU rasterizer";

#[derive(Default)]
pub struct Budget {
    external_page: bool,
    count: usize,
    bytes: usize,
    texels: usize,
}

#[derive(Debug, Copy, Clone)]
struct Shape {
    w: usize,
    h: usize,
    channels: usize,
}

fn shape_profile(bytes: &[u8], external: bool) -> Result<Shape, Fault> {
    let (encoded, dimension, texels) = if external {
        (
            rozzmodeling_assets::MAX_IMAGE_BYTES,
            8192,
            rozzmodeling_assets::MAX_IMAGE_TEXELS,
        )
    } else {
        (MAX_BYTES, 8192, MAX_ONE)
    };
    if bytes.len() > encoded {
        return Err(BUDGET);
    }
    if bytes.get(..16) != Some(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR") || bytes.len() < 33 {
        return Err(INVALID);
    }
    let word = |p| u32::from_be_bytes(<[u8; 4]>::try_from(&bytes[p..p + 4]).unwrap()) as usize;
    let (w, h) = (word(16), word(20));
    if w == 0 || h == 0 {
        return Err(INVALID);
    }
    if w > dimension || h > dimension || w * h > texels {
        return Err(BUDGET);
    }
    let channels = match (bytes[24], bytes[25]) {
        (8, 2) => 3,
        (8, 6) => 4,
        _ => return Err(UNSUPPORTED),
    };
    if bytes[26] != 0 || bytes[27] != 0 || bytes[28] > 1 {
        return Err(INVALID);
    }
    Ok(Shape { w, h, channels })
}

impl Budget {
    /// Propagate provenance only from an already constructed native Image;
    /// untrusted inline JSON/imports can never opt into an external budget.
    pub(crate) fn charge_image(&mut self, image: &Image) -> Result<(), Fault> {
        self.external_page |= image.0.external;
        self.charge(image.bytes())
    }
    #[cfg(feature = "gpu")]
    pub(crate) fn max_role_texels(&self) -> usize {
        if self.external_page {
            rozzmodeling_assets::MAX_PAGE_TEXELS
        } else {
            MAX_TEXELS
        }
    }
    pub(crate) fn for_table(images: &[Image]) -> Self {
        Self {
            external_page: images.iter().any(|i| i.0.external),
            ..Self::default()
        }
    }
    /// No inflater, output buffer or embedded-byte copy before all totals fit.
    pub fn charge(&mut self, bytes: &[u8]) -> Result<(), Fault> {
        let s = shape_profile(bytes, self.external_page)?;
        let (encoded, texels) = if self.external_page {
            (
                rozzmodeling_assets::MAX_PAGE_IMAGE_BYTES,
                rozzmodeling_assets::MAX_PAGE_TEXELS,
            )
        } else {
            (MAX_BYTES, MAX_TEXELS)
        };
        self.count += 1;
        self.bytes += bytes.len();
        self.texels += s.w * s.h;
        if self.count > MAX_IMAGES || self.bytes > encoded || self.texels > texels {
            Err(BUDGET)
        } else {
            Ok(())
        }
    }
}

#[derive(Debug)]
struct Data {
    // Only the pinned store loader can opt in; legacy JSON never selects this domain.
    external: bool,
    bytes: Box<[u8]>,
    decoded: OnceLock<Result<Pixels, Fault>>,
}
#[derive(Debug, Clone)]
pub struct Image(Arc<Data>);

// A shadow certificate can remember the exact image allocation without
// retaining the old bytes or treating a reused allocation's address as equal.
pub struct ImageIdentity(Weak<Data>);
impl ImageIdentity {
    pub fn matches(&self, image: &Image) -> bool {
        self.0.as_ptr() == Arc::as_ptr(&image.0)
    }
}
impl PartialEq for Image {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0) || self.bytes() == other.bytes()
    }
}
impl Image {
    pub fn new(bytes: Vec<u8>) -> Result<Self, Fault> {
        Self::from_store(bytes, false)
    }
    pub(crate) fn from_store(bytes: Vec<u8>, external: bool) -> Result<Self, Fault> {
        shape_profile(&bytes, external)?;
        Ok(Self(Arc::new(Data {
            external,
            bytes: bytes.into_boxed_slice(),
            decoded: OnceLock::new(),
        })))
    }
    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_texels(&self) -> Result<usize, Fault> {
        let s = shape_profile(self.bytes(), self.0.external)?;
        Ok(s.w * s.h)
    }
    pub fn identity(&self) -> ImageIdentity {
        ImageIdentity(Arc::downgrade(&self.0))
    }
    pub fn validate_role(&self, masked: bool) -> Result<(), Fault> {
        let pixels = self.pixels()?;
        if masked && pixels.has_trns {
            return Err(MASK_TRNS);
        }
        Ok(())
    }
    pub(crate) fn validate_normal_role(&self) -> Result<(), Fault> {
        let pixels = self.pixels()?;
        if !*pixels.forward_normals.get_or_init(|| {
            #[cfg(all(
                test,
                target_os = "linux",
                target_arch = "x86_64",
                target_pointer_width = "64"
            ))]
            base_color_probe::scanned_forward_normals();
            pixels
                .bytes
                .chunks_exact(pixels.shape.channels)
                .all(|v| v[2] >= 128)
        }) {
            return Err(NORMAL_PROFILE);
        }
        Ok(())
    }
    pub fn same_storage(&self, other: &Image) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
    pub fn retained_bytes(&self) -> usize {
        self.0.bytes.len()
            + self
                .0
                .decoded
                .get()
                .and_then(|r| r.as_ref().ok())
                .map_or(0, |p| p.bytes.capacity())
    }
    pub fn bytes(&self) -> &[u8] {
        &self.0.bytes
    }
    pub(crate) fn rgba8(&self) -> Result<(u32, u32, Vec<u8>), Fault> {
        let px = self.pixels()?;
        let out = if px.shape.channels == 4 {
            px.bytes.clone()
        } else {
            let mut v = Vec::with_capacity(px.bytes.len() / 3 * 4);
            for c in px.bytes.as_chunks::<3>().0 {
                v.extend_from_slice(&[c[0], c[1], c[2], 255]);
            }
            v
        };
        Ok((px.shape.w as u32, px.shape.h as u32, out))
    }
    pub fn pixels(&self) -> Result<&Pixels, Fault> {
        self.0
            .decoded
            .get_or_init(|| decode(self.bytes(), self.0.external))
            .as_ref()
            .map_err(|e| *e)
    }
}
impl Serialize for Image {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        if self.0.external {
            return Err(serde::ser::Error::custom(
                "oversized asset page must be saved as an external store, never as inline JSON",
            ));
        }
        s.collect_str(&base64::display::Base64Display::new(
            self.bytes(),
            &STANDARD,
        ))
    }
}
impl<'de> Deserialize<'de> for Image {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let text = String::deserialize(d)?;
        if text.len() > MAX_BYTES.div_ceil(3) * 4 {
            return Err(D::Error::custom(BUDGET.1));
        }
        let bytes = STANDARD.decode(text).map_err(D::Error::custom)?;
        Self::new(bytes).map_err(|e| D::Error::custom(e.1))
    }
}

/// Per base-color edge, never per PNG: another material may bind the same bytes differently.
#[derive(Debug, Default, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BaseColorFilter {
    #[default]
    Nearest,
    Linear,
}
impl BaseColorFilter {
    pub(crate) fn is_nearest(&self) -> bool {
        *self == Self::Nearest
    }
}

pub(crate) const LINEAR_PROFILE: Fault = Fault(
    "unsupported_texture",
    "LINEAR base color requires a one-sided static OPAQUE UV0 RGB(A)8 PNG with only base color and explicit un-mipmapped repeat sampling",
);

#[derive(Debug, Copy, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Binding {
    pub image: usize,
    #[serde(default, skip_serializing_if = "BaseColorFilter::is_nearest")]
    pub filter: BaseColorFilter,
    pub alpha_factor: f32,
    /// Absent means OPAQUE; a threshold opts into binary MASK coverage.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "cutoff_field"
    )]
    pub alpha_cutoff: Option<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Paint {
    pub image: Image,
    pub filter: BaseColorFilter,
    pub alpha_factor: f32,
    pub alpha_cutoff: Option<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetallicRoughnessBinding {
    pub image: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NormalBinding {
    pub image: usize,
    pub scale: f32,
    #[serde(rename = "tangents_f32le", with = "packed_tangents")]
    pub tangents: Arc<[Vec4]>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NormalPaint {
    pub image: Image,
    pub scale: tangent::Scale,
    pub tangents: Arc<[Vec4]>,
}

pub(crate) fn validate_normal_frames(
    vertex_count: usize,
    indices: &[u32],
    tangents: &[Vec4],
    normal: impl Fn(usize) -> Vec3,
) -> Result<(), Fault> {
    if vertex_count > MAX_TANGENT_VERTICES {
        return Err(NORMAL_COUNT);
    }
    if vertex_count == 0
        || indices.is_empty()
        || !indices.len().is_multiple_of(3)
        || tangents.len() != vertex_count
    {
        return Err(INVALID);
    }
    // Validate every vertex normal/tangent is finite, roughly unit-length,
    // has valid handedness sign (+1/-1), and is not collinear with N.
    // Smooth curved organic scans & garments routinely exceed a 30-degree
    // per-triangle cone; the GPU fragment shader already performs exact
    // per-pixel Gram-Schmidt orthonormalization (`normalize(t0 - n * dot(n, t0))`).
    for i in 0..vertex_count {
        let n = normal(i);
        let t = tangents.get(i).ok_or(INVALID)?;
        let tv = t.truncate();
        if !n.is_finite()
            || !tv.is_finite()
            || (n.length_squared() - 1.0).abs() > 0.02
            || (tv.length_squared() - 1.0).abs() > 0.02
            || (t.w != 1.0 && t.w != -1.0)
            || n.normalize().dot(tv.normalize()).abs() > 0.25
        {
            return Err(NORMAL_PROFILE);
        }
    }
    for ids in indices.as_chunks::<3>().0 {
        let [a, b, c] = (*ids).map(|i| i as usize);
        let (Some(ta), Some(tb), Some(tc)) = (tangents.get(a), tangents.get(b), tangents.get(c))
        else {
            return Err(INVALID);
        };
        if ta.w != tb.w || ta.w != tc.w {
            return Err(NORMAL_PROFILE);
        }
    }
    Ok(())
}

mod packed_tangents {
    use super::{Arc, Engine, Vec4, MAX_TANGENT_VERTICES, STANDARD};
    use base64::display::Base64Display;
    use serde::{de::Error as _, Deserialize, Deserializer, Serializer};
    use std::fmt;
    const LIMIT: usize = MAX_TANGENT_VERTICES * 16;

    #[cfg(test)]
    std::thread_local! {
        static RAW_SCRATCH: std::cell::Cell<Option<(usize, usize)>> = const { std::cell::Cell::new(None) };
    }

    // Test the size of the actual raw encoder staging, excluding the existing
    // authored Arc and sink/output (this is not an RSS or total-stack probe).
    #[cfg(test)]
    fn observe_raw_scratch(capacity: usize) {
        RAW_SCRATCH.with(|slot| {
            if let Some((count, peak)) = slot.get() {
                slot.set(Some((count + 1, peak.max(capacity))));
            }
        });
    }

    /// Observed field stagings and peak raw capacity in this thread only.
    #[cfg(test)]
    pub(super) fn measure_raw_scratch<T>(run: impl FnOnce() -> T) -> (T, (usize, usize)) {
        use std::cell::Cell;

        struct Reset<'a>(&'a Cell<Option<(usize, usize)>>);
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                self.0.set(None);
            }
        }
        RAW_SCRATCH.with(|slot| {
            assert!(slot.get().is_none());
            slot.set(Some((0, 0)));
            let _reset = Reset(slot);
            (run(), slot.take().expect("active raw scratch measurement"))
        })
    }

    struct PackedTangents<'a>(&'a [Vec4]);

    impl fmt::Display for PackedTangents<'_> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            // 96 rows are 1,536 raw bytes, two of Base64Display's 768-byte
            // input blocks. Only the final tail can require padding.
            const ROWS_PER_BLOCK: usize = 96;
            let mut raw = [0; ROWS_PER_BLOCK * 16];
            #[cfg(test)]
            observe_raw_scratch(raw.len());

            for rows in self.0.chunks(ROWS_PER_BLOCK) {
                let block = &mut raw[..rows.len() * 16];
                for (bytes, tangent) in block.as_chunks_mut::<16>().0.iter_mut().zip(rows) {
                    for (dst, value) in bytes
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .zip(tangent.to_array())
                    {
                        *dst = value.to_le_bytes();
                    }
                }
                fmt::Display::fmt(&Base64Display::new(block, &STANDARD), f)?;
            }
            Ok(())
        }
    }

    pub fn serialize<S: Serializer>(ts: &[Vec4], s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::Error as _;
        if ts.is_empty() || ts.len() > MAX_TANGENT_VERTICES {
            return Err(S::Error::custom("invalid authored tangent stream length"));
        }
        s.collect_str(&PackedTangents(ts))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Arc<[Vec4]>, D::Error> {
        let text = String::deserialize(d)?;
        if text.len() > LIMIT.div_ceil(3) * 4 {
            return Err(D::Error::custom(
                "authored tangent stream exceeds its budget",
            ));
        }
        let bytes = STANDARD.decode(text).map_err(D::Error::custom)?;
        if bytes.is_empty() || bytes.len() > LIMIT || !bytes.len().is_multiple_of(16) {
            return Err(D::Error::custom("invalid authored tangent stream length"));
        }
        Ok(bytes
            .as_chunks::<16>()
            .0
            .iter()
            .map(|b| {
                Vec4::from_array(
                    [0, 4, 8, 12].map(|i| f32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])),
                )
            })
            .collect())
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn max_authored_tangents_use_bounded_raw_encoder_staging() {
            let binding = super::super::NormalBinding {
                image: 0,
                scale: 0.625,
                tangents: vec![Vec4::new(1.0, -0.0, 0.0, -1.0); 32_768].into(),
            };
            // Actual native field serializer into a non-retaining write sink.
            let (result, (calls, measured)) =
                measure_raw_scratch(|| serde_json::to_writer(std::io::sink(), &binding));
            result.unwrap();
            assert_eq!(calls, 1, "one serializer field staging");
            assert!(measured != 0, "raw staging tap did not execute");
            assert!(
                measured <= 1536,
                "actual raw tangent staging: {measured} bytes; expected at most 1536"
            );
        }

        // Distinct exact IEEE-754 words, generated independently of the
        // streaming path. For large cases vary later rows so whole-block
        // swaps cannot hide behind an otherwise periodic pattern.
        fn bits_at(row: usize) -> [u32; 4] {
            let mut words = [
                [0xbf80_0000, 0x8000_0000, 0, 0xbf80_0000],
                [0x3f19_999a, 0x3f4c_cccd, 0x8000_0000, 0x3f80_0000],
                [0x8000_0000, 0xbf80_0000, 0, 0xbf80_0000],
            ][row % 3];
            if row >= 3 {
                words[2] = 0x3300_0000 | row as u32;
            }
            words
        }

        fn fixture(count: usize) -> (super::super::NormalBinding, Vec<u8>) {
            let canonical: Vec<_> = (0..count)
                .flat_map(bits_at)
                .flat_map(u32::to_le_bytes)
                .collect();
            let binding = super::super::NormalBinding {
                image: 3,
                scale: 0.625,
                tangents: (0..count)
                    .map(|row| Vec4::from_array(bits_at(row).map(f32::from_bits)))
                    .collect::<Vec<_>>()
                    .into(),
            };
            (binding, canonical)
        }

        fn expected_json(raw: &[u8]) -> String {
            format!(
                r#"{{"image":3,"scale":0.625,"tangents_f32le":"{}"}}"#,
                STANDARD.encode(raw)
            )
        }

        #[test]
        fn tangent_chunks_match_independent_one_shot_base64_and_native_wire() {
            let fixed_golden = [
                "AACAvwAAAIAAAAAAAACAvw==",
                "AACAvwAAAIAAAAAAAACAv5qZGT/NzEw/AAAAgAAAgD8=",
                "AACAvwAAAIAAAAAAAACAv5qZGT/NzEw/AAAAgAAAgD8AAACAAACAvwAAAAAAAIC/",
            ];
            for count in [
                1, 2, 3, 47, 48, 49, 95, 96, 97, 98, 99, 191, 192, 193, 1_003, 32_767, 32_768,
            ] {
                let (binding, raw) = fixture(count);
                let expected = expected_json(&raw);
                let (actual, (calls, peak)) =
                    measure_raw_scratch(|| serde_json::to_string(&binding));
                let actual = actual.unwrap();
                assert_eq!(actual, expected, "changed compact JSON at {count} rows");
                assert_eq!(calls, 1, "one field at {count} rows");
                assert!(
                    (1..=1536).contains(&peak),
                    "unexpected raw scratch at {count}: {peak}"
                );
                if count <= 3 {
                    let golden = format!(
                        r#"{{"image":3,"scale":0.625,"tangents_f32le":"{}"}}"#,
                        fixed_golden[count - 1]
                    );
                    assert_eq!(actual, golden);
                }
                let reopened: super::super::NormalBinding = serde_json::from_str(&actual).unwrap();
                assert_eq!(reopened.tangents.len(), count);
                for (i, row) in reopened.tangents.iter().enumerate() {
                    assert_eq!(row.to_array().map(f32::to_bits), bits_at(i));
                }
            }
            for count in [0, super::super::MAX_TANGENT_VERTICES + 1] {
                let (invalid, _) = fixture(count);
                let (result, (calls, peak)) =
                    measure_raw_scratch(|| serde_json::to_writer(std::io::sink(), &invalid));
                assert!(result.unwrap_err().is_data());
                assert_eq!((calls, peak), (0, 0));
            }
        }

        #[test]
        fn tangent_compact_writer_bubbles_actual_partial_sink_errors_without_writing_a_tail() {
            use std::io::{self, Write};

            struct LimitedWriter {
                kept: Vec<u8>,
                remaining: usize,
                refused: usize,
            }
            impl Write for LimitedWriter {
                fn write(&mut self, data: &[u8]) -> io::Result<usize> {
                    if self.remaining == 0 {
                        self.refused += 1;
                        return Err(io::Error::new(
                            io::ErrorKind::BrokenPipe,
                            "injected tangent sink fault",
                        ));
                    }
                    let take = data.len().min(self.remaining);
                    self.kept.extend_from_slice(&data[..take]);
                    self.remaining -= take;
                    Ok(take)
                }
                fn flush(&mut self) -> io::Result<()> {
                    Ok(())
                }
            }

            let (binding, raw) = fixture(193);
            let expected = expected_json(&raw);
            let key = "\"tangents_f32le\":\"";
            let data = expected.find(key).unwrap() + key.len();
            // Cut off partway through Base64Display's second and third
            // encoded fragments, with the latter across the new outer page.
            for limit in [data + 1024 + 17, data + 2048 + 7, expected.len() - 1] {
                let mut sink = LimitedWriter {
                    kept: Vec::new(),
                    remaining: limit,
                    refused: 0,
                };
                let failure = serde_json::to_writer(&mut sink, &binding).unwrap_err();
                assert_eq!(failure.io_error_kind(), Some(io::ErrorKind::BrokenPipe));
                assert!(failure.to_string().contains("injected tangent sink fault"));
                assert_eq!(sink.refused, 1);
                assert_eq!(sink.kept, expected.as_bytes()[..limit]);
            }
        }

        #[test]
        fn current_native_compact_sink_accepts_exact_limit_and_refuses_one_valid_byte_more() {
            use crate::scene::{Geometry, Material, Object, Scene, MAX_SCENE_BYTES};
            use glam::{Vec2, Vec3};

            let panel = |id: &str, count: usize| Object {
                double_sided: false,
                id: id.into(),
                position: Vec3::ZERO,
                material: Material {
                    base_color: Vec3::splat(0.5),
                    roughness: 0.5,
                    metallic: 0.0,
                },
                geometry: Geometry::Mesh {
                    positions: [Vec3::ZERO, Vec3::X, Vec3::Y]
                        .into_iter()
                        .cycle()
                        .take(count)
                        .collect(),
                    indices: (0..count as u32).collect(),
                    normals: vec![Vec3::Z; count],
                    uv: [Vec2::Y, Vec2::ONE, Vec2::ZERO]
                        .into_iter()
                        .cycle()
                        .take(count)
                        .collect(),
                },
                base_color_texture: None,
                metallic_roughness_texture: None,
                normal_texture: None,
            };
            let mut scene = Scene::empty();
            scene
                .images
                .push(super::super::make_test_image(1, 1, 3, &[128, 128, 255]));
            // Fill most of the 48 MiB inline JSON budget with a valid ancillary
            // PNG chunk so the remaining gap fits comfortably within MAX_TRIANGLES.
            let pad_png = |bytes: &[u8], exact: usize| -> Vec<u8> {
                let ins = bytes.len() - 12;
                let chunk_bytes = exact - bytes.len() - 12;
                let mut out = Vec::with_capacity(exact);
                out.extend_from_slice(&bytes[..ins]);
                out.extend_from_slice(&(chunk_bytes as u32).to_be_bytes());
                let crc_at = out.len();
                out.extend_from_slice(b"tEXtComment\0");
                out.resize(crc_at + 4 + chunk_bytes, b'x');
                let crc = crc32fast::hash(&out[crc_at..]);
                out.extend_from_slice(&crc.to_be_bytes());
                out.extend_from_slice(&bytes[ins..]);
                out
            };
            let filler_img = super::super::Image::new(pad_png(
                super::super::make_test_image(1, 1, 3, &[1, 2, 3]).bytes(),
                35 * 1024 * 1024,
            ))
            .unwrap();
            scene.images.push(filler_img);
            let mut normal = panel("coherent-frames", 195);
            normal.normal_texture = Some(Box::new(super::super::NormalBinding {
                image: 0,
                scale: 0.625,
                tangents: vec![Vec4::new(1.0, -0.0, 0.0, -1.0); 195].into(),
            }));
            scene.objects = vec![normal, panel("size-fixture", 12)];
            let initial_bytes = serde_json::to_vec(&scene).unwrap().len();
            let remaining = MAX_SCENE_BYTES - initial_bytes;
            let short_faces = remaining / 6;
            let extended = remaining % 6;
            let set_long_index = |s: &mut Scene, n: usize| {
                let Geometry::Mesh { indices, .. } = &mut s.objects[1].geometry else {
                    unreachable!()
                };
                // Vertex 10 is already referenced and coincides with vertex
                // 1. This preserves orientation/geometry and adds one ASCII
                // digit, without changing an ID or using malformed geometry.
                indices[12 + n * 3 + 1] = 10;
            };
            let Geometry::Mesh { indices, .. } = &mut scene.objects[1].geometry else {
                unreachable!()
            };
            // Every appended valid untextured face adds exactly ",0,1,2".
            indices.extend(std::iter::repeat_n([0, 1, 2], short_faces).flatten());
            for i in 0..extended {
                set_long_index(&mut scene, i);
            }
            scene.validate().unwrap();
            let (at_limit, (calls, peak)) = measure_raw_scratch(|| scene.compact_save_size());
            assert_eq!(at_limit.unwrap(), MAX_SCENE_BYTES);
            assert_eq!(calls, 1);
            assert!((1..=1536).contains(&peak));
            assert_eq!(serde_json::to_vec(&scene).unwrap().len(), MAX_SCENE_BYTES);

            set_long_index(&mut scene, extended);
            scene.validate().unwrap();
            assert_eq!(
                serde_json::to_vec(&scene).unwrap().len(),
                MAX_SCENE_BYTES + 1
            );
            let failure = scene.compact_save_size().unwrap_err();
            assert_eq!(
                (failure.code, failure.path.as_str()),
                ("budget_exceeded", "$")
            );
        }
    }
}

pub fn cutoff_field<'de, D: Deserializer<'de>>(d: D) -> Result<Option<f32>, D::Error> {
    f32::deserialize(d).map(Some)
}

pub fn valid_alpha(factor: f32, cutoff: Option<f32>) -> bool {
    (0.0..=1.0).contains(&factor) && cutoff.is_none_or(|n| n.is_finite() && n >= 0.0)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mask {
    factor: f32,
    cutoff: f32,
}
impl Paint {
    pub fn mask(&self) -> Option<Mask> {
        self.alpha_cutoff.map(|cutoff| Mask {
            factor: self.alpha_factor,
            cutoff,
        })
    }
}
impl Mask {
    #[inline]
    pub fn keeps(self, alpha: u8) -> bool {
        // Alpha, unlike sRGB color, is a linear coverage, not premultiplied.
        (f32::from(alpha) / 255.0) * self.factor >= self.cutoff
    }
    pub(crate) fn first_visible_byte(self) -> u16 {
        // Match CPU f32 coverage exactly. Both binary ray visibility and
        // the shader compare bytes, not a second rounded divide/multiply.
        let (mut lo, mut hi) = (0u16, 256u16);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.keeps(mid as u8) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        lo
    }

    pub fn hides_all(self) -> bool {
        !self.keeps(255)
    }
    pub fn keeps_all(self) -> bool {
        self.keeps(0)
    }
}

#[derive(Debug)]
pub struct Pixels {
    shape: Shape,
    bytes: Vec<u8>,
    has_trns: bool,
    forward_normals: OnceLock<bool>,
}

fn decode(bytes: &[u8], external: bool) -> Result<Pixels, Fault> {
    #[cfg(all(
        test,
        target_os = "linux",
        target_arch = "x86_64",
        target_pointer_width = "64"
    ))]
    base_color_probe::entered_decode();
    let s = shape_profile(bytes, external)?;
    // Reject APNG even if a decoder would quietly present its default frame.
    // Check exact chunk closure so bytes after IEND never round-trip as valid.
    let mut at = 8;
    let mut has_trns = false;
    loop {
        let header = bytes.get(at..at + 8).ok_or(INVALID)?;
        let n = u32::from_be_bytes(header[..4].try_into().unwrap()) as usize;
        let end = at
            .checked_add(n)
            .and_then(|x| x.checked_add(12))
            .filter(|&x| x <= bytes.len())
            .ok_or(INVALID)?;
        match &header[4..] {
            b"acTL" | b"fcTL" | b"fdAT" => return Err(UNSUPPORTED),
            b"IEND" => {
                if n != 0 || end != bytes.len() {
                    return Err(INVALID);
                }
                break;
            }
            b"tRNS" => has_trns = true,
            b"IHDR" | b"PLTE" | b"IDAT" => {}
            kind if kind[0] & 32 == 0 => return Err(UNSUPPORTED),
            _ => {}
        }
        at = end;
    }
    let mut options = png::DecodeOptions::default();
    options.set_ignore_checksums(false);
    options.set_skip_ancillary_crc_failures(false);
    options.set_ignore_text_chunk(true);
    options.set_ignore_iccp_chunk(true);
    #[cfg(all(
        test,
        target_os = "linux",
        target_arch = "x86_64",
        target_pointer_width = "64"
    ))]
    base_color_probe::constructed_decoder();
    let mut decoder = png::Decoder::new_with_options(bytes, options);
    decoder.set_limits(png::Limits {
        bytes: if external {
            rozzmodeling_assets::MAX_IMAGE_TEXELS.saturating_mul(4)
        } else {
            MAX_ONE.saturating_mul(4)
        },
    });
    let mut r = decoder.read_info().map_err(|_| INVALID)?;
    let size = s.w * s.h * s.channels;
    if r.output_buffer_size() != size {
        return Err(INVALID);
    }
    let mut pixels = vec![0; size];
    #[cfg(all(
        test,
        target_os = "linux",
        target_arch = "x86_64",
        target_pointer_width = "64"
    ))]
    base_color_probe::requested_pixels();
    let output = r.next_frame(&mut pixels).map_err(|_| INVALID)?;
    if output.buffer_size() != size || output.width as usize != s.w || output.height as usize != s.h
    {
        return Err(INVALID);
    }
    r.finish().map_err(|_| INVALID)?;
    Ok(Pixels {
        shape: s,
        bytes: pixels,
        has_trns,
        forward_normals: OnceLock::new(),
    })
}

static LINEAR: LazyLock<[f32; 256]> = LazyLock::new(|| {
    std::array::from_fn(|v| {
        let x = v as f32 / 255.;
        if x <= 0.04045 {
            x / 12.92
        } else {
            ((x + 0.055) / 1.055).powf(2.4)
        }
    })
});
#[derive(Clone, Copy)]
struct LinearFootprint {
    x: [usize; 2],
    y: [usize; 2],
    fractions: [f32; 2],
}

impl LinearFootprint {
    /// Normalized glTF UVs address texel centers at (i + 1/2)/size. Wrap
    /// first to bound index arithmetic even for large finite UVs, then wrap
    /// each neighbor. Both the raster and its witness use these f32 fractions.
    #[inline]
    fn new(uv: DVec2, [w, h]: [usize; 2]) -> Self {
        let axis = |a: f64, n: usize| {
            let x = a.rem_euclid(1.0) * n as f64 - 0.5;
            let floor = x.floor();
            // x is in [-0.5, n-0.5]. Only one wrap is possible per neighbor.
            let left = if floor < 0.0 { n - 1 } else { floor as usize };
            let right = if left + 1 == n { 0 } else { left + 1 };
            ([left, right], (x - floor) as f32)
        };
        let (x, fx) = axis(uv.x, w);
        let (y, fy) = axis(uv.y, h);
        Self {
            x,
            y,
            fractions: [fx, fy],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub(crate) struct LinearTap {
    texel: [usize; 2],
    rgba8: [u8; 4],
    weight: f64,
}

impl Pixels {
    pub(crate) fn extent(&self) -> [usize; 2] {
        [self.shape.w, self.shape.h]
    }

    pub(crate) fn logical_texel(&self, offset: usize) -> usize {
        offset / self.shape.channels
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_extent(&self) -> [u32; 2] {
        [self.shape.w as u32, self.shape.h as u32]
    }
    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_rgba<'a>(&'a self, scratch: &'a mut Vec<u8>) -> Result<&'a [u8], Fault> {
        if self.shape.channels == 4 {
            return Ok(&self.bytes);
        }
        scratch.clear();
        scratch
            .try_reserve_exact(self.shape.w * self.shape.h * 4)
            .map_err(|_| BUDGET)?;
        for pixel in self.bytes.as_chunks::<3>().0 {
            scratch.extend_from_slice(&[pixel[0], pixel[1], pixel[2], 255]);
        }
        Ok(scratch)
    }

    #[inline]
    pub fn texel(&self, uv: DVec2) -> usize {
        // PNG's first row is glTF's v=0; input coordinates may repeat.
        let coord = |a: f64, edge: usize| ((a.rem_euclid(1.) * edge as f64) as usize).min(edge - 1);
        let s = self.shape;
        (coord(uv.y, s.h) * s.w + coord(uv.x, s.w)) * s.channels
    }
    #[inline]
    pub fn alpha(&self, texel: usize) -> u8 {
        if self.shape.channels == 4 {
            self.bytes[texel + 3]
        } else {
            255
        }
    }
    #[inline]
    pub fn linear_rgb(&self, texel: usize) -> Vec3 {
        Vec3::new(
            LINEAR[self.bytes[texel] as usize],
            LINEAR[self.bytes[texel + 1] as usize],
            LINEAR[self.bytes[texel + 2] as usize],
        )
    }
    #[inline]
    pub(crate) fn linear_repeat(&self, uv: DVec2) -> Vec3 {
        self.blend_repeat(LinearFootprint::new(uv, self.extent()))
    }

    #[inline]
    fn blend_repeat(&self, footprint: LinearFootprint) -> Vec3 {
        let LinearFootprint {
            x: [x0, x1],
            y: [y0, y1],
            fractions: [fx, fy],
        } = footprint;
        let rgb = |x, y| self.linear_rgb((y * self.shape.w + x) * self.shape.channels);
        // Preserve the raster's two horizontal f32 lerps, then the vertical
        // lerp. Do not evaluate it as a different-precision weighted sum.
        rgb(x0, y0)
            .lerp(rgb(x1, y0), fx)
            .lerp(rgb(x0, y1).lerp(rgb(x1, y1), fx), fy)
    }

    /// Report the exact footprint of one already-interpolated camera UV.
    /// Taps are ordered by the footprint, not sorted or merged by wrapped
    /// address. Alpha is reported verbatim but ignored when sampling RGB.
    pub(crate) fn linear_sample_witness(&self, uv: DVec2) -> ([LinearTap; 4], Vec3) {
        let footprint = LinearFootprint::new(uv, self.extent());
        let LinearFootprint {
            x: [x0, x1],
            y: [y0, y1],
            fractions: [fx, fy],
        } = footprint;
        // Report products of the exact f32 fractions used by the lerps. The
        // weights describe the contributions; `linear_rgb` certifies the
        // actual f32 blending order/rounding separately.
        let (fx, fy) = (f64::from(fx), f64::from(fy));
        let taps = [
            ([x0, y0], (1. - fx) * (1. - fy)),
            ([x1, y0], fx * (1. - fy)),
            ([x0, y1], (1. - fx) * fy),
            ([x1, y1], fx * fy),
        ]
        .map(|(texel, weight)| {
            let offset = (texel[1] * self.shape.w + texel[0]) * self.shape.channels;
            let [r, g, b] = self.raw_rgb8(offset);
            let rgba8 = [r, g, b, self.alpha(offset)];
            LinearTap {
                texel,
                rgba8,
                weight,
            }
        });
        (taps, self.blend_repeat(footprint))
    }

    #[inline]
    pub(crate) fn raw_rgb8(&self, texel: usize) -> [u8; 3] {
        [
            self.bytes[texel],
            self.bytes[texel + 1],
            self.bytes[texel + 2],
        ]
    }
    #[cfg(test)]
    fn sample(&self, uv: DVec2) -> Vec3 {
        self.linear_rgb(self.texel(uv))
    }
}

/// The generic JSON byte bound also applies to image strings. Retain at most
/// sixteen parsed image descriptors even for an adversarial long image array.
pub fn image_table<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<Image>, D::Error> {
    struct Table;
    impl<'de> serde::de::Visitor<'de> for Table {
        type Value = Vec<Image>;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("a bounded array of embedded PNGs")
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut a: A,
        ) -> Result<Self::Value, A::Error> {
            let mut out = Vec::new();
            while let Some(i) = a.next_element::<Image>()? {
                if out.len() == MAX_IMAGES {
                    return Err(A::Error::custom(BUDGET.1));
                }
                out.push(i);
            }
            Ok(out)
        }
    }
    d.deserialize_seq(Table)
}

#[cfg(test)]
pub(crate) fn make_test_image(w: u32, h: u32, channels: usize, data: &[u8]) -> Image {
    let mut bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut bytes, w, h);
        encoder.set_color(if channels == 3 {
            png::ColorType::Rgb
        } else {
            png::ColorType::Rgba
        });
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(data).unwrap();
        writer.finish().unwrap();
    }
    Image::new(bytes).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_single_texel_dimension_keeps_four_ordered_taps_and_zero_weight_rows() {
        let image = make_test_image(1, 2, 3, &[248, 17, 36, 12, 222, 51]);
        let p = image.pixels().unwrap();
        let uv = DVec2::new(-1.25, 1.75);
        let (taps, rgb) = p.linear_sample_witness(uv);
        assert_eq!(taps.map(|t| t.texel), [[0, 1], [0, 1], [0, 0], [0, 0]]);
        assert_eq!(
            taps.map(|t| t.rgba8),
            [
                [12, 222, 51, 255],
                [12, 222, 51, 255],
                [248, 17, 36, 255],
                [248, 17, 36, 255]
            ]
        );
        assert_eq!(taps.map(|t| t.weight), [0.75, 0.25, 0., 0.]);
        assert_eq!(
            rgb.to_array().map(f32::to_bits),
            p.linear_repeat(uv).to_array().map(f32::to_bits)
        );
    }

    #[test]
    fn npot_repeats_and_srgb_transfer_ignore_opaque_alpha() {
        let image = make_test_image(
            3,
            2,
            4,
            &[
                255, 0, 0, 0, 0, 255, 0, 42, 0, 0, 255, 99, 128, 128, 128, 0, 10, 10, 10, 255, 11,
                11, 11, 99,
            ],
        );
        let p = image.pixels().unwrap();
        assert_eq!(image.clone().pixels().unwrap() as *const _, p as *const _);
        assert_eq!(p.sample(DVec2::new(0.05, 0.1)), Vec3::X);
        assert_eq!(p.sample(DVec2::new(0.4, 0.1)), Vec3::Y);
        assert_eq!(p.sample(DVec2::new(0.75, 0.1)), Vec3::Z);
        assert!((p.sample(DVec2::new(0.1, 0.8)).x - 0.215_860_5).abs() < 1e-6);
        assert!((p.sample(DVec2::new(0.4, 0.8)).x - 0.003_035_27).abs() < 1e-7);
        assert!((p.sample(DVec2::new(0.8, 0.8)).x - 0.003_346_54).abs() < 1e-7);
        for x in -9..=9 {
            for y in -6..=6 {
                let q = DVec2::new(f64::from(x) + 0.82, f64::from(y) + 0.9);
                assert_eq!(p.sample(q), p.sample(DVec2::new(0.82, 0.9)));
            }
        }
        let encoded = serde_json::to_string(&image).unwrap();
        let reloaded: Image = serde_json::from_str(&encoded).unwrap();
        assert_eq!(image.bytes(), reloaded.bytes());
        assert!(!image.same_storage(&reloaded));
    }
    #[test]
    fn alpha_byte_boundary_equals_cpu_for_extremes_and_exact_thresholds() {
        for factor in [0., f32::MIN_POSITIVE, 0.01, 0.5, 1.] {
            for k in 0..=255 {
                let exact = f32::from(k as u8) / 255. * factor;
                for cutoff in [exact, 0., 0.5, 1.25] {
                    let rule = Mask { factor, cutoff };
                    let first = rule.first_visible_byte();
                    assert!(first <= 256);
                    for a in 0..=255_u8 {
                        assert_eq!(
                            rule.keeps(a),
                            u16::from(a) >= first,
                            "alpha {a}, factor {factor}, cutoff {cutoff}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn mask_boundary_and_rgb_default_alpha_are_linear() {
        let rgba = make_test_image(2, 1, 4, &[255, 255, 255, 254, 0, 0, 0, 255]);
        let p = rgba.pixels().unwrap();
        let rule = Mask {
            factor: 0.5,
            cutoff: 0.5,
        };
        assert!(!rule.keeps(p.alpha(p.texel(DVec2::new(0.25, 0.5)))));
        assert!(rule.keeps(p.alpha(p.texel(DVec2::new(0.75, 0.5)))));
        let rgb = make_test_image(1, 1, 3, &[0, 0, 0]);
        let p = rgb.pixels().unwrap();
        assert!(rule.keeps(p.alpha(p.texel(DVec2::ZERO))));
        assert!(Mask {
            factor: 0.0,
            cutoff: 0.0
        }
        .keeps(0));
        assert!(Mask {
            factor: 1.0,
            cutoff: 1.1
        }
        .hides_all());
    }

    #[test]
    fn a_shadow_image_certificate_does_not_retain_the_image_bytes() {
        let image = make_test_image(1, 1, 4, &[255, 0, 0, 190]);
        let identity = image.identity();
        assert!(identity.matches(&image.clone()));
        let new = Image::new(image.bytes().to_vec()).unwrap();
        assert!(!identity.matches(&new));
        drop(image);
        assert!(identity.0.upgrade().is_none());
    }

    #[test]
    fn global_pixel_budget_precedes_inflation() {
        // The PNG is deliberately corrupt past its header. Going over the
        // combined limit must report the budget without starting any decoder.
        let image = make_test_image(1, 1, 3, &[1, 2, 3]);
        let mut header = image.bytes()[..33].to_vec();
        header[16..20].copy_from_slice(&8192u32.to_be_bytes());
        header[20..24].copy_from_slice(&4096u32.to_be_bytes());
        let forged = Image::new(header).unwrap();
        let mut scene = crate::scene::Scene::demo();
        scene.images = vec![forged.clone(); 5];
        assert_eq!(scene.validate().unwrap_err().code, "texture_budget");
        assert!(forged.0.decoded.get().is_none());
        scene.images.pop();
        assert_eq!(scene.validate().unwrap_err().code, "invalid_texture");
    }
}

#[cfg(test)]
#[path = "texture_linear_tests.rs"]
mod linear_filter_tests;
