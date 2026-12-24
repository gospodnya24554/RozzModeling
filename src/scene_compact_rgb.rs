//! Authored opaque linear RGB. Preserve the exact FLOAT VEC3 payload, not a PNG.
use base64::{display::Base64Display, engine::general_purpose::STANDARD, Engine};
use glam::Vec3;
use serde::{de, ser, Deserializer, Serializer};
use std::{fmt, sync::Arc};

pub(crate) const MAX_ROWS: usize = 32_768;
pub(crate) const BACKEND: &str =
    "authored vertex RGB requires the CPU rasterizer or a preserving GLB/glTF export";
const ROW_BYTES: usize = 12;
const CHARS: usize = ROW_BYTES / 3 * 4;
const BLOCK_ROWS: usize = 64;
const RAW_BYTES: usize = BLOCK_ROWS * ROW_BYTES;

pub(crate) fn valid(rgb: Vec3) -> bool {
    rgb.cmpge(Vec3::ZERO).all() && rgb.cmple(Vec3::ONE).all()
}

struct Packed<'a>(&'a [Vec3]);

impl fmt::Display for Packed<'_> {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut raw = [0; RAW_BYTES];
        for batch in self.0.chunks(BLOCK_ROWS) {
            for (dst, rgb) in raw.as_chunks_mut::<ROW_BYTES>().0.iter_mut().zip(batch) {
                for (word, component) in dst.as_chunks_mut::<4>().0.iter_mut().zip(rgb.to_array()) {
                    *word = component.to_le_bytes();
                }
            }
            fmt::Display::fmt(
                &Base64Display::new(&raw[..batch.len() * ROW_BYTES], &STANDARD),
                out,
            )?;
        }
        Ok(())
    }
}

pub(super) fn serialize<S: Serializer>(rgb: &[Vec3], out: S) -> Result<S::Ok, S::Error> {
    if !(3..=MAX_ROWS).contains(&rgb.len()) || rgb.iter().any(|&v| !valid(v)) {
        return Err(ser::Error::custom(
            "expected 3..32768 finite linear RGB triples in [0,1]",
        ));
    }
    out.collect_str(&Packed(rgb))
}

pub(super) fn deserialize<'de, D: Deserializer<'de>>(input: D) -> Result<Arc<Vec<Vec3>>, D::Error> {
    struct Triples;
    impl de::Visitor<'_> for Triples {
        type Value = Arc<Vec<Vec3>>;

        fn expecting(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
            out.write_str("canonical Base64 of finite little-endian float32 RGB triples")
        }

        fn visit_str<E: de::Error>(self, text: &str) -> Result<Self::Value, E> {
            let count = text.len() / CHARS;
            if !text.len().is_multiple_of(CHARS)
                || !(3..=MAX_ROWS).contains(&count)
                || text.as_bytes().contains(&b'=')
            {
                return Err(E::custom("invalid compact vertex RGB length"));
            }
            let mut rows = Vec::new();
            rows.try_reserve_exact(count)
                .map_err(|_| E::custom("could not allocate compact vertex RGB"))?;
            let mut raw = [0; RAW_BYTES];
            for block in text.as_bytes().chunks(BLOCK_ROWS * CHARS) {
                let read = STANDARD.decode_slice(block, &mut raw).map_err(E::custom)?;
                if read != block.len() / CHARS * ROW_BYTES {
                    return Err(E::custom("invalid compact vertex RGB bytes"));
                }
                for row in raw[..read].as_chunks::<ROW_BYTES>().0 {
                    let words = row.as_chunks::<4>().0;
                    let rgb = Vec3::new(
                        f32::from_le_bytes(words[0]),
                        f32::from_le_bytes(words[1]),
                        f32::from_le_bytes(words[2]),
                    );
                    if !valid(rgb) {
                        return Err(E::custom("nonfinite or out of range compact vertex RGB"));
                    }
                    rows.push(rgb);
                }
            }
            debug_assert_eq!(rows.len(), count);
            Ok(Arc::new(rows))
        }
    }
    input.deserialize_str(Triples)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::{Deserialize, Serialize};

    #[derive(Serialize, Deserialize)]
    struct Native(#[serde(with = "super")] Arc<Vec<Vec3>>);

    #[test]
    fn compact_rgb_roundtrips_exact_bits_across_block_boundaries() {
        for count in [3, 63, 64, 65, 127, 128, 129, MAX_ROWS] {
            let rows: Vec<_> = (0..count)
                .map(|n| {
                    Vec3::new(
                        -0.0,
                        f32::from_bits(n as u32 + 1),
                        f32::from_bits(0x3f000001),
                    )
                })
                .collect();
            let bytes: Vec<_> = rows
                .iter()
                .flat_map(|v| v.to_array().into_iter().flat_map(f32::to_le_bytes))
                .collect();
            let packed = serde_json::to_string(&Native(Arc::new(rows))).unwrap();
            assert_eq!(packed, format!("\"{}\"", STANDARD.encode(&bytes)));
            let reopened: Native = serde_json::from_str(&packed).unwrap();
            assert_eq!(reopened.0.len(), count);
            assert!(reopened
                .0
                .iter()
                .flat_map(|v| v.to_array().into_iter().flat_map(f32::to_le_bytes))
                .eq(bytes));
        }
    }

    #[test]
    fn malformed_or_out_of_range_compact_rgb_is_refused() {
        for value in [f32::NAN, f32::INFINITY, -0.5, 1.01] {
            let raw = [value.to_le_bytes(); 9].concat();
            assert!(
                serde_json::from_value::<Native>(serde_json::json!(STANDARD.encode(raw))).is_err()
            );
        }
        let good = STANDARD.encode(vec![0; ROW_BYTES * 3]);
        for invalid in [
            format!("{good}="),
            format!("f32le:{good}"),
            good[..47].into(),
            "A".repeat((MAX_ROWS + 1) * CHARS),
        ] {
            assert!(serde_json::from_value::<Native>(serde_json::json!(invalid)).is_err());
        }
    }
}
