//! Lossless f32 LE storage for one UV0 pair per native mesh vertex.
use super::{MAX_SCENE_BYTES, MAX_VERTICES};
use base64::{display::Base64Display, engine::general_purpose::STANDARD, Engine};
use glam::Vec2;
use serde::{de, ser, Deserializer, Serializer};
use std::{fmt, mem::size_of};

const ROW: usize = 2 * size_of::<f32>();
const BLOCK_ROWS: usize = 96;
const RAW_BLOCK: usize = BLOCK_ROWS * ROW;
const ENCODED_BLOCK: usize = RAW_BLOCK / 3 * 4;

pub(crate) fn encoded_len(rows: usize) -> Option<usize> {
    if !(3..=MAX_VERTICES).contains(&rows) {
        return None;
    }
    let bytes = (rows * ROW).div_ceil(3) * 4;
    (bytes <= MAX_SCENE_BYTES).then_some(bytes)
}

struct Packed<'a>(&'a [Vec2]);

impl fmt::Display for Packed<'_> {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut raw = [0; RAW_BLOCK];
        // A full block has no Base64 padding, so only the final block
        // can pad; the pieces are exactly one canonical standard string.
        for batch in self.0.chunks(BLOCK_ROWS) {
            for (row, uv) in raw.as_chunks_mut::<ROW>().0.iter_mut().zip(batch) {
                row[..4].copy_from_slice(&uv.x.to_le_bytes());
                row[4..].copy_from_slice(&uv.y.to_le_bytes());
            }
            fmt::Display::fmt(
                &Base64Display::new(&raw[..batch.len() * ROW], &STANDARD),
                out,
            )?;
        }
        Ok(())
    }
}

pub(super) fn serialize<S: Serializer>(uv: &[Vec2], out: S) -> Result<S::Ok, S::Error> {
    if encoded_len(uv.len()).is_none() || uv.iter().any(|pair| !pair.is_finite()) {
        return Err(ser::Error::custom("invalid compact mesh UV pairs"));
    }
    out.collect_str(&Packed(uv))
}

fn decode(text: &str) -> Result<Vec<Vec2>, &'static str> {
    const LENGTH: &str = "invalid compact mesh UV length";
    if !(32..=MAX_SCENE_BYTES).contains(&text.len()) || !text.len().is_multiple_of(4) {
        return Err(LENGTH);
    }
    let pad = if text.ends_with("==") {
        2
    } else {
        usize::from(text.ends_with('='))
    };
    let bytes = text.len() / 4 * 3 - pad;
    let rows = bytes / ROW;
    if !bytes.is_multiple_of(ROW) || encoded_len(rows) != Some(text.len()) {
        return Err(LENGTH);
    }
    let mut uv = Vec::new();
    uv.try_reserve_exact(rows)
        .map_err(|_| "could not allocate compact mesh UV pairs")?;
    let mut raw = [0; RAW_BLOCK];
    let mut remaining = bytes;
    for batch in text.as_bytes().chunks(ENCODED_BLOCK) {
        let len = STANDARD
            .decode_slice(batch, &mut raw)
            .map_err(|_| "invalid compact mesh UV Base64")?;
        // Enforce a full unpadded interior block, and exactly the length
        // computed from the canonical final padding.
        if len != remaining.min(RAW_BLOCK) {
            return Err(LENGTH);
        }
        for row in raw[..len].as_chunks::<ROW>().0 {
            let xy = row.as_chunks::<4>().0;
            let pair = Vec2::new(f32::from_le_bytes(xy[0]), f32::from_le_bytes(xy[1]));
            if !pair.is_finite() {
                return Err("nonfinite compact mesh UV pair");
            }
            uv.push(pair);
        }
        remaining -= len;
    }
    debug_assert_eq!(uv.len(), rows);
    Ok(uv)
}

pub(super) fn deserialize<'de, D: Deserializer<'de>>(input: D) -> Result<Vec<Vec2>, D::Error> {
    struct Pairs;
    impl<'de> de::Visitor<'de> for Pairs {
        type Value = Vec<Vec2>;

        fn expecting(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
            out.write_str("canonical Base64 of finite little-endian float32 UV pairs")
        }

        fn visit_str<E: de::Error>(self, text: &str) -> Result<Self::Value, E> {
            decode(text).map_err(E::custom)
        }
    }
    input.deserialize_str(Pairs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Serialize;

    #[test]
    fn exact_uv_blocks_match_independent_f32le_oracle() {
        #[derive(Serialize)]
        struct Native<'a>(#[serde(serialize_with = "serialize")] &'a [Vec2]);

        for count in [3_usize, 4, 5, 95, 96, 97, 98, 193, 1_003] {
            let words: Vec<_> = (0..count)
                .map(|row| match row {
                    0 => [0x8000_0000, 1],
                    1 => [0x3f80_0000, 0x8000_0001],
                    _ => [0x3e00_0000 | row as u32, 0xbf00_0000 | row as u32],
                })
                .collect();
            let uv: Vec<_> = words
                .iter()
                .map(|word| Vec2::from_array(word.map(f32::from_bits)))
                .collect();
            let expected: Vec<_> = words
                .iter()
                .flatten()
                .flat_map(|w| w.to_le_bytes())
                .collect();
            let encoded = STANDARD.encode(expected);
            assert_eq!(encoded_len(count), Some(encoded.len()));
            assert_eq!(
                serde_json::to_string(&Native(&uv)).unwrap(),
                format!("\"{encoded}\"")
            );
            let observed: Vec<_> = decode(&encoded)
                .unwrap()
                .into_iter()
                .map(|pair| pair.to_array().map(f32::to_bits))
                .collect();
            assert_eq!(observed, words);
        }
        let mut malformed = [0; 24];
        malformed[..4].copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert_eq!(
            decode(&STANDARD.encode(malformed)),
            Err("nonfinite compact mesh UV pair")
        );
        assert!(decode("AAAA").is_err());
    }
}
