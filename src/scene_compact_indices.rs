//! Canonical indexed-triangle storage for the native compact mesh variant.
//! The compatibility variants keep the numeric arrays they always emitted.
use super::{MAX_SCENE_BYTES, MAX_TRIANGLES, MAX_VERTICES};
use base64::{display::Base64Display, engine::general_purpose::STANDARD, Engine};
use serde::{de, ser, Deserialize, Deserializer, Serializer};

const MAX_INDICES: usize = MAX_TRIANGLES * 3;
const WIDE: u32 = u16::MAX as u32 + 1;

fn valid_count(n: usize) -> bool {
    (3..=MAX_INDICES).contains(&n) && n.is_multiple_of(3)
}

pub(super) fn serialize<S: Serializer>(indices: &[u32], s: S) -> Result<S::Ok, S::Error> {
    if !valid_count(indices.len()) {
        return Err(ser::Error::custom(
            "invalid compact mesh triangle index count",
        ));
    }
    let max = indices.iter().copied().max().unwrap_or_default();
    if max as usize >= MAX_VERTICES {
        return Err(ser::Error::custom(
            "compact mesh index exceeds the vertex budget",
        ));
    }
    let (prefix, width) = if max < WIDE {
        ("u16le:", 2)
    } else {
        ("u32le:", 4)
    };
    let raw_len = indices.len() * width;
    // Avoid constructing a raw buffer if this one field cannot possibly fit.
    if prefix.len() + raw_len.div_ceil(3) * 4 > MAX_SCENE_BYTES {
        return Err(ser::Error::custom(
            "compact index field exceeds the project budget",
        ));
    }
    let mut bytes = Vec::with_capacity(raw_len);
    if width == 2 {
        for &index in indices {
            bytes.extend_from_slice(&(index as u16).to_le_bytes());
        }
    } else {
        for &index in indices {
            bytes.extend_from_slice(&index.to_le_bytes());
        }
    }
    s.collect_str(&format_args!(
        "{prefix}{}",
        Base64Display::new(&bytes, &STANDARD)
    ))
}

pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u32>, D::Error> {
    let text = String::deserialize(d)?;
    let (prefix, encoded) = text
        .split_once(':')
        .ok_or_else(|| de::Error::custom("missing compact mesh index encoding"))?;
    let width = match prefix {
        "u16le" => 2,
        "u32le" => 4,
        _ => {
            return Err(de::Error::custom(
                "expected u16le or u32le compact mesh indices",
            ))
        }
    };
    // Each triangle consumes width * 3 raw bytes and width * 4 Base64
    // characters. A canonical compact index array therefore has no padding.
    if text.len() > MAX_SCENE_BYTES
        || !encoded.len().is_multiple_of(width * 4)
        || !valid_count(encoded.len() / 4 * 3 / width)
        || encoded.as_bytes().contains(&b'=')
    {
        return Err(de::Error::custom("invalid compact mesh index length"));
    }
    let bytes = STANDARD
        .decode(encoded)
        .map_err(|_| de::Error::custom("invalid compact mesh index Base64"))?;
    if !bytes.len().is_multiple_of(width) || !valid_count(bytes.len() / width) {
        return Err(de::Error::custom(
            "invalid compact mesh triangle index count",
        ));
    }
    let indices: Vec<u32> = if width == 2 {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&v| u16::from_le_bytes(v).into())
            .collect()
    } else {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&v| u32::from_le_bytes(v))
            .collect()
    };
    let max = indices.iter().copied().max().unwrap_or_default();
    if max as usize >= MAX_VERTICES {
        return Err(de::Error::custom(
            "compact mesh index exceeds the vertex budget",
        ));
    }
    if width == 4 && max < WIDE {
        return Err(de::Error::custom(
            "noncanonical compact mesh index width; use u16le",
        ));
    }
    Ok(indices)
}
