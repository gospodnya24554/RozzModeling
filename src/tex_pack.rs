//! Compact external binary texture pack (`RZIMG1`) eliminating base64 JSON bloat.
//! Format: b"RZIMG1\0\0" | count: u32le | [offset: u64le, len: u64le] * count | raw PNG bytes...
use crate::texture::{Image, MAX_BYTES, MAX_IMAGES};
use std::{fs, path::Path};

const MAGIC: &[u8; 8] = b"RZIMG1\0\0";

pub fn write_pack(path: &Path, images: &[Image]) -> Result<u64, String> {
    if images.len() > MAX_IMAGES {
        return Err(format!(
            "image count {} exceeds max {MAX_IMAGES}",
            images.len()
        ));
    }
    let header_len = 8 + 4 + images.len() * 16;
    let total_payload: usize = images.iter().map(|i| i.bytes().len()).sum();
    if total_payload > MAX_BYTES {
        return Err(format!(
            "payload {total_payload} exceeds budget {MAX_BYTES}"
        ));
    }
    let mut out = Vec::with_capacity(header_len + total_payload);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&(images.len() as u32).to_le_bytes());
    let mut cursor = header_len as u64;
    for img in images {
        let len = img.bytes().len() as u64;
        out.extend_from_slice(&cursor.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        cursor += len;
    }
    for img in images {
        out.extend_from_slice(img.bytes());
    }
    fs::write(path, &out).map_err(|e| format!("failed to write tex pack: {e}"))?;
    Ok(out.len() as u64)
}

pub fn read_pack(path: &Path) -> Result<Vec<Image>, String> {
    let bytes = fs::read(path).map_err(|e| format!("failed to read tex pack: {e}"))?;
    if bytes.len() < 12 || &bytes[0..8] != MAGIC {
        return Err("invalid RZIMG1 binary texture pack header".into());
    }
    let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    if count > MAX_IMAGES {
        return Err(format!("RZIMG1 count {count} exceeds max {MAX_IMAGES}"));
    }
    let table_end = 12usize
        .checked_add(count.checked_mul(16).ok_or("table overflow")?)
        .ok_or("table overflow")?;
    if bytes.len() < table_end {
        return Err("truncated RZIMG1 offset table".into());
    }
    let mut images = Vec::with_capacity(count);
    for i in 0..count {
        let e = 12 + i * 16;
        let offset = u64::from_le_bytes(bytes[e..e + 8].try_into().unwrap()) as usize;
        let len = u64::from_le_bytes(bytes[e + 8..e + 16].try_into().unwrap()) as usize;
        let end = offset.checked_add(len).ok_or("entry overflow")?;
        if offset < table_end || end > bytes.len() {
            return Err(format!("RZIMG1 entry {i} out of bounds"));
        }
        let img = Image::new(bytes[offset..end].to_vec())
            .map_err(|f| format!("RZIMG1 entry {i} invalid PNG: {}", f.1))?;
        images.push(img);
    }
    Ok(images)
}
