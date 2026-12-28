//! Compact external binary geometry sidecar (`RZGEO1`) eliminating JSON vertex/index bloat.
//! Format: b"RZGEO1\0\0" | count: u32le | entries...
//! Each entry: obj_index: u32le | v_count: u32le | i_count: u32le | uv_count: u32le | t_count: u32le
//!   | positions (v*12) | normals (v*12 or 0) | indices (i*4) | uv (uv*8) | tangents (t*16)
use crate::scene::{Geometry, Scene};
use glam::{Vec2, Vec3, Vec4};
use std::{fs, path::Path, sync::Arc};

const MAGIC: &[u8; 8] = b"RZGEO1\0\0";

pub fn write_and_strip_pack(path: &Path, scene: &mut Scene) -> Result<(usize, u64), String> {
    let mut entries = Vec::new();
    for (idx, obj) in scene.objects.iter_mut().enumerate() {
        let Geometry::Mesh {
            positions,
            indices,
            normals,
            uv,
        } = &mut obj.geometry
        else {
            continue;
        };
        if positions.is_empty() && indices.is_empty() {
            continue;
        }
        let has_normals = !normals.is_empty();
        let tangents: Vec<Vec4> = obj
            .normal_texture
            .as_ref()
            .map(|n| n.tangents.to_vec())
            .unwrap_or_default();
        entries.push((
            idx as u32,
            std::mem::take(positions),
            std::mem::take(indices),
            std::mem::take(normals),
            std::mem::take(uv),
            has_normals,
            tangents,
        ));
        if let Some(nm) = obj.normal_texture.as_mut() {
            // Keep a single unit placeholder so `packed_tangents` serializer accepts the stripped JSON.
            nm.tangents = Arc::from([Vec4::X]);
        }
    }

    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for (obj_idx, pos, ix, nrm, uv, has_n, tan) in &entries {
        out.extend_from_slice(&obj_idx.to_le_bytes());
        out.extend_from_slice(&(pos.len() as u32).to_le_bytes());
        out.extend_from_slice(&(ix.len() as u32).to_le_bytes());
        out.extend_from_slice(&(uv.len() as u32).to_le_bytes());
        out.extend_from_slice(&(tan.len() as u32).to_le_bytes());
        let n_count: u32 = if *has_n { nrm.len() as u32 } else { 0 };
        out.extend_from_slice(&n_count.to_le_bytes());
        for p in pos {
            out.extend_from_slice(&p.x.to_le_bytes());
            out.extend_from_slice(&p.y.to_le_bytes());
            out.extend_from_slice(&p.z.to_le_bytes());
        }
        if *has_n {
            for n in nrm {
                out.extend_from_slice(&n.x.to_le_bytes());
                out.extend_from_slice(&n.y.to_le_bytes());
                out.extend_from_slice(&n.z.to_le_bytes());
            }
        }
        for &i in ix {
            out.extend_from_slice(&i.to_le_bytes());
        }
        for u in uv {
            out.extend_from_slice(&u.x.to_le_bytes());
            out.extend_from_slice(&u.y.to_le_bytes());
        }
        for t in tan {
            out.extend_from_slice(&t.x.to_le_bytes());
            out.extend_from_slice(&t.y.to_le_bytes());
            out.extend_from_slice(&t.z.to_le_bytes());
            out.extend_from_slice(&t.w.to_le_bytes());
        }
    }
    fs::write(path, &out).map_err(|e| format!("failed to write geo pack: {e}"))?;
    Ok((entries.len(), out.len() as u64))
}

fn read_u32(bytes: &[u8], cur: &mut usize) -> Result<u32, String> {
    let end = cur.checked_add(4).ok_or("geo pack overflow")?;
    if end > bytes.len() {
        return Err("truncated RZGEO1 stream".into());
    }
    let v = u32::from_le_bytes(bytes[*cur..end].try_into().unwrap());
    *cur = end;
    Ok(v)
}

fn read_f32(bytes: &[u8], cur: &mut usize) -> Result<f32, String> {
    Ok(f32::from_bits(read_u32(bytes, cur)?))
}

pub fn strip_tangent_placeholders(val: &mut serde_json::Value) {
    if let Some(objs) = val
        .get_mut("objects")
        .and_then(serde_json::Value::as_array_mut)
    {
        for obj in objs {
            if let Some(nm) = obj
                .get_mut("normal_texture")
                .and_then(serde_json::Value::as_object_mut)
            {
                nm.remove("tangents_f32le");
            }
        }
    }
}

/// Restore a minimal valid placeholder on missing `tangents_f32le` entries purely
/// so `serde_json::from_value::<Scene>` passes `NormalBinding`'s strict deserializer;
/// `read_pack_into` immediately replaces them with the exact binary tangent stream
/// before `Scene::validate()`.
pub fn prepare_missing_tangents(val: &mut serde_json::Value) {
    const ONE_UNIT_X_B64: &str = "AACAPwAAAAAAAAAAAAAAAA=="; // [1.0f32, 0.0, 0.0, 0.0]
    if let Some(objs) = val
        .get_mut("objects")
        .and_then(serde_json::Value::as_array_mut)
    {
        for obj in objs {
            if let Some(nm) = obj
                .get_mut("normal_texture")
                .and_then(serde_json::Value::as_object_mut)
            {
                if !nm.contains_key("tangents_f32le") {
                    nm.insert(
                        "tangents_f32le".to_string(),
                        serde_json::Value::String(ONE_UNIT_X_B64.to_string()),
                    );
                }
            }
        }
    }
}

pub fn read_pack_into(path: &Path, scene: &mut Scene) -> Result<usize, String> {
    let bytes = fs::read(path).map_err(|e| format!("failed to read geo pack: {e}"))?;
    if bytes.len() < 12 || &bytes[0..8] != MAGIC {
        return Err("invalid RZGEO1 binary geometry pack header".into());
    }
    let mut cur = 8usize;
    let count = read_u32(&bytes, &mut cur)? as usize;
    for _ in 0..count {
        let obj_idx = read_u32(&bytes, &mut cur)? as usize;
        let v_count = read_u32(&bytes, &mut cur)? as usize;
        let i_count = read_u32(&bytes, &mut cur)? as usize;
        let uv_count = read_u32(&bytes, &mut cur)? as usize;
        let t_count = read_u32(&bytes, &mut cur)? as usize;
        let n_count = read_u32(&bytes, &mut cur)? as usize;
        let needed = v_count
            .checked_mul(12)
            .and_then(|s| s.checked_add(n_count.checked_mul(12)?))
            .and_then(|s| s.checked_add(i_count.checked_mul(4)?))
            .and_then(|s| s.checked_add(uv_count.checked_mul(8)?))
            .and_then(|s| s.checked_add(t_count.checked_mul(16)?))
            .ok_or("RZGEO1 entry size overflow")?;
        if cur.checked_add(needed).ok_or("overflow")? > bytes.len() {
            return Err("truncated RZGEO1 mesh entry".into());
        }
        let mut positions = Vec::with_capacity(v_count);
        for _ in 0..v_count {
            positions.push(Vec3::new(
                read_f32(&bytes, &mut cur)?,
                read_f32(&bytes, &mut cur)?,
                read_f32(&bytes, &mut cur)?,
            ));
        }
        let mut normals = Vec::with_capacity(n_count);
        for _ in 0..n_count {
            normals.push(Vec3::new(
                read_f32(&bytes, &mut cur)?,
                read_f32(&bytes, &mut cur)?,
                read_f32(&bytes, &mut cur)?,
            ));
        }
        let mut indices = Vec::with_capacity(i_count);
        for _ in 0..i_count {
            indices.push(read_u32(&bytes, &mut cur)?);
        }
        let mut uv = Vec::with_capacity(uv_count);
        for _ in 0..uv_count {
            uv.push(Vec2::new(
                read_f32(&bytes, &mut cur)?,
                read_f32(&bytes, &mut cur)?,
            ));
        }
        let mut tangents = Vec::with_capacity(t_count);
        for _ in 0..t_count {
            tangents.push(Vec4::new(
                read_f32(&bytes, &mut cur)?,
                read_f32(&bytes, &mut cur)?,
                read_f32(&bytes, &mut cur)?,
                read_f32(&bytes, &mut cur)?,
            ));
        }
        let obj = scene
            .objects
            .get_mut(obj_idx)
            .ok_or_else(|| format!("RZGEO1 object index {obj_idx} out of bounds"))?;
        obj.geometry = Geometry::Mesh {
            positions,
            indices,
            normals,
            uv,
        };
        if !tangents.is_empty() {
            if let Some(nm) = obj.normal_texture.as_mut() {
                nm.tangents = Arc::from(tangents);
            }
        }
    }
    Ok(count)
}
