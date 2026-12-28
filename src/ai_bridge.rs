//! Production GLB normalization, scene merging, and pluggable AI 3D/PBR bridge.
//!
//! No API keys are stored here and no secret values are ever echoed. Cloud/local
//! neural generation is strictly opt-in through environment variables:
//!   - `ROZZ_AI_3D_ENDPOINT`  : HTTP POST endpoint returning GLB bytes or `{"glb_base64": "..."}`
//!   - `ROZZ_AI_PBR_ENDPOINT` : HTTP POST endpoint returning seamless PBR PNG maps
//!   - `ROZZ_AI_ASSET_DIR`    : Optional drop-in directory of generated `.glb`/`.png` assets
//!   - `TRIPO_API_KEY` / `MESHY_API_KEY` / `FAL_KEY` : presence-only discovery flags

use crate::{
    import::{self, ImportKind, MAX_IMPORT_BYTES},
    scene::{Geometry, Object, Scene},
    texture::MAX_IMAGES,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use glam::{Quat, Vec3};
use serde_json::{json, Value};
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

#[derive(Debug, Clone, Default)]
pub struct GlbImportOpts {
    pub id_prefix: Option<String>,
    pub target_height_m: Option<f32>,
    pub ground: bool,
    pub center_xz: bool,
    pub position: [f32; 3],
    pub yaw_deg: f32,
}

#[derive(Debug, Clone, Default)]
pub struct GlbRigSummary {
    pub skins: usize,
    pub joints: usize,
    pub joint_names_sample: Vec<String>,
    pub animations: usize,
    pub animation_names: Vec<String>,
    pub morph_targets: usize,
    pub meshes: usize,
    pub materials: usize,
    pub images: usize,
    pub double_sided_materials: usize,
    pub blend_materials: usize,
    pub has_normals: bool,
    pub has_uv0: bool,
}

impl GlbRigSummary {
    pub fn to_json(&self) -> Value {
        json!({
            "skins": self.skins,
            "joints": self.joints,
            "joint_names_sample": self.joint_names_sample,
            "animations": self.animations,
            "animation_names": self.animation_names,
            "morph_targets": self.morph_targets,
            "meshes": self.meshes,
            "materials": self.materials,
            "images": self.images,
            "double_sided_materials": self.double_sided_materials,
            "blend_materials": self.blend_materials,
            "has_normals": self.has_normals,
            "has_uv0": self.has_uv0,
        })
    }
}

#[derive(Debug, Clone)]
pub struct GlbImportReport {
    pub objects_added: usize,
    pub images_added: usize,
    pub vertices: usize,
    pub triangles: usize,
    pub scale_applied: f32,
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub warnings: Vec<String>,
    pub object_ids: Vec<String>,
    pub rig: GlbRigSummary,
}

/// Inspect skeleton, joint names, animations, morph targets, and material flags
/// from a raw `.glb` container before static normalization.
pub fn inspect_glb_rig(bytes: &[u8]) -> Result<GlbRigSummary, String> {
    if bytes.len() < 20 || &bytes[0..4] != b"glTF" {
        return Err("expected a valid binary glTF 2.0 (.glb) file".into());
    }
    let version = read_u32_le(bytes, 4).unwrap_or(0);
    let declared = read_u32_le(bytes, 8).unwrap_or(0) as usize;
    if version != 2 || declared != bytes.len() {
        return Err("unsupported or truncated glTF 2.0 GLB header".into());
    }
    let json_len = read_u32_le(bytes, 12).ok_or("missing GLB JSON chunk length")? as usize;
    if bytes.get(16..20) != Some(b"JSON") || 20 + json_len > bytes.len() {
        return Err("invalid GLB JSON chunk".into());
    }
    let doc: Value = serde_json::from_slice(&bytes[20..20 + json_len])
        .map_err(|e| format!("failed to parse GLB JSON chunk: {e}"))?;

    let mut summary = GlbRigSummary::default();
    let nodes = doc.get("nodes").and_then(Value::as_array);
    if let Some(skins) = doc.get("skins").and_then(Value::as_array) {
        summary.skins = skins.len();
        for skin in skins {
            if let Some(joints) = skin.get("joints").and_then(Value::as_array) {
                summary.joints += joints.len();
                if let Some(nodes_arr) = nodes {
                    for j in joints {
                        if summary.joint_names_sample.len() >= 24 {
                            break;
                        }
                        if let Some(idx) = j.as_u64().map(|v| v as usize) {
                            let name = nodes_arr
                                .get(idx)
                                .and_then(|n| n.get("name"))
                                .and_then(Value::as_str)
                                .map(str::to_owned)
                                .unwrap_or_else(|| format!("joint_{idx}"));
                            if !summary.joint_names_sample.contains(&name) {
                                summary.joint_names_sample.push(name);
                            }
                        }
                    }
                }
            }
        }
    }
    if let Some(anims) = doc.get("animations").and_then(Value::as_array) {
        summary.animations = anims.len();
        for (i, a) in anims.iter().enumerate().take(16) {
            let name = a
                .get("name")
                .and_then(Value::as_str)
                .map(str::to_owned)
                .unwrap_or_else(|| format!("clip_{i}"));
            summary.animation_names.push(name);
        }
    }
    if let Some(meshes) = doc.get("meshes").and_then(Value::as_array) {
        summary.meshes = meshes.len();
        for mesh in meshes {
            if let Some(prims) = mesh.get("primitives").and_then(Value::as_array) {
                for prim in prims {
                    if let Some(attrs) = prim.get("attributes").and_then(Value::as_object) {
                        summary.has_normals |= attrs.contains_key("NORMAL");
                        summary.has_uv0 |= attrs.contains_key("TEXCOORD_0");
                    }
                    if let Some(targets) = prim.get("targets").and_then(Value::as_array) {
                        summary.morph_targets = summary.morph_targets.max(targets.len());
                    }
                }
            }
        }
    }
    if let Some(mats) = doc.get("materials").and_then(Value::as_array) {
        summary.materials = mats.len();
        for mat in mats {
            if mat.get("doubleSided").and_then(Value::as_bool) == Some(true) {
                summary.double_sided_materials += 1;
            }
            if mat.get("alphaMode").and_then(Value::as_str) == Some("BLEND") {
                summary.blend_materials += 1;
            }
        }
    }
    summary.images = doc
        .get("images")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    Ok(summary)
}

fn read_f32_vec(doc: &Value, bin: &[u8], acc_idx: usize, k: usize) -> Option<Vec<Vec<f32>>> {
    let acc = doc.get("accessors")?.get(acc_idx)?;
    if acc.get("componentType")?.as_u64()? != 5126 {
        return None;
    }
    let count = acc.get("count")?.as_u64()? as usize;
    let bv = doc
        .get("bufferViews")?
        .get(acc.get("bufferView")?.as_u64()? as usize)?;
    let base = bv.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize
        + acc.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
    let item_bytes = k * 4;
    let stride = bv.get("byteStride").and_then(Value::as_u64).unwrap_or(0) as usize;
    let step = if stride == 0 { item_bytes } else { stride };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let off = base.checked_add(i.checked_mul(step)?)?;
        let slice = bin.get(off..off + item_bytes)?;
        let mut row = Vec::with_capacity(k);
        for c in 0..k {
            row.push(f32::from_le_bytes([
                slice[c * 4],
                slice[c * 4 + 1],
                slice[c * 4 + 2],
                slice[c * 4 + 3],
            ]));
        }
        out.push(row);
    }
    Some(out)
}

fn read_indices_u32(doc: &Value, bin: &[u8], acc_idx: usize) -> Option<Vec<u32>> {
    let acc = doc.get("accessors")?.get(acc_idx)?;
    let comp = acc.get("componentType")?.as_u64()?;
    let count = acc.get("count")?.as_u64()? as usize;
    let bv = doc
        .get("bufferViews")?
        .get(acc.get("bufferView")?.as_u64()? as usize)?;
    let base = bv.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize
        + acc.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
    let mut out = Vec::with_capacity(count);
    match comp {
        5121 => {
            let s = bin.get(base..base + count)?;
            out.extend(s.iter().map(|&v| v as u32));
        }
        5123 => {
            let s = bin.get(base..base + count * 2)?;
            for ch in s.chunks_exact(2) {
                out.push(u16::from_le_bytes([ch[0], ch[1]]) as u32);
            }
        }
        5125 => {
            let s = bin.get(base..base + count * 4)?;
            for ch in s.chunks_exact(4) {
                out.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
            }
        }
        _ => return None,
    }
    Some(out)
}

fn ensure_normal_tangents(
    doc: &mut Value,
    bin: &mut Vec<u8>,
    normal_mats: &std::collections::BTreeSet<usize>,
) -> usize {
    let mut jobs = Vec::<(usize, usize, usize, usize, usize, usize, bool)>::new();
    if let Some(meshes) = doc.get("meshes").and_then(Value::as_array) {
        for (mi, mesh) in meshes.iter().enumerate() {
            if let Some(prims) = mesh.get("primitives").and_then(Value::as_array) {
                for (pi, prim) in prims.iter().enumerate() {
                    let Some(mat_idx) = prim
                        .get("material")
                        .and_then(Value::as_u64)
                        .map(|v| v as usize)
                    else {
                        continue;
                    };
                    if !normal_mats.contains(&mat_idx) {
                        continue;
                    }
                    let Some(attrs) = prim.get("attributes").and_then(Value::as_object) else {
                        continue;
                    };
                    let (Some(p_i), Some(n_i), Some(u_i), Some(ix_i)) = (
                        attrs
                            .get("POSITION")
                            .and_then(Value::as_u64)
                            .map(|v| v as usize),
                        attrs
                            .get("NORMAL")
                            .and_then(Value::as_u64)
                            .map(|v| v as usize),
                        attrs
                            .get("TEXCOORD_0")
                            .and_then(Value::as_u64)
                            .map(|v| v as usize),
                        prim.get("indices")
                            .and_then(Value::as_u64)
                            .map(|v| v as usize),
                    ) else {
                        continue;
                    };
                    // Regenerate if NORMAL is not strictly unit-length (Frame::authored UNIT_EPSILON=1e-4)
                    // or if TANGENT is missing, non-unit, non-orthogonal, or has mixed w signs.
                    let normal_needs_fix = read_f32_vec(doc, bin, n_i, 3)
                        .map(|nv| {
                            nv.iter().any(|r| {
                                let v = Vec3::new(r[0], r[1], r[2]);
                                !v.is_finite() || (v.length_squared() - 1.0).abs() > 9e-5
                            })
                        })
                        .unwrap_or(false);
                    let needs_regen = normal_needs_fix
                        || match attrs
                            .get("TANGENT")
                            .and_then(Value::as_u64)
                            .map(|v| v as usize)
                        {
                            None => true,
                            Some(ti) => match (
                                read_f32_vec(doc, bin, n_i, 3),
                                read_f32_vec(doc, bin, ti, 4),
                            ) {
                                (Some(nv), Some(tv)) if nv.len() == tv.len() && !tv.is_empty() => {
                                    let first_w = tv[0][3];
                                    nv.iter().zip(tv.iter()).any(|(nr, tr)| {
                                        let n = Vec3::new(nr[0], nr[1], nr[2]);
                                        let t = Vec3::new(tr[0], tr[1], tr[2]);
                                        !t.is_finite()
                                            || (t.length_squared() - 1.0).abs() > 9e-5
                                            || (tr[3] != first_w)
                                            || (tr[3] != 1.0 && tr[3] != -1.0)
                                            || n.dot(t).abs() > 9e-5
                                    })
                                }
                                _ => true,
                            },
                        };
                    if needs_regen {
                        jobs.push((mi, pi, p_i, n_i, u_i, ix_i, normal_needs_fix));
                    }
                }
            }
        }
    }

    let mut fixed = 0usize;
    for (mi, pi, p_i, n_i, u_i, ix_i, fix_norm) in jobs {
        let (Some(pos), Some(nrm), Some(uv), Some(ix)) = (
            read_f32_vec(doc, bin, p_i, 3),
            read_f32_vec(doc, bin, n_i, 3),
            read_f32_vec(doc, bin, u_i, 2),
            read_indices_u32(doc, bin, ix_i),
        ) else {
            continue;
        };
        let n_verts = pos.len();
        if n_verts == 0 || nrm.len() != n_verts || uv.len() != n_verts {
            continue;
        }
        let mut tan1 = vec![[0.0f64; 3]; n_verts];
        let mut tan2 = vec![[0.0f64; 3]; n_verts];
        for tri in ix.chunks_exact(3) {
            let [a, b, c] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
            if a >= n_verts || b >= n_verts || c >= n_verts {
                continue;
            }
            let x1 = [
                (pos[b][0] - pos[a][0]) as f64,
                (pos[b][1] - pos[a][1]) as f64,
                (pos[b][2] - pos[a][2]) as f64,
            ];
            let x2 = [
                (pos[c][0] - pos[a][0]) as f64,
                (pos[c][1] - pos[a][1]) as f64,
                (pos[c][2] - pos[a][2]) as f64,
            ];
            let s1 = (uv[b][0] - uv[a][0]) as f64;
            let s2 = (uv[c][0] - uv[a][0]) as f64;
            let t1 = (uv[b][1] - uv[a][1]) as f64;
            let t2 = (uv[c][1] - uv[a][1]) as f64;
            let denom = s1 * t2 - s2 * t1;
            if denom.abs() <= 1e-10 {
                continue;
            }
            let r = 1.0 / denom;
            let sdir = [
                (x1[0] * t2 - x2[0] * t1) * r,
                (x1[1] * t2 - x2[1] * t1) * r,
                (x1[2] * t2 - x2[2] * t1) * r,
            ];
            let tdir = [
                (x2[0] * s1 - x1[0] * s2) * r,
                (x2[1] * s1 - x1[1] * s2) * r,
                (x2[2] * s1 - x1[2] * s2) * r,
            ];
            for idx in [a, b, c] {
                for ch in 0..3 {
                    tan1[idx][ch] += sdir[ch];
                    tan2[idx][ch] += tdir[ch];
                }
            }
        }
        let mut n_vecs = Vec::with_capacity(n_verts);
        let mut t_vecs = Vec::with_capacity(n_verts);
        let mut w_sum = 0.0f64;
        for i in 0..n_verts {
            let n_raw = glam::DVec3::new(nrm[i][0] as f64, nrm[i][1] as f64, nrm[i][2] as f64);
            let n64 = if n_raw.is_finite() && n_raw.length_squared() > 1e-12 {
                n_raw.normalize()
            } else {
                glam::DVec3::Z
            };
            let n32 = Vec3::new(n64.x as f32, n64.y as f32, n64.z as f32);
            let n = n32.as_dvec3();
            let t = glam::DVec3::new(tan1[i][0], tan1[i][1], tan1[i][2]);
            let ortho = t - n * n.dot(t);
            let tv64 = if ortho.is_finite() && ortho.length_squared() > 1e-14 {
                ortho.normalize()
            } else {
                let fb = if n.x.abs() < 0.9 {
                    glam::DVec3::X
                } else {
                    glam::DVec3::Y
                };
                (fb - n * n.dot(fb)).normalize_or(glam::DVec3::X)
            };
            let tv = Vec3::new(tv64.x as f32, tv64.y as f32, tv64.z as f32);
            let t2 = glam::DVec3::new(tan2[i][0], tan2[i][1], tan2[i][2]);
            w_sum += if n.cross(tv64).dot(t2) < 0.0 {
                -1.0
            } else {
                1.0
            };
            n_vecs.push(n32);
            t_vecs.push(tv);
        }
        let dom_w = if w_sum >= 0.0 { 1.0f32 } else { -1.0f32 };
        let mut new_norm_acc = None;
        if fix_norm {
            while !bin.len().is_multiple_of(4) {
                bin.push(0);
            }
            let n_off = bin.len();
            for nv in &n_vecs {
                for c in [nv.x, nv.y, nv.z] {
                    bin.extend_from_slice(&c.to_le_bytes());
                }
            }
            let n_byte_len = n_verts * 12;
            let n_bv_idx = doc
                .get("bufferViews")
                .and_then(Value::as_array)
                .map_or(0, Vec::len);
            if let Some(bvs) = doc.get_mut("bufferViews").and_then(Value::as_array_mut) {
                bvs.push(json!({"buffer": 0, "byteOffset": n_off, "byteLength": n_byte_len, "target": 34962}));
            }
            let n_acc_idx = doc
                .get("accessors")
                .and_then(Value::as_array)
                .map_or(0, Vec::len);
            if let Some(accs) = doc.get_mut("accessors").and_then(Value::as_array_mut) {
                accs.push(json!({"bufferView": n_bv_idx, "componentType": 5126, "count": n_verts, "type": "VEC3"}));
            }
            new_norm_acc = Some(n_acc_idx);
        }
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let off = bin.len();
        for tv in &t_vecs {
            for c in [tv.x, tv.y, tv.z, dom_w] {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let byte_len = n_verts * 16;
        let bv_idx = doc
            .get("bufferViews")
            .and_then(Value::as_array)
            .map_or(0, Vec::len);
        if let Some(bvs) = doc.get_mut("bufferViews").and_then(Value::as_array_mut) {
            bvs.push(
                json!({"buffer": 0, "byteOffset": off, "byteLength": byte_len, "target": 34962}),
            );
        }
        let acc_idx = doc
            .get("accessors")
            .and_then(Value::as_array)
            .map_or(0, Vec::len);
        if let Some(accs) = doc.get_mut("accessors").and_then(Value::as_array_mut) {
            accs.push(json!({"bufferView": bv_idx, "componentType": 5126, "count": n_verts, "type": "VEC4"}));
        }
        if let Some(attrs) = doc
            .get_mut("meshes")
            .and_then(|m| m.get_mut(mi))
            .and_then(|m| m.get_mut("primitives"))
            .and_then(|p| p.get_mut(pi))
            .and_then(|p| p.get_mut("attributes"))
            .and_then(Value::as_object_mut)
        {
            if let Some(nai) = new_norm_acc {
                attrs.insert("NORMAL".into(), json!(nai));
            }
            attrs.insert("TANGENT".into(), json!(acc_idx));
            fixed += 1;
        }
    }
    fixed
}

fn read_u32_le(bytes: &[u8], at: usize) -> Option<u32> {
    let slice = bytes.get(at..at + 4)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Normalize real-world / AI-generated GLB containers (Tripo, Meshy, Hunyuan3D,
/// Trellis, Blender, Sketchfab) so unsupported optional material fields emit
/// warnings instead of hard-failing import. The binary chunk stays untouched.
pub fn sanitize_production_glb(bytes: &[u8]) -> Result<(Vec<u8>, Vec<String>), String> {
    sanitize_production_glb_inner(bytes, false)
}

fn sanitize_production_glb_inner(
    bytes: &[u8],
    strip_normals: bool,
) -> Result<(Vec<u8>, Vec<String>), String> {
    if bytes.len() > MAX_IMPORT_BYTES {
        return Err(format!(
            "GLB exceeds the {} MiB import limit ({} bytes)",
            MAX_IMPORT_BYTES / (1024 * 1024),
            bytes.len()
        ));
    }
    if bytes.len() < 20 || &bytes[0..4] != b"glTF" {
        return Err("expected a valid binary glTF 2.0 (.glb) file".into());
    }
    let version = read_u32_le(bytes, 4).unwrap_or(0);
    let declared = read_u32_le(bytes, 8).unwrap_or(0) as usize;
    if version != 2 || declared != bytes.len() {
        return Err("unsupported or truncated glTF 2.0 GLB header".into());
    }
    let json_len = read_u32_le(bytes, 12).ok_or("missing GLB JSON chunk length")? as usize;
    if bytes.get(16..20) != Some(b"JSON") || 20 + json_len > bytes.len() {
        return Err("invalid GLB JSON chunk".into());
    }
    let json_slice = &bytes[20..20 + json_len];
    let rest = &bytes[20 + json_len..];
    if rest.len() < 8 || rest.get(4..8) != Some(b"BIN\0") {
        return Err("GLB is missing its embedded BIN chunk".into());
    }
    let bin_len = read_u32_le(rest, 0).ok_or("missing GLB BIN length")? as usize;
    if 8 + bin_len > rest.len() {
        return Err("truncated GLB BIN chunk".into());
    }
    let bin_slice = &rest[8..8 + bin_len];

    let mut doc: Value = serde_json::from_slice(json_slice)
        .map_err(|e| format!("failed to parse GLB JSON chunk: {e}"))?;
    let mut warnings = Vec::new();
    let mut push_warn = |msg: &str| {
        if !warnings.iter().any(|w: &String| w == msg) {
            warnings.push(msg.to_owned());
        }
    };

    if let Some(req) = doc
        .get("extensionsRequired")
        .and_then(Value::as_array)
        .cloned()
    {
        for ext in req.iter().filter_map(Value::as_str) {
            if ext == "KHR_draco_mesh_compression" || ext == "EXT_meshopt_compression" {
                return Err(format!(
                    "GLB uses {ext}; decompress the mesh to standard glTF buffers before importing"
                ));
            }
        }
    }
    if let Some(obj) = doc.as_object_mut() {
        for key in ["extensionsUsed", "extensionsRequired"] {
            if obj.remove(key).is_some() {
                push_warn(&format!(
                    "Optional GLB {key} entries were stripped for portable static import."
                ));
            }
        }
        if obj.remove("skins").is_some() {
            push_warn("GLB skins were stripped after metadata inspection for static HDR preview (use `import-external-rig` to preserve skeletal animation).");
        }
        if obj.remove("animations").is_some() {
            push_warn("GLB animations were stripped after metadata inspection for static HDR preview (use `play-external-rig` to preview clips).");
        }
        obj.remove("cameras");
    }
    if let Some(nodes) = doc.get_mut("nodes").and_then(Value::as_array_mut) {
        for node in nodes {
            if let Some(n) = node.as_object_mut() {
                if n.remove("skin").is_some() {
                    push_warn("Node skin bindings were stripped for static bind-pose import.");
                }
                n.remove("weights");
                n.remove("camera");
            }
        }
    }
    if let Some(meshes) = doc.get_mut("meshes").and_then(Value::as_array_mut) {
        for mesh in meshes {
            if let Some(m) = mesh.as_object_mut() {
                m.remove("weights");
                if let Some(prims) = m.get_mut("primitives").and_then(Value::as_array_mut) {
                    for prim in prims {
                        if let Some(p) = prim.as_object_mut() {
                            if p.remove("targets").is_some() {
                                push_warn("Morph targets were stripped after metadata inspection for static import.");
                            }
                            if let Some(attrs) =
                                p.get_mut("attributes").and_then(Value::as_object_mut)
                            {
                                let skin_keys: Vec<String> = attrs
                                    .keys()
                                    .filter(|k| {
                                        k.starts_with("JOINTS_") || k.starts_with("WEIGHTS_")
                                    })
                                    .cloned()
                                    .collect();
                                if !skin_keys.is_empty() {
                                    for k in skin_keys {
                                        attrs.remove(&k);
                                    }
                                    push_warn("Vertex skinning attributes (JOINTS/WEIGHTS) were stripped for static bind-pose import.");
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // Collect accessor indices still referenced by static geometry primitives so
    // unused morph-target sparse accessors (e.g. Blender/MPFB2 shape keys) can
    // be safely stripped without rejecting real rigged character GLBs.
    let mut used_accessors = std::collections::BTreeSet::<usize>::new();
    if let Some(meshes) = doc.get("meshes").and_then(Value::as_array) {
        for mesh in meshes {
            if let Some(prims) = mesh.get("primitives").and_then(Value::as_array) {
                for prim in prims {
                    if let Some(ix) = prim.get("indices").and_then(Value::as_u64) {
                        used_accessors.insert(ix as usize);
                    }
                    if let Some(attrs) = prim.get("attributes").and_then(Value::as_object) {
                        for v in attrs.values() {
                            if let Some(ix) = v.as_u64() {
                                used_accessors.insert(ix as usize);
                            }
                        }
                    }
                }
            }
        }
    }
    if let Some(accessors) = doc.get_mut("accessors").and_then(Value::as_array_mut) {
        let mut stripped_sparse = 0usize;
        for (idx, acc) in accessors.iter_mut().enumerate() {
            if !used_accessors.contains(&idx) {
                if let Some(a) = acc.as_object_mut() {
                    if a.remove("sparse").is_some() {
                        stripped_sparse += 1;
                    }
                }
            }
        }
        if stripped_sparse > 0 {
            push_warn(&format!(
                "Stripped {stripped_sparse} unused sparse morph-target accessor(s) for static preview import."
            ));
        }
    }
    // Normalize non-default glTF samplers (e.g. Blender's LINEAR_MIPMAP_LINEAR
    // 9987 / LINEAR 9729): RozzModeling's GPU backend always renders with 16x
    // anisotropic mipmapped filtering, while the portable static importer
    // expects omitted/nearest sampler declarations.
    if let Some(obj) = doc.as_object_mut() {
        if obj.remove("samplers").is_some() {
            push_warn("GLB samplers (linear/mipmap) were normalized for portable import; GPU still renders with 16x anisotropic mipmaps.");
        }
    }
    if let Some(textures) = doc.get_mut("textures").and_then(Value::as_array_mut) {
        for tex in textures {
            if let Some(t) = tex.as_object_mut() {
                t.remove("sampler");
            }
        }
    }

    // Identify which embedded PNG images actually carry an alpha channel (PNG color_type 6 = RGBA)
    // so RGB-only skin/cloth textures erroneously exported as alphaMode=BLEND become OPAQUE
    // instead of MASK.
    let mut image_has_alpha = Vec::<bool>::new();
    if let (Some(images), Some(bviews)) = (
        doc.get("images").and_then(Value::as_array),
        doc.get("bufferViews").and_then(Value::as_array),
    ) {
        for im in images {
            let mut has_alpha = true;
            if let Some(bv_idx) = im.get("bufferView").and_then(Value::as_u64) {
                if let Some(bv) = bviews.get(bv_idx as usize) {
                    let off = bv.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
                    let len = bv.get("byteLength").and_then(Value::as_u64).unwrap_or(0) as usize;
                    if let Some(raw) = bin_slice.get(off..off + len) {
                        if raw.len() >= 26 && &raw[..8] == b"\x89PNG\r\n\x1a\n" {
                            has_alpha = raw[25] == 6 || raw[25] == 4;
                        }
                    }
                }
            }
            image_has_alpha.push(has_alpha);
        }
    }
    let tex_sources: Vec<Option<usize>> = doc
        .get("textures")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .map(|t| t.get("source").and_then(Value::as_u64).map(|v| v as usize))
                .collect()
        })
        .unwrap_or_default();

    if let Some(mats) = doc.get_mut("materials").and_then(Value::as_array_mut) {
        for mat in mats {
            let Some(m) = mat.as_object_mut() else {
                continue;
            };
            if strip_normals && m.remove("normalTexture").is_some() {
                push_warn("normalTexture was dropped after tangent/normal validation failed.");
            }
            for field in [
                "occlusionTexture",
                "emissiveTexture",
                "emissiveFactor",
                "extensions",
            ] {
                if m.remove(field).is_some() {
                    push_warn(&format!(
                        "Unsupported material field '{field}' was ignored during GLB normalization."
                    ));
                }
            }
            if m.get("doubleSided").and_then(Value::as_bool) == Some(true) {
                m.insert("doubleSided".into(), json!(false));
                push_warn(
                    "Material doubleSided=true was normalized to one-sided for GPU compatibility.",
                );
            }
            if m.get("alphaMode").and_then(Value::as_str) == Some("BLEND") {
                let tex_idx = m
                    .get("pbrMetallicRoughness")
                    .and_then(|p| p.get("baseColorTexture"))
                    .and_then(|b| b.get("index"))
                    .and_then(Value::as_u64)
                    .map(|v| v as usize);
                let has_alpha = tex_idx
                    .and_then(|ti| tex_sources.get(ti).copied().flatten())
                    .and_then(|si| image_has_alpha.get(si).copied())
                    .unwrap_or(false);
                if has_alpha {
                    m.insert("alphaMode".into(), json!("MASK"));
                    m.entry("alphaCutoff").or_insert_with(|| json!(0.42));
                    push_warn("alphaMode=BLEND was mapped to MASK (cutoff 0.42) for alpha-to-coverage rendering.");
                } else {
                    m.insert("alphaMode".into(), json!("OPAQUE"));
                    m.remove("alphaCutoff");
                    push_warn("RGB-only alphaMode=BLEND was normalized to OPAQUE.");
                }
            }
            if let Some(pbr) = m
                .get_mut("pbrMetallicRoughness")
                .and_then(Value::as_object_mut)
            {
                if pbr.remove("extensions").is_some() {
                    push_warn("pbrMetallicRoughness.extensions was stripped during import.");
                }
            }
        }
    }

    let mut padded_bin = bin_slice.to_vec();
    // Auto-generate clean glTF VEC4 UV tangents for any normal-mapped primitive
    // that is missing TANGENT (e.g. Poly Haven / LeePerrySmith / AI GLBs), or
    // normalize inconsistent per-vertex handedness sign flips so real normal
    // maps stay active on garments & organic scans without external scripts.
    if !strip_normals {
        let normal_mats: std::collections::BTreeSet<usize> = doc
            .get("materials")
            .and_then(Value::as_array)
            .map(|mats| {
                mats.iter()
                    .enumerate()
                    .filter(|(_, m)| m.get("normalTexture").is_some())
                    .map(|(i, _)| i)
                    .collect()
            })
            .unwrap_or_default();
        if !normal_mats.is_empty() {
            let added = ensure_normal_tangents(&mut doc, &mut padded_bin, &normal_mats);
            if added > 0 {
                push_warn(&format!(
                    "Auto-generated consistent UV tangents for {added} normal-mapped primitive(s)."
                ));
            }
            if let Some(buf0) = doc
                .get_mut("buffers")
                .and_then(Value::as_array_mut)
                .and_then(|b| b.get_mut(0))
                .and_then(Value::as_object_mut)
            {
                buf0.insert("byteLength".into(), json!(padded_bin.len()));
            }
        }
    }

    let mut clean_json =
        serde_json::to_vec(&doc).map_err(|e| format!("re-encoding GLB JSON: {e}"))?;
    while !clean_json.len().is_multiple_of(4) {
        clean_json.push(b' ');
    }
    while !padded_bin.len().is_multiple_of(4) {
        padded_bin.push(0);
    }
    let total_len = 12 + 8 + clean_json.len() + 8 + padded_bin.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(clean_json.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&clean_json);
    out.extend_from_slice(&(padded_bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&padded_bin);
    Ok((out, warnings))
}

fn unique_id(base: &str, used: &[Object]) -> String {
    let mut candidate = base.chars().take(56).collect::<String>();
    if !used.iter().any(|o| o.id == candidate) {
        return candidate;
    }
    for n in 2..=9999 {
        let suffix = format!("-{n}");
        let max_stem = 64usize.saturating_sub(suffix.len());
        let stem = candidate.chars().take(max_stem).collect::<String>();
        let next = format!("{stem}{suffix}");
        if !used.iter().any(|o| o.id == next) {
            return next;
        }
    }
    candidate.push_str("-x");
    candidate
}

/// Import a production/AI-generated GLB into an existing `Scene`, applying
/// optional uniform height normalization, XZ centering, grounding, yaw, and
/// world placement while remapping embedded PBR images cleanly.
pub fn import_glb_into_scene(
    bytes: &[u8],
    scene: &mut Scene,
    opts: &GlbImportOpts,
) -> Result<GlbImportReport, String> {
    let rig = inspect_glb_rig(bytes)?;
    let (clean, mut warnings) = sanitize_production_glb(bytes)?;
    if rig.skins > 0 || rig.animations > 0 {
        warnings.push(format!(
            "Detected {} skin(s) ({} joints) and {} animation(s). Static bind pose was imported for HDR/XeGTAO preview; use `import-external-rig` / `play-external-rig` to preserve skeletal animation.",
            rig.skins, rig.joints, rig.animations
        ));
    }
    let mut imported = Scene::empty();
    let report = match import::into_scene(&clean, ImportKind::Glb, &mut imported) {
        Ok(r) => r,
        Err(e) if e.message.contains("normal map requires") => {
            // Retry cleanly without incompatible normal maps rather than
            // hard-failing real-world MPFB2 / Mixamo / AI GLB imports.
            let reason = e.message.clone();
            let (fallback, mut fb_warnings) = sanitize_production_glb_inner(bytes, true)?;
            warnings.retain(|w| !fb_warnings.contains(w));
            warnings.append(&mut fb_warnings);
            warnings.push(format!("Normal-map fallback reason: {reason}"));
            imported = Scene::empty();
            import::into_scene(&fallback, ImportKind::Glb, &mut imported)
                .map_err(|e2| e2.to_string())?
        }
        Err(e) => return Err(e.to_string()),
    };
    warnings.extend(report.warnings);

    if imported.objects.is_empty() {
        return Err("GLB contained no importable triangle geometry".into());
    }

    let raw_min = Vec3::from_array(report.min);
    let raw_max = Vec3::from_array(report.max);
    let raw_size = raw_max - raw_min;
    let scale = match opts.target_height_m {
        Some(h) if h.is_finite() && h > 0.001 && raw_size.y > 1e-5 => h / raw_size.y,
        _ => 1.0,
    };
    let anchor = Vec3::new(
        if opts.center_xz {
            (raw_min.x + raw_max.x) * 0.5
        } else {
            0.0
        },
        if opts.ground { raw_min.y } else { 0.0 },
        if opts.center_xz {
            (raw_min.z + raw_max.z) * 0.5
        } else {
            0.0
        },
    );
    let rot = Quat::from_rotation_y(opts.yaw_deg.to_radians());
    let place = Vec3::from_array(opts.position);

    // Remap image table slots while deduplicating identical PNG buffers.
    let mut image_remap = Vec::with_capacity(imported.images.len());
    let mut images_added = 0usize;
    for img in imported.images.drain(..) {
        if let Some(existing) = scene.images.iter().position(|s| s == &img) {
            image_remap.push(existing);
        } else {
            if scene.images.len() >= MAX_IMAGES {
                return Err(format!(
                    "scene image budget exceeded ({MAX_IMAGES} images max)"
                ));
            }
            let slot = scene.images.len();
            scene.images.push(img);
            image_remap.push(slot);
            images_added += 1;
        }
    }

    let mut out_min = Vec3::splat(f32::INFINITY);
    let mut out_max = Vec3::splat(f32::NEG_INFINITY);
    let mut object_ids = Vec::with_capacity(imported.objects.len());
    let mut vertices = 0usize;
    let mut triangles = 0usize;

    for mut obj in imported.objects.drain(..) {
        let orig_pos = obj.position;
        if let Geometry::Mesh {
            positions,
            normals,
            indices,
            ..
        } = &mut obj.geometry
        {
            for p in positions.iter_mut() {
                let world = (orig_pos + *p - anchor) * scale;
                let moved = rot * world + place;
                *p = moved;
                out_min = out_min.min(moved);
                out_max = out_max.max(moved);
            }
            for n in normals.iter_mut() {
                let rn = rot * *n;
                if rn.length_squared() > 1e-10 {
                    *n = rn.normalize();
                }
            }
            if opts.yaw_deg.abs() > 1e-4 {
                if let Some(nm) = obj.normal_texture.as_mut() {
                    let rotated: Vec<glam::Vec4> = nm
                        .tangents
                        .iter()
                        .map(|t| {
                            let rt = rot * t.truncate();
                            let u = if rt.length_squared() > 1e-10 {
                                rt.normalize()
                            } else {
                                t.truncate()
                            };
                            u.extend(t.w)
                        })
                        .collect();
                    nm.tangents = rotated.into();
                }
            }
            vertices += positions.len();
            triangles += indices.len() / 3;
        }
        obj.position = Vec3::ZERO;
        if let Some(tex) = obj.base_color_texture.as_mut() {
            tex.image = image_remap[tex.image];
        }
        if let Some(mr) = obj.metallic_roughness_texture.as_mut() {
            mr.image = image_remap[mr.image];
        }
        if let Some(nm) = obj.normal_texture.as_mut() {
            nm.image = image_remap[nm.image];
        }
        let stem = match opts.id_prefix.as_deref().map(str::trim) {
            Some(p) if !p.is_empty() => format!("{p}-{}", obj.id.trim_start_matches("import-")),
            _ => obj.id.clone(),
        };
        obj.id = unique_id(&stem, &scene.objects);
        object_ids.push(obj.id.clone());
        scene.objects.push(obj);
    }

    scene.validate().map_err(|e| e.to_string())?;
    Ok(GlbImportReport {
        objects_added: object_ids.len(),
        images_added,
        vertices,
        triangles,
        scale_applied: scale,
        min: out_min.to_array(),
        max: out_max.to_array(),
        warnings,
        object_ids,
        rig,
    })
}

fn asset_dir() -> Option<PathBuf> {
    env::var_os("ROZZ_AI_ASSET_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// Resolve a `.glb` path strictly: either absolute/relative existing `.glb`
/// file or a filename inside `ROZZ_AI_ASSET_DIR`.
pub fn resolve_glb_path(raw: &str) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("path must not be empty".into());
    }
    let direct = Path::new(trimmed);
    let candidate = if direct.is_file() {
        direct.to_path_buf()
    } else if let Some(dir) = asset_dir() {
        let joined = dir.join(trimmed);
        if joined.is_file() {
            joined
        } else {
            return Err(format!(
                "GLB file not found: '{trimmed}' (checked directly and inside ROZZ_AI_ASSET_DIR)"
            ));
        }
    } else {
        return Err(format!("GLB file not found: '{trimmed}'"));
    };
    let ext = candidate
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    if ext.as_deref() != Some("glb") {
        return Err("expected a .glb file extension".into());
    }
    let meta = fs::metadata(&candidate).map_err(|e| format!("reading GLB metadata: {e}"))?;
    if meta.len() as usize > MAX_IMPORT_BYTES {
        return Err(format!(
            "GLB exceeds {} MiB limit ({} bytes)",
            MAX_IMPORT_BYTES / (1024 * 1024),
            meta.len()
        ));
    }
    Ok(candidate)
}

/// Resolve a `.png` decal path strictly: direct existing `.png` file or a
/// filename inside `ROZZ_AI_ASSET_DIR`.
pub fn resolve_png_path(raw: &str) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("decal_path must not be empty".into());
    }
    let direct = Path::new(trimmed);
    let candidate = if direct.is_file() {
        direct.to_path_buf()
    } else if let Some(dir) = asset_dir() {
        let joined = dir.join(trimmed);
        if joined.is_file() {
            joined
        } else {
            return Err(format!(
                "PNG file not found: '{trimmed}' (checked directly and inside ROZZ_AI_ASSET_DIR)"
            ));
        }
    } else {
        return Err(format!("PNG file not found: '{trimmed}'"));
    };
    let ext = candidate
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    if ext.as_deref() != Some("png") {
        return Err("expected a .png file extension".into());
    }
    let meta = fs::metadata(&candidate).map_err(|e| format!("reading PNG metadata: {e}"))?;
    if meta.len() > 16 * 1024 * 1024 {
        return Err(format!("PNG exceeds 16 MiB limit ({} bytes)", meta.len()));
    }
    Ok(candidate)
}

/// Probe for Blender executable (PATH or standard Windows/Linux install dirs).
pub fn find_blender_executable() -> Option<PathBuf> {
    if let Ok(explicit) = env::var("ROZZ_BLENDER_BIN") {
        let p = PathBuf::from(explicit.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let candidates: &[&str] = if cfg!(windows) {
        &["blender.exe", "blender"]
    } else {
        &["blender"]
    };
    for bin in candidates {
        if let Ok(out) = Command::new(bin).arg("--version").output() {
            if out.status.success() {
                return Some(PathBuf::from(bin));
            }
        }
    }
    #[cfg(windows)]
    {
        let root = Path::new(r"C:\Program Files\Blender Foundation");
        if let Ok(rd) = fs::read_dir(root) {
            let mut found: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path().join("blender.exe"))
                .filter(|p| p.is_file())
                .collect();
            found.sort();
            if let Some(latest) = found.pop() {
                return Some(latest);
            }
        }
    }
    None
}

fn blender_status_json() -> Value {
    let exe = find_blender_executable();
    let version = exe.as_ref().and_then(|p| {
        Command::new(p)
            .arg("--version")
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| {
                String::from_utf8_lossy(&o.stdout)
                    .lines()
                    .next()
                    .map(str::to_owned)
            })
    });
    json!({
        "configured": exe.is_some(),
        "executable": exe.as_ref().map(|p| p.display().to_string()),
        "version": version,
        "script": "tools/mpfb2_generate_human.py",
        "env": "ROZZ_BLENDER_BIN",
        "install_hint": if exe.is_some() {
            "Ensure MPFB2 extension is installed inside Blender: Edit -> Preferences -> Get Extensions -> search 'MPFB'."
        } else {
            "Install Blender 4.2+ (https://www.blender.org/download/) and enable the free CC0 MPFB2 extension, or set ROZZ_BLENDER_BIN."
        }
    })
}

/// Generate a rigged CC0 human `.glb` via headless Blender + MPFB2.
pub fn generate_human_mpfb(params: &Value) -> Result<Vec<u8>, String> {
    let Some(blender) = find_blender_executable() else {
        return Err("Blender not installed. Install Blender 4.2+ and the free MPFB2 extension (Edit -> Preferences -> Get Extensions -> MPFB), or set ROZZ_BLENDER_BIN.".into());
    };
    let script = [
        PathBuf::from("tools/mpfb2_generate_human.py"),
        env::current_exe()
            .ok()
            .and_then(|e| {
                e.parent()
                    .and_then(|p| p.parent())
                    .and_then(|p| p.parent())
                    .map(|r| r.join("tools/mpfb2_generate_human.py"))
            })
            .unwrap_or_default(),
    ]
    .into_iter()
    .find(|p| !p.as_os_str().is_empty() && p.is_file())
    .ok_or_else(|| {
        "tools/mpfb2_generate_human.py not found in working directory or next to executable"
            .to_owned()
    })?;
    let pid = std::process::id();
    let cfg_path = env::temp_dir().join(format!("rozz_mpfb_cfg_{pid}.json"));
    let out_path = env::temp_dir().join(format!("rozz_mpfb_out_{pid}.glb"));
    let _ = fs::remove_file(&out_path);
    let cfg_bytes =
        serde_json::to_vec_pretty(params).map_err(|e| format!("encoding mpfb config: {e}"))?;
    fs::write(&cfg_path, cfg_bytes).map_err(|e| format!("writing temp mpfb config: {e}"))?;
    let output = Command::new(&blender)
        .args(["--background", "--python"])
        .arg(&script)
        .args(["--", "--config"])
        .arg(&cfg_path)
        .arg("--out")
        .arg(&out_path)
        .output();
    let _ = fs::remove_file(&cfg_path);
    let output = output.map_err(|e| format!("launching Blender: {e}"))?;
    if !output.status.success() || !out_path.is_file() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let _ = fs::remove_file(&out_path);
        return Err(format!(
            "Blender MPFB2 generation failed ({}): {} {}",
            output.status,
            stdout.trim(),
            stderr.trim()
        ));
    }
    let glb = fs::read(&out_path).map_err(|e| format!("reading generated GLB: {e}"))?;
    let _ = fs::remove_file(&out_path);
    Ok(glb)
}

/// CLI handler for `rozzmodeling inspect-glb --asset FILE.glb`.
pub fn run_cli_inspect_glb(args: &[String]) -> Option<Result<String, crate::scene::SceneError>> {
    if args.first()?.as_str() != "inspect-glb" {
        return None;
    }
    let err = |code: &'static str, path: &str, msg: String| crate::scene::SceneError {
        code,
        path: path.to_owned(),
        message: msg,
    };
    let mut asset: Option<&str> = None;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--asset" if i + 1 < args.len() => {
                asset = Some(&args[i + 1]);
                i += 2;
            }
            other => {
                return Some(Err(err(
                    "usage",
                    other,
                    "expected: inspect-glb --asset FILE.glb".into(),
                )));
            }
        }
    }
    let Some(path) = asset else {
        return Some(Err(err(
            "usage",
            "inspect-glb",
            "--asset FILE.glb is required".into(),
        )));
    };
    Some((|| {
        let resolved = resolve_glb_path(path).map_err(|e| err("invalid_glb", path, e))?;
        let bytes = fs::read(&resolved).map_err(|e| err("input_io", path, e.to_string()))?;
        let rig = inspect_glb_rig(&bytes).map_err(|e| err("invalid_glb", path, e))?;
        Ok(json!({
            "ok": true,
            "command": "inspect-glb",
            "path": resolved.display().to_string(),
            "bytes": bytes.len(),
            "rig": rig.to_json(),
        })
        .to_string())
    })())
}

/// Discover configured pluggable AI 3D/PBR providers without ever leaking secrets.
pub fn provider_status() -> Value {
    let env_set = |k: &str| env::var(k).is_ok_and(|v| !v.trim().is_empty());
    let custom_3d = env::var("ROZZ_AI_3D_ENDPOINT")
        .ok()
        .filter(|v| !v.trim().is_empty());
    let custom_pbr = env::var("ROZZ_AI_PBR_ENDPOINT")
        .ok()
        .filter(|v| !v.trim().is_empty());
    let dropin = asset_dir();
    let dropin_exists = dropin.as_ref().is_some_and(|p| p.is_dir());

    json!({
        "providers": {
            "custom_http_3d": {
                "configured": custom_3d.is_some(),
                "env": "ROZZ_AI_3D_ENDPOINT",
                "endpoint": custom_3d,
                "supports": ["image_to_3d", "text_to_3d"]
            },
            "custom_http_pbr": {
                "configured": custom_pbr.is_some(),
                "env": "ROZZ_AI_PBR_ENDPOINT",
                "endpoint": custom_pbr,
                "supports": ["generate_pbr", "upscale_4k"]
            },
            "dropin_folder": {
                "configured": dropin_exists,
                "env": "ROZZ_AI_ASSET_DIR",
                "path": dropin.as_ref().map(|p| p.display().to_string()),
                "supports": ["list_assets", "import_dropin"]
            },
            "blender_mpfb2": blender_status_json(),
            "tripo_cloud": {
                "configured": env_set("TRIPO_API_KEY"),
                "env": "TRIPO_API_KEY"
            },
            "meshy_cloud": {
                "configured": env_set("MESHY_API_KEY"),
                "env": "MESHY_API_KEY"
            },
            "fal_cloud": {
                "configured": env_set("FAL_KEY"),
                "env": "FAL_KEY"
            }
        },
        "decal_tool": "scene_apply_decal",
        "companion_server": "tools/ai_3d_server_example.py",
        "mpfb2_script": "tools/mpfb2_generate_human.py",
        "max_import_bytes": MAX_IMPORT_BYTES,
        "max_texture_edge": 8192,
        "max_render_edge": 8192,
        "pipeline_note": "No secret values are ever read out or logged. Point ROZZ_AI_3D_ENDPOINT at a local/Colab Hunyuan3D/Trellis server, install Blender 4.2+ with MPFB2 for rigged CC0 humans, or drop generated .glb/.png decals into ROZZ_AI_ASSET_DIR."
    })
}

/// List `.glb`/`.gltf`/`.obj`/`.png` drop-in assets inside `ROZZ_AI_ASSET_DIR`.
pub fn list_dropin_assets() -> Value {
    let Some(dir) = asset_dir() else {
        return json!({
            "status": "provider_not_configured",
            "env": "ROZZ_AI_ASSET_DIR",
            "assets": [],
            "message": "Set ROZZ_AI_ASSET_DIR to a folder containing generated .glb or PBR .png files."
        });
    };
    let Ok(rd) = fs::read_dir(&dir) else {
        return json!({
            "status": "directory_missing",
            "path": dir.display().to_string(),
            "assets": []
        });
    };
    let mut assets = Vec::new();
    for entry in rd.flatten().take(64) {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let ext = p
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        if !matches!(ext.as_str(), "glb" | "gltf" | "obj" | "png") {
            continue;
        }
        let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
        assets.push(json!({
            "name": entry.file_name().to_string_lossy(),
            "ext": ext,
            "bytes": size,
        }));
    }
    json!({
        "status": "ok",
        "path": dir.display().to_string(),
        "assets": assets,
    })
}

/// Invoke a pluggable HTTP 3D generation endpoint returning either raw GLB bytes
/// or JSON `{"glb_base64": "..."}`. Uses system `curl` so zero TLS crates bloat
/// the engine binary.
pub fn fetch_glb_from_endpoint(endpoint: &str, payload: &Value) -> Result<Vec<u8>, String> {
    if !(endpoint.starts_with("http://") || endpoint.starts_with("https://")) {
        return Err("endpoint must use http:// or https://".into());
    }
    let body = serde_json::to_vec(payload).map_err(|e| format!("encoding request: {e}"))?;
    let curl_bin = if cfg!(windows) { "curl.exe" } else { "curl" };
    let tmp_path = env::temp_dir().join(format!(
        "rozz_ai_req_{}_{}.json",
        std::process::id(),
        body.len()
    ));
    fs::write(&tmp_path, &body).map_err(|e| format!("writing temp request payload: {e}"))?;
    let output = Command::new(curl_bin)
        .args([
            "--fail",
            "--silent",
            "--show-error",
            "--max-time",
            "180",
            "-X",
            "POST",
            "-H",
            "Content-Type: application/json",
            "--data-binary",
        ])
        .arg(format!("@{}", tmp_path.display()))
        .arg(endpoint)
        .output();
    let _ = fs::remove_file(&tmp_path);
    let output = output.map_err(|e| format!("failed to launch {curl_bin}: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "AI endpoint failed ({}): {}",
            output.status,
            stderr.trim()
        ));
    }
    let raw = output.stdout;
    if raw.len() >= 4 && &raw[..4] == b"glTF" {
        return Ok(raw);
    }
    let resp: Value = serde_json::from_slice(&raw)
        .map_err(|_| "AI endpoint returned neither binary GLB nor valid JSON".to_owned())?;
    let b64 = resp
        .get("glb_base64")
        .and_then(Value::as_str)
        .ok_or("AI endpoint JSON response did not include 'glb_base64'")?;
    STANDARD
        .decode(b64)
        .map_err(|e| format!("decoding glb_base64 from AI endpoint: {e}"))
}
