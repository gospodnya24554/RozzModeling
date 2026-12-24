//! Self-contained GLB 2.0 geometry. Both coordinate systems are right-handed,
//! Y-up and counterclockwise, so no axis swap or index reversal is needed.
use crate::scene::{Generated, Mesh, MAX_MESHES, MAX_TRIANGLES, MAX_VERTICES};
use crate::texture::BaseColorFilter;
use base64::{encoded_len, engine::general_purpose::STANDARD, write::EncoderWriter};
use glam::Vec3;
use serde_json::{json, Value};
use std::{
    io::{self, BufWriter, Write},
    path::Path,
};

pub(crate) const TEXT_BUFFER_PREFIX: &str = "data:application/gltf-buffer;base64,";

pub(crate) fn is_gltf_path(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gltf"))
}

const VERTEX_BYTES: u32 = 24; // interleaved float3 POSITION and float3 NORMAL

struct ImageView<'a> {
    image: &'a crate::texture::Image,
    offset: u32,
}
struct Batch<'a> {
    texture: Option<usize>,
    normal_texture: Option<usize>,
    metallic_roughness_texture: Option<usize>,
    mesh: &'a Mesh,
    min: Vec3,
    max: Vec3,
    vertex_offset: u32,
    index_offset: u32,
    index_bytes: u32,
    short: bool,
    vertex_stride: u32,
    accessor: usize,
}

fn invalid(reason: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, reason)
}

fn too_large() -> io::Error {
    invalid("geometry exceeds scene limits or GLB 32-bit size")
}

fn padding(n: u32) -> u32 {
    (4 - n % 4) % 4
}

/// Validate the entire scene before touching the destination. Keep only one
/// small descriptor per mesh; the generated vertex and index arrays stay put.
fn layout(scene: &Generated) -> io::Result<(Vec<Batch<'_>>, u32)> {
    if scene.meshes.is_empty() {
        return Err(invalid("no meshes to export"));
    }
    if scene.meshes.len() > MAX_MESHES {
        return Err(too_large());
    }
    let mut batches = Vec::with_capacity(scene.meshes.len());
    let (mut vertices_left, mut triangles_left) = (MAX_VERTICES, MAX_TRIANGLES);
    let mut rgb_left = crate::scene::packed_rgb::MAX_ROWS;
    let mut offset = 0u32;
    let mut accessor = 0;
    for mesh in &scene.meshes {
        let (nv, ni) = (mesh.vertices.len(), mesh.indices.len());
        if nv == 0 || ni == 0 || !ni.is_multiple_of(3) {
            return Err(invalid("expected a nonempty indexed triangle mesh"));
        }
        vertices_left = vertices_left.checked_sub(nv).ok_or_else(too_large)?;
        triangles_left = triangles_left.checked_sub(ni / 3).ok_or_else(too_large)?;
        let m = &mesh.material;
        if !m
            .base_color
            .to_array()
            .into_iter()
            .chain([m.roughness, m.metallic])
            .all(|v| (0.0..=1.0).contains(&v))
        {
            return Err(invalid("PBR factors must be finite and in [0, 1]"));
        }
        let (mut min, mut max) = (mesh.vertices[0].position, mesh.vertices[0].position);
        for vertex in &mesh.vertices {
            if !vertex.position.is_finite() || !vertex.normal.is_normalized() {
                return Err(invalid("expected finite positions and unit normals"));
            }
            min = min.min(vertex.position);
            max = max.max(vertex.position);
        }
        let mut last = 0;
        for f in mesh.indices.as_chunks::<3>().0 {
            last = last.max(f[0]).max(f[1]).max(f[2]);
            if last as usize >= nv {
                return Err(invalid("triangle index outside vertex array"));
            }
            // Separate indices can still collapse to one point in world-space f32.
            let [a, b, c] = f.map(|i| mesh.vertices[i as usize].position);
            let face = (b - a).cross(c - a);
            if face == Vec3::ZERO || !face.is_finite() {
                return Err(invalid("degenerate or invalid triangle"));
            }
        }
        // glTF reserves each index type's all-ones value for primitive restart.
        let short = last < u16::MAX as u32;
        if !mesh.uv.is_empty() && (mesh.uv.len() != nv || mesh.uv.iter().any(|uv| !uv.is_finite()))
        {
            return Err(invalid("expected finite UVs parallel to vertices"));
        }
        if mesh.double_sided && !mesh.sided_static_roles() {
            return Err(invalid("invalid double-sided static material role"));
        }
        let tangent_bytes = if let Some(normal) = &mesh.normal_paint {
            if mesh.uv.is_empty() {
                return Err(invalid(crate::texture::NORMAL_PROFILE.1));
            }
            crate::texture::validate_normal_frames(nv, &mesh.indices, &normal.tangents, |i| {
                mesh.vertices[i].normal
            })
            .map_err(|e| invalid(e.1))?;
            16
        } else {
            0
        };
        let rgb_bytes = if let Some(rgb) = &mesh.vertex_rgb {
            rgb_left = rgb_left.checked_sub(rgb.len()).ok_or_else(too_large)?;
            if rgb.len() != nv
                || rgb.iter().any(|&v| !crate::scene::packed_rgb::valid(v))
                || !mesh.uv.is_empty()
                || mesh.paint.is_some()
                || mesh.normal_paint.is_some()
                || mesh.metallic_roughness.is_some()
            {
                return Err(invalid("invalid scalar OPAQUE vertex RGB"));
            }
            12
        } else {
            0
        };
        let vertex_stride =
            VERTEX_BYTES + if mesh.uv.is_empty() { 0 } else { 8 } + tangent_bytes + rgb_bytes;
        let vertex_bytes = u32::try_from(nv)
            .ok()
            .and_then(|n| n.checked_mul(vertex_stride))
            .ok_or_else(too_large)?;
        let index_bytes = u32::try_from(ni)
            .ok()
            .and_then(|n| n.checked_mul(if short { 2 } else { 4 }))
            .ok_or_else(too_large)?;
        let index_offset = offset.checked_add(vertex_bytes).ok_or_else(too_large)?;
        batches.push(Batch {
            texture: None,
            normal_texture: None,
            metallic_roughness_texture: None,
            mesh,
            min,
            max,
            vertex_offset: offset,
            index_offset,
            index_bytes,
            short,
            vertex_stride,
            accessor,
        });
        accessor += if mesh.uv.is_empty() { 3 } else { 4 };
        accessor += usize::from(mesh.normal_paint.is_some());
        accessor += usize::from(mesh.vertex_rgb.is_some());
        offset = index_offset
            .checked_add(index_bytes)
            .and_then(|n| n.checked_add(padding(n)))
            .ok_or_else(too_large)?;
    }
    Ok((batches, offset))
}

// Encode one entry at a time instead of retaining a second JSON object tree.
fn array(doc: &mut Vec<u8>, key: &str, entries: impl IntoIterator<Item = Value>) -> io::Result<()> {
    write!(doc, r#","{key}":["#)?;
    for (i, entry) in entries.into_iter().enumerate() {
        if i != 0 {
            doc.push(b',');
        }
        serde_json::to_writer(&mut *doc, &entry)?;
    }
    doc.push(b']');
    Ok(())
}

fn document(
    batches: &[Batch<'_>],
    images: &[ImageView<'_>],
    textures: &[(usize, BaseColorFilter)],
    bin_len: u32,
    textual: bool,
) -> io::Result<(Vec<u8>, Option<usize>)> {
    let mut doc = Vec::new();
    doc.extend_from_slice(br#"{"asset":{"version":"2.0","generator":"RozzModeling"},"scene":0"#);
    let uri_slot = if textual {
        write!(
            &mut doc,
            ",\"buffers\":[{{\"byteLength\":{bin_len},\"uri\":\""
        )?;
        let at = doc.len();
        doc.extend_from_slice(b"\"}]");
        Some(at)
    } else {
        array(&mut doc, "buffers", [json!({"byteLength":bin_len})])?;
        None
    };
    array(
        &mut doc,
        "scenes",
        [json!({"nodes":(0..batches.len()).collect::<Vec<_>>()})],
    )?;
    array(
        &mut doc,
        "nodes",
        (0..batches.len()).map(|i| json!({"mesh":i})),
    )?;
    array(
        &mut doc,
        "meshes",
        batches.iter().enumerate().map(|(i, batch)| {
            let a = batch.accessor;
            let mut attributes = json!({"POSITION":a, "NORMAL":a+1});
            if !batch.mesh.uv.is_empty() {
                attributes["TEXCOORD_0"] = json!(a + 3);
            }
            if batch.normal_texture.is_some() {
                attributes["TANGENT"] = json!(a + 4);
            }
            if batch.mesh.vertex_rgb.is_some() {
                attributes["COLOR_0"] = json!(a + 3);
            }
            json!({"primitives":[{
                "attributes":attributes, "indices":a+2, "material":i, "mode":4
            }]})
        }),
    )?;
    array(
        &mut doc,
        "materials",
        batches.iter().map(|batch| {
            let m = &batch.mesh.material;
            let alpha = batch.mesh.paint.as_ref().map_or(1.0, |t| t.alpha_factor);
            let mut pbr = json!({
                "baseColorFactor":m.base_color.extend(alpha).to_array(),
                "roughnessFactor":m.roughness, "metallicFactor":m.metallic
            });
            if let Some(i) = batch.texture {
                pbr["baseColorTexture"] = json!({"index":i});
            }
            if let Some(i) = batch.metallic_roughness_texture {
                pbr["metallicRoughnessTexture"] = json!({"index": i,"texCoord":0});
            }
            let mut material = json!({"pbrMetallicRoughness":pbr});
            if batch.mesh.double_sided {
                material["doubleSided"] = json!(true);
            }
            if let Some(cutoff) = batch.mesh.paint.as_ref().and_then(|p| p.alpha_cutoff) {
                material["alphaMode"] = json!("MASK");
                material["alphaCutoff"] = json!(cutoff);
            }
            if let (Some(i), Some(n)) = (batch.normal_texture, &batch.mesh.normal_paint) {
                material["normalTexture"] =
                    json!({"index":i, "texCoord":0, "scale": n.scale.value()});
            }
            material
        }),
    )?;
    let views = batches.iter().flat_map(|b| {
        [
            json!({
                "buffer": 0, "target": 34962, "byteOffset": b.vertex_offset,
                "byteLength": b.index_offset - b.vertex_offset, "byteStride": b.vertex_stride
            }),
            json!({
                "buffer": 0, "target": 34963, "byteOffset": b.index_offset,
                "byteLength": b.index_bytes
            }),
        ]
    });
    array(
        &mut doc,
        "bufferViews",
        views.chain(images.iter().map(|v| {
            json!({
                "buffer":0,"byteOffset":v.offset,"byteLength":v.image.bytes().len()
            })
        })),
    )?;
    if !images.is_empty() {
        array(
            &mut doc,
            "images",
            (0..images.len())
                .map(|i| json!({"mimeType":"image/png","bufferView":2*batches.len()+i})),
        )?;
        let has_nearest = textures.iter().any(|(_, f)| f.is_nearest());
        let has_linear = textures.iter().any(|(_, f)| !f.is_nearest());
        array(
            &mut doc,
            "samplers",
            has_nearest
                .then_some(9728)
                .into_iter()
                .chain(has_linear.then_some(9729))
                .map(|mode| json!({"minFilter":mode,"magFilter":mode,"wrapS":10497,"wrapT":10497})),
        )?;
        array(
            &mut doc,
            "textures",
            textures.iter().map(|(image, filter)| json!({"source":image,"sampler":usize::from(has_nearest && !filter.is_nearest())})),
        )?;
    }
    let accessors = batches.iter().enumerate().flat_map(|(i, b)| {
        let count = b.mesh.vertices.len();
        [
            json!({
                "bufferView": 2*i, "componentType": 5126, "type": "VEC3", "count": count,
                "min": b.min.to_array(), "max": b.max.to_array()
            }),
            json!({
                "bufferView": 2*i, "componentType": 5126, "type": "VEC3",
                "count": count, "byteOffset": 12
            }),
            json!({
                "bufferView": 2*i+1, "componentType": if b.short { 5123 } else { 5125 },
                "type": "SCALAR", "count": b.mesh.indices.len()
            }),
        ].into_iter().chain((!b.mesh.uv.is_empty()).then(|| json!({
             "bufferView": 2*i, "componentType": 5126, "type": "VEC2", "count": count, "byteOffset": 24
        }))).chain(b.normal_texture.is_some().then(|| json!({
            "bufferView": 2*i, "componentType": 5126, "type": "VEC4", "count": count, "byteOffset":32
        }))).chain(b.mesh.vertex_rgb.is_some().then(|| json!({
            "bufferView": 2*i, "componentType": 5126, "type": "VEC3", "count": count, "byteOffset":24
        })))
    });
    array(&mut doc, "accessors", accessors)?;
    doc.push(b'}');
    Ok((doc, uri_slot))
}

struct Export<'a> {
    batches: Vec<Batch<'a>>,
    images: Vec<ImageView<'a>>,
    textures: Vec<(usize, BaseColorFilter)>,
    bin_len: u32,
}

impl<'a> Export<'a> {
    fn prepare(scene: &'a Generated) -> io::Result<Self> {
        let (mut batches, mut bin_len) = layout(scene)?;
        let mut images: Vec<ImageView<'_>> = Vec::new();
        let mut budget = crate::texture::Budget::default();
        let mut register = |image: &'a crate::texture::Image| -> io::Result<usize> {
            if let Some(i) = images.iter().position(|v| v.image == image) {
                return Ok(i);
            }
            budget.charge(image.bytes()).map_err(|e| invalid(e.1))?;
            let i = images.len();
            images.push(ImageView {
                image,
                offset: bin_len,
            });
            let n = u32::try_from(image.bytes().len()).map_err(|_| too_large())?;
            bin_len = bin_len
                .checked_add(n)
                .and_then(|r| r.checked_add(padding(n)))
                .ok_or_else(too_large)?;
            Ok(i)
        };
        // Preserve image deduplication and exact legacy order while allowing
        // up to two texture records per image (distinct filter bindings).
        let mut textures = Vec::new();
        let mut bind =
            |image: &'a crate::texture::Image, filter: BaseColorFilter| -> io::Result<usize> {
                let key = (register(image)?, filter);
                if let Some(i) = textures.iter().position(|v| *v == key) {
                    return Ok(i);
                }
                let index = textures.len();
                textures.push(key);
                Ok(index)
            };
        for b in &mut batches {
            if let Some(p) = &b.mesh.paint {
                if !p.filter.is_nearest()
                    && (p.alpha_cutoff.is_some()
                        || b.mesh.double_sided
                        || b.mesh.normal_paint.is_some()
                        || b.mesh.metallic_roughness.is_some())
                {
                    return Err(invalid(crate::texture::LINEAR_PROFILE.1));
                }
                if b.mesh.uv.is_empty()
                    || !crate::texture::valid_alpha(p.alpha_factor, p.alpha_cutoff)
                {
                    return Err(invalid("invalid textured UV0 mesh, alpha factor or cutoff"));
                }
                b.texture = Some(bind(&p.image, p.filter)?);
            }
        }
        let mut tangents = 0;
        for b in &mut batches {
            if let Some(n) = &b.mesh.normal_paint {
                tangents += n.tangents.len();
                if tangents > crate::texture::MAX_TANGENT_VERTICES {
                    return Err(invalid(crate::texture::NORMAL_COUNT.1));
                }
                b.normal_texture = Some(bind(&n.image, BaseColorFilter::Nearest)?);
            }
        }
        for b in &mut batches {
            if let Some(m) = &b.mesh.metallic_roughness {
                if b.mesh.uv.is_empty()
                    || b.mesh
                        .paint
                        .as_ref()
                        .is_some_and(|p| p.alpha_cutoff.is_some())
                {
                    return Err(invalid(crate::texture::METALLIC_ROUGHNESS_PROFILE.1));
                }
                b.metallic_roughness_texture = Some(bind(m, BaseColorFilter::Nearest)?);
            }
        }
        for b in &batches {
            if let Some(p) = &b.mesh.paint {
                p.image
                    .validate_role(p.alpha_cutoff.is_some())
                    .map_err(|e| invalid(e.1))?;
            }
            if let Some(n) = &b.mesh.normal_paint {
                n.image.validate_normal_role().map_err(|e| invalid(e.1))?;
            }
            if let Some(m) = &b.mesh.metallic_roughness {
                m.validate_role(false).map_err(|e| invalid(e.1))?;
            }
        }
        Ok(Self {
            batches,
            images,
            textures,
            bin_len,
        })
    }

    fn write_bin(&self, mut out: impl Write) -> io::Result<()> {
        for batch in &self.batches {
            for (i, v) in batch.mesh.vertices.iter().enumerate() {
                for component in v.position.to_array().into_iter().chain(v.normal.to_array()) {
                    out.write_all(&component.to_le_bytes())?;
                }
                if let Some(uv) = batch.mesh.uv.get(i) {
                    for component in uv.to_array() {
                        out.write_all(&component.to_le_bytes())?;
                    }
                }
                if let Some(n) = &batch.mesh.normal_paint {
                    for component in n.tangents[i].to_array() {
                        out.write_all(&component.to_le_bytes())?;
                    }
                }
                if let Some(rgb) = &batch.mesh.vertex_rgb {
                    for component in rgb[i].to_array() {
                        out.write_all(&component.to_le_bytes())?;
                    }
                }
            }
            if batch.short {
                for &index in &batch.mesh.indices {
                    out.write_all(&(index as u16).to_le_bytes())?;
                }
            } else {
                for &index in &batch.mesh.indices {
                    out.write_all(&index.to_le_bytes())?;
                }
            }
            out.write_all(&[0; 3][..padding(batch.index_bytes) as usize])?;
        }
        for v in &self.images {
            let bytes = v.image.bytes();
            out.write_all(bytes)?;
            out.write_all(&[0; 3][..padding(bytes.len() as u32) as usize])?;
        }
        Ok(())
    }
}

/// Write mesh geometry and linear metallic-roughness materials to any sink.
/// No seeking or second geometry buffer is required, even for large islands.
pub fn write_glb(scene: &Generated, out: impl Write) -> io::Result<()> {
    let export = Export::prepare(scene)?;
    let bin_len = export.bin_len;
    let (json, _) = document(
        &export.batches,
        &export.images,
        &export.textures,
        bin_len,
        false,
    )?;
    let len = u32::try_from(json.len()).map_err(|_| too_large())?;
    let json_len = len.checked_add(padding(len)).ok_or_else(too_large)?;
    let total = 28u32
        .checked_add(json_len)
        .and_then(|n| n.checked_add(bin_len))
        .ok_or_else(too_large)?;

    let mut out = BufWriter::new(out);
    out.write_all(b"glTF")?;
    out.write_all(&2u32.to_le_bytes())?;
    out.write_all(&total.to_le_bytes())?;
    out.write_all(&json_len.to_le_bytes())?;
    out.write_all(b"JSON")?;
    out.write_all(&json)?;
    out.write_all(&b"   "[..padding(len) as usize])?;
    drop(json);
    out.write_all(&bin_len.to_le_bytes())?;
    out.write_all(b"BIN\0")?;
    export.write_bin(&mut out)?;
    out.flush()
}

pub(crate) const MAX_TEXT_METADATA: usize = 2 * 1024 * 1024;

fn validate_text_envelope(metadata: usize, binary: usize) -> io::Result<()> {
    if metadata > MAX_TEXT_METADATA {
        return Err(invalid("glTF metadata exceeds 2 MiB"));
    }
    let size = encoded_len(binary, true)
        .and_then(|n| n.checked_add(TEXT_BUFFER_PREFIX.len()))
        .and_then(|n| n.checked_add(metadata))
        .filter(|&n| n <= crate::import::MAX_IMPORT_BYTES);
    if size.is_none() {
        return Err(invalid(
            "self-contained textual glTF exceeds 16 MiB; export as GLB instead",
        ));
    }
    Ok(())
}

/// Same validated scene as GLB, but the shared binary stream becomes a
/// single buffer data URI. Validate limits before opening a temporary file.
pub(crate) fn write_gltf_file(
    path: &Path,
    scene: &Generated,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let export = Export::prepare(scene)?;
    let (json, slot) = document(
        &export.batches,
        &export.images,
        &export.textures,
        export.bin_len,
        true,
    )?;
    validate_text_envelope(json.len(), export.bin_len as usize)?;
    let slot = slot.expect("textual document has a buffer URI slot");
    crate::output::write_atomic(path, |file| {
        let mut out = BufWriter::new(file);
        out.write_all(&json[..slot])?;
        out.write_all(TEXT_BUFFER_PREFIX.as_bytes())?;
        let mut encoded = EncoderWriter::new(&mut out, &STANDARD);
        {
            // Coalesce the per-component little-endian writes before base64.
            let mut raw = BufWriter::new(&mut encoded);
            export.write_bin(&mut raw)?;
            raw.flush()?;
        }
        encoded.finish()?;
        drop(encoded);
        out.write_all(&json[slot..])?;
        out.flush()?;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{Material, Scene, Vertex};

    #[test]
    fn named_cli_bake_matches_every_world_cpu_position_and_normal_bit() {
        // A moved owner after the neutral human and ground catches order and
        // local/world-space discrepancies. This uses real released actor data.
        let mut scene = Scene::parse(include_str!("../examples/human.scene.json")).unwrap();
        let mut neutral = scene.objects[0].clone();
        neutral.id = "unmodified".into();
        scene.objects[0].position = Vec3::new(2.345678, 3.456789, -1.234567);
        scene
            .apply_json(include_str!("../examples/human-nose.commands.json"))
            .unwrap();
        scene.objects.insert(0, neutral);
        scene.objects.rotate_left(1);
        let source = serde_json::to_vec(&scene).unwrap();
        let cpu = Scene::parse(std::str::from_utf8(&source).unwrap())
            .unwrap()
            .generate()
            .unwrap();
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("rozz-glb-bake-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        struct Cleanup(std::path::PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let dir = Cleanup(dir);
        let input = dir.0.join("before.json");
        let output = dir.0.join("after.glb");
        std::fs::write(&input, &source).unwrap();
        let args = [
            "export",
            "--scene",
            input.to_str().unwrap(),
            "--actor",
            "adult_manikin",
            "--bake-point-bend",
            "nose",
            "--out",
            output.to_str().unwrap(),
        ]
        .map(str::to_owned);
        let report = crate::execute(&crate::Options::parse(&args).unwrap()).unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&report).unwrap()["point_bend_bake"]["mode"],
            "static_bind"
        );
        assert_eq!(std::fs::read(input).unwrap(), source);
        let bytes = std::fs::read(output).unwrap();
        let (document, bin) = decode(&bytes);
        let meshes = document["meshes"].as_array().unwrap();
        assert_eq!(meshes.len(), cpu.meshes.len());
        for (desc, mesh) in meshes.iter().zip(cpu.meshes.iter()) {
            let primitive = &desc["primitives"][0];
            let access = |id: &Value| &document["accessors"][id.as_u64().unwrap() as usize];
            for (attribute, read) in [
                ("POSITION", (|v: &Vertex| v.position) as fn(&Vertex) -> Vec3),
                ("NORMAL", |v: &Vertex| v.normal),
            ] {
                let chunk = access(&primitive["attributes"][attribute]);
                assert_eq!(chunk["componentType"], 5126);
                assert_eq!(chunk["count"], mesh.vertices.len());
                let view = &document["bufferViews"][chunk["bufferView"].as_u64().unwrap() as usize];
                let stride = view["byteStride"].as_u64().unwrap() as usize;
                let start = view["byteOffset"].as_u64().unwrap() as usize
                    + chunk["byteOffset"].as_u64().unwrap_or_default() as usize;
                for (i, v) in mesh.vertices.iter().enumerate() {
                    let loc = start + i * stride;
                    for (raw, cpu) in bin[loc..loc + 12]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(read(v).to_array())
                    {
                        assert_eq!(*raw, cpu.to_le_bytes());
                    }
                }
            }
        }
    }

    fn triangle() -> Mesh {
        Mesh {
            double_sided: false,
            vertex_rgb: None,
            normal_paint: None,
            metallic_roughness: None,
            paint: None,
            uv: Vec::new(),
            vertices: [[-2., 0., 3.], [4., 0., 3.], [4., 2., 3.]]
                .map(|p| Vertex {
                    position: Vec3::from_array(p),
                    normal: Vec3::Z,
                })
                .into(),
            indices: vec![2, 0, 1],
            material: Material {
                base_color: Vec3::new(0.25, 0.5, 1.0),
                metallic: 0.125,
                roughness: 0.75,
            },
        }
    }

    fn fixture() -> Generated {
        let scene = Scene::demo();
        Generated {
            meshes: vec![triangle()],
            camera: scene.camera,
            light: scene.light,
        }
    }

    fn word(bytes: &[u8], offset: usize) -> usize {
        u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize
    }

    fn decode(bytes: &[u8]) -> (Value, &[u8]) {
        assert_eq!(&bytes[..4], b"glTF");
        assert_eq!(word(bytes, 4), 2);
        assert_eq!(word(bytes, 8), bytes.len());
        assert_eq!(bytes.len() % 4, 0);
        let end = 20 + word(bytes, 12);
        assert_eq!(end % 4, 0);
        assert_eq!(&bytes[16..20], b"JSON");
        let json: Value = serde_json::from_slice(&bytes[20..end]).unwrap();
        let pad = &bytes[bytes[..end].iter().rposition(|&b| b == b'}').unwrap() + 1..end];
        assert!(pad.len() <= 3 && pad.iter().all(|&b| b == b' '));
        assert_eq!(&bytes[end + 4..end + 8], b"BIN\0");
        let bin = &bytes[end + 8..];
        assert_eq!(word(bytes, end), bin.len());
        assert_eq!(json["buffers"][0]["byteLength"], bin.len());
        for view in json["bufferViews"].as_array().unwrap() {
            let start = view["byteOffset"].as_u64().unwrap() as usize;
            assert_eq!(start % 4, 0);
            assert!(start + view["byteLength"].as_u64().unwrap() as usize <= bin.len());
        }
        (json, bin)
    }

    #[test]
    fn aligned_chunks_preserve_triangle_order_bounds_normals_and_linear_pbr() {
        let mut scene = fixture();
        scene.meshes.push(triangle());
        scene.meshes[1].vertices[0].position.x = -8.;
        let mut bytes = Vec::new();
        write_glb(&scene, &mut bytes).unwrap();
        let (doc, bin) = decode(&bytes);
        assert_eq!(doc["asset"]["version"], "2.0");
        assert_eq!(doc["scenes"][0]["nodes"], json!([0, 1]));
        assert_eq!(doc["nodes"][1]["mesh"], 1);
        let prim = &doc["meshes"][0]["primitives"][0];
        let accessor = |id: &Value| &doc["accessors"][id.as_u64().unwrap() as usize];
        let offset = |a: &Value| {
            let view = &doc["bufferViews"][a["bufferView"].as_u64().unwrap() as usize];
            (view["byteOffset"].as_u64().unwrap() + a["byteOffset"].as_u64().unwrap_or(0)) as usize
        };
        let position = accessor(&prim["attributes"]["POSITION"]);
        assert_eq!(position["min"], json!([-2., 0., 3.]));
        assert_eq!(position["max"], json!([4., 2., 3.]));
        let normal = accessor(&prim["attributes"]["NORMAL"]);
        assert_eq!(word(bin, offset(position)), (-2f32).to_bits() as usize);
        assert_eq!(word(bin, offset(normal) + 8), 1f32.to_bits() as usize);
        let indices = accessor(&prim["indices"]);
        assert_eq!(indices["componentType"], 5123);
        let start = offset(indices);
        assert_eq!(&bin[start..start + 8], &[2, 0, 0, 0, 1, 0, 0, 0]);
        let other = &doc["meshes"][1]["primitives"][0]["attributes"]["POSITION"];
        assert_eq!(
            word(bin, offset(accessor(other))),
            (-8f32).to_bits() as usize
        );
        let pbr =
            &doc["materials"][prim["material"].as_u64().unwrap() as usize]["pbrMetallicRoughness"];
        assert_eq!(pbr["baseColorFactor"], json!([0.25, 0.5, 1.0, 1.0]));
        assert_eq!(pbr["metallicFactor"], 0.125);
        assert_eq!(pbr["roughnessFactor"], 0.75);
    }

    #[test]
    fn index_width_uses_actual_maximum_and_avoids_primitive_restart() {
        let mut scene = fixture();
        let vertices = &mut scene.meshes[0].vertices;
        vertices.resize(65_537, vertices[2]);
        for (last, ty, width) in [(65_534, 5123, 2), (65_535, 5125, 4), (65_536, 5125, 4)] {
            scene.meshes[0].indices[0] = last;
            let mut bytes = Vec::new();
            write_glb(&scene, &mut bytes).unwrap();
            let (doc, bin) = decode(&bytes);
            let id = doc["meshes"][0]["primitives"][0]["indices"]
                .as_u64()
                .unwrap();
            let indices = &doc["accessors"][id as usize];
            assert_eq!(indices["componentType"], ty);
            let view = &doc["bufferViews"][indices["bufferView"].as_u64().unwrap() as usize];
            assert_eq!(view["byteLength"], 3 * width);
            let start = view["byteOffset"].as_u64().unwrap() as usize;
            assert_eq!(&bin[start..start + width], &last.to_le_bytes()[..width]);
        }
    }

    #[test]
    fn rejects_invalid_late_mesh_and_aggregate_overflow_before_writing() {
        let mut scene = fixture();
        let cases: &[fn(&mut Mesh)] = &[
            |m| m.vertices.clear(),
            |m| m.indices.clear(),
            |m| m.indices.push(0),
            |m| m.indices[1] = 3,
            |m| m.indices[1] = m.indices[0],
            |m| m.vertices[2].position = Vec3::new(1., 0., 3.),
            |m| m.vertices[1].position.y = f32::INFINITY,
            |m| m.vertices[1].normal.x = f32::NAN,
            |m| m.vertices[0].normal = Vec3::ZERO,
            |m| m.vertices[2].normal.z = 2.0,
            |m| m.material.base_color.y = -0.1,
            |m| m.material.metallic = f32::NAN,
            |m| m.material.roughness = 1.1,
            |m| m.vertices.resize(MAX_VERTICES, m.vertices[0]),
            |m| m.indices.resize(MAX_TRIANGLES * 3, 0),
        ];
        for (i, corrupt) in cases.iter().enumerate() {
            let mut mesh = triangle();
            corrupt(&mut mesh);
            scene.meshes.push(mesh);
            let mut bytes = Vec::new();
            let error = write_glb(&scene, &mut bytes).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput, "case {i}");
            assert!(bytes.is_empty(), "case {i}");
            scene.meshes.pop();
        }
    }

    #[test]
    fn rejects_empty_and_over_budget_mesh_lists() {
        let mut scene = fixture();
        scene.meshes.clear();
        let mut bytes = Vec::new();
        assert!(write_glb(&scene, &mut bytes).is_err());
        scene.meshes.resize_with(MAX_MESHES + 1, triangle);
        assert!(write_glb(&scene, &mut bytes).is_err());
        assert!(bytes.is_empty());
    }

    #[test]
    fn propagates_final_write_failure() {
        let mut short = [0u8; 24];
        let error = write_glb(&fixture(), &mut short[..]).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::WriteZero);
    }
}
