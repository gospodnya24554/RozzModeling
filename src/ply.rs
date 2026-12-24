//! A strict Stanford PLY 1.0 geometry exporter. No material extensions or fabricated attributes.
use crate::{
    error,
    scene::{Generated, Geometry, Mesh, Object, Scene, MAX_MESHES, MAX_TRIANGLES, MAX_VERTICES},
    Result,
};
use glam::Vec3;
use serde_json::json;
use std::{
    fs,
    io::{self, BufWriter, Write},
    path::Path,
    time::Instant,
};

#[path = "ply_srgb8.rs"]
mod srgb8;
pub(crate) use srgb8::{
    color_local, color_material, color_origin, decode_color, encode_color, COLOR_DECLARATION,
    COLOR_FLAG, COLOR_SCOPE, FACE_BYTES, MAX_COLOR_TRIANGLES, MAX_COLOR_VERTICES, ROW_BYTES,
};

pub(crate) const NO_TEXTURE: &str =
    "geometry-only PLY cannot preserve the base-color PNG; export static GLB instead";

pub(crate) const WARNING: &str =
    "PLY contains static geometry only: materials, textures and object boundaries are not exported.";

// Keep the bounded editable coordinate convention without quantizing positions
// when a vertex falls outside the local +/-8192 cube but is representable
// as a translated object.
const LOCAL_LIMIT: f32 = 8192.0;

pub(crate) fn local_origin(lo: Vec3, hi: Vec3) -> Option<Vec3> {
    let lower = (hi - LOCAL_LIMIT).max(Vec3::splat(-LOCAL_LIMIT));
    let upper = (lo + LOCAL_LIMIT).min(Vec3::splat(LOCAL_LIMIT));
    (!lower.cmpgt(upper).any()).then(|| Vec3::ZERO.clamp(lower, upper))
}

pub(crate) fn exact_local(origin: Vec3, point: Vec3) -> Option<Vec3> {
    // Keep the numeric attributes as-is on axes that don't need rebasing.
    let local = Vec3::select(origin.cmpeq(Vec3::ZERO), point, point - origin);
    (local.abs().max_element() <= LOCAL_LIMIT && origin + local == point).then_some(local)
}

// Rozz/glTF and the Blender PLY s/t convention use opposite V origins. Use
// the same explicit float32 reflection in both directions, never a clamp.
pub(crate) fn flip_v(v: f32) -> f32 {
    1.0 - v
}

fn includes_normals(g: &Geometry) -> bool {
    match g {
        Geometry::Mesh { normals, .. }
        | Geometry::MeshPacked { normals, .. }
        | Geometry::MeshCompact { normals, .. }
        | Geometry::MeshCompactUv { normals, .. } => !normals.is_empty(),
        Geometry::Modified { source, .. } => includes_normals(source),
        // Procedural shapes have normals supplied by their own geometry generator.
        _ => true,
    }
}

pub(crate) struct Export<'a> {
    meshes: &'a [Mesh],
    vertices: usize,
    faces: usize,
    normals: bool,
    uv: bool,
}

pub(crate) fn prepare<'a>(scene: &Scene, world: &'a Generated) -> Result<Export<'a>> {
    if world.has_double_sided() {
        return Err(error(
            "unsupported_double_sided_backend",
            "geometry",
            crate::scene::DOUBLE_SIDED_BACKEND,
        ));
    }
    if world.has_vertex_rgb() {
        return Err(error(
            "unsupported_vertex_color_backend",
            "geometry",
            crate::scene::packed_rgb::BACKEND,
        ));
    }
    let invalid = |message| error("invalid_ply", "geometry", message);
    let unsupported = |message| error("unsupported_ply", "geometry", message);
    let Some(first) = world.meshes.first() else {
        return Err(invalid("PLY requires at least one triangle mesh"));
    };
    if world.meshes.len() > MAX_MESHES {
        return Err(invalid("PLY exceeds the mesh budget"));
    }
    let normals = scene
        .objects
        .first()
        .is_some_and(|o| includes_normals(&o.geometry));
    if scene
        .objects
        .iter()
        .any(|o| includes_normals(&o.geometry) != normals)
    {
        return Err(unsupported("PLY needs normals on all or none of the exported objects; export them separately or use GLB"));
    }
    prepare_meshes(&world.meshes, normals, !first.uv.is_empty())
}

pub(crate) fn prepare_piece<'a>(object: &Object, mesh: &'a Mesh) -> Result<Export<'a>> {
    prepare_meshes(
        std::slice::from_ref(mesh),
        includes_normals(&object.geometry),
        !mesh.uv.is_empty(),
    )
}

fn prepare_meshes(meshes: &[Mesh], normals: bool, uv: bool) -> Result<Export<'_>> {
    let invalid = |message| error("invalid_ply", "geometry", message);
    let unsupported = |message| error("unsupported_ply", "geometry", message);
    let (mut vertices_left, mut faces_left) = (MAX_VERTICES, MAX_TRIANGLES);
    let (mut lo, mut hi) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
    for mesh in meshes {
        let vertices = mesh.vertices.len();
        if vertices < 3 || mesh.indices.is_empty() || !mesh.indices.len().is_multiple_of(3) {
            return Err(invalid("PLY requires nonempty indexed triangles"));
        }
        vertices_left = vertices_left
            .checked_sub(vertices)
            .ok_or_else(|| invalid("PLY exceeds the vertex budget"))?;
        faces_left = faces_left
            .checked_sub(mesh.indices.len() / 3)
            .ok_or_else(|| invalid("PLY exceeds the face budget"))?;
        let mesh_has_uv = !mesh.uv.is_empty();
        if mesh_has_uv != uv {
            return Err(unsupported("PLY needs UVs on all or none of the exported meshes; export them separately or use GLB"));
        }
        if uv && (mesh.uv.len() != vertices || mesh.uv.iter().any(|st| !st.is_finite())) {
            return Err(invalid("PLY requires one finite UV pair per vertex"));
        }
        for v in &mesh.vertices {
            if !v.position.is_finite() || (normals && !v.normal.is_normalized()) {
                return Err(invalid(
                    "PLY requires finite XYZ and unit vertex normals if included",
                ));
            }
            lo = lo.min(v.position);
            hi = hi.max(v.position);
        }
        for tri in mesh.indices.as_chunks::<3>().0 {
            if tri.iter().any(|&i| i as usize >= vertices) {
                return Err(invalid("PLY triangle index outside the vertex table"));
            }
            let [a, b, c] = tri.map(|i| mesh.vertices[i as usize].position);
            let n = (b - a).cross(c - a);
            if !n.is_finite() || n.length_squared() < 1e-24 {
                return Err(invalid("PLY contains a degenerate triangle"));
            }
        }
    }
    let range_hint = "PLY world coordinates cannot fit into one editable object without precision loss; export smaller pieces or use GLB";
    let origin = local_origin(lo, hi).ok_or_else(|| unsupported(range_hint))?;
    if origin != Vec3::ZERO
        && meshes
            .iter()
            .flat_map(|m| &m.vertices)
            .any(|v| exact_local(origin, v.position).is_none())
    {
        return Err(unsupported(range_hint));
    }
    Ok(Export {
        meshes,
        vertices: MAX_VERTICES - vertices_left,
        faces: MAX_TRIANGLES - faces_left,
        normals,
        uv,
    })
}

impl Export<'_> {
    pub(crate) fn profile(&self) -> (usize, usize, bool, bool) {
        (self.vertices, self.faces, self.normals, self.uv)
    }

    pub(crate) fn write(&self, out: impl Write) -> io::Result<()> {
        if self.meshes.iter().any(|m| {
            m.paint.is_some() || m.normal_paint.is_some() || m.metallic_roughness.is_some()
        }) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, NO_TEXTURE));
        }
        let mut out = BufWriter::new(out);
        writeln!(out, "ply\nformat binary_little_endian 1.0\ncomment Generated by RozzModeling\nelement vertex {}", self.vertices)?;
        out.write_all(b"property float x\nproperty float y\nproperty float z\n")?;
        if self.normals {
            out.write_all(b"property float nx\nproperty float ny\nproperty float nz\n")?;
        }
        if self.uv {
            out.write_all(b"property float s\nproperty float t\n")?;
        }
        writeln!(
            out,
            "element face {}\nproperty list uchar int vertex_indices\nend_header",
            self.faces
        )?;
        for mesh in self.meshes {
            for (i, v) in mesh.vertices.iter().enumerate() {
                for value in v.position.to_array() {
                    out.write_all(&value.to_le_bytes())?;
                }
                if self.normals {
                    for value in v.normal.to_array() {
                        out.write_all(&value.to_le_bytes())?;
                    }
                }
                if self.uv {
                    let uv = mesh.uv[i];
                    out.write_all(&uv.x.to_le_bytes())?;
                    out.write_all(&flip_v(uv.y).to_le_bytes())?;
                }
            }
        }
        let mut base = 0u32;
        for mesh in self.meshes {
            for tri in mesh.indices.as_chunks::<3>().0 {
                let mut record = [0; 13];
                record[0] = 3;
                for (part, &index) in record[1..].as_chunks_mut::<4>().0.iter_mut().zip(tri) {
                    // Bounded by MAX_VERTICES, well below the nonnegative i32 limit.
                    *part = (base + index).to_le_bytes();
                }
                out.write_all(&record)?;
            }
            base += mesh.vertices.len() as u32;
        }
        out.flush()
    }
}

fn rgb_scope(path: &str, message: &'static str) -> crate::SceneError {
    error("unsupported_ply_vertex_colors", path, message)
}

pub(crate) fn run_vertex_rgb_export(source: &Path, destination: &Path) -> Result<String> {
    run_rgb_export_with(source, destination, || Ok(()))
}

fn run_rgb_export_with(
    source: &Path,
    destination: &Path,
    before_publish: impl FnOnce() -> io::Result<()>,
) -> Result<String> {
    match fs::symlink_metadata(destination) {
        Ok(_) => {
            return Err(error(
                "output_conflict",
                destination.display(),
                "destination already exists",
            ))
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(error("output_io", destination.display(), e)),
    }
    let scene = Scene::parse(&crate::read_json(source, crate::scene::MAX_SCENE_BYTES)?)?;
    let [object] = scene.objects.as_slice() else {
        return Err(rgb_scope(
            "objects",
            "expected exactly one direct vertex-RGB mesh",
        ));
    };
    if !scene.images.is_empty()
        || scene.stock_athletic_top.is_some()
        || object.double_sided
        || object.base_color_texture.is_some()
        || object.normal_texture.is_some()
        || object.metallic_roughness_texture.is_some()
    {
        return Err(rgb_scope(
            "objects[0]",
            "expected one untextured, one-sided mesh without attachments",
        ));
    }
    let Geometry::MeshCompactRgb {
        positions,
        indices,
        normals,
        rgb,
    } = &object.geometry
    else {
        return Err(rgb_scope(
            "objects[0].geometry",
            "expected one direct authored RGB mesh without UVs or modifiers",
        ));
    };
    if positions.len() > MAX_COLOR_VERTICES || indices.len() > 3 * MAX_COLOR_TRIANGLES {
        return Err(error(
            "ply_vertex_color_limit",
            "objects[0].geometry",
            "at most 32768 vertices and 32768 triangles",
        ));
    }
    if normals.len() != positions.len() || rgb.len() != positions.len() {
        return Err(rgb_scope(
            "objects[0].geometry",
            "normals and RGB must be authored for all positions",
        ));
    }
    let m = object.material;
    let neutral = color_material();
    if m.base_color.to_array().map(f32::to_bits) != neutral.base_color.to_array().map(f32::to_bits)
        || m.roughness.to_bits() != neutral.roughness.to_bits()
        || m.metallic.to_bits() != neutral.metallic.to_bits()
    {
        return Err(rgb_scope(
            "objects[0].material",
            "expected exact neutral white/.8/0; PLY cannot carry material factors",
        ));
    }
    for (i, &v) in rgb.iter().enumerate() {
        if encode_color(v).is_none() {
            return Err(error("nonrepresentable_ply_vertex_color", format!("objects[0].geometry.rgb_f32le[{i}]"),
                "each RGB component must exactly equal a decoded sRGB8 value; no rounding or negative zero"));
        }
    }
    let start = Instant::now();
    let world = scene.generate()?;
    let generation_ms = crate::ms(start.elapsed());
    let [mesh] = world.meshes.as_slice() else {
        return Err(rgb_scope(
            "objects",
            "expected exactly one generated RGB mesh",
        ));
    };
    if color_origin(mesh.vertices.iter().map(|v| v.position)).is_none() {
        return Err(rgb_scope(
            "objects[0].geometry",
            "world positions cannot reopen with their original float32 words",
        ));
    }

    let mut written = 0;
    crate::output::write_new_atomic(destination, |file| {
        let mut out = BufWriter::new(&mut *file);
        writeln!(out, "ply\nformat binary_little_endian 1.0\ncomment color_space {COLOR_DECLARATION}\nelement vertex {}", mesh.vertices.len())?;
        out.write_all(b"property float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n")?;
        writeln!(out, "element face {}\nproperty list uchar int vertex_indices\nend_header", mesh.indices.len()/3)?;
        for (v, &color) in mesh.vertices.iter().zip(rgb.iter()) {
            let mut row = [0; ROW_BYTES];
            for (dst, f) in row[..24].as_chunks_mut::<4>().0.iter_mut()
                .zip(v.position.to_array().into_iter().chain(v.normal.to_array())) {
                *dst = f.to_le_bytes();
            }
            row[24..].copy_from_slice(&encode_color(color).expect("preflight exact sRGB8"));
            out.write_all(&row)?;
        }
        for tri in mesh.indices.as_chunks::<3>().0 {
            let mut row = [0; FACE_BYTES];
            row[0] = 3;
            for (dst, id) in row[1..].as_chunks_mut::<4>().0.iter_mut().zip(tri) {
                *dst = id.to_le_bytes();
            }
            out.write_all(&row)?;
        }
        out.flush()?;
        drop(out);
        written = file.metadata()?.len();
        Ok(())
    }, || Ok(before_publish()?)).map_err(|why| {
        let code = if why.downcast_ref::<io::Error>().is_some_and(|e| e.kind() == io::ErrorKind::AlreadyExists) {
            "output_conflict"
        } else {
            "output_io"
        };
        error(code, destination.display(), why)
    })?;
    Ok(json!({
        "ok": true, "command": "export", "format": "ply", "scope": COLOR_SCOPE,
        "color_encoding": COLOR_DECLARATION, "vertex_color_rows": rgb.len(),
        "geometry": crate::geometry(&world), "generation_ms": generation_ms,
        "out": destination, "output_bytes": written
    })
    .to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::texture::{make_test_image, Paint};
    use glam::Vec2;

    #[test]
    fn low_level_writer_never_writes_a_textured_world() {
        let scene = Scene::demo();
        let mut world = scene.generate().unwrap();
        world.meshes.truncate(1);
        let mesh = &mut world.meshes[0];
        mesh.uv.resize(mesh.vertices.len(), Vec2::ZERO);
        mesh.paint = Some(Paint {
            filter: crate::texture::BaseColorFilter::Nearest,
            image: make_test_image(1, 1, 3, &[241, 14, 8]),
            alpha_factor: 1.0,
            alpha_cutoff: Some(0.5),
        });
        assert!(world.textured());
        let writer = prepare(&scene, &world).unwrap();
        let mut bytes = Vec::new();
        assert_eq!(
            writer.write(&mut bytes).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        assert!(bytes.is_empty());
    }
}

#[cfg(test)]
#[path = "ply_vertex_colors_tests.rs"]
mod vertex_colors_tests;
