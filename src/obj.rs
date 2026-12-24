//! Geometry-only Wavefront OBJ export. Polygon syntax follows the original
//! Wavefront Advanced Visualizer Object Files appendix (v, vt, vn and f).
use crate::scene::{Generated, MAX_MESHES, MAX_TRIANGLES, MAX_VERTICES};
use glam::Vec3;
use std::{
    io::{self, BufWriter, Write},
    path::Path,
};

pub(crate) const NO_TEXTURE: &str =
    "geometry-only OBJ cannot carry an embedded material map; export static GLB or self-contained glTF to preserve it";

pub(crate) fn is_obj_path(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("obj"))
}

fn invalid(reason: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, reason)
}

fn validate(scene: &Generated) -> io::Result<()> {
    if scene.has_double_sided() {
        return Err(invalid(crate::scene::DOUBLE_SIDED_BACKEND));
    }
    if scene.has_vertex_rgb() {
        return Err(invalid(crate::scene::packed_rgb::BACKEND));
    }
    if scene.textured() {
        return Err(invalid(NO_TEXTURE));
    }
    if scene.meshes.is_empty() || scene.meshes.len() > MAX_MESHES {
        return Err(invalid("OBJ requires a bounded nonempty set of meshes"));
    }
    let (mut vertices_left, mut faces_left) = (MAX_VERTICES, MAX_TRIANGLES);
    for m in &scene.meshes {
        let count = m.vertices.len();
        let (faces, tail) = m.indices.as_chunks::<3>();
        if count == 0 || faces.is_empty() || !tail.is_empty() {
            return Err(invalid("OBJ requires indexed triangles"));
        }
        vertices_left = vertices_left
            .checked_sub(count)
            .ok_or_else(|| invalid("OBJ vertex budget exceeded"))?;
        faces_left = faces_left
            .checked_sub(faces.len())
            .ok_or_else(|| invalid("OBJ triangle budget exceeded"))?;
        if m.vertices
            .iter()
            .any(|v| !v.position.is_finite() || !v.normal.is_normalized())
        {
            return Err(invalid("OBJ requires finite positions and unit normals"));
        }
        if !m.uv.is_empty() && (m.uv.len() != count || m.uv.iter().any(|v| !v.is_finite())) {
            return Err(invalid("OBJ requires one finite UV pair per point"));
        }
        for &face in faces {
            if face.iter().any(|i| *i as usize >= count) {
                return Err(invalid("OBJ triangle index outside vertex array"));
            }
            let [a, b, c] = face.map(|i| m.vertices[i as usize].position);
            let cross = (b - a).cross(c - a);
            if cross == Vec3::ZERO || !cross.is_finite() {
                return Err(invalid("OBJ contains a degenerate or invalid triangle"));
            }
        }
    }
    Ok(())
}

fn encode(scene: &Generated, mut out: impl Write) -> io::Result<()> {
    out.write_all(b"# RozzModeling OBJ: static geometry, Y-up world coordinates in metres\n")?;
    // All meshes have one normal per position. UV offsets are independent
    // because only some meshes may have authored UV0.
    let (mut first_vertex, mut first_uv) = (1, 1);
    for (index, mesh) in scene.meshes.iter().enumerate() {
        writeln!(out, "o Mesh_{index}")?;
        for v in &mesh.vertices {
            let [x, y, z] = v.position.to_array();
            writeln!(out, "v {x:e} {y:e} {z:e}")?;
        }
        for uv in &mesh.uv {
            // Native UVs use glTF's upper-left convention. Reflect V once
            // for OBJ readers such as Blender, without clamping tiled UVs.
            let u = uv.x;
            let v = 1.0_f64 - f64::from(uv.y);
            writeln!(out, "vt {u:e} {v:e}")?;
        }
        for v in &mesh.vertices {
            let [x, y, z] = v.normal.to_array();
            writeln!(out, "vn {x:e} {y:e} {z:e}")?;
        }
        // Some readers only display custom vertex normals when their face
        // is smooth. Both streams are written explicitly for every corner.
        out.write_all(b"s 1\n")?;
        for &face in mesh.indices.as_chunks::<3>().0 {
            out.write_all(b"f")?;
            for i in face.map(|i| i as usize) {
                let v = first_vertex + i;
                if mesh.uv.is_empty() {
                    write!(out, " {v}//{v}")?;
                } else {
                    let t = first_uv + i;
                    write!(out, " {v}/{t}/{v}")?;
                }
            }
            out.write_all(b"\n")?;
        }
        first_vertex += mesh.vertices.len();
        first_uv += mesh.uv.len();
    }
    Ok(())
}

/// Validate the entire static world before even accessing a temporary file.
/// A fixed-size I/O buffer is the only output staging.
pub(crate) fn write_file(path: &Path, scene: &Generated) -> Result<(), Box<dyn std::error::Error>> {
    validate(scene)?;
    crate::output::write_atomic(path, |file| {
        let mut out = BufWriter::new(file);
        encode(scene, &mut out)?;
        out.flush()?;
        Ok(())
    })
}
