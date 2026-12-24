//! Bounded binary STL static geometry. STL carries no unit, axis, material or
//! mesh-index metadata; we keep the generated right-handed XYZ positions as-is.
use crate::scene::{Generated, Mesh, MAX_MESHES, MAX_TRIANGLES, MAX_VERTICES};
use glam::Vec3;
use std::{
    io::{self, BufWriter, Write},
    path::Path,
};

pub(crate) const NO_TEXTURE: &str = "STL cannot preserve the texture binding; export GLB instead";
pub(crate) const HEADER_BYTES: usize = 80;
pub(crate) const FACET_BYTES: usize = 50;

pub(crate) fn is_stl_path(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("stl"))
}

pub(crate) fn supported_position(p: Vec3) -> bool {
    // Match the native static mesh coordinate range. No silent clamping.
    p.is_finite() && p.abs().max_element() <= 8192.0
}

pub(crate) fn facet_normal([a, b, c]: [Vec3; 3]) -> Option<Vec3> {
    let cross = (b - a).cross(c - a);
    // Match the native static mesh's minimum supported face area.
    if cross.length_squared() < 1e-24 {
        return None;
    }
    cross.try_normalize()
}

fn triangle(mesh: &Mesh, [a, b, c]: [u32; 3]) -> Option<[Vec3; 3]> {
    let vertices = &mesh.vertices;
    Some([
        vertices.get(a as usize)?.position,
        vertices.get(b as usize)?.position,
        vertices.get(c as usize)?.position,
    ])
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

/// Validate the actual generated geometry before opening even a temporary file.
fn facet_count(scene: &Generated) -> io::Result<u32> {
    if scene.meshes.is_empty() || scene.meshes.len() > MAX_MESHES {
        return Err(invalid(
            "expected nonempty geometry within the scene mesh budget",
        ));
    }
    let limit = || invalid("STL geometry exceeds scene budgets");
    let (mut vertices_left, mut triangles_left) = (MAX_VERTICES, MAX_TRIANGLES);
    for mesh in &scene.meshes {
        let (faces, rem) = mesh.indices.as_chunks::<3>();
        if faces.is_empty() || !rem.is_empty() {
            return Err(invalid("expected an indexed triangle mesh"));
        }
        vertices_left = vertices_left
            .checked_sub(mesh.vertices.len())
            .ok_or_else(limit)?;
        triangles_left = triangles_left.checked_sub(faces.len()).ok_or_else(limit)?;
        if mesh
            .vertices
            .iter()
            .any(|v| !supported_position(v.position))
        {
            return Err(invalid(
                "STL world positions must be finite and in -8192..=8192",
            ));
        }
        for &indices in faces {
            let points =
                triangle(mesh, indices).ok_or_else(|| invalid("invalid triangle index"))?;
            if facet_normal(points).is_none() {
                return Err(invalid("STL contains a degenerate or too small triangle"));
            }
        }
    }
    u32::try_from(MAX_TRIANGLES - triangles_left).map_err(|_| limit())
}

/// Publish a complete little-endian STL, without staging a second mesh or
/// holding a whole encoded file in memory.
pub(crate) fn write_file(path: &Path, scene: &Generated) -> Result<(), Box<dyn std::error::Error>> {
    if scene.has_double_sided() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            crate::scene::DOUBLE_SIDED_BACKEND,
        )
        .into());
    }
    if scene.has_vertex_rgb() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            crate::scene::packed_rgb::BACKEND,
        )
        .into());
    }
    if scene.textured() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, NO_TEXTURE).into());
    }
    let count = facet_count(scene)?;
    crate::output::write_atomic(path, |file| {
        let mut out = BufWriter::new(file);
        let mut header = [0; HEADER_BYTES];
        let label = b"RozzModeling binary STL";
        header[..label.len()].copy_from_slice(label);
        out.write_all(&header)?;
        out.write_all(&count.to_le_bytes())?;
        let mut row = [0; FACET_BYTES]; // Attribute byte count remains zero.
        for mesh in &scene.meshes {
            for &face in mesh.indices.as_chunks::<3>().0 {
                let points = triangle(mesh, face).expect("validated triangle indices");
                let normal = facet_normal(points).expect("validated triangle geometry");
                let scalars = std::iter::once(normal)
                    .chain(points)
                    .flat_map(|v| v.to_array());
                for (dst, value) in row.as_chunks_mut::<4>().0.iter_mut().zip(scalars) {
                    *dst = value.to_le_bytes();
                }
                out.write_all(&row)?;
            }
        }
        out.flush()?;
        Ok(())
    })
}
