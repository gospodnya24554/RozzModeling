//! Geometry-only interchange for the dense tools. Stream from disk directly
//! into the two indexed arrays. The regular scene and JSON limits stay intact.
//! UVs, colors and author normals are discarded: sculpt computes new normals.
use crate::{
    dense_sculpt::{MAX_TRIANGLES, MAX_VERTICES},
    error, Result,
};
use glam::Vec3;
use std::{
    fs::File,
    io::{self, BufRead, BufReader, BufWriter, Read, Write},
    path::Path,
};

mod obj;
mod ply;
#[cfg(test)]
mod tests;

type Mesh = (Vec<Vec3>, Vec<u32>);
const MAX_BYTES: u64 = 2 << 30;
const MAX_LINE: u64 = 16 << 10;
const BUFFER_SIZE: usize = 128 << 10;

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn line(reader: &mut impl BufRead, text: &mut String) -> io::Result<usize> {
    text.clear();
    let n = reader.take(MAX_LINE + 1).read_line(text)?;
    if n as u64 > MAX_LINE {
        return Err(invalid("line exceeds 16 KiB"));
    }
    Ok(n)
}

fn number(word: Option<&str>) -> io::Result<f32> {
    word.and_then(|s| s.parse::<f32>().ok())
        .filter(|f| f.is_finite())
        .ok_or_else(|| invalid("expected a finite number"))
}

fn validate(positions: &[Vec3], indices: &[u32]) -> io::Result<()> {
    if !(3..=MAX_VERTICES).contains(&positions.len())
        || !(3..=3 * MAX_TRIANGLES).contains(&indices.len())
        || !indices.len().is_multiple_of(3)
    {
        return Err(invalid("empty, oversized or non-triangle mesh"));
    }
    if positions
        .iter()
        .any(|p| !p.is_finite() || p.abs().max_element() > 8192.0)
    {
        return Err(invalid("expected finite XYZ in [-8192, 8192]"));
    }
    for tri in indices.as_chunks::<3>().0 {
        if tri.iter().any(|&i| i as usize >= positions.len()) {
            return Err(invalid("triangle index outside the vertex table"));
        }
        let [a, b, c] = tri.map(|i| positions[i as usize]);
        if (b - a).cross(c - a).length_squared() < 1e-24 {
            return Err(invalid("degenerate triangle"));
        }
    }
    Ok(())
}

pub(crate) fn read(path: &Path) -> Result<Mesh> {
    let source = path.display();
    let open_error = |e| error("input_io", &source, e);
    let meta = path.metadata().map_err(open_error)?;
    if !meta.is_file() || meta.len() > MAX_BYTES {
        return Err(error(
            "dense_limit",
            &source,
            "expected a regular file up to 2 GiB",
        ));
    }
    let file = File::open(path).map_err(open_error)?;
    let len = file.metadata().map_err(open_error)?.len();
    if len != meta.len() {
        return Err(error(
            "input_io",
            &source,
            "file size changed while opening",
        ));
    }
    // Reading one byte beyond the original length detects a growing input.
    let mut reader = BufReader::with_capacity(BUFFER_SIZE, file.take(len + 1));
    let ext = path.extension().unwrap_or_default();
    let data = if ext.eq_ignore_ascii_case("ply") {
        ply::decode(&mut reader, len)
    } else if ext.eq_ignore_ascii_case("obj") {
        obj::decode(&mut reader)
    } else {
        return Err(error(
            "unsupported_dense_mesh",
            &source,
            "expected .ply or .obj",
        ));
    };
    let mesh = data
        .and_then(|mesh| {
            validate(&mesh.0, &mesh.1)?;
            Ok(mesh)
        })
        .map_err(|e| {
            let code = match e.kind() {
                io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof => "invalid_dense_mesh",
                _ => "input_io",
            };
            error(code, &source, e)
        })?;
    if reader.get_ref().limit() != 1 || !reader.buffer().is_empty() {
        return Err(error(
            "input_io",
            &source,
            "file size changed while reading",
        ));
    }
    Ok(mesh)
}

pub(crate) fn save(
    path: &Path,
    positions: &[Vec3],
    normals: &[Vec3],
    indices: &[u32],
) -> Result<()> {
    if !path
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("ply"))
    {
        return Err(error(
            "unsupported_dense_mesh",
            path.display(),
            "expected a new .ply path",
        ));
    }
    validate(positions, indices).map_err(|e| error("invalid_dense_mesh", path.display(), e))?;
    if normals.len() != positions.len() || normals.iter().any(|n| !n.is_normalized()) {
        return Err(error(
            "invalid_dense_mesh",
            path.display(),
            "expected one unit normal per vertex",
        ));
    }
    crate::output::write_new_atomic(
        path,
        |file| {
            let mut out = BufWriter::with_capacity(BUFFER_SIZE, file);
            writeln!(out, "ply\nformat binary_little_endian 1.0\nelement vertex {}", positions.len())?;
            out.write_all(b"property float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz\n")?;
            writeln!(out, "element face {}\nproperty list uchar int vertex_indices\nend_header", indices.len()/3)?;
            for (&p, &n) in positions.iter().zip(normals) {
                let mut row = [0; 24];
                for (bytes, value) in row.as_chunks_mut::<4>().0.iter_mut().zip([p.x,p.y,p.z,n.x,n.y,n.z]) {
                    *bytes = value.to_le_bytes();
                }
                out.write_all(&row)?;
            }
            for tri in indices.as_chunks::<3>().0 {
                let mut row = [0; 13];
                row[0] = 3;
                for (bytes, index) in row[1..].as_chunks_mut::<4>().0.iter_mut().zip(tri) {
                    *bytes = index.to_le_bytes();
                }
                out.write_all(&row)?;
            }
            out.flush()?;
            Ok(())
        },
        || Ok(()),
    ).map_err(|e| {
        let code = if e.downcast_ref::<io::Error>().is_some_and(|e| e.kind()==io::ErrorKind::AlreadyExists) {
            "output_conflict"
        } else {
            "output_io"
        };
        error(code, path.display(), e)
    })
}
