//! One editable, flat-shaded object per STL. Facets own all three corners:
//! STL has no sharing information, and no weld is performed.
use super::{error, too_large, Build, ImportError, Result, MAX_TRIANGLES, MAX_VERTICES};
use crate::{
    scene::Material,
    stl::{facet_normal, supported_position, FACET_BYTES, HEADER_BYTES},
};
use glam::Vec3;

const MAX_ASCII_LINE_BYTES: usize = 512;
const MAX_ASCII_LABEL_BYTES: usize = 128;
const MAX_ASCII_NUMBER_BYTES: usize = 96;

fn invalid(path: impl Into<String>, message: &'static str) -> ImportError {
    error("invalid_stl", path, message)
}

fn vector(bytes: &[u8; 12]) -> Vec3 {
    let words = bytes.as_chunks::<4>().0;
    Vec3::new(
        f32::from_le_bytes(words[0]),
        f32::from_le_bytes(words[1]),
        f32::from_le_bytes(words[2]),
    )
}

fn binary_facets(bytes: &[u8]) -> Result<&[[u8; FACET_BYTES]]> {
    let Some((start, payload)) = bytes.split_at_checked(HEADER_BYTES + 4) else {
        return Err(invalid(
            "header",
            "expected a binary STL header and facet count",
        ));
    };
    let declared = u32::from_le_bytes(start[HEADER_BYTES..].try_into().unwrap());
    let (facets, rem) = payload.as_chunks::<FACET_BYTES>();
    if !rem.is_empty() || facets.len() as u64 != u64::from(declared) {
        return Err(invalid(
            "facet_count",
            "binary STL size must be exactly 84 + 50 bytes per declared facet",
        ));
    }
    Ok(facets)
}

fn checked_facet(i: usize, raw: Vec3, points: [Vec3; 3]) -> Result<(Vec3, bool)> {
    if !raw.is_finite() {
        return Err(invalid(
            format!("facets[{i}].normal"),
            "expected finite components",
        ));
    }
    if !points.into_iter().all(supported_position) {
        return Err(invalid(
            format!("facets[{i}].positions"),
            "expected finite positions in -8192..=8192",
        ));
    }
    let geometric = facet_normal(points)
        .ok_or_else(|| invalid(format!("facets[{i}]"), "degenerate or too small triangle"))?;
    // Finite nonunit normals can still specify a direction. f64
    // normalization does not overflow for any finite input f32.
    let normal = if raw.is_normalized() {
        Some(raw)
    } else {
        raw.as_dvec3().try_normalize().map(|v| v.as_vec3())
    };
    Ok(match normal {
        Some(n) if n.dot(geometric) >= 0.9999 => (n, false),
        _ => (geometric, true),
    })
}

#[derive(Default)]
struct FlatMesh {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    recomputed: bool,
    attributes: bool,
}

impl FlatMesh {
    fn push(&mut self, points: [Vec3; 3], (normal, recomputed): (Vec3, bool)) {
        self.positions.extend_from_slice(&points);
        self.normals.extend_from_slice(&[normal; 3]);
        self.recomputed |= recomputed;
    }

    fn finish(self, build: &mut Build) -> Result<()> {
        let corners = self.positions.len();
        if corners == 0 {
            return Ok(()); // Normal empty_import handling at the shared boundary.
        }
        if self.recomputed {
            build
                .warning("Missing or inconsistent STL facet normals were recomputed from winding.");
        }
        if self.attributes {
            build.warning(
                "Nonzero STL facet attributes were ignored; no color or material was imported.",
            );
        }
        let material = Material {
            base_color: Vec3::new(0.67, 0.69, 0.71),
            roughness: 0.8,
            metallic: 0.0,
        };
        build.mesh(
            "stl",
            Vec3::ZERO,
            material,
            self.positions,
            (0..corners as u32).collect(),
            (self.normals, Vec::new()),
        )
    }
}

fn binary(facets: &[[u8; FACET_BYTES]], build: &mut Build) -> Result<()> {
    if facets.is_empty() {
        return Ok(());
    }
    // No facet-count-based allocations until actual length and scene caps pass.
    let corners = facets
        .len()
        .checked_mul(3)
        .ok_or_else(|| too_large("facets"))?;
    build.room(corners, facets.len(), "facets")?;
    let mut mesh = FlatMesh {
        positions: Vec::with_capacity(corners),
        normals: Vec::with_capacity(corners),
        ..FlatMesh::default()
    };
    for (i, facet) in facets.iter().enumerate() {
        let vectors = facet.as_chunks::<12>().0;
        let points = [
            vector(&vectors[1]),
            vector(&vectors[2]),
            vector(&vectors[3]),
        ];
        mesh.push(points, checked_facet(i, vector(&vectors[0]), points)?);
        mesh.attributes |= facet[48..] != [0, 0];
    }
    mesh.finish(build)
}

struct AsciiRows<'a>(std::str::Lines<'a>);

impl<'a> AsciiRows<'a> {
    fn next(&mut self) -> Result<Option<&'a str>> {
        for line in self.0.by_ref() {
            if line.len() > MAX_ASCII_LINE_BYTES {
                return Err(error(
                    "import_limit",
                    "ascii.line",
                    "STL ASCII line exceeds 512 bytes",
                ));
            }
            if line.contains('\r') {
                return Err(invalid("ascii.line", "expected LF or CRLF line separation"));
            }
            let line = line.trim_matches([' ', '\t']);
            if !line.is_empty() {
                return Ok(Some(line));
            }
        }
        Ok(None)
    }

    fn required(&mut self, path: &'static str) -> Result<&'a str> {
        self.next()?
            .ok_or_else(|| invalid(path, "unexpected end of ASCII STL"))
    }

    fn exact(&mut self, words: &[&str]) -> Result<()> {
        if self
            .required("ascii.facets")?
            .split_ascii_whitespace()
            .eq(words.iter().copied())
        {
            Ok(())
        } else {
            Err(invalid("ascii.facets", "unexpected ASCII STL facet row"))
        }
    }
}

fn label<'a>(line: &'a str, marker: &str) -> Result<Option<&'a str>> {
    let Some(rest) = line.strip_prefix(marker) else {
        return Ok(None);
    };
    if !rest.is_empty() && !rest.starts_with([' ', '\t']) {
        return Ok(None);
    }
    let name = rest.trim_matches([' ', '\t']);
    if name.len() > MAX_ASCII_LABEL_BYTES {
        return Err(error(
            "import_limit",
            "ascii.solid",
            "STL solid label exceeds 128 bytes",
        ));
    }
    Ok(Some(name))
}

fn ascii_vector(row: &str, prefix: &[&str], path: &'static str) -> Result<Vec3> {
    let bad_vector = || {
        invalid(
            path,
            "expected exactly three finite float32 values on the row",
        )
    };
    let mut words = row.split_ascii_whitespace();
    for &expected in prefix {
        if words.next() != Some(expected) {
            return Err(bad_vector());
        }
    }
    let mut values = [0.; 3];
    for value in &mut values {
        let word = words.next().ok_or_else(bad_vector)?;
        if word.len() > MAX_ASCII_NUMBER_BYTES {
            return Err(error(
                "import_limit",
                path,
                "STL ASCII number exceeds 96 bytes",
            ));
        }
        *value = word
            .parse::<f32>()
            .ok()
            .filter(|n| n.is_finite())
            .ok_or_else(bad_vector)?;
    }
    if words.next().is_some() {
        return Err(bad_vector());
    }
    Ok(Vec3::from_array(values))
}

fn reserve_corners(rows: &mut Vec<Vec3>, limit: usize) -> Result<()> {
    if rows.len() + 3 > rows.capacity() {
        let capacity = (rows.capacity().max(48) * 2).min(limit);
        rows.try_reserve_exact(capacity - rows.len())
            .map_err(|_| too_large("facets"))?;
    }
    Ok(())
}

fn ascii(source: &str, build: &mut Build) -> Result<()> {
    let mut rows = AsciiRows(source.lines());
    let open = label(rows.required("ascii.solid")?, "solid")?
        .ok_or_else(|| invalid("ascii.solid", "expected a solid header"))?;
    let corner_limit =
        ((MAX_VERTICES - build.vertices) / 3).min(MAX_TRIANGLES - build.triangles) * 3;
    let mut mesh = FlatMesh::default();
    loop {
        let line = rows.required("ascii.solid")?;
        if let Some(close) = label(line, "endsolid")? {
            // Generated STL often names the opening solid only. If labels
            // were written at both ends, they must refer to the same solid.
            if !open.is_empty() && !close.is_empty() && open != close {
                return Err(invalid("ascii.solid", "solid labels do not match"));
            }
            if rows.next()?.is_some() {
                return Err(invalid("ascii.solid", "unexpected rows after endsolid"));
            }
            return mesh.finish(build);
        }
        let i = mesh.positions.len() / 3;
        build.room((i + 1) * 3, i + 1, "facets")?;
        let raw = ascii_vector(line, &["facet", "normal"], "ascii.normal")?;
        rows.exact(&["outer", "loop"])?;
        let mut points = [Vec3::ZERO; 3];
        for point in &mut points {
            *point = ascii_vector(rows.required("ascii.vertex")?, &["vertex"], "ascii.vertex")?;
        }
        rows.exact(&["endloop"])?;
        rows.exact(&["endfacet"])?;
        let normal = checked_facet(i, raw, points)?;
        reserve_corners(&mut mesh.positions, corner_limit)?;
        reserve_corners(&mut mesh.normals, corner_limit)?;
        mesh.push(points, normal);
    }
}

pub(super) fn read(bytes: &[u8], build: &mut Build) -> Result<()> {
    // The binary header is opaque and can start with "solid". Once its
    // exact framing matches, never retry as ASCII even if a facet is bad.
    let binary_error = match binary_facets(bytes) {
        Ok(facets) => return binary(facets, build),
        Err(error) => error,
    };
    let Some(rest) = bytes.trim_ascii_start().strip_prefix(b"solid") else {
        return Err(binary_error);
    };
    if rest
        .first()
        .is_some_and(|&b| !matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
        || !bytes
            .iter()
            .all(|b| b.is_ascii_graphic() || matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
    {
        return Err(binary_error);
    }
    let source =
        std::str::from_utf8(bytes).map_err(|_| invalid("ascii", "expected printable ASCII STL"))?;
    ascii(source, build)
}
