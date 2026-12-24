//! Read a bounded, loss-aware subset of Stanford PLY 1.0 into one editable mesh.
use super::{error, Build, Result};
use crate::ply::{exact_local, flip_v, local_origin};
use crate::scene::Material;
use glam::{Vec2, Vec3};

const MAX_HEADER_BYTES: usize = 16 * 1024;
const MAX_ASCII_ROW: usize = 512;

#[derive(Clone, Copy)]
enum Encoding {
    BinaryLe,
    BinaryBe,
    Ascii,
}

struct Layout {
    encoding: Encoding,
    verts: usize,
    faces: usize,
    width: usize,
    xyz: [usize; 3],
    normal: Option<[usize; 3]>,
    uv: Option<[usize; 2]>,
}

fn invalid(path: &'static str, message: &'static str) -> super::ImportError {
    error("invalid_ply", path, message)
}

fn unsupported(path: &'static str, message: impl Into<String>) -> super::ImportError {
    error("unsupported_ply", path, message)
}

fn header(bytes: &[u8]) -> Result<(Layout, &[u8])> {
    let mut offset = 0;
    let mut lines = bytes[..bytes.len().min(MAX_HEADER_BYTES)].split_inclusive(|&b| b == b'\n');
    let mut next = || {
        let line = lines
            .next()
            .and_then(|line| line.strip_suffix(b"\n"))
            .ok_or_else(|| {
                if bytes.len() >= MAX_HEADER_BYTES {
                    error(
                        "import_limit",
                        "ply.header",
                        "PLY header must fit within 16 KiB",
                    )
                } else {
                    invalid("ply.header", "incomplete PLY header")
                }
            })?;
        offset += line.len() + 1;
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        std::str::from_utf8(line).map_err(|_| invalid("ply.header", "expected a text PLY header"))
    };
    if next()? != "ply" {
        return Err(invalid("ply.header", "expected the PLY magic line"));
    }
    let format = next()?.split_ascii_whitespace().collect::<Vec<_>>();
    let encoding = match format.as_slice() {
        ["format", "binary_little_endian", "1.0"] => Encoding::BinaryLe,
        ["format", "binary_big_endian", "1.0"] => Encoding::BinaryBe,
        ["format", "ascii", "1.0"] => Encoding::Ascii,
        ["format", ..] => {
            return Err(unsupported(
                "ply.header",
                "expected binary_little_endian, binary_big_endian or ascii PLY 1.0",
            ))
        }
        _ => return Err(invalid("ply.header", "missing PLY encoding declaration")),
    };
    let mut verts = None;
    let mut faces = None;
    let mut fields = [None; 8];
    let mut width = 0;
    let mut face_indices = false;
    loop {
        let line = next()?;
        let words: Vec<_> = line.split_ascii_whitespace().collect();
        match words.as_slice() {
            ["comment", ..] => {
                if words.get(1).is_some_and(|tag| {
                    [
                        "TextureFile",
                        "texture_file",
                        "MaterialFile",
                        "material",
                        "texture",
                        "mtllib",
                    ]
                    .iter()
                    .any(|known| tag.eq_ignore_ascii_case(known))
                }) {
                    return Err(unsupported(
                        "ply.header",
                        "external textures and material extensions are unsupported",
                    ));
                }
            }
            ["element", "vertex", n] if verts.is_none() && faces.is_none() => {
                verts = Some(
                    n.parse()
                        .map_err(|_| invalid("ply.header.vertex", "invalid vertex count"))?,
                );
            }
            ["element", "face", n] if verts.is_some() && faces.is_none() => {
                faces = Some(
                    n.parse()
                        .map_err(|_| invalid("ply.header.face", "invalid face count"))?,
                );
            }
            ["element", "vertex" | "face", _] => {
                return Err(invalid(
                    "ply.header",
                    "expected one vertex element followed by one face element",
                ))
            }
            ["element", name, _] => {
                return Err(unsupported(
                    "ply.header",
                    format!("unsupported PLY element: {name}"),
                ))
            }
            ["property", kind, field] if verts.is_some() && faces.is_none() => {
                let slot = match *field {
                    "x" => 0,
                    "y" => 1,
                    "z" => 2,
                    "nx" => 3,
                    "ny" => 4,
                    "nz" => 5,
                    "s" => 6,
                    "t" => 7,
                    _ => {
                        return Err(unsupported(
                            "ply.header.vertex",
                            format!("unsupported vertex property: {field}"),
                        ))
                    }
                };
                if !matches!(*kind, "float" | "float32") {
                    return Err(unsupported(
                        "ply.header.vertex",
                        "XYZ, normals and s/t must use 32-bit float properties",
                    ));
                }
                if fields[slot].replace(width).is_some() {
                    return Err(invalid("ply.header.vertex", "repeated vertex property"));
                }
                width += 1;
            }
            ["property", "list", "uchar" | "uint8", "int" | "uint" | "int32" | "uint32", "vertex_indices" | "vertex_index"]
                if faces.is_some() =>
            {
                if face_indices {
                    return Err(invalid("ply.header.face", "repeated face index list"));
                }
                face_indices = true;
            }
            ["property", ..] => {
                return Err(unsupported(
                    "ply.header",
                    "unsupported vertex or face property layout",
                ))
            }
            ["end_header"] => break,
            [] => continue,
            [name, ..] => {
                return Err(unsupported(
                    "ply.header",
                    format!("unsupported PLY header directive: {name}"),
                ))
            }
        }
    }
    let Some(verts) = verts else {
        return Err(invalid("ply.header.vertex", "missing vertex element"));
    };
    let Some(faces) = faces else {
        return Err(unsupported(
            "ply.header.face",
            "point clouds are not editable triangle geometry",
        ));
    };
    if faces == 0 {
        return Err(unsupported(
            "ply.header.face",
            "PLY requires at least one triangle",
        ));
    }
    if verts < 3 || !face_indices {
        return Err(invalid(
            "ply.header",
            "PLY requires XYZ vertices and a face index list",
        ));
    }
    let [Some(x), Some(y), Some(z), nx, ny, nz, s, t] = fields else {
        return Err(invalid(
            "ply.header.vertex",
            "expected x, y and z properties",
        ));
    };
    let normal = match (nx, ny, nz) {
        (None, None, None) => None,
        (Some(x), Some(y), Some(z)) => Some([x, y, z]),
        _ => {
            return Err(invalid(
                "ply.header.vertex",
                "expected nx, ny and nz together",
            ))
        }
    };
    let uv = match (s, t) {
        (None, None) => None,
        (Some(s), Some(t)) => Some([s, t]),
        _ => return Err(invalid("ply.header.vertex", "expected s and t together")),
    };
    Ok((
        Layout {
            encoding,
            verts,
            faces,
            width,
            xyz: [x, y, z],
            normal,
            uv,
        },
        &bytes[offset..],
    ))
}

struct Mesh {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    uv: Vec<Vec2>,
    indices: Vec<u32>,
}

impl Mesh {
    fn new(l: &Layout) -> Self {
        Self {
            positions: Vec::with_capacity(l.verts),
            normals: Vec::with_capacity(if l.normal.is_some() { l.verts } else { 0 }),
            uv: Vec::with_capacity(if l.uv.is_some() { l.verts } else { 0 }),
            indices: Vec::with_capacity(l.faces * 3),
        }
    }

    fn vertex(&mut self, l: &Layout, values: [f32; 8]) -> Result<()> {
        if !values.iter().all(|v| v.is_finite()) {
            return Err(invalid("ply.vertex", "nonfinite vertex attribute"));
        }
        self.positions
            .push(Vec3::from_array(l.xyz.map(|i| values[i])));
        if let Some(ids) = l.normal {
            let n = Vec3::from_array(ids.map(|i| values[i]));
            if !n.is_normalized() {
                return Err(invalid(
                    "ply.vertex.normal",
                    "authored vertex normals must be finite unit vectors",
                ));
            }
            self.normals.push(n);
        }
        if let Some([s, t]) = l.uv {
            self.uv.push(Vec2::new(values[s], flip_v(values[t])));
        }
        Ok(())
    }

    fn triangle(&mut self, face: [u32; 3]) -> Result<()> {
        if face.iter().any(|&i| i as usize >= self.positions.len()) {
            return Err(invalid(
                "ply.face",
                "triangle index outside the vertex table",
            ));
        }
        self.indices.extend(face);
        Ok(())
    }
}

// Each caller supplies a fixed four-byte word order, so both versions
// share the exact same layout/validation without converting the input buffer.
fn binary(l: &Layout, body: &[u8], read_word: impl Fn([u8; 4]) -> u32) -> Result<Mesh> {
    let (vertices, faces) = body
        .split_at_checked(l.verts * l.width * 4)
        .ok_or_else(|| invalid("ply.vertex", "truncated binary vertex table"))?;
    if faces.len() < l.faces {
        return Err(invalid("ply.face", "truncated binary face table"));
    }
    let mut mesh = Mesh::new(l);
    for row in vertices.chunks_exact(l.width * 4) {
        let mut v = [0.; 8];
        for (slot, bytes) in v.iter_mut().zip(row.as_chunks::<4>().0) {
            *slot = f32::from_bits(read_word(*bytes));
        }
        mesh.vertex(l, v)?;
    }
    let mut remaining = faces;
    for _ in 0..l.faces {
        let (&count, rest) = remaining
            .split_first()
            .ok_or_else(|| invalid("ply.face", "truncated face count"))?;
        if count != 3 {
            return Err(unsupported(
                "ply.face",
                "only triangle PLY faces are supported",
            ));
        }
        let (row, rest) = rest
            .split_first_chunk::<12>()
            .ok_or_else(|| invalid("ply.face", "truncated binary face indices"))?;
        let ids = row.as_chunks::<4>().0;
        mesh.triangle([read_word(ids[0]), read_word(ids[1]), read_word(ids[2])])?;
        remaining = rest;
    }
    if !remaining.is_empty() {
        return Err(invalid("ply.body", "unexpected bytes after the last face"));
    }
    Ok(mesh)
}

fn ascii(l: &Layout, body: &[u8]) -> Result<Mesh> {
    // Each value has at least one ASCII digit and a separator between columns.
    // Check the minimum file size before allocating from the declared counts.
    let minimum = l.verts * (2 * l.width) + l.faces * 8 - 1;
    if body.len() < minimum {
        return Err(invalid("ply.body", "truncated ASCII tables"));
    }
    let source =
        std::str::from_utf8(body).map_err(|_| invalid("ply.body", "expected text PLY table"))?;
    let mut lines = source.lines();
    let mut next = || {
        let line = lines
            .next()
            .ok_or_else(|| invalid("ply.body", "missing ASCII row"))?;
        if line.len() > MAX_ASCII_ROW {
            return Err(invalid("ply.body", "ASCII row exceeds 512 bytes"));
        }
        Ok(line.split_ascii_whitespace())
    };
    let mut mesh = Mesh::new(l);
    for _ in 0..l.verts {
        let mut row = next()?;
        let mut v = [0.; 8];
        for value in &mut v[..l.width] {
            *value = row
                .next()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| invalid("ply.vertex", "invalid or missing ASCII vertex value"))?;
        }
        if row.next().is_some() {
            return Err(invalid("ply.vertex", "extra ASCII vertex value"));
        }
        mesh.vertex(l, v)?;
    }
    for _ in 0..l.faces {
        let mut row = next()?;
        let count = row
            .next()
            .and_then(|s| s.parse::<u8>().ok())
            .ok_or_else(|| invalid("ply.face", "invalid ASCII face count"))?;
        if count != 3 {
            return Err(unsupported(
                "ply.face",
                "only triangle PLY faces are supported",
            ));
        }
        let mut ids = [0; 3];
        for i in &mut ids {
            *i = row
                .next()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| invalid("ply.face", "invalid or missing ASCII index"))?;
        }
        if row.next().is_some() {
            return Err(invalid("ply.face", "extra ASCII face value"));
        }
        mesh.triangle(ids)?;
    }
    if lines.any(|line| !line.trim_ascii().is_empty()) {
        return Err(invalid("ply.body", "unexpected data after the last face"));
    }
    Ok(mesh)
}

pub(super) fn read(bytes: &[u8], build: &mut Build) -> Result<()> {
    let (l, body) = header(bytes)?;
    build.room(l.verts, l.faces, "ply.header")?;
    let Mesh {
        mut positions,
        normals,
        uv,
        indices,
    } = match l.encoding {
        Encoding::BinaryLe => binary(&l, body, u32::from_le_bytes)?,
        Encoding::BinaryBe => binary(&l, body, u32::from_be_bytes)?,
        Encoding::Ascii => ascii(&l, body)?,
    };
    let (lo, hi) = positions
        .iter()
        .fold((positions[0], positions[0]), |(lo, hi), &p| {
            (lo.min(p), hi.max(p))
        });
    let range = || {
        unsupported(
            "ply.vertex",
            "coordinates cannot fit into one editable object without changing float32 positions",
        )
    };
    let origin = local_origin(lo, hi).ok_or_else(range)?;
    if origin != Vec3::ZERO {
        for v in &mut positions {
            *v = exact_local(origin, *v).ok_or_else(range)?;
        }
    }
    build.warning("PLY has no scene materials; the imported mesh uses the default material.");
    if normals.is_empty() {
        build.warning("PLY has no authored normals; preview uses derived normals without saving them as source data.");
    }
    let material = Material {
        base_color: Vec3::splat(0.8),
        roughness: 0.8,
        metallic: 0.,
    };
    build.mesh("ply", origin, material, positions, indices, (normals, uv))
}

/// Separate 27-byte mixed-width profile. Do not route ordinary PLY through
/// this header or reinterpret an unflagged byte as a color.
#[derive(Clone, Copy)]
struct ColorLayout {
    vertices: usize,
    triangles: usize,
    p: [usize; 3],
    n: [usize; 3],
    rgb: [usize; 3],
}

fn color_header(bytes: &[u8]) -> Result<(ColorLayout, &[u8])> {
    use crate::ply::{COLOR_DECLARATION, MAX_COLOR_TRIANGLES, MAX_COLOR_VERTICES, ROW_BYTES};
    let mut offset = 0;
    let mut lines =
        bytes[..bytes.len().min(MAX_HEADER_BYTES)].split_inclusive(|&byte| byte == b'\n');
    let mut next = || {
        let row = lines
            .next()
            .and_then(|row| row.strip_suffix(b"\n"))
            .ok_or_else(|| {
                if bytes.len() >= MAX_HEADER_BYTES {
                    error(
                        "import_limit",
                        "ply.header",
                        "PLY header must fit within 16 KiB",
                    )
                } else {
                    invalid("ply.header", "incomplete PLY header")
                }
            })?;
        offset += row.len() + 1;
        std::str::from_utf8(row.strip_suffix(b"\r").unwrap_or(row))
            .map_err(|_| invalid("ply.header", "expected a text PLY header"))
    };
    if next()? != "ply" {
        return Err(invalid("ply.header", "expected the PLY magic line"));
    }
    if !next()?
        .split_ascii_whitespace()
        .eq(["format", "binary_little_endian", "1.0"])
    {
        return Err(unsupported(
            "ply.header",
            "sRGB8 color requires binary_little_endian PLY 1.0",
        ));
    }
    let mut vertices = None;
    let mut triangles = None;
    let mut fields = [None; 9];
    let mut width = 0;
    let mut indices = false;
    let mut declared_color = false;
    loop {
        let row = next()?;
        let words: Vec<_> = row.split_ascii_whitespace().collect();
        match words.as_slice() {
            ["comment", tag, ..]
                if ["color_space", "colorspace"]
                    .iter()
                    .any(|key| tag.eq_ignore_ascii_case(key)) =>
            {
                if declared_color || words.as_slice() != ["comment", *tag, COLOR_DECLARATION] {
                    return Err(unsupported(
                        "ply.header",
                        "expected at most one explicit sRGB8 convention",
                    ));
                }
                declared_color = true;
            }
            ["comment", tag, ..]
                if [
                    "TextureFile",
                    "texture_file",
                    "MaterialFile",
                    "material",
                    "texture",
                    "mtllib",
                ]
                .iter()
                .any(|key| tag.eq_ignore_ascii_case(key)) =>
            {
                return Err(unsupported(
                    "ply.header",
                    "external textures and material extensions are unsupported",
                ));
            }
            ["comment", ..] | [] => {}
            ["element", "vertex", count] if vertices.is_none() && triangles.is_none() => {
                let v: usize = count
                    .parse()
                    .map_err(|_| invalid("ply.header.vertex", "invalid vertex count"))?;
                if v > MAX_COLOR_VERTICES {
                    return Err(error(
                        "import_limit",
                        "ply.header.vertex",
                        "at most 32768 sRGB8 vertices",
                    ));
                }
                vertices = Some(v);
            }
            ["element", "face", count] if vertices.is_some() && triangles.is_none() => {
                let f: usize = count
                    .parse()
                    .map_err(|_| invalid("ply.header.face", "invalid face count"))?;
                if f > MAX_COLOR_TRIANGLES {
                    return Err(error(
                        "import_limit",
                        "ply.header.face",
                        "at most 32768 sRGB8 triangles",
                    ));
                }
                triangles = Some(f);
            }
            ["element", "vertex" | "face", _] => {
                return Err(invalid(
                    "ply.header",
                    "expected one vertex element followed by one face element",
                ));
            }
            ["property", kind, name] if vertices.is_some() && triangles.is_none() => {
                let slot = match *name {
                    "x" => 0,
                    "y" => 1,
                    "z" => 2,
                    "nx" => 3,
                    "ny" => 4,
                    "nz" => 5,
                    "red" => 6,
                    "green" => 7,
                    "blue" => 8,
                    _ => {
                        return Err(unsupported(
                            "ply.header.vertex",
                            format!("unsupported vertex property: {name}"),
                        ))
                    }
                };
                if slot < 6 && !matches!(*kind, "float" | "float32")
                    || slot >= 6 && *kind != "uchar"
                {
                    return Err(unsupported(
                        "ply.header.vertex",
                        "XYZ and normals require float32 and red/green/blue require uchar",
                    ));
                }
                if fields[slot].replace(width).is_some() {
                    return Err(invalid("ply.header.vertex", "repeated vertex property"));
                }
                width += if slot < 6 { 4 } else { 1 };
            }
            ["property", "list", "uchar" | "uint8", "int" | "uint" | "int32" | "uint32", "vertex_indices" | "vertex_index"]
                if triangles.is_some() =>
            {
                if indices {
                    return Err(invalid("ply.header.face", "repeated face index list"));
                }
                indices = true;
            }
            ["end_header"] => break,
            _ => {
                return Err(unsupported(
                    "ply.header",
                    "unsupported sRGB8 vertex/face layout",
                ))
            }
        }
    }
    let [Some(x), Some(y), Some(z), Some(nx), Some(ny), Some(nz), Some(r), Some(g), Some(b)] =
        fields
    else {
        return Err(invalid(
            "ply.header.vertex",
            "expected XYZ, nx/ny/nz and red/green/blue",
        ));
    };
    let vertices = vertices
        .filter(|&v| v >= 3)
        .ok_or_else(|| invalid("ply.header.vertex", "expected at least three vertices"))?;
    let triangles = triangles
        .filter(|&f| f > 0 && indices)
        .ok_or_else(|| invalid("ply.header.face", "expected at least one indexed triangle"))?;
    debug_assert_eq!(width, ROW_BYTES);
    Ok((
        ColorLayout {
            vertices,
            triangles,
            p: [x, y, z],
            n: [nx, ny, nz],
            rgb: [r, g, b],
        },
        &bytes[offset..],
    ))
}

fn color_words(row: &[u8], offsets: [usize; 3]) -> Vec3 {
    Vec3::from_array(offsets.map(|i| f32::from_le_bytes(row[i..i + 4].try_into().unwrap())))
}

pub(super) fn read_vertex_rgb(bytes: &[u8], build: &mut Build) -> Result<()> {
    use crate::ply::{
        color_local, color_material, color_origin, decode_color, FACE_BYTES, ROW_BYTES,
    };
    let (layout, body) = color_header(bytes)?;
    build.room(layout.vertices, layout.triangles, "ply.header")?;
    // Three 16-character Base64 f32 triples per vertex, plus 8 Base64
    // characters for the three canonical u16 indices of each triangle.
    // The full framed JSON remains checked before any publication.
    if layout.vertices * 48 + layout.triangles * 8 >= crate::scene::MAX_SCENE_BYTES {
        return Err(error(
            "budget_exceeded",
            "$",
            "compact PLY fields exceed the native project size",
        ));
    }
    let vertex_bytes = layout.vertices * ROW_BYTES;
    let expected = vertex_bytes + layout.triangles * FACE_BYTES;
    if body.len() != expected {
        return Err(invalid(
            "ply.body",
            "expected complete binary tables and no trailing data",
        ));
    }
    let (vertex_data, face_data) = body.split_at(vertex_bytes);
    let (vertices, vertex_tail) = vertex_data.as_chunks::<ROW_BYTES>();
    let (faces, face_tail) = face_data.as_chunks::<FACE_BYTES>();
    if !vertex_tail.is_empty() || !face_tail.is_empty() {
        return Err(invalid(
            "ply.body",
            "expected complete binary tables and no trailing data",
        ));
    }
    let vertices = vertices.iter();
    // Geometry and placement preflight use only the bounded input slice.
    if vertices
        .clone()
        .any(|r| !color_words(r, layout.p).is_finite())
    {
        return Err(invalid("ply.vertex", "nonfinite vertex position"));
    }
    let origin = color_origin(vertices.clone().map(|r| color_words(r, layout.p)))
        .ok_or_else(|| unsupported("ply.vertex", "coordinates cannot fit into one editable object without changing float32 positions"))?;
    if vertices
        .clone()
        .any(|r| !color_words(r, layout.n).is_normalized())
    {
        return Err(invalid(
            "ply.vertex.normal",
            "authored vertex normals must be finite unit vectors",
        ));
    }
    let triangle = |row: &[u8]| {
        let i = row[1..].as_chunks::<4>().0;
        [
            u32::from_le_bytes(i[0]),
            u32::from_le_bytes(i[1]),
            u32::from_le_bytes(i[2]),
        ]
    };
    for row in faces {
        if row[0] != 3 {
            return Err(unsupported(
                "ply.face",
                "only triangle PLY faces are supported",
            ));
        }
        if triangle(row).iter().any(|&i| i as usize >= layout.vertices) {
            return Err(invalid(
                "ply.face",
                "triangle index outside the vertex table",
            ));
        }
    }
    let mut positions = Vec::with_capacity(layout.vertices);
    let mut normals = Vec::with_capacity(layout.vertices);
    let mut rgb = Vec::with_capacity(layout.vertices);
    let mut indices = Vec::with_capacity(layout.triangles * 3);
    for row in vertices {
        positions.push(
            color_local(origin, color_words(row, layout.p)).expect("preflight exact placement"),
        );
        normals.push(color_words(row, layout.n));
        rgb.push(decode_color(layout.rgb.map(|i| row[i])));
    }
    for row in faces {
        indices.extend(triangle(row));
    }
    build.mesh(
        "ply-rgb",
        origin,
        color_material(),
        positions,
        indices,
        (normals, Vec::new()),
    )?;
    let geometry = &mut build.objects.last_mut().expect("direct new mesh").geometry;
    let crate::scene::Geometry::Mesh {
        positions,
        indices,
        normals,
        ..
    } = geometry
    else {
        unreachable!("direct build mesh")
    };
    *geometry = crate::scene::Geometry::MeshCompactRgb {
        positions: std::mem::take(positions),
        indices: std::mem::take(indices),
        normals: std::mem::take(normals),
        rgb: std::sync::Arc::new(rgb),
    };
    Ok(())
}
