//! Read self-contained geometry, literal Preview Surface materials and vertex displayColor.
//! No generic USD tree, external resources, transforms, or composition.
use super::{error, too_large, Build, ImportError, Result, MAX_TRIANGLES, MAX_VERTICES};
use crate::{
    ply::{exact_local, flip_v, local_origin},
    scene::{packed_rgb, Geometry, Material},
};
use glam::{Vec2, Vec3};
use std::{collections::HashMap, mem, sync::Arc};

// The writer's longest f32 decimal is shorter than 50 ASCII bytes. Bound
// every scalar/name independently of the already bounded input byte count.
const MAX_TOKEN_BYTES: usize = 192;
const HEADER: &str = "usda.header";
const STAGE: &str = "usda.stage";
const ROOT: &str = "usda.root";
const MESH: &str = "usda.mesh";
const POINTS: &str = "usda.mesh.points";
const NORMALS: &str = "usda.mesh.normals";
const UV: &str = "usda.mesh.primvars:st";
const UV_INDICES: &str = "usda.mesh.primvars:st:indices";
const DISPLAY_COLOR: &str = "primvars:displayColor";
const RGB: &str = "usda.mesh.primvars:displayColor";
const COUNTS: &str = "usda.mesh.faceVertexCounts";
const INDICES: &str = "usda.mesh.faceVertexIndices";
const LOOKS: &str = "usda.root.Looks";
const MATERIAL: &str = "usda.root.Looks.material";
const SHADER: &str = "usda.root.Looks.shader";
const BINDING: &str = "usda.mesh.material:binding";
const LOOKS_PATH: &str = "/RozzModeling/Looks/";
const MAX_PREVIEW_MATERIALS: usize = 64;
const DEFAULT_MATERIAL: Material = Material {
    base_color: Vec3::splat(0.8),
    roughness: 0.8,
    metallic: 0.,
};

fn invalid(path: &str, message: &'static str) -> ImportError {
    error("invalid_usda", path, message)
}

fn unsupported(path: &str, message: &'static str) -> ImportError {
    error("unsupported_usda", path, message)
}

fn token_limit(path: &str) -> ImportError {
    error("import_limit", path, "USDA token exceeds 192 bytes")
}

fn atom_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b':' | b'.' | b'-' | b'+')
}

enum Token<'a> {
    Atom(&'a str),
    Quoted(&'a str),
    Punct(u8),
    End,
}

// Store only the unconsumed slice. No copied source, token Vec or recursion.
struct Cursor<'a> {
    rest: &'a str,
}

#[derive(Clone, Copy)]
enum Rows {
    Budget(usize),
    Parallel(usize),
}

impl Rows {
    fn limit(self) -> usize {
        match self {
            Self::Budget(n) | Self::Parallel(n) => n,
        }
    }

    fn overflow(self, path: &str) -> ImportError {
        match self {
            Self::Budget(_) => too_large(path),
            Self::Parallel(_) => invalid(path, "array has too many elements"),
        }
    }
}

impl<'a> Cursor<'a> {
    fn skip_whitespace(&mut self) {
        self.rest = self.rest.trim_start_matches([' ', '\t', '\r', '\n']);
    }

    fn token(&mut self, path: &str) -> Result<Token<'a>> {
        self.skip_whitespace();
        let Some(&first) = self.rest.as_bytes().first() else {
            return Ok(Token::End);
        };
        match first {
            b'[' | b']' | b'(' | b')' | b'{' | b'}' | b',' | b'=' => {
                self.rest = &self.rest[1..];
                Ok(Token::Punct(first))
            }
            b'"' => {
                let content = &self.rest[1..];
                for (i, byte) in content.bytes().take(MAX_TOKEN_BYTES + 1).enumerate() {
                    if byte == b'"' {
                        self.rest = &content[i + 1..];
                        return Ok(Token::Quoted(&content[..i]));
                    }
                    if i == MAX_TOKEN_BYTES {
                        return Err(token_limit(path));
                    }
                    if byte == b'\\' {
                        return Err(unsupported(path, "escaped USDA strings are not supported"));
                    }
                    if !byte.is_ascii_graphic() && byte != b' ' {
                        return Err(invalid(path, "expected a single-line ASCII string"));
                    }
                }
                Err(invalid(path, "unterminated USDA string"))
            }
            b'@' | b'<' => Err(unsupported(path, "asset and prim paths are not supported")),
            byte if atom_byte(byte) => {
                let end = self
                    .rest
                    .bytes()
                    .take(MAX_TOKEN_BYTES + 1)
                    .take_while(|&b| atom_byte(b))
                    .count();
                if end > MAX_TOKEN_BYTES {
                    return Err(token_limit(path));
                }
                let (word, rest) = self.rest.split_at(end);
                self.rest = rest;
                Ok(Token::Atom(word))
            }
            _ => Err(invalid(path, "unexpected character in USDA text")),
        }
    }

    fn eat(&mut self, mark: u8) -> bool {
        self.skip_whitespace();
        if self.rest.as_bytes().first() == Some(&mark) {
            self.rest = &self.rest[1..];
            true
        } else {
            false
        }
    }

    fn punctuation(&mut self, mark: u8, path: &str) -> Result<()> {
        if self.eat(mark) {
            Ok(())
        } else {
            Err(invalid(path, "missing or unexpected USDA punctuation"))
        }
    }

    fn atom(&mut self, path: &str) -> Result<&'a str> {
        if let Token::Atom(word) = self.token(path)? {
            Ok(word)
        } else {
            Err(invalid(path, "expected a USDA word or scalar"))
        }
    }

    fn word(&mut self, expected: &str, path: &str) -> Result<()> {
        if self.atom(path)? == expected {
            Ok(())
        } else {
            Err(error(
                "unsupported_usda",
                path,
                format!("expected `{expected}` in the canonical USDA profile"),
            ))
        }
    }

    fn quoted(&mut self, path: &str) -> Result<&'a str> {
        if let Token::Quoted(value) = self.token(path)? {
            Ok(value)
        } else {
            Err(invalid(path, "expected a quoted USDA value"))
        }
    }

    fn identifier(&mut self, path: &str) -> Result<&'a str> {
        let value = self.quoted(path)?;
        let mut bytes = value.bytes();
        if value.len() > 63
            || !bytes
                .next()
                .is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
            || !bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            return Err(unsupported(
                path,
                "expected a short plain ASCII USD identifier",
            ));
        }
        Ok(value)
    }

    fn path(&mut self, context: &str) -> Result<&'a str> {
        // Only these two explicitly selected in-layer path fields are read.
        // Never resolve an asset, URL, layer, or arbitrary USD composition.
        self.skip_whitespace();
        let Some(rest) = self.rest.strip_prefix('<') else {
            return Err(unsupported(context, "expected one local USD path"));
        };
        let Some(end) = rest
            .bytes()
            .take(MAX_TOKEN_BYTES + 1)
            .position(|b| b == b'>')
        else {
            return Err(if rest.len() > MAX_TOKEN_BYTES {
                token_limit(context)
            } else {
                invalid(context, "unterminated USD path")
            });
        };
        let path = &rest[..end];
        if !path.starts_with('/')
            || !path
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'/' | b'.' | b':'))
        {
            return Err(unsupported(context, "expected an absolute local USD path"));
        }
        self.rest = &rest[end + 1..];
        Ok(path)
    }

    fn binding(&mut self, name: &str, path: &str) -> Result<()> {
        self.word(name, path)?;
        self.punctuation(b'=', path)
    }

    fn literal(&mut self, name: &str, expected: &str, path: &str) -> Result<()> {
        self.binding(name, path)?;
        if self.quoted(path)? == expected {
            Ok(())
        } else {
            Err(error(
                "unsupported_usda",
                path,
                format!("expected `{name} = \"{expected}\"` in the canonical USDA profile"),
            ))
        }
    }

    fn attribute(&mut self, ty: &str, name: &str, path: &str) -> Result<()> {
        self.word(ty, path)?;
        self.array_binding(name, path)
    }

    fn array_binding(&mut self, name: &str, path: &str) -> Result<()> {
        self.punctuation(b'[', path)?;
        self.punctuation(b']', path)?;
        self.binding(name, path)
    }

    fn has_array(&self, ty: &str, name: &str) -> bool {
        let mut probe = Self { rest: self.rest };
        probe.atom(MESH).is_ok_and(|word| word == ty)
            && probe.eat(b'[')
            && probe.eat(b']')
            && probe.atom(MESH).is_ok_and(|word| word == name)
    }

    fn prim_body(&mut self, path: &str) -> Result<()> {
        if self.eat(b'(') {
            return Err(unsupported(path, "USDA prim metadata is not supported"));
        }
        self.punctuation(b'{', path)
    }

    fn close_profile(&mut self, mark: u8, path: &str) -> Result<()> {
        match self.token(path)? {
            Token::Punct(byte) if byte == mark => Ok(()),
            Token::Atom(_) => Err(unsupported(
                path,
                "additional USDA fields are not supported",
            )),
            _ => Err(invalid(
                path,
                "missing or unexpected USDA closing delimiter",
            )),
        }
    }

    fn interpolation(&mut self, path: &str) -> Result<()> {
        self.punctuation(b'(', path)?;
        self.literal("interpolation", "vertex", path)?;
        self.close_profile(b')', path)
    }

    fn face_varying_array(&mut self, path: &str) -> Result<Option<&'a str>> {
        // USD attaches interpolation metadata after the array. Probe
        // the bounded source without allocating or parsing every row twice.
        // On the vertex path, keep the old parser and its error precedence.
        let Some(end) = self.rest.find(']') else {
            return Ok(None);
        };
        let mut tail = Self {
            rest: &self.rest[end + 1..],
        };
        if !tail.eat(b'(')
            || tail.binding("interpolation", path).is_err()
            || !matches!(tail.quoted(path), Ok("faceVarying"))
        {
            return Ok(None);
        }
        tail.close_profile(b')', path)?;
        let array = &self.rest[..end + 1];
        self.rest = tail.rest;
        Ok(Some(array))
    }

    fn face_varying_indices(&mut self, max_corners: usize) -> Result<Option<&'a str>> {
        // Only this immediately following indexed face-varying attribute is
        // new. Leave the old cursor untouched when faceVertexCounts follows.
        let mut step = Self { rest: self.rest };
        if !matches!(step.atom(UV_INDICES), Ok("int"))
            || !step.eat(b'[')
            || !step.eat(b']')
            || !matches!(step.atom(UV_INDICES), Ok("primvars:st:indices"))
        {
            return Ok(None);
        }
        step.punctuation(b'=', UV_INDICES)?;
        let start = step.rest;
        step.rows(UV_INDICES, Rows::Budget(max_corners), |p| {
            p.atom(UV_INDICES).map(|_| ())
        })?;
        let rows = &start[..start.len() - step.rest.len()];
        self.rest = step.rest;
        Ok(Some(rows))
    }

    fn float(&mut self, path: &str) -> Result<f32> {
        self.atom(path)?
            .parse::<f32>()
            .ok()
            .filter(|value| value.is_finite())
            .ok_or_else(|| invalid(path, "expected a finite float32 component"))
    }

    fn tuple<const N: usize>(&mut self, path: &str) -> Result<[f32; N]> {
        self.punctuation(b'(', path)?;
        let mut values = [0.; N];
        for (i, component) in values.iter_mut().enumerate() {
            if i != 0 {
                self.punctuation(b',', path)?;
            }
            *component = self.float(path)?;
        }
        self.punctuation(b')', path)?;
        Ok(values)
    }

    fn integer(&mut self, path: &str) -> Result<u32> {
        self.atom(path)?
            .parse()
            .map_err(|_| invalid(path, "expected a nonnegative integer"))
    }

    fn rows(
        &mut self,
        path: &str,
        count: Rows,
        mut row: impl FnMut(&mut Self) -> Result<()>,
    ) -> Result<usize> {
        self.punctuation(b'[', path)?;
        if self.eat(b']') {
            return Ok(0);
        }
        let mut len = 0;
        loop {
            if self.rest.is_empty() || self.rest.starts_with(']') {
                return Err(invalid(path, "missing USDA array item"));
            }
            if len == count.limit() {
                return Err(count.overflow(path));
            }
            row(self)?;
            len += 1;
            if self.eat(b']') {
                return Ok(len);
            }
            self.punctuation(b',', path)?;
            self.skip_whitespace();
        }
    }

    fn collect<T>(
        &mut self,
        path: &str,
        count: Rows,
        mut row: impl FnMut(&mut Self) -> Result<T>,
    ) -> Result<Vec<T>> {
        let mut out = Vec::new();
        let len = self.rows(path, count, |cursor| {
            let item = row(cursor)?;
            if out.len() == out.capacity() {
                // No reservation from an authored count, and even geometric
                // growth is capped at the remaining budget/exact cardinality.
                let next = (out.capacity().max(4) * 2).min(count.limit());
                out.try_reserve_exact(next - out.len())
                    .map_err(|_| too_large(path))?;
            }
            out.push(item);
            Ok(())
        })?;
        if matches!(count, Rows::Parallel(expected) if len != expected) {
            return Err(invalid(path, "array has too few elements"));
        }
        Ok(out)
    }
}

fn body(bytes: &[u8]) -> Result<&str> {
    let Some(end) = bytes
        .iter()
        .take(MAX_TOKEN_BYTES + 1)
        .position(|&b| b == b'\n')
    else {
        return Err(if bytes.len() > MAX_TOKEN_BYTES {
            token_limit(HEADER)
        } else {
            invalid(HEADER, "expected a complete `#usda 1.0` magic line")
        });
    };
    let line = &bytes[..end];
    let header = line.strip_suffix(b"\r").unwrap_or(line);
    if header != b"#usda 1.0" {
        return Err(if header.starts_with(b"#usda ") {
            unsupported(HEADER, "only the `#usda 1.0` magic line is supported")
        } else {
            invalid(HEADER, "expected `#usda 1.0` at the start of the input")
        });
    }
    std::str::from_utf8(&bytes[end + 1..]).map_err(|_| invalid(HEADER, "expected text USDA"))
}

fn origin_for(points: &[Vec3]) -> Option<Vec3> {
    let (mut lo, mut hi) = (points[0], points[0]);
    let mut zero_axes = [0.; 3];
    for &point in points {
        lo = lo.min(point);
        hi = hi.max(point);
        for (zero, value) in zero_axes.iter_mut().zip(point.to_array()) {
            if value.to_bits() == (-0.0_f32).to_bits() {
                *zero = -0.;
            }
        }
    }
    let origin = local_origin(lo, hi)?;
    // Native generation adds the placement even at zero. Use -0 on a
    // zero-origin axis containing -0 so both signs of zero survive that add.
    Some(Vec3::select(
        origin.cmpeq(Vec3::ZERO),
        Vec3::from_array(zero_axes),
        origin,
    ))
}

enum MeshUv<'a> {
    Vertex(Vec<Vec2>),
    FaceVarying(&'a str),
    IndexedFaceVarying { table: &'a str, rows: &'a str },
}

impl MeshUv<'_> {
    fn warning(&self) -> Option<&'static str> {
        match self {
            Self::Vertex(_) => None,
            Self::FaceVarying(_) => {
                Some("USDA faceVarying st was expanded into vertex UVs and seam points.")
            }
            Self::IndexedFaceVarying { .. } => {
                Some("USDA indexed faceVarying st was expanded into vertex UVs and seam points.")
            }
        }
    }
}

fn reserve_alias<T>(rows: &mut Vec<T>, limit: usize, path: &str) -> Result<()> {
    if rows.len() == rows.capacity() {
        let next = (rows.capacity().max(4) * 2).min(limit);
        rows.try_reserve_exact(next - rows.len())
            .map_err(|_| too_large(path))?;
    }
    Ok(())
}

fn split_corner_uv(
    array: &str,
    vertex_limit: usize,
    positions: &mut Vec<Vec3>,
    normals: &mut Vec<Vec3>,
    indices: &mut [u32],
) -> Result<Vec<Vec2>> {
    // All authored components are finite, so this sentinel is not a valid key.
    const UNSEEN: u64 = u64::MAX;
    let mut first = vec![UNSEEN; positions.len()];
    let mut uv = vec![Vec2::ZERO; positions.len()];
    let mut aliases = HashMap::new();
    let corners = indices.len();
    let mut indices = indices.iter_mut();
    let count = Cursor { rest: array }.rows(UV, Rows::Parallel(corners), |p| {
        let [s, t] = p.tuple::<2>(UV)?;
        let index = indices.next().expect("parallel corner count");
        let source = *index as usize;
        let key = (u64::from(s.to_bits()) << 32) | u64::from(t.to_bits());
        if first[source] == UNSEEN {
            first[source] = key;
            uv[source] = Vec2::new(s, flip_v(t));
        } else if first[source] != key {
            let alias = (*index, key);
            if let Some(&known) = aliases.get(&alias) {
                *index = known;
            } else {
                if positions.len() >= vertex_limit {
                    return Err(too_large(UV));
                }
                reserve_alias(positions, vertex_limit, UV)?;
                reserve_alias(normals, vertex_limit, UV)?;
                reserve_alias(&mut uv, vertex_limit, UV)?;
                aliases.try_reserve(1).map_err(|_| too_large(UV))?;
                let row = positions.len() as u32;
                positions.push(positions[source]);
                normals.push(normals[source]);
                uv.push(Vec2::new(s, flip_v(t)));
                aliases.insert(alias, row);
                *index = row;
            }
        }
        Ok(())
    })?;
    if count != corners {
        return Err(invalid(UV, "array has too few elements"));
    }
    if first.contains(&UNSEEN) {
        return Err(invalid(
            INDICES,
            "face-varying st requires every point to have a corner",
        ));
    }
    Ok(uv)
}

fn indexed_uv_table(table: &str) -> Result<Vec<Vec2>> {
    // All values, even unused rows, are finite float32. Keep the table in
    // authored coordinates; convert only the final referenced UVs.
    let table = Cursor { rest: table }.collect(UV, Rows::Budget(MAX_VERTICES), |p| {
        p.tuple::<2>(UV).map(Vec2::from_array)
    })?;
    if table.is_empty() {
        return Err(invalid(UV, "indexed st needs a nonempty value table"));
    }
    Ok(table)
}

fn split_indexed_corner_uv(
    table: &str,
    rows: &str,
    vertex_limit: usize,
    positions: &mut Vec<Vec3>,
    normals: &mut Vec<Vec3>,
    indices: &mut [u32],
) -> Result<Vec<Vec2>> {
    let table = indexed_uv_table(table)?;
    const UNSEEN: u32 = u32::MAX;
    let original_points = positions.len();
    let alias_limit = vertex_limit - original_points;
    let mut first = vec![UNSEEN; original_points];
    let mut copies = Vec::new();
    {
        // A face-varying index also establishes sharing topology: equal UV
        // values stored under different IDs must not merge at a point.
        let mut aliases = HashMap::new();
        let corners = indices.len();
        let mut points = indices.iter_mut();
        let count = Cursor { rest: rows }.rows(UV_INDICES, Rows::Parallel(corners), |p| {
            let row = p.integer(UV_INDICES)?;
            if row as usize >= table.len() {
                return Err(invalid(UV_INDICES, "selector outside the st value table"));
            }
            let point = points.next().expect("parallel corner count");
            let source = *point as usize;
            if first[source] == UNSEEN {
                first[source] = row;
            } else if first[source] != row {
                let key = (*point, row);
                if let Some(&known) = aliases.get(&key) {
                    *point = known;
                } else {
                    if copies.len() >= alias_limit {
                        return Err(too_large(UV));
                    }
                    reserve_alias(&mut copies, alias_limit, UV)?;
                    aliases.try_reserve(1).map_err(|_| too_large(UV))?;
                    let target = (original_points + copies.len()) as u32;
                    copies.push((source, row));
                    aliases.insert(key, target);
                    *point = target;
                }
            }
            Ok(())
        })?;
        if count != corners {
            return Err(invalid(
                UV_INDICES,
                "expected exactly one selector per face corner",
            ));
        }
    }
    if first.contains(&UNSEEN) {
        return Err(invalid(
            INDICES,
            "face-varying st requires every point to have a corner",
        ));
    }

    // Only after every selector and the expanded count are known valid,
    // allocate the final payload and perform each retained V reflection.
    positions
        .try_reserve_exact(copies.len())
        .map_err(|_| too_large(UV))?;
    normals
        .try_reserve_exact(copies.len())
        .map_err(|_| too_large(UV))?;
    let mut uv = Vec::new();
    uv.try_reserve_exact(original_points + copies.len())
        .map_err(|_| too_large(UV))?;
    let value = |row: u32| {
        let st = table[row as usize];
        Vec2::new(st.x, flip_v(st.y))
    };
    uv.extend(first.into_iter().map(value));
    for (point, row) in copies {
        positions.push(positions[point]);
        normals.push(normals[point]);
        uv.push(value(row));
    }
    Ok(uv)
}

fn unit_normal(parser: &mut Cursor<'_>) -> Result<Vec3> {
    let n = Vec3::from_array(parser.tuple(NORMALS)?);
    if !n.is_normalized() {
        return Err(invalid(NORMALS, "expected a finite unit vector"));
    }
    Ok(n)
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct CornerBasis {
    normal: [u32; 3],
    st: [u32; 2],
}

impl CornerBasis {
    // All supported normal components are finite.
    const UNSEEN: Self = Self {
        normal: [u32::MAX; 3],
        st: [0; 2],
    };

    fn normal(self) -> Vec3 {
        Vec3::from_array(self.normal.map(f32::from_bits))
    }
}

enum CornerUv<'a> {
    Vertex(Vec<Vec2>),
    Literal(Cursor<'a>),
    Indexed { table: Vec<Vec2>, rows: Cursor<'a> },
}

impl<'a> CornerUv<'a> {
    fn new(input: MeshUv<'a>) -> Result<Self> {
        Ok(match input {
            MeshUv::Vertex(uv) => Self::Vertex(uv),
            MeshUv::FaceVarying(table) => {
                let mut rows = Cursor { rest: table };
                rows.punctuation(b'[', UV)?;
                Self::Literal(rows)
            }
            MeshUv::IndexedFaceVarying { table, rows } => {
                let table = indexed_uv_table(table)?;
                let mut rows = Cursor { rest: rows };
                rows.punctuation(b'[', UV_INDICES)?;
                Self::Indexed { table, rows }
            }
        })
    }

    fn key(&mut self, corner: usize) -> Result<[u32; 2]> {
        // With no UVs or vertex UVs, the point already fixes the value.
        let (rows, path) = match self {
            Self::Vertex(_) => return Ok([0; 2]),
            Self::Literal(rows) => (rows, UV),
            Self::Indexed { rows, .. } => (rows, UV_INDICES),
        };
        if corner != 0 {
            rows.punctuation(b',', path)?;
        }
        match self {
            Self::Literal(rows) => Ok(rows.tuple::<2>(UV)?.map(f32::to_bits)),
            Self::Indexed { table, rows } => {
                let row = rows.integer(UV_INDICES)?;
                if row as usize >= table.len() {
                    return Err(invalid(UV_INDICES, "selector outside the st value table"));
                }
                Ok([row, 0])
            }
            Self::Vertex(_) => unreachable!(),
        }
    }

    fn finish(self, first: &[CornerBasis], copies: &[(u32, CornerBasis)]) -> Result<Vec<Vec2>> {
        match self {
            Self::Vertex(mut uv) => {
                if !uv.is_empty() {
                    uv.try_reserve_exact(copies.len())
                        .map_err(|_| too_large(UV))?;
                    for &(point, _) in copies {
                        uv.push(uv[point as usize]);
                    }
                }
                Ok(uv)
            }
            Self::Literal(mut rows) => {
                rows.punctuation(b']', UV)?;
                expand_shading_uv(first, copies, |st| Vec2::from_array(st.map(f32::from_bits)))
            }
            Self::Indexed { table, mut rows } => {
                rows.punctuation(b']', UV_INDICES)?;
                expand_shading_uv(first, copies, |st| table[st[0] as usize])
            }
        }
    }
}

fn expand_shading_uv(
    first: &[CornerBasis],
    copies: &[(u32, CornerBasis)],
    authored: impl Fn([u32; 2]) -> Vec2,
) -> Result<Vec<Vec2>> {
    let mut uv = Vec::new();
    uv.try_reserve_exact(first.len() + copies.len())
        .map_err(|_| too_large(UV))?;
    uv.extend(
        first
            .iter()
            .copied()
            .chain(copies.iter().map(|(_, key)| *key))
            .map(|key| {
                let st = authored(key.st);
                Vec2::new(st.x, flip_v(st.y))
            }),
    );
    Ok(uv)
}

struct VertexRgb {
    rows: Vec<Vec3>,
    limit: usize,
}

fn rgb_budget() -> ImportError {
    error(
        "vertex_color_budget",
        RGB,
        "scene exceeds 32768 authored RGB rows",
    )
}

fn rgb_scope(message: &'static str) -> ImportError {
    error("unsupported_vertex_color", RGB, message)
}

fn vertex_rgb(
    cursor: &mut Cursor<'_>,
    points: usize,
    limit: usize,
    bound: bool,
) -> Result<Option<VertexRgb>> {
    if !cursor.has_array("color3f", DISPLAY_COLOR) {
        return Ok(None);
    }
    if bound {
        return Err(rgb_scope(
            "displayColor cannot accompany a same-mesh material binding",
        ));
    }
    if points > limit {
        return Err(rgb_budget());
    }
    cursor.attribute("color3f", DISPLAY_COLOR, RGB)?;
    let rows = cursor.collect(RGB, Rows::Parallel(points), |p| {
        let value = Vec3::from_array(p.tuple(RGB)?);
        if !packed_rgb::valid(value) {
            return Err(error(
                "invalid_vertex_color",
                RGB,
                "expected finite linear RGB in [0,1]",
            ));
        }
        Ok(value)
    })?;
    cursor.interpolation(RGB)?;
    if cursor.has_array("int", "primvars:displayColor:indices")
        || cursor.has_array("float", "primvars:displayOpacity")
    {
        return Err(rgb_scope(
            "displayColor does not support indices or displayOpacity",
        ));
    }
    Ok(Some(VertexRgb { rows, limit }))
}

fn split_corner_shading(
    normal_array: &str,
    uv: MeshUv<'_>,
    vertex_limit: usize,
    positions: &mut Vec<Vec3>,
    indices: &mut [u32],
    rgb: &mut Option<VertexRgb>,
) -> Result<(Vec<Vec3>, Vec<Vec2>)> {
    // Leave original points in place. A corner's authored float words and
    // either its literal st words or indexed st row ID determine sharing.
    // Plan only new vertex copies, not a second expanded corner array.
    let original_points = positions.len();
    let alias_limit = vertex_limit - original_points;
    let rgb_alias_limit = rgb.as_ref().map(|colors| colors.limit - original_points);
    let mut first = Vec::new();
    first
        .try_reserve_exact(original_points)
        .map_err(|_| too_large(NORMALS))?;
    first.resize(original_points, CornerBasis::UNSEEN);
    let mut copies = Vec::new();
    let mut uv = CornerUv::new(uv)?;
    {
        let mut aliases = HashMap::new();
        let corners = indices.len();
        let mut indices = indices.iter_mut().enumerate();
        let parsed = Cursor { rest: normal_array }.rows(NORMALS, Rows::Parallel(corners), |p| {
            let normal = unit_normal(p)?.to_array().map(f32::to_bits);
            let (corner, point) = indices.next().expect("parallel corner count");
            let key = CornerBasis {
                normal,
                st: uv.key(corner)?,
            };
            let source = *point as usize;
            if first[source] == CornerBasis::UNSEEN {
                first[source] = key;
            } else if first[source] != key {
                let alias = (*point, key);
                if let Some(&known) = aliases.get(&alias) {
                    *point = known;
                } else {
                    if rgb_alias_limit.is_some_and(|limit| copies.len() >= limit) {
                        return Err(rgb_budget());
                    }
                    if copies.len() >= alias_limit {
                        return Err(too_large(NORMALS));
                    }
                    let limit = rgb_alias_limit.map_or(alias_limit, |rgb| rgb.min(alias_limit));
                    reserve_alias(&mut copies, limit, NORMALS)?;
                    aliases.try_reserve(1).map_err(|_| too_large(NORMALS))?;
                    let row = (original_points + copies.len()) as u32;
                    copies.push(alias);
                    aliases.insert(alias, row);
                    *point = row;
                }
            }
            Ok(())
        })?;
        if parsed != corners {
            return Err(invalid(
                NORMALS,
                "expected exactly one normal per face corner",
            ));
        }
    }
    if first.contains(&CornerBasis::UNSEEN) {
        return Err(invalid(
            INDICES,
            "face-varying normals require every point to have a corner",
        ));
    }
    // Only the bounded final payload is expanded, after all normal rows and
    // UVs/selectors were consumed in the unchanged ordered corner topology.
    let uv = uv.finish(&first, &copies)?;
    let mut normals = Vec::new();
    normals
        .try_reserve_exact(original_points + copies.len())
        .map_err(|_| too_large(NORMALS))?;
    positions
        .try_reserve_exact(copies.len())
        .map_err(|_| too_large(NORMALS))?;
    if let Some(colors) = rgb.as_mut() {
        colors
            .rows
            .try_reserve_exact(copies.len())
            .map_err(|_| rgb_budget())?;
    }
    normals.extend(first.into_iter().map(CornerBasis::normal));
    for (point, normal) in copies {
        let point = point as usize;
        positions.push(positions[point]);
        normals.push(normal.normal());
        if let Some(colors) = rgb.as_mut() {
            colors.rows.push(colors.rows[point]);
        }
    }
    Ok((normals, uv))
}

struct PreviewMaterial {
    factors: Material,
    bound: bool,
}

type PreviewMaterials<'a> = HashMap<&'a str, PreviewMaterial>;

fn preview_material(cursor: &mut Cursor<'_>, name: &str) -> Result<Material> {
    cursor.prim_body(MATERIAL)?;
    cursor.word("token", MATERIAL)?;
    cursor.binding("outputs:surface.connect", MATERIAL)?;
    let target = cursor.path(MATERIAL)?;
    cursor.word("def", MATERIAL)?;
    cursor.word("Shader", MATERIAL)?;
    let shader = cursor.identifier(SHADER)?;
    if target
        .strip_prefix(LOOKS_PATH)
        .and_then(|path| path.strip_prefix(name))
        .and_then(|path| path.strip_prefix('/'))
        .and_then(|path| path.strip_prefix(shader))
        != Some(".outputs:surface")
    {
        return Err(unsupported(
            MATERIAL,
            "surface output must connect to this material's own local Shader",
        ));
    }
    cursor.prim_body(SHADER)?;
    cursor.word("uniform", SHADER)?;
    cursor.word("token", SHADER)?;
    cursor.literal("info:id", "UsdPreviewSurface", SHADER)?;

    let (mut color, mut roughness, mut metallic) = (None, None, None);
    let mut seen = 0_u8;
    while !cursor.eat(b'}') {
        let kind = cursor.atom(SHADER)?;
        let name = cursor.atom(SHADER)?;
        let slot = match (kind, name) {
            ("color3f", "inputs:diffuseColor") => 0,
            ("float", "inputs:roughness") => 1,
            ("float", "inputs:metallic") => 2,
            ("int", "inputs:useSpecularWorkflow") => 3,
            ("float", "inputs:opacity") => 4,
            ("float", "inputs:opacityThreshold") => 5,
            ("token", "outputs:surface") => 6,
            _ => {
                return Err(unsupported(
                    SHADER,
                    "only literal opaque UsdPreviewSurface scalars are supported",
                ))
            }
        };
        let flag = 1 << slot;
        if seen & flag != 0 {
            return Err(invalid(SHADER, "repeated UsdPreviewSurface property"));
        }
        seen |= flag;
        if slot == 6 {
            continue;
        }
        cursor.punctuation(b'=', SHADER)?;
        match slot {
            0 => color = Some(cursor.tuple::<3>(SHADER)?),
            1 => roughness = Some(cursor.float(SHADER)?),
            2 => metallic = Some(cursor.float(SHADER)?),
            3 => {
                let mode = cursor
                    .atom(SHADER)?
                    .parse::<i32>()
                    .map_err(|_| invalid(SHADER, "expected an integer workflow"))?;
                if mode != 0 {
                    return Err(unsupported(SHADER, "only metallic workflow is supported"));
                }
            }
            4 => {
                if cursor.float(SHADER)? != 1. {
                    return Err(unsupported(SHADER, "opacity must be 1"));
                }
            }
            5 => {
                if cursor.float(SHADER)? != 0. {
                    return Err(unsupported(SHADER, "opacityThreshold must be 0"));
                }
            }
            _ => unreachable!(),
        }
    }
    cursor.close_profile(b'}', MATERIAL)?;
    let (Some(color), Some(roughness), Some(metallic)) = (color, roughness, metallic) else {
        return Err(invalid(
            SHADER,
            "diffuseColor, roughness and metallic are required",
        ));
    };
    if seen & (1 << 6) == 0 {
        return Err(invalid(SHADER, "missing local surface output"));
    }
    if !color.iter().all(|x| (0. ..=1.).contains(x))
        || !(0.04..=1.).contains(&roughness)
        || !(0. ..=1.).contains(&metallic)
    {
        return Err(unsupported(
            SHADER,
            "authored RGB and metallic must fit 0..=1 and roughness 0.04..=1 without clamping",
        ));
    }
    Ok(Material {
        base_color: Vec3::from_array(color),
        roughness,
        metallic,
    })
}

fn preview_materials<'a>(cursor: &mut Cursor<'a>) -> Result<Option<PreviewMaterials<'a>>> {
    // "def" is already consumed. Do not disturb the legacy mesh parser for
    // other root children, and accept no alternate/composed material scope.
    let mut candidate = Cursor { rest: cursor.rest };
    if !matches!(candidate.atom(ROOT), Ok("Scope"))
        || !matches!(candidate.quoted(ROOT), Ok("Looks"))
    {
        return Ok(None);
    }
    cursor.rest = candidate.rest;
    cursor.prim_body(LOOKS)?;
    let mut materials = HashMap::new();
    while !cursor.eat(b'}') {
        if materials.len() >= MAX_PREVIEW_MATERIALS {
            return Err(error(
                "import_limit",
                LOOKS,
                "USDA Looks supports at most 64 materials",
            ));
        }
        cursor.word("def", LOOKS)?;
        cursor.word("Material", LOOKS)?;
        let name = cursor.identifier(MATERIAL)?;
        if materials.contains_key(name) {
            return Err(invalid(MATERIAL, "duplicate material identifier"));
        }
        let factors = preview_material(cursor, name)?;
        materials.try_reserve(1).map_err(|_| too_large(LOOKS))?;
        materials.insert(
            name,
            PreviewMaterial {
                factors,
                bound: false,
            },
        );
    }
    if materials.is_empty() {
        return Err(invalid(LOOKS, "expected a nonempty Looks material table"));
    }
    Ok(Some(materials))
}

fn mesh_binding_api(cursor: &mut Cursor<'_>, materials: bool) -> Result<bool> {
    if !materials || !cursor.eat(b'(') {
        return Ok(false);
    }
    cursor.word("prepend", BINDING)?;
    cursor.binding("apiSchemas", BINDING)?;
    cursor.punctuation(b'[', BINDING)?;
    if cursor.quoted(BINDING)? != "MaterialBindingAPI" {
        return Err(unsupported(BINDING, "only MaterialBindingAPI is supported"));
    }
    cursor.close_profile(b']', BINDING)?;
    cursor.close_profile(b')', BINDING)?;
    Ok(true)
}

fn mesh_preview_material(
    cursor: &mut Cursor<'_>,
    materials: &mut PreviewMaterials<'_>,
) -> Result<Material> {
    cursor.word("rel", BINDING)?;
    cursor.binding("material:binding", BINDING)?;
    let target = cursor.path(BINDING)?;
    let material = target
        .strip_prefix(LOOKS_PATH)
        .and_then(|name| materials.get_mut(name))
        .ok_or_else(|| unsupported(BINDING, "expected a declared local Looks material"))?;
    material.bound = true;
    Ok(material.factors)
}

fn mesh(
    cursor: &mut Cursor<'_>,
    build: &mut Build,
    materials: &mut Option<PreviewMaterials<'_>>,
    rgb_rows: &mut usize,
) -> Result<bool> {
    build.room(0, 0, MESH)?;
    let name = cursor.quoted(MESH)?;
    if name != format!("Mesh_{}", build.objects.len()) {
        return Err(unsupported(
            MESH,
            "expected consecutive Mesh_0, Mesh_1, ...",
        ));
    }
    let bound = mesh_binding_api(cursor, materials.is_some())?;
    cursor.prim_body(MESH)?;
    cursor.word("uniform", MESH)?;
    cursor.word("token", MESH)?;
    cursor.literal("subdivisionScheme", "none", MESH)?;
    cursor.word("uniform", MESH)?;
    cursor.word("token", MESH)?;
    cursor.literal("orientation", "rightHanded", MESH)?;
    cursor.attribute("point3f", "points", POINTS)?;
    let mut positions =
        cursor.collect(POINTS, Rows::Budget(MAX_VERTICES - build.vertices), |p| {
            p.tuple(POINTS).map(Vec3::from_array)
        })?;
    if positions.len() < 3 {
        return Err(invalid(POINTS, "expected at least three points"));
    }
    let parallel = Rows::Parallel(positions.len());
    cursor.attribute("normal3f", "normals", NORMALS)?;
    let corner_normals = cursor.face_varying_array(NORMALS)?;
    let mut normals = if corner_normals.is_some() {
        Vec::new()
    } else {
        let normals = cursor.collect(NORMALS, parallel, unit_normal)?;
        cursor.interpolation(NORMALS)?;
        normals
    };

    let mut rgb = vertex_rgb(
        cursor,
        positions.len(),
        packed_rgb::MAX_ROWS - *rgb_rows,
        bound,
    )?;
    if rgb.is_some() && cursor.has_array("texCoord2f", "primvars:st") {
        return Err(rgb_scope("displayColor cannot accompany same-mesh UVs"));
    }
    let uv = match cursor.atom(MESH)? {
        "int" => MeshUv::Vertex(Vec::new()),
        "texCoord2f" => {
            cursor.array_binding("primvars:st", UV)?;
            let uv = if let Some(table) = cursor.face_varying_array(UV)? {
                let max_corners = 3 * (MAX_TRIANGLES - build.triangles);
                if let Some(rows) = cursor.face_varying_indices(max_corners)? {
                    MeshUv::IndexedFaceVarying { table, rows }
                } else {
                    MeshUv::FaceVarying(table)
                }
            } else {
                let uv = cursor.collect(UV, parallel, |p| {
                    let [s, t] = p.tuple(UV)?;
                    Ok(Vec2::new(s, flip_v(t)))
                })?;
                cursor.interpolation(UV)?;
                MeshUv::Vertex(uv)
            };
            if cursor.has_array("color3f", DISPLAY_COLOR) {
                return Err(rgb_scope("displayColor cannot accompany same-mesh UVs"));
            }
            cursor.word("int", COUNTS)?;
            uv
        }
        _ => {
            return Err(unsupported(
                MESH,
                "additional USDA attributes are not supported",
            ))
        }
    };
    cursor.array_binding("faceVertexCounts", COUNTS)?;
    let faces = cursor.rows(COUNTS, Rows::Budget(MAX_TRIANGLES - build.triangles), |p| {
        if p.integer(COUNTS)? != 3 {
            return Err(unsupported(
                COUNTS,
                "only triangle USDA faces are supported",
            ));
        }
        Ok(())
    })?;
    if faces == 0 {
        return Err(invalid(COUNTS, "expected at least one triangle"));
    }
    build.room(positions.len(), faces, MESH)?;
    cursor.attribute("int", "faceVertexIndices", INDICES)?;
    let mut indices = cursor.collect(INDICES, Rows::Parallel(3 * faces), |p| {
        let index = p.integer(INDICES)?;
        if index as usize >= positions.len() {
            return Err(invalid(INDICES, "triangle index outside the point array"));
        }
        Ok(index)
    })?;
    let material = if bound {
        let table = materials
            .as_mut()
            .expect("binding requires an in-layer table");
        mesh_preview_material(cursor, table)?
    } else if rgb.is_some() {
        Material {
            base_color: Vec3::ONE,
            ..DEFAULT_MATERIAL
        }
    } else {
        DEFAULT_MATERIAL
    };
    cursor.close_profile(b'}', MESH)?;

    let range = || {
        unsupported(
            POINTS,
            "world coordinates require a lossy editable placement",
        )
    };
    let origin = origin_for(&positions).ok_or_else(range)?;
    for triangle in indices.as_chunks::<3>().0 {
        let [a, b, c] = triangle.map(|index| positions[index as usize]);
        let cross = (b - a).cross(c - a);
        if !cross.is_finite() || cross.length_squared() < 1e-24 {
            return Err(invalid(INDICES, "degenerate triangle"));
        }
    }
    if origin != Vec3::ZERO {
        for point in &mut positions {
            let local = exact_local(origin, *point).ok_or_else(range)?;
            if (origin + local).to_array().map(f32::to_bits) != point.to_array().map(f32::to_bits) {
                return Err(range());
            }
            *point = local;
        }
    }
    let uv_warning = uv.warning();
    let uv = if let Some(array) = corner_normals {
        let (corner_normals, corner_uv) = split_corner_shading(
            array,
            uv,
            MAX_VERTICES - build.vertices,
            &mut positions,
            &mut indices,
            &mut rgb,
        )?;
        normals = corner_normals;
        build
            .warning("USDA faceVarying normals were expanded into vertex normals and seam points.");
        corner_uv
    } else {
        match uv {
            MeshUv::Vertex(uv) => uv,
            MeshUv::FaceVarying(array) => split_corner_uv(
                array,
                MAX_VERTICES - build.vertices,
                &mut positions,
                &mut normals,
                &mut indices,
            )?,
            MeshUv::IndexedFaceVarying { table, rows } => split_indexed_corner_uv(
                table,
                rows,
                MAX_VERTICES - build.vertices,
                &mut positions,
                &mut normals,
                &mut indices,
            )?,
        }
    };
    if let Some(warning) = uv_warning {
        build.warning(warning);
    }
    if rgb.is_some() && !uv.is_empty() {
        return Err(rgb_scope("displayColor cannot accompany same-mesh UVs"));
    }
    build.mesh(name, origin, material, positions, indices, (normals, uv))?;
    if let Some(colors) = rgb {
        *rgb_rows += colors.rows.len();
        let geometry = &mut build.objects.last_mut().expect("direct new mesh").geometry;
        let Geometry::Mesh {
            positions,
            indices,
            normals,
            ..
        } = geometry
        else {
            unreachable!("direct build mesh")
        };
        *geometry = Geometry::MeshCompactRgb {
            positions: mem::take(positions),
            indices: mem::take(indices),
            normals: mem::take(normals),
            rgb: Arc::new(colors.rows),
        };
        return Ok(true); // The neutral base is not the geometry-only default.
    }
    Ok(bound)
}

pub(super) fn read(bytes: &[u8], build: &mut Build) -> Result<()> {
    let mut cursor = Cursor { rest: body(bytes)? };
    cursor.punctuation(b'(', STAGE)?;
    cursor.literal("defaultPrim", "RozzModeling", STAGE)?;
    cursor.literal("upAxis", "Y", STAGE)?;
    cursor.binding("metersPerUnit", STAGE)?;
    let meters = cursor
        .atom(STAGE)?
        .parse::<f64>()
        .ok()
        .filter(|value| value.is_finite())
        .ok_or_else(|| invalid(STAGE, "expected finite metres per unit"))?;
    if meters != 1. {
        return Err(unsupported(STAGE, "only one metre per unit is supported"));
    }
    cursor.close_profile(b')', STAGE)?;
    cursor.word("def", ROOT)?;
    cursor.word("Xform", ROOT)?;
    if cursor.quoted(ROOT)? != "RozzModeling" {
        return Err(unsupported(ROOT, "expected the RozzModeling root Xform"));
    }
    cursor.prim_body(ROOT)?;
    if cursor.eat(b'}') {
        return Err(invalid(ROOT, "expected at least one mesh"));
    }
    cursor.word("def", ROOT)?;
    let mut materials = preview_materials(&mut cursor)?;
    if materials.is_some() {
        cursor.word("def", ROOT)?;
    }
    let mut unbound = false;
    let mut rgb_rows = 0;
    loop {
        cursor.word("Mesh", ROOT)?;
        unbound |= !mesh(&mut cursor, build, &mut materials, &mut rgb_rows)?;
        if cursor.eat(b'}') {
            break;
        }
        cursor.word("def", ROOT)?;
    }
    cursor.skip_whitespace();
    if !cursor.rest.is_empty() {
        return Err(invalid(ROOT, "unexpected data after the USDA root"));
    }
    let preview_materials = materials.is_some();
    if let Some(materials) = materials {
        if materials.values().any(|entry| !entry.bound) {
            return Err(unsupported(
                LOOKS,
                "unbound material declarations are not supported",
            ));
        }
        build.warning(
            "USDA UsdPreviewSurface scalar materials were flattened into native OPAQUE factors.",
        );
    }
    if rgb_rows != 0 {
        build.warning(
            "USDA vertex displayColor was preserved as linear RGB with a neutral white base color.",
        );
        if unbound {
            build.warning(
                "USDA meshes without a material binding or displayColor use the default material.",
            );
        }
    } else if preview_materials {
        if unbound {
            build.warning("USDA meshes without a material binding use the default material.");
        }
    } else {
        build.warning("USDA has no scene materials; imported meshes use the default material.");
    }
    Ok(())
}
