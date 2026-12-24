use super::{invalid, line, number, Mesh, MAX_TRIANGLES, MAX_VERTICES};
use glam::Vec3;
use std::io::{self, BufRead};

fn index(token: &str, count: usize) -> io::Result<u32> {
    let bad = || invalid("OBJ reference must point to a preceding record");
    let n: i64 = token.parse().map_err(|_| bad())?;
    let i = if n < 0 { count as i64 + n } else { n - 1 };
    if !(0..count as i64).contains(&i) {
        return Err(bad());
    }
    Ok(i as u32)
}

// Ignore texture and normal seams for topological adjacency, but validate
// references in discarded channels too. No .mtl or texture path is opened.
fn corner(token: &str, counts: [usize; 3]) -> io::Result<(u32, u8)> {
    let mut parts = token.split('/');
    let v = index(parts.next().unwrap_or_default(), counts[0])?;
    let mut mode = 0;
    if let Some(t) = parts.next() {
        if !t.is_empty() {
            index(t, counts[1])?;
            mode |= 1;
        }
        if let Some(n) = parts.next() {
            index(n, counts[2])?;
            mode |= 2;
        }
        if mode == 0 || parts.next().is_some() {
            return Err(invalid("invalid OBJ face reference"));
        }
    }
    Ok((v, mode))
}

pub(super) fn decode(reader: &mut impl BufRead) -> io::Result<Mesh> {
    let mut text = String::new();
    let mut positions = Vec::new();
    let mut indices = Vec::new();
    let (mut uv, mut normals) = (0, 0);
    while line(reader, &mut text)? > 0 {
        let row = text.split_once('#').map_or(text.as_str(), |(data, _)| data);
        let mut words = row.split_ascii_whitespace();
        match words.next() {
            None | Some("o" | "g" | "s" | "usemtl" | "mtllib") => (),
            Some("v") => {
                if positions.len() >= MAX_VERTICES {
                    return Err(invalid("OBJ vertex limit exceeded"));
                }
                let p = Vec3::new(
                    number(words.next())?,
                    number(words.next())?,
                    number(words.next())?,
                );
                match words.clone().count() {
                    0 => (),
                    1 if number(words.next())? == 1.0 => (),
                    3 | 4 => {
                        for value in words {
                            number(Some(value))?;
                        }
                    }
                    _ => return Err(invalid("OBJ requires XYZ, XYZ1 or XYZ with RGB(A)")),
                }
                positions.push(p);
            }
            Some("vn") => {
                for _ in 0..3 {
                    number(words.next())?;
                }
                if words.next().is_some() {
                    return Err(invalid("expected three normal coordinates"));
                }
                normals += 1;
            }
            Some("vt") => {
                if !(1..=3).contains(&words.clone().count()) {
                    return Err(invalid("expected one to three texture coordinates"));
                }
                for value in words {
                    number(Some(value))?;
                }
                uv += 1;
            }
            Some("f") => {
                if indices.len() >= 3 * MAX_TRIANGLES {
                    return Err(invalid("OBJ triangle limit exceeded"));
                }
                let mut mode = None;
                for _ in 0..3 {
                    let token = words
                        .next()
                        .ok_or_else(|| invalid("OBJ face has fewer than three corners"))?;
                    let (i, format) = corner(token, [positions.len(), uv, normals])?;
                    if mode.replace(format).is_some_and(|m| m != format) {
                        return Err(invalid("inconsistent attributes in one OBJ face"));
                    }
                    indices.push(i);
                }
                if words.next().is_some() {
                    return Err(invalid("triangulate OBJ faces before import"));
                }
            }
            Some(_) => return Err(invalid("unsupported OBJ directive")),
        }
    }
    Ok((positions, indices))
}
