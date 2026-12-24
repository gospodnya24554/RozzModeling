use super::{invalid, line, number, Mesh, MAX_TRIANGLES, MAX_VERTICES};
use glam::Vec3;
use std::io::{self, BufRead};

const HEADER_LIMIT: usize = 64 << 10;
const MAX_FIELDS: usize = 32;

#[derive(Clone, Copy)]
enum Encoding {
    Little,
    Big,
    Ascii,
}

struct Header {
    encoding: Encoding,
    vertices: usize,
    triangles: usize,
    // byte width per scalar property, in file order
    widths: Vec<usize>,
    xyz: [usize; 3],
    bytes: usize,
}

fn header(reader: &mut impl BufRead) -> io::Result<Header> {
    let mut text = String::new();
    let mut bytes = line(reader, &mut text)?;
    if text.trim_end() != "ply" {
        return Err(invalid("expected PLY magic"));
    }
    bytes += line(reader, &mut text)?;
    let encoding = match text.split_ascii_whitespace().collect::<Vec<_>>().as_slice() {
        ["format", "ascii", "1.0"] => Encoding::Ascii,
        ["format", "binary_little_endian", "1.0"] => Encoding::Little,
        ["format", "binary_big_endian", "1.0"] => Encoding::Big,
        _ => return Err(invalid("expected PLY 1.0 format")),
    };
    let mut vertices = 0;
    let mut triangles = 0;
    let mut faces = false;
    let mut fields = Vec::<String>::new();
    let mut widths = Vec::new();
    loop {
        let n = line(reader, &mut text)?;
        bytes += n;
        if n == 0 || bytes > HEADER_LIMIT || !text.ends_with('\n') {
            return Err(invalid("incomplete or oversized PLY header"));
        }
        let words: Vec<_> = text.split_ascii_whitespace().collect();
        match words.as_slice() {
            ["comment" | "obj_info", ..] | [] => (),
            ["element", "vertex", count] if vertices == 0 => {
                vertices = count.parse().unwrap_or_default();
                if !(3..=MAX_VERTICES).contains(&vertices) {
                    return Err(invalid("invalid PLY vertex count"));
                }
            }
            ["property", ty, name] if vertices > 0 && triangles == 0 => {
                if fields.len() >= MAX_FIELDS || fields.iter().any(|f| f == name) {
                    return Err(invalid("duplicate or excessive PLY properties"));
                }
                let width = match *ty {
                    "float" | "float32" => 4,
                    "double" | "float64" => 8,
                    "uchar" | "uint8" if !matches!(*name, "x" | "y" | "z") => 1,
                    _ => {
                        return Err(invalid(
                            "PLY vertex fields require float, double or optional uchar",
                        ))
                    }
                };
                widths.push(width);
                fields.push(name.to_string());
            }
            ["element", "face", count] if vertices > 0 && triangles == 0 => {
                triangles = count.parse().unwrap_or_default();
                if !(1..=MAX_TRIANGLES).contains(&triangles) {
                    return Err(invalid("invalid PLY triangle count"));
                }
            }
            ["property", "list", "uchar" | "uint8", "int" | "uint" | "uint32" | "int32", "vertex_indices" | "vertex_index"]
                if triangles > 0 && !faces =>
            {
                faces = true
            }
            ["end_header"] if faces => break,
            _ => {
                return Err(invalid(
                    "expected a PLY vertex table and one triangle index list",
                ))
            }
        }
    }
    let property = |name| {
        fields
            .iter()
            .position(|f| f == name)
            .ok_or_else(|| invalid("missing PLY XYZ"))
    };
    Ok(Header {
        encoding,
        vertices,
        triangles,
        widths,
        xyz: [property("x")?, property("y")?, property("z")?],
        bytes,
    })
}

pub(super) fn decode(reader: &mut impl BufRead, len: u64) -> io::Result<Mesh> {
    let h = header(reader)?;
    let payload = len
        .checked_sub(h.bytes as u64)
        .ok_or_else(|| invalid("invalid PLY length"))?;
    let stride: usize = h.widths.iter().sum();
    let ascii = matches!(h.encoding, Encoding::Ascii);
    let little = matches!(h.encoding, Encoding::Little);
    // Check plausible size before allocating from untrusted header counts.
    if ascii {
        let minimum = h.vertices * (2 * h.widths.len()) + h.triangles * 8 - 1;
        if payload < minimum as u64 {
            return Err(invalid("truncated ASCII PLY"));
        }
    } else if payload != (h.vertices * stride + h.triangles * 13) as u64 {
        return Err(invalid("binary PLY length disagrees with triangle layout"));
    }

    let mut positions = Vec::with_capacity(h.vertices);
    let mut indices = Vec::with_capacity(3 * h.triangles);
    let mut text = String::new();
    let mut row = [0; MAX_FIELDS * 8];
    let mut fields = [0.0; MAX_FIELDS];
    for _ in 0..h.vertices {
        if ascii {
            line(reader, &mut text)?;
            let mut words = text.split_ascii_whitespace();
            for (slot, &width) in fields.iter_mut().zip(&h.widths) {
                *slot = if width == 1 {
                    words
                        .next()
                        .and_then(|s| s.parse::<u8>().ok())
                        .ok_or_else(|| invalid("invalid PLY byte"))? as f32
                } else {
                    number(words.next())?
                };
            }
            if words.next().is_some() {
                return Err(invalid("extra ASCII PLY vertex fields"));
            }
        } else {
            reader.read_exact(&mut row[..stride])?;
            let mut offset = 0;
            for (slot, &width) in fields.iter_mut().zip(&h.widths) {
                let data = &row[offset..offset + width];
                *slot = match width {
                    1 => data[0] as f32,
                    4 => {
                        let bytes = data.try_into().unwrap();
                        if little {
                            f32::from_le_bytes(bytes)
                        } else {
                            f32::from_be_bytes(bytes)
                        }
                    }
                    _ => {
                        let bytes = data.try_into().unwrap();
                        (if little {
                            f64::from_le_bytes(bytes)
                        } else {
                            f64::from_be_bytes(bytes)
                        }) as f32
                    }
                };
                if !slot.is_finite() {
                    return Err(invalid("non-finite PLY vertex field"));
                }
                offset += width;
            }
        }
        positions.push(Vec3::from_array(h.xyz.map(|i| fields[i])));
    }
    for _ in 0..h.triangles {
        if ascii {
            line(reader, &mut text)?;
            let mut words = text.split_ascii_whitespace();
            if words.next() != Some("3") {
                return Err(invalid("triangulate PLY faces before import"));
            }
            for _ in 0..3 {
                indices.push(
                    words
                        .next()
                        .and_then(|s| s.parse::<u32>().ok())
                        .ok_or_else(|| invalid("invalid PLY index"))?,
                );
            }
            if words.next().is_some() {
                return Err(invalid("extra ASCII PLY face fields"));
            }
        } else {
            reader.read_exact(&mut row[..13])?;
            if row[0] != 3 {
                return Err(invalid("triangulate PLY faces before import"));
            }
            for &bytes in row[1..13].as_chunks::<4>().0 {
                indices.push(if little {
                    u32::from_le_bytes(bytes)
                } else {
                    u32::from_be_bytes(bytes)
                });
            }
        }
    }
    if ascii {
        while line(reader, &mut text)? > 0 {
            if !text.trim().is_empty() {
                return Err(invalid("unexpected trailing ASCII PLY records"));
            }
        }
    } else if !reader.fill_buf()?.is_empty() {
        return Err(invalid("unexpected trailing binary PLY bytes"));
    }
    Ok((positions, indices))
}
