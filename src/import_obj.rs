//! Wavefront OBJ polygon subset. MTL names are labels, never file requests.
//! Based on Wavefront Advanced Visualizer Appendix B1, Object Files (.obj).
use super::{error, too_large, Build, Result, MAX_TRIANGLES, MAX_VERTICES};
use crate::scene::Material;
use glam::{DVec2, DVec3, Vec2, Vec3};
use std::{collections::HashMap, str::SplitAsciiWhitespace};

const MAX_FACE: usize = 64;
const MAX_LINE: usize = 64 * 1024;
const DEFAULT_MATERIAL: Material = Material {
    base_color: Vec3::new(0.67, 0.69, 0.71),
    roughness: 0.8,
    metallic: 0.0,
};

fn invalid(line: usize, why: &'static str) -> super::ImportError {
    error("invalid_obj", format!("line {line}"), why)
}

fn unsupported(line: usize, why: &'static str) -> super::ImportError {
    error("unsupported_obj", format!("line {line}"), why)
}

fn values<'a>(
    tokens: impl Iterator<Item = &'a str>,
    min: usize,
    max: usize,
    line: usize,
) -> Result<([f64; 4], usize)> {
    let mut out = [1.; 4]; // default homogeneous vertex weight
    let mut count = 0;
    for t in tokens {
        if count == max {
            return Err(unsupported(
                line,
                "too many vertex values; per-vertex colors are not imported",
            ));
        }
        out[count] = t
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or_else(|| invalid(line, "expected a finite decimal number"))?;
        count += 1;
    }
    if count < min {
        return Err(invalid(line, "too few vertex components"));
    }
    Ok((out, count))
}

fn index(token: &str, count: usize, line: usize) -> Result<usize> {
    let n = token
        .parse::<i64>()
        .map_err(|_| invalid(line, "invalid OBJ index"))?;
    let local = if n < 0 {
        (count as i64).checked_add(n)
    } else {
        n.checked_sub(1)
    };
    local
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&i| i < count)
        .ok_or_else(|| {
            invalid(
                line,
                "index outside the vertices already defined (OBJ is 1-based)",
            )
        })
}

#[derive(Clone, Copy)]
struct Corner {
    position: u32,
    uv: Option<u32>,
    normal: Option<u32>,
}

impl Corner {
    fn mode(self) -> usize {
        (self.uv.is_some() as usize) | ((self.normal.is_some() as usize) << 1)
    }
}

fn corner(token: &str, counts: [usize; 3], line: usize) -> Result<Corner> {
    let mut parts = token.split('/');
    let position = index(parts.next().unwrap_or_default(), counts[0], line)?;
    let uv = parts.next();
    let normal = parts.next();
    if parts.next().is_some() || normal == Some("") || uv == Some("") && normal.is_none() {
        return Err(invalid(line, "expected v, v/vt, v//vn or v/vt/vn"));
    }
    let optional = |part: Option<&str>, count| {
        part.filter(|s| !s.is_empty())
            .map(|s| index(s, count, line).map(|i| i as u32))
            .transpose()
    };
    Ok(Corner {
        position: position as u32,
        uv: optional(uv, counts[1])?,
        normal: optional(normal, counts[2])?,
    })
}

fn orient(a: DVec2, b: DVec2, c: DVec2) -> f64 {
    (b - a).perp_dot(c - a)
}

fn segments_intersect(a: DVec2, b: DVec2, c: DVec2, d: DVec2, area_eps: f64, len_eps: f64) -> bool {
    let ab_c = orient(a, b, c);
    let ab_d = orient(a, b, d);
    let cd_a = orient(c, d, a);
    let cd_b = orient(c, d, b);
    let opposite = |x: f64, y: f64| x > area_eps && y < -area_eps || x < -area_eps && y > area_eps;
    let on = |p: DVec2, u: DVec2, v: DVec2, cross: f64| {
        cross.abs() <= area_eps
            && p.cmpge(u.min(v) - DVec2::splat(len_eps)).all()
            && p.cmple(u.max(v) + DVec2::splat(len_eps)).all()
    };
    opposite(ab_c, ab_d) && opposite(cd_a, cd_b)
        || on(c, a, b, ab_c)
        || on(d, a, b, ab_d)
        || on(a, c, d, cd_a)
        || on(b, c, d, cd_b)
}

fn triangulate(
    face: &[Corner],
    points: &[Vec3],
    line: usize,
    output: &mut Vec<[usize; 3]>,
) -> Result<()> {
    output.clear();
    let n = face.len();
    let p = |i: usize| points[face[i].position as usize].as_dvec3();
    if n == 3 {
        if (p(1) - p(0)).cross(p(2) - p(0)).length_squared() < 1e-24 {
            return Err(invalid(line, "degenerate triangle"));
        }
        output.push([0, 1, 2]);
        return Ok(());
    }
    let mut shape = [DVec3::ZERO; MAX_FACE];
    let origin = p(0);
    for (i, dst) in shape[..n].iter_mut().enumerate() {
        *dst = p(i) - origin;
    }
    let size = shape[..n]
        .iter()
        .map(|v| v.abs().max_element())
        .fold(0., f64::max);
    let len_eps = (size * 1e-8).max(1e-12);
    let area_eps = len_eps * size;
    let normal: DVec3 = (0..n).map(|i| shape[i].cross(shape[(i + 1) % n])).sum();
    if normal.length() <= area_eps {
        return Err(invalid(line, "polygon has zero area or crosses itself"));
    }
    let unit = normal.normalize();
    if shape[..n]
        .iter()
        .any(|v| v.dot(unit).abs() > (size * 1e-6).max(1e-9))
    {
        return Err(invalid(
            line,
            "polygon is not planar; triangulate it before import",
        ));
    }
    let abs = unit.abs();
    let mut xy = [DVec2::ZERO; MAX_FACE];
    let (x, y) = if abs.x >= abs.y && abs.x >= abs.z {
        (1, 2)
    } else if abs.y >= abs.z {
        (0, 2)
    } else {
        (0, 1)
    };
    for (dst, v) in xy[..n].iter_mut().zip(shape) {
        *dst = DVec2::new(v[x], v[y]);
    }
    for i in 0..n {
        let next = (i + 1) % n;
        if xy[i].distance_squared(xy[next]) <= len_eps * len_eps {
            return Err(invalid(line, "polygon has a repeated vertex"));
        }
        for j in i + 1..n {
            let after = (j + 1) % n;
            if j != next
                && after != i
                && segments_intersect(xy[i], xy[next], xy[j], xy[after], area_eps, len_eps)
            {
                return Err(invalid(line, "polygon edges intersect"));
            }
        }
    }
    let winding = (0..n)
        .map(|i| xy[i].perp_dot(xy[(i + 1) % n]))
        .sum::<f64>()
        .signum();
    let cross = |a: usize, b: usize, c: usize| winding * orient(xy[a], xy[b], xy[c]);
    let mut ring = [0; MAX_FACE];
    for (i, dst) in ring[..n].iter_mut().enumerate() {
        *dst = i;
    }
    let mut remaining = n;
    while remaining > 3 {
        let mut ear = None;
        for j in 0..remaining {
            let a = ring[(j + remaining - 1) % remaining];
            let b = ring[j];
            let c = ring[(j + 1) % remaining];
            if cross(a, b, c) <= area_eps {
                continue;
            }
            if ring[..remaining].iter().any(|&q| {
                q != a
                    && q != b
                    && q != c
                    && cross(a, b, q) >= -area_eps
                    && cross(b, c, q) >= -area_eps
                    && cross(c, a, q) >= -area_eps
            }) {
                continue;
            }
            ear = Some((j, [a, b, c]));
            break;
        }
        let (j, tri) = ear.ok_or_else(|| invalid(line, "polygon could not be triangulated"))?;
        output.push(tri);
        ring.copy_within(j + 1..remaining, j);
        remaining -= 1;
    }
    if cross(ring[0], ring[1], ring[2]) <= area_eps {
        return Err(invalid(line, "polygon leaves a degenerate triangle"));
    }
    output.push([ring[0], ring[1], ring[2]]);
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Smoothing {
    Authored(u32),
    Group(u32),
    Flat(u32),
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    position: u32,
    // Zero is absent; positive values are the resolved 1-based vt index.
    uv: u32,
    shading: Smoothing,
}

#[derive(Default)]
struct Source {
    positions: Vec<Vec3>,
    // An unsupported volumetric vt row still counts for relative indices.
    uv: Vec<Option<Vec2>>,
    normals: Vec<Vec3>,
}

#[derive(Default)]
struct Batch {
    used: HashMap<Key, u32>,
    positions: Vec<Vec3>,
    indices: Vec<u32>,
    normals: Vec<Vec3>,
    uv: Vec<Vec2>,
}

impl Batch {
    fn vertex(&mut self, key: Key, source: &Source) -> u32 {
        if let Some(&i) = self.used.get(&key) {
            return i;
        }
        let i = self.positions.len() as u32;
        self.positions.push(source.positions[key.position as usize]);
        if key.uv != 0 {
            self.uv
                .push(source.uv[key.uv as usize - 1].expect("validated 2D OBJ UV"));
        }
        if let Smoothing::Authored(n) = key.shading {
            self.normals.push(source.normals[n as usize]);
        }
        self.used.insert(key, i);
        i
    }
}

#[derive(Default)]
struct Pending {
    batches: [Batch; 4],
    order: Vec<usize>,
    vertices: usize,
    triangles: usize,
}

impl Pending {
    fn face(
        &mut self,
        corners: &[Corner],
        tris: &mut Vec<[usize; 3]>,
        smooth: Smoothing,
        source: &Source,
        build: &Build,
        line: usize,
    ) -> Result<()> {
        let mode = corners[0].mode();
        if corners.iter().any(|c| c.mode() != mode) {
            return Err(invalid(
                line,
                "inconsistent UV or normal references within one face",
            ));
        }
        let previously_empty = self.batches[mode].indices.is_empty();
        if previously_empty && build.objects.len() + self.order.len() >= build.object_limit {
            return Err(too_large(format!("line {line}")));
        }

        let mut keys = [Key {
            position: 0,
            uv: 0,
            shading: smooth,
        }; MAX_FACE];
        let batch = &mut self.batches[mode];
        let mut added = 0;
        for (i, corner) in corners.iter().enumerate() {
            if corner.uv.is_some_and(|u| source.uv[u as usize].is_none()) {
                return Err(unsupported(
                    line,
                    "nonzero OBJ texture depth is not supported",
                ));
            }
            let key = Key {
                position: corner.position,
                uv: corner.uv.map_or(0, |u| u + 1),
                shading: corner.normal.map_or(smooth, Smoothing::Authored),
            };
            if !batch.used.contains_key(&key) && !keys[..i].contains(&key) {
                added += 1;
            }
            keys[i] = key;
        }

        // Preflight final split vertices and all active face buckets before
        // allocating a new mapped corner or growing the index streams.
        let vertices = self.vertices + added;
        let triangles = self.triangles + corners.len() - 2;
        build.room(vertices, triangles, &format!("line {line}"))?;
        triangulate(corners, &source.positions, line, tris)?;
        debug_assert_eq!(tris.len(), corners.len() - 2);
        if previously_empty {
            self.order.push(mode);
        }
        for tri in tris.iter() {
            for &index in tri {
                let mapped = batch.vertex(keys[index], source);
                batch.indices.push(mapped);
            }
        }
        self.vertices = vertices;
        self.triangles = triangles;
        Ok(())
    }

    fn share_derived_normals(&mut self) -> Result<()> {
        // Bare geometry continues to use the legacy implicit normals. When
        // UVs split a no-vn mesh, accumulate once per source position and
        // smoothing group, including no-UV faces in the same OBJ batch.
        if self.batches[1].indices.is_empty() {
            return Ok(());
        }
        let mut sums = HashMap::<(u32, Smoothing), Vec3>::new();
        let mut lookup = [Vec::new(), Vec::new()];
        for (batch, local) in self.batches.iter().zip(&mut lookup) {
            local.resize(batch.positions.len(), (0, Smoothing::Flat(0)));
            for (key, &index) in &batch.used {
                local[index as usize] = (key.position, key.shading);
            }
            for &face in batch.indices.as_chunks::<3>().0 {
                let [a, b, c] = face.map(|i| batch.positions[i as usize]);
                let cross = (b - a).cross(c - a);
                for index in face {
                    *sums.entry(local[index as usize]).or_default() += cross;
                }
            }
        }
        for (batch, local) in self.batches.iter_mut().zip(lookup) {
            batch.normals.reserve_exact(local.len());
            for key in local {
                let normal = sums[&key].try_normalize().ok_or_else(|| {
                    error(
                        "invalid_obj",
                        "normals",
                        "cancelling OBJ smoothing across UV seams",
                    )
                })?;
                batch.normals.push(normal);
            }
        }
        Ok(())
    }

    fn finish(&mut self, build: &mut Build, name: &str, material: &str) -> Result<()> {
        if self.order.is_empty() {
            return Ok(());
        }
        self.share_derived_normals()?;
        let label = if material.is_empty() {
            name.to_owned()
        } else {
            format!("{name}-{material}")
        };
        for index in self.order.drain(..) {
            let batch = &mut self.batches[index];
            build.mesh(
                &label,
                Vec3::ZERO,
                DEFAULT_MATERIAL,
                std::mem::take(&mut batch.positions),
                std::mem::take(&mut batch.indices),
                (
                    std::mem::take(&mut batch.normals),
                    std::mem::take(&mut batch.uv),
                ),
            )?;
            batch.used.clear();
        }
        self.vertices = 0;
        self.triangles = 0;
        Ok(())
    }
}

fn smoothing(mut tokens: SplitAsciiWhitespace<'_>, line: usize) -> Result<Option<u32>> {
    let value = tokens
        .next()
        .ok_or_else(|| invalid(line, "missing smoothing group"))?;
    if tokens.next().is_some() {
        return Err(invalid(line, "expected one smoothing group"));
    }
    match value {
        "off" | "0" => Ok(None),
        "on" => Ok(Some(1)),
        _ => value
            .parse::<u32>()
            .ok()
            .filter(|&n| n > 0)
            .map(Some)
            .ok_or_else(|| invalid(line, "expected 'off' or a positive smoothing group")),
    }
}

pub(super) fn read(bytes: &[u8], build: &mut Build) -> Result<()> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| error("invalid_obj", "input", "OBJ must be UTF-8 text"))?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut source = Source::default();
    let mut group = String::from("mesh");
    let mut material = String::new();
    let mut group_number = None;
    let mut pending = Pending::default();
    let mut face = Vec::with_capacity(MAX_FACE);
    let mut tris = Vec::with_capacity(MAX_FACE - 2);
    for (i, raw) in text.lines().enumerate() {
        let line = i + 1;
        if raw.len() > MAX_LINE {
            return Err(error(
                "import_limit",
                format!("line {line}"),
                "OBJ line exceeds 64 KiB",
            ));
        }
        let data = raw.split_once('#').map_or(raw, |(a, _)| a).trim();
        if data.ends_with('\\') {
            return Err(unsupported(
                line,
                "OBJ line continuations are not supported",
            ));
        }
        let mut tokens = data.split_ascii_whitespace();
        let Some(command) = tokens.next() else {
            continue;
        };
        match command {
            "v" => {
                if source.positions.len() >= MAX_VERTICES {
                    return Err(too_large(format!("line {line}")));
                }
                let ([x, y, z, w], _) = values(tokens, 3, 4, line)?;
                let p = DVec3::new(x, y, z) / w;
                if !p.is_finite() || p.abs().max_element() > 8192. {
                    return Err(invalid(
                        line,
                        "position must fit the scene's +/-8192 coordinate bounds",
                    ));
                }
                source.positions.push(p.as_vec3());
            }
            "vt" => {
                if source.uv.len() >= MAX_VERTICES {
                    return Err(too_large(format!("line {line}")));
                }
                let ([u, v, w, _], dimensions) = values(tokens, 1, 3, line)?;
                let uv = if dimensions == 3 && w != 0.0 {
                    None
                } else {
                    // OBJ is lower-left; native UV follows glTF. Reflect once
                    // at source precision, keeping tiled coordinates.
                    let v = if dimensions < 2 { 0.0 } else { v };
                    let uv = DVec2::new(u, 1.0 - v).as_vec2();
                    if !uv.is_finite() {
                        return Err(invalid(
                            line,
                            "texture coordinates must fit finite float32 UV",
                        ));
                    }
                    Some(uv)
                };
                source.uv.push(uv);
            }
            "vn" => {
                if source.normals.len() >= MAX_VERTICES {
                    return Err(too_large(format!("line {line}")));
                }
                let ([x, y, z, _], _) = values(tokens, 3, 3, line)?;
                let raw = DVec3::new(x, y, z);
                let max = raw.abs().max_element();
                if max == 0.0 {
                    return Err(invalid(line, "OBJ normal cannot be zero"));
                }
                let unit = raw.as_vec3();
                let unit = if unit.is_normalized() {
                    unit // Preserve float32 bits on our own OBJ round trip.
                } else {
                    DVec3::new(x / max, y / max, z / max).normalize().as_vec3()
                };
                source.normals.push(unit);
            }
            "o" | "g" | "usemtl" => {
                pending.finish(build, &group, &material)?;
                let label = data[command.len()..]
                    .trim()
                    .chars()
                    .take(64)
                    .collect::<String>();
                if command == "usemtl" {
                    if label.is_empty() {
                        return Err(invalid(line, "missing material name"));
                    }
                    material = label;
                    build.warning(
                        "External OBJ MTL files were not opened; OBJ uses a neutral material.",
                    );
                } else {
                    group = label;
                }
            }
            "mtllib" => {
                if tokens.next().is_none() {
                    return Err(invalid(line, "missing MTL name"));
                }
                build.warning(
                    "External OBJ MTL files were not opened; OBJ uses a neutral material.",
                );
            }
            "s" => group_number = smoothing(tokens, line)?,
            "f" => {
                face.clear();
                for token in tokens {
                    if face.len() == MAX_FACE {
                        return Err(error(
                            "import_limit",
                            format!("line {line}"),
                            "OBJ polygon exceeds 64 corners",
                        ));
                    }
                    face.push(corner(
                        token,
                        [
                            source.positions.len(),
                            source.uv.len(),
                            source.normals.len(),
                        ],
                        line,
                    )?);
                }
                if face.len() < 3 {
                    return Err(invalid(line, "face requires at least three corners"));
                }
                let smooth = group_number.map_or(Smoothing::Flat(line as u32), Smoothing::Group);
                pending.face(&face, &mut tris, smooth, &source, build, line)?;
                debug_assert!(pending.triangles <= MAX_TRIANGLES);
            }
            "p" | "l" | "curv" | "curv2" | "surf" | "vp" => {
                return Err(unsupported(
                    line,
                    "only polygonal faces are imported, not points, lines or free-form surfaces",
                ));
            }
            _ => return Err(unsupported(line, "unsupported OBJ directive")),
        }
    }
    pending.finish(build, &group, &material)
}
