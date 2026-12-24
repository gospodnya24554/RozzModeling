//! Smooth iso-contour biome clipping for the default procedural `Island`.
//! Instead of assigning each whole triangle to sand, coastal meadow, highland,
//! or rock by centroid (which creates sawtooth shoreline zig-zags), triangles
//! straddling `elevation = 0.049`, `ridge = 0.51`, or `elevation = 0.16` are
//! clipped with Sutherland-Hodgman polygon splitting in canonical vertex order.
//! Boundary vertices are deduplicated per biome zone so GLB/JSON exports stay
//! compact and adjacent triangles share identical cut points with zero cracks.
use super::{Mesh, Vertex};
use glam::Vec3;
use std::collections::HashMap;

const SAND_MAX_ELEV: f32 = 0.049;
const HIGHLAND_MIN_ELEV: f32 = 0.16;
const ROCK_MIN_RIDGE: f32 = 0.51;

#[derive(Clone, Copy)]
struct ClipVert {
    position: Vec3,
    normal: Vec3,
    elev: f32,
    ridge: f32,
}

impl ClipVert {
    fn from_vertex(v: Vertex, origin_y: f32, inv_height: f32) -> Self {
        let elev = (v.position.y - origin_y) * inv_height;
        let ridge = 0.67 * elev + 0.33 * (1.0 - v.normal.y);
        Self {
            position: v.position,
            normal: v.normal,
            elev,
            ridge,
        }
    }

    fn lerp(a: Self, b: Self, t: f32) -> Self {
        let normal = a.normal.lerp(b.normal, t).normalize_or(a.normal);
        Self {
            position: a.position.lerp(b.position, t),
            normal,
            elev: a.elev + (b.elev - a.elev) * t,
            ridge: a.ridge + (b.ridge - a.ridge) * t,
        }
    }

    fn to_vertex(self) -> Vertex {
        Vertex {
            position: self.position,
            normal: self.normal,
        }
    }

    fn key(self) -> ([u32; 3], [u32; 3]) {
        (
            self.position.to_array().map(|c| c.to_bits()),
            self.normal.to_array().map(|c| c.to_bits()),
        )
    }
}

/// Canonical lexicographic ordering ensures both triangles sharing an edge
/// compute the exact same floating-point intersection point.
fn canonical_cut(a: ClipVert, b: ClipVert, da: f32, db: f32) -> ClipVert {
    let ka = a.position.to_array().map(f32::to_bits);
    let kb = b.position.to_array().map(f32::to_bits);
    let (u, v, du, dv) = if ka <= kb {
        (a, b, da, db)
    } else {
        (b, a, db, da)
    };
    let denom = du - dv;
    let t = if denom.abs() > 1e-12 {
        (du / denom).clamp(0.0, 1.0)
    } else {
        0.5
    };
    ClipVert::lerp(u, v, t)
}

/// Split a convex polygon (<= 8 verts) into `(inside, outside)` where `inside`
/// satisfies `value(v) >= 0.0`.
fn split_poly(poly: &[ClipVert], val: impl Fn(ClipVert) -> f32) -> (Vec<ClipVert>, Vec<ClipVert>) {
    let mut inside = Vec::with_capacity(poly.len() + 1);
    let mut outside = Vec::with_capacity(poly.len() + 1);
    if poly.is_empty() {
        return (inside, outside);
    }
    let mut prev = poly[poly.len() - 1];
    let mut prev_d = val(prev);
    let mut prev_in = prev_d >= 0.0;
    for &curr in poly {
        let curr_d = val(curr);
        let curr_in = curr_d >= 0.0;
        if curr_in != prev_in {
            let cut = canonical_cut(prev, curr, prev_d, curr_d);
            inside.push(cut);
            outside.push(cut);
        }
        if curr_in {
            inside.push(curr);
        } else {
            outside.push(curr);
        }
        prev = curr;
        prev_d = curr_d;
        prev_in = curr_in;
    }
    (inside, outside)
}

type VertMap = HashMap<([u32; 3], [u32; 3]), u32>;

fn push_dedup(mesh: &mut Mesh, dedup: &mut VertMap, v: ClipVert) -> u32 {
    let k = v.key();
    if let Some(&idx) = dedup.get(&k) {
        return idx;
    }
    let idx = mesh.vertices.len() as u32;
    mesh.vertices.push(v.to_vertex());
    dedup.insert(k, idx);
    idx
}

fn emit_fan(mesh: &mut Mesh, dedup: &mut VertMap, poly: &[ClipVert]) {
    if poly.len() < 3 {
        return;
    }
    let v0 = poly[0];
    for i in 1..(poly.len() - 1) {
        let v1 = poly[i];
        let v2 = poly[i + 1];
        if (v1.position - v0.position)
            .cross(v2.position - v0.position)
            .length_squared()
            <= 1e-20
        {
            continue;
        }
        let a = push_dedup(mesh, dedup, v0);
        let b = push_dedup(mesh, dedup, v1);
        let c = push_dedup(mesh, dedup, v2);
        mesh.indices.extend_from_slice(&[a, b, c]);
    }
}

/// Partition an Island heightfield mesh into `[sand, coastal, highland, rock]`
/// with smooth iso-contour clipping on straddling triangles. Non-straddling
/// triangles reuse shared vertices via `remap`; clipped vertices are
/// deduplicated per zone to keep exported scenes compact.
pub(super) fn split_island_smooth(
    terrain: &Mesh,
    zones: &mut [Mesh; 4],
    remap: &mut [[u32; 4]],
    origin_y: f32,
    height: f32,
) {
    let inv_height = 1.0 / height;
    let mut dedup: [VertMap; 4] = std::array::from_fn(|_| HashMap::new());
    let classify = |v: ClipVert| {
        if v.elev < SAND_MAX_ELEV {
            0
        } else if v.ridge > ROCK_MIN_RIDGE {
            3
        } else if v.elev > HIGHLAND_MIN_ELEV {
            2
        } else {
            1
        }
    };
    let copy_whole = |f: &[u32; 3],
                      zone: usize,
                      zones: &mut [Mesh; 4],
                      remap: &mut [[u32; 4]],
                      dedup: &mut [VertMap; 4]| {
        let batch = &mut zones[zone];
        let map = &mut dedup[zone];
        for &j in f {
            let slot = &mut remap[j as usize][zone];
            if *slot == u32::MAX {
                let v = terrain.vertices[j as usize];
                let k = (
                    v.position.to_array().map(f32::to_bits),
                    v.normal.to_array().map(f32::to_bits),
                );
                let idx = if let Some(&existing) = map.get(&k) {
                    existing
                } else {
                    let next = batch.vertices.len() as u32;
                    batch.vertices.push(v);
                    map.insert(k, next);
                    next
                };
                *slot = idx;
            }
            batch.indices.push(*slot);
        }
    };

    for f in terrain.indices.as_chunks::<3>().0 {
        let cv =
            f.map(|j| ClipVert::from_vertex(terrain.vertices[j as usize], origin_y, inv_height));
        let z0 = classify(cv[0]);
        if classify(cv[1]) == z0 && classify(cv[2]) == z0 {
            copy_whole(f, z0, zones, remap, &mut dedup);
            continue;
        }
        // Cut 1: land (elev >= 0.049) vs sand (elev < 0.049).
        let (land, sand) = split_poly(&cv, |v| v.elev - SAND_MAX_ELEV);
        emit_fan(&mut zones[0], &mut dedup[0], &sand);
        if land.len() < 3 {
            continue;
        }
        // Cut 2: rock (ridge >= 0.51) vs vegetated land (ridge < 0.51).
        let (rock, veg) = split_poly(&land, |v| v.ridge - ROCK_MIN_RIDGE);
        emit_fan(&mut zones[3], &mut dedup[3], &rock);
        if veg.len() < 3 {
            continue;
        }
        // Cut 3: highland (elev >= 0.16) vs coastal meadow (elev < 0.16).
        let (high, low) = split_poly(&veg, |v| v.elev - HIGHLAND_MIN_ELEV);
        emit_fan(&mut zones[2], &mut dedup[2], &high);
        emit_fan(&mut zones[1], &mut dedup[1], &low);
    }
}
