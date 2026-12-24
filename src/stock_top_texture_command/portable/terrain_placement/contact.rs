//! Vertical contact on the actual finite indexed terrain triangles.
use crate::{error, scene::Mesh, Result, SceneError};
use glam::Vec3;

const XY: &str = "--x/--z";

#[derive(PartialEq)]
enum Support {
    Interior,
    Edge([[u32; 3]; 2]),
    Vertex([u32; 3]),
}

pub(super) struct Contact {
    pub(super) mesh: usize,
    pub(super) triangle: usize,
    pub(super) weights: [f64; 3],
    pub(super) y: f64,
    pub(super) matches: usize,
    support: Support,
}

pub(super) fn find(meshes: &[Mesh], x: f32, z: f32) -> Result<Contact> {
    let mut found: Option<Contact> = None;
    for (mesh, m) in meshes.iter().enumerate() {
        for (triangle, &[a, b, c]) in m.indices.as_chunks::<3>().0.iter().enumerate() {
            let p = [a, b, c].map(|i| m.vertices[i as usize].position);
            if !within_bounds(&p, x, z) {
                continue;
            }
            let area = edge(p[0], p[1], p[2].x, p[2].z);
            // Upward world-Y winding. A flat/overturned projection in the
            // queried region cannot certify a unique contact.
            if area <= 0. {
                return Err(ambiguous("terrain has a non-upward triangle at the query"));
            }
            let edges = [
                edge(p[1], p[2], x, z),
                edge(p[2], p[0], x, z),
                edge(p[0], p[1], x, z),
            ];
            if edges.iter().any(|e| *e < 0.) {
                continue; // Closed triangles, with no epsilon or projection/clamping.
            }
            let weights = edges.map(|e| e / area);
            let (support, y) = support_height(p, weights, x, z);
            if let Some(first) = &mut found {
                if support == Support::Interior
                    || first.support != support
                    || first.y.to_bits() != y.to_bits()
                {
                    return Err(ambiguous(
                        "more than one distinct terrain surface covers the query",
                    ));
                }
                first.matches += 1;
            } else {
                found = Some(Contact {
                    mesh,
                    triangle,
                    weights,
                    y,
                    matches: 1,
                    support,
                });
            }
        }
    }
    found.ok_or_else(|| {
        error(
            "terrain_placement_outside",
            XY,
            "the point is not on the selected finite terrain surface",
        )
    })
}

fn ambiguous(why: &'static str) -> SceneError {
    error("terrain_placement_ambiguous", XY, why)
}

fn within_bounds([a, b, c]: &[Vec3; 3], x: f32, z: f32) -> bool {
    x >= a.x.min(b.x).min(c.x)
        && x <= a.x.max(b.x).max(c.x)
        && z >= a.z.min(b.z).min(c.z)
        && z <= a.z.max(b.z).max(c.z)
}

// A positive determinant in this convention corresponds to upward Y winding.
// Each binary32 coordinate product is exact in binary64, even for the
// smallest f32 subnormals. Expand the six exact products with TwoSum to
// preserve the true zero/sign near a diagonal (no guessed tolerance).
// The magnitude used for interpolation is rounded to f64.
fn edge(a: Vec3, b: Vec3, x: f32, z: f32) -> f64 {
    let [ax, az, bx, bz, x, z] = [a.x, a.z, b.x, b.z, x, z].map(f64::from);
    let addends = [bz * x, -bz * ax, -az * x, -bx * z, bx * az, ax * z];
    let mut parts = [0.0; 6];
    let mut count = 0;
    for mut hi in addends {
        let mut keep = 0;
        for a in parts.into_iter().take(count) {
            let sum = hi + a;
            let virtual_a = sum - hi;
            let virtual_hi = sum - virtual_a;
            let error = (hi - virtual_hi) + (a - virtual_a);
            if error != 0.0 {
                parts[keep] = error;
                keep += 1;
            }
            hi = sum;
        }
        if hi != 0.0 || keep == 0 {
            parts[keep] = hi;
            keep += 1;
        }
        count = keep;
    }
    parts[..count].iter().sum()
}

fn words(v: Vec3) -> [u32; 3] {
    v.to_array().map(f32::to_bits)
}

fn support_height([a, b, c]: [Vec3; 3], [u, v, w]: [f64; 3], x: f32, z: f32) -> (Support, f64) {
    match [u == 0., v == 0., w == 0.] {
        [false, true, true] => (Support::Vertex(words(a)), f64::from(a.y)),
        [true, false, true] => (Support::Vertex(words(b)), f64::from(b.y)),
        [true, true, false] => (Support::Vertex(words(c)), f64::from(c.y)),
        [false, false, true] => edge_height(a, b, x, z),
        [false, true, false] => edge_height(c, a, x, z),
        [true, false, false] => edge_height(b, c, x, z),
        _ => {
            let [a, b, c] = [a.y, b.y, c.y].map(f64::from);
            (Support::Interior, a + (b - a) * v + (c - a) * w)
        }
    }
}

fn edge_height(a: Vec3, b: Vec3, x: f32, z: f32) -> (Support, f64) {
    let use_x = (f64::from(b.x) - f64::from(a.x)).abs() >= (f64::from(b.z) - f64::from(a.z)).abs();
    let coordinate = |p: Vec3| {
        if use_x {
            f64::from(p.x)
        } else {
            f64::from(p.z)
        }
    };
    // Same exact endpoints and operation ordering from either wound face.
    let (a, b) = if coordinate(a) < coordinate(b) {
        (a, b)
    } else {
        (b, a)
    };
    let p = f64::from(if use_x { x } else { z });
    let t = (p - coordinate(a)) / (coordinate(b) - coordinate(a));
    let [ay, by] = [a.y, b.y].map(f64::from);
    (Support::Edge([words(a), words(b)]), ay + (by - ay) * t)
}
