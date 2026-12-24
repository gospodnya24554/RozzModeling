//! One Loop refinement of an oriented indexed triangular two-manifold.
//! No welding, triangulation, attributes, or relocation of the saved source.
use super::{error, static_mesh, Checked, Mesh, Placement, SceneError};
use glam::{DVec3, Vec3};

const MAX_FACES: usize = 16_384;
const NONE: u32 = u32::MAX;

fn budget_error(path: &str) -> SceneError {
    error(
        "budget_exceeded",
        path,
        "Loop source is limited to 16384 triangles",
    )
}

fn topology_error(path: &str, message: &'static str) -> SceneError {
    error("loop_subdivide_topology", path, message)
}

fn precision_error(path: &str, message: &'static str) -> SceneError {
    error("loop_subdivide_precision", path, message)
}

/// The Scene aggregates these bounds before allocating any Loop output or
/// adjacency. Each input corner can contribute at most one unique edge.
pub(super) fn bounds(positions: &[Vec3], indices: &[u32], path: &str) -> Checked<(usize, usize)> {
    let faces = indices.len() / 3;
    if !(3..=indices.len()).contains(&positions.len())
        || faces == 0
        || !indices.len().is_multiple_of(3)
    {
        return Err(topology_error(
            path,
            "expected complete indexed triangles with no unused positions",
        ));
    }
    if faces > MAX_FACES {
        return Err(budget_error(path));
    }
    let vertices = positions
        .len()
        .checked_add(indices.len())
        .ok_or_else(|| budget_error(path))?;
    let triangles = faces.checked_mul(4).ok_or_else(|| budget_error(path))?;
    Ok((vertices, triangles))
}

#[derive(Clone, Copy)]
struct EdgeUse {
    endpoints: [u32; 2],
    /// A corner numbered by its offset in the source index array, from->next.
    corner: u32,
}

fn next(corner: u32) -> u32 {
    let local = corner % 3;
    corner - local + (local + 1) % 3
}

fn prev(corner: u32) -> u32 {
    next(next(corner))
}

/// Connected face corners at each vertex. Crossing a paired directed edge
/// joins its two faces at both endpoints; one connected fan is required.
/// Negative values encode root size; other values are parent corner IDs.
struct Fans(Vec<i32>);

impl Fans {
    fn root(&mut self, corner: u32) -> u32 {
        let mut i = corner as usize;
        while self.0[i] >= 0 {
            let parent = self.0[i] as usize;
            if self.0[parent] >= 0 {
                self.0[i] = self.0[parent];
            }
            i = self.0[i] as usize;
        }
        i as u32
    }

    fn join(&mut self, a: u32, b: u32) {
        let (mut a, mut b) = (self.root(a) as usize, self.root(b) as usize);
        if a != b {
            if self.0[a] > self.0[b] {
                std::mem::swap(&mut a, &mut b);
            }
            self.0[a] += self.0[b];
            self.0[b] = a as i32;
        }
    }
}

#[derive(Clone, Copy)]
struct Ring {
    sum: DVec3,
    boundary: [u32; 2],
    degree: u32,
    fan: u32,
}

impl Ring {
    const EMPTY: Self = Self {
        sum: DVec3::ZERO,
        boundary: [NONE; 2],
        degree: 0,
        fan: NONE,
    };
}

fn usable_triangle([a, b, c]: [Vec3; 3]) -> bool {
    let area_sq = (b - a).cross(c - a).length_squared();
    area_sq.is_finite() && area_sq >= 1e-24
}

pub(super) fn build(
    placement: &Placement,
    positions: &[Vec3],
    indices: &[u32],
    path: &str,
) -> Checked<Mesh> {
    let (_, triangles) = bounds(positions, indices, path)?;
    let v = positions.len();
    for (i, p) in positions.iter().enumerate() {
        if !p.is_finite() || p.abs().max_element() > 8192. {
            return Err(error(
                "invalid_range",
                &format!("{path}.source.positions[{i}]"),
                "mesh position outside -8192..=8192",
            ));
        }
    }
    let mut uses = Vec::with_capacity(indices.len());
    for (f, &face) in indices.as_chunks::<3>().0.iter().enumerate() {
        let [a, b, c] = face;
        if face.iter().any(|&i| i as usize >= v) || a == b || b == c || c == a {
            return Err(topology_error(
                path,
                "triangle repeats a corner or references an absent position",
            ));
        }
        if !usable_triangle(face.map(|i| positions[i as usize])) {
            return Err(precision_error(
                path,
                "a source triangle is degenerate in local f32 geometry",
            ));
        }
        for (local, (a, b)) in [(a, b), (b, c), (c, a)].into_iter().enumerate() {
            uses.push(EdgeUse {
                endpoints: [a.min(b), a.max(b)],
                corner: (f * 3 + local) as u32,
            });
        }
    }
    uses.sort_unstable_by_key(|e| (e.endpoints, e.corner));
    let groups = || uses.chunk_by(|a, b| a.endpoints == b.endpoints);
    let mut fans = Fans(vec![-1; indices.len()]);
    let mut rings = vec![Ring::EMPTY; v];
    let mut child_edges = vec![0; indices.len()];
    let mut edge_count = 0;
    let idx = |corner: u32| indices[corner as usize];
    let p64 = |i: u32| positions[i as usize].as_dvec3();
    for (edge_index, group) in groups().enumerate() {
        let boundary = match group {
            [_] => true,
            [a, b] => {
                if idx(prev(a.corner)) == idx(prev(b.corner)) {
                    return Err(topology_error(path, "duplicate indexed triangle"));
                }
                if idx(a.corner) == idx(b.corner) {
                    return Err(topology_error(
                        path,
                        "interior edge requires opposite source winding",
                    ));
                }
                fans.join(a.corner, next(b.corner));
                fans.join(next(a.corner), b.corner);
                false
            }
            _ => {
                return Err(topology_error(
                    path,
                    "more than two source faces use one indexed edge",
                ))
            }
        };
        let [a, b] = group[0].endpoints;
        for (vertex, neighbor) in [(a, b), (b, a)] {
            let ring = &mut rings[vertex as usize];
            ring.degree += 1;
            ring.sum += p64(neighbor);
            if boundary {
                let slot = ring
                    .boundary
                    .iter_mut()
                    .find(|row| **row == NONE)
                    .ok_or_else(|| {
                        topology_error(path, "a source vertex has more than two boundary neighbors")
                    })?;
                *slot = neighbor;
            }
        }
        for row in group {
            child_edges[row.corner as usize] = (v + edge_index) as u32;
        }
        edge_count += 1;
    }
    for (corner, &vertex) in indices.iter().enumerate() {
        let fan = fans.root(corner as u32);
        let ring = &mut rings[vertex as usize];
        if ring.fan != NONE && ring.fan != fan {
            return Err(topology_error(
                path,
                "source faces at an indexed vertex must form one connected fan",
            ));
        }
        ring.fan = fan;
    }
    drop(fans);
    if rings.iter().any(|r| {
        r.fan == NONE
            || (r.boundary[0] == NONE && r.degree < 3)
            || (r.boundary[0] != NONE && r.boundary[1] == NONE)
    }) {
        return Err(topology_error(
            path,
            "expected referenced vertices with a closed ring or two boundary ends",
        ));
    }
    // The corresponding plain Mesh must also open at this placement. This
    // temporary coarse mesh is freed before the output mesh is allocated.
    static_mesh(
        placement,
        positions,
        indices,
        &[],
        &[],
        &format!("{path}.source"),
    )
    .map_err(|e| error("loop_subdivide_precision", &e.path, e.message))?;

    let mut mesh = Mesh::with_capacity(placement.material, v + edge_count, triangles);
    for (&old, ring) in positions.iter().zip(&rings) {
        let old = old.as_dvec3();
        let [left, right] = ring.boundary;
        let local = if left != NONE {
            old * 0.75 + (p64(left) + p64(right)) * 0.125
        } else {
            let n = f64::from(ring.degree);
            let cosine = (std::f64::consts::TAU / n).cos();
            let q = 0.375 + 0.25 * cosine;
            let beta = (0.625 - q * q) / n;
            old * (1. - n * beta) + ring.sum * beta
        };
        mesh.push(local.as_vec3(), Vec3::ZERO);
    }
    for group in groups() {
        let [a, b] = group[0].endpoints.map(p64);
        let local = match group {
            [p, q] => {
                (a + b) * 0.375 + (p64(idx(prev(p.corner))) + p64(idx(prev(q.corner)))) * 0.125
            }
            _ => (a + b) * 0.5,
        };
        mesh.push(local.as_vec3(), Vec3::ZERO);
    }
    for (&[a, b, c], &[ab, bc, ca]) in indices
        .as_chunks::<3>()
        .0
        .iter()
        .zip(child_edges.as_chunks::<3>().0)
    {
        mesh.indices
            .extend([a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca]);
    }
    drop((rings, child_edges, uses));
    if mesh
        .indices
        .as_chunks::<3>()
        .0
        .iter()
        .any(|tri| !usable_triangle(tri.map(|i| mesh.vertices[i as usize].position)))
    {
        return Err(precision_error(
            path,
            "Loop collapses a local f32 child triangle",
        ));
    }
    for vertex in &mut mesh.vertices {
        // Match a freshly authored direct Mesh of the local f32 oracle.
        let local = vertex.position;
        vertex.position = placement.position + local;
    }
    mesh.smooth_normals(path)
        .map_err(|e| error("loop_subdivide_precision", &e.path, e.message))?;
    if mesh
        .vertices
        .iter()
        .any(|v| !v.position.is_finite() || !v.normal.is_normalized())
    {
        return Err(precision_error(
            path,
            "Loop generated a nonfinite position or non-unit normal",
        ));
    }
    Ok(mesh)
}

#[cfg(test)]
#[path = "scene_loop_subdivision_tests.rs"]
mod tests;
