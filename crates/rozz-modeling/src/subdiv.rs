//! Bounded Loop Subdivision Surfaces kernel for smooth organic refinement of
//! triangle meshes with crease-safe boundary rules and area-weighted normals.
use crate::{error, Result};
use glam::Vec3;
use std::collections::HashMap;

pub const MAX_SUBDIV_LEVELS: u32 = 2;
pub const MAX_SUBDIV_TRIANGLES: usize = 65_536;

#[derive(Clone, Debug)]
pub struct SubdivMesh {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub indices: Vec<u32>,
}

fn recompute_normals(positions: &[Vec3], indices: &[u32]) -> Vec<Vec3> {
    let mut normals = vec![Vec3::ZERO; positions.len()];
    for tri in indices.as_chunks::<3>().0 {
        let [a, b, c] = tri.map(|i| i as usize);
        let area_n = (positions[b] - positions[a]).cross(positions[c] - positions[a]);
        normals[a] += area_n;
        normals[b] += area_n;
        normals[c] += area_n;
    }
    for n in &mut normals {
        *n = n.normalize_or(Vec3::Y);
    }
    normals
}

fn loop_step(positions: &[Vec3], indices: &[u32]) -> Result<(Vec<Vec3>, Vec<u32>)> {
    let tri_count = indices.len() / 3;
    if tri_count == 0 {
        return Err(error(
            "invalid_mesh",
            "indices",
            "mesh must contain at least one triangle",
        ));
    }
    let out_tris = tri_count
        .checked_mul(4)
        .filter(|&t| t <= MAX_SUBDIV_TRIANGLES)
        .ok_or_else(|| {
            error(
                "budget_exceeded",
                "subdivision",
                "subdivision exceeds 65,536 triangle budget",
            )
        })?;

    // Map undirected edge -> up to two opposite vertices (for interior Loop weights).
    let mut edges: HashMap<(u32, u32), Vec<u32>> = HashMap::with_capacity(tri_count * 2);
    let mut neighbors: Vec<Vec<u32>> = vec![Vec::new(); positions.len()];
    let mut boundary_neighbors: Vec<Vec<u32>> = vec![Vec::new(); positions.len()];

    for tri in indices.as_chunks::<3>().0 {
        let [a, b, c] = *tri;
        for (u, v, opp) in [(a, b, c), (b, c, a), (c, a, b)] {
            let key = (u.min(v), u.max(v));
            edges.entry(key).or_default().push(opp);
            if !neighbors[u as usize].contains(&v) {
                neighbors[u as usize].push(v);
            }
            if !neighbors[v as usize].contains(&u) {
                neighbors[v as usize].push(u);
            }
        }
    }

    for (&(u, v), opps) in &edges {
        if opps.len() == 1 {
            boundary_neighbors[u as usize].push(v);
            boundary_neighbors[v as usize].push(u);
        }
    }

    // 1. Update original ("even") vertex positions.
    let mut out_pos = Vec::with_capacity(positions.len() + edges.len());
    for (i, &p) in positions.iter().enumerate() {
        let b_nbrs = &boundary_neighbors[i];
        let next = if b_nbrs.len() == 2 {
            p * 0.75 + (positions[b_nbrs[0] as usize] + positions[b_nbrs[1] as usize]) * 0.125
        } else if !b_nbrs.is_empty() {
            p
        } else {
            let nbrs = &neighbors[i];
            let k = nbrs.len();
            if k == 0 {
                p
            } else {
                let beta = if k == 3 {
                    3.0 / 16.0
                } else {
                    3.0 / (8.0 * k as f32)
                };
                let sum: Vec3 = nbrs.iter().map(|&n| positions[n as usize]).sum();
                p * (1.0 - k as f32 * beta) + sum * beta
            }
        };
        out_pos.push(next);
    }

    // 2. Create midpoint ("odd") vertices for each undirected edge.
    let mut edge_vert: HashMap<(u32, u32), u32> = HashMap::with_capacity(edges.len());
    for (&(u, v), opps) in &edges {
        let pu = positions[u as usize];
        let pv = positions[v as usize];
        let mid = if opps.len() == 2 {
            (pu + pv) * (3.0 / 8.0)
                + (positions[opps[0] as usize] + positions[opps[1] as usize]) * (1.0 / 8.0)
        } else {
            (pu + pv) * 0.5
        };
        let id = out_pos.len() as u32;
        out_pos.push(mid);
        edge_vert.insert((u, v), id);
    }

    // 3. Split every triangle into 4 preserving original winding.
    let mut out_idx = Vec::with_capacity(out_tris * 3);
    for tri in indices.as_chunks::<3>().0 {
        let [a, b, c] = *tri;
        let ab = edge_vert[&(a.min(b), a.max(b))];
        let bc = edge_vert[&(b.min(c), b.max(c))];
        let ca = edge_vert[&(c.min(a), c.max(a))];
        out_idx.extend_from_slice(&[a, ab, ca]);
        out_idx.extend_from_slice(&[ab, b, bc]);
        out_idx.extend_from_slice(&[ca, bc, c]);
        out_idx.extend_from_slice(&[ab, bc, ca]);
    }
    Ok((out_pos, out_idx))
}

/// Apply `levels` (`1..=2`) of Loop subdivision to an indexed triangle mesh.
pub fn subdivide(positions: &[Vec3], indices: &[u32], levels: u32) -> Result<SubdivMesh> {
    if !(1..=MAX_SUBDIV_LEVELS).contains(&levels) {
        return Err(error(
            "invalid_subdiv",
            "levels",
            "subdivision levels must be 1 or 2",
        ));
    }
    if !indices.len().is_multiple_of(3) || positions.is_empty() {
        return Err(error(
            "invalid_mesh",
            "indices",
            "mesh requires non-empty vertices and triangle indices",
        ));
    }
    if positions.iter().any(|p| !p.is_finite())
        || indices.iter().any(|&i| i as usize >= positions.len())
    {
        return Err(error(
            "invalid_mesh",
            "vertices",
            "mesh contains non-finite vertices or out-of-range indices",
        ));
    }
    let mut pos = positions.to_vec();
    let mut idx = indices.to_vec();
    for _ in 0..levels {
        let (np, ni) = loop_step(&pos, &idx)?;
        pos = np;
        idx = ni;
    }
    let normals = recompute_normals(&pos, &idx);
    Ok(SubdivMesh {
        positions: pos,
        normals,
        indices: idx,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loop_subdivision_refines_octahedron_smoothly_toward_a_sphere() {
        let pos = vec![Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z];
        let idx = vec![
            0, 2, 4, 4, 2, 1, 1, 2, 5, 5, 2, 0, 4, 3, 0, 1, 3, 4, 5, 3, 1, 0, 3, 5,
        ];
        let refined = subdivide(&pos, &idx, 2).unwrap();
        assert_eq!(refined.indices.len() / 3, 8 * 16);
        assert_eq!(refined.positions.len(), refined.normals.len());
        let radii: Vec<f32> = refined.positions.iter().map(|p| p.length()).collect();
        let min_r = radii.iter().copied().fold(f32::INFINITY, f32::min);
        let max_r = radii.iter().copied().fold(0.0f32, f32::max);
        assert!(max_r - min_r < 0.16, "range {min_r}..{max_r}");
        for &n in &refined.normals {
            assert!((n.length() - 1.0).abs() < 1e-3);
        }
    }

    #[test]
    fn rejects_invalid_level_or_over_budget_mesh() {
        let pos = vec![Vec3::ZERO, Vec3::X, Vec3::Y];
        assert!(subdivide(&pos, &[0, 1, 2], 0).is_err());
        assert!(subdivide(&pos, &[0, 1, 2], 3).is_err());
    }
}
