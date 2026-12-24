//! Volume-preserving Taubin smoothing (`lambda`/`mu` Laplacian fairing) for
//! SDF and sculpted triangle meshes, plus unit-length area-weighted normals.
use glam::Vec3;

const LAMBDA: f32 = 0.50;
const MU: f32 = -0.53;
const MAX_ITERS: u32 = 16;

fn laplacian_pass(positions: &mut [Vec3], indices: &[u32], factor: f32) {
    let n = positions.len();
    let mut sum = vec![Vec3::ZERO; n];
    let mut count = vec![0u32; n];
    for tri in indices.as_chunks::<3>().0 {
        let [a, b, c] = tri.map(|i| i as usize);
        if a >= n || b >= n || c >= n {
            continue;
        }
        sum[a] += positions[b] + positions[c];
        sum[b] += positions[c] + positions[a];
        sum[c] += positions[a] + positions[b];
        count[a] += 2;
        count[b] += 2;
        count[c] += 2;
    }
    let snapshot = positions.to_vec();
    for i in 0..n {
        if count[i] > 0 {
            let avg = sum[i] / count[i] as f32;
            positions[i] = snapshot[i] + (avg - snapshot[i]) * factor;
        }
    }
}

/// Apply `iters` (clamped to `0..=16`) Taubin smoothing cycles without shrinkage.
pub fn taubin_smooth(positions: &mut [Vec3], indices: &[u32], iters: u32) {
    let iters = iters.min(MAX_ITERS);
    for _ in 0..iters {
        laplacian_pass(positions, indices, LAMBDA);
        laplacian_pass(positions, indices, MU);
    }
}

/// Compute smooth area-weighted unit vertex normals.
pub fn smooth_normals(positions: &[Vec3], indices: &[u32]) -> Vec<Vec3> {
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

/// Optional Loop subdivision followed by volume-preserving Taubin fairing and
/// smooth unit normal recomputation (§6 remesh pipeline).
pub fn remesh_smooth(
    positions: &[Vec3],
    indices: &[u32],
    subdiv_levels: u32,
    smooth_iters: u32,
) -> crate::Result<crate::SubdivMesh> {
    let (mut pos, idx) = if subdiv_levels > 0 {
        let r = crate::subdiv::subdivide(positions, indices, subdiv_levels)?;
        (r.positions, r.indices)
    } else {
        if positions.is_empty() || !indices.len().is_multiple_of(3) {
            return Err(crate::error(
                "invalid_mesh",
                "indices",
                "mesh requires non-empty vertices and triangle indices",
            ));
        }
        (positions.to_vec(), indices.to_vec())
    };
    if smooth_iters > 0 {
        taubin_smooth(&mut pos, &idx, smooth_iters);
    }
    let normals = smooth_normals(&pos, &idx);
    Ok(crate::SubdivMesh {
        positions: pos,
        normals,
        indices: idx,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signed_volume(positions: &[Vec3], indices: &[u32]) -> f32 {
        let mut vol = 0.0f32;
        for tri in indices.as_chunks::<3>().0 {
            let [a, b, c] = tri.map(|i| positions[i as usize]);
            vol += a.dot(b.cross(c)) / 6.0;
        }
        vol.abs()
    }

    #[test]
    fn taubin_smoothing_preserves_volume_and_reduces_spike_noise() {
        let base_pos = vec![Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z];
        let base_idx = vec![
            0, 2, 4, 4, 2, 1, 1, 2, 5, 5, 2, 0, 4, 3, 0, 1, 3, 4, 5, 3, 1, 0, 3, 5,
        ];
        let mut refined = crate::subdiv::subdivide(&base_pos, &base_idx, 2).unwrap();
        let orig_x = refined.positions[0].x;
        refined.positions[0].x += 0.25; // inject localized spike noise
        let v_before = signed_volume(&refined.positions, &refined.indices);
        taubin_smooth(&mut refined.positions, &refined.indices, 4);
        let v_after = signed_volume(&refined.positions, &refined.indices);
        assert!(refined.positions[0].x < orig_x + 0.20, "spike should relax");
        assert!(
            ((v_after - v_before) / v_before).abs() < 0.05,
            "volume drift {} -> {}",
            v_before,
            v_after
        );
        let normals = smooth_normals(&refined.positions, &refined.indices);
        assert!(normals.iter().all(|n| (n.length() - 1.0).abs() < 1e-3));
    }
}
