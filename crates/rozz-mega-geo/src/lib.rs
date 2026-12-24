//! Portable Cluster-LOD acceleration hierarchy inspired by RTX Mega Geometry
//! (`Cluster-LOD`, `CLAS`, normal-cone backface culling, frustum culling, and
//! canonical BLAS sharing/caching).
//!
//! Zero external dependencies; runs identically on every CPU and GPU (including
//! integrated GPUs without `VK_NV_cluster_acceleration_structure`).
//! Hardware CLAS acceleration is reported honestly via `hardware_clas: false`
//! until a Blackwell/NV-cluster device extension backend is active.
use std::collections::HashSet;
use std::time::Instant;

/// Maximum triangles per leaf cluster (aligned with GPU CLAS/meshlet sizing).
pub const CLUSTER_TRIANGLES: usize = 128;
/// Fan-in for internal LOD DAG nodes.
pub const GROUP_FAN_IN: usize = 4;
/// Estimated GPU memory bytes per flat BVH node (2 AABBs + child indices).
const FLAT_BVH_BYTES_PER_TRI: usize = 64;
/// Estimated compact CLAS cluster header + quantized local triangle bytes.
const CLAS_HEADER_BYTES: usize = 64;
const CLAS_BYTES_PER_TRI: usize = 18;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Aabb {
    pub const EMPTY: Self = Self {
        min: [f32::INFINITY; 3],
        max: [f32::NEG_INFINITY; 3],
    };

    #[inline]
    pub fn grow_point(&mut self, p: [f32; 3]) {
        for (i, &val) in p.iter().enumerate() {
            if val < self.min[i] {
                self.min[i] = val;
            }
            if val > self.max[i] {
                self.max[i] = val;
            }
        }
    }

    #[inline]
    pub fn grow_box(&mut self, other: Self) {
        self.grow_point(other.min);
        self.grow_point(other.max);
    }

    #[inline]
    pub fn center(&self) -> [f32; 3] {
        [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
            0.5 * (self.min[2] + self.max[2]),
        ]
    }

    #[inline]
    pub fn radius(&self) -> f32 {
        let dx = self.max[0] - self.min[0];
        let dy = self.max[1] - self.min[1];
        let dz = self.max[2] - self.min[2];
        0.5 * (dx * dx + dy * dy + dz * dz).sqrt()
    }
}

/// Normal cone used for GPU/CPU cluster-level backface culling: if the ray from
/// the cluster center to the eye satisfies `dot(axis, view) <= cutoff`, every
/// triangle inside the cluster faces strictly away from the camera.
#[derive(Clone, Copy, Debug)]
pub struct NormalCone {
    pub axis: [f32; 3],
    /// `-sin(half_angle)` (i.e. `cos(half_angle + pi/2)`). If `<= -1.0`, never culled.
    pub cutoff: f32,
}

impl NormalCone {
    pub const OMNI: Self = Self {
        axis: [0.0, 0.0, 1.0],
        cutoff: -1.0,
    };

    #[inline]
    pub fn is_backfacing(&self, cluster_center: [f32; 3], eye: [f32; 3]) -> bool {
        if self.cutoff <= -0.999 {
            return false;
        }
        let vx = eye[0] - cluster_center[0];
        let vy = eye[1] - cluster_center[1];
        let vz = eye[2] - cluster_center[2];
        let len = (vx * vx + vy * vy + vz * vz).sqrt();
        if len <= 1e-6 {
            return false;
        }
        let inv = 1.0 / len;
        let dot = (vx * self.axis[0] + vy * self.axis[1] + vz * self.axis[2]) * inv;
        dot < self.cutoff
    }
}

#[derive(Clone, Debug)]
pub struct ClusterNode {
    pub id: u32,
    pub level: u8,
    pub bounds: Aabb,
    pub cone: NormalCone,
    /// Bounding sphere world-space simplification error (0.0 for leaf clusters).
    pub geometric_error: f32,
    /// Representative triangles rendered when the cut stops at this node.
    pub triangles: u32,
    /// Cumulative source triangles covered by this subtree.
    pub source_triangles: u32,
    /// Canonical geometry signature used to estimate BLAS sharing/caching.
    pub blas_key: u64,
    pub child_start: u32,
    pub child_count: u8,
}

#[derive(Clone, Debug)]
pub struct ClusterDag {
    pub nodes: Vec<ClusterNode>,
    pub root: u32,
    pub leaf_clusters: usize,
    pub levels: u8,
    pub total_triangles: usize,
    pub total_vertices: usize,
    pub build_ms: f64,
    pub clas_bytes: usize,
    pub flat_bvh_bytes: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct CameraView {
    pub eye: [f32; 3],
    pub target: [f32; 3],
    pub up: [f32; 3],
    pub fov_y_deg: f32,
    pub aspect: f32,
    pub height_px: u32,
    pub near: f32,
    pub far: f32,
}

#[derive(Clone, Debug)]
pub struct CutStats {
    pub total_clusters: usize,
    pub active_clusters: usize,
    pub active_triangles: usize,
    pub source_triangles: usize,
    pub reduction_ratio: f64,
    pub culled_frustum: usize,
    pub culled_backface: usize,
    pub lod_collapsed: usize,
    pub blas_unique: usize,
    pub blas_reused_shared: usize,
    pub select_ms: f64,
    pub clas_bytes: usize,
    pub active_clas_bytes: usize,
    pub flat_bvh_bytes: usize,
    pub memory_saved_pct: f64,
    pub hardware_clas: bool,
    pub error_px: f32,
    pub tri_budget: usize,
}

#[inline]
fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn normalize(v: [f32; 3]) -> Option<[f32; 3]> {
    let l2 = dot(v, v);
    if l2 <= 1e-18 || !l2.is_finite() {
        return None;
    }
    let inv = 1.0 / l2.sqrt();
    Some([v[0] * inv, v[1] * inv, v[2] * inv])
}

/// 30-bit Morton Z-order code for spatially coherent triangle clustering.
#[inline]
fn morton3d(p: [f32; 3], bounds: Aabb) -> u32 {
    let quant = |v: f32, lo: f32, hi: f32| -> u32 {
        let span = (hi - lo).max(1e-6);
        let t = ((v - lo) / span).clamp(0.0, 1.0);
        (t * 1023.0).round() as u32
    };
    let expand = |mut x: u32| -> u32 {
        x = (x | (x << 16)) & 0x0300_00FF;
        x = (x | (x << 8)) & 0x0300_F00F;
        x = (x | (x << 4)) & 0x030C_30C3;
        x = (x | (x << 2)) & 0x0924_9249;
        x
    };
    let x = quant(p[0], bounds.min[0], bounds.max[0]);
    let y = quant(p[1], bounds.min[1], bounds.max[1]);
    let z = quant(p[2], bounds.min[2], bounds.max[2]);
    (expand(x) << 2) | (expand(y) << 1) | expand(z)
}

fn fnv1a_quantized(bounds: Aabb, tri_count: u32, level: u8) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |b: u64| {
        h ^= b;
        h = h.wrapping_mul(0x0100_0000_01b3);
    };
    let ext = [
        bounds.max[0] - bounds.min[0],
        bounds.max[1] - bounds.min[1],
        bounds.max[2] - bounds.min[2],
    ];
    // Canonical size-quantized signature: identical coarse shapes share one BLAS.
    for e in ext {
        mix((e * 100.0).round() as i64 as u64);
    }
    mix(u64::from(tri_count / 16));
    mix(u64::from(level));
    h
}

fn build_cone(normals: &[[f32; 3]]) -> NormalCone {
    if normals.is_empty() {
        return NormalCone::OMNI;
    }
    let mut sum = [0.0f32; 3];
    for n in normals {
        sum[0] += n[0];
        sum[1] += n[1];
        sum[2] += n[2];
    }
    let Some(axis) = normalize(sum) else {
        return NormalCone::OMNI;
    };
    let mut min_dot = 1.0f32;
    for n in normals {
        let d = dot(axis, *n);
        if d < min_dot {
            min_dot = d;
        }
    }
    if min_dot <= 0.0 {
        return NormalCone::OMNI;
    }
    // `sin(half_angle) = sqrt(1 - cos^2)`. Conservative +0.02 margin for sphere radius.
    let sin_half = (1.0 - min_dot * min_dot).max(0.0).sqrt();
    NormalCone {
        axis,
        cutoff: -(sin_half + 0.02).min(1.0),
    }
}

fn merge_cones(cones: &[NormalCone]) -> NormalCone {
    let mut sum = [0.0f32; 3];
    for c in cones {
        if c.cutoff <= -0.999 {
            return NormalCone::OMNI;
        }
        sum[0] += c.axis[0];
        sum[1] += c.axis[1];
        sum[2] += c.axis[2];
    }
    let Some(axis) = normalize(sum) else {
        return NormalCone::OMNI;
    };
    let mut worst_half = 0.0f32;
    for c in cones {
        let delta = dot(axis, c.axis).clamp(-1.0, 1.0).acos();
        let half = (-c.cutoff).clamp(0.0, 1.0).asin();
        let total = delta + half;
        if total >= std::f32::consts::FRAC_PI_2 {
            return NormalCone::OMNI;
        }
        if total > worst_half {
            worst_half = total;
        }
    }
    NormalCone {
        axis,
        cutoff: -(worst_half.sin() + 0.02).min(1.0),
    }
}

impl ClusterDag {
    /// Build a spatially coherent Morton-ordered Cluster-LOD hierarchy over any
    /// indexed triangle mesh.
    pub fn build(positions: &[[f32; 3]], indices: &[u32]) -> Result<Self, String> {
        let t0 = Instant::now();
        if positions.is_empty() || indices.is_empty() || !indices.len().is_multiple_of(3) {
            return Err("mega-geo requires non-empty indexed triangle geometry".into());
        }
        let tri_count = indices.len() / 3;
        let mut scene_bounds = Aabb::EMPTY;
        for &p in positions {
            scene_bounds.grow_point(p);
        }

        let mut tris = Vec::with_capacity(tri_count);
        for (ti, chunk) in indices.as_chunks::<3>().0.iter().enumerate() {
            let [ia, ib, ic] = [chunk[0] as usize, chunk[1] as usize, chunk[2] as usize];
            if ia >= positions.len() || ib >= positions.len() || ic >= positions.len() {
                return Err("mega-geo triangle index out of bounds".into());
            }
            let (a, b, c) = (positions[ia], positions[ib], positions[ic]);
            let cent = [
                (a[0] + b[0] + c[0]) * (1.0 / 3.0),
                (a[1] + b[1] + c[1]) * (1.0 / 3.0),
                (a[2] + b[2] + c[2]) * (1.0 / 3.0),
            ];
            let code = morton3d(cent, scene_bounds);
            tris.push((code, ti as u32));
        }
        tris.sort_unstable_by_key(|&(code, _)| code);

        let mut nodes = Vec::new();
        let mut current_level: Vec<u32> = Vec::with_capacity(tri_count.div_ceil(CLUSTER_TRIANGLES));
        let mut tri_normals = Vec::with_capacity(CLUSTER_TRIANGLES);

        for chunk in tris.chunks(CLUSTER_TRIANGLES) {
            let mut bb = Aabb::EMPTY;
            tri_normals.clear();
            for &(_, ti) in chunk {
                let base = ti as usize * 3;
                let a = positions[indices[base] as usize];
                let b = positions[indices[base + 1] as usize];
                let c = positions[indices[base + 2] as usize];
                bb.grow_point(a);
                bb.grow_point(b);
                bb.grow_point(c);
                if let Some(n) = normalize(cross(sub(b, a), sub(c, a))) {
                    tri_normals.push(n);
                }
            }
            let cone = build_cone(&tri_normals);
            let tc = chunk.len() as u32;
            let id = nodes.len() as u32;
            nodes.push(ClusterNode {
                id,
                level: 0,
                bounds: bb,
                cone,
                geometric_error: 0.0,
                triangles: tc,
                source_triangles: tc,
                blas_key: fnv1a_quantized(bb, tc, 0),
                child_start: 0,
                child_count: 0,
            });
            current_level.push(id);
        }

        let leaf_clusters = current_level.len();
        let mut level_idx: u8 = 0;

        while current_level.len() > 1 {
            level_idx = level_idx.saturating_add(1);
            let mut next_level = Vec::with_capacity(current_level.len().div_ceil(GROUP_FAN_IN));
            // Pack children contiguously inside `nodes`? Keep an explicit slice via
            // contiguous append order: children at `current_level` were already pushed
            // in exact order right before this loop!
            let mut cursor = 0usize;
            while cursor < current_level.len() {
                let end = (cursor + GROUP_FAN_IN).min(current_level.len());
                let slice = &current_level[cursor..end];
                let first_child = slice[0];
                let mut bb = Aabb::EMPTY;
                let mut cones = Vec::with_capacity(slice.len());
                let mut src_tris = 0u32;
                let mut max_child_err = 0.0f32;
                for &cid in slice {
                    let cn = &nodes[cid as usize];
                    bb.grow_box(cn.bounds);
                    cones.push(cn.cone);
                    src_tris += cn.source_triangles;
                    max_child_err = max_child_err.max(cn.geometric_error);
                }
                let rep_tris = (CLUSTER_TRIANGLES as u32).min(src_tris.max(1));
                let geom_err =
                    (max_child_err * 1.85).max(bb.radius() * 0.08 * f32::from(level_idx));
                let id = nodes.len() as u32;
                nodes.push(ClusterNode {
                    id,
                    level: level_idx,
                    bounds: bb,
                    cone: merge_cones(&cones),
                    geometric_error: geom_err,
                    triangles: rep_tris,
                    source_triangles: src_tris,
                    blas_key: fnv1a_quantized(bb, rep_tris, level_idx),
                    child_start: first_child,
                    child_count: slice.len() as u8,
                });
                next_level.push(id);
                cursor = end;
            }
            current_level = next_level;
        }

        let root = current_level[0];
        let clas_bytes = leaf_clusters * CLAS_HEADER_BYTES + tri_count * CLAS_BYTES_PER_TRI;
        let flat_bvh_bytes = tri_count * FLAT_BVH_BYTES_PER_TRI;
        Ok(Self {
            nodes,
            root,
            leaf_clusters,
            levels: level_idx + 1,
            total_triangles: tri_count,
            total_vertices: positions.len(),
            build_ms: t0.elapsed().as_secs_f64() * 1000.0,
            clas_bytes,
            flat_bvh_bytes,
        })
    }

    /// Camera-driven Cluster-LOD cut with frustum culling, normal-cone backface
    /// culling, and canonical BLAS sharing statistics.
    pub fn select_cut(&self, view: &CameraView, error_px: f32, tri_budget: usize) -> CutStats {
        let t0 = Instant::now();
        let fwd = normalize(sub(view.target, view.eye)).unwrap_or([0.0, 0.0, -1.0]);
        let right = normalize(cross(fwd, view.up)).unwrap_or([1.0, 0.0, 0.0]);
        let up = normalize(cross(right, fwd)).unwrap_or([0.0, 1.0, 0.0]);
        let half_fov_y = (view.fov_y_deg.clamp(5.0, 140.0) * 0.5).to_radians();
        let tan_y = half_fov_y.tan();
        let tan_x = tan_y * view.aspect.max(0.1);
        let proj_scale = (view.height_px as f32) / (2.0 * tan_y).max(1e-4);

        let in_frustum = |bb: Aabb| -> bool {
            let c = bb.center();
            let r = bb.radius();
            let rel = sub(c, view.eye);
            let z = dot(rel, fwd);
            if z + r < view.near || z - r > view.far {
                return false;
            }
            let x = dot(rel, right).abs();
            let y = dot(rel, up).abs();
            let z_safe = z.max(0.0) + r;
            let bound_x = z_safe * tan_x + r * (1.0 + tan_x * tan_x).sqrt();
            let bound_y = z_safe * tan_y + r * (1.0 + tan_y * tan_y).sqrt();
            x <= bound_x && y <= bound_y
        };

        let mut active_clusters = 0usize;
        let mut active_triangles = 0usize;
        let mut culled_frustum = 0usize;
        let mut culled_backface = 0usize;
        let mut lod_collapsed = 0usize;
        let mut unique_blas = HashSet::new();
        let mut blas_reused_shared = 0usize;

        let mut stack = vec![self.root];
        while let Some(nid) = stack.pop() {
            let node = &self.nodes[nid as usize];
            if !in_frustum(node.bounds) {
                culled_frustum += 1;
                continue;
            }
            // Account for cluster radius when cone-culling from center to stay conservative.
            let c = node.bounds.center();
            let r = node.bounds.radius();
            let dist = sub(c, view.eye);
            let d = (dot(dist, dist)).sqrt();
            if d > r * 1.15 && node.cone.is_backfacing(c, view.eye) {
                culled_backface += 1;
                continue;
            }

            let is_leaf = node.child_count == 0;
            let projected_err = if d <= r {
                f32::INFINITY
            } else {
                node.geometric_error * proj_scale / (d - r).max(0.05)
            };
            let over_budget = tri_budget > 0
                && active_triangles + (stack.len() + 1) * CLUSTER_TRIANGLES > tri_budget;

            if is_leaf
                || (projected_err <= error_px && !over_budget)
                || (over_budget && node.level > 0)
            {
                active_clusters += 1;
                active_triangles += node.triangles as usize;
                if !is_leaf {
                    lod_collapsed += 1;
                }
                if !unique_blas.insert(node.blas_key) {
                    blas_reused_shared += 1;
                }
            } else {
                for i in 0..node.child_count {
                    stack.push(node.child_start + u32::from(i));
                }
            }
        }

        let active_clas_bytes =
            active_clusters * CLAS_HEADER_BYTES + active_triangles * CLAS_BYTES_PER_TRI;
        let reduction_ratio = if active_triangles > 0 {
            self.total_triangles as f64 / active_triangles as f64
        } else {
            self.total_triangles as f64
        };
        let memory_saved_pct = if self.flat_bvh_bytes > 0 {
            ((1.0 - self.clas_bytes as f64 / self.flat_bvh_bytes as f64) * 100.0).max(0.0)
        } else {
            0.0
        };

        CutStats {
            total_clusters: self.leaf_clusters,
            active_clusters,
            active_triangles,
            source_triangles: self.total_triangles,
            reduction_ratio: (reduction_ratio * 100.0).round() / 100.0,
            culled_frustum,
            culled_backface,
            lod_collapsed,
            blas_unique: unique_blas.len(),
            blas_reused_shared,
            select_ms: t0.elapsed().as_secs_f64() * 1000.0,
            clas_bytes: self.clas_bytes,
            active_clas_bytes,
            flat_bvh_bytes: self.flat_bvh_bytes,
            memory_saved_pct: (memory_saved_pct * 10.0).round() / 10.0,
            hardware_clas: false,
            error_px,
            tri_budget,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid_mesh(n: usize) -> (Vec<[f32; 3]>, Vec<u32>) {
        let mut pos = Vec::with_capacity(n * n);
        for y in 0..n {
            for x in 0..n {
                pos.push([
                    (x as f32 / (n - 1) as f32 - 0.5) * 4.0,
                    0.0,
                    (y as f32 / (n - 1) as f32 - 0.5) * 4.0,
                ]);
            }
        }
        let mut ix = Vec::with_capacity((n - 1) * (n - 1) * 6);
        for y in 0..n - 1 {
            for x in 0..n - 1 {
                let i0 = (y * n + x) as u32;
                let i1 = i0 + 1;
                let i2 = i0 + n as u32;
                let i3 = i2 + 1;
                ix.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
            }
        }
        (pos, ix)
    }

    #[test]
    fn cluster_dag_builds_morton_clusters_and_cone_culls_backside() {
        let (pos, ix) = grid_mesh(48); // 4418 tris -> 35 clusters
        let dag = ClusterDag::build(&pos, &ix).unwrap();
        assert_eq!(dag.total_triangles, ix.len() / 3);
        assert!(dag.leaf_clusters >= 30);
        assert!(dag.levels >= 3);
        assert!(dag.clas_bytes < dag.flat_bvh_bytes);

        let front = CameraView {
            eye: [0.0, 2.5, 4.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_y_deg: 45.0,
            aspect: 16.0 / 9.0,
            height_px: 540,
            near: 0.05,
            far: 100.0,
        };
        let cut_front = dag.select_cut(&front, 0.5, 0);
        assert!(cut_front.active_clusters > 0);
        assert_eq!(cut_front.culled_backface, 0);

        let back = CameraView {
            eye: [0.0, -3.5, 0.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            ..front
        };
        let cut_back = dag.select_cut(&back, 0.5, 0);
        assert!(
            cut_back.culled_backface > 0,
            "expected normal-cone backface culling from beneath flat +Y grid"
        );
        assert_eq!(cut_back.active_clusters, 0);

        // Distant camera collapses clusters via LOD cut.
        let far = CameraView {
            eye: [0.0, 25.0, 45.0],
            ..front
        };
        let cut_far = dag.select_cut(&far, 4.0, 0);
        assert!(cut_far.lod_collapsed > 0);
        assert!(cut_far.active_triangles < dag.total_triangles);
    }
}
