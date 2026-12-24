//! Portable Radiance Cascades 3D voxel GI (inspired by Alexander Sannikov's
//! Radiance Cascades architecture). Zero external dependencies, zero RT cores
//! required — runs fast even on integrated GPUs and CPUs.
//!
//! Builds a compact 3D voxel albedo/occupancy grid over scene geometry, traces
//! short local rays on cascade 0 (high spatial resolution) and longer rays on
//! coarser cascades (high angular resolution), and merges cascades top-down
//! so every probe receives smooth multi-scale indirect color bounce.
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
pub struct CascadeConfig {
    pub grid_dim: usize,
    pub levels: usize,
    pub base_rays: usize,
    pub sun_dir: [f32; 3],
    pub sun_color: [f32; 3],
    pub sun_intensity: f32,
    pub sky_color: [f32; 3],
}

impl Default for CascadeConfig {
    fn default() -> Self {
        Self {
            grid_dim: 24,
            levels: 3,
            base_rays: 16,
            sun_dir: [-0.55, 0.58, 0.60],
            sun_color: [1.0, 0.94, 0.84],
            sun_intensity: 3.0,
            sky_color: [0.32, 0.48, 0.72],
        }
    }
}

#[derive(Clone, Debug)]
pub struct CascadeReport {
    pub grid_dim: usize,
    pub levels: usize,
    pub voxels_total: usize,
    pub voxels_occupied: usize,
    pub probes_total: usize,
    pub rays_traced: usize,
    pub voxelize_ms: f64,
    pub trace_ms: f64,
    pub merge_ms: f64,
    pub total_ms: f64,
    pub mean_bounce_luma: f64,
    pub max_bounce_luma: f64,
    pub memory_bytes: usize,
}

#[derive(Clone, Debug)]
pub struct CascadeField {
    pub grid_dim: usize,
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub max_span: f32,
    /// Final merged indirect RGB irradiance for each voxel `(x, y, z)`.
    pub irradiance: Vec<[f32; 3]>,
    /// Lit direct surface radiance cache (`rgb = surface radiance, a = occupancy`)
    /// for real-time 3D Lumen-lite glossy reflection ray-marching.
    pub surface_cache: Vec<[f32; 4]>,
    pub occupied: Vec<u8>,
    pub report: CascadeReport,
}

impl CascadeField {
    /// Produce a smoothly filtered RGB grid (`grid_dim^3`) ready for hardware
    /// trilinear `Texture3D<Rgba16Float>` lookup in `gpu.wgsl`.
    pub fn smoothed_irradiance(&self) -> Vec<[f32; 3]> {
        let n = self.grid_dim;
        if n < 2 || self.irradiance.len() != n * n * n {
            return self.irradiance.clone();
        }
        let idx3 = |x: usize, y: usize, z: usize| (z * n + y) * n + x;
        let mut out = vec![[0.0f32; 3]; n * n * n];
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    let mut sum = [0.0f32; 3];
                    let mut wsum = 0.0f32;
                    for dz in -1i32..=1 {
                        let nz = (z as i32 + dz).clamp(0, n as i32 - 1) as usize;
                        let wz = if dz == 0 { 2.0 } else { 1.0 };
                        for dy in -1i32..=1 {
                            let ny = (y as i32 + dy).clamp(0, n as i32 - 1) as usize;
                            let wy = if dy == 0 { 2.0 } else { 1.0 };
                            for dx in -1i32..=1 {
                                let nx = (x as i32 + dx).clamp(0, n as i32 - 1) as usize;
                                let wx = if dx == 0 { 2.0 } else { 1.0 };
                                let w = wx * wy * wz;
                                let c = self.irradiance[idx3(nx, ny, nz)];
                                sum[0] += c[0] * w;
                                sum[1] += c[1] * w;
                                sum[2] += c[2] * w;
                                wsum += w;
                            }
                        }
                    }
                    let inv = 1.0 / wsum.max(1e-6);
                    out[idx3(x, y, z)] = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
                }
            }
        }
        out
    }
}

#[inline]
fn normalize(v: [f32; 3]) -> [f32; 3] {
    let l2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if l2 <= 1e-12 || !l2.is_finite() {
        return [0.0, 1.0, 0.0];
    }
    let inv = 1.0 / l2.sqrt();
    [v[0] * inv, v[1] * inv, v[2] * inv]
}

#[inline]
fn fibonacci_dir(i: usize, n: usize) -> [f32; 3] {
    let golden = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());
    let y = 1.0 - (i as f32 + 0.5) / n as f32 * 2.0;
    let r = (1.0 - y * y).max(0.0).sqrt();
    let theta = golden * i as f32;
    [theta.cos() * r, y, theta.sin() * r]
}

#[inline]
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Build and solve a 3D multi-scale Radiance Cascade over indexed triangles
/// with per-vertex/per-triangle base color.
pub fn solve_cascades(
    positions: &[[f32; 3]],
    indices: &[u32],
    tri_colors: &[[f32; 3]],
    cfg: &CascadeConfig,
) -> Result<CascadeField, String> {
    let t_start = Instant::now();
    if positions.is_empty() || indices.is_empty() || !indices.len().is_multiple_of(3) {
        return Err("gi-cascade requires non-empty indexed triangles".into());
    }
    let n = cfg.grid_dim.clamp(8, 48);
    let levels = cfg.levels.clamp(1, 4);
    let total_voxels = n * n * n;

    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for &p in positions {
        for c in 0..3 {
            if p[c] < min[c] {
                min[c] = p[c];
            }
            if p[c] > max[c] {
                max[c] = p[c];
            }
        }
    }
    // Expand bounds by 10% margin so exterior probes can see sky.
    let mut span = [0.0f32; 3];
    for c in 0..3 {
        let s = (max[c] - min[c]).max(0.25);
        min[c] -= s * 0.1;
        max[c] += s * 0.1;
        span[c] = max[c] - min[c];
    }
    let max_span = span[0].max(span[1]).max(span[2]);
    let inv_cell = n as f32 / max_span;

    let mut occupied = vec![0u8; total_voxels];
    let mut albedo_sum = vec![[0.0f32; 3]; total_voxels];
    let mut albedo_cnt = vec![0u32; total_voxels];
    let mut sun_lit = vec![0.0f32; total_voxels];
    let sun_dir = normalize(cfg.sun_dir);

    let idx3 = |x: usize, y: usize, z: usize| (z * n + y) * n + x;
    let to_cell = |p: [f32; 3]| -> (usize, usize, usize) {
        let gx = (((p[0] - min[0]) * inv_cell) as isize).clamp(0, n as isize - 1) as usize;
        let gy = (((p[1] - min[1]) * inv_cell) as isize).clamp(0, n as isize - 1) as usize;
        let gz = (((p[2] - min[2]) * inv_cell) as isize).clamp(0, n as isize - 1) as usize;
        (gx, gy, gz)
    };

    for (ti, tri) in indices.as_chunks::<3>().0.iter().enumerate() {
        let [ia, ib, ic] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        if ia >= positions.len() || ib >= positions.len() || ic >= positions.len() {
            continue;
        }
        let (a, b, c) = (positions[ia], positions[ib], positions[ic]);
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let fn_raw = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let fnorm = normalize(fn_raw);
        let nl = dot(fnorm, sun_dir).abs().max(0.0);
        let col = tri_colors.get(ti).copied().unwrap_or([0.65, 0.65, 0.65]);

        // Adaptive barycentric surface sampling ensures large walls/floors are solid.
        let ab = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2) + (b[2] - a[2]).powi(2)).sqrt();
        let ac = ((c[0] - a[0]).powi(2) + (c[1] - a[1]).powi(2) + (c[2] - a[2]).powi(2)).sqrt();
        let steps = ((ab.max(ac) * inv_cell * 1.35).ceil() as usize).clamp(1, 64);
        let inv_steps = 1.0 / steps as f32;
        for su in 0..=steps {
            let u = su as f32 * inv_steps;
            for sv in 0..=(steps - su) {
                let v = sv as f32 * inv_steps;
                let w = (1.0 - u - v).max(0.0);
                let s = [
                    a[0] * w + b[0] * u + c[0] * v,
                    a[1] * w + b[1] * u + c[1] * v,
                    a[2] * w + b[2] * u + c[2] * v,
                ];
                let (gx, gy, gz) = to_cell(s);
                let k = idx3(gx, gy, gz);
                occupied[k] = 1;
                albedo_sum[k][0] += col[0];
                albedo_sum[k][1] += col[1];
                albedo_sum[k][2] += col[2];
                albedo_cnt[k] += 1;
                if nl > sun_lit[k] {
                    sun_lit[k] = nl;
                }
            }
        }
    }

    let mut direct = vec![[0.0f32; 3]; total_voxels];
    let mut voxels_occupied = 0usize;
    for k in 0..total_voxels {
        if occupied[k] != 0 {
            voxels_occupied += 1;
            let inv = 1.0 / albedo_cnt[k].max(1) as f32;
            let alb = [
                albedo_sum[k][0] * inv,
                albedo_sum[k][1] * inv,
                albedo_sum[k][2] * inv,
            ];
            let gain = sun_lit[k] * cfg.sun_intensity * 0.42;
            direct[k] = [
                alb[0] * (cfg.sun_color[0] * gain + cfg.sky_color[0] * 0.24),
                alb[1] * (cfg.sun_color[1] * gain + cfg.sky_color[1] * 0.24),
                alb[2] * (cfg.sun_color[2] * gain + cfg.sky_color[2] * 0.24),
            ];
        }
    }
    let voxelize_ms = t_start.elapsed().as_secs_f64() * 1000.0;

    // Solve radiance intervals per cascade level (0 = finest spatial, L-1 = coarsest/longest).
    let t_trace = Instant::now();
    let mut rays_traced = 0usize;
    let mut probes_total = 0usize;
    let mut cascade_rad: Vec<Vec<[f32; 3]>> = Vec::with_capacity(levels);
    let mut cascade_dims: Vec<usize> = Vec::with_capacity(levels);
    let mut cascade_trans: Vec<Vec<f32>> = Vec::with_capacity(levels);

    for lvl in 0..levels {
        let stride = 1usize << lvl;
        let dim = n.div_ceil(stride);
        let p_count = dim * dim * dim;
        probes_total += p_count;
        cascade_dims.push(dim);
        let ray_count = (cfg.base_rays << lvl).min(64);
        let t_start_interval = if lvl == 0 {
            0.75
        } else {
            2.5 * (1usize << (lvl - 1)) as f32
        };
        let t_end_interval = 2.5 * (1usize << lvl) as f32;
        let steps = 4 + lvl * 2;
        let dt = (t_end_interval - t_start_interval) / steps as f32;

        let mut rad = vec![[0.0f32; 3]; p_count];
        let mut trans = vec![0.0f32; p_count];
        let dirs: Vec<[f32; 3]> = (0..ray_count)
            .map(|r| fibonacci_dir(r, ray_count))
            .collect();

        for pz in 0..dim {
            let wz = (pz * stride + stride / 2).min(n - 1) as f32 + 0.5;
            for py in 0..dim {
                let wy = (py * stride + stride / 2).min(n - 1) as f32 + 0.5;
                for px in 0..dim {
                    let wx = (px * stride + stride / 2).min(n - 1) as f32 + 0.5;
                    let mut sum = [0.0f32; 3];
                    let mut open_frac = 0.0f32;
                    for &d in &dirs {
                        rays_traced += 1;
                        let mut hit = false;
                        for s in 0..steps {
                            let dist = t_start_interval + (s as f32 + 0.5) * dt;
                            let rx = wx + d[0] * dist;
                            let ry = wy + d[1] * dist;
                            let rz = wz + d[2] * dist;
                            if rx < 0.0
                                || ry < 0.0
                                || rz < 0.0
                                || rx >= n as f32
                                || ry >= n as f32
                                || rz >= n as f32
                            {
                                // Escaped grid -> sample upper/lower sky dome.
                                let sky_w = (d[1] * 0.5 + 0.5).clamp(0.15, 1.0);
                                sum[0] += cfg.sky_color[0] * sky_w;
                                sum[1] += cfg.sky_color[1] * sky_w;
                                sum[2] += cfg.sky_color[2] * sky_w;
                                hit = true;
                                break;
                            }
                            let k = idx3(rx as usize, ry as usize, rz as usize);
                            if occupied[k] != 0 {
                                sum[0] += direct[k][0];
                                sum[1] += direct[k][1];
                                sum[2] += direct[k][2];
                                hit = true;
                                break;
                            }
                        }
                        if !hit {
                            open_frac += 1.0;
                        }
                    }
                    let inv_r = 1.0 / ray_count as f32;
                    let pi = (pz * dim + py) * dim + px;
                    rad[pi] = [sum[0] * inv_r, sum[1] * inv_r, sum[2] * inv_r];
                    trans[pi] = open_frac * inv_r;
                }
            }
        }
        cascade_rad.push(rad);
        cascade_trans.push(trans);
    }
    let trace_ms = t_trace.elapsed().as_secs_f64() * 1000.0;

    // Top-down cascade merge: every unoccluded ray fraction pulls radiance from the coarser cascade.
    let t_merge = Instant::now();
    for lvl in (0..levels - 1).rev() {
        let fine_dim = cascade_dims[lvl];
        let coarse_dim = cascade_dims[lvl + 1];
        let coarse = cascade_rad[lvl + 1].clone();
        let fine_rad = &mut cascade_rad[lvl];
        let fine_tr = &cascade_trans[lvl];
        for pz in 0..fine_dim {
            let cz = (pz / 2).min(coarse_dim - 1);
            for py in 0..fine_dim {
                let cy = (py / 2).min(coarse_dim - 1);
                for px in 0..fine_dim {
                    let cx = (px / 2).min(coarse_dim - 1);
                    let fi = (pz * fine_dim + py) * fine_dim + px;
                    let ci = (cz * coarse_dim + cy) * coarse_dim + cx;
                    let tr = fine_tr[fi];
                    fine_rad[fi][0] += coarse[ci][0] * tr;
                    fine_rad[fi][1] += coarse[ci][1] * tr;
                    fine_rad[fi][2] += coarse[ci][2] * tr;
                }
            }
        }
    }
    let merge_ms = t_merge.elapsed().as_secs_f64() * 1000.0;

    let irradiance = cascade_rad.into_iter().next().unwrap_or_default();
    let mut sum_luma = 0.0f64;
    let mut max_luma = 0.0f64;
    for &c in &irradiance {
        let y = 0.2126 * c[0] as f64 + 0.7152 * c[1] as f64 + 0.0722 * c[2] as f64;
        sum_luma += y;
        if y > max_luma {
            max_luma = y;
        }
    }
    let surface_cache: Vec<[f32; 4]> = direct
        .iter()
        .zip(&occupied)
        .map(|(&c, &occ)| {
            if occ != 0 {
                [c[0], c[1], c[2], 1.0]
            } else {
                [0.0, 0.0, 0.0, 0.0]
            }
        })
        .collect();
    let memory_bytes =
        total_voxels * (1 + 12 + 12 + 4) + irradiance.len() * 12 + surface_cache.len() * 16;
    let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;

    Ok(CascadeField {
        grid_dim: n,
        min,
        max,
        max_span,
        report: CascadeReport {
            grid_dim: n,
            levels,
            voxels_total: total_voxels,
            voxels_occupied,
            probes_total,
            rays_traced,
            voxelize_ms: (voxelize_ms * 100.0).round() / 100.0,
            trace_ms: (trace_ms * 100.0).round() / 100.0,
            merge_ms: (merge_ms * 100.0).round() / 100.0,
            total_ms: (total_ms * 100.0).round() / 100.0,
            mean_bounce_luma: (sum_luma / irradiance.len().max(1) as f64 * 1000.0).round() / 1000.0,
            max_bounce_luma: (max_luma * 1000.0).round() / 1000.0,
            memory_bytes,
        },
        irradiance,
        surface_cache,
        occupied,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colored_box_cascade_produces_finite_indirect_bounce() {
        // Simple floor + red left wall.
        let pos = vec![
            [-2.0, 0.0, -2.0],
            [2.0, 0.0, -2.0],
            [2.0, 0.0, 2.0],
            [-2.0, 0.0, 2.0],
            [-2.0, 2.0, -2.0],
            [-2.0, 2.0, 2.0],
        ];
        let ix = vec![0, 2, 1, 0, 3, 2, 0, 3, 4, 3, 5, 4];
        let colors = vec![
            [0.7, 0.7, 0.7],
            [0.7, 0.7, 0.7],
            [0.9, 0.1, 0.1],
            [0.9, 0.1, 0.1],
        ];
        let field = solve_cascades(&pos, &ix, &colors, &CascadeConfig::default()).unwrap();
        assert!(field.report.voxels_occupied > 20);
        assert!(field.report.rays_traced > 1000);
        assert!(field.report.mean_bounce_luma > 0.05);
        assert!(field
            .irradiance
            .iter()
            .all(|c| c.iter().all(|v| v.is_finite() && *v >= 0.0)));
    }
}
