//! Opt-in finite Island slope relaxation, before shared normals/materials/grove.

use super::{count, error, grid_axis, range, Checked};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::mem::size_of;

pub(super) const MAX_RESOLUTION: u32 = 160;
const SIDE_CAP: usize = MAX_RESOLUTION as usize + 1;
const MAX_ROWS: usize = SIDE_CAP * SIDE_CAP;
const PLANE_BYTES: usize = MAX_ROWS * size_of::<f64>();
const _: () = assert!(2 * PLANE_BYTES < 512 * 1024);

#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ThermalErosion {
    pub iterations: u32,
    pub talus_degrees: f32,
}

impl ThermalErosion {
    pub(super) fn validate(self, resolution: u32, path: &str) -> Checked<()> {
        let option = format!("{path}.thermal_erosion");
        count(self.iterations, 1, 16, &format!("{option}.iterations"))?;
        range(
            self.talus_degrees,
            15.,
            48.,
            &format!("{option}.talus_degrees"),
        )?;
        if resolution > MAX_RESOLUTION {
            return Err(error(
                "budget_exceeded",
                &format!("{path}.resolution"),
                "thermal erosion supports at most 160 Island intervals per axis",
            ));
        }
        Ok(())
    }
}

fn allocate_plane(rows: usize, path: &str) -> Checked<Vec<f64>> {
    if !(1..=MAX_ROWS).contains(&rows) {
        return Err(error(
            "budget_exceeded",
            path,
            "Island erosion lattice exceeds its fixed scratch bound",
        ));
    }
    let mut plane = Vec::new();
    plane.try_reserve_exact(rows).map_err(|_| {
        error(
            "budget_exceeded",
            path,
            "cannot allocate bounded Island erosion scratch",
        )
    })?;
    plane.resize(rows, 0.);
    Ok(plane)
}

/// The inverse of `grid_axis` at these resolutions, not a resampling step.
pub(super) fn sample_index(axis: f32, n: u32) -> usize {
    ((axis + 1.) * 0.5 * n as f32).round() as usize
}

pub(super) fn heights(
    origin: Vec3,
    size: f32,
    n: u32,
    profile: ThermalErosion,
    sample: impl Fn(f32, f32) -> f32,
    path: &str,
) -> Checked<Vec<f64>> {
    profile.validate(n, path)?;
    let option = format!("{path}.thermal_erosion");
    let side = n as usize + 1;
    let mut h = allocate_plane(side * side, &option)?;
    let t = f64::from(profile.talus_degrees).to_radians().tan();
    // Use actually emitted f32 edges in metres, not normalized generator
    // coordinates. The two fixed-size axis tables are 2,560 stack bytes.
    let mut limits = [[0.; MAX_RESOLUTION as usize]; 2];
    for (offset, out) in [origin.x, origin.z].into_iter().zip(&mut limits) {
        let world_axis = |i| f64::from(offset + grid_axis(i, n) * size * 0.5);
        let mut last = world_axis(0);
        for (i, dst) in out[..n as usize].iter_mut().enumerate() {
            let x = world_axis(i as u32 + 1);
            let d = x - last;
            if !d.is_finite() || d <= 0. {
                return Err(error(
                    "insufficient_precision",
                    &option,
                    "Island grid axis collapses in world f32 coordinates",
                ));
            }
            *dst = t * d;
            last = x;
        }
    }
    for (iz, row) in h.chunks_exact_mut(side).enumerate() {
        let z = grid_axis(iz as u32, n);
        for (ix, value) in row.iter_mut().enumerate() {
            let v = sample(grid_axis(ix as u32, n), z);
            if !v.is_finite() || !(origin.y + v).is_finite() {
                return Err(error(
                    "invalid_range",
                    &option,
                    "non-finite Island sample before thermal erosion",
                ));
            }
            *value = f64::from(v);
        }
    }
    relax(
        &mut h,
        [&limits[0][..n as usize], &limits[1][..n as usize]],
        profile.iterations,
        origin.y,
        &option,
    )?;
    Ok(h)
}

/// Snapshot/delta: every undirected interior east/south edge once, then apply.
/// If q>0 transfers one eighth of the excess, every update is a convex
/// combination with own weight >= 1/2. Positives stay positive; locked
/// initial sea samples and the perimeter never exchange mass (nor get rounded
/// through an update at all). Each edge contributes exactly opposite deltas.
fn relax(h: &mut [f64], limit: [&[f64]; 2], passes: u32, world_y: f32, path: &str) -> Checked<()> {
    let side = limit[0].len() + 1;
    if side != limit[1].len() + 1 || side * side != h.len() || side < 3 {
        return Err(error(
            "invalid_range",
            path,
            "invalid Island erosion lattice",
        ));
    }
    let mut change = allocate_plane(h.len(), path)?;
    let mut exchanged = false;
    let mut world_changed = false;
    for _ in 0..passes {
        change.fill(0.);
        let mut saw_edge = false;
        for z in 1..side - 1 {
            for x in 1..side - 1 {
                let a = z * side + x;
                if h[a] <= 0. {
                    continue;
                }
                let mut exchange = |b: usize, threshold: f64| {
                    if h[b] <= 0. {
                        return;
                    }
                    let d = h[a] - h[b];
                    let excess = d.abs() - threshold;
                    if excess > 0. {
                        let q = (0.125 * excess).copysign(d);
                        change[a] -= q;
                        change[b] += q;
                        saw_edge = true;
                    }
                };
                if x + 1 < side - 1 {
                    exchange(a + 1, limit[0][x]);
                }
                if z + 1 < side - 1 {
                    exchange(a + side, limit[1][z]);
                }
            }
        }
        if !saw_edge {
            break;
        }
        exchanged = true;
        for (height, &delta) in h.iter_mut().zip(&change) {
            if delta == 0. {
                continue;
            }
            let next = *height + delta;
            let local = next as f32;
            let output = world_y + local;
            if !output.is_finite() || local <= 0. || !next.is_finite() {
                return Err(error(
                    "insufficient_precision",
                    path,
                    "thermal transport cannot preserve a finite positive land sample",
                ));
            }
            world_changed |= output.to_bits() != (world_y + *height as f32).to_bits();
            *height = next;
        }
    }
    if exchanged && !world_changed {
        return Err(error(
            "insufficient_precision",
            path,
            "thermal transport is below world f32 precision",
        ));
    }
    Ok(())
}

#[cfg(test)]
#[path = "scene_island_erosion_tests.rs"]
mod tests;
