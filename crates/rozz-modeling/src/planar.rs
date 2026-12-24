//! Bounded legacy planar UV0 projection, independent of scene/file management.
use super::{error, Result};
use glam::{DVec2, DVec3, Vec2, Vec3};
const MAX_VERTICES: usize = 8_192;
const MAX_TRIANGLES: usize = 16_384;
const RELATIVE_PLANE_TOL_M: f64 = 1.0e-6;
const MAX_PLANE_TOL_M: f64 = 1.0e-3;

pub struct Projection {
    pub uv: Vec<Vec2>,
    pub axis: &'static str,
    pub reflected_v: bool,
}

pub fn project(positions: &[Vec3], indices: &[u32]) -> Result<Projection> {
    let path = "geometry";
    let (faces, tail) = indices.as_chunks::<3>();
    if positions.len() > MAX_VERTICES || faces.len() > MAX_TRIANGLES {
        return Err(error(
            "planar_uv_budget",
            path,
            "projection allows at most 8192 vertices and 16384 triangles",
        ));
    }
    if positions.len() < 3 || faces.is_empty() || !tail.is_empty() {
        return Err(error(
            "invalid_mesh",
            path,
            "expected complete indexed triangles",
        ));
    }
    // A validated scene provides finite native positions and valid indices.
    if indices.iter().any(|&i| i as usize >= positions.len())
        || positions
            .iter()
            .any(|p| !p.is_finite() || p.abs().max_element() > 8192.)
    {
        return Err(error("invalid_mesh", path, "invalid position or index"));
    }
    let point = |index: u32| positions[index as usize].as_dvec3();
    let mut lower = DVec3::splat(f64::INFINITY);
    let mut upper = DVec3::splat(f64::NEG_INFINITY);
    for p in positions.iter().map(|p| p.as_dvec3()) {
        lower = lower.min(p);
        upper = upper.max(p);
    }
    let mut normal = DVec3::ZERO;
    let mut anchor = DVec3::ZERO;
    let mut largest = 0.0;
    for face in faces {
        let [a, b, c] = face.map(point);
        let n = (b - a).cross(c - a);
        let area = n.length_squared();
        if area == 0.0 {
            return Err(error("invalid_planar_uv0", path, "degenerate local face"));
        }
        // Earliest face wins an exact area tie.
        if area > largest {
            anchor = a;
            normal = n;
            largest = area;
        }
    }
    let extent = (upper - lower).max_element();
    let tolerance = (extent * RELATIVE_PLANE_TOL_M).min(MAX_PLANE_TOL_M);
    let distance_times_normal = tolerance * largest.sqrt();
    for p in positions {
        if normal.dot(p.as_dvec3() - anchor).abs() > distance_times_normal {
            return Err(error(
                "nonplanar_uv0",
                path,
                "vertices are outside the bounded local plane tolerance",
            ));
        }
    }

    let magnitudes = normal.abs().to_array();
    let mut drop = 0;
    for i in [1, 2] {
        if magnitudes[i] > magnitudes[drop] {
            drop = i;
        }
    }
    let (u, v) = ((drop + 1) % 3, (drop + 2) % 3);
    let reflected_v = normal[drop] < 0.0;
    let sign = if reflected_v { -1.0 } else { 1.0 };
    let coordinates = |p: Vec3| DVec2::new(f64::from(p[u]), sign * f64::from(p[v]));
    let low = DVec2::new(lower[u], if reflected_v { -upper[v] } else { lower[v] });
    let high = DVec2::new(upper[u], if reflected_v { -lower[v] } else { upper[v] });
    let scale = (high - low).max_element();
    let to_f32 = |f| if f == 0.0 { 0.0 } else { f as f32 };
    let mut uv = Vec::new();
    uv.try_reserve_exact(positions.len())
        .map_err(|why| error("planar_uv_budget", path, why))?;
    uv.extend(positions.iter().map(|&p| {
        let q = (coordinates(p) - low) / scale;
        Vec2::new(to_f32(q.x), to_f32(q.y))
    }));
    for face in faces {
        let [a, b, c] = face.map(point);
        if (b - a).cross(c - a)[drop] * sign <= 0.0 {
            return Err(error(
                "planar_uv_winding",
                path,
                "faces must have consistent nonzero winding in the dominant plane",
            ));
        }
        let [a, b, c] = face.map(|i| uv[i as usize].as_dvec2());
        if (b - a).perp_dot(c - a) <= 0.0 {
            return Err(error(
                "invalid_planar_uv0",
                path,
                "a triangle collapses or reverses after conversion to saved f32 UVs",
            ));
        }
    }
    Ok(Projection {
        uv,
        axis: ["x", "y", "z"][drop],
        reflected_v,
    })
}
