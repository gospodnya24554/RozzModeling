//! Fast analytic world raycasts (ray vs plane, sphere, AABB).
use glam::Vec3;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct RayHit {
    pub id: String,
    pub distance: f32,
    pub point: Vec3,
    pub normal: Vec3,
}

pub fn ray_plane(origin: Vec3, dir: Vec3, plane_y: f32, max_dist: f32) -> Option<RayHit> {
    if dir.y.abs() < 1e-6 {
        return None;
    }
    let t = (plane_y - origin.y) / dir.y;
    if t < 0.0 || t > max_dist {
        return None;
    }
    Some(RayHit {
        id: "ground".into(),
        distance: t,
        point: origin + dir * t,
        normal: if origin.y >= plane_y {
            Vec3::Y
        } else {
            Vec3::NEG_Y
        },
    })
}

pub fn ray_sphere(
    id: &str,
    origin: Vec3,
    dir: Vec3,
    center: Vec3,
    radius: f32,
    max_dist: f32,
) -> Option<RayHit> {
    let oc = origin - center;
    let b = oc.dot(dir);
    let c = oc.dot(oc) - radius * radius;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let t = -b - disc.sqrt();
    let t_hit = if t >= 0.0 { t } else { -b + disc.sqrt() };
    if t_hit < 0.0 || t_hit > max_dist {
        return None;
    }
    let p = origin + dir * t_hit;
    Some(RayHit {
        id: id.into(),
        distance: t_hit,
        point: p,
        normal: (p - center).normalize_or(Vec3::Y),
    })
}

pub fn ray_aabb(
    id: &str,
    origin: Vec3,
    dir: Vec3,
    center: Vec3,
    half: Vec3,
    max_dist: f32,
) -> Option<RayHit> {
    let min = center - half;
    let max = center + half;
    let mut t_min = 0.0f32;
    let mut t_max = max_dist;
    let mut hit_n = Vec3::Y;

    for axis in 0..3 {
        let o = origin[axis];
        let d = dir[axis];
        let lo = min[axis];
        let hi = max[axis];
        if d.abs() < 1e-7 {
            if o < lo || o > hi {
                return None;
            }
        } else {
            let inv = 1.0 / d;
            let mut t0 = (lo - o) * inv;
            let mut t1 = (hi - o) * inv;
            let mut n = Vec3::ZERO;
            n[axis] = if d > 0.0 { -1.0 } else { 1.0 };
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            if t0 > t_min {
                t_min = t0;
                hit_n = n;
            }
            t_max = t_max.min(t1);
            if t_min > t_max {
                return None;
            }
        }
    }
    Some(RayHit {
        id: id.into(),
        distance: t_min,
        point: origin + dir * t_min,
        normal: hit_n,
    })
}
