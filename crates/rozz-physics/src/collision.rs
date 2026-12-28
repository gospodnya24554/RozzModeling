//! Narrowphase collision contacts between spheres, boxes, capsules, and planes.
use glam::{Quat, Vec3};

#[derive(Debug, Clone, Copy)]
pub struct Contact {
    pub a: usize,
    pub b: Option<usize>, // None = static ground plane
    pub point: Vec3,
    /// Points from B toward A (push A along +normal, B along -normal).
    pub normal: Vec3,
    pub penetration: f32,
}

pub fn sphere_plane(idx: usize, pos: Vec3, radius: f32, plane_y: f32) -> Option<Contact> {
    let pen = (plane_y + radius) - pos.y;
    if pen > 0.0 {
        Some(Contact {
            a: idx,
            b: None,
            point: Vec3::new(pos.x, plane_y, pos.z),
            normal: Vec3::Y,
            penetration: pen,
        })
    } else {
        None
    }
}

pub fn box_plane(
    idx: usize,
    pos: Vec3,
    rot: Quat,
    half: Vec3,
    plane_y: f32,
    out: &mut Vec<Contact>,
) {
    // Test all 8 OBB corners against y = plane_y for stable multi-point resting stacks.
    for sx in [-1.0f32, 1.0] {
        for sy in [-1.0f32, 1.0] {
            for sz in [-1.0f32, 1.0] {
                let corner = pos + rot * Vec3::new(half.x * sx, half.y * sy, half.z * sz);
                let pen = plane_y - corner.y;
                if pen > 0.0 {
                    out.push(Contact {
                        a: idx,
                        b: None,
                        point: Vec3::new(corner.x, plane_y, corner.z),
                        normal: Vec3::Y,
                        penetration: pen,
                    });
                }
            }
        }
    }
}

pub fn capsule_plane(
    idx: usize,
    pos: Vec3,
    rot: Quat,
    radius: f32,
    half_height: f32,
    plane_y: f32,
    out: &mut Vec<Contact>,
) {
    let axis = rot * Vec3::Y;
    for s in [-1.0f32, 1.0] {
        let end = pos + axis * (half_height * s);
        let pen = (plane_y + radius) - end.y;
        if pen > 0.0 {
            out.push(Contact {
                a: idx,
                b: None,
                point: Vec3::new(end.x, plane_y, end.z),
                normal: Vec3::Y,
                penetration: pen,
            });
        }
    }
}

pub fn sphere_sphere(
    ia: usize,
    pa: Vec3,
    ra: f32,
    ib: usize,
    pb: Vec3,
    rb: f32,
) -> Option<Contact> {
    let d = pa - pb;
    let dist2 = d.length_squared();
    let rsum = ra + rb;
    if dist2 >= rsum * rsum {
        return None;
    }
    let dist = dist2.sqrt();
    let normal = if dist > 1e-6 { d / dist } else { Vec3::Y };
    let pen = rsum - dist;
    Some(Contact {
        a: ia,
        b: Some(ib),
        point: pb + normal * (rb - pen * 0.5),
        normal,
        penetration: pen,
    })
}

pub fn sphere_box(
    ia: usize,
    sp: Vec3,
    sr: f32,
    ib: usize,
    bp: Vec3,
    bq: Quat,
    bh: Vec3,
) -> Option<Contact> {
    // Transform sphere center into box local space and find closest point.
    let inv = bq.inverse();
    let local = inv * (sp - bp);
    let clamped = local.clamp(-bh, bh);
    let diff = local - clamped;
    let dist2 = diff.length_squared();
    if dist2 >= sr * sr {
        return None;
    }
    let (local_n, pen) = if dist2 > 1e-8 {
        let dist = dist2.sqrt();
        (diff / dist, sr - dist)
    } else {
        // Sphere center inside box: exit along shallowest face.
        let dx = bh.x - local.x.abs();
        let dy = bh.y - local.y.abs();
        let dz = bh.z - local.z.abs();
        if dx <= dy && dx <= dz {
            (
                Vec3::new(local.x.signum().max(0.0) * 2.0 - 1.0, 0.0, 0.0),
                dx + sr,
            )
        } else if dy <= dz {
            (
                Vec3::new(0.0, local.y.signum().max(0.0) * 2.0 - 1.0, 0.0),
                dy + sr,
            )
        } else {
            (
                Vec3::new(0.0, 0.0, local.z.signum().max(0.0) * 2.0 - 1.0),
                dz + sr,
            )
        }
    };
    let normal = (bq * local_n).normalize_or(Vec3::Y);
    let point = bp + bq * clamped;
    Some(Contact {
        a: ia,
        b: Some(ib),
        point,
        normal,
        penetration: pen,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn box_box_manifold(
    ia: usize,
    pa: Vec3,
    qa: Quat,
    ha: Vec3,
    ib: usize,
    pb: Vec3,
    qb: Quat,
    hb: Vec3,
    out: &mut Vec<Contact>,
) {
    // Fast world-aligned OBB half-extent envelope + SAT minimum penetration axis.
    let world_half = |q: Quat, h: Vec3| -> Vec3 {
        let m = glam::Mat3::from_quat(q);
        Vec3::new(
            m.x_axis.x.abs() * h.x + m.y_axis.x.abs() * h.y + m.z_axis.x.abs() * h.z,
            m.x_axis.y.abs() * h.x + m.y_axis.y.abs() * h.y + m.z_axis.y.abs() * h.z,
            m.x_axis.z.abs() * h.x + m.y_axis.z.abs() * h.y + m.z_axis.z.abs() * h.z,
        )
    };
    let ea = world_half(qa, ha);
    let eb = world_half(qb, hb);
    let d = pa - pb;
    let ox = (ea.x + eb.x) - d.x.abs();
    let oy = (ea.y + eb.y) - d.y.abs();
    let oz = (ea.z + eb.z) - d.z.abs();
    if ox <= 0.0 || oy <= 0.0 || oz <= 0.0 {
        return;
    }
    if oy <= ox && oy <= oz {
        let ny = if d.y >= 0.0 { 1.0 } else { -1.0 };
        let cy = (pa.y - ny * ea.y + pb.y + ny * eb.y) * 0.5;
        let cx0 = (pa.x - ea.x).max(pb.x - eb.x);
        let cx1 = (pa.x + ea.x).min(pb.x + eb.x);
        let cz0 = (pa.z - ea.z).max(pb.z - eb.z);
        let cz1 = (pa.z + ea.z).min(pb.z + eb.z);
        // 4-point planar support manifold keeps stacked crates rock-solid without tipping!
        for px in [cx0, cx1] {
            for pz in [cz0, cz1] {
                out.push(Contact {
                    a: ia,
                    b: Some(ib),
                    point: Vec3::new(px, cy, pz),
                    normal: Vec3::new(0.0, ny, 0.0),
                    penetration: oy,
                });
            }
        }
    } else if ox <= oz {
        let nx = if d.x >= 0.0 { 1.0 } else { -1.0 };
        out.push(Contact {
            a: ia,
            b: Some(ib),
            point: (pa + pb) * 0.5,
            normal: Vec3::new(nx, 0.0, 0.0),
            penetration: ox,
        });
    } else {
        let nz = if d.z >= 0.0 { 1.0 } else { -1.0 };
        out.push(Contact {
            a: ia,
            b: Some(ib),
            point: (pa + pb) * 0.5,
            normal: Vec3::new(0.0, 0.0, nz),
            penetration: oz,
        });
    }
}
