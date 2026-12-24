//! Bounded Signed Distance Field (SDF) evaluator and Surface Nets mesher.
//! Supports primitive shapes, hard CSG booleans, and smooth polynomial blending
//! (`smin`) for organic sculpted forms with analytical gradient normals.
use crate::{error, Result};
use glam::{Vec2, Vec3};
use std::collections::HashMap;

pub const MIN_RESOLUTION: u32 = 8;
pub const MAX_RESOLUTION: u32 = 64;

#[derive(Clone, Copy, Debug)]
pub enum SdfPrimitive {
    Sphere {
        center: Vec3,
        radius: f32,
    },
    RoundedBox {
        center: Vec3,
        half_extents: Vec3,
        radius: f32,
    },
    Cylinder {
        center: Vec3,
        radius: f32,
        half_height: f32,
    },
    Torus {
        center: Vec3,
        major_radius: f32,
        minor_radius: f32,
    },
    Capsule {
        a: Vec3,
        b: Vec3,
        radius: f32,
    },
}

#[derive(Clone, Copy, Debug)]
pub enum SdfOp {
    Union,
    Subtract,
    Intersect,
    SmoothUnion { k: f32 },
    SmoothSubtract { k: f32 },
    SmoothIntersect { k: f32 },
}

#[derive(Clone, Debug)]
pub struct SdfStep {
    pub op: SdfOp,
    pub shape: SdfPrimitive,
}

#[derive(Clone, Debug)]
pub struct SdfMesh {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub indices: Vec<u32>,
}

fn eval_primitive(p: Vec3, shape: SdfPrimitive) -> f32 {
    match shape {
        SdfPrimitive::Sphere { center, radius } => (p - center).length() - radius,
        SdfPrimitive::RoundedBox {
            center,
            half_extents,
            radius,
        } => {
            let q = (p - center).abs() - half_extents + Vec3::splat(radius);
            q.max(Vec3::ZERO).length() + q.x.max(q.y.max(q.z)).min(0.0) - radius
        }
        SdfPrimitive::Cylinder {
            center,
            radius,
            half_height,
        } => {
            let d = p - center;
            let q = Vec2::new(
                Vec2::new(d.x, d.z).length() - radius,
                d.y.abs() - half_height,
            );
            q.x.max(q.y).min(0.0) + q.max(Vec2::ZERO).length()
        }
        SdfPrimitive::Torus {
            center,
            major_radius,
            minor_radius,
        } => {
            let d = p - center;
            let q = Vec2::new(Vec2::new(d.x, d.z).length() - major_radius, d.y);
            q.length() - minor_radius
        }
        SdfPrimitive::Capsule { a, b, radius } => {
            let pa = p - a;
            let ba = b - a;
            let denom = ba.dot(ba);
            let h = if denom > 1e-10 {
                (pa.dot(ba) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            (pa - ba * h).length() - radius
        }
    }
}

fn smin(a: f32, b: f32, k: f32) -> f32 {
    if k <= 1e-6 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

fn smax(a: f32, b: f32, k: f32) -> f32 {
    -smin(-a, -b, k)
}

pub fn eval_sdf(p: Vec3, base: SdfPrimitive, steps: &[SdfStep]) -> f32 {
    let mut d = eval_primitive(p, base);
    for step in steps {
        let s = eval_primitive(p, step.shape);
        d = match step.op {
            SdfOp::Union => d.min(s),
            SdfOp::Subtract => d.max(-s),
            SdfOp::Intersect => d.max(s),
            SdfOp::SmoothUnion { k } => smin(d, s, k),
            SdfOp::SmoothSubtract { k } => smax(d, -s, k),
            SdfOp::SmoothIntersect { k } => smax(d, s, k),
        };
    }
    d
}

fn sdf_normal(p: Vec3, base: SdfPrimitive, steps: &[SdfStep], eps: f32) -> Vec3 {
    // Tetrahedron central difference (4 evaluations instead of 6).
    let k0 = Vec3::new(1.0, -1.0, -1.0);
    let k1 = Vec3::new(-1.0, -1.0, 1.0);
    let k2 = Vec3::new(-1.0, 1.0, -1.0);
    let k3 = Vec3::new(1.0, 1.0, 1.0);
    let grad = k0 * eval_sdf(p + k0 * eps, base, steps)
        + k1 * eval_sdf(p + k1 * eps, base, steps)
        + k2 * eval_sdf(p + k2 * eps, base, steps)
        + k3 * eval_sdf(p + k3 * eps, base, steps);
    grad.normalize_or(Vec3::Y)
}

fn validate_primitive(shape: SdfPrimitive, path: &'static str) -> Result<()> {
    let check_pos = |v: Vec3| v.is_finite();
    let ok = match shape {
        SdfPrimitive::Sphere { center, radius } => {
            check_pos(center) && radius.is_finite() && radius > 0.0
        }
        SdfPrimitive::RoundedBox {
            center,
            half_extents,
            radius,
        } => {
            check_pos(center)
                && check_pos(half_extents)
                && half_extents.min_element() > 0.0
                && radius.is_finite()
                && radius >= 0.0
                && radius <= half_extents.min_element()
        }
        SdfPrimitive::Cylinder {
            center,
            radius,
            half_height,
        } => {
            check_pos(center)
                && radius.is_finite()
                && radius > 0.0
                && half_height.is_finite()
                && half_height > 0.0
        }
        SdfPrimitive::Torus {
            center,
            major_radius,
            minor_radius,
        } => {
            check_pos(center)
                && major_radius.is_finite()
                && minor_radius.is_finite()
                && major_radius > 0.0
                && minor_radius > 0.0
        }
        SdfPrimitive::Capsule { a, b, radius } => {
            check_pos(a) && check_pos(b) && radius.is_finite() && radius > 0.0
        }
    };
    if !ok {
        return Err(error(
            "invalid_sdf",
            path,
            "SDF primitive requires finite positive dimensions",
        ));
    }
    Ok(())
}

/// Extract a watertight indexed triangle mesh from an SDF inside `[min_b, max_b]`
/// using Surface Nets with gradient-based vertex projection and analytical normals.
pub fn sdf_mesh(
    base: SdfPrimitive,
    steps: &[SdfStep],
    min_b: Vec3,
    max_b: Vec3,
    resolution: u32,
) -> Result<SdfMesh> {
    if !(MIN_RESOLUTION..=MAX_RESOLUTION).contains(&resolution) {
        return Err(error(
            "invalid_sdf",
            "resolution",
            "SDF resolution must be in 8..=64",
        ));
    }
    if !min_b.is_finite() || !max_b.is_finite() || (max_b - min_b).min_element() <= 1e-4 {
        return Err(error(
            "invalid_sdf",
            "bounds",
            "SDF bounds must be finite with positive extent",
        ));
    }
    validate_primitive(base, "base")?;
    for step in steps {
        validate_primitive(step.shape, "operations")?;
        let k = match step.op {
            SdfOp::SmoothUnion { k }
            | SdfOp::SmoothSubtract { k }
            | SdfOp::SmoothIntersect { k } => k,
            _ => 0.0,
        };
        if !k.is_finite() || !(0.0..=16.0).contains(&k) {
            return Err(error(
                "invalid_sdf",
                "operations",
                "smooth blend radius k must be in 0..=16",
            ));
        }
    }

    let n = resolution as usize;
    let stride_y = n + 1;
    let stride_z = stride_y * stride_y;
    let cell_size = (max_b - min_b) / resolution as f32;
    let idx3 = |x: usize, y: usize, z: usize| x + y * stride_y + z * stride_z;

    let mut field = vec![0.0f32; (n + 1) * (n + 1) * (n + 1)];
    for z in 0..=n {
        let pz = min_b.z + z as f32 * cell_size.z;
        for y in 0..=n {
            let py = min_b.y + y as f32 * cell_size.y;
            for x in 0..=n {
                let px = min_b.x + x as f32 * cell_size.x;
                field[idx3(x, y, z)] = eval_sdf(Vec3::new(px, py, pz), base, steps);
            }
        }
    }

    // 12 edges of a unit cube (corner indices).
    const CUBE_EDGES: [(usize, usize); 12] = [
        (0, 1),
        (2, 3),
        (4, 5),
        (6, 7),
        (0, 2),
        (1, 3),
        (4, 6),
        (5, 7),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];
    const CORNERS: [(usize, usize, usize); 8] = [
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (1, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (0, 1, 1),
        (1, 1, 1),
    ];

    let eps = cell_size.min_element() * 0.25;
    let mut cell_to_vert: HashMap<(usize, usize, usize), u32> = HashMap::new();
    let mut positions = Vec::new();
    let mut normals = Vec::new();

    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let mut vals = [0.0f32; 8];
                let mut inside_count = 0u32;
                for (c, &(dx, dy, dz)) in CORNERS.iter().enumerate() {
                    let v = field[idx3(x + dx, y + dy, z + dz)];
                    vals[c] = v;
                    if v < 0.0 {
                        inside_count += 1;
                    }
                }
                if inside_count == 0 || inside_count == 8 {
                    continue;
                }
                let mut sum = Vec3::ZERO;
                let mut count = 0.0f32;
                for &(a, b) in &CUBE_EDGES {
                    let va = vals[a];
                    let vb = vals[b];
                    if (va < 0.0) == (vb < 0.0) {
                        continue;
                    }
                    let t = (va / (va - vb)).clamp(0.0, 1.0);
                    let pa = Vec3::new(
                        CORNERS[a].0 as f32,
                        CORNERS[a].1 as f32,
                        CORNERS[a].2 as f32,
                    );
                    let pb = Vec3::new(
                        CORNERS[b].0 as f32,
                        CORNERS[b].1 as f32,
                        CORNERS[b].2 as f32,
                    );
                    sum += pa.lerp(pb, t);
                    count += 1.0;
                }
                if count <= 0.0 {
                    continue;
                }
                let local = sum / count;
                let mut p = min_b + (Vec3::new(x as f32, y as f32, z as f32) + local) * cell_size;
                // One Newton projection step snaps the Surface Nets vertex closely onto SDF=0.
                let nrm = sdf_normal(p, base, steps, eps);
                let dist = eval_sdf(p, base, steps);
                p -= nrm * dist.clamp(-cell_size.max_element(), cell_size.max_element());
                let final_n = sdf_normal(p, base, steps, eps);
                let id = positions.len() as u32;
                positions.push(p);
                normals.push(final_n);
                cell_to_vert.insert((x, y, z), id);
            }
        }
    }

    let mut indices = Vec::new();
    let emit_quad = |indices: &mut Vec<u32>, q: [u32; 4], flip: bool| {
        if flip {
            indices.extend_from_slice(&[q[0], q[2], q[1], q[0], q[3], q[2]]);
        } else {
            indices.extend_from_slice(&[q[0], q[1], q[2], q[0], q[2], q[3]]);
        }
    };

    // Emit one quad per interior grid edge with a sign change.
    for z in 1..n {
        for y in 1..n {
            for x in 0..n {
                let d0 = field[idx3(x, y, z)] < 0.0;
                let d1 = field[idx3(x + 1, y, z)] < 0.0;
                if d0 != d1 {
                    if let (Some(&a), Some(&b), Some(&c), Some(&d)) = (
                        cell_to_vert.get(&(x, y - 1, z - 1)),
                        cell_to_vert.get(&(x, y, z - 1)),
                        cell_to_vert.get(&(x, y, z)),
                        cell_to_vert.get(&(x, y - 1, z)),
                    ) {
                        emit_quad(&mut indices, [a, b, c, d], !d0);
                    }
                }
            }
        }
    }
    for z in 1..n {
        for y in 0..n {
            for x in 1..n {
                let d0 = field[idx3(x, y, z)] < 0.0;
                let d1 = field[idx3(x, y + 1, z)] < 0.0;
                if d0 != d1 {
                    if let (Some(&a), Some(&b), Some(&c), Some(&d)) = (
                        cell_to_vert.get(&(x - 1, y, z - 1)),
                        cell_to_vert.get(&(x - 1, y, z)),
                        cell_to_vert.get(&(x, y, z)),
                        cell_to_vert.get(&(x, y, z - 1)),
                    ) {
                        emit_quad(&mut indices, [a, b, c, d], !d0);
                    }
                }
            }
        }
    }
    for z in 0..n {
        for y in 1..n {
            for x in 1..n {
                let d0 = field[idx3(x, y, z)] < 0.0;
                let d1 = field[idx3(x, y, z + 1)] < 0.0;
                if d0 != d1 {
                    if let (Some(&a), Some(&b), Some(&c), Some(&d)) = (
                        cell_to_vert.get(&(x - 1, y - 1, z)),
                        cell_to_vert.get(&(x, y - 1, z)),
                        cell_to_vert.get(&(x, y, z)),
                        cell_to_vert.get(&(x - 1, y, z)),
                    ) {
                        emit_quad(&mut indices, [a, b, c, d], !d0);
                    }
                }
            }
        }
    }

    if positions.is_empty() || indices.is_empty() {
        return Err(error(
            "invalid_sdf",
            "bounds",
            "SDF produced no surface inside the supplied bounds",
        ));
    }

    // Two gentle volume-preserving Taubin fairing passes remove Surface Nets
    // grid micro-facets while keeping analytical gradient normals crisp.
    crate::retopo::taubin_smooth(&mut positions, &indices, 2);
    for (p, n) in positions.iter().zip(&mut normals) {
        *n = sdf_normal(*p, base, steps, eps);
    }

    Ok(SdfMesh {
        positions,
        normals,
        indices,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smooth_union_sphere_produces_watertight_unit_normal_mesh() {
        let base = SdfPrimitive::Sphere {
            center: Vec3::new(-0.35, 0.0, 0.0),
            radius: 0.55,
        };
        let steps = [
            SdfStep {
                op: SdfOp::SmoothUnion { k: 0.35 },
                shape: SdfPrimitive::Sphere {
                    center: Vec3::new(0.35, 0.0, 0.0),
                    radius: 0.55,
                },
            },
            SdfStep {
                op: SdfOp::SmoothSubtract { k: 0.08 },
                shape: SdfPrimitive::Cylinder {
                    center: Vec3::ZERO,
                    radius: 0.18,
                    half_height: 1.0,
                },
            },
        ];
        let mesh = sdf_mesh(base, &steps, Vec3::splat(-1.2), Vec3::splat(1.2), 28).unwrap();
        assert!(mesh.positions.len() > 200);
        assert!(mesh.indices.len() > 1000);
        assert_eq!(mesh.positions.len(), mesh.normals.len());
        for &n in &mesh.normals {
            assert!((n.length() - 1.0).abs() < 1e-3);
        }
        // Every triangle winding agrees with its analytical SDF gradient normal.
        let mut flipped = 0usize;
        for tri in mesh.indices.as_chunks::<3>().0 {
            let [a, b, c] = tri.map(|i| i as usize);
            let geo = (mesh.positions[b] - mesh.positions[a])
                .cross(mesh.positions[c] - mesh.positions[a]);
            let avg = mesh.normals[a] + mesh.normals[b] + mesh.normals[c];
            if geo.dot(avg) < 0.0 {
                flipped += 1;
            }
        }
        assert_eq!(flipped, 0, "expected outward-consistent winding");
    }

    #[test]
    fn rejects_out_of_range_resolution_or_empty_bounds() {
        let s = SdfPrimitive::Sphere {
            center: Vec3::ZERO,
            radius: 0.5,
        };
        assert!(sdf_mesh(s, &[], Vec3::splat(-1.0), Vec3::splat(1.0), 4).is_err());
        assert!(sdf_mesh(s, &[], Vec3::splat(5.0), Vec3::splat(7.0), 12).is_err());
    }
}
