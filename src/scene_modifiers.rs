//! Non-destructive transforms evaluated on the source's local indexed meshes.
use super::{error, range, Checked, Geometry, Mesh, Object, PointBend, Vertex};
use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Modifier {
    /// Extrinsic X, then Y, then Z rotation, in degrees.
    Rotate {
        degrees: Vec3,
    },
    Scale {
        factors: Vec3,
    },
    /// Linearly twist about the local Y axis, from zero at the lowest point
    /// to the supplied angle at the highest point of the current stack result.
    Twist {
        degrees: f32,
    },
    Taper {
        bottom: f32,
        top: f32,
    },
    /// One topology-changing step, alone on a direct attribute-free Mesh.
    LoopSubdivide {
        levels: u32,
    },
    /// Only a final stage on a direct indexed mesh with one affine prefix.
    LocalBend {
        controller: Box<PointBend>,
    },
}

impl Modifier {
    pub(crate) const ROTATION_DEG_RANGE: (f32, f32) = (-360., 360.);
}

fn has_loop(modifiers: &[Modifier]) -> bool {
    modifiers
        .iter()
        .any(|m| matches!(m, Modifier::LoopSubdivide { .. }))
}

type LoopInput<'a> = (&'a [Vec3], &'a [u32]);

pub(super) fn loop_inputs<'a>(
    source: &'a Geometry,
    modifiers: &[Modifier],
    path: &str,
) -> Checked<Option<LoopInput<'a>>> {
    if !has_loop(modifiers) {
        return Ok(None);
    }
    let [Modifier::LoopSubdivide { levels }] = modifiers else {
        return Err(error(
            "loop_subdivide_scope",
            path,
            "Loop must be the only modifier",
        ));
    };
    if *levels != 1 {
        return Err(error(
            "invalid_range",
            &format!("{path}.modifiers[0].levels"),
            "expected exactly one Loop step",
        ));
    }
    match source {
        Geometry::Mesh {
            positions,
            indices,
            normals,
            uv,
        } if normals.is_empty() && uv.is_empty() => Ok(Some((positions, indices))),
        _ => Err(error(
            "loop_subdivide_scope",
            path,
            "Loop requires one direct unpacked mesh without authored normals, UVs or RGB",
        )),
    }
}

pub(super) fn check_loop_object(object: &Object, path: &str) -> Checked<()> {
    if (object.double_sided
        || object.base_color_texture.is_some()
        || object.normal_texture.is_some()
        || object.metallic_roughness_texture.is_some())
        && matches!(&object.geometry, Geometry::Modified { modifiers, .. } if has_loop(modifiers))
    {
        return Err(error(
            "loop_subdivide_scope",
            path,
            "Loop requires one-sided placement and no texture bindings",
        ));
    }
    Ok(())
}

pub(super) fn static_bend_stack(source: &Geometry, modifiers: &[Modifier]) -> bool {
    if !matches!(source, Geometry::Mesh { .. }) {
        return false;
    }
    let prefix = match modifiers {
        [prefix] | [prefix, Modifier::LocalBend { .. }] => prefix,
        _ => return false,
    };
    match prefix {
        Modifier::Rotate { .. } => true,
        Modifier::Scale { factors } => factors.x != factors.y || factors.x != factors.z,
        _ => false,
    }
}

pub(super) fn validate(source: &Geometry, modifiers: &[Modifier], path: &str) -> Checked<()> {
    if !(1..=8).contains(&modifiers.len()) {
        return Err(error(
            "invalid_count",
            &format!("{path}.modifiers"),
            "expected 1..=8 modifiers",
        ));
    }
    for (i, m) in modifiers.iter().enumerate() {
        let p = format!("{path}.modifiers[{i}]");
        match m {
            Modifier::Rotate { degrees } => {
                let (min, max) = Modifier::ROTATION_DEG_RANGE;
                for value in degrees.to_array() {
                    range(value, min, max, &p)?;
                }
            }
            Modifier::Scale { factors } => {
                for value in factors.to_array() {
                    range(value, 0.05, 20., &p)?;
                }
            }
            Modifier::Twist { degrees } => range(*degrees, -180., 180., &p)?,
            Modifier::Taper { bottom, top } => {
                range(*bottom, 0.1, 4., &p)?;
                range(*top, 0.1, 4., &p)?;
            }
            Modifier::LoopSubdivide { .. } => {
                return Err(error(
                    "loop_subdivide_scope",
                    &p,
                    "Loop requires the direct mesh evaluator",
                ));
            }
            Modifier::LocalBend { controller } => {
                if !static_bend_stack(source, modifiers) {
                    return Err(error(
                        "invalid_point_bend",
                        &p,
                        "local_bend must be last after one Rotate or nonuniform Scale on an indexed Mesh",
                    ));
                }
                controller.validate(&format!("{p}.controller"))?;
            }
        }
    }
    Ok(())
}

fn rotation(degrees: Vec3) -> Quat {
    let [x, y, z] = degrees.to_array().map(f32::to_radians);
    Quat::from_rotation_z(z) * Quat::from_rotation_y(y) * Quat::from_rotation_x(x)
}

pub(super) fn affine_only_triangle(prefix: &Modifier, points: [Vec3; 3]) -> Option<[Vec3; 3]> {
    // Static source tessellation loads these positions at a zero placement.
    let local = points.map(|p| Vec3::ZERO + p);
    match prefix {
        Modifier::Rotate { degrees } => {
            let q = rotation(*degrees);
            Some(local.map(|p| q * p))
        }
        Modifier::Scale { factors } => Some(local.map(|p| p * *factors)),
        _ => None,
    }
}

pub(super) fn apply(
    meshes: &mut [Mesh],
    modifiers: &[Modifier],
    position: Vec3,
    path: &str,
) -> Checked<()> {
    for m in modifiers {
        match m {
            Modifier::Scale { factors } => {
                mutate(meshes, |v| {
                    v.position *= *factors;
                    v.normal = (v.normal / *factors).normalize_or_zero();
                });
            }
            Modifier::Rotate { degrees } => {
                let q = rotation(*degrees);
                mutate(meshes, |v| {
                    v.position = q * v.position;
                    v.normal = q * v.normal;
                });
            }
            Modifier::Twist { degrees } => {
                let (lo, span) = y_span(meshes, path)?;
                let slope = degrees.to_radians() / span;
                mutate(meshes, |v| {
                    let q = Quat::from_rotation_y(slope * (v.position.y - lo));
                    v.position = q * v.position;
                    let mut n = q * v.normal;
                    // Inverse transpose of the twist Jacobian, including the
                    // change in azimuth with Y.
                    n.y -= n.dot(Vec3::Y.cross(v.position)) * slope;
                    v.normal = n.normalize_or_zero();
                });
            }
            Modifier::Taper { bottom, top } => {
                let (lo, span) = y_span(meshes, path)?;
                let slope = (*top - *bottom) / span;
                mutate(meshes, |v| {
                    let scale = *bottom + slope * (v.position.y - lo);
                    let p = v.position;
                    let n = v.normal;
                    v.position = Vec3::new(p.x * scale, p.y, p.z * scale);
                    v.normal = Vec3::new(
                        n.x / scale,
                        n.y - slope * (n.x * p.x + n.z * p.z) / scale,
                        n.z / scale,
                    )
                    .normalize_or_zero();
                });
            }
            Modifier::LoopSubdivide { .. } => {
                return Err(error(
                    "loop_subdivide_scope",
                    path,
                    "Loop requires the direct mesh evaluator",
                ));
            }
            Modifier::LocalBend { controller } => {
                if let Some(kernel) = controller.kernel() {
                    // The prefix already supplied post-affine local P/N.
                    // World translation is applied once below, to all vertices.
                    mutate(meshes, |v| kernel.apply(v.position, Vec3::ZERO, v));
                }
            }
        }
    }
    mutate(meshes, |v| v.position += position);
    for mesh in meshes {
        if mesh.vertices.iter().any(|v| {
            !v.position.is_finite()
                || v.position.abs().max_element() > 32768.
                || !v.normal.is_finite()
                || v.normal.length_squared() < 0.9
        }) {
            return Err(error(
                "invalid_modifier",
                path,
                "modified bounds or normals exceed numeric limits",
            ));
        }
        for f in mesh.indices.as_chunks::<3>().0 {
            let [a, b, c] = f.map(|i| mesh.vertices[i as usize]);
            let geometric = (b.position - a.position).cross(c.position - a.position);
            if geometric.length_squared() < 1e-24 {
                return Err(error("invalid_modifier",path,"modifier collapses a triangle; adjust size, world position, or modifier strength"));
            }
        }
    }
    Ok(())
}

fn mutate(meshes: &mut [Mesh], mut f: impl FnMut(&mut Vertex)) {
    for v in meshes.iter_mut().flat_map(|m| m.vertices.iter_mut()) {
        f(v);
    }
}

fn y_span(meshes: &[Mesh], path: &str) -> Checked<(f32, f32)> {
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for v in meshes.iter().flat_map(|m| m.vertices.iter()) {
        lo = lo.min(v.position.y);
        hi = hi.max(v.position.y);
    }
    let span = hi - lo;
    if !span.is_finite() || span < 1e-5 {
        return Err(error(
            "invalid_modifier",
            path,
            "twist and taper require a nonzero vertical extent",
        ));
    }
    Ok((lo, span))
}
