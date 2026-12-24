//! A bounded, read-only ray on the morphed canonical mesh before bend and skin.
use super::inspect::direct_actor;
use crate::{
    character,
    scene::{Geometry, Scene, SceneError, MAX_SCENE_BYTES},
};
use glam::{DVec3, Vec3};
use serde::Serialize;
use std::{collections::BTreeSet, path::Path};

pub(crate) const MAX_ORIGIN_M: f64 = 8.;
pub(crate) const MAX_DIRECTION_COMPONENT: f64 = 1.00005;
pub(crate) const ORIGIN_ARG: &str = "origin_local_m";
pub(crate) const DIRECTION_ARG: &str = "direction_local";

pub(crate) fn argument(path: &str) -> SceneError {
    let message = if path == ORIGIN_ARG {
        "expected three finite actor-local coordinates in -8..=8 metres"
    } else {
        "expected a finite unit direction with three components (squared norm within 0.0001 of 1)"
    };
    crate::error("invalid_surface_ray", path, message)
}

pub(crate) struct SurfaceRay {
    origin: DVec3,
    k: [usize; 3],
    shear: [f64; 3],
}

impl SurfaceRay {
    pub(crate) fn new(origin: [f64; 3], direction: [f64; 3]) -> Result<Self, SceneError> {
        let origin = DVec3::from_array(origin);
        if !origin.is_finite() || origin.abs().max_element() > MAX_ORIGIN_M {
            return Err(argument(ORIGIN_ARG));
        }
        let direction = DVec3::from_array(direction);
        if !direction.is_finite() || (direction.length_squared() - 1.).abs() > 0.0001 {
            return Err(argument(DIRECTION_ARG));
        }
        let d = direction.normalize();
        let [x, y, z] = d.abs().to_array();
        let k2 = if x >= y && x >= z {
            0
        } else if y >= z {
            1
        } else {
            2
        };
        let (mut k0, mut k1) = ((k2 + 1) % 3, (k2 + 2) % 3);
        if d[k2].is_sign_negative() {
            std::mem::swap(&mut k0, &mut k1);
        }
        Ok(Self {
            origin,
            k: [k0, k1, k2],
            shear: [d[k0] / d[k2], d[k1] / d[k2], d[k2].recip()],
        })
    }

    fn project(&self, point: Vec3) -> [f64; 3] {
        let p = point.as_dvec3() - self.origin;
        let [x, y, z] = self.k.map(|i| p[i]);
        let [sx, sy, sz] = self.shear;
        [x - sx * z, y - sy * z, z * sz]
    }

    fn intersect(&self, triangle: [Vec3; 3]) -> Option<(f64, [f64; 3])> {
        // Translate and shear the ray to the origin of the 2-D triangle.
        // Adjacent faces use the same oriented edge arithmetic in reverse;
        // never clamp an off-face point onto the mesh.
        let [a, b, c] = triangle.map(|point| self.project(point));
        let w = [
            c[0] * b[1] - c[1] * b[0],
            a[0] * c[1] - a[1] * c[0],
            b[0] * a[1] - b[1] * a[0],
        ];
        if w.iter().any(|&v| v < 0.) && w.iter().any(|&v| v > 0.) {
            return None;
        }
        let determinant = w.iter().sum::<f64>();
        if determinant == 0. {
            return None;
        }
        let z = (w[0] * a[2] + w[1] * b[2] + w[2] * c[2]) / determinant;
        (z > 0.).then(|| (z, w.map(|v| (v / determinant).max(0.))))
    }
}

#[derive(Serialize)]
pub(crate) struct Surface<'a> {
    actor: &'a str,
    space: &'static str,
    state: &'static str,
    surface_id: &'static str,
    hit: Option<SurfaceHit>,
}

#[derive(Serialize)]
struct SurfaceHit {
    triangle_index: usize,
    vertex_indices: [u16; 3],
    barycentric: [f64; 3],
    // Emit the exact stored f32 location as numbers of the same precision
    // in CLI and MCP. Taking the wire elements back to f32 is lossless.
    anchor_m: [f64; 3],
    distance_m: f64,
}

fn nearest(
    positions: &[Vec3],
    faces: impl Iterator<Item = [u16; 3]>,
    ray: &SurfaceRay,
) -> Option<SurfaceHit> {
    let mut winner: Option<SurfaceHit> = None;
    for (triangle_index, vertex_indices) in faces.enumerate() {
        let points = vertex_indices.map(|s| positions[usize::from(s)]);
        if let Some((distance_m, barycentric)) = ray.intersect(points) {
            // Within 1 pm, retain the earlier canonical face: this is far
            // below the f32 mesh precision but makes shared edges repeatable.
            if winner
                .as_ref()
                .is_some_and(|best| distance_m >= best.distance_m - 1e-12)
            {
                continue;
            }
            let [a, b, c] = points.map(|v| v.as_dvec3());
            let [x, y, z] = barycentric;
            winner = Some(SurfaceHit {
                triangle_index,
                vertex_indices,
                barycentric,
                anchor_m: (a * x + b * y + c * z).as_vec3().to_array().map(f64::from),
                distance_m,
            });
        }
    }
    winner
}

pub(crate) fn lookup<'a>(
    scene: &'a Scene,
    actor: Option<&str>,
    ray: SurfaceRay,
) -> Result<Surface<'a>, SceneError> {
    let object = direct_actor(scene, actor)?;
    let Geometry::Human {
        height,
        build,
        shoulder_width,
        age,
        ..
    } = object.geometry
    else {
        unreachable!("direct_actor selects only direct canonical humans");
    };
    if let Some(form) = object.geometry.facial_form().filter(|f| f.has_detail()) {
        let mut place = crate::scene::Placement::from(object);
        place.position = Vec3::ZERO;
        let mesh = character::generate_facial(
            &place,
            form,
            [height, build, shoulder_width, age],
            &object.id,
        )?;
        let positions = mesh.vertices.iter().map(|v| v.position).collect::<Vec<_>>();
        return Ok(Surface {
            actor: &object.id,
            space: "object_local_m",
            state: "unbent_morphed_bind",
            surface_id: "authored_human_pore_surface_v1",
            hit: nearest(
                &positions,
                mesh.indices
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|f| f.map(|i| i as u16)),
                &ray,
            ),
        });
    }
    let mut positions = Vec::new();
    positions
        .try_reserve_exact(character::budget().0)
        .map_err(|_| {
            crate::error(
                "allocation_failed",
                "surface",
                "could not reserve the canonical local vertices",
            )
        })?;
    if let Some(form) = object.geometry.facial_form() {
        positions.extend(character::facial_positions(
            form,
            [height, build, shoulder_width, age],
        ));
    } else {
        positions.extend(character::form_positions(
            height,
            build,
            shoulder_width,
            age,
        ));
    }
    Ok(Surface {
        actor: &object.id,
        space: "object_local_m",
        state: "unbent_morphed_bind",
        surface_id: "canonical_human_v1",
        hit: nearest(&positions, character::bind_triangles(), &ray),
    })
}

fn triple(value: &str, path: &str) -> Result<[f64; 3], SceneError> {
    let mut parts = value.split(',');
    let mut numbers = [0.; 3];
    for n in &mut numbers {
        *n = parts
            .next()
            .and_then(|v| v.trim().parse().ok())
            .ok_or_else(|| argument(path))?;
    }
    if parts.next().is_some() {
        return Err(argument(path));
    }
    Ok(numbers)
}

pub(crate) fn run_cli(args: &[String]) -> Result<String, SceneError> {
    let mut args = args.iter().map(String::as_str);
    let (mut file, mut actor, mut origin, mut direction) = (None, None, None, None);
    let mut seen = BTreeSet::new();
    while let Some(flag) = args.next() {
        if !matches!(
            flag,
            "--scene" | "--preset" | "--actor" | "--origin" | "--direction"
        ) {
            return Err(crate::error(
                "usage",
                flag,
                "invalid option for pick-rig-surface",
            ));
        }
        if !seen.insert(flag) {
            return Err(crate::error("usage", flag, "duplicate option"));
        }
        let value = args
            .next()
            .filter(|s| !s.is_empty() && !s.starts_with("--"))
            .ok_or_else(|| crate::error("usage", flag, "expected a value"))?;
        match flag {
            "--scene" => file = Some(Path::new(value)),
            "--preset" if value == "human" => (),
            "--preset" => return Err(crate::error("usage", flag, "expected preset human")),
            "--actor" => actor = Some(value),
            "--origin" => origin = Some(triple(value, ORIGIN_ARG)?),
            "--direction" => direction = Some(triple(value, DIRECTION_ARG)?),
            _ => unreachable!("validated options"),
        }
    }
    if file.is_some() && seen.contains("--preset") {
        return Err(crate::error(
            "usage",
            "--scene",
            "supply either --scene or --preset",
        ));
    }
    let ray = SurfaceRay::new(
        origin.ok_or_else(|| {
            crate::error("usage", "--origin", "supply X,Y,Z in actor-local metres")
        })?,
        direction.ok_or_else(|| {
            crate::error(
                "usage",
                "--direction",
                "supply a unit X,Y,Z in actor-local space",
            )
        })?,
    )?;
    let scene = if let Some(file) = file {
        Scene::parse(&crate::read_json(file, MAX_SCENE_BYTES)?)?
    } else {
        crate::character_scene()
    };
    scene.require_no_stock_top()?;
    let surface = lookup(&scene, actor, ray)?;
    serde_json::to_string(
        &serde_json::json!({"ok":true,"command":"pick-rig-surface","surface":surface}),
    )
    .map_err(|e| crate::error("output_json", "stdout", e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_edge_uses_first_face_but_nearby_points_keep_their_own_face() {
        let points = [
            Vec3::new(-1., -1., 3.),
            Vec3::new(1., -1., 3.),
            Vec3::new(1., 1., 3.),
            Vec3::new(-1., 1., 3.),
            Vec3::new(-1., -1., 2.),
            Vec3::new(1., -1., 2.),
            Vec3::new(1., 1., 2.),
            Vec3::new(-1., 1., 2.),
        ];
        let faces = [[0, 1, 2], [4, 6, 7], [4, 6, 5]]; // farther then shared edge, mixed winding
        for (y, face) in [(0., 1), (1e-10, 1), (-1e-10, 2)] {
            let ray = SurfaceRay::new([0., y, 0.], [0., 0., 1.]).unwrap();
            let hit = nearest(&points, faces.into_iter(), &ray).unwrap();
            assert_eq!(hit.triangle_index, face);
            assert!((hit.distance_m - 2.).abs() < 1e-14);
            assert!((hit.barycentric.iter().sum::<f64>() - 1.).abs() < 1e-14);
            assert!(hit.barycentric.into_iter().all(|w| w >= 0.));
        }
    }

    #[test]
    fn tilted_ray_includes_a_real_hit_less_than_one_micron_away() {
        let axis = 2.0_f64.sqrt().recip();
        let ray = SurfaceRay::new([-5e-8, 0., 2. - 5e-8], [axis, 0., axis]).unwrap();
        let (distance, weights) = ray
            .intersect([
                Vec3::new(-1., -1., 2.),
                Vec3::new(1., -1., 2.),
                Vec3::new(0., 1., 2.),
            ])
            .unwrap();
        assert!((distance - 5e-8 / axis).abs() < 1e-14);
        for (actual, expected) in weights.into_iter().zip([0.25, 0.25, 0.5]) {
            assert!((actual - expected).abs() < 1e-14);
        }
    }
}
