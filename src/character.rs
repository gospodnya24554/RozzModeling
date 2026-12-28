//! Bounded adult form morphs on a CC0 MakeHuman body surface.
//! The bundled asset and quantization recipe are documented in assets/ASSET-LICENSES.md.
#[path = "character_clothing.rs"]
mod clothing;
#[path = "character_details.rs"]
mod details;
#[path = "character_eyes.rs"]
mod eyes;
#[path = "character_facial_form.rs"]
mod facial_form;
#[path = "character_hair.rs"]
mod hair;
#[path = "character_identity.rs"]
mod identity;
#[path = "character_pores.rs"]
mod pores;
pub(crate) use clothing::clothing_triangles;
pub(crate) use eyes::eye_triangles;
#[cfg(test)]
pub(crate) use eyes::lip_index_count;
pub(crate) use facial_form::FacialForm;
pub(crate) use hair::hair_locks_triangles;
pub(crate) use head_palette::hair_clip_extra_triangles;
pub(crate) use pores::{detail_triangles, pore_donors};

use crate::scene::{Mesh, Placement, PointBend, SceneError, Vertex};
use glam::{Quat, Vec3};

pub(crate) const BODY: &[u8] = include_bytes!("../assets/human-body.rzm");
const COUNT: usize = u32::from_le_bytes([BODY[4], BODY[5], BODY[6], BODY[7]]) as usize;
const TRIANGLES: usize = u32::from_le_bytes([BODY[8], BODY[9], BODY[10], BODY[11]]) as usize;
const _: () = assert!(BODY.len() == 12 + 6 * (COUNT + TRIANGLES));

pub const fn budget() -> (usize, usize) {
    (COUNT, TRIANGLES)
}

fn bell(x: f32, center: f32, width: f32) -> f32 {
    let x = ((x - center) / width).abs().min(1.0);
    let t = 1.0 - x * x;
    t * t
}

pub(crate) fn deform(p: Vec3, build: f32, shoulder: f32, age: f32) -> Vec3 {
    let y = p.y;
    let torso = bell(y, 0.635, 0.24);
    let pelvis = bell(y, 0.52, 0.15);
    let legs = bell(y, 0.36, 0.28);
    let jaw = bell(y, 0.88, 0.08);
    let collar = bell(y, 0.775, 0.14);
    let side = (p.x.abs() * 25.0).min(1.0);
    let maturity = ((age - 42.0) / 38.0).clamp(-1.0, 1.0);

    let x_scale = 1.0
        + build * (0.14 * torso + 0.07 * pelvis + 0.06 * legs)
        + 0.10 * collar * side * shoulder
        + 0.025 * jaw * maturity;
    let z_scale =
        1.0 + build * (0.18 * torso + 0.10 * pelvis + 0.055 * legs) + 0.032 * jaw * maturity;
    let postural_curve = y * y * (0.016 * maturity - (y - 0.56) * 0.027 * maturity);
    Vec3::new(p.x * x_scale, y, p.z * z_scale + postural_curve)
}

#[inline]
fn decode_vertex([x, xx, y, yy, z, zz]: [u8; 6]) -> Vec3 {
    let decode = |lo, hi| f32::from(i16::from_le_bytes([lo, hi])) * (1.0 / 32767.0);
    Vec3::new(decode(x, xx), decode(y, yy), decode(z, zz))
}

#[inline]
fn form_vertex(packed: [u8; 6], height: f32, build: f32, shoulder_width: f32, age: f32) -> Vec3 {
    deform(decode_vertex(packed), build, shoulder_width, age) * height
}

pub(crate) fn form_positions(
    height: f32,
    build: f32,
    shoulder_width: f32,
    age: f32,
) -> impl Iterator<Item = Vec3> {
    let boundary = 12 + 6 * COUNT;
    BODY[12..boundary]
        .as_chunks::<6>()
        .0
        .iter()
        .map(move |&packed| form_vertex(packed, height, build, shoulder_width, age))
}

pub(crate) fn facial_positions(face: FacialForm, shape: [f32; 4]) -> impl Iterator<Item = Vec3> {
    let [height, build, shoulder, age] = shape;
    let prepared = face.prepare();
    BODY[12..12 + 6 * COUNT]
        .as_chunks::<6>()
        .0
        .iter()
        .map(move |&packed| {
            let local = decode_vertex(packed);
            prepared.apply(local, deform(local, build, shoulder, age)) * height
        })
}

fn decode_triangle([a, b, c, d, e, f]: [u8; 6]) -> [u16; 3] {
    [[a, b], [c, d], [e, f]].map(u16::from_le_bytes)
}

pub(crate) fn bind_triangles() -> impl Iterator<Item = [u16; 3]> {
    BODY[12 + 6 * COUNT..]
        .as_chunks::<6>()
        .0
        .iter()
        .copied()
        .map(decode_triangle)
}

/// Resolve a fixed canonical triangle without constructing a mesh or scanning vertices.
pub(crate) fn bind_triangle(
    triangle: usize,
    height: f32,
    build: f32,
    shoulder_width: f32,
    age: f32,
) -> ([u16; 3], [Vec3; 3]) {
    let boundary = 12 + 6 * COUNT;
    let indices = decode_triangle(BODY[boundary..].as_chunks::<6>().0[triangle]);
    let vertices = BODY[12..boundary].as_chunks::<6>().0;
    let positions =
        indices.map(|i| form_vertex(vertices[usize::from(i)], height, build, shoulder_width, age));
    (indices, positions)
}

pub(crate) fn facial_triangle(
    triangle: usize,
    face: FacialForm,
    shape: [f32; 4],
) -> ([u16; 3], [Vec3; 3]) {
    let [height, build, shoulder, age] = shape;
    let prepared = face.prepare();
    let boundary = 12 + 6 * COUNT;
    let indices = decode_triangle(BODY[boundary..].as_chunks::<6>().0[triangle]);
    let packed = BODY[12..boundary].as_chunks::<6>().0;
    (
        indices,
        indices.map(|i| {
            let local = decode_vertex(packed[usize::from(i)]);
            prepared.apply(local, deform(local, build, shoulder, age)) * height
        }),
    )
}

pub fn generate(o: &Placement, height: f32, build: f32, shoulder_width: f32, age: f32) -> Mesh {
    generate_positions(o, form_positions(height, build, shoulder_width, age))
}

fn generate_positions(o: &Placement, local: impl Iterator<Item = Vec3>) -> Mesh {
    let boundary = 12 + 6 * COUNT;
    let mut vertices: Vec<Vertex> = local
        .map(|position| Vertex {
            position: position + o.position,
            normal: Vec3::ZERO,
        })
        .collect();
    let indices: Vec<u32> = BODY[boundary..]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&i| u32::from(u16::from_le_bytes(i)))
        .collect();
    for &[a, b, c] in indices.as_chunks::<3>().0 {
        let [a, b, c] = [a as usize, b as usize, c as usize];
        let normal = (vertices[b].position - vertices[a].position)
            .cross(vertices[c].position - vertices[a].position);
        vertices[a].normal += normal;
        vertices[b].normal += normal;
        vertices[c].normal += normal;
    }
    for v in &mut vertices {
        v.normal = v.normal.try_normalize().unwrap_or(Vec3::Y);
    }
    Mesh {
        double_sided: false,
        vertex_rgb: None,
        normal_paint: None,
        metallic_roughness: None,
        paint: None,
        uv: Vec::new(),
        vertices,
        indices,
        material: o.material,
    }
}

/// One checked static body, with final placed f32 normals. The unaffected
/// source triangles follow the same accumulation/order as the old generator.
pub(crate) fn generate_facial(
    o: &Placement,
    face: FacialForm,
    shape: [f32; 4],
    path: &str,
) -> Result<Mesh, SceneError> {
    let mut mesh = generate_facial_raw(o, face, shape, path)?;
    if face.identity.is_none() && !face.has_detail() && !face.wide_targets() {
        return Ok(mesh);
    }
    let w = face.weights();
    let active = w.iter().filter(|&&v| v > 0.).count();
    // A standard glTF target interpolates NORMAL deltas from a neutral bind.
    // Recomputing normals only from the intermediate geometry is not the same
    // operation, especially on the wall of a pore. Use exactly the file's
    // target convention in the native preview; preserve all legacy outputs.
    if active == 0 || (active == 1 && w.contains(&1.)) {
        return Ok(mesh);
    }
    let neutral = generate_facial_raw(o, face.with_weights([0.; 4]), shape, path)?;
    let base = neutral
        .vertices
        .into_iter()
        .map(|v| v.normal)
        .collect::<Vec<_>>();
    for (v, &normal) in mesh.vertices.iter_mut().zip(&base) {
        v.normal = normal;
    }
    for (i, &weight) in w.iter().enumerate() {
        if weight > 0. {
            let mut unit = [0.; 4];
            unit[i] = 1.;
            let target = generate_facial_raw(o, face.with_weights(unit), shape, path)?;
            for ((v, t), n) in mesh.vertices.iter_mut().zip(target.vertices).zip(&base) {
                v.normal += (t.normal - *n) * weight;
            }
        }
    }
    for v in &mut mesh.vertices {
        v.normal = v.normal.try_normalize().ok_or_else(|| {
            crate::error(
                "facial_form_precision",
                path,
                "expression produces a non-normalizable shading normal",
            )
        })?;
    }
    Ok(mesh)
}
fn generate_facial_raw(
    o: &Placement,
    face: FacialForm,
    shape: [f32; 4],
    path: &str,
) -> Result<Mesh, SceneError> {
    let mut mesh = generate_positions(o, facial_positions(face, shape));
    if face.has_pigment() {
        let rgb = BODY[12..12 + 6 * COUNT]
            .as_chunks::<6>()
            .0
            .iter()
            .map(|&v| face.pigment(face.surface_zone(decode_vertex(v)), o.material.base_color))
            .collect();
        mesh.vertex_rgb = Some(std::sync::Arc::new(rgb));
        mesh.material.base_color = Vec3::ONE;
    }
    let extended = face.extended();
    let body_identity = face.identity.is_some();
    let packed = BODY[12..12 + 6 * COUNT].as_chunks::<6>().0;
    let [h, b, sh, age] = shape;
    for (i, face) in mesh.indices.as_chunks::<3>().0.iter().enumerate() {
        let [a, b1, c] = face.map(|id| mesh.vertices[id as usize].position);
        let cross = (b1 - a).cross(c - a);
        let area = cross.length_squared();
        // The small f32 world placement budget is also verified on actual
        // triangles. Only the strictly local facial band needs an old/new
        // orientation test, but every generated face needs positive area.
        let flips = face.iter().any(|&id| {
            let y = decode_vertex(packed[id as usize]).y;
            if body_identity {
                true
            } else if extended {
                y >= 0.858
            } else {
                (0.868..=0.924).contains(&y)
            }
        }) && {
            let [q, r, s] =
                face.map(|id| form_vertex(packed[id as usize], h, b, sh, age) + o.position);
            let old = (r - q).cross(s - q);
            cross.dot(old) <= 0.25 * old.length_squared()
        };
        if !area.is_finite() || area < 1e-24 || flips {
            return Err(crate::error(
                "facial_form_precision",
                format!("{path}.triangles[{i}]"),
                "face form would collapse or reverse an emitted triangle at this placement",
            ));
        }
    }
    if mesh
        .vertices
        .iter()
        .any(|v| !v.position.is_finite() || !v.normal.is_normalized())
    {
        return Err(crate::error(
            "facial_form_precision",
            path,
            "face form requires finite positions and unit normals",
        ));
    }
    if face.has_detail() {
        pores::apply(&mut mesh, face, shape[0], path)?;
    }
    Ok(mesh)
}

#[path = "character_head_palette.rs"]
mod head_palette;
pub(crate) use head_palette::{face_palette_budget, split_static_head};
/// A neutral bind and two genuine additive glTF POSITION/NORMAL targets.
/// Skeleton, material and canonical vertex order never change.
pub(crate) fn face_targets(
    placement: &Placement,
    face: FacialForm,
    shape: [f32; 4],
) -> Result<(Mesh, crate::glb_anim::FaceTargets), SceneError> {
    let base = generate_facial(placement, face.with_weights([0.; 4]), shape, "facial_form")?;
    let make = |w| -> Result<Vec<Vertex>, SceneError> {
        let expression = generate_facial(placement, face.with_weights(w), shape, "facial_form")?;
        Ok(expression
            .vertices
            .into_iter()
            .zip(&base.vertices)
            .map(|(p, b)| Vertex {
                position: p.position - b.position,
                normal: p.normal - b.normal,
            })
            .collect())
    };
    let count = if face.wide_targets() { 4 } else { 2 };
    let mut deltas = Vec::with_capacity(count);
    for k in 0..count {
        let mut w = [0.; 4];
        w[k] = 1.;
        deltas.push(make(w)?);
    }
    Ok((
        base,
        crate::glb_anim::FaceTargets {
            weights: face.weights()[..count].to_vec(),
            deltas,
        },
    ))
}

/// Compute the original surface and world-space normals identically with or without a bend.
/// No extra mesh, no per-frame controller pass. Translated meshes re-read compact positions
/// once to avoid cancellation when testing local support; untouched vertices are never written.
pub(crate) fn generate_controlled(
    o: &Placement,
    height: f32,
    build: f32,
    shoulder_width: f32,
    age: f32,
    bend: Option<&PointBend>,
) -> Mesh {
    let mut mesh = generate(o, height, build, shoulder_width, age);
    if let Some(kernel) = bend.and_then(PointBend::kernel) {
        if o.position == Vec3::ZERO {
            for v in &mut mesh.vertices {
                kernel.apply(v.position, o.position, v);
            }
        } else {
            for (v, local) in
                mesh.vertices
                    .iter_mut()
                    .zip(form_positions(height, build, shoulder_width, age))
            {
                kernel.apply(local, o.position, v);
            }
        }
    }
    mesh
}

/// Shared bind-to-pose CPU skinning. The canonical Human and generated native
/// creatures use the same parent-relative palette and exact four-slot order.
#[inline]
pub(crate) fn skin_weighted_vertex<J: Copy + Into<usize>>(
    rest: Vertex,
    joints: [J; 4],
    weights: [f32; 4],
    palette: impl Fn(usize) -> (Quat, Vec3),
    origin: Vec3,
) -> Vertex {
    let mut p = Vec3::ZERO;
    let mut n = Vec3::ZERO;
    for (id, weight) in joints.into_iter().zip(weights) {
        if weight == 0.0 {
            continue;
        }
        let (q, offset) = palette(id.into());
        p += (q * rest.position + offset) * weight;
        n += (q * rest.normal) * weight;
    }
    Vertex {
        position: p + origin,
        normal: n.normalize_or(rest.normal),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::Scene;

    #[test]
    fn adult_morph_preserves_human_topology_and_enacts_all_parameters() {
        let scene = Scene::demo();
        let body = Placement {
            position: scene.objects[0].position,
            material: scene.objects[0].material,
        };
        let base = generate(&body, 1.75, 0.0, 0.0, 42.0);
        let close = |a: f32, b: f32| (a - b).abs() < 0.0001;
        let lo = base
            .vertices
            .iter()
            .map(|v| v.position.y)
            .fold(f32::INFINITY, f32::min);
        let hi = base
            .vertices
            .iter()
            .map(|v| v.position.y)
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(close(hi - lo, 1.75));
        assert_eq!((base.vertices.len(), base.indices.len() / 3), budget());
        for (h, b, sh, age) in [
            (0.9, 0., 0., 42.),
            (1.75, -1., 0., 42.),
            (1.75, 0., 1., 42.),
            (1.75, 0., 0., 80.),
            (2.35, 1., -1., 18.),
        ] {
            let mesh = generate(&body, h, b, sh, age);
            assert_eq!(mesh.indices, base.indices);
            assert!(mesh
                .vertices
                .iter()
                .zip(&base.vertices)
                .any(|(a, b)| a.position != b.position));
            assert!(mesh
                .vertices
                .iter()
                .all(|v| v.position.is_finite() && close(v.normal.length(), 1.0)));
            for &idx in mesh.indices.as_chunks::<3>().0 {
                let [a, b, c] = idx.map(|i| mesh.vertices[i as usize].position);
                assert!((b - a).cross(c - a).length_squared() > 0.0);
            }
        }
    }
}

#[cfg(test)]
#[path = "character_facial_form_tests.rs"]
mod facial_form_tests;

#[cfg(test)]
#[path = "character_authored_tests.rs"]
mod authored_r148_tests;
