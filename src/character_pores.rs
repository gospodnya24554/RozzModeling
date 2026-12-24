//! Seeded physical dimples, not speckled albedo or renderer-specific shader flags.
//! Each local cup inserts a six-sided lip and a depressed center into a real
//! skin triangle. No boundary vertices move. Each added row uses the complete barycentrically
//! interpolated source skin: only triangles whose joint union fits four slots are used.
use super::{bind_triangles, decode_vertex, identity::unit, FacialForm, BODY, COUNT};
use crate::scene::{Mesh, SceneError, Vertex};
use glam::Vec3;
use serde::{Deserialize, Serialize};
const MAX: usize = 768;
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SkinDetail {
    seed: u32,
    density: f32,
    depth: f32,
}
impl SkinDetail {
    pub(super) fn validate(self, path: &str) -> Result<(), SceneError> {
        for (k, v) in [("density", self.density), ("depth", self.depth)] {
            if !(0.05..=1.).contains(&v) {
                return Err(crate::error(
                    "invalid_range",
                    format!("{path}.skin_detail.{k}"),
                    "expected a finite value in 0.05..=1",
                ));
            }
        }
        Ok(())
    }
    fn cap(self) -> usize {
        (self.density * MAX as f32).round() as usize
    }
}
#[derive(Clone, Copy)]
struct Patch {
    source: usize,
    ids: [u16; 3],
    center: Vec3,
    rim: [Vec3; 6],
    direction: Vec3,
    depth: f32,
}
fn blend(c: [Vec3; 3], v: Vec3) -> Vec3 {
    c[0] + (c[1] - c[0]) * v.y + (c[2] - c[0]) * v.z
}
fn plans(form: FacialForm) -> Vec<Patch> {
    let Some(detail) = form.skin_detail else {
        return vec![];
    };
    let packed = BODY[12..12 + 6 * COUNT].as_chunks::<6>().0;
    let mut candidates = Vec::new();
    for (i, ids) in bind_triangles().enumerate() {
        if matches!(i, 346 | 23291) {
            continue;
        } // Keep the two documented canonical bend landmarks exact.
        let points = ids.map(|j| decode_vertex(packed[usize::from(j)]));
        let m = (points[0] + points[1] + points[2]) / 3.;
        let n = (points[1] - points[0])
            .cross(points[2] - points[0])
            .normalize_or_zero();
        let face = m.y > 0.873
            && m.y < 0.965
            && m.z > 0.008
            && n.z > 0.30
            && !(m.y > 0.918 && m.y < 0.934 && (0.008..0.034).contains(&m.x.abs()))
            && !(m.y > 0.883 && m.y < 0.899 && m.x.abs() < 0.018);
        let trunk = (0.17..0.85).contains(&m.y);
        if (!face && !trunk)
            || points.iter().any(|&v| form.surface_zone(v) != 0)
            || form.surface_zone(m) != 0
            || !crate::rig::admissible_detail_triangle(ids)
        {
            continue;
        }
        let seed = super::identity::mix(detail.seed ^ (i as u32).wrapping_mul(0x9e37_79b9));
        let center = Vec3::new(
            0.30 + 0.35 * unit(seed, 0),
            0.30 + 0.35 * unit(seed, 1),
            0.30 + 0.35 * unit(seed, 2),
        );
        let center = center / center.element_sum();
        let p = blend(points, center);
        let clearance = (0..3)
            .map(|k| {
                let e = points[(k + 1) % 3] - points[k];
                (p - points[k]).cross(e).length() / e.length()
            })
            .fold(f32::INFINITY, f32::min);
        let radius = (0.00015 + 0.00022 * unit(seed, 3)).min(clearance * 0.49);
        if !radius.is_finite() || radius < 0.000098 {
            continue;
        }
        // Front-of-face density is higher; choose the globally lowest ranks
        // rather than the first N body rows. Thus mesh traversal order doesn't
        // starve the chest/arms/legs or concentrate all pores in one patch.
        let priority = unit(seed, 7) * if face { 0.20 } else { 1.0 };
        candidates.push((priority, i, ids, center, radius, seed));
    }
    candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    candidates.truncate(detail.cap());
    candidates.sort_unstable_by_key(|r| r.1);
    candidates
        .into_iter()
        .map(|(_, source, ids, center, radius, seed)| {
            let points = ids.map(|id| decode_vertex(packed[usize::from(id)]));
            let p = blend(points, center);
            let rim = std::array::from_fn(|k| {
                let a = Vec3::AXES[k / 2];
                let next = Vec3::AXES[(k / 2 + 1) % 3];
                let t = if k % 2 == 0 { a } else { (a + next) * 0.5 };
                let r = radius * (0.89 + 0.11 * unit(seed, k as u32 + 10));
                center.lerp(t, r / blend(points, t).distance(p))
            });
            Patch {
                source,
                ids,
                center,
                rim,
                direction: (points[1] - points[0])
                    .cross(points[2] - points[0])
                    .normalize(),
                depth: radius * (0.04 + 0.08 * detail.depth) * (0.85 + 0.15 * unit(seed, 5)),
            }
        })
        .collect()
}
pub(crate) fn pore_donors(form: FacialForm) -> Vec<([u16; 3], Vec3)> {
    plans(form)
        .into_iter()
        .flat_map(|p| {
            p.rim
                .into_iter()
                .chain(std::iter::once(p.center))
                .map(move |w| (p.ids, w))
        })
        .collect()
}
pub(super) fn detail_vertices(form: FacialForm) -> usize {
    form.skin_detail.map_or(0, |s| 7 * s.cap())
}
pub(crate) fn detail_triangles(form: FacialForm) -> usize {
    form.skin_detail.map_or(0, |s| 14 * s.cap())
}
pub(super) fn apply(
    mesh: &mut Mesh,
    form: FacialForm,
    height: f32,
    path: &str,
) -> Result<(), SceneError> {
    let patches = plans(form);
    if patches.is_empty() {
        return Err(crate::error(
            "skin_detail_scope",
            path,
            "no eligible interior skin triangles",
        ));
    }
    mesh.vertices.reserve(patches.len() * 7);
    mesh.indices.reserve(patches.len() * 42);
    for cup in patches {
        let start = mesh.vertices.len() as u32;
        let outside = cup.ids.map(u32::from);
        let verts = outside.map(|id| mesh.vertices[id as usize]);
        let ps = verts.map(|v| v.position);
        let ns = verts.map(|v| v.normal);
        let plane = (ps[1] - ps[0]).cross(ps[2] - ps[0]).normalize();
        let center = blend(ps, cup.center);
        let smooth = blend(ns, cup.center).normalize_or(plane);
        let depth = cup.depth * height;
        for w in &cup.rim {
            let p = blend(ps, *w);
            let radial = p - center;
            let n = blend(ns, *w).normalize_or(plane);
            let slope = (depth / radial.length()) * 0.22;
            let tangent = (radial - n * n.dot(radial)).normalize_or_zero();
            mesh.vertices.push(Vertex {
                position: p,
                normal: (n - tangent * slope).normalize_or(n),
            });
        }
        let bottom = Vertex {
            position: center - cup.direction * depth,
            normal: smooth,
        };
        mesh.vertices.push(bottom);
        if let Some(rgb) = &mut mesh.vertex_rgb {
            let rgb = std::sync::Arc::make_mut(rgb);
            let pigment = rgb[cup.ids[0] as usize];
            rgb.extend_from_slice(&[pigment; 7]);
        }
        let mut emitted = 0;
        for k in 0..3 {
            let (a, b) = (outside[k], outside[(k + 1) % 3]);
            let r = [
                start + 2 * k as u32,
                start + (2 * k as u32 + 1) % 6,
                start + (2 * k as u32 + 2) % 6,
            ];
            for tri in [
                [a, b, r[1]],
                [a, r[1], r[0]],
                [b, r[2], r[1]],
                [r[0], r[1], start + 6],
                [r[1], r[2], start + 6],
            ] {
                let [a, b, c] = tri.map(|j| mesh.vertices[j as usize].position);
                if (b - a).cross(c - a).dot(plane) <= 1e-14 || !bottom.position.is_finite() {
                    return Err(crate::error(
                        "skin_detail_precision",
                        path,
                        "a generated pore folds or collapses at this placement",
                    ));
                }
                if emitted == 0 {
                    mesh.indices[3 * cup.source..3 * cup.source + 3].copy_from_slice(&tri);
                } else {
                    mesh.indices.extend_from_slice(&tri);
                }
                emitted += 1;
            }
        }
    }
    Ok(())
}
