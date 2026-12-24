//! Material boundaries of the canonical head. Static backends see ordinary scalar
//! meshes, so the final CPU tracer and a GPU need no per-profile flags or exceptions.
//! Hairline-straddling triangles are clipped deterministically along the exact
//! iso-curve `p.y == hairline(p)` using canonical edge keys, yielding a smooth,
//! crack-free forehead transition with zero sawtooth zig-zags.
use super::{bind_triangles, decode_vertex, FacialForm, BODY, COUNT};
use crate::scene::{Material, Mesh, Vertex};
use std::{collections::HashMap, sync::OnceLock};

#[derive(Default)]
struct HairClipPlan {
    /// Cached signed distance `p.y - hairline(p)` per canonical body vertex.
    dists: Vec<f32>,
    /// Number of canonical body triangles crossing `d == 0`.
    straddle_tris: usize,
    /// Number of unique canonical crossing edges (each introduces 1 vertex in skin & 1 in hair).
    cut_edges: usize,
}

fn hair_plan() -> &'static HairClipPlan {
    static PLAN: OnceLock<HairClipPlan> = OnceLock::new();
    PLAN.get_or_init(|| {
        let packed = BODY[12..12 + 6 * COUNT].as_chunks::<6>().0;
        let dists: Vec<f32> = packed
            .iter()
            .map(|&raw| {
                let p = decode_vertex(raw);
                p.y - FacialForm::hairline(p)
            })
            .collect();
        let mut edges = std::collections::HashSet::new();
        let mut straddle_tris = 0usize;
        for tri in bind_triangles() {
            let inside = tri.map(|id| dists[usize::from(id)] > 0.0);
            if inside[0] != inside[1] || inside[1] != inside[2] {
                straddle_tris += 1;
                for k in 0..3 {
                    let u = tri[k];
                    let v = tri[(k + 1) % 3];
                    if (dists[usize::from(u)] > 0.0) != (dists[usize::from(v)] > 0.0) {
                        edges.insert((u.min(v), u.max(v)));
                    }
                }
            }
        }
        HairClipPlan {
            dists,
            straddle_tris,
            cut_edges: edges.len(),
        }
    })
}

pub(crate) fn hair_clip_extra_triangles(form: FacialForm) -> usize {
    if form.has_hair() {
        2 * hair_plan().straddle_tris
    } else {
        0
    }
}

#[derive(Default)]
struct Group {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    vert_map: HashMap<u32, u32>,
    edge_map: HashMap<(u16, u16), u32>,
}

impl Group {
    fn push_vert(&mut self, id: u32, src: &[Vertex]) -> u32 {
        if let Some(&idx) = self.vert_map.get(&id) {
            return idx;
        }
        let idx = self.vertices.len() as u32;
        self.vertices.push(src[id as usize]);
        self.vert_map.insert(id, idx);
        idx
    }

    fn push_cut(&mut self, u: u16, v: u16, dists: &[f32], src: &[Vertex]) -> u32 {
        let key = (u.min(v), u.max(v));
        if let Some(&idx) = self.edge_map.get(&key) {
            return idx;
        }
        let (a, b) = (usize::from(key.0), usize::from(key.1));
        let da = dists[a];
        let db = dists[b];
        let t = (da / (da - db)).clamp(0.0, 1.0);
        let va = src[a];
        let vb = src[b];
        let pos = va.position.lerp(vb.position, t);
        let normal = va.normal.lerp(vb.normal, t).normalize_or(va.normal);
        let idx = self.vertices.len() as u32;
        self.vertices.push(Vertex {
            position: pos,
            normal,
        });
        self.edge_map.insert(key, idx);
        idx
    }

    fn push_tri(&mut self, a: u32, b: u32, c: u32) {
        let [pa, pb, pc] = [a, b, c].map(|i| self.vertices[i as usize].position);
        if (pb - pa).cross(pc - pa).length_squared() > 1e-18 {
            self.indices.extend_from_slice(&[a, b, c]);
        }
    }
}

pub(crate) fn face_palette_budget(form: FacialForm) -> (usize, usize) {
    let (eye_verts, _, eye_meshes) = super::eyes::eye_budget(form);
    let (lock_verts, _, lock_meshes) = super::hair::hair_lock_budget(form);
    let (cloth_verts, _, cloth_meshes) = super::clothing::clothing_budget(form);
    if !form.has_pigment() {
        return (COUNT + super::pores::detail_vertices(form), 1);
    }
    let hair_extra_verts = if form.has_hair() {
        // Worst case: every cut edge adds 1 vertex to skin and 1 to hair,
        // plus shared boundary vertices referenced on both sides.
        let plan = hair_plan();
        2 * plan.cut_edges + 2 * plan.straddle_tris
    } else {
        0
    };
    let parts = if form.has_hair() { 2 } else { 1 };
    (
        COUNT
            + super::pores::detail_vertices(form)
            + hair_extra_verts
            + eye_verts
            + lock_verts
            + cloth_verts,
        parts + eye_meshes + lock_meshes + cloth_meshes,
    )
}

pub(crate) fn split_static_head(
    out: &mut Vec<Mesh>,
    mut mesh: Mesh,
    face: FacialForm,
    material: Material,
) {
    if !face.has_hair() {
        let mut eyes = Vec::new();
        super::eyes::append_eyes(&mut eyes, &mesh.vertices, face, material.base_color);
        super::clothing::append_outfit_and_beard(&mut eyes, &mesh.vertices, face);
        // Strip bind-time vertex_rgb so static backends see ordinary scalar materials.
        mesh.vertex_rgb = None;
        mesh.material.base_color = material.base_color;
        out.push(mesh);
        out.extend(eyes);
        return;
    }
    let plan = hair_plan();
    let dists = &plan.dists;
    let mut groups = [Group::default(), Group::default()];
    let base_tris = bind_triangles().count();
    for (ti, &tri) in mesh.indices.as_chunks::<3>().0.iter().enumerate() {
        // Extra pore triangles beyond the canonical body are verified interior skin.
        if ti >= base_tris || tri.iter().any(|&id| id as usize >= COUNT) {
            let g = &mut groups[0];
            let a = g.push_vert(tri[0], &mesh.vertices);
            let b = g.push_vert(tri[1], &mesh.vertices);
            let c = g.push_vert(tri[2], &mesh.vertices);
            g.push_tri(a, b, c);
            continue;
        }
        let ids = [tri[0] as u16, tri[1] as u16, tri[2] as u16];
        let in_hair = ids.map(|id| dists[usize::from(id)] > 0.0);
        let hair_count = in_hair.iter().filter(|&&b| b).count();
        match hair_count {
            0 => {
                let g = &mut groups[0];
                let a = g.push_vert(tri[0], &mesh.vertices);
                let b = g.push_vert(tri[1], &mesh.vertices);
                let c = g.push_vert(tri[2], &mesh.vertices);
                g.push_tri(a, b, c);
            }
            3 => {
                let g = &mut groups[1];
                let a = g.push_vert(tri[0], &mesh.vertices);
                let b = g.push_vert(tri[1], &mesh.vertices);
                let c = g.push_vert(tri[2], &mesh.vertices);
                g.push_tri(a, b, c);
            }
            1 | 2 => {
                // Rotate so index 0 is the lone vertex on its side of the hairline.
                let lone_is_hair = hair_count == 1;
                let rot = (0..3)
                    .find(|&k| in_hair[k] == lone_is_hair)
                    .expect("straddling triangle has a lone vertex");
                let v0 = ids[rot];
                let v1 = ids[(rot + 1) % 3];
                let v2 = ids[(rot + 2) % 3];
                let lone_group = usize::from(lone_is_hair);
                let pair_group = 1 - lone_group;
                // Preserve exact CCW winding: [v0, e01, e02] and [e01, v1, v2], [e01, v2, e02].
                {
                    let g = &mut groups[lone_group];
                    let a = g.push_vert(u32::from(v0), &mesh.vertices);
                    let e01 = g.push_cut(v0, v1, dists, &mesh.vertices);
                    let e02 = g.push_cut(v0, v2, dists, &mesh.vertices);
                    g.push_tri(a, e01, e02);
                }
                {
                    let g = &mut groups[pair_group];
                    let e01 = g.push_cut(v0, v1, dists, &mesh.vertices);
                    let b = g.push_vert(u32::from(v1), &mesh.vertices);
                    let c = g.push_vert(u32::from(v2), &mesh.vertices);
                    let e02 = g.push_cut(v0, v2, dists, &mesh.vertices);
                    g.push_tri(e01, b, c);
                    g.push_tri(e01, c, e02);
                }
            }
            _ => unreachable!(),
        }
    }
    for (kind, g) in groups.into_iter().enumerate() {
        if g.indices.is_empty() {
            continue;
        }
        out.push(Mesh {
            double_sided: false,
            vertex_rgb: None,
            paint: None,
            normal_paint: None,
            metallic_roughness: None,
            uv: Vec::new(),
            vertices: g.vertices,
            indices: g.indices,
            material: Material {
                base_color: face.pigment(kind, material.base_color),
                roughness: if kind == 1 { 0.68 } else { material.roughness },
                ..material
            },
        });
    }
    super::eyes::append_eyes(out, &mesh.vertices, face, material.base_color);
    super::hair::append_hair(out, &mesh.vertices, face);
    super::clothing::append_outfit_and_beard(out, &mesh.vertices, face);
}
