//! Anatomical anterior eyeball geometry plus sculpted upper eyelashes and
//! eyebrow arches seated directly on deformed canonical MakeHuman landmarks.
//! Every part uses standard scalar PBR materials so CPU raster, CPU path
//! tracing, GPU Vulkan, and GLB export all render identical geometry with zero
//! per-profile shader flags.
use super::{bind_triangles, decode_vertex, FacialForm, BODY, COUNT};
use crate::{
    scene::{Material, Mesh, Vertex},
    texture::{BaseColorFilter, Image, Paint},
};
use glam::{Vec2, Vec3};
use std::{collections::HashMap, f32::consts::TAU, sync::OnceLock};

/// Canonical landmark vertex indices in `assets/human-body.rzm`.
/// Tuple order: `(inner_corner, outer_corner, lower_lid, upper_lid)`.
const EYE_LANDMARKS: [[usize; 4]; 2] = [
    [13360, 7780, 7787, 7774], // +X (anatomical left)
    [6764, 1088, 1095, 1082],  // -X (anatomical right)
];

/// Canonical upper-eyelash landmark chains (inner corner → outer corner).
const LASH_LANDMARKS: [[usize; 5]; 2] = [
    [13360, 6838, 7774, 7750, 7780], // +X (anatomical left)
    [6764, 54, 1082, 1058, 1088],    // -X (anatomical right)
];

/// Canonical lower-eyelash landmark chains (inner corner → outer corner).
const LOWER_LASH_LANDMARKS: [[usize; 5]; 2] = [
    [13360, 6834, 6828, 13373, 7780], // +X (anatomical left)
    [6764, 50, 44, 6777, 1088],       // -X (anatomical right)
];

/// Canonical brow-ridge landmark chains (inner head → peak arch → outer tail).
const BROW_LANDMARKS: [[usize; 5]; 2] = [
    [7006, 7002, 6998, 7005, 11869], // +X (anatomical left)
    [233, 229, 224, 232, 5261],      // -X (anatomical right)
];

const LASH_SAMPLES: usize = 10;
const BROW_SAMPLES: usize = 12;
const LASH_VERTICES_PER_EYE: usize = 4 * LASH_SAMPLES; // upper + lower lashes
const LASH_TRIANGLES_PER_EYE: usize = 4 * (LASH_SAMPLES - 1);
const BROW_VERTICES_PER_EYE: usize = 2 * BROW_SAMPLES;
const BROW_TRIANGLES_PER_EYE: usize = 2 * (BROW_SAMPLES - 1);

const SEGMENTS: usize = 24;
const PUPIL_THETAS: [f32; 2] = [6.0, 12.0];
const IRIS_THETAS: [f32; 3] = [12.0, 20.0, 28.0];
const LIMBAL_THETAS: [f32; 2] = [28.0, 32.0];
const SCLERA_THETAS: [f32; 4] = [32.0, 50.0, 72.0, 108.0];

pub(crate) const EYE_MESHES: usize = 7; // pupil, iris, limbal, sclera, lashes, brows, lips
pub(crate) const EYE_VERTICES_PER_EYE: usize = (1 + PUPIL_THETAS.len() * SEGMENTS)
    + IRIS_THETAS.len() * SEGMENTS
    + LIMBAL_THETAS.len() * SEGMENTS
    + SCLERA_THETAS.len() * SEGMENTS
    + LASH_VERTICES_PER_EYE
    + BROW_VERTICES_PER_EYE;
pub(crate) const EYE_TRIANGLES_PER_EYE: usize = (SEGMENTS
    + (PUPIL_THETAS.len() - 1) * 2 * SEGMENTS)
    + (IRIS_THETAS.len() - 1) * 2 * SEGMENTS
    + (LIMBAL_THETAS.len() - 1) * 2 * SEGMENTS
    + (SCLERA_THETAS.len() - 1) * 2 * SEGMENTS
    + LASH_TRIANGLES_PER_EYE
    + BROW_TRIANGLES_PER_EYE;

struct LipPlan {
    src_ids: Vec<usize>,
    indices: Vec<u32>,
}

/// Precompute the canonical forward-facing vermilion lip patch once so it
/// tracks every smile, frown, jaw, age, and identity deformation automatically.
#[cfg(test)]
pub(crate) fn lip_index_count() -> usize {
    lip_plan().indices.len()
}

fn lip_plan() -> &'static LipPlan {
    static PLAN: OnceLock<LipPlan> = OnceLock::new();
    PLAN.get_or_init(|| {
        let packed = BODY[12..12 + 6 * COUNT].as_chunks::<6>().0;
        let in_lip = |id: u16| -> bool {
            let p = decode_vertex(packed[usize::from(id)]);
            if p.z < 0.0215 {
                return false;
            }
            let dx = p.x / 0.0128;
            let dy = (p.y - 0.8868) / 0.0068;
            dx * dx + dy * dy <= 1.0
        };
        let mut remap = HashMap::<u16, u32>::new();
        let mut src_ids = Vec::new();
        let mut indices = Vec::new();
        for tri in bind_triangles() {
            if !in_lip(tri[0]) || !in_lip(tri[1]) || !in_lip(tri[2]) {
                continue;
            }
            let pa = decode_vertex(packed[usize::from(tri[0])]);
            let pb = decode_vertex(packed[usize::from(tri[1])]);
            let pc = decode_vertex(packed[usize::from(tri[2])]);
            // Skip recessed throat/inner-mouth triangles so only visible outer lips emit.
            let n = (pb - pa).cross(pc - pa);
            if n.z <= 0.0 {
                continue;
            }
            for &id in &tri {
                let idx = *remap.entry(id).or_insert_with(|| {
                    let next = src_ids.len() as u32;
                    src_ids.push(usize::from(id));
                    next
                });
                indices.push(idx);
            }
        }
        LipPlan { src_ids, indices }
    })
}

pub(crate) fn eye_budget(form: FacialForm) -> (usize, usize, usize) {
    if form.has_eyes() {
        let lip = lip_plan();
        (
            2 * EYE_VERTICES_PER_EYE + lip.src_ids.len(),
            2 * EYE_TRIANGLES_PER_EYE + lip.indices.len() / 3,
            EYE_MESHES,
        )
    } else {
        (0, 0, 0)
    }
}

pub(crate) fn eye_triangles(form: FacialForm) -> usize {
    eye_budget(form).1
}

struct EyeFrame {
    center: Vec3,
    radius: f32,
    right: Vec3,
    up: Vec3,
    forward: Vec3,
}

impl EyeFrame {
    fn from_landmarks(
        verts: &[Vertex],
        ids: [usize; 4],
        mirror: bool,
        eye_size: f32,
    ) -> Option<Self> {
        let [inner, outer, lower, upper] = [
            verts.get(ids[0])?.position,
            verts.get(ids[1])?.position,
            verts.get(ids[2])?.position,
            verts.get(ids[3])?.position,
        ];
        let horiz = if mirror { inner - outer } else { outer - inner };
        let width = horiz.length();
        if !width.is_finite() || width < 1e-5 {
            return None;
        }
        let right = horiz / width;
        let raw_up = upper - lower;
        let up_orth = raw_up - right * raw_up.dot(right);
        let up = up_orth.try_normalize()?;
        let forward = right.cross(up).try_normalize()?;
        let radius = width * (0.52 + 0.04 * eye_size);
        let lid_mid = (lower + upper) * 0.5;
        let center = lid_mid - forward * (radius * 0.80);
        Some(Self {
            center,
            radius,
            right,
            up,
            forward,
        })
    }

    fn sample(&self, theta_deg: f32, phi: f32) -> Vertex {
        let (st, ct) = theta_deg.to_radians().sin_cos();
        let (sp, cp) = phi.sin_cos();
        let normal = (self.forward * ct + (self.right * cp + self.up * sp) * st).normalize();
        Vertex {
            position: self.center + normal * self.radius,
            normal,
        }
    }
}

fn empty_mesh(material: Material) -> Mesh {
    Mesh {
        double_sided: false,
        vertex_rgb: None,
        paint: None,
        normal_paint: None,
        metallic_roughness: None,
        uv: Vec::new(),
        vertices: Vec::new(),
        indices: Vec::new(),
        material,
    }
}

fn append_cap(dst: &mut Mesh, frame: &EyeFrame, thetas: &[f32]) {
    let base = dst.vertices.len() as u32;
    dst.vertices.push(frame.sample(0.0, 0.0));
    for &theta in thetas {
        for s in 0..SEGMENTS {
            let phi = (s as f32) * (TAU / SEGMENTS as f32);
            dst.vertices.push(frame.sample(theta, phi));
        }
    }
    let seg = SEGMENTS as u32;
    for s in 0..seg {
        let next = (s + 1) % seg;
        dst.indices
            .extend_from_slice(&[base, base + 1 + s, base + 1 + next]);
    }
    for ring in 0..(thetas.len() - 1) as u32 {
        let r0 = base + 1 + ring * seg;
        let r1 = r0 + seg;
        for s in 0..seg {
            let next = (s + 1) % seg;
            let [a, b, c, d] = [r0 + s, r0 + next, r1 + s, r1 + next];
            dst.indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
}

fn append_iris_band(dst: &mut Mesh, frame: &EyeFrame, thetas: &[f32]) {
    let base = dst.vertices.len() as u32;
    for &theta in thetas {
        let r = ((theta - 6.0) / 26.0).clamp(0.08, 0.96);
        for s in 0..SEGMENTS {
            let phi = (s as f32) * (TAU / SEGMENTS as f32);
            let (sp, cp) = phi.sin_cos();
            dst.vertices.push(frame.sample(theta, phi));
            dst.uv.push(Vec2::new(
                (0.5 + r * 0.48 * cp).clamp(0.004, 0.996),
                (0.5 - r * 0.48 * sp).clamp(0.004, 0.996),
            ));
        }
    }
    let seg = SEGMENTS as u32;
    for ring in 0..(thetas.len() - 1) as u32 {
        let r0 = base + ring * seg;
        let r1 = r0 + seg;
        for s in 0..seg {
            let next = (s + 1) % seg;
            let [a, b, c, d] = [r0 + s, r0 + next, r1 + s, r1 + next];
            dst.indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
}

/// Cached `128×128` RGBA8 radial fibrous iris texture multiplied by `eye_color`.
/// Preserves exact `material.base_color` while rendering realistic crypts, warm
/// pupillary collarette, soft dark limbal bleed, and upper-eyelid shadow.
fn iris_fiber_image() -> Option<Image> {
    static IMG: OnceLock<Option<Image>> = OnceLock::new();
    IMG.get_or_init(|| {
        const S: u32 = 128;
        let mut rgba = Vec::with_capacity((S * S * 4) as usize);
        for y in 0..S {
            let ny = 1.0 - (y as f32 / (S - 1) as f32) * 2.0; // +1 top, -1 bottom
            for x in 0..S {
                let nx = (x as f32 / (S - 1) as f32) * 2.0 - 1.0;
                let r = (nx * nx + ny * ny).sqrt().clamp(0.0, 1.4);
                let phi = ny.atan2(nx);
                // Multi-frequency radial iris stroma fibers + organic angular wobble.
                let wob = (r * 9.0 + phi * 5.0).sin() * 0.04;
                let a = phi + wob;
                let f1 = (a * 19.0).sin() * 0.5 + 0.5;
                let f2 = (a * 41.0 + 1.3).sin() * 0.5 + 0.5;
                let f3 = (a * 79.0 + 2.7).sin() * 0.5 + 0.5;
                let crypts = (f1 * 0.34 + f2 * 0.42 + f3 * 0.24).powf(1.25);
                let ring_wave = ((r * 22.0).sin() * 0.5 + 0.5) * 0.14;
                // Inner warm collarette ring around pupil & dark feathered limbal edge.
                let collarette = (-(r - 0.36).powi(2) / 0.018).exp();
                let limbal_fade = 1.0 - ((r - 0.68) / 0.28).clamp(0.0, 1.0).powi(2) * 0.58;
                // Subtle natural shadow cast by upper eyelid over top of iris.
                let upper_ao = 1.0 - ((ny - 0.15) / 0.85).clamp(0.0, 1.0) * 0.28;
                let base_lum = (0.52 + 0.58 * crypts + ring_wave) * limbal_fade * upper_ao;
                let rr = (base_lum + collarette * 0.26).clamp(0.18, 1.0);
                let gg = (base_lum + collarette * 0.18).clamp(0.18, 1.0);
                let bb = (base_lum + collarette * 0.05).clamp(0.16, 1.0);
                rgba.extend_from_slice(&[
                    (rr * 255.0).round() as u8,
                    (gg * 255.0).round() as u8,
                    (bb * 255.0).round() as u8,
                    255,
                ]);
            }
        }
        let mut png_bytes = Vec::with_capacity(12 * 1024);
        {
            let mut enc = png::Encoder::new(&mut png_bytes, S, S);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            let mut writer = enc.write_header().ok()?;
            writer.write_image_data(&rgba).ok()?;
        }
        Image::new(png_bytes).ok()
    })
    .clone()
}

/// Cached `128×32` RGBA8 feathered alpha-`MASK` diagonal eyebrow hair card.
fn brow_hair_card_image() -> Option<Image> {
    static IMG: OnceLock<Option<Image>> = OnceLock::new();
    IMG.get_or_init(|| {
        const W: u32 = 128;
        const H: u32 = 32;
        let mut rgba = Vec::with_capacity((W * H * 4) as usize);
        for y in 0..H {
            let v = y as f32 / (H - 1) as f32; // 0 top edge, 1 bottom edge
            let mid_v = 1.0 - ((v - 0.5) * 2.0).abs(); // 1 center spine, 0 edges
            for x in 0..W {
                let u = x as f32 / (W - 1) as f32; // 0 inner head, 1 outer tail
                                                   // Diagonal outward-swept individual eyebrow hairs.
                let slant = u * 44.0 - (1.0 - v) * (1.2 + u * 2.8);
                let h1 = (slant * TAU).sin() * 0.5 + 0.5;
                let h2 = (slant * TAU * 1.9 + 1.1).sin() * 0.5 + 0.5;
                let hair_mask = h1 * 0.62 + h2 * 0.38;
                let taper = (1.0 - ((u - 0.82) / 0.18).clamp(0.0, 1.0)).powf(0.8);
                let head_soft = (u / 0.08).clamp(0.0, 1.0).sqrt();
                let density = mid_v.powf(0.75) * (0.35 + 0.85 * hair_mask) * taper * head_soft;
                let alpha = (density * 1.28).clamp(0.0, 1.0);
                let lum = (0.58 + 0.42 * hair_mask) * (0.82 + 0.18 * (1.0 - v));
                let byte = (lum.clamp(0.32, 1.0) * 255.0).round() as u8;
                let ab = if alpha > 0.36 {
                    255u8
                } else {
                    (alpha * 255.0).round() as u8
                };
                rgba.extend_from_slice(&[byte, byte, byte, ab]);
            }
        }
        let mut png_bytes = Vec::with_capacity(4 * 1024);
        {
            let mut enc = png::Encoder::new(&mut png_bytes, W, H);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            let mut writer = enc.write_header().ok()?;
            writer.write_image_data(&rgba).ok()?;
        }
        Image::new(png_bytes).ok()
    })
    .clone()
}

fn append_band(dst: &mut Mesh, frame: &EyeFrame, thetas: &[f32]) {
    let base = dst.vertices.len() as u32;
    for &theta in thetas {
        for s in 0..SEGMENTS {
            let phi = (s as f32) * (TAU / SEGMENTS as f32);
            dst.vertices.push(frame.sample(theta, phi));
        }
    }
    let seg = SEGMENTS as u32;
    for ring in 0..(thetas.len() - 1) as u32 {
        let r0 = base + ring * seg;
        let r1 = r0 + seg;
        for s in 0..seg {
            let next = (s + 1) % seg;
            let [a, b, c, d] = [r0 + s, r0 + next, r1 + s, r1 + next];
            dst.indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
}

fn catmull_rom(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: f32) -> Vec3 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * (2.0 * p1
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

fn sample_chain(pts: &[Vec3; 5], n_pts: &[Vec3; 5], u: f32) -> (Vec3, Vec3) {
    let scaled = (u.clamp(0.0, 1.0) * 4.0).min(3.9999);
    let seg = scaled as usize;
    let t = scaled - seg as f32;
    let i0 = seg.saturating_sub(1);
    let i1 = seg;
    let i2 = (seg + 1).min(4);
    let i3 = (seg + 2).min(4);
    let pos = catmull_rom(pts[i0], pts[i1], pts[i2], pts[i3], t);
    let norm = n_pts[i1].lerp(n_pts[i2], t).normalize_or(Vec3::Z);
    (pos, norm)
}

#[allow(clippy::too_many_arguments)]
fn append_ribbon(
    dst: &mut Mesh,
    body_vertices: &[Vertex],
    ids: [usize; 5],
    mirror: bool,
    samples: usize,
    scale: f32,
    lift: f32,
    half_height: impl Fn(f32) -> f32,
    flare_out: f32,
) {
    let mut pts = [Vec3::ZERO; 5];
    let mut n_pts = [Vec3::Z; 5];
    for k in 0..5 {
        let Some(v) = body_vertices.get(ids[k]) else {
            return;
        };
        pts[k] = v.position;
        n_pts[k] = v.normal.normalize_or(Vec3::Z);
    }
    let base = dst.vertices.len() as u32;
    for s in 0..samples {
        let u = s as f32 / (samples - 1) as f32;
        let (p, n) = sample_chain(&pts, &n_pts, u);
        let (p0, _) = sample_chain(&pts, &n_pts, (u - 0.05).max(0.0));
        let (p1, _) = sample_chain(&pts, &n_pts, (u + 0.05).min(1.0));
        let tangent = (p1 - p0).normalize_or(if mirror { -Vec3::X } else { Vec3::X });
        // Ensure `up` points upward along the face regardless of mirror side.
        let raw_up = if mirror {
            tangent.cross(n)
        } else {
            n.cross(tangent)
        };
        let up = raw_up.normalize_or(Vec3::Y);
        let hh = half_height(u) * scale;
        let lift_v = n * (lift * scale);
        let top_out = n * (flare_out * scale * (0.25 + 0.75 * u));
        let bot_n = (n - up * 0.25).normalize_or(n);
        let top_n = (n + up * 0.25).normalize_or(n);
        dst.vertices.push(Vertex {
            position: p + lift_v - up * hh,
            normal: bot_n,
        });
        dst.vertices.push(Vertex {
            position: p + lift_v + top_out + up * hh,
            normal: top_n,
        });
    }
    for s in 0..(samples - 1) as u32 {
        let b0 = base + 2 * s;
        let t0 = b0 + 1;
        let b1 = b0 + 2;
        let t1 = b0 + 3;
        if mirror {
            dst.indices.extend_from_slice(&[b0, t0, b1, b1, t0, t1]);
        } else {
            dst.indices.extend_from_slice(&[b0, b1, t0, t0, b1, t1]);
        }
    }
}

fn append_brow_arch(
    dst: &mut Mesh,
    body_vertices: &[Vertex],
    ids: [usize; 5],
    mirror: bool,
    samples: usize,
    scale: f32,
) {
    let Some(p0) = body_vertices.get(ids[0]).map(|v| v.position) else {
        return;
    };
    let Some(p_peak) = body_vertices.get(ids[1]).map(|v| v.position) else {
        return;
    };
    let Some(p_mid) = body_vertices.get(ids[2]).map(|v| v.position) else {
        return;
    };
    let Some(p_tail) = body_vertices.get(ids[4]).map(|v| v.position) else {
        return;
    };
    let Some(n0) = body_vertices
        .get(ids[0])
        .map(|v| v.normal.normalize_or(Vec3::Z))
    else {
        return;
    };
    let Some(n_mid) = body_vertices
        .get(ids[2])
        .map(|v| v.normal.normalize_or(Vec3::Z))
    else {
        return;
    };
    let Some(n_tail) = body_vertices
        .get(ids[4])
        .map(|v| v.normal.normalize_or(Vec3::Z))
    else {
        return;
    };
    // Single smooth quadratic Bezier arch (inner head -> smooth peak -> outer tail)
    // eliminates local vertex-dip wiggle across the brow ridge.
    let ctrl = Vec3::new(
        p_peak.x * 0.55 + p_mid.x * 0.45,
        p_peak.y.max(p_mid.y) + 0.0016 * scale,
        p_peak.z.max(p_mid.z) + 0.0029 * scale,
    );
    let end = p_tail;
    let start = p0 - Vec3::new(0.0, 0.0012 * scale, 0.0);
    let eval_p = |u: f32| {
        let m = 1.0 - u;
        start * (m * m) + ctrl * (2.0 * m * u) + end * (u * u)
    };
    let eval_n = |u: f32| {
        let m = 1.0 - u;
        (n0 * (m * m) + n_mid * (2.0 * m * u) + n_tail * (u * u)).normalize_or(Vec3::Z)
    };
    let base = dst.vertices.len() as u32;
    for s in 0..samples {
        let u = s as f32 / (samples - 1) as f32;
        let p = eval_p(u);
        let n = eval_n(u);
        let tangent = (eval_p((u + 0.05).min(1.0)) - eval_p((u - 0.05).max(0.0)))
            .normalize_or(if mirror { -Vec3::X } else { Vec3::X });
        let raw_up = if mirror {
            tangent.cross(n)
        } else {
            n.cross(tangent)
        };
        let up = raw_up.normalize_or(Vec3::Y);
        let arch = (1.0 - u).max(0.0).powf(0.55);
        let head_round = (u * 7.0).min(1.0).sqrt();
        let hh = (0.00050 + 0.00175 * arch * head_round) * scale;
        let lift_v = n * (0.0033 * scale);
        let u_uv = (u * 0.992 + 0.004).clamp(0.004, 0.996);
        dst.vertices.push(Vertex {
            position: p + lift_v - up * hh,
            normal: (n - up * 0.25).normalize_or(n),
        });
        dst.uv.push(Vec2::new(u_uv, 0.996));
        dst.vertices.push(Vertex {
            position: p + lift_v + up * hh,
            normal: (n + up * 0.25).normalize_or(n),
        });
        dst.uv.push(Vec2::new(u_uv, 0.004));
    }
    for s in 0..(samples - 1) as u32 {
        let b0 = base + 2 * s;
        let t0 = b0 + 1;
        let b1 = b0 + 2;
        let t1 = b0 + 3;
        if mirror {
            dst.indices.extend_from_slice(&[b0, t0, b1, b1, t0, t1]);
        } else {
            dst.indices.extend_from_slice(&[b0, b1, t0, t0, b1, t1]);
        }
    }
}

pub(crate) fn append_eyes(
    out: &mut Vec<Mesh>,
    body_vertices: &[Vertex],
    form: FacialForm,
    skin_color: Vec3,
) {
    if !form.has_eyes() {
        return;
    }
    let eye_size = form.eye_size();
    let eye_rgb = form.resolved_eye_color();
    let hair_rgb = form.resolved_hair_color();
    let mut pupil = empty_mesh(Material {
        base_color: Vec3::new(0.008, 0.008, 0.010),
        roughness: 0.02,
        metallic: 0.0,
    });
    let mut iris = empty_mesh(Material {
        base_color: eye_rgb,
        roughness: 0.025,
        metallic: 0.0,
    });
    let iris_tex = iris_fiber_image();
    if let Some(img) = iris_tex.clone() {
        iris.paint = Some(Paint {
            image: img,
            filter: BaseColorFilter::Linear,
            alpha_factor: 1.0,
            alpha_cutoff: None,
        });
    }
    let mut limbal = empty_mesh(Material {
        base_color: eye_rgb * 0.14,
        roughness: 0.025,
        metallic: 0.0,
    });
    let mut sclera = empty_mesh(Material {
        base_color: Vec3::new(0.82, 0.78, 0.74),
        roughness: 0.04,
        metallic: 0.0,
    });
    let mut lashes = empty_mesh(Material {
        base_color: Vec3::new(0.012, 0.009, 0.008),
        roughness: 0.58,
        metallic: 0.0,
    });
    let mut brows = empty_mesh(Material {
        base_color: (hair_rgb * 0.85).clamp(Vec3::splat(0.025), Vec3::splat(0.45)),
        roughness: 0.74,
        metallic: 0.0,
    });
    if let Some(img) = brow_hair_card_image() {
        brows.paint = Some(Paint {
            image: img,
            filter: BaseColorFilter::Nearest,
            alpha_factor: 1.0,
            alpha_cutoff: Some(0.36),
        });
    }
    let mut built = 0;
    let mut ref_scale = 1.0f32;
    for (idx, ids) in EYE_LANDMARKS.into_iter().enumerate() {
        let Some(frame) = EyeFrame::from_landmarks(body_vertices, ids, idx == 1, eye_size) else {
            continue;
        };
        let scale = frame.radius / 0.0080;
        ref_scale = scale;
        let mirror = idx == 1;
        append_cap(&mut pupil, &frame, &PUPIL_THETAS);
        if iris.paint.is_some() {
            append_iris_band(&mut iris, &frame, &IRIS_THETAS);
        } else {
            append_band(&mut iris, &frame, &IRIS_THETAS);
        }
        append_band(&mut limbal, &frame, &LIMBAL_THETAS);
        append_band(&mut sclera, &frame, &SCLERA_THETAS);
        // Fuller upper eyelash line with soft outward wing flare.
        append_ribbon(
            &mut lashes,
            body_vertices,
            LASH_LANDMARKS[idx],
            mirror,
            LASH_SAMPLES,
            scale,
            0.00050,
            |u| {
                0.00028
                    + 0.00140
                        * (u * std::f32::consts::PI).sin().max(0.0).powf(0.75)
                        * (0.42 + 0.58 * u)
            },
            0.0014,
        );
        // Delicate lower lash line grounds the eye naturally inside the socket.
        append_ribbon(
            &mut lashes,
            body_vertices,
            LOWER_LASH_LANDMARKS[idx],
            mirror,
            LASH_SAMPLES,
            scale,
            0.00032,
            |u| 0.00010 + 0.00036 * (u * std::f32::consts::PI).sin().max(0.0).powf(0.85),
            0.0003,
        );
        append_brow_arch(
            &mut brows,
            body_vertices,
            BROW_LANDMARKS[idx],
            mirror,
            BROW_SAMPLES,
            scale,
        );
        built += 1;
    }
    if brows.paint.is_none() {
        brows.uv.clear();
    }
    if built > 0 {
        // Conformal natural rosy satin lips derived from the person's skin tone
        // (zero extra textures; tracks every expression, build, and identity).
        let lip_rgb = form.resolved_lip_color(skin_color);
        let mut lips = empty_mesh(Material {
            base_color: lip_rgb,
            roughness: 0.34,
            metallic: 0.0,
        });
        let plan = lip_plan();
        lips.vertices.reserve(plan.src_ids.len());
        for &id in &plan.src_ids {
            let v = body_vertices[id];
            let n = v.normal.normalize_or(Vec3::Z);
            lips.vertices.push(Vertex {
                position: v.position + n * (0.00020 * ref_scale),
                normal: n,
            });
        }
        lips.indices.extend_from_slice(&plan.indices);
        out.extend([pupil, iris, limbal, sclera, lashes, brows, lips]);
    }
}
