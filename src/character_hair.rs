//! Seamless sculpted 3D hair dome snapped directly onto the deformed canonical
//! MakeHuman scalp surface. Replaces crossing open ribbon strips with a single
//! continuous manifold shell (0 intersecting triangles, 0 diamond seams, 0
//! z-fighting) sculpted with soft azimuthal strand waves and style-specific
//! forehead/temple/nape drape profiles for all 6 hair styles.
use super::FacialForm;
use crate::{
    scene::{Material, Mesh, Vertex},
    texture::{BaseColorFilter, Image, Paint},
};
use glam::Vec3;
use std::{f32::consts::TAU, sync::OnceLock};

/// Canonical skull landmark vertex indices in `assets/human-body.rzm`.
const CROWN: usize = 881;
const FOREHEAD: usize = 251;
const OCCIPUT: usize = 5379;
const TEMPLE_L: usize = 7702; // +X
const TEMPLE_R: usize = 1008; // -X

const CAP_SEGS: usize = 64;
const CAP_RINGS: usize = 24;
const DOME_VERTICES: usize = (CAP_SEGS + 1) * (CAP_RINGS + 1);
const DOME_TRIANGLES: usize = CAP_SEGS * CAP_RINGS * 2;
const FRINGE_SEGS: usize = 64;
const FRINGE_RINGS: usize = 14;
const FRINGE_VERTICES: usize = (FRINGE_SEGS + 1) * (FRINGE_RINGS + 1);
const FRINGE_TRIANGLES: usize = FRINGE_SEGS * FRINGE_RINGS * 2;
const LOCK_COUNT: usize = 26;
const LOCK_W_SEGS: usize = 2; // arched 3-column cross-section (left, puffed spine, right)
const LOCK_L_SEGS: usize = 6; // 7 rings along length for smooth root-lift + S-curl
const LOCK_VERTS_PER_SIDE: usize = (LOCK_W_SEGS + 1) * (LOCK_L_SEGS + 1);
const LOCK_TRIS_PER_SIDE: usize = LOCK_W_SEGS * LOCK_L_SEGS * 2;
const LOCK_VERTICES: usize = LOCK_COUNT * 2 * LOCK_VERTS_PER_SIDE;
const LOCK_TRIANGLES: usize = LOCK_COUNT * 2 * LOCK_TRIS_PER_SIDE;

pub(crate) const HAIR_LOCK_VERTICES: usize = DOME_VERTICES + FRINGE_VERTICES + LOCK_VERTICES;
pub(crate) const HAIR_LOCK_TRIANGLES: usize = DOME_TRIANGLES + FRINGE_TRIANGLES + LOCK_TRIANGLES;

pub(crate) fn hair_lock_budget(form: FacialForm) -> (usize, usize, usize) {
    if form.hair_length() > 0.0 {
        (HAIR_LOCK_VERTICES, HAIR_LOCK_TRIANGLES, 2)
    } else {
        (0, 0, 0)
    }
}

pub(crate) fn hair_locks_triangles(form: FacialForm) -> usize {
    hair_lock_budget(form).1
}

/// Cached indices of the upper cranium and nape vertices for fast ray-snap queries.
fn scalp_indices() -> &'static [usize] {
    static IDS: OnceLock<Vec<usize>> = OnceLock::new();
    IDS.get_or_init(|| {
        let packed = super::BODY[12..12 + 6 * super::COUNT].as_chunks::<6>().0;
        packed
            .iter()
            .enumerate()
            .filter_map(|(i, &raw)| {
                let p = super::decode_vertex(raw);
                ((p.y > 0.922) || (p.y > 0.880 && p.z < -0.020)).then_some(i)
            })
            .collect()
    })
}

struct SkullFrame {
    center: Vec3,
    right: Vec3,
    up: Vec3,
    forward: Vec3,
    unit: f32,
}

impl SkullFrame {
    fn from_vertices(verts: &[Vertex]) -> Option<Self> {
        let crown = verts.get(CROWN)?.position;
        let fore = verts.get(FOREHEAD)?.position;
        let occ = verts.get(OCCIPUT)?.position;
        let tl = verts.get(TEMPLE_L)?.position;
        let tr = verts.get(TEMPLE_R)?.position;
        let lr = tl - tr;
        let fb = fore - occ;
        let width = lr.length();
        let depth = fb.length();
        if !width.is_finite() || !depth.is_finite() || width < 1e-4 || depth < 1e-4 {
            return None;
        }
        let right = lr / width;
        let fwd_init = (fb - right * fb.dot(right)).try_normalize()?;
        let up = fwd_init.cross(right).try_normalize()?;
        let forward = right.cross(up).try_normalize()?;
        let mid_fb = (fore + occ) * 0.5;
        let mid_lr = (tl + tr) * 0.5;
        let center = (mid_fb + mid_lr) * 0.5 - up * ((crown - mid_lr).dot(up) * 0.08);
        Some(Self {
            center,
            right,
            up,
            forward,
            unit: width,
        })
    }

    /// Snap a direction ray from `center` onto the actual deformed scalp mesh
    /// by taking the weighted max-distance support of the closest angular cluster.
    fn snap_scalp(&self, verts: &[Vertex], dir: Vec3, clearance: f32) -> (Vec3, Vec3) {
        let mut best_dist = 0.0f32;
        let mut best_dot = -1.0f32;
        let mut fallback_p = self.center + dir * (self.unit * 0.55);
        let mut fallback_n = dir;
        let mut sum_w = 0.0f32;
        let mut sum_d = 0.0f32;
        let mut sum_n = Vec3::ZERO;
        for &idx in scalp_indices() {
            let v = verts[idx];
            let offset = v.position - self.center;
            let dist = offset.length();
            if dist < 1e-5 {
                continue;
            }
            let d = offset / dist;
            let c = d.dot(dir);
            if c > best_dot {
                best_dot = c;
                best_dist = dist;
                fallback_p = v.position;
                fallback_n = v.normal;
            }
            if c > 0.92 {
                let w = ((c - 0.92) / 0.08).powi(2);
                sum_w += w;
                sum_d += w * dist;
                sum_n += v.normal * w;
            }
        }
        let (surf_p, surf_n) = if sum_w > 0.05 {
            let avg_d = (sum_d / sum_w).max(best_dist * 0.985);
            (self.center + dir * avg_d, (sum_n / sum_w).normalize_or(dir))
        } else {
            (fallback_p, fallback_n.normalize_or(dir))
        };
        (surf_p + surf_n * clearance, surf_n)
    }
}

/// Smooth angular envelope determining how far the hairline reaches down at
/// azimuth `phi` (0 = front/forehead, ±PI/2 = temples/ears, ±PI = nape).
fn hairline_theta(phi: f32, len: f32, style: super::facial_form::HairStyle) -> (f32, f32) {
    let front = (phi.cos() * 0.5 + 0.5).clamp(0.0, 1.0); // 1 at forehead, 0 at nape
    let back = 1.0 - front;
    let side = phi.sin().abs(); // 1 over ears, 0 front/back

    // Inner opaque dome sits neatly under the outer wispy skirt and layered 3D locks
    // so forehead skin peeks cleanly between swept bangs with no dark straight cap shelf.
    let (fore_base, back_base, side_base, drape_gain, sweep_bias) = match style {
        super::facial_form::HairStyle::Classic => (1.11, 2.02, 1.62, 0.36, 0.08),
        super::facial_form::HairStyle::Swept => (1.07, 2.04, 1.64, 0.38, 0.24),
        super::facial_form::HairStyle::Short => (1.06, 1.92, 1.52, 0.16, 0.05),
        super::facial_form::HairStyle::Long => (1.13, 2.12, 1.78, 0.98, 0.08),
        super::facial_form::HairStyle::Parted => (1.09, 2.04, 1.66, 0.44, -0.14),
        super::facial_form::HairStyle::Bob => (1.15, 2.08, 1.80, 0.74, 0.04),
    };

    // Subtle soft parting, swept arc, and delicate scalloped fringe across the forehead hairline.
    let fringe_scallop = (0.018 * (phi * 11.0).cos() + 0.010 * (phi * 21.0 + 0.8).sin()) * front;
    let bang_wave = match style {
        super::facial_form::HairStyle::Parted => {
            -0.11 * (-(phi - 0.35).powi(2) / 0.18).exp() + fringe_scallop * 0.7
        }
        super::facial_form::HairStyle::Swept => -0.09 * phi.sin() * front + fringe_scallop * 0.7,
        _ => fringe_scallop + 0.020 * (phi * 4.0).cos() * front,
    };
    let end_theta = (fore_base * front * front
        + back_base * back * back
        + side_base * side * side * 0.92
        + 1.62 * 2.0 * front * back
        + bang_wave)
        .clamp(0.95, 2.18);

    // Extra downward drape behind ears & along nape controlled by `len`.
    let drape = (back * 0.85 + side * 0.35) * drape_gain * (0.35 + 0.65 * len.min(1.4));
    let _ = sweep_bias;
    (end_theta, drape)
}

/// Asymmetric macro styling lift (root boost, parting trench, side-sweep poise)
/// so hair sits like sculpted human styling instead of a flat spherical swim cap.
fn styling_lift(phi: f32, u: f32, style: super::facial_form::HairStyle, unit: f32) -> f32 {
    let front = (phi.cos() * 0.5 + 0.5).clamp(0.0, 1.0);
    let side = phi.sin().abs();
    let crown_band = smoothstep_local(0.05, 0.42, u) * (1.0 - smoothstep_local(0.76, 1.0, u));
    let (part_phi, quiff_gain, asym_gain, side_poise, groove_depth) = match style {
        super::facial_form::HairStyle::Classic => (0.42, 0.030, 0.022, 0.018, 0.016),
        super::facial_form::HairStyle::Swept => (0.68, 0.052, 0.028, 0.020, 0.014),
        super::facial_form::HairStyle::Short => (0.34, 0.026, 0.018, 0.016, 0.012),
        super::facial_form::HairStyle::Long => (0.22, 0.022, 0.016, 0.024, 0.018),
        super::facial_form::HairStyle::Parted => (0.14, 0.026, 0.014, 0.024, 0.026),
        super::facial_form::HairStyle::Bob => (0.30, 0.024, 0.018, 0.032, 0.015),
    };
    // Wrap angular distance cleanly across ±PI.
    let mut dp = (phi - part_phi).rem_euclid(TAU);
    if dp > std::f32::consts::PI {
        dp -= TAU;
    }
    let part_groove =
        (-(dp * dp) / 0.048).exp() * groove_depth * (1.0 - smoothstep_local(0.55, 0.92, u));
    // Asymmetric plush wave on the swept side opposite the part line.
    let fuller_side = (-dp).clamp(-1.0, 1.0);
    let asym_wave = fuller_side * asym_gain * front * crown_band;
    // Soft frontal root lift (quiff / natural hairline poise) & plush temple/bob flare.
    let front_poise = front
        * front
        * quiff_gain
        * smoothstep_local(0.18, 0.56, u)
        * (1.0 - smoothstep_local(0.78, 1.0, u));
    let bob_flare = if matches!(style, super::facial_form::HairStyle::Bob) {
        smoothstep_local(0.45, 0.95, u) * side * 0.028
    } else {
        0.0
    };
    let broad_tufts = (phi * 7.0 + u * 2.2).sin() * 0.010 * crown_band
        + (phi * 13.0 - u * 1.4).cos() * 0.006 * crown_band;
    let side_lift = side * side_poise * crown_band;
    unit * (front_poise + asym_wave + side_lift + bob_flare + broad_tufts - part_groove)
}

pub(crate) fn append_hair(out: &mut Vec<Mesh>, body_vertices: &[Vertex], form: FacialForm) {
    let base_len = form.hair_length();
    if base_len <= 0.0 {
        return;
    }
    let style = form.hair_style();
    let Some(frame) = SkullFrame::from_vertices(body_vertices) else {
        return;
    };
    let mut mesh = Mesh {
        double_sided: false,
        vertex_rgb: None,
        paint: None,
        normal_paint: None,
        metallic_roughness: None,
        uv: Vec::new(),
        vertices: Vec::with_capacity(HAIR_LOCK_VERTICES),
        indices: Vec::with_capacity(HAIR_LOCK_TRIANGLES * 3),
        material: Material {
            base_color: form.resolved_hair_color(),
            roughness: 0.44,
            metallic: 0.0,
        },
    };

    let crown_vol = frame.unit * (0.042 + 0.030 * form.hair_volume_amount().clamp(0.0, 1.0));
    let strand_freq = match style {
        super::facial_form::HairStyle::Short => 38.0,
        _ => 34.0,
    };
    let strand_twist = match style {
        super::facial_form::HairStyle::Swept => 0.36,
        super::facial_form::HairStyle::Parted => -0.22,
        _ => 0.14,
    };

    let cols = CAP_SEGS + 1;
    let mut positions = Vec::with_capacity(HAIR_LOCK_VERTICES);
    for r in 0..=CAP_RINGS {
        let u = r as f32 / CAP_RINGS as f32;
        // Ease ring density closer to the hairline for smooth forehead curve.
        let u_eased = u * (0.72 + 0.28 * u);
        // Smooth volume swell peaking at mid-crown and tucking softly at the hairline edge.
        let dome_profile = (1.0 - (u * 2.0 - 1.0).powi(2)).max(0.0).sqrt();
        let edge_tuck = 1.0 - smoothstep_local(0.84, 1.0, u) * 0.72;
        for s in 0..=CAP_SEGS {
            let phi = (s as f32 / CAP_SEGS as f32) * TAU - std::f32::consts::PI;
            let (end_theta, drape) = hairline_theta(phi, base_len, style);
            // Tiny non-zero pole ring avoids degenerate cross products at crown apex.
            let theta = 0.015 + (end_theta - 0.015) * u_eased;
            let (st, ct) = theta.sin_cos();
            let (sp, cp) = phi.sin_cos();
            let dir = (frame.up * ct + frame.right * (st * sp) + frame.forward * (st * cp))
                .normalize_or(Vec3::Y);

            // Broad sculpted clumps layered with finer strand waves (avoids robotic ribbing).
            let strand_phase = phi * strand_freq + u * u * strand_twist * 8.0;
            let clump_wave =
                (phi * 9.0 + u * 2.8).sin() * 0.45 + (phi * 17.0 - u * 1.9).cos() * 0.28;
            let strand_wave = (strand_phase.sin() * 0.34
                + (strand_phase * 0.5 + 1.3).cos() * 0.20
                + clump_wave * 0.46)
                * frame.unit
                * 0.024
                * (0.22 + 0.78 * dome_profile);
            // Asymmetric root lift, parting groove & side-sweep poise over the cranium.
            let style_boost = styling_lift(phi, u, style, frame.unit);
            let base_clear = crown_vol * (0.64 + 0.36 * dome_profile) * edge_tuck + style_boost;
            let clearance = (base_clear + strand_wave).max(frame.unit * 0.008);
            let (mut pos, _) = frame.snap_scalp(body_vertices, dir, clearance);

            // Graceful lower-half cascade along sides and nape.
            let lower = ((u - 0.55) / 0.45).clamp(0.0, 1.0);
            let lower = lower * lower;
            pos -= frame.up * (frame.unit * 0.30 * drape * lower);
            // Keep lower back hair slightly clear of the neck/collar.
            let back_w = ((-phi.cos()) * 0.5 + 0.5).clamp(0.0, 1.0);
            pos -= frame.forward * (frame.unit * 0.045 * drape * lower * back_w);
            positions.push(pos);
        }
    }

    for r in 0..CAP_RINGS {
        for s in 0..CAP_SEGS {
            let i0 = (r * cols + s) as u32;
            let i1 = i0 + 1;
            let i2 = i0 + cols as u32;
            let i3 = i2 + 1;
            // Winding produces outward-facing normals around skull center.
            mesh.indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        }
    }

    // Area-weighted smooth vertex normals welded across the periodic ±PI seam.
    let mut normals = vec![Vec3::ZERO; positions.len()];
    for tri in mesh.indices.as_chunks::<3>().0 {
        let [a, b, c] = tri.map(|i| i as usize);
        let n = (positions[b] - positions[a]).cross(positions[c] - positions[a]);
        normals[a] += n;
        normals[b] += n;
        normals[c] += n;
    }
    for r in 0..=CAP_RINGS {
        let seam_a = r * cols;
        let seam_b = seam_a + CAP_SEGS;
        let avg = normals[seam_a] + normals[seam_b];
        normals[seam_a] = avg;
        normals[seam_b] = avg;
    }
    // Check average normal orientation vs skull center; flip winding if inverted.
    let mut outward_score = 0.0f32;
    for (p, n) in positions.iter().zip(&normals) {
        outward_score += n.dot(*p - frame.center);
    }
    if outward_score < 0.0 {
        for tri in mesh.indices.as_chunks_mut::<3>().0 {
            tri.swap(1, 2);
        }
        for n in &mut normals {
            *n = -*n;
        }
    }
    for (p, n) in positions.into_iter().zip(normals) {
        mesh.vertices.push(Vertex {
            position: p,
            normal: n.normalize_or(frame.up),
        });
    }
    out.push(mesh);

    // Outer alpha-MASK wispy hair-card skirt: hugs outside the opaque dome with
    // solid crown strands (v_tex 0..0.55) and allocates the lower 45% of texture
    // resolution (v_tex 0.55..0.99) strictly to overhanging feathery bangs & wisps.
    if let Some(strand_tex) = hair_strand_card_image() {
        let f_cols = FRINGE_SEGS + 1;
        let mut f_pos = Vec::with_capacity(FRINGE_VERTICES);
        let mut f_uv = Vec::with_capacity(FRINGE_VERTICES);
        for r in 0..=FRINGE_RINGS {
            let v_frac = r as f32 / FRINGE_RINGS as f32;
            // Piecewise curve: rings 0..0.64 cover the inner opaque dome cleanly;
            // rings 0.64..1.00 extend past the hairline as airy alpha-MASK tips.
            let (dome_u, overhang_t, tex_v) = if v_frac <= 0.64 {
                let t = v_frac / 0.64;
                (0.03 + 0.97 * t, 0.0, t * 0.52)
            } else {
                let t = (v_frac - 0.64) / 0.36;
                (1.0, t, 0.52 + t * 0.475)
            };
            let dome_profile = (1.0 - (dome_u * 2.0 - 1.0).powi(2)).max(0.0).sqrt();
            // Hug cleanly above the dome (0.011 prevents upper-left dome peek-through),
            // lifting naturally along overhanging bangs so soft shadows kiss the forehead.
            let hover = frame.unit * (0.011 + 0.022 * overhang_t);
            let extend_rad = 0.21 * overhang_t;
            for s in 0..=FRINGE_SEGS {
                let phi = (s as f32 / FRINGE_SEGS as f32) * TAU - std::f32::consts::PI;
                let (end_theta, drape) = hairline_theta(phi, base_len, style);
                let front = (phi.cos() * 0.5 + 0.5).clamp(0.0, 1.0);
                let side = phi.sin().abs();
                // Forehead bangs sweep cleanly above brows; temples gently frame cheekbones.
                let ext_scale = 0.80 + 0.16 * (1.0 - front) - 0.14 * side * side;
                let theta = (0.015
                    + (end_theta - 0.015) * (dome_u * (0.72 + 0.28 * dome_u))
                    + extend_rad * ext_scale)
                    .clamp(0.04, 2.34);
                let (st, ct) = theta.sin_cos();
                let (sp, cp) = phi.sin_cos();
                let dir = (frame.up * ct + frame.right * (st * sp) + frame.forward * (st * cp))
                    .normalize_or(Vec3::Y);
                let strand_phase = phi * strand_freq + dome_u * dome_u * strand_twist * 8.0;
                let clump_wave = (phi * 9.0 + dome_u * 2.8).sin() * 0.45
                    + (phi * 17.0 - dome_u * 1.9).cos() * 0.28;
                let strand_wave = (strand_phase.sin() * 0.34
                    + (strand_phase * 0.5 + 1.3).cos() * 0.20
                    + clump_wave * 0.46)
                    * frame.unit
                    * 0.023
                    * (0.25 + 0.75 * dome_profile);
                let style_boost = styling_lift(phi, dome_u, style, frame.unit);
                let base_clear = crown_vol * (0.64 + 0.36 * dome_profile) + style_boost + hover;
                let (mut pos, _) = frame.snap_scalp(
                    body_vertices,
                    dir,
                    (base_clear + strand_wave).max(frame.unit * 0.014),
                );
                let lower = ((dome_u - 0.50) / 0.50).clamp(0.0, 1.0);
                let lower = lower * lower;
                pos -= frame.up * (frame.unit * (0.34 * drape * lower + 0.025 * overhang_t * side));
                let back_w = ((-phi.cos()) * 0.5 + 0.5).clamp(0.0, 1.0);
                pos -= frame.forward * (frame.unit * 0.052 * drape * lower * back_w);
                f_pos.push(pos);
                // wgpu uploads PNG row y=0 at uv.y=0 (top-down), so tex_v=0 is crown
                // (solid roots) and tex_v=1 is bottom row (feathery alpha-MASK tips).
                f_uv.push(glam::Vec2::new(
                    (s as f32 / FRINGE_SEGS as f32) * 3.0,
                    tex_v.clamp(0.004, 0.996),
                ));
            }
        }
        let mut f_indices = Vec::with_capacity(FRINGE_TRIANGLES * 3 + LOCK_TRIANGLES * 3);
        for r in 0..FRINGE_RINGS {
            for s in 0..FRINGE_SEGS {
                let i0 = (r * f_cols + s) as u32;
                let i1 = i0 + 1;
                let i2 = i0 + f_cols as u32;
                let i3 = i2 + 1;
                f_indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
            }
        }
        let mut f_nrm = vec![Vec3::ZERO; f_pos.len()];
        for tri in f_indices.as_chunks::<3>().0 {
            let [a, b, c] = tri.map(|i| i as usize);
            let n = (f_pos[b] - f_pos[a]).cross(f_pos[c] - f_pos[a]);
            f_nrm[a] += n;
            f_nrm[b] += n;
            f_nrm[c] += n;
        }
        for r in 0..=FRINGE_RINGS {
            let sa = r * f_cols;
            let sb = sa + FRINGE_SEGS;
            let avg = f_nrm[sa] + f_nrm[sb];
            f_nrm[sa] = avg;
            f_nrm[sb] = avg;
        }
        let mut score = 0.0f32;
        for (p, n) in f_pos.iter().zip(&f_nrm) {
            score += n.dot(*p - frame.center);
        }
        if score < 0.0 {
            for tri in f_indices.as_chunks_mut::<3>().0 {
                tri.swap(1, 2);
            }
            for n in &mut f_nrm {
                *n = -*n;
            }
        }
        // Normalize skirt normals before appending two-sided arched 3D lock cards.
        for n in &mut f_nrm {
            *n = n.normalize_or(frame.up);
        }
        // Append 26 sculpted two-sided arched 3D hair-card locks (forehead swept bangs,
        // crown lift tufts breaking up the round silhouette, and temple framing wisps)
        // inside the SAME outer alpha-MASK mesh (1 draw call, 0 extra textures).
        append_styled_lock_cards(
            &mut f_pos,
            &mut f_nrm,
            &mut f_uv,
            &mut f_indices,
            &frame,
            body_vertices,
            crown_vol,
            base_len,
            style,
        );
        let fringe = Mesh {
            double_sided: false,
            vertex_rgb: None,
            paint: Some(Paint {
                image: strand_tex,
                filter: BaseColorFilter::Nearest,
                alpha_factor: 1.0,
                alpha_cutoff: Some(0.45),
            }),
            normal_paint: None,
            metallic_roughness: None,
            uv: f_uv,
            vertices: f_pos
                .into_iter()
                .zip(f_nrm)
                .map(|(p, n)| Vertex {
                    position: p,
                    normal: n.normalize_or(frame.up),
                })
                .collect(),
            indices: f_indices,
            material: Material {
                base_color: form.resolved_hair_color(),
                roughness: 0.56,
                metallic: 0.0,
            },
        };
        out.push(fringe);
    }
}

/// Appends 26 sculpted, two-sided, arched 3D alpha-`MASK` hair-card locks:
/// 9 asymmetric swept bangs framing the forehead, 9 tousled crown lift tufts
/// breaking up the spherical skull silhouette, and 8 temple/sideburn wisps.
#[allow(clippy::too_many_arguments)]
fn append_styled_lock_cards(
    positions: &mut Vec<Vec3>,
    normals: &mut Vec<Vec3>,
    uvs: &mut Vec<glam::Vec2>,
    indices: &mut Vec<u32>,
    frame: &SkullFrame,
    body_vertices: &[Vertex],
    crown_vol: f32,
    base_len: f32,
    style: super::facial_form::HairStyle,
) {
    let unit = frame.unit;
    let part_sign: f32 = match style {
        super::facial_form::HairStyle::Parted => 0.0,
        _ => -1.0,
    };
    let (quiff_lift, lock_sweep, len_scale): (f32, f32, f32) = match style {
        super::facial_form::HairStyle::Classic => (0.95, 0.36, 1.00),
        super::facial_form::HairStyle::Swept => (1.26, 0.54, 1.02),
        super::facial_form::HairStyle::Short => (1.00, 0.24, 0.78),
        super::facial_form::HairStyle::Long => (0.88, 0.26, 1.28),
        super::facial_form::HairStyle::Parted => (0.96, 0.36, 1.06),
        super::facial_form::HairStyle::Bob => (0.92, 0.22, 1.12),
    };
    let hash01 = |k: f32| -> f32 {
        let v = (k * 91.7 + 17.3).sin() * 43_758.547;
        v - v.floor()
    };

    // Spec tuple: (phi_root, theta_root, theta_tip, width_unit, lift_unit, sweep_phi, curl_amp)
    let mut specs = Vec::with_capacity(LOCK_COUNT);

    // 1. Nine asymmetric swept bangs locks arching naturally over the forehead/brow line.
    for i in 0..9 {
        let k = i as f32;
        let t = (k / 8.0) * 2.0 - 1.0; // -1 .. +1 across forehead
        let jitter = hash01(k + 1.0) - 0.5;
        let phi_r = t * 0.92 + jitter * 0.08 + if part_sign < 0.0 { 0.16 } else { 0.0 };
        let sweep_dir = if matches!(style, super::facial_form::HairStyle::Parted) {
            if phi_r >= 0.0 {
                1.0
            } else {
                -1.0
            }
        } else {
            part_sign
        };
        let th_r = 0.40 + (t.abs() * 0.12) + hash01(k + 12.0) * 0.12;
        // Staggered uneven human bang lengths — sweeping softly over upper forehead crescent.
        let th_t = 1.28 + t.abs() * 0.16 + hash01(k + 23.0) * 0.18 * len_scale.min(1.12);
        let width = unit * (0.21 + hash01(k + 34.0) * 0.08);
        let lift = unit * (0.026 + hash01(k + 45.0) * 0.018) * quiff_lift;
        let sweep = sweep_dir * (lock_sweep * (0.72 + 0.55 * hash01(k + 56.0)));
        let curl = (hash01(k + 67.0) - 0.45) * 0.10;
        specs.push((phi_r, th_r, th_t, width, lift, sweep, curl));
    }

    // 2. Nine gently rounded crown & upper-side volume tufts breaking up the dome smoothly.
    for i in 0..9 {
        let k = i as f32;
        let phi_r = (k / 9.0) * TAU - std::f32::consts::PI + (hash01(k + 80.0) - 0.5) * 0.22;
        let th_r = 0.20 + hash01(k + 91.0) * 0.24;
        let th_t = 0.94 + hash01(k + 102.0) * 0.36;
        let width = unit * (0.26 + hash01(k + 113.0) * 0.09);
        let lift = unit * (0.022 + hash01(k + 124.0) * 0.018) * quiff_lift;
        let sweep = (if phi_r.cos() > 0.0 {
            part_sign
        } else {
            -phi_r.sin().signum()
        }) * (0.18 + 0.22 * hash01(k + 135.0));
        let curl = (hash01(k + 146.0) - 0.5) * 0.11;
        specs.push((phi_r, th_r, th_t, width, lift, sweep, curl));
    }

    // 3. Eight temple / cheekbone / ear-framing wisps for organic side silhouettes.
    for i in 0..8 {
        let side_sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        let tier = (i / 2) as f32;
        let k = i as f32 + 200.0;
        let phi_r = side_sign * (0.98 + tier * 0.34 + (hash01(k) - 0.5) * 0.14);
        let th_r = 0.62 + tier * 0.10 + hash01(k + 7.0) * 0.12;
        let base_tip =
            1.62 + tier * 0.16 + (base_len.min(1.2) * 0.16) * (len_scale - 0.72).max(0.0);
        let th_t = base_tip.min(2.12);
        let width = unit * (0.17 + hash01(k + 15.0) * 0.07);
        let lift = unit * (0.032 + hash01(k + 22.0) * 0.022);
        // Gentle forward hug near cheekbones, subtle flare toward nape.
        let sweep = -side_sign * (0.12 - tier * 0.04 + hash01(k + 31.0) * 0.08);
        let curl = side_sign * (0.08 + hash01(k + 42.0) * 0.08);
        specs.push((phi_r, th_r, th_t, width, lift, sweep, curl));
    }

    debug_assert_eq!(specs.len(), LOCK_COUNT);
    let cols = LOCK_W_SEGS + 1;
    for (idx, (phi_r, th_r, th_t, width, lift, sweep, curl)) in specs.into_iter().enumerate() {
        let u0 = hash01(idx as f32 * 3.7 + 9.0) * 0.60;
        let u_span = 0.36;
        let mut ring_pos = Vec::with_capacity(LOCK_VERTS_PER_SIDE);
        let mut ring_nrm = Vec::with_capacity(LOCK_VERTS_PER_SIDE);
        let mut ring_uv = Vec::with_capacity(LOCK_VERTS_PER_SIDE);

        for l in 0..=LOCK_L_SEGS {
            let t = l as f32 / LOCK_L_SEGS as f32;
            let theta = (th_r + (th_t - th_r) * t).clamp(0.10, 2.28);
            let phi = phi_r + sweep * (t * t * 0.72 + t * 0.28) + curl * (t * TAU * 0.75).sin() * t;
            let (st, ct) = theta.sin_cos();
            let (sp, cp) = phi.sin_cos();
            let dir = (frame.up * ct + frame.right * (st * sp) + frame.forward * (st * cp))
                .normalize_or(frame.up);
            let side = (frame.right * cp - frame.forward * sp).normalize_or(frame.right);
            // Smooth root-to-tip arch: tucked neatly at root, lifted at mid-body, feathered at tip.
            let arch = (t * std::f32::consts::PI).sin();
            let tip_flick = ((t - 0.62) / 0.38).clamp(0.0, 1.0);
            let tip_flick = tip_flick * tip_flick * 0.012 * unit;
            let dome_u = (t * 0.85 + 0.15).clamp(0.0, 1.0);
            let style_boost = styling_lift(phi, dome_u, style, unit) * 0.85;
            let clear = (crown_vol * (0.58 + 0.36 * arch)
                + style_boost
                + lift * (0.18 + 0.92 * arch)
                + tip_flick)
                .max(unit * 0.014);
            let (center, surf_n) = frame.snap_scalp(body_vertices, dir, clear);
            // Width swells gently through the body and tapers toward a soft natural tip.
            let w_scale =
                (0.86 + 0.28 * (t * std::f32::consts::PI * 0.85).sin()) * (1.0 - 0.36 * t * t);
            let w = width * w_scale;
            for j in 0..=LOCK_W_SEGS {
                let s_frac = (j as f32 / LOCK_W_SEGS as f32) * 2.0 - 1.0; // -1, 0, +1
                                                                          // Gently arched cross-section creates soft rounded 3D lock volume without sharp peaks.
                let puff = (1.0 - s_frac * s_frac) * w * 0.16;
                let p = center + side * (s_frac * w * 0.5) + surf_n * puff;
                let n = (surf_n + side * (s_frac * 0.44)).normalize_or(surf_n);
                let uv = glam::Vec2::new(
                    u0 + (s_frac * 0.5 + 0.5) * u_span,
                    (0.04 + t * 0.95).clamp(0.004, 0.996),
                );
                ring_pos.push(p);
                ring_nrm.push(n);
                ring_uv.push(uv);
            }
        }

        // Front side of arched lock card.
        let base_f = positions.len() as u32;
        positions.extend_from_slice(&ring_pos);
        normals.extend_from_slice(&ring_nrm);
        uvs.extend_from_slice(&ring_uv);
        for l in 0..LOCK_L_SEGS {
            for j in 0..LOCK_W_SEGS {
                let i0 = base_f + (l * cols + j) as u32;
                let i1 = i0 + 1;
                let i2 = i0 + cols as u32;
                let i3 = i2 + 1;
                indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
            }
        }

        // Slightly inset back side with reversed winding so swept locks stay solid from all angles.
        let base_b = positions.len() as u32;
        for (p, n) in ring_pos.iter().zip(&ring_nrm) {
            positions.push(*p - *n * (unit * 0.0018));
            normals.push(-*n);
        }
        uvs.extend_from_slice(&ring_uv);
        for l in 0..LOCK_L_SEGS {
            for j in 0..LOCK_W_SEGS {
                let i0 = base_b + (l * cols + j) as u32;
                let i1 = i0 + 1;
                let i2 = i0 + cols as u32;
                let i3 = i2 + 1;
                indices.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
            }
        }
    }
}

/// Deterministic `256×128` RGBA8 tileable wispy hair-strand card texture.
/// Grayscale sRGB RGB is multiplied by `material.base_color` so every hair color
/// gets natural longitudinal fibers, darker roots, soft highlight bands, and crisp
/// tapered alpha-`MASK` tips with gaps peeking through to the skin/sky.
fn hair_strand_card_image() -> Option<Image> {
    static IMG: OnceLock<Option<Image>> = OnceLock::new();
    IMG.get_or_init(|| {
        const W: u32 = 256;
        const H: u32 = 128;
        let mut rgba = Vec::with_capacity((W * H * 4) as usize);
        let hash1 = |x: f32| -> f32 {
            let v = (x * 127.1 + 311.7).sin() * 43_758.547;
            v - v.floor()
        };
        for y in 0..H {
            let v = y as f32 / (H - 1) as f32;
            for x in 0..W {
                let u = x as f32 / W as f32;
                // Gentle organic sway bending lower tips slightly to the side.
                let sway = (v * 3.1 + u * TAU * 2.0).sin() * 0.012 * v * v;
                let us = (u + sway).rem_euclid(1.0);
                // Multi-frequency tileable strand waves (exact integer harmonics => 0 seam).
                let lock_a = (us * TAU * 10.0).sin() * 0.5 + 0.5;
                let lock_b = (us * TAU * 23.0 + 1.4).sin() * 0.5 + 0.5;
                let strand_c = (us * TAU * 57.0 + 0.6).sin() * 0.5 + 0.5;
                let micro_d = (us * TAU * 113.0 + 2.3).sin() * 0.5 + 0.5;
                // Staggered tapered wisp lengths strictly across the overhanging fringe zone
                // (v=0.56..0.99) with crisp airy transparent gaps showing forehead skin/sky.
                let wisp_len = 0.58
                    + 0.19 * lock_a
                    + 0.11 * lock_b
                    + 0.07 * strand_c
                    + 0.04 * hash1((us * 113.0).floor());
                let tip_fade = 1.0 - smoothstep_local(wisp_len - 0.20, wisp_len, v);
                // Deep feathery strand splits start just past the inner dome edge (v=0.52).
                let split_strength = smoothstep_local(0.50, 0.84, v);
                let fiber_mask = lock_b * 0.26 + strand_c * 0.46 + micro_d * 0.28;
                let density = if v < 0.50 {
                    1.0
                } else {
                    tip_fade * (1.0 - split_strength * (1.0 - fiber_mask).clamp(0.0, 1.0) * 1.60)
                };
                let alpha = (density * 1.25).clamp(0.0, 1.0);
                // Rich silky longitudinal fiber shading: deeper roots, gentle sheen, tapered tips.
                let root_ao = 0.64 + 0.34 * smoothstep_local(0.0, 0.42, v);
                let fiber_lum = 0.56 + 0.44 * (lock_a * 0.22 + strand_c * 0.50 + micro_d * 0.28);
                let sheen = 1.0 + 0.06 * (-(v - 0.38).powi(2) / 0.06).exp();
                let lum = (root_ao * fiber_lum * sheen).clamp(0.36, 1.0);
                let byte = (lum * 255.0).round() as u8;
                // Smooth continuous alpha gradient drives hardware 4x MSAA alpha-to-coverage
                // for silky anti-aliased wispy bangs and hair-card tips.
                let ab = (alpha * 255.0).round() as u8;
                rgba.extend_from_slice(&[byte, byte, byte, ab]);
            }
        }
        let mut png_bytes = Vec::with_capacity(16 * 1024);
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

#[inline]
fn smoothstep_local(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Lightweight critically-damped secondary spring state for real-time hair sway
/// under character velocity and ambient breeze (§7). Zero allocations.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct HairSpringState {
    pub(crate) offset: Vec3,
    pub(crate) velocity: Vec3,
}

#[cfg_attr(not(test), allow(dead_code))]
impl HairSpringState {
    pub(crate) fn step(&mut self, dt: f32, head_velocity: Vec3, breeze: Vec3) -> Vec3 {
        let dt = dt.clamp(0.0, 0.05);
        if dt <= 0.0 {
            return self.offset;
        }
        let stiffness = 42.0;
        let damping = 11.5;
        let target = (-head_velocity * 0.018 + breeze * 0.025).clamp_length_max(0.045);
        let accel = (target - self.offset) * stiffness - self.velocity * damping;
        self.velocity += accel * dt;
        self.offset = (self.offset + self.velocity * dt).clamp_length_max(0.05);
        self.offset
    }
}

/// Apply secondary hair-sway offset weighted smoothly from pinned crown (`0`)
/// to free lower hairline (`1`) across the manifold hair dome.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn apply_hair_sway(mesh: &mut Mesh, offset: Vec3) {
    if offset.length_squared() <= 1e-10 {
        return;
    }
    let cols = CAP_SEGS + 1;
    for (i, v) in mesh.vertices.iter_mut().enumerate() {
        let r = i / cols;
        let u = (r as f32 / CAP_RINGS as f32).clamp(0.0, 1.0);
        v.position += offset * (u * u);
    }
}

#[cfg(test)]
mod sway_tests {
    use super::*;

    #[test]
    fn secondary_hair_spring_stays_bounded_and_settles_smoothly() {
        let mut s = HairSpringState::default();
        for _ in 0..40 {
            let off = s.step(1.0 / 60.0, Vec3::new(3.0, 0.0, 0.0), Vec3::ZERO);
            assert!(off.is_finite() && off.length() <= 0.05 + 1e-6);
        }
        assert!(s.offset.x < -0.01, "hair should trail opposite motion");
        for _ in 0..180 {
            s.step(1.0 / 60.0, Vec3::ZERO, Vec3::ZERO);
        }
        assert!(s.offset.length() < 1e-3, "spring must settle cleanly");

        let mut test_mesh = Mesh {
            material: Material {
                base_color: Vec3::ONE,
                roughness: 0.5,
                metallic: 0.0,
            },
            double_sided: false,
            vertex_rgb: None,
            paint: None,
            normal_paint: None,
            metallic_roughness: None,
            uv: Vec::new(),
            vertices: (0..HAIR_LOCK_VERTICES)
                .map(|_| Vertex {
                    position: Vec3::ZERO,
                    normal: Vec3::Y,
                })
                .collect(),
            indices: Vec::new(),
        };
        apply_hair_sway(&mut test_mesh, Vec3::new(0.02, 0.0, 0.0));
        assert_eq!(test_mesh.vertices[0].position.x, 0.0);
        let tip_idx = CAP_RINGS * (CAP_SEGS + 1);
        assert!((test_mesh.vertices[tip_idx].position.x - 0.02).abs() < 1e-6);
    }
}
