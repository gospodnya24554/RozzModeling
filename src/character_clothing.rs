//! Tailored parametric clothing (`t_shirt`/`shirt`/`jacket`, `shorts`/`pants`,
//! sculpted rounded `shoes` with flat soles) and facial hair (`stubble`,
//! `mustache`, `goatee`, `full`) conformed onto deformed canonical
//! `assets/human-body.rzm` meshes using exact iso-curve SDF triangle clipping
//! (razor-smooth collars, waist hems, sleeve cuffs, and shorts hems with zero
//! sawtooth zig-zags).
use super::{bind_triangles, decode_vertex, FacialForm, BODY, COUNT};
use crate::{
    scene::{Material, Mesh, SceneError, Vertex},
    texture::{BaseColorFilter, Image, Paint},
};
use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, f32::consts::TAU, sync::OnceLock};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum TopStyle {
    #[default]
    None,
    TShirt,
    Shirt,
    Jacket,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum BottomStyle {
    #[default]
    None,
    Shorts,
    Pants,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum FacialHairStyle {
    #[default]
    None,
    Stubble,
    Mustache,
    Goatee,
    Full,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Outfit {
    #[serde(default)]
    pub(crate) top: TopStyle,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::scene::present"
    )]
    pub(crate) top_color: Option<[f32; 3]>,
    #[serde(default)]
    pub(crate) bottom: BottomStyle,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::scene::present"
    )]
    pub(crate) bottom_color: Option<[f32; 3]>,
    #[serde(default)]
    pub(crate) shoes: bool,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::scene::present"
    )]
    pub(crate) shoes_color: Option<[f32; 3]>,
}

impl Outfit {
    pub(crate) fn is_empty(self) -> bool {
        matches!(self.top, TopStyle::None)
            && matches!(self.bottom, BottomStyle::None)
            && !self.shoes
    }

    pub(crate) fn validate(self, path: &str) -> Result<(), SceneError> {
        for (field, rgb) in [
            ("top_color", self.top_color),
            ("bottom_color", self.bottom_color),
            ("shoes_color", self.shoes_color),
        ] {
            if let Some(c) = rgb {
                if c.iter().any(|&v| !(0. ..=1.).contains(&v)) {
                    return Err(crate::error(
                        "invalid_range",
                        format!("{path}.outfit.{field}"),
                        "expected finite linear RGB components in 0..=1",
                    ));
                }
            }
        }
        Ok(())
    }

    fn resolved_top_color(self) -> Vec3 {
        self.top_color
            .map(Vec3::from_array)
            .unwrap_or(match self.top {
                TopStyle::Jacket => Vec3::new(0.09, 0.11, 0.15),
                TopStyle::Shirt => Vec3::new(0.14, 0.22, 0.34),
                _ => Vec3::new(0.68, 0.67, 0.64),
            })
    }

    fn resolved_bottom_color(self) -> Vec3 {
        self.bottom_color
            .map(Vec3::from_array)
            .unwrap_or(Vec3::new(0.10, 0.12, 0.16))
    }

    fn resolved_shoes_color(self) -> Vec3 {
        self.shoes_color
            .map(Vec3::from_array)
            .unwrap_or(Vec3::new(0.09, 0.06, 0.04))
    }
}

/// Exact iso-curve clipped triangle patch referencing canonical vertex IDs
/// and linear edge cuts `(u, v, t)` so deformed bodies always get razor-smooth
/// collars, hems, cuffs, and facial hair edges.
enum PatchVert {
    Orig(usize),
    Cut { a: usize, b: usize, t: f32 },
}

struct ClipPlan {
    verts: Vec<PatchVert>,
    indices: Vec<u32>,
}

fn build_clipped_plan(sdf: impl Fn(Vec3) -> f32, require_front: bool) -> ClipPlan {
    let packed = BODY[12..12 + 6 * COUNT].as_chunks::<6>().0;
    let dists: Vec<f32> = packed.iter().map(|&raw| sdf(decode_vertex(raw))).collect();
    let mut orig_map = HashMap::<u16, u32>::new();
    let mut edge_map = HashMap::<(u16, u16), u32>::new();
    let mut verts = Vec::new();
    let mut indices = Vec::new();

    let get_orig = |id: u16, orig_map: &mut HashMap<u16, u32>, verts: &mut Vec<PatchVert>| -> u32 {
        *orig_map.entry(id).or_insert_with(|| {
            let next = verts.len() as u32;
            verts.push(PatchVert::Orig(usize::from(id)));
            next
        })
    };
    let get_cut = |u: u16,
                   v: u16,
                   edge_map: &mut HashMap<(u16, u16), u32>,
                   verts: &mut Vec<PatchVert>|
     -> u32 {
        let key = (u.min(v), u.max(v));
        *edge_map.entry(key).or_insert_with(|| {
            let (a, b) = (usize::from(key.0), usize::from(key.1));
            let da = dists[a];
            let db = dists[b];
            let denom = da - db;
            let t = if denom.abs() > 1e-9 {
                (da / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let next = verts.len() as u32;
            verts.push(PatchVert::Cut { a, b, t });
            next
        })
    };

    for tri in bind_triangles() {
        let inside = tri.map(|id| dists[usize::from(id)] >= 0.0);
        let count_in = inside.iter().filter(|&&b| b).count();
        if count_in == 0 {
            continue;
        }
        if require_front {
            let pa = decode_vertex(packed[usize::from(tri[0])]);
            let pb = decode_vertex(packed[usize::from(tri[1])]);
            let pc = decode_vertex(packed[usize::from(tri[2])]);
            if (pb - pa).cross(pc - pa).z <= 0.0 {
                continue;
            }
        }
        match count_in {
            3 => {
                let a = get_orig(tri[0], &mut orig_map, &mut verts);
                let b = get_orig(tri[1], &mut orig_map, &mut verts);
                let c = get_orig(tri[2], &mut orig_map, &mut verts);
                indices.extend_from_slice(&[a, b, c]);
            }
            1 => {
                let rot = (0..3).find(|&k| inside[k]).unwrap();
                let v0 = tri[rot];
                let v1 = tri[(rot + 1) % 3];
                let v2 = tri[(rot + 2) % 3];
                let a = get_orig(v0, &mut orig_map, &mut verts);
                let e01 = get_cut(v0, v1, &mut edge_map, &mut verts);
                let e02 = get_cut(v0, v2, &mut edge_map, &mut verts);
                indices.extend_from_slice(&[a, e01, e02]);
            }
            2 => {
                let rot = (0..3).find(|&k| !inside[k]).unwrap();
                let v0 = tri[rot];
                let v1 = tri[(rot + 1) % 3];
                let v2 = tri[(rot + 2) % 3];
                let e01 = get_cut(v0, v1, &mut edge_map, &mut verts);
                let b = get_orig(v1, &mut orig_map, &mut verts);
                let c = get_orig(v2, &mut orig_map, &mut verts);
                let e02 = get_cut(v0, v2, &mut edge_map, &mut verts);
                indices.extend_from_slice(&[e01, b, c, e01, c, e02]);
            }
            _ => unreachable!(),
        }
    }
    ClipPlan { verts, indices }
}

/// Smooth distance from point `p` to the mirrored canonical arm centerline
/// so torso + shoulder + elbow + forearm have zero seam gaps on any build.
fn arm_seg_dist(p: Vec3) -> f32 {
    let q = Vec3::new(p.x.abs(), p.y, p.z);
    // Upper arm + forearm polyline from shoulder socket to wrist crease.
    let s0 = Vec3::new(0.115, 0.790, -0.048);
    let s1 = Vec3::new(0.195, 0.695, -0.048);
    let s2 = Vec3::new(0.246, 0.625, -0.030);
    let seg_d = |a: Vec3, b: Vec3| -> (f32, f32) {
        let ab = b - a;
        let t = ((q - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0);
        ((q - (a + ab * t)).length(), t)
    };
    let (d0, _) = seg_d(s0, s1);
    let (d1, _) = seg_d(s1, s2);
    d0.min(d1)
}

fn crew_collar_cut(p: Vec3) -> f32 {
    // Graceful curved crewneck higher at the nape and lower across the clavicle.
    let front = ((p.z + 0.038) / 0.055).clamp(0.0, 1.0);
    let neck_h = 0.828 - front * 0.026;
    let dx = p.x / 0.056;
    let dy = (p.y - (neck_h + 0.030)) / 0.040;
    dx * dx + dy * dy - 1.0
}

fn top_plan(style: TopStyle) -> Option<&'static ClipPlan> {
    static TSHIRT: OnceLock<ClipPlan> = OnceLock::new();
    static SHIRT: OnceLock<ClipPlan> = OnceLock::new();
    static JACKET: OnceLock<ClipPlan> = OnceLock::new();
    match style {
        TopStyle::None => None,
        TopStyle::TShirt => Some(TSHIRT.get_or_init(|| {
            build_clipped_plan(
                |p| {
                    let hem = p.y - 0.542;
                    let top = 0.836 - p.y;
                    let collar = crew_collar_cut(p);
                    // Exclude forearms/hands below mid-bicep and exclude bare neck.
                    let in_torso = (0.132 - p.x.abs()).min(hem).min(top).min(collar * 0.045);
                    let sleeve_cut = (p.y - 0.715)
                        .min(0.210 - p.x.abs())
                        .min(0.055 - arm_seg_dist(p));
                    in_torso.max(sleeve_cut.min(hem).min(collar * 0.045))
                },
                false,
            )
        })),
        TopStyle::Shirt => Some(SHIRT.get_or_init(|| {
            build_clipped_plan(
                |p| {
                    let hem = p.y - 0.538;
                    let top = 0.840 - p.y;
                    let collar = crew_collar_cut(p);
                    let in_torso = (0.132 - p.x.abs()).min(hem).min(top).min(collar * 0.045);
                    // Continuous full sleeve to wrist crease (zero elbow gap, hands stay bare).
                    let sleeve_cut = (p.y - 0.625)
                        .min(0.252 - p.x.abs())
                        .min(0.058 - arm_seg_dist(p));
                    in_torso.max(sleeve_cut.min(collar * 0.045))
                },
                false,
            )
        })),
        TopStyle::Jacket => Some(JACKET.get_or_init(|| {
            build_clipped_plan(
                |p| {
                    let hem = p.y - 0.506;
                    let top = 0.844 - p.y;
                    let collar = crew_collar_cut(p);
                    let in_torso = (0.135 - p.x.abs()).min(hem).min(top).min(collar * 0.045);
                    let sleeve_cut = (p.y - 0.624)
                        .min(0.254 - p.x.abs())
                        .min(0.062 - arm_seg_dist(p));
                    in_torso.max(sleeve_cut.min(collar * 0.045))
                },
                false,
            )
        })),
    }
}

fn bottom_plan(style: BottomStyle) -> Option<&'static ClipPlan> {
    static SHORTS: OnceLock<ClipPlan> = OnceLock::new();
    static PANTS: OnceLock<ClipPlan> = OnceLock::new();
    match style {
        BottomStyle::None => None,
        BottomStyle::Shorts => Some(SHORTS.get_or_init(|| {
            build_clipped_plan(
                |p| (p.y - 0.348).min(0.566 - p.y).min(0.168 - p.x.abs()),
                false,
            )
        })),
        BottomStyle::Pants => Some(PANTS.get_or_init(|| {
            build_clipped_plan(
                |p| (p.y - 0.056).min(0.566 - p.y).min(0.168 - p.x.abs()),
                false,
            )
        })),
    }
}

fn facial_hair_plan(style: FacialHairStyle) -> Option<&'static ClipPlan> {
    static MUSTACHE: OnceLock<ClipPlan> = OnceLock::new();
    static GOATEE: OnceLock<ClipPlan> = OnceLock::new();
    static FULL: OnceLock<ClipPlan> = OnceLock::new();
    match style {
        FacialHairStyle::None => None,
        FacialHairStyle::Mustache => Some(MUSTACHE.get_or_init(|| {
            build_clipped_plan(
                |p| {
                    let dx = p.x / 0.0155;
                    let dy = (p.y - 0.8962) / 0.0046;
                    (1.0 - (dx * dx + dy * dy)).min(p.z - 0.022)
                },
                true,
            )
        })),
        FacialHairStyle::Goatee => Some(GOATEE.get_or_init(|| {
            build_clipped_plan(
                |p| {
                    let dx = p.x / 0.0115;
                    let dy = (p.y - 0.8755) / 0.0080;
                    (1.0 - (dx * dx + dy * dy)).min(p.z - 0.019)
                },
                true,
            )
        })),
        FacialHairStyle::Stubble | FacialHairStyle::Full => Some(FULL.get_or_init(|| {
            build_clipped_plan(
                |p| {
                    // Smooth rounded jaw/chin/upper-lip envelope excluding the vermilion lips.
                    let jx = p.x / 0.036;
                    let jy = (p.y - 0.883) / 0.024;
                    let jaw_oval = 1.0 - (jx * jx + jy * jy);
                    let lx = p.x / 0.0132;
                    let ly = (p.y - 0.8872) / 0.0072;
                    let lip_hole = (lx * lx + ly * ly) - 1.0;
                    let upper_cheek_trim = 0.9035 - p.y - (p.x.abs() - 0.012).max(0.0) * 0.25;
                    jaw_oval
                        .min(lip_hole)
                        .min(upper_cheek_trim * 60.0)
                        .min((p.z + 0.003) * 40.0)
                },
                true,
            )
        })),
    }
}

/// Sculpted rounded shoe geometry per foot (upper + flat sole = 2× small closed boxes
/// with rounded toe dome, eliminating visible bare toes inside painted socks).
const SHOE_SEGS_U: usize = 12;
const SHOE_SEGS_V: usize = 6;
const SHOE_VERTS_PER_FOOT: usize = (SHOE_SEGS_U + 1) * (SHOE_SEGS_V + 1) + 2 + SHOE_SEGS_U * 8;
const SHOE_TRIS_PER_FOOT: usize = SHOE_SEGS_U * SHOE_SEGS_V * 2 + SHOE_SEGS_U * 4;

pub(crate) fn clothing_budget(form: FacialForm) -> (usize, usize, usize) {
    let mut verts = 0usize;
    let mut tris = 0usize;
    let mut meshes = 0usize;
    if let Some(outfit) = form.outfit() {
        if let Some(p) = top_plan(outfit.top) {
            verts += p.verts.len();
            tris += p.indices.len() / 3;
            meshes += 1;
        }
        if let Some(p) = bottom_plan(outfit.bottom) {
            verts += p.verts.len();
            tris += p.indices.len() / 3;
            meshes += 1;
        }
        if outfit.shoes {
            verts += SHOE_VERTS_PER_FOOT * 2;
            tris += SHOE_TRIS_PER_FOOT * 2;
            meshes += 2; // shoe upper + rubber sole
        }
    }
    if let Some(p) = facial_hair_plan(form.facial_hair()) {
        verts += p.verts.len();
        tris += p.indices.len() / 3;
        meshes += 1;
    }
    (verts, tris, meshes)
}

pub(crate) fn clothing_triangles(form: FacialForm) -> usize {
    clothing_budget(form).1
}

fn emit_clipped_shell(
    body_vertices: &[Vertex],
    plan: &ClipPlan,
    offset: f32,
    material: Material,
    paint: Option<Paint>,
    uv_fn: impl Fn(Vec3) -> Vec2,
) -> Mesh {
    let mut vertices = Vec::with_capacity(plan.verts.len());
    let mut uv = if paint.is_some() {
        Vec::with_capacity(plan.verts.len())
    } else {
        Vec::new()
    };
    for pv in &plan.verts {
        let (base_p, base_n) = match *pv {
            PatchVert::Orig(id) => {
                let v = body_vertices[id];
                (v.position, v.normal.normalize_or(Vec3::Y))
            }
            PatchVert::Cut { a, b, t } => {
                let va = body_vertices[a];
                let vb = body_vertices[b];
                (
                    va.position.lerp(vb.position, t),
                    va.normal.lerp(vb.normal, t).normalize_or(va.normal),
                )
            }
        };
        vertices.push(Vertex {
            position: base_p + base_n * offset,
            normal: base_n,
        });
        if paint.is_some() {
            uv.push(uv_fn(base_p));
        }
    }
    Mesh {
        double_sided: false,
        vertex_rgb: None,
        paint,
        normal_paint: None,
        metallic_roughness: None,
        uv,
        vertices,
        indices: plan.indices.clone(),
        material,
    }
}

/// Build sculpted closed-toe sneakers/boots around each deformed foot's real bounds.
fn append_sculpted_shoes(out: &mut Vec<Mesh>, body_vertices: &[Vertex], height: f32, color: Vec3) {
    let packed = BODY[12..12 + 6 * COUNT].as_chunks::<6>().0;
    let mut uppers = Mesh {
        double_sided: false,
        vertex_rgb: None,
        paint: None,
        normal_paint: None,
        metallic_roughness: None,
        uv: Vec::new(),
        vertices: Vec::with_capacity(SHOE_VERTS_PER_FOOT * 2),
        indices: Vec::with_capacity(SHOE_TRIS_PER_FOOT * 2),
        material: Material {
            base_color: color,
            roughness: 0.44,
            metallic: 0.0,
        },
    };
    let mut soles = Mesh {
        double_sided: false,
        vertex_rgb: None,
        paint: None,
        normal_paint: None,
        metallic_roughness: None,
        uv: Vec::new(),
        vertices: Vec::with_capacity(48),
        indices: Vec::with_capacity(24),
        material: Material {
            base_color: Vec3::new(0.06, 0.06, 0.065).lerp(color * 0.25, 0.35),
            roughness: 0.88,
            metallic: 0.0,
        },
    };

    for side_sign in [-1.0f32, 1.0f32] {
        let mut mn = Vec3::splat(f32::INFINITY);
        let mut mx = Vec3::splat(f32::NEG_INFINITY);
        let mut found = 0usize;
        for (i, &raw) in packed.iter().enumerate() {
            let bind_p = decode_vertex(raw);
            if bind_p.y <= 0.062 && bind_p.x * side_sign > 0.02 {
                let p = body_vertices[i].position;
                mn = mn.min(p);
                mx = mx.max(p);
                found += 1;
            }
        }
        if found < 8 {
            continue;
        }
        // Comfortable leather/sneaker envelope completely hiding toes and heel.
        let pad_x = 0.008 * height;
        let pad_z = 0.012 * height;
        let sole_h = 0.014 * height;
        let cx = (mn.x + mx.x) * 0.5;
        let cz = (mn.z + mx.z) * 0.5;
        let rx = (mx.x - mn.x) * 0.5 + pad_x;
        let rz = (mx.z - mn.z) * 0.5 + pad_z;
        let y0 = mn.y;
        // Wrap full foot + instep cleanly so zero toes or heel skin poke through.
        let y_top = (mx.y + 0.014 * height).max(y0 + 0.068 * height);

        // Rounded upper dome shell.
        let base_u = uppers.vertices.len() as u32;
        let cols = SHOE_SEGS_U + 1;
        for iv in 0..=SHOE_SEGS_V {
            let v = iv as f32 / SHOE_SEGS_V as f32; // 0 bottom rim, 1 top collar/instep
            let elev = v * std::f32::consts::FRAC_PI_2;
            let (se, ce) = elev.sin_cos();
            for iu in 0..=SHOE_SEGS_U {
                let phi = (iu as f32 / SHOE_SEGS_U as f32) * TAU;
                let (sp, cp) = phi.sin_cos();
                let toe_w = (cp * 0.5 + 0.5).clamp(0.0, 1.0);
                let top_h = (y_top - (y0 + sole_h * 0.65)) * (1.0 - 0.18 * toe_w);
                let sx = rx * (0.88 + 0.12 * ce) * sp;
                let sz = rz * (0.92 + 0.08 * ce) * cp;
                let sy = (y0 + sole_h * 0.65) + top_h * se;
                let p = Vec3::new(cx + sx, sy, cz + sz);
                let n = Vec3::new(
                    sp * ce / rx.max(1e-4),
                    se / top_h.max(1e-4),
                    cp * ce / rz.max(1e-4),
                )
                .normalize_or(Vec3::Y);
                uppers.vertices.push(Vertex {
                    position: p,
                    normal: n,
                });
            }
        }
        for iv in 0..SHOE_SEGS_V {
            for iu in 0..SHOE_SEGS_U {
                let a = base_u + (iv * cols + iu) as u32;
                let b = a + 1;
                let c = a + cols as u32;
                let d = c + 1;
                // Outward CCW winding: (+X) x (+Y) = +Z outward.
                uppers.indices.extend_from_slice(&[a, b, c, b, d, c]);
            }
        }

        // Rounded elliptical sole slab matching the shoe upper footprint (zero boxy corners).
        let base_s = soles.vertices.len() as u32;
        let sx_r = rx * 1.02;
        let sz_r = rz * 1.02;
        let sy0 = y0 - 0.002 * height;
        let sy1 = y0 + sole_h;
        let segs = SHOE_SEGS_U as u32;
        let top_c = base_s;
        soles.vertices.push(Vertex {
            position: Vec3::new(cx, sy1, cz),
            normal: Vec3::Y,
        });
        let bot_c = base_s + 1;
        soles.vertices.push(Vertex {
            position: Vec3::new(cx, sy0, cz),
            normal: Vec3::NEG_Y,
        });
        for iu in 0..segs {
            let p0 = (iu as f32 / segs as f32) * TAU;
            let p1 = (((iu + 1) % segs) as f32 / segs as f32) * TAU;
            let (s0, c0) = p0.sin_cos();
            let (s1, c1) = p1.sin_cos();
            let (x0, z0) = (cx + sx_r * s0, cz + sz_r * c0);
            let (x1, z1) = (cx + sx_r * s1, cz + sz_r * c1);
            let rn = Vec3::new((s0 + s1) * 0.5, 0.0, (c0 + c1) * 0.5).normalize_or(Vec3::Z);
            // Top cap tri
            let tb = soles.vertices.len() as u32;
            soles.vertices.push(Vertex {
                position: Vec3::new(x0, sy1, z0),
                normal: Vec3::Y,
            });
            soles.vertices.push(Vertex {
                position: Vec3::new(x1, sy1, z1),
                normal: Vec3::Y,
            });
            soles.indices.extend_from_slice(&[top_c, tb + 1, tb]);
            // Bottom cap tri
            let bb = soles.vertices.len() as u32;
            soles.vertices.push(Vertex {
                position: Vec3::new(x0, sy0, z0),
                normal: Vec3::NEG_Y,
            });
            soles.vertices.push(Vertex {
                position: Vec3::new(x1, sy0, z1),
                normal: Vec3::NEG_Y,
            });
            soles.indices.extend_from_slice(&[bot_c, bb, bb + 1]);
            // Side rim quad
            let sb = soles.vertices.len() as u32;
            soles.vertices.push(Vertex {
                position: Vec3::new(x0, sy0, z0),
                normal: rn,
            });
            soles.vertices.push(Vertex {
                position: Vec3::new(x1, sy0, z1),
                normal: rn,
            });
            soles.vertices.push(Vertex {
                position: Vec3::new(x1, sy1, z1),
                normal: rn,
            });
            soles.vertices.push(Vertex {
                position: Vec3::new(x0, sy1, z0),
                normal: rn,
            });
            soles
                .indices
                .extend_from_slice(&[sb, sb + 1, sb + 2, sb, sb + 2, sb + 3]);
        }
    }

    if !uppers.indices.is_empty() {
        out.push(uppers);
        out.push(soles);
    }
}

/// Cached high-res `256×128` RGBA8 seamless beard/stubble follicle texture
/// (fine smooth hairs, zero coarse block pixels).
fn beard_card_image(stubble: bool) -> Option<Image> {
    static FULL_IMG: OnceLock<Option<Image>> = OnceLock::new();
    static STUB_IMG: OnceLock<Option<Image>> = OnceLock::new();
    let slot = if stubble { &STUB_IMG } else { &FULL_IMG };
    slot.get_or_init(|| {
        const W: u32 = 256;
        const H: u32 = 128;
        let mut rgba = Vec::with_capacity((W * H * 4) as usize);
        let hash2 = |x: f32, y: f32| -> f32 {
            let v = (x * 127.1 + y * 311.7).sin() * 43_758.547;
            v - v.floor()
        };
        for y in 0..H {
            let v = y as f32 / (H - 1) as f32;
            for x in 0..W {
                let u = x as f32 / W as f32;
                let s1 = (u * TAU * 48.0 + (v * TAU * 2.0).sin() * 0.6).sin() * 0.5 + 0.5;
                let s2 = (u * TAU * 97.0 - (v * TAU * 3.0).cos() * 0.5).sin() * 0.5 + 0.5;
                let dash = (v * TAU * 18.0 + hash2(u * 200.0, 1.0) * TAU).sin() * 0.5 + 0.5;
                let fine = hash2(x as f32 * 0.87, y as f32 * 0.91);
                let alpha = if stubble {
                    // Ultra-fine sparse diagonal hair flecks (zero QR-code squares).
                    if s2 > 0.72 && dash > 0.58 && fine > 0.25 {
                        255u8
                    } else {
                        0u8
                    }
                } else {
                    let density = s1 * 0.48 + s2 * 0.40 + dash * 0.12;
                    if density > 0.22 {
                        255u8
                    } else {
                        0u8
                    }
                };
                let lum = (0.56 + 0.44 * (s1 * 0.45 + s2 * 0.55)).clamp(0.36, 1.0);
                let byte = (lum * 255.0).round() as u8;
                rgba.extend_from_slice(&[byte, byte, byte, alpha]);
            }
        }
        let mut png_bytes = Vec::with_capacity(12 * 1024);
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

pub(crate) fn append_outfit_and_beard(
    out: &mut Vec<Mesh>,
    body_vertices: &[Vertex],
    form: FacialForm,
) {
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for v in body_vertices {
        min_y = min_y.min(v.position.y);
        max_y = max_y.max(v.position.y);
    }
    let height = (max_y - min_y).clamp(0.5, 3.0);

    if let Some(outfit) = form.outfit() {
        if let Some(plan) = top_plan(outfit.top) {
            let (offset, rough) = match outfit.top {
                TopStyle::Jacket => (0.0085 * height, 0.72),
                TopStyle::Shirt => (0.0054 * height, 0.82),
                _ => (0.0046 * height, 0.86),
            };
            out.push(emit_clipped_shell(
                body_vertices,
                plan,
                offset,
                Material {
                    base_color: outfit.resolved_top_color(),
                    roughness: rough,
                    metallic: 0.0,
                },
                None,
                |_| Vec2::ZERO,
            ));
        }
        if let Some(plan) = bottom_plan(outfit.bottom) {
            out.push(emit_clipped_shell(
                body_vertices,
                plan,
                0.0040 * height,
                Material {
                    base_color: outfit.resolved_bottom_color(),
                    roughness: 0.86,
                    metallic: 0.0,
                },
                None,
                |_| Vec2::ZERO,
            ));
        }
        if outfit.shoes {
            append_sculpted_shoes(out, body_vertices, height, outfit.resolved_shoes_color());
        }
    }

    let fh = form.facial_hair();
    if let Some(plan) = facial_hair_plan(fh) {
        let is_stubble = matches!(fh, FacialHairStyle::Stubble);
        let paint = beard_card_image(is_stubble).map(|image| Paint {
            image,
            filter: BaseColorFilter::Nearest,
            alpha_factor: 1.0,
            alpha_cutoff: Some(0.45),
        });
        let offset = if is_stubble {
            0.00028 * height
        } else {
            0.00062 * height
        };
        let hair_rgb = (form.resolved_hair_color() * if is_stubble { 0.85 } else { 0.94 })
            .clamp(Vec3::splat(0.015), Vec3::splat(0.85));
        out.push(emit_clipped_shell(
            body_vertices,
            plan,
            offset,
            Material {
                base_color: hair_rgb,
                roughness: if is_stubble { 0.78 } else { 0.62 },
                metallic: 0.0,
            },
            paint,
            |p| {
                let u = ((p.x / height) * 14.0 + 0.5).rem_euclid(1.0);
                let v = (((p.y - min_y) / height) * 12.0).rem_euclid(1.0);
                Vec2::new(u.clamp(0.004, 0.996), v.clamp(0.004, 0.996))
            },
        ));
    }
}
