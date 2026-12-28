//! CLI command `rozzmodeling simulate-physics --config SIM.json --out OUT.scene.json [--steps N] [--dt S]`
//! Runs deterministic rigid-body + XPBD cloth banner + XPBD hair strand physics and emits
//! a directly renderable RozzModeling `.scene.json` frame.
use crate::scene::{Camera, Geometry, Light, Material, Object, Scene};
use glam::{Vec2, Vec3};
use rozz_physics::{
    build_ragdoll, BodyShape, ClothGrid, HairStrand, Joint, PhysicsWorld, SphereCollider, WindField,
};
use serde::Deserialize;
use serde_json::json;
use std::{fs, path::Path};

#[derive(Deserialize)]
struct HairStrandCfg {
    id: String,
    root: Vec3,
    segments: usize,
    seg_len: f32,
    #[serde(default = "neg_y")]
    dir: Vec3,
    #[serde(default = "hair_col")]
    color: Vec3,
}

#[derive(Deserialize)]
struct BannerCfg {
    id: String,
    top_left: Vec3,
    cols: usize,
    rows: usize,
    width: f32,
    height: f32,
    #[serde(default = "banner_col")]
    color: Vec3,
}

#[derive(Deserialize)]
struct RagdollCfg {
    id_prefix: String,
    position: Vec3,
    #[serde(default)]
    impulse: Vec3,
}

#[derive(Deserialize)]
struct SimConfig {
    #[serde(default = "default_steps")]
    steps: u32,
    #[serde(default = "default_dt")]
    dt: f32,
    #[serde(default = "default_substeps")]
    substeps: u32,
    #[serde(default)]
    base_scene: Option<String>,
    #[serde(default)]
    camera: Option<Camera>,
    #[serde(default)]
    light: Option<Light>,
    #[serde(default)]
    world: PhysicsWorld,
    #[serde(default)]
    ragdolls: Vec<RagdollCfg>,
    #[serde(default)]
    wind: WindField,
    #[serde(default)]
    colliders: Vec<SphereCollider>,
    #[serde(default)]
    banners: Vec<BannerCfg>,
    #[serde(default)]
    hair_strands: Vec<HairStrandCfg>,
    #[serde(default)]
    body_colors: Vec<Vec3>,
    #[serde(default)]
    floor_color: Option<Vec3>,
    #[serde(default = "default_emit_floor")]
    emit_floor: bool,
}

fn default_emit_floor() -> bool {
    true
}

fn default_steps() -> u32 {
    60
}
fn default_dt() -> f32 {
    1.0 / 60.0
}
fn default_substeps() -> u32 {
    6
}
fn neg_y() -> Vec3 {
    Vec3::NEG_Y
}
fn hair_col() -> Vec3 {
    Vec3::new(0.18, 0.11, 0.08)
}
fn banner_col() -> Vec3 {
    Vec3::new(0.62, 0.12, 0.14)
}

fn make_obj(id: String, position: Vec3, geometry: Geometry, material: Material) -> Object {
    Object {
        double_sided: false,
        base_color_texture: None,
        normal_texture: None,
        metallic_roughness_texture: None,
        id,
        position,
        geometry,
        material,
    }
}

pub(crate) fn run_cli(args: &[String]) -> Result<String, String> {
    let mut cfg_p: Option<&str> = None;
    let mut out_p: Option<&str> = None;
    let mut steps_ov: Option<u32> = None;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--config" if i + 1 < args.len() => {
                cfg_p = Some(&args[i + 1]);
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_p = Some(&args[i + 1]);
                i += 2;
            }
            "--steps" if i + 1 < args.len() => {
                steps_ov = Some(
                    args[i + 1]
                        .parse()
                        .map_err(|_| "invalid --steps".to_string())?,
                );
                i += 2;
            }
            other => return Err(format!("unexpected flag {other}")),
        }
    }
    let cfg_path = Path::new(cfg_p.ok_or("missing --config")?);
    let out_path = Path::new(out_p.ok_or("missing --out")?);
    let raw = fs::read_to_string(cfg_path).map_err(|e| format!("read config: {e}"))?;
    let cfg: SimConfig = serde_json::from_str(&raw).map_err(|e| format!("parse config: {e}"))?;

    let mut world = cfg.world;
    let ragdoll_count = cfg.ragdolls.len();
    for rd in &cfg.ragdolls {
        let ids = build_ragdoll(&mut world, &rd.id_prefix, rd.position);
        if rd.impulse.length_squared() > 1e-6 {
            world.bodies[ids[1]].velocity += rd.impulse;
            world.bodies[ids[2]].velocity += rd.impulse * 0.65;
        }
    }
    let mut banners: Vec<(BannerCfg, ClothGrid)> = cfg
        .banners
        .into_iter()
        .map(|b| {
            let g = ClothGrid::banner(&b.id, b.top_left, b.cols, b.rows, b.width, b.height);
            (b, g)
        })
        .collect();
    let mut strands: Vec<(HairStrandCfg, HairStrand)> = cfg
        .hair_strands
        .into_iter()
        .map(|h| {
            let s = HairStrand::new(&h.id, h.root, h.segments, h.seg_len, h.dir);
            (h, s)
        })
        .collect();

    let steps = steps_ov.unwrap_or(cfg.steps);
    let dt = cfg.dt.clamp(1e-4, 0.05);
    for step in 0..steps {
        world.step(dt, cfg.substeps);
        let t = step as f32 * dt;
        for (_, b) in &mut banners {
            b.step(dt, t, world.gravity, &cfg.wind, &cfg.colliders);
        }
        for (_, s) in &mut strands {
            s.step(dt, t, world.gravity, &cfg.wind, &cfg.colliders);
        }
    }

    let mut scene = if let Some(ref base_path) = cfg.base_scene {
        let p = Path::new(base_path);
        let text = fs::read_to_string(p).map_err(|e| format!("read base_scene: {e}"))?;
        let mut s: Scene =
            serde_json::from_str(&text).map_err(|e| format!("parse base_scene: {e}"))?;
        if let Some(c) = cfg.camera {
            s.camera = c;
        }
        if let Some(l) = cfg.light {
            s.light = l;
        }
        s
    } else {
        let mut s = Scene::empty();
        s.camera = cfg.camera.unwrap_or(Camera {
            eye: Vec3::new(1.8, 1.55, 4.4),
            target: Vec3::new(0.0, 0.85, 0.0),
            fov_y_deg: 40.0,
        });
        s.light = cfg.light.unwrap_or(Light {
            direction: Vec3::new(-0.72, 0.55, 0.48).normalize(),
            color: Vec3::new(1.0, 0.90, 0.78),
            intensity: 2.8,
        });
        s
    };

    // Ground plane slab (skipped when layering onto an existing scene with its own floor)
    if cfg.emit_floor && cfg.base_scene.is_none() {
        scene.objects.push(make_obj(
            "phys_floor".into(),
            Vec3::new(0.0, world.ground_y - 0.05, 0.0),
            Geometry::Box {
                size: Vec3::new(10.0, 0.1, 10.0),
            },
            Material {
                base_color: cfg.floor_color.unwrap_or(Vec3::new(0.24, 0.24, 0.25)),
                roughness: 0.78,
                metallic: 0.0,
            },
        ));
    }

    // Rigid bodies
    let palette = [
        Vec3::new(0.76, 0.52, 0.28),
        Vec3::new(0.28, 0.56, 0.78),
        Vec3::new(0.72, 0.28, 0.24),
        Vec3::new(0.32, 0.66, 0.44),
        Vec3::new(0.84, 0.68, 0.24),
    ];
    for (idx, b) in world.bodies.iter().enumerate() {
        let color = cfg
            .body_colors
            .get(idx)
            .copied()
            .unwrap_or(palette[idx % palette.len()]);
        let geom = match b.shape {
            BodyShape::Sphere { radius } => Geometry::Sphere {
                radius,
                segments: 24,
            },
            BodyShape::Box { half_extents } => {
                // Emit rotated OBB mesh so spin/tilt renders accurately!
                let hs = half_extents;
                let local_corners = [
                    Vec3::new(-hs.x, -hs.y, -hs.z),
                    Vec3::new(hs.x, -hs.y, -hs.z),
                    Vec3::new(hs.x, hs.y, -hs.z),
                    Vec3::new(-hs.x, hs.y, -hs.z),
                    Vec3::new(-hs.x, -hs.y, hs.z),
                    Vec3::new(hs.x, -hs.y, hs.z),
                    Vec3::new(hs.x, hs.y, hs.z),
                    Vec3::new(-hs.x, hs.y, hs.z),
                ];
                let faces: [([usize; 4], Vec3); 6] = [
                    ([4, 5, 6, 7], Vec3::Z),
                    ([1, 0, 3, 2], Vec3::NEG_Z),
                    ([5, 1, 2, 6], Vec3::X),
                    ([0, 4, 7, 3], Vec3::NEG_X),
                    ([7, 6, 2, 3], Vec3::Y),
                    ([0, 1, 5, 4], Vec3::NEG_Y),
                ];
                let mut pos = Vec::with_capacity(24);
                let mut nrm = Vec::with_capacity(24);
                let mut ix = Vec::with_capacity(36);
                for (f_i, (quad, ln)) in faces.iter().enumerate() {
                    let base = (f_i * 4) as u32;
                    let wn = (b.rotation * *ln).normalize_or(Vec3::Y);
                    for &ci in quad {
                        pos.push(b.rotation * local_corners[ci]);
                        nrm.push(wn);
                    }
                    ix.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
                }
                Geometry::Mesh {
                    positions: pos,
                    indices: ix,
                    normals: nrm,
                    uv: Vec::new(),
                }
            }
            BodyShape::Capsule {
                radius,
                half_height,
            } => Geometry::Cylinder {
                radius,
                height: half_height * 2.0,
                segments: 20,
            },
        };
        let is_metal = matches!(b.shape, BodyShape::Sphere { .. });
        scene.objects.push(make_obj(
            b.id.clone(),
            b.position,
            geom,
            Material {
                base_color: color,
                roughness: if is_metal { 0.22 } else { 0.72 },
                metallic: if is_metal { 0.65 } else { 0.0 },
            },
        ));
    }

    // Render thin steel rod links for active Distance / Pin / Hinge joints!
    for (ji, j) in world.joints.iter().enumerate() {
        let (p0, p1) = match *j {
            Joint::Distance {
                a,
                b,
                anchor_a,
                anchor_b,
                ..
            } if a < world.bodies.len() && b < world.bodies.len() => (
                world.bodies[a].position + world.bodies[a].rotation * anchor_a,
                world.bodies[b].position + world.bodies[b].rotation * anchor_b,
            ),
            Joint::Pin {
                body,
                local_anchor,
                world_anchor,
                ..
            } if body < world.bodies.len() => (
                world.bodies[body].position + world.bodies[body].rotation * local_anchor,
                world_anchor,
            ),
            Joint::Hinge {
                body,
                local_anchor,
                world_anchor,
                ..
            } if body < world.bodies.len() => (
                world.bodies[body].position + world.bodies[body].rotation * local_anchor,
                world_anchor,
            ),
            _ => continue,
        };
        let d = p1 - p0;
        if d.length() < 0.01 {
            continue;
        }
        let dir = d.normalize();
        let up = if dir.x.abs() < 0.9 { Vec3::X } else { Vec3::Z };
        let u = dir.cross(up).normalize_or(Vec3::X) * 0.008;
        let v = dir.cross(u).normalize_or(Vec3::Z) * 0.008;
        let ring = [u, v, -u, -v];
        let mut pos = Vec::with_capacity(8);
        let mut nrm = Vec::with_capacity(8);
        let mut ix = Vec::with_capacity(24);
        for &r in &ring {
            pos.push(p0 + r);
            nrm.push(r.normalize());
        }
        for &r in &ring {
            pos.push(p1 + r);
            nrm.push(r.normalize());
        }
        for s in 0..4u32 {
            let s1 = (s + 1) % 4;
            ix.extend_from_slice(&[s, s1, s + 4, s1, s1 + 4, s + 4]);
        }
        scene.objects.push(make_obj(
            format!("phys_joint_{ji}"),
            Vec3::ZERO,
            Geometry::Mesh {
                positions: pos,
                indices: ix,
                normals: nrm,
                uv: Vec::new(),
            },
            Material {
                base_color: Vec3::new(0.62, 0.64, 0.68),
                roughness: 0.34,
                metallic: 0.85,
            },
        ));
    }

    // XPBD cloth banners (closed double-layered thin sheet with stitched perimeter hem — zero seam!)
    for (bcfg, banner) in &banners {
        let (pos, nrm, idx, uv) = banner.to_mesh_arrays();
        let n_v = pos.len() as u32;
        let mut positions = pos.clone();
        let mut normals = nrm.clone();
        let mut indices = idx.clone();
        let mut uvs: Vec<Vec2> = uv.iter().map(|u| Vec2::new(u[0], u[1])).collect();
        let thick = 0.005_f32;
        for i in 0..pos.len() {
            positions.push(pos[i] - nrm[i] * thick);
            normals.push(-nrm[i]);
            uvs.push(uvs[i]);
        }
        for tri in idx.as_chunks::<3>().0 {
            indices.extend_from_slice(&[tri[0] + n_v, tri[2] + n_v, tri[1] + n_v]);
        }
        // Stitch all 4 perimeter hems cleanly so grazing edges never show dark slits!
        let cols = banner.cols as u32;
        let rows = banner.rows as u32;
        let mut stitch = |a: u32, b: u32| {
            let ab = a + n_v;
            let bb = b + n_v;
            indices.extend_from_slice(&[a, b, ab, b, bb, ab]);
        };
        for c in 0..cols.saturating_sub(1) {
            stitch(c + 1, c);
            let bot = (rows - 1) * cols;
            stitch(bot + c, bot + c + 1);
        }
        for r in 0..rows.saturating_sub(1) {
            stitch(r * cols, (r + 1) * cols);
            let right = cols - 1;
            stitch((r + 1) * cols + right, r * cols + right);
        }
        scene.objects.push(make_obj(
            bcfg.id.clone(),
            Vec3::ZERO,
            Geometry::Mesh {
                positions,
                indices,
                normals,
                uv: uvs,
            },
            Material {
                base_color: bcfg.color,
                roughness: 0.88,
                metallic: 0.0,
            },
        ));
    }

    // XPBD dynamic hair strands rendered as smooth tapered tube ribbons
    for (hcfg, strand) in &strands {
        let segs = strand.positions.len();
        if segs < 2 {
            continue;
        }
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut indices = Vec::new();
        let sides = 6usize;
        for (k, &p) in strand.positions.iter().enumerate() {
            let t_frac = k as f32 / (segs - 1) as f32;
            let rad = 0.0052 * (1.0 - t_frac * 0.78);
            let tangent = if k + 1 < segs {
                (strand.positions[k + 1] - p).normalize_or(Vec3::NEG_Y)
            } else {
                (p - strand.positions[k - 1]).normalize_or(Vec3::NEG_Y)
            };
            let up = if tangent.x.abs() < 0.9 {
                Vec3::X
            } else {
                Vec3::Z
            };
            let u = tangent.cross(up).normalize_or(Vec3::X);
            let v = tangent.cross(u).normalize_or(Vec3::Z);
            for s in 0..sides {
                let ang = std::f32::consts::TAU * s as f32 / sides as f32;
                let dir = u * ang.cos() + v * ang.sin();
                positions.push(p + dir * rad);
                normals.push(dir);
            }
        }
        for k in 0..(segs - 1) {
            for s in 0..sides {
                let s1 = (s + 1) % sides;
                let a = (k * sides + s) as u32;
                let b = (k * sides + s1) as u32;
                let c = ((k + 1) * sides + s) as u32;
                let d = ((k + 1) * sides + s1) as u32;
                indices.extend_from_slice(&[a, b, c, b, d, c]);
            }
        }
        scene.objects.push(make_obj(
            hcfg.id.clone(),
            Vec3::ZERO,
            Geometry::Mesh {
                positions,
                indices,
                normals,
                uv: Vec::new(),
            },
            Material {
                base_color: hcfg.color,
                roughness: 0.45,
                metallic: 0.0,
            },
        ));
    }

    let json_text = serde_json::to_string(&scene).map_err(|e| format!("serialize: {e}"))?;
    fs::write(out_path, json_text).map_err(|e| format!("write out: {e}"))?;
    Ok(json!({
        "ok": true,
        "steps": steps,
        "sim_time_s": world.time,
        "bodies": world.bodies.len(),
        "joints": world.joints.len(),
        "ragdolls": ragdoll_count,
        "sleeping_bodies": world.bodies.iter().filter(|b| b.sleeping).count(),
        "banners": banners.len(),
        "hair_strands": strands.len(),
        "out": out_path.display().to_string(),
    })
    .to_string())
}
