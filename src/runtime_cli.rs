//! CLI command: `rozzmodeling play-sim --config GAME.json --out OUT.scene.json [--steps N] [--events OUT.json] [--audio OUT.wav]`
//! Runs deterministic GameWorld ticks (capsule character controller, raycast, triggers,
//! NPC patrol, physics + joints + cloth banners, scriptable rules) and exports a renderable
//! `.scene.json` frame, event timeline JSON, and procedural 44.1 kHz PCM `.wav` audio track!
use crate::scene::{Camera, Geometry, Light, Material, Object, Scene};
use glam::{Quat, Vec2, Vec3};
use rozz_physics::{BodyShape, ClothGrid, SphereCollider, WindField};
use rozz_runtime::{write_wav, GameWorld, InputFrame};
use serde::Deserialize;
use serde_json::json;
use std::{fs, path::Path};

#[derive(Deserialize)]
struct ScriptedInput {
    from_step: u32,
    to_step: u32,
    #[serde(default)]
    input: InputFrame,
}

#[derive(Deserialize)]
struct BannerSpec {
    id: String,
    top_left: Vec3,
    cols: usize,
    rows: usize,
    width: f32,
    height: f32,
    color: Vec3,
}

#[derive(Deserialize)]
struct GameConfig {
    #[serde(default = "default_steps")]
    steps: u32,
    #[serde(default = "default_dt")]
    dt: f32,
    #[serde(default = "default_wind_audio")]
    ambient_wind_gain: f32,
    #[serde(default)]
    light: Option<Light>,
    #[serde(default)]
    camera_override: Option<Camera>,
    #[serde(default)]
    world: GameWorld,
    #[serde(default)]
    inputs: Vec<ScriptedInput>,
    #[serde(default)]
    wind: WindField,
    #[serde(default)]
    banners: Vec<BannerSpec>,
}

fn default_steps() -> u32 {
    120
}
fn default_dt() -> f32 {
    1.0 / 60.0
}
fn default_wind_audio() -> f32 {
    0.06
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

fn obb_mesh(half: Vec3, rot: Quat) -> Geometry {
    let corners = [
        Vec3::new(-half.x, -half.y, -half.z),
        Vec3::new(half.x, -half.y, -half.z),
        Vec3::new(half.x, half.y, -half.z),
        Vec3::new(-half.x, half.y, -half.z),
        Vec3::new(-half.x, -half.y, half.z),
        Vec3::new(half.x, -half.y, half.z),
        Vec3::new(half.x, half.y, half.z),
        Vec3::new(-half.x, half.y, half.z),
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
        let wn = (rot * *ln).normalize_or(Vec3::Y);
        for &ci in quad {
            pos.push(rot * corners[ci]);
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

pub(crate) fn run_cli(args: &[String]) -> Result<String, String> {
    let mut cfg_p = None;
    let mut out_p = None;
    let mut ev_p = None;
    let mut aud_p = None;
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
            "--events" if i + 1 < args.len() => {
                ev_p = Some(&args[i + 1]);
                i += 2;
            }
            "--audio" if i + 1 < args.len() => {
                aud_p = Some(&args[i + 1]);
                i += 2;
            }
            "--steps" if i + 1 < args.len() => {
                steps_ov = Some(args[i + 1].parse().map_err(|_| "invalid --steps")?);
                i += 2;
            }
            other => return Err(format!("unexpected flag {other}")),
        }
    }
    let cfg_path = Path::new(cfg_p.ok_or("missing --config")?);
    let out_path = Path::new(out_p.ok_or("missing --out")?);
    let raw = fs::read_to_string(cfg_path).map_err(|e| format!("read config: {e}"))?;
    let cfg: GameConfig = serde_json::from_str(&raw).map_err(|e| format!("parse config: {e}"))?;

    let mut game = cfg.world;
    let mut banners: Vec<(BannerSpec, ClothGrid)> = cfg
        .banners
        .into_iter()
        .map(|b| {
            let g = ClothGrid::banner(&b.id, b.top_left, b.cols, b.rows, b.width, b.height);
            (b, g)
        })
        .collect();
    let steps = steps_ov.unwrap_or(cfg.steps);
    let dt = cfg.dt.clamp(1e-4, 0.05);

    for step in 0..steps {
        let mut inp = InputFrame::default();
        for s in &cfg.inputs {
            if step >= s.from_step && step < s.to_step {
                inp = s.input;
            }
        }
        game.fixed_step(dt, inp);
        let p_col = [SphereCollider {
            center: game.player.center(),
            radius: game.player.radius + 0.06,
        }];
        let t = step as f32 * dt;
        for (_, b) in &mut banners {
            b.step(dt, t, game.physics.gravity, &cfg.wind, &p_col);
        }
    }

    // Build renderable scene directly from live runtime state
    let mut scene = Scene::empty();
    let (cam_eye, cam_tgt) = game.player.camera_eye_target();
    scene.camera = cfg.camera_override.unwrap_or(Camera {
        eye: cam_eye,
        target: cam_tgt,
        fov_y_deg: 46.0,
    });
    scene.light = cfg.light.unwrap_or(Light {
        direction: Vec3::new(-0.62, 0.58, 0.52).normalize(),
        color: Vec3::new(1.0, 0.90, 0.76),
        intensity: 2.9,
    });

    // Ground courtyard slab
    scene.objects.push(make_obj(
        "rt_ground".into(),
        Vec3::new(0.0, game.physics.ground_y - 0.05, 0.0),
        Geometry::Box {
            size: Vec3::new(16.0, 0.1, 16.0),
        },
        Material {
            base_color: Vec3::new(0.24, 0.25, 0.27),
            roughness: 0.78,
            metallic: 0.0,
        },
    ));

    // Player capsule avatar (torso cylinder + head sphere)
    let pp = game.player.position;
    scene.objects.push(make_obj(
        "player_body".into(),
        pp + Vec3::new(0.0, game.player.height * 0.42, 0.0),
        Geometry::Cylinder {
            radius: game.player.radius * 0.85,
            height: game.player.height * 0.72,
            segments: 20,
        },
        Material {
            base_color: Vec3::new(0.22, 0.52, 0.84),
            roughness: 0.48,
            metallic: 0.12,
        },
    ));
    scene.objects.push(make_obj(
        "player_head".into(),
        pp + Vec3::new(0.0, game.player.height * 0.88, 0.0),
        Geometry::Sphere {
            radius: game.player.radius * 0.62,
            segments: 20,
        },
        Material {
            base_color: Vec3::new(0.88, 0.72, 0.58),
            roughness: 0.56,
            metallic: 0.0,
        },
    ));

    // ECS entities (walls, crates, golden pickup orbs, patrolling NPC, glowing trigger rings)
    for e in &game.entities {
        if !e.active {
            continue;
        }
        let pos = e.transform.pos();
        let rot = e.transform.quat();
        if e.trigger.is_some() {
            // Subtle thin ground ring marking trigger volume
            if let Some(rozz_runtime::TriggerShape::Sphere { radius }) = e.trigger {
                scene.objects.push(make_obj(
                    e.id.clone(),
                    Vec3::new(pos.x, game.physics.ground_y + 0.015, pos.z),
                    Geometry::Cylinder {
                        radius,
                        height: 0.025,
                        segments: 28,
                    },
                    Material {
                        base_color: e.color,
                        roughness: 0.35,
                        metallic: 0.45,
                    },
                ));
            }
            continue;
        }
        if let Some(he) = e.box_half_extents {
            scene.objects.push(make_obj(
                e.id.clone(),
                pos,
                obb_mesh(he, rot),
                Material {
                    base_color: e.color,
                    roughness: 0.68,
                    metallic: 0.05,
                },
            ));
        } else if let Some(r) = e.sphere_radius {
            let is_pickup = e.pickup_score.is_some();
            scene.objects.push(make_obj(
                e.id.clone(),
                pos,
                Geometry::Sphere {
                    radius: r,
                    segments: 24,
                },
                Material {
                    base_color: e.color,
                    roughness: if is_pickup { 0.14 } else { 0.42 },
                    metallic: if is_pickup { 0.92 } else { 0.10 },
                },
            ));
        }
    }

    // Dynamic physics bodies not already linked to an ECS entity
    let linked: std::collections::BTreeSet<usize> =
        game.entities.iter().filter_map(|e| e.body_index).collect();
    for (bi, b) in game.physics.bodies.iter().enumerate() {
        if linked.contains(&bi) {
            continue;
        }
        let geom = match b.shape {
            BodyShape::Sphere { radius } => Geometry::Sphere {
                radius,
                segments: 20,
            },
            BodyShape::Box { half_extents } => obb_mesh(half_extents, b.rotation),
            BodyShape::Capsule {
                radius,
                half_height,
            } => Geometry::Cylinder {
                radius,
                height: half_height * 2.0,
                segments: 20,
            },
        };
        scene.objects.push(make_obj(
            b.id.clone(),
            b.position,
            geom,
            Material {
                base_color: Vec3::new(0.76, 0.50, 0.28),
                roughness: 0.55,
                metallic: 0.15,
            },
        ));
    }

    // Stitched double-sided cloth banners
    for (bcfg, banner) in &banners {
        let (pos, nrm, idx, uv) = banner.to_mesh_arrays();
        let n_v = pos.len() as u32;
        let mut positions = pos.clone();
        let mut normals = nrm.clone();
        let mut indices = idx.clone();
        let mut uvs: Vec<Vec2> = uv.iter().map(|u| Vec2::new(u[0], u[1])).collect();
        for k in 0..pos.len() {
            positions.push(pos[k] - nrm[k] * 0.005);
            normals.push(-nrm[k]);
            uvs.push(uvs[k]);
        }
        for tri in idx.as_chunks::<3>().0 {
            indices.extend_from_slice(&[tri[0] + n_v, tri[2] + n_v, tri[1] + n_v]);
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

    let scene_json = serde_json::to_string(&scene).map_err(|e| format!("serialize scene: {e}"))?;
    fs::write(out_path, scene_json).map_err(|e| format!("write scene: {e}"))?;

    if let Some(ep) = ev_p {
        let ev_json = serde_json::to_string_pretty(&json!({
            "time_s": game.time_s,
            "score": game.score,
            "flags": game.flags,
            "player_pos": game.player.position,
            "events": game.event_log,
            "sfx_count": game.sfx_log.len(),
        }))
        .map_err(|e| format!("serialize events: {e}"))?;
        fs::write(ep, ev_json).map_err(|e| format!("write events: {e}"))?;
    }

    let mut audio_bytes = 0usize;
    if let Some(ap) = aud_p {
        audio_bytes = write_wav(
            Path::new(ap),
            &game.sfx_log,
            game.time_s + 0.65,
            cfg.ambient_wind_gain,
        )
        .map_err(|e| format!("write wav: {e}"))?;
    }

    // Also run a forward raycast check from player eye for HUD / debug
    let ray_hit = game
        .raycast(game.player.eye_position(), game.player.forward(), 20.0)
        .map(|h| json!({"id": h.id, "dist": h.distance}));

    Ok(json!({
        "ok": true,
        "steps": steps,
        "sim_time_s": game.time_s,
        "score": game.score,
        "flags": game.flags,
        "player_pos": game.player.position,
        "events": game.event_log.len(),
        "sfx_events": game.sfx_log.len(),
        "audio_wav_bytes": audio_bytes,
        "forward_raycast": ray_hit,
        "out": out_path.display().to_string(),
    })
    .to_string())
}
