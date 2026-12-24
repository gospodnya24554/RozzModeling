//! Non-destructive collaborative chunk-edit overlay log for `RZWORLD1` (§9).
//! Allows multiple edits across visible terrain chunks with deterministic
//! replay, conflict-safe revision numbers, and atomic undo without rewriting
//! the whole `.rzworld` backing store.
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct ChunkDelta {
    pub(crate) cx: i32,
    pub(crate) cz: i32,
    pub(crate) height_offset: f32,
    pub(crate) material_tag: Option<String>,
    pub(crate) author: String,
    pub(crate) revision: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct ChunkEditLog {
    next_rev: u64,
    deltas: Vec<ChunkDelta>,
}

impl ChunkEditLog {
    pub(crate) fn push(
        &mut self,
        cx: i32,
        cz: i32,
        height_offset: f32,
        material_tag: Option<String>,
        author: impl Into<String>,
    ) -> Result<u64, &'static str> {
        if !height_offset.is_finite() || height_offset.abs() > 256.0 {
            return Err("height_offset must be finite within -256..=256 m");
        }
        self.next_rev = self.next_rev.saturating_add(1);
        let rev = self.next_rev;
        self.deltas.push(ChunkDelta {
            cx,
            cz,
            height_offset,
            material_tag,
            author: author.into(),
            revision: rev,
        });
        Ok(rev)
    }

    pub(crate) fn undo(&mut self) -> Option<ChunkDelta> {
        self.deltas.pop()
    }

    pub(crate) fn revision(&self) -> u64 {
        self.next_rev
    }

    /// Deterministically fold all deltas into a per-chunk `(height_offset, material_tag)` map.
    pub(crate) fn resolved(&self) -> BTreeMap<(i32, i32), (f32, Option<&str>)> {
        let mut out: BTreeMap<(i32, i32), (f32, Option<&str>)> = BTreeMap::new();
        for d in &self.deltas {
            let entry = out.entry((d.cx, d.cz)).or_insert((0.0, None));
            entry.0 += d.height_offset;
            if let Some(tag) = d.material_tag.as_deref() {
                entry.1 = Some(tag);
            }
        }
        out
    }

    /// Replay resolved deltas onto matching `land_{cx}_{cz}` chunks in a streamed scene.
    pub(crate) fn apply_to_scene(&self, scene: &mut crate::scene::Scene) -> usize {
        let resolved = self.resolved();
        if resolved.is_empty() {
            return 0;
        }
        let mut applied = 0usize;
        for obj in &mut scene.objects {
            let Some(rest) = obj.id.strip_prefix("land_") else {
                continue;
            };
            let Some((xs, zs)) = rest.split_once('_') else {
                continue;
            };
            let (Ok(cx), Ok(cz)) = (xs.parse::<i32>(), zs.parse::<i32>()) else {
                continue;
            };
            let Some(&(height_offset, material_tag)) = resolved.get(&(cx, cz)) else {
                continue;
            };
            if let crate::scene::Geometry::MeshCompact { positions, .. } = &mut obj.geometry {
                for pos in positions.iter_mut() {
                    pos.y += height_offset;
                }
            }
            if let Some(tag) = material_tag {
                if let Some((rgb, roughness, metallic)) = rozz_script_presets::named_material(tag) {
                    obj.material.base_color = glam::Vec3::from_array(rgb);
                    obj.material.roughness = roughness;
                    obj.material.metallic = metallic;
                }
            }
            applied += 1;
        }
        applied
    }
}

pub(crate) fn run_cli(args: &[String]) -> Option<Result<String, crate::scene::SceneError>> {
    if args.first()?.as_str() != "chunk-edit" {
        return None;
    }
    let err = |code: &'static str, path: &str, msg: String| crate::scene::SceneError {
        code,
        path: path.to_owned(),
        message: msg,
    };
    let mut log_path: Option<&str> = None;
    let mut cx: Option<i32> = None;
    let mut cz: Option<i32> = None;
    let mut height: Option<f32> = None;
    let mut material: Option<String> = None;
    let mut author = "user";
    let mut undo = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--log" if i + 1 < args.len() => {
                log_path = Some(&args[i + 1]);
                i += 2;
            }
            "--cx" if i + 1 < args.len() => {
                cx = args[i + 1].parse().ok();
                i += 2;
            }
            "--cz" if i + 1 < args.len() => {
                cz = args[i + 1].parse().ok();
                i += 2;
            }
            "--height" if i + 1 < args.len() => {
                height = args[i + 1].parse().ok();
                i += 2;
            }
            "--material" if i + 1 < args.len() => {
                material = Some(args[i + 1].clone());
                i += 2;
            }
            "--author" if i + 1 < args.len() => {
                author = &args[i + 1];
                i += 2;
            }
            "--undo" => {
                undo = true;
                i += 1;
            }
            other => {
                return Some(Err(err(
                    "usage",
                    other,
                    "expected --log FILE [--cx X --cz Z --height H] [--material TAG] [--undo]"
                        .into(),
                )));
            }
        }
    }
    let Some(log_path) = log_path else {
        return Some(Err(err(
            "usage",
            "chunk-edit",
            "--log FILE is required".into(),
        )));
    };
    let p = std::path::Path::new(log_path);
    let mut log: ChunkEditLog = if p.exists() {
        match std::fs::read_to_string(p)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
        {
            Some(l) => l,
            None => {
                return Some(Err(err(
                    "invalid_json",
                    log_path,
                    "corrupt chunk edit log".into(),
                )));
            }
        }
    } else {
        ChunkEditLog::default()
    };
    if undo {
        log.undo();
    } else if let (Some(cx), Some(cz), Some(h)) = (cx, cz, height) {
        if let Err(msg) = log.push(cx, cz, h, material, author) {
            return Some(Err(err("invalid_chunk_edit", "height", msg.into())));
        }
    }
    let encoded = match serde_json::to_string_pretty(&log) {
        Ok(s) => s,
        Err(e) => return Some(Err(err("encoding", log_path, e.to_string()))),
    };
    if let Err(e) = std::fs::write(p, encoded) {
        return Some(Err(err("output_io", log_path, e.to_string())));
    }
    let resolved: Vec<_> = log
        .resolved()
        .into_iter()
        .map(|((x, z), (h, m))| serde_json::json!({"cx": x, "cz": z, "height": h, "material": m}))
        .collect();
    Some(Ok(serde_json::json!({
        "ok": true,
        "command": "chunk-edit",
        "log": log_path,
        "revision": log.next_rev,
        "deltas": log.deltas.len(),
        "chunks": resolved
    })
    .to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_edits_merge_deterministically_and_undo_cleanly() {
        let mut log = ChunkEditLog::default();
        let r1 = log.push(2, 3, 1.5, Some("rock".into()), "ai").unwrap();
        let r2 = log.push(2, 3, -0.5, Some("snow".into()), "user").unwrap();
        let r3 = log.push(4, 1, 2.0, None, "ai").unwrap();
        assert_eq!((r1, r2, r3), (1, 2, 3));
        assert!(log.push(0, 0, f32::NAN, None, "bad").is_err());

        let state = log.resolved();
        assert_eq!(state[&(2, 3)], (1.0, Some("snow")));
        assert_eq!(state[&(4, 1)], (2.0, None));

        log.undo();
        assert!(!log.resolved().contains_key(&(4, 1)));
        let json = serde_json::to_string(&log).unwrap();
        let reopened: ChunkEditLog = serde_json::from_str(&json).unwrap();
        assert_eq!(reopened, log);

        let mut scene = crate::scene::Scene::empty();
        let make_land = |id: &str, y: f32| crate::scene::Object {
            id: id.into(),
            position: glam::Vec3::ZERO,
            material: crate::scene::Material {
                base_color: glam::Vec3::new(0.2, 0.5, 0.2),
                roughness: 0.8,
                metallic: 0.0,
            },
            double_sided: false,
            base_color_texture: None,
            normal_texture: None,
            metallic_roughness_texture: None,
            geometry: crate::scene::Geometry::MeshCompact {
                positions: vec![glam::Vec3::new(0.0, y, 0.0)],
                normals: vec![glam::Vec3::Y],
                indices: vec![],
                uv: vec![],
            },
        };
        scene.objects.push(make_land("land_2_3", 3.0));
        scene.objects.push(make_land("river_2_3", 0.5));
        scene.objects.push(make_land("land_4_1", 1.0));
        assert_eq!(reopened.apply_to_scene(&mut scene), 1);
        if let crate::scene::Geometry::MeshCompact { positions, .. } = &scene.objects[0].geometry {
            assert!((positions[0].y - 4.0).abs() < 1e-5);
        }
        let snow = rozz_script_presets::named_material("snow").unwrap();
        assert_eq!(scene.objects[0].material.base_color.to_array(), snow.0);
        if let crate::scene::Geometry::MeshCompact { positions, .. } = &scene.objects[1].geometry {
            assert!((positions[0].y - 0.5).abs() < 1e-5);
        }
        if let crate::scene::Geometry::MeshCompact { positions, .. } = &scene.objects[2].geometry {
            assert!((positions[0].y - 1.0).abs() < 1e-5);
        }
    }
}
