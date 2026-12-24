//! CLI bridge for `rozzmodeling add-joint`: places a universal weighted custom
//! joint at any local 3D point on a direct human object (auto-resolving the
//! closest canonical triangle, barycentric coordinates, and dominant parent
//! bone) and saves the validated updated scene JSON.
use crate::{
    rig::CustomSkin,
    scene::{Scene, SceneError},
};
use glam::Vec3;
use serde_json::{json, Value};
use std::{fs::OpenOptions, io::Write, path::Path};

fn err(code: &'static str, path: &str, message: impl ToString) -> SceneError {
    SceneError {
        code,
        path: path.to_owned(),
        message: message.to_string(),
    }
}

fn parse_point(raw: &str) -> Result<Vec3, SceneError> {
    let parts: Vec<&str> = raw.split(',').collect();
    if parts.len() != 3 {
        return Err(err("usage", "--point", "expected X,Y,Z in local meters"));
    }
    let vals: Result<Vec<f32>, _> = parts.iter().map(|s| s.trim().parse::<f32>()).collect();
    let vals = vals.map_err(|_| err("usage", "--point", "coordinates must be finite numbers"))?;
    let v = Vec3::new(vals[0], vals[1], vals[2]);
    if !v.is_finite() {
        return Err(err("usage", "--point", "coordinates must be finite"));
    }
    Ok(v)
}

pub fn run_cli(args: &[String]) -> Option<Result<String, SceneError>> {
    if args.first()?.as_str() != "add-joint" {
        return None;
    }
    let mut scene_path: Option<&str> = None;
    let mut object_id: Option<&str> = None;
    let mut joint_id: Option<&str> = None;
    let mut point_raw: Option<&str> = None;
    let mut parent: Option<&str> = None;
    let mut axis = "x";
    let mut radius: f64 = 0.022;
    let mut angle: f32 = 0.0;
    let mut out_path: Option<&str> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--scene" if i + 1 < args.len() => {
                scene_path = Some(&args[i + 1]);
                i += 2;
            }
            "--object" if i + 1 < args.len() => {
                object_id = Some(&args[i + 1]);
                i += 2;
            }
            "--id" if i + 1 < args.len() => {
                joint_id = Some(&args[i + 1]);
                i += 2;
            }
            "--point" if i + 1 < args.len() => {
                point_raw = Some(&args[i + 1]);
                i += 2;
            }
            "--parent" if i + 1 < args.len() => {
                if args[i + 1] != "auto" {
                    parent = Some(&args[i + 1]);
                }
                i += 2;
            }
            "--axis" if i + 1 < args.len() => {
                match args[i + 1].to_ascii_lowercase().as_str() {
                    "x" => axis = "x",
                    "y" => axis = "y",
                    "z" => axis = "z",
                    _ => return Some(Err(err("usage", "--axis", "expected x, y, or z"))),
                }
                i += 2;
            }
            "--radius" if i + 1 < args.len() => match args[i + 1].parse::<f64>() {
                Ok(v) if (0.008..=0.080).contains(&v) => {
                    radius = v;
                    i += 2;
                }
                _ => {
                    return Some(Err(err(
                        "usage",
                        "--radius",
                        "expected finite meters in 0.008..=0.080",
                    )));
                }
            },
            "--angle" if i + 1 < args.len() => match args[i + 1].parse::<f32>() {
                Ok(v) if (-45.0..=45.0).contains(&v) => {
                    angle = v;
                    i += 2;
                }
                _ => {
                    return Some(Err(err(
                        "usage",
                        "--angle",
                        "expected finite degrees in -45..=45",
                    )));
                }
            },
            "--out" if i + 1 < args.len() => {
                out_path = Some(&args[i + 1]);
                i += 2;
            }
            other => {
                return Some(Err(err(
                    "usage",
                    other,
                    "expected --scene FILE --object ID --id JOINT --point X,Y,Z [--parent auto|BONE] [--radius M] [--axis x|y|z] [--angle DEG] --out NEW.json",
                )));
            }
        }
    }
    let (Some(scene_path), Some(object_id), Some(joint_id), Some(point_raw), Some(out_path)) =
        (scene_path, object_id, joint_id, point_raw, out_path)
    else {
        return Some(Err(err(
            "usage",
            "add-joint",
            "--scene, --object, --id, --point, and --out are required",
        )));
    };
    let point = match parse_point(point_raw) {
        Ok(p) => p,
        Err(e) => return Some(Err(e)),
    };
    Some(execute(
        Path::new(scene_path),
        object_id,
        joint_id,
        point,
        parent,
        axis,
        radius,
        angle,
        Path::new(out_path),
    ))
}

#[allow(clippy::too_many_arguments)]
fn execute(
    scene_path: &Path,
    object_id: &str,
    joint_id: &str,
    point: Vec3,
    parent_override: Option<&str>,
    axis: &str,
    radius: f64,
    angle: f32,
    out_path: &Path,
) -> Result<String, SceneError> {
    let raw = std::fs::read_to_string(scene_path)
        .map_err(|e| err("input_io", scene_path.display().to_string().as_str(), e))?;
    let scene = Scene::parse(&raw)?;
    let actor = scene
        .objects
        .iter()
        .find(|o| o.id == object_id)
        .ok_or_else(|| err("not_found", object_id, "object not found"))?;
    let (tri_idx, bary, parent_name, anchor) =
        CustomSkin::find_anchor(actor, point, parent_override)?;

    let mut doc: Value = serde_json::from_str(&raw).map_err(|e| err("invalid_json", "scene", e))?;
    let objects = doc
        .get_mut("objects")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| err("invalid_json", "objects", "expected objects array"))?;
    let target = objects
        .iter_mut()
        .find(|o| o.get("id").and_then(Value::as_str) == Some(object_id))
        .ok_or_else(|| err("not_found", object_id, "object not found"))?;
    let geom = target
        .get_mut("geometry")
        .and_then(Value::as_object_mut)
        .ok_or_else(|| err("invalid_json", "geometry", "expected geometry object"))?;
    geom.insert(
        "custom_joint".into(),
        json!({
            "id": joint_id,
            "profile": "universal_leaf_v1",
            "parent": parent_name,
            "triangle_index": tri_idx,
            "barycentric": bary,
            "radius_m": radius,
            "axis": axis,
            "angle_deg": angle
        }),
    );
    let encoded = serde_json::to_string_pretty(&doc)
        .map_err(|e| err("encoding", out_path.display().to_string().as_str(), e))?;
    let updated = Scene::parse(&encoded)?;
    let updated_actor = updated
        .objects
        .iter()
        .find(|o| o.id == object_id)
        .ok_or_else(|| err("not_found", object_id, "object not found"))?;
    let skin = CustomSkin::new(updated_actor)?;
    let report = skin.report();

    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(out_path)
        .map_err(|e| {
            err(
                "output_conflict",
                out_path.display().to_string().as_str(),
                e,
            )
        })?;
    f.write_all(encoded.as_bytes())
        .map_err(|e| err("output_io", out_path.display().to_string().as_str(), e))?;
    Ok(json!({
        "ok": true,
        "command": "add-joint",
        "out": out_path.display().to_string(),
        "object": object_id,
        "joint_id": joint_id,
        "profile": "universal_leaf_v1",
        "parent": parent_name,
        "parent_index": skin.parent_index(),
        "triangle_index": tri_idx,
        "barycentric": bary,
        "anchor_m": [anchor.x, anchor.y, anchor.z],
        "radius_m": radius,
        "axis": axis,
        "angle_deg": angle,
        "weighted_vertices": report.weighted_vertices
    })
    .to_string())
}
