//! CLI bridge for `rozzmodeling remesh`: applies `rozz_modeling::remesh_smooth`
//! (optional Loop subdivision + volume-preserving Taubin fairing + smooth
//! normals) to one named object in a scene JSON and writes a new project file.
use crate::scene::{Geometry, Scene, SceneError};
use glam::Vec3;
use std::{fs::OpenOptions, io::Write, path::Path};

fn err(code: &'static str, path: &str, message: impl ToString) -> SceneError {
    SceneError {
        code,
        path: path.to_owned(),
        message: message.to_string(),
    }
}

pub fn run_cli(args: &[String]) -> Option<Result<String, SceneError>> {
    if args.first()?.as_str() != "remesh" {
        return None;
    }
    let mut scene_path: Option<&str> = None;
    let mut object_id: Option<&str> = None;
    let mut out_path: Option<&str> = None;
    let mut smooth: u32 = 2;
    let mut subdiv: u32 = 0;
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
            "--out" if i + 1 < args.len() => {
                out_path = Some(&args[i + 1]);
                i += 2;
            }
            "--smooth" if i + 1 < args.len() => {
                match args[i + 1].parse::<u32>() {
                    Ok(v) if v <= 16 => smooth = v,
                    _ => {
                        return Some(Err(err(
                            "usage",
                            "--smooth",
                            "expected an integer in 0..=16",
                        )));
                    }
                }
                i += 2;
            }
            "--subdiv" if i + 1 < args.len() => {
                match args[i + 1].parse::<u32>() {
                    Ok(v) if v <= 2 => subdiv = v,
                    _ => {
                        return Some(Err(err(
                            "usage",
                            "--subdiv",
                            "expected an integer in 0..=2",
                        )));
                    }
                }
                i += 2;
            }
            other => {
                return Some(Err(err(
                    "usage",
                    other,
                    "expected --scene FILE --object ID [--smooth 0..=16] [--subdiv 0..=2] --out NEW_FILE",
                )));
            }
        }
    }
    let (Some(scene_path), Some(object_id), Some(out_path)) = (scene_path, object_id, out_path)
    else {
        return Some(Err(err(
            "usage",
            "remesh",
            "--scene, --object, and --out are required",
        )));
    };
    Some(execute(
        Path::new(scene_path),
        object_id,
        smooth,
        subdiv,
        Path::new(out_path),
    ))
}

fn execute(
    scene_path: &Path,
    object_id: &str,
    smooth: u32,
    subdiv: u32,
    out_path: &Path,
) -> Result<String, SceneError> {
    let text = std::fs::read_to_string(scene_path)
        .map_err(|e| err("input_io", scene_path.display().to_string().as_str(), e))?;
    let mut scene = Scene::parse(&text)?;
    let generated = scene.generate()?;
    let idx = scene
        .objects
        .iter()
        .position(|o| o.id == object_id)
        .ok_or_else(|| {
            err(
                "unknown_object",
                "object",
                format!("no object {object_id:?}"),
            )
        })?;
    let mesh = generated
        .meshes
        .get(idx)
        .ok_or_else(|| err("invalid_mesh", "object", "selected object has no mesh"))?;
    let offset = scene.objects[idx].position;
    let positions: Vec<Vec3> = mesh.vertices.iter().map(|v| v.position - offset).collect();
    let refined = rozz_modeling::remesh_smooth(&positions, &mesh.indices, subdiv, smooth)
        .map_err(|e| err(e.code, e.path, e.message))?;
    let tris = refined.indices.len() / 3;
    let verts = refined.positions.len();
    scene.objects[idx].geometry = Geometry::MeshCompact {
        positions: refined.positions,
        indices: refined.indices,
        normals: refined.normals,
        uv: Vec::new(),
    };
    let encoded = serde_json::to_string(&scene).map_err(|e| err("encoding", "scene", e))?;
    let mut file = OpenOptions::new()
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
    file.write_all(encoded.as_bytes())
        .map_err(|e| err("output_io", out_path.display().to_string().as_str(), e))?;
    Ok(serde_json::json!({
        "ok": true,
        "command": "remesh",
        "object": object_id,
        "subdiv": subdiv,
        "smooth": smooth,
        "vertices": verts,
        "triangles": tris,
        "out": out_path.display().to_string(),
        "output_bytes": encoded.len(),
    })
    .to_string())
}
