//! Bounded planar UV0 projection for one direct native mesh.
use crate::{
    error, output, read_bytes,
    scene::{Geometry, Scene, SceneError, MAX_SCENE_BYTES},
    Result,
};
use rozz_modeling::Projection;
use serde_json::json;
use std::{
    fs::{self, File},
    io::{self, BufWriter, Read, Write},
    path::Path,
};

#[path = "auto_uv0.rs"]
mod auto;
pub(crate) fn unwrap_object(o: &mut crate::scene::Object) -> Result<()> {
    auto::apply(o).map(|_| ())
}
const AUTO: &str = "auto-uv0";
const COMMAND: &str = "project-planar-uv0";
struct Args<'a> {
    source: &'a Path,
    object: &'a str,
    out: &'a Path,
}

impl<'a> Args<'a> {
    fn parse(args: &'a [String], command: &str) -> Result<Self> {
        if args.len() != 6 {
            return Err(error(
                "usage",
                command,
                "expected --scene FILE.json --object ID --out NEW.scene.json",
            ));
        }
        let (mut source, mut object, mut out) = (None, None, None);
        for [key, value] in args.as_chunks::<2>().0 {
            let slot = match key.as_str() {
                "--scene" => &mut source,
                "--object" => &mut object,
                "--out" => &mut out,
                _ => return Err(error("usage", command, "unexpected option")),
            };
            if value.is_empty() || slot.replace(value.as_str()).is_some() {
                return Err(error("usage", key, "expected exactly one nonempty value"));
            }
        }
        let source = Path::new(source.ok_or_else(|| error("usage", "--scene", "missing scene"))?);
        let object = object.ok_or_else(|| error("usage", "--object", "missing object ID"))?;
        let out = Path::new(out.ok_or_else(|| error("usage", "--out", "missing destination"))?);
        if !out
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
        {
            return Err(error("usage", "--out", "expected a new JSON filename"));
        }
        Ok(Self {
            source,
            object,
            out,
        })
    }
}

fn source_matches(path: &Path, original: &[u8]) -> io::Result<bool> {
    let metadata = fs::symlink_metadata(path)?;
    if !metadata.is_file() || metadata.len() != original.len() as u64 {
        return Ok(false);
    }
    let mut file = File::open(path)?;
    let mut scratch = [0; 8192];
    for expected in original.chunks(scratch.len()) {
        let current = &mut scratch[..expected.len()];
        file.read_exact(current)?;
        if current != expected {
            return Ok(false);
        }
    }
    Ok(file.read(&mut scratch[..1])? == 0)
}

fn output_conflict() -> SceneError {
    error("output_conflict", "--out", "destination already exists")
}

fn publish_error(why: Box<dyn std::error::Error>) -> SceneError {
    match why.downcast::<SceneError>() {
        Ok(source) => *source,
        Err(other)
            if other
                .downcast_ref::<io::Error>()
                .is_some_and(|e| e.kind() == io::ErrorKind::AlreadyExists) =>
        {
            output_conflict()
        }
        Err(other) => error("output_io", "--out", other),
    }
}

pub(crate) fn run(args: &[String]) -> Result<String> {
    run_mode(args, COMMAND, || Ok(()))
}
pub(crate) fn run_auto(args: &[String]) -> Result<String> {
    run_mode(args, AUTO, || Ok(()))
}
#[cfg(test)]
fn run_with(args: &[String], before_publish: impl FnOnce() -> Result<()>) -> Result<String> {
    run_mode(args, COMMAND, before_publish)
}
fn run_mode(
    args: &[String],
    command: &str,
    before_publish: impl FnOnce() -> Result<()>,
) -> Result<String> {
    let Args {
        source,
        object,
        out,
    } = Args::parse(args, command)?;
    match fs::symlink_metadata(out) {
        Ok(_) => return Err(output_conflict()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(error("output_io", "--out", e)),
    }
    if !fs::symlink_metadata(source)
        .map_err(|e| error("input_io", "--scene", e))?
        .is_file()
    {
        return Err(error(
            "input_file_type",
            "--scene",
            "expected a regular native scene file",
        ));
    }
    let source_bytes = read_bytes(source, MAX_SCENE_BYTES)?;
    let text =
        std::str::from_utf8(&source_bytes).map_err(|e| error("input_encoding", "--scene", e))?;
    let mut scene = Scene::parse(text.strip_prefix('\u{feff}').unwrap_or(text))?;
    let target = scene
        .objects
        .iter_mut()
        .find(|o| o.id == object)
        .ok_or_else(|| {
            error(
                "unknown_object",
                "--object",
                "expected an exact scene object ID",
            )
        })?;
    let mut report = if command == AUTO {
        auto::apply(target)?
    } else {
        if target.double_sided
            || target.base_color_texture.is_some()
            || target.normal_texture.is_some()
            || target.metallic_roughness_texture.is_some()
        {
            return Err(error(
                "unsupported_planar_uv0",
                "--object",
                "expected one unpainted one-sided scalar indexed mesh",
            ));
        }
        let Geometry::Mesh {
            positions,
            indices,
            uv,
            ..
        } = &mut target.geometry
        else {
            return Err(error(
                "unsupported_planar_uv0",
                "--object",
                "expected direct geometry.kind=mesh",
            ));
        };
        if !uv.is_empty() {
            return Err(error(
                "planar_uv_exists",
                "--object",
                "authored UV0 will not be overwritten",
            ));
        }
        let Projection {
            uv: projected,
            axis,
            reflected_v,
        } = rozz_modeling::project(positions, indices)
            .map_err(|why| error(why.code, why.path, why.message))?;
        let vertices = positions.len();
        let triangles = indices.len() / 3;
        *uv = projected;
        json!({"scope":"planar-uv0-v1","axis":axis,"reflected_v":reflected_v,"vertices":vertices,"triangles":triangles})
    };
    scene.validate()?;
    let output_bytes = scene.compact_save_size()?;

    output::write_new_atomic(
        out,
        |file| {
            let mut writer = BufWriter::new(file);
            serde_json::to_writer(&mut writer, &scene)?;
            writer.flush()?;
            Ok(())
        },
        || {
            before_publish()?;
            if !source_matches(source, &source_bytes).unwrap_or(false) {
                return Err(error(
                    "input_changed",
                    "--scene",
                    "source changed before publication",
                )
                .into());
            }
            Ok(())
        },
    )
    .map_err(publish_error)?;

    for (key, value) in [
        ("ok", json!(true)),
        ("command", json!(command)),
        ("object", json!(object)),
        ("out", json!(out)),
        ("output_bytes", json!(output_bytes)),
    ] {
        report[key] = value;
    }
    Ok(report.to_string())
}

#[cfg(test)]
#[path = "planar_uv0_tests.rs"]
mod tests;
