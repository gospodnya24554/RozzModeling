//! A single native procedural Creature sample as ordinary static GLB.
use crate::{
    creature::{self, Motion},
    error, geometry, glb, output, read_bytes,
    rig::Clip,
    scene::{Generated, Scene, SceneError, MAX_SCENE_BYTES},
    Options, Result,
};
use serde_json::json;
use std::{
    collections::BTreeSet,
    fs::{self, File},
    io::{self, Read},
    path::Path,
};

pub(crate) fn check_flags(opts: &Options<'_>, seen: &BTreeSet<&str>) -> Result<()> {
    let required = ["--scene", "--actor", "--clip", "--time", "--out"];
    if seen.len() != required.len() || required.into_iter().any(|flag| !seen.contains(flag)) {
        return Err(error(
            "usage",
            "--clip",
            "static creature pose export needs only --scene FILE --actor ID --clip idle|walk --time T --out NEW.glb",
        ));
    }
    if !opts
        .destination()?
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("glb"))
    {
        return Err(error(
            "output_format",
            "--out",
            "a static creature pose export requires an explicit .glb suffix",
        ));
    }
    Ok(())
}

pub(crate) fn run(opts: &Options<'_>, clip: Clip) -> Result<String> {
    let (Some(source), Some(actor)) = (opts.scene, opts.actor) else {
        return Err(error(
            "usage",
            "--clip",
            "a static creature pose needs a saved scene and exact actor ID",
        ));
    };
    run_with(
        source,
        actor,
        clip,
        opts.pose_time,
        opts.destination()?,
        || Ok(()),
    )
}

fn source_matches(path: &Path, original: &[u8]) -> io::Result<bool> {
    let meta = fs::symlink_metadata(path)?;
    if !meta.is_file() || meta.len() != original.len() as u64 {
        return Ok(false);
    }
    let mut input = File::open(path)?;
    let mut scratch = [0; 8192];
    for expected in original.chunks(scratch.len()) {
        let current = &mut scratch[..expected.len()];
        input.read_exact(current)?;
        if current != expected {
            return Ok(false);
        }
    }
    Ok(input.read(&mut scratch[..1])? == 0)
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

fn run_with(
    source: &Path,
    actor_id: &str,
    clip: Clip,
    seconds: f32,
    destination: &Path,
    before_publish: impl FnOnce() -> Result<()>,
) -> Result<String> {
    let motion = Motion::from_clip(clip).ok_or_else(|| {
        error(
            "creature_clip",
            "--clip",
            "static creature pose uses Idle or Walk",
        )
    })?;
    match fs::symlink_metadata(destination) {
        Ok(_) => return Err(output_conflict()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(error("output_io", "--out", e)),
    }
    if !fs::symlink_metadata(source)
        .map_err(|why| error("input_io", "--scene", why))?
        .is_file()
    {
        return Err(error(
            "input_file_type",
            "--scene",
            "expected a regular saved native scene",
        ));
    }
    let original = read_bytes(source, MAX_SCENE_BYTES)?;
    let text =
        std::str::from_utf8(&original).map_err(|why| error("input_encoding", "--scene", why))?;
    let scene = Scene::parse(text.strip_prefix('\u{feff}').unwrap_or(text))?;
    scene.require_no_stock_top()?;
    scene.require_no_authored_rig_pose()?;
    let actor = creature::selected(&scene, Some(actor_id))?.ok_or_else(|| {
        error(
            "not_creature",
            "--actor",
            "expected an exact direct procedural creature ID",
        )
    })?;
    // The existing CPU pose/skin validates clip time and the emitted pose.
    // The shared writer gets one mesh with world position already applied.
    let world = Generated {
        meshes: vec![creature::pose(actor, motion, seconds)?],
        camera: scene.camera,
        light: scene.light,
    };
    output::write_new_atomic(
        destination,
        |file| Ok(glb::write_glb(&world, file)?),
        || {
            before_publish()?;
            if !source_matches(source, &original).unwrap_or(false) {
                return Err(error(
                    "input_changed",
                    "--scene",
                    "source bytes changed before publication",
                )
                .into());
            }
            Ok(())
        },
    )
    .map_err(publish_error)?;
    let bytes = fs::metadata(destination)
        .map_err(|why| error("output_io", "--out", why))?
        .len();
    Ok(json!({
        "ok": true, "command": "export", "scope": "procedural_creature_pose_asset_v1",
        "format": "glb", "actor": actor_id, "clip": clip.name(), "seconds": seconds,
        "geometry": geometry(&world), "rig": false, "animation": false,
        "other_scene_objects": false, "out": destination, "output_bytes": bytes,
    })
    .to_string())
}

#[cfg(test)]
#[path = "creature_pose_asset_tests.rs"]
mod tests;
