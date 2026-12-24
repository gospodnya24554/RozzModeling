//! Narrow native GLB export profile, independent of preview and scene schema.
use super::{error, read_json, Options, Result, Scene, MAX_SCENE_BYTES};
use crate::{output, rig, scene::Geometry, stock_garment};
use glam::Vec3;
use serde_json::json;
use std::{collections::BTreeSet, fs};

const FLAG: &str = "--stock-athletic-top";
pub(super) const TEXTURED_FLAG: &str = "--stock-top-textured";

pub(super) fn check_flags(opts: &Options<'_>, seen: &BTreeSet<&str>) -> Result<()> {
    // No implicit selection, default preset, edit batch or extra profile.
    let flag = if opts.stock_top_textured {
        TEXTURED_FLAG
    } else {
        FLAG
    };
    let allowed = ["--scene", "--actor", "--clip", "--fps", flag, "--out"];
    if seen.len() != allowed.len()
        || allowed.into_iter().any(|key| !seen.contains(key))
        || opts.anim_fps != stock_garment::FPS
        || !matches!(opts.clip, Some(rig::Clip::Walk | rig::Clip::Run))
    {
        return Err(error(
            "stock_garment_profile",
            flag,
            "supply explicit --scene, --actor, --clip walk|run, --fps 60 and --out, without any other flags",
        ));
    }
    Ok(())
}

pub(super) fn run(scene: &Scene, opts: &Options<'_>) -> Result<String> {
    with_asset(scene, opts, stock_garment::stock)
}

pub(super) fn run_textured(opts: &Options<'_>) -> Result<String> {
    let scene_path = opts.scene.ok_or_else(|| {
        error(
            "stock_garment_profile",
            TEXTURED_FLAG,
            "a committed --scene is required",
        )
    })?;
    let actor_id = opts.actor.ok_or_else(|| {
        error(
            "stock_garment_profile",
            TEXTURED_FLAG,
            "an exact actor ID is required",
        )
    })?;
    let clip = opts
        .clip
        .filter(|clip| matches!(*clip, rig::Clip::Walk | rig::Clip::Run))
        .ok_or_else(|| {
            error(
                "stock_garment_profile",
                TEXTURED_FLAG,
                "expected Walk or Run",
            )
        })?;
    // This profile reads a single saved project and no paths from its
    // attachment. Scene parsing charges and checks the PNG before export.
    let scene = Scene::parse(&read_json(scene_path, MAX_SCENE_BYTES)?)?;
    let (actor, tint, png, [width, height]) = scene.stock_top_for_textured_export(actor_id)?;
    let top = stock_garment::stock().map_err(|e| error("stock_garment_asset", TEXTURED_FLAG, e))?;
    let animator = rig::Animator::new(actor)?;
    let export_error = |e| error("stock_garment_export", &actor.id, e);
    let payload = stock_garment::TexturedTop::new(top, png, tint).map_err(export_error)?;
    let prepared = animator
        .prepare_stock_textured_top_glb(clip, top, payload)
        .map_err(export_error)?;
    let path = opts.destination()?;
    let mut size = 0;
    output::write_atomic(path, |file| {
        prepared.write(&mut *file)?;
        size = file.metadata()?.len();
        Ok(())
    })
    .map_err(|e| error("output_io", path.display(), e))?;
    Ok(json!({
        "ok":true,"command":"export-animation","scope":"stock_athletic_top_textured_glb",
        "actor":actor.id,"clip":clip.name(),"seconds":clip.duration(),"fps":stock_garment::FPS,
        "keys":clip.key_count(stock_garment::FPS),"joints":animator.joint_count(),
        "rig_owned_bytes":animator.memory_bytes(),
        "garment":{"profile":"stock_athletic_top_v1","vertices":stock_garment::TEXTURED_VERTICES,
            "triangles":stock_garment::TRIANGLES,"alpha_mode":"OPAQUE",
            "texture":{"chart":"stock_athletic_top_uv_v1","width":width,"height":height,
                "embedded_bytes":png.len()}},
        "out":path,"output_bytes":size
    })
    .to_string())
}

fn with_asset(
    scene: &Scene,
    opts: &Options<'_>,
    load: impl FnOnce() -> std::result::Result<
        stock_garment::Garment<'static>,
        stock_garment::InvalidGarment,
    >,
) -> Result<String> {
    let actor_id = opts.actor.ok_or_else(|| {
        error(
            "stock_garment_profile",
            FLAG,
            "an exact actor ID is required",
        )
    })?;
    let actor = rig::direct_actor(scene, Some(actor_id))?;
    if !matches!(
        &actor.geometry,
        Geometry::Human {height, build, shoulder_width, age, point_bend: None, joint_pose: None, custom_joint: None, motion:None, ..}
            if [*height,*build,*shoulder_width,*age] == rig::STOCK_HUMAN_SHAPE
    ) || actor.geometry.facial_form().is_some()
        || actor.position != Vec3::ZERO
        || actor.base_color_texture.is_some()
        || actor.normal_texture.is_some()
        || actor.metallic_roughness_texture.is_some()
    {
        return Err(error(
            "stock_garment_profile",
            &actor.id,
            "the stock human bind must be at its origin, without morphs, textures, local bend, saved pose or custom joint",
        ));
    }
    let clip = opts
        .clip
        .filter(|clip| matches!(*clip, rig::Clip::Walk | rig::Clip::Run))
        .ok_or_else(|| error("stock_garment_profile", FLAG, "expected Walk or Run"))?;
    let top = load().map_err(|e| error("stock_garment_asset", FLAG, e))?;
    let animator = rig::Animator::new(actor)?;
    // Validate the asset, body, sampled rig and complete GLB layout before
    // opening even a same-directory temporary destination.
    let prepared = animator
        .prepare_stock_top_glb(clip, top)
        .map_err(|e| error("stock_garment_export", &actor.id, e))?;
    let path = opts.destination()?;
    output::write_atomic(path, |file| {
        prepared.write(file)?;
        Ok(())
    })
    .map_err(|e| error("output_io", path.display(), e))?;
    let size = fs::metadata(path)
        .map_err(|e| error("output_io", path.display(), e))?
        .len();
    Ok(json!({
        "ok":true,"command":"export-animation","scope":"stock_athletic_top_glb",
        "actor":actor.id,"clip":clip.name(),"seconds":clip.duration(),"fps":stock_garment::FPS,
        "keys":clip.key_count(stock_garment::FPS),"joints":animator.joint_count(),
        "rig_owned_bytes":animator.memory_bytes(),
        "garment":{"profile":"stock_athletic_top_v1","vertices":stock_garment::VERTICES,
            "triangles":stock_garment::TRIANGLES,"alpha_mode":"OPAQUE"},
        "out":path,"output_bytes":size
    })
    .to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn malformed_embedded_bytes_do_not_start_either_output_transaction() {
        let scene = Scene::parse(include_str!("../examples/human.scene.json")).unwrap();
        let dir = std::env::temp_dir().join(format!(
            "rozz-bad-top-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&dir).unwrap();
        let prior = dir.join("prior.glb");
        let absent = dir.join("absent.glb");
        fs::write(&prior, b"keep stock output").unwrap();
        for path in [&prior, &absent] {
            let mut args = vec![
                "export-animation",
                "--scene",
                "stock.json",
                "--actor",
                "adult_manikin",
                "--clip",
                "walk",
                "--fps",
                "60",
                FLAG,
                "--out",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect::<Vec<_>>();
            args.push(path.to_string_lossy().into_owned());
            let opts = Options::parse(&args).unwrap();
            let e = with_asset(&scene, &opts, stock_garment::invalid_stock_probe).unwrap_err();
            assert_eq!(e.code, "stock_garment_asset");
            assert_eq!(e.path, FLAG);
            assert_eq!(fs::read(&prior).unwrap(), b"keep stock output");
            assert!(!absent.exists());
            assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        }
        fs::remove_file(prior).unwrap();
        fs::remove_dir(dir).unwrap();
    }
}
