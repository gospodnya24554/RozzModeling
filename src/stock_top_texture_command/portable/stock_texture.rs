//! Explicit first PNG attachment into a new native stock-top project.
use super::{
    checked_descriptors, direct_path, has_literal_suffix, usage, DescriptorFiles, LocalLeaf,
    PinnedInput,
};
use crate::{
    error,
    scene::{Scene, StockTopTexture, MAX_SCENE_BYTES},
    texture::Fault,
    Result,
};
use serde_json::json;
use std::io::Write;
use std::path::Path;

pub(super) fn path_arg(value: &str, flag: &'static str, suffix: &str) -> Result<()> {
    if !has_literal_suffix(direct_path(value, flag)?, value, suffix) {
        return Err(usage(
            flag,
            match flag {
                "--scene" => "expected a project .json file",
                "--png" | super::super::RELOAD_PNG_FLAG => "expected a garment .png file",
                _ => "expected a new .scene.json filename",
            },
        ));
    }
    Ok(())
}

struct Inputs<'a> {
    scene: &'a Path,
    png: &'a Path,
    out: &'a Path,
}

fn parse(args: &[String]) -> Result<Inputs<'_>> {
    let mut flags = args.iter().map(String::as_str);
    let (mut scene, mut png, mut out) = (None, None, None);
    while let Some(flag) = flags.next() {
        let (slot, flag, suffix) = match flag {
            "--scene" => (&mut scene, "--scene", ".json"),
            "--png" => (&mut png, "--png", ".png"),
            "--out" => (&mut out, "--out", ".scene.json"),
            _ => {
                return Err(usage(
                    "stock-top-texture",
                    "expected only --scene, --png and --out",
                ))
            }
        };
        if slot.is_some() {
            return Err(usage(flag, "duplicate option"));
        }
        let value = flags
            .next()
            .filter(|v| !v.is_empty() && !v.starts_with("--"))
            .ok_or_else(|| usage(flag, "expected a path"))?;
        path_arg(value, flag, suffix)?;
        *slot = Some(Path::new(value));
    }
    Ok(Inputs {
        scene: scene.ok_or_else(|| usage("--scene", "expected the committed stock project"))?,
        png: png.ok_or_else(|| usage("--png", "expected the garment PNG"))?,
        out: out.ok_or_else(|| usage("--out", "expected a new scene filename"))?,
    })
}

pub(super) fn read_png(leaf: &LocalLeaf<'_>, descriptors: &DescriptorFiles) -> Result<PinnedInput> {
    let png = leaf.read_pinned(descriptors, StockTopTexture::MAX_PNG_BYTES)?;
    let limit = StockTopTexture::source_png_byte_limit(&png.bytes);
    if png.bytes.len() > limit {
        return Err(error(
            "input_too_large",
            leaf.flag,
            format!("maximum {limit} bytes"),
        ));
    }
    Ok(png)
}

pub(super) fn run(args: &[String]) -> Result<String> {
    run_with(args, || Ok(()))
}

fn run_with(args: &[String], before_link: impl FnOnce() -> Result<()>) -> Result<String> {
    let paths = parse(args)?;
    let destination = LocalLeaf::pin(paths.out, "--out")?;
    destination.check_new()?;

    let descriptors =
        checked_descriptors("stock_top_texture_descriptor_support", "stock-top-texture")?;
    let source_leaf = LocalLeaf::pin(paths.scene, "--scene")?;
    let PinnedInput {
        bytes: raw_scene,
        file: source_file,
        stamp: source_stamp,
    } = source_leaf.read_pinned(&descriptors, MAX_SCENE_BYTES)?;
    let source_len = raw_scene.len();
    let json =
        std::str::from_utf8(&raw_scene).map_err(|e| error("input_encoding", "--scene", e))?;
    let mut scene = Scene::parse(json.strip_prefix('\u{feff}').unwrap_or(json))?;
    drop(raw_scene);
    scene.require_no_authored_rig_pose()?;
    scene.check_stock_top_texture_target()?;

    let png_leaf = LocalLeaf::pin(paths.png, "--png")?;
    let png = read_png(&png_leaf, &descriptors)?;
    let n = png.bytes.len();
    if png.stamp.identity == source_stamp.identity {
        return Err(error(
            "input_conflict",
            "--png",
            "the project and PNG must be different files",
        ));
    }
    let png_error = |Fault(code, why)| error(code, "--png", why);
    let texture = StockTopTexture::from_png(png.bytes).map_err(png_error)?;
    let [width, height] = texture.extent().map_err(png_error)?;
    scene.attach_stock_top_texture(texture)?;
    let attachment = scene.stock_athletic_top.as_ref().ok_or_else(|| {
        error(
            "stock_top_owner",
            "stock_athletic_top",
            "missing committed stock top",
        )
    })?;
    let mut bytes = serde_json::to_vec(&scene).map_err(|e| error("output_json", "--out", e))?;
    if bytes.len() < MAX_SCENE_BYTES {
        bytes.push(b'\n');
    }
    destination.publish_with(
        &descriptors,
        |staged| {
            staged
                .write_all(&bytes)
                .map_err(|why| error("output_io", "--out", why))?;
            Ok(bytes.len())
        },
        || {
            before_link()?;
            source_leaf
                .verify_snapshot(&source_file, source_stamp, source_len)
                .map_err(|_| source_leaf.changed())?;
            png_leaf
                .verify_snapshot(&png.file, png.stamp, n)
                .map_err(|_| png_leaf.changed())
        },
    )?;
    Ok(json!({
        "ok": true,
        "command": "stock-top-texture",
        "actor": attachment.actor,
        "chart": "stock_athletic_top_uv_v1",
        "width": width,
        "height": height,
        "embedded_bytes": n,
        "out": paths.out,
    })
    .to_string())
}

#[cfg(all(test, target_os = "windows"))]
#[path = "stock_texture_windows_tests.rs"]
mod tests;

#[cfg(all(test, target_os = "linux"))]
#[test]
fn stock_attachment_does_not_publish_when_an_input_is_edited_during_generation() {
    use std::{
        fs,
        path::PathBuf,
        time::{SystemTime, UNIX_EPOCH},
    };
    struct Room(PathBuf);
    impl Drop for Room {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let room = Room(std::env::temp_dir().join(format!(
            "rozz-stock-edit-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        )));
    fs::create_dir(&room.0).unwrap();
    let scene = room.0.join("actor.scene.json");
    let png = room.0.join("pattern.png");
    let out = room.0.join("new.scene.json");
    let args = [
        "--scene",
        scene.to_str().unwrap(),
        "--png",
        png.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
    ]
    .map(str::to_owned);
    for (changing, flag) in [(&scene, "--scene"), (&png, "--png")] {
        fs::write(
            &scene,
            include_bytes!("../../../examples/human-stock-top.scene.json"),
        )
        .unwrap();
        fs::write(
            &png,
            include_bytes!("../../../examples/stock-top-pattern-64.png"),
        )
        .unwrap();
        let edited = b"new version saved by another editor";
        let failure = run_with(&args, || {
            fs::write(changing, edited).unwrap();
            Ok(())
        })
        .unwrap_err();
        assert_eq!(
            (failure.code, failure.path.as_str()),
            ("input_changed", flag)
        );
        assert_eq!(fs::read(changing).unwrap(), edited);
        assert!(!out.exists());
        assert_eq!(fs::read_dir(&room.0).unwrap().count(), 2);
    }
}
