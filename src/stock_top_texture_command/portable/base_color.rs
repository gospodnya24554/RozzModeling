//! Explicit static PNG editing using the enclosing checked file adapter.
use super::{checked_descriptors, direct_path, has_literal_suffix, usage, LocalLeaf, PinnedInput};
use crate::{
    error,
    scene::{Scene, MAX_SCENE_BYTES},
    texture::MAX_BYTES,
    Result,
};
use serde_json::json;
use std::{
    io::{BufWriter, Write},
    path::Path,
};

#[derive(Clone, Copy)]
enum Role {
    BaseColor,
    MetallicRoughness,
    Normal,
}

impl Role {
    fn command(self) -> &'static str {
        match self {
            Self::BaseColor => "texture-base-color",
            Self::MetallicRoughness => "texture-metallic-roughness",
            Self::Normal => "texture-normal",
        }
    }

    fn descriptor_error(self) -> &'static str {
        match self {
            Self::BaseColor => "base_color_texture_descriptor_support",
            Self::MetallicRoughness => "metallic_roughness_texture_descriptor_support",
            Self::Normal => "normal_texture_descriptor_support",
        }
    }
}

struct Args<'a> {
    scene: &'a Path,
    object: &'a str,
    png: &'a Path,
    out: &'a Path,
}

fn local_path<'a>(value: &'a str, flag: &'static str, suffix: &str) -> Result<&'a Path> {
    let path = direct_path(value, flag)?;
    if !has_literal_suffix(path, value, suffix) {
        return Err(error(
            "usage",
            flag,
            format!("expected a local {suffix} file"),
        ));
    }
    Ok(path)
}

impl<'a> Args<'a> {
    fn parse(args: &'a [String]) -> Result<Self> {
        let (mut scene, mut object, mut png, mut out) = (None, None, None, None);
        let mut flags = args.iter().map(String::as_str);
        while let Some(flag) = flags.next() {
            let (slot, name) = match flag {
                "--scene" => (&mut scene, "--scene"),
                "--object" => (&mut object, "--object"),
                "--png" => (&mut png, "--png"),
                "--out" => (&mut out, "--out"),
                _ => {
                    return Err(error(
                        "usage",
                        flag,
                        "expected only --scene, --object, --png and --out",
                    ))
                }
            };
            if slot.is_some() {
                return Err(usage(name, "duplicate option"));
            }
            let value = flags
                .next()
                .filter(|v| !v.is_empty())
                .ok_or_else(|| usage(name, "expected a value"))?;
            // A legal native ID may begin with hyphens; consume it literally.
            if name != "--object" && value.starts_with("--") {
                return Err(usage(name, "expected a value"));
            }
            *slot = Some(value);
        }
        Ok(Self {
            scene: local_path(
                scene.ok_or_else(|| usage("--scene", "provide the native .json"))?,
                "--scene",
                ".json",
            )?,
            object: object
                .ok_or_else(|| usage("--object", "provide the exact native object ID"))?,
            png: local_path(
                png.ok_or_else(|| usage("--png", "provide the local .png"))?,
                "--png",
                ".png",
            )?,
            out: local_path(
                out.ok_or_else(|| usage("--out", "provide a new .json"))?,
                "--out",
                ".json",
            )?,
        })
    }
}

pub(super) fn run(args: &[String]) -> Result<String> {
    run_with(Role::BaseColor, args, || Ok(()))
}

pub(super) fn run_metallic_roughness(args: &[String]) -> Result<String> {
    run_with(Role::MetallicRoughness, args, || Ok(()))
}

pub(super) fn run_normal(args: &[String]) -> Result<String> {
    run_with(Role::Normal, args, || Ok(()))
}

fn run_with(
    role: Role,
    args: &[String],
    before_link: impl FnOnce() -> Result<()>,
) -> Result<String> {
    let args = Args::parse(args)?;
    let destination = LocalLeaf::pin(args.out, "--out")?;
    destination.check_new()?;
    let descriptors = checked_descriptors(role.descriptor_error(), role.command())?;

    let source = LocalLeaf::pin(args.scene, "--scene")?;
    let PinnedInput {
        bytes: raw_scene,
        file: scene_file,
        stamp: scene_stamp,
    } = source.read_pinned(&descriptors, MAX_SCENE_BYTES)?;
    let scene_len = raw_scene.len();
    let text =
        std::str::from_utf8(&raw_scene).map_err(|why| error("input_encoding", "--scene", why))?;
    let mut scene = Scene::parse(text.strip_prefix('\u{feff}').unwrap_or(text))?;
    drop(raw_scene);
    match role {
        Role::BaseColor => scene.check_base_color_texture_target(args.object)?,
        Role::MetallicRoughness => scene.check_metallic_roughness_texture_target(args.object)?,
        Role::Normal => scene.check_normal_texture_target(args.object)?,
    }

    let png = LocalLeaf::pin(args.png, "--png")?;
    let PinnedInput {
        bytes: raw_png,
        file: png_file,
        stamp: png_stamp,
    } = png.read_pinned(&descriptors, MAX_BYTES)?;
    if png_stamp.identity == scene_stamp.identity {
        return Err(error(
            "input_conflict",
            "--png",
            "the project and PNG must be different files",
        ));
    }
    let png_len = raw_png.len();
    let report = match role {
        Role::BaseColor => scene.bind_base_color_png(args.object, raw_png)?,
        Role::MetallicRoughness => scene.bind_metallic_roughness_png(args.object, raw_png)?,
        Role::Normal => scene.replace_normal_png(args.object, raw_png)?,
    };
    let compact = report.compact_save_bytes;
    let newline = compact < MAX_SCENE_BYTES;
    let output_bytes = compact + usize::from(newline);

    destination.publish_with(
        &descriptors,
        |staged| {
            let mut writer = BufWriter::new(staged);
            serde_json::to_writer(&mut writer, &scene).map_err(|why| {
                let code = if why.is_io() {
                    "output_io"
                } else {
                    "output_json"
                };
                error(code, "--out", why)
            })?;
            let io = |why| error("output_io", "--out", why);
            if newline {
                writer.write_all(b"\n").map_err(io)?;
            }
            writer.flush().map_err(io)?;
            // The common publisher also checks the actual synced fd length
            // before linking, never exposing a partial or competing output.
            Ok(output_bytes)
        },
        || {
            before_link()?;
            source
                .verify_snapshot(&scene_file, scene_stamp, scene_len)
                .map_err(|_| source.changed())?;
            png.verify_snapshot(&png_file, png_stamp, png_len)
                .map_err(|_| png.changed())?;
            Ok(())
        },
    )?;
    let receipt = match role {
        Role::BaseColor => json!({
            "ok": true, "command": role.command(), "object": args.object, "alpha_mode": "opaque",
            "image": report.image, "disposition": report.disposition.as_str(),
            "width": report.width, "height": report.height, "embedded_bytes": report.embedded_bytes,
            "out": args.out, "output_bytes": output_bytes,
        }),
        Role::MetallicRoughness => json!({
            "ok": true, "command": role.command(), "object": args.object, "data_channels": "linear_gb",
            "image": report.image, "disposition": report.disposition.as_str(),
            "width": report.width, "height": report.height, "embedded_bytes": report.embedded_bytes,
            "out": args.out, "output_bytes": output_bytes,
        }),
        Role::Normal => json!({
            "ok": true, "command": role.command(), "object": args.object, "data_channels": "linear_rgb_forward",
            "image": report.image, "disposition": report.disposition.as_str(),
            "width": report.width, "height": report.height, "embedded_bytes": report.embedded_bytes,
            "out": args.out, "output_bytes": output_bytes,
        }),
    };
    Ok(receipt.to_string())
}

#[cfg(all(test, target_os = "windows"))]
#[path = "base_color/windows_tests.rs"]
mod windows_tests;

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::{
        fs,
        path::PathBuf,
        time::{SystemTime, UNIX_EPOCH},
    };

    struct Scratch(PathBuf);

    impl Scratch {
        fn new() -> Self {
            let tag = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "rozz-base-color-publish-{}-{tag}",
                std::process::id()
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn publication_rechecks_each_pinned_source_and_never_steals_a_late_destination() {
        for role in [Role::BaseColor, Role::MetallicRoughness, Role::Normal] {
            check_publication_guards(role);
        }
    }

    fn check_publication_guards(role: Role) {
        let scratch = Scratch::new();
        let source = scratch.0.join("source.json");
        let png = scratch.0.join("texture.png");
        let out = scratch.0.join("result.json");
        let args = [
            "--scene",
            source.to_str().unwrap(),
            "--object",
            "target",
            "--png",
            png.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
        ]
        .map(str::to_owned);
        let project: &[u8] = br#"{"version":1,"camera":{"eye":[0,1,5],"target":[0,0,0],"fov_y_deg":45},"light":{"direction":[0,0,1],"color":[1,1,1],"intensity":1},"objects":[{"id":"target","position":[0,0,0],"geometry":{"kind":"mesh","positions":[[0,0,0],[1,0,0],[0,1,0]],"indices":[0,1,2],"uv":[[0,0],[1,0],[0,1]]},"material":{"base_color":[1,1,1],"roughness":0.6,"metallic":0}}]}"#;
        let project = if matches!(role, Role::Normal) {
            let mut scene = Scene::parse(std::str::from_utf8(project).unwrap()).unwrap();
            let object = &mut scene.objects[0];
            let crate::scene::Geometry::Mesh { normals, .. } = &mut object.geometry else {
                unreachable!("direct mesh fixture");
            };
            normals.extend([glam::Vec3::Z; 3]);
            object.normal_texture = Some(Box::new(crate::texture::NormalBinding {
                image: 0,
                scale: 0.625,
                tangents: [glam::Vec4::new(1.0, -0.0, 0.0, -1.0); 3].into(),
            }));
            scene
                .images
                .push(crate::texture::make_test_image(1, 1, 3, &[128, 128, 255]));
            serde_json::to_vec(&scene).unwrap()
        } else {
            project.to_vec()
        };
        let image = crate::texture::make_test_image(1, 1, 3, &[17, 91, 233]);
        let competing: &[u8] = b"private fixture changed by another writer";
        for (changed, flag) in [(&source, "--scene"), (&png, "--png")] {
            fs::write(&source, &project).unwrap();
            fs::write(&png, image.bytes()).unwrap();
            let why = run_with(role, &args, || {
                fs::write(changed, competing).unwrap();
                Ok(())
            })
            .unwrap_err();
            assert_eq!(why.code, "input_changed");
            assert_eq!(why.path, flag);
            assert!(!out.exists());
            assert_eq!(fs::read(changed).unwrap(), competing);
            assert_eq!(fs::read_dir(&scratch.0).unwrap().count(), 2);
        }
        fs::write(&png, image.bytes()).unwrap();
        let why = run_with(role, &args, || {
            fs::write(&out, competing).unwrap();
            Ok(())
        })
        .unwrap_err();
        assert_eq!(why.code, "output_conflict");
        assert_eq!(fs::read(&out).unwrap(), competing);
        assert_eq!(fs::read(&source).unwrap(), project);
        assert_eq!(fs::read(&png).unwrap(), image.bytes());
        assert_eq!(fs::read_dir(&scratch.0).unwrap().count(), 3);
    }
}
