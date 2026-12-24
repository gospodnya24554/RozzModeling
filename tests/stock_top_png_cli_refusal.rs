//! Real entrypoints must not write, flatten, or export a descriptor they
//! cannot preserve. The fixture is a fresh opaque RGB PNG, not an asset.
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};
use std::{path::PathBuf, process::Command, time::SystemTime};

#[test]
fn committed_stock_atlas_keeps_legacy_output_destinations_untouched() {
    let nonce = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let room = std::env::temp_dir().join(format!(
        "rozz-stock-atlas-cli-{}-{nonce}",
        std::process::id()
    ));
    std::fs::create_dir(&room).unwrap();
    struct Scratch(PathBuf);
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Scratch(room.clone());
    let mut bytes = Vec::new();
    let mut enc = png::Encoder::new(&mut bytes, 64, 64);
    enc.set_color(png::ColorType::Rgb);
    enc.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    let mut writer = enc.write_header().unwrap();
    writer.write_image_data(&[128u8; 64 * 64 * 3]).unwrap();
    writer.finish().unwrap();

    let mut project: Value =
        serde_json::from_str(include_str!("../examples/human-stock-top.scene.json")).unwrap();
    project["stock_athletic_top"]["texture"] = json!({
        "chart": "stock_athletic_top_uv_v1", "png": STANDARD.encode(bytes)
    });
    let input = project.to_string();
    std::fs::write(room.join("dressed.json"), &input).unwrap();
    for (arguments, name) in [
        (
            &["render", "--width", "64", "--height", "64"][..],
            " kept.png",
        ),
        (
            &["trace", "--exr", "--width", "64", "--height", "64"][..],
            " kept.exr",
        ),
        (&["export"][..], " kept.glb"),
        (
            &[
                "export-animation",
                "--actor",
                "adult_manikin",
                "--clip",
                "walk",
                "--fps",
                "60",
                "--stock-athletic-top",
            ][..],
            " kept-stock.glb",
        ),
    ] {
        let path = room.join(name);
        for existing in [false, true] {
            if existing {
                std::fs::write(&path, b"keep prior bytes").unwrap();
            }
            let result = Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
                .current_dir(&room)
                .env_remove("DISPLAY")
                .env_remove("WAYLAND_DISPLAY")
                .env_remove("WAYLAND_SOCKET")
                .args(arguments)
                .args(["--scene", "dressed.json", "--out", name])
                .output()
                .unwrap();
            assert!(!result.status.success());
            assert!(result.stdout.is_empty());
            let error: Value = serde_json::from_slice(&result.stderr).unwrap();
            assert_eq!(
                error["error"]["code"], "stock_top_editor_required",
                "{arguments:?} --out {name:?}: {error}"
            );
            assert_eq!(error["error"]["path"], "stock_athletic_top");
            assert_eq!(
                std::fs::read_to_string(room.join("dressed.json")).unwrap(),
                input
            );
            if existing {
                assert_eq!(std::fs::read(&path).unwrap(), b"keep prior bytes");
                std::fs::remove_file(&path).unwrap();
            } else {
                assert!(!path.exists());
            }
            assert_eq!(std::fs::read_dir(&room).unwrap().count(), 1);
        }
    }
}
