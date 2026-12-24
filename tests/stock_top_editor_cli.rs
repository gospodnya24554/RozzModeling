//! Stock-top source is reliably preserved or refused by legacy entry points.
use serde_json::{json, Value};
use std::{path::PathBuf, process::Command, time::SystemTime};

#[test]
fn no_non_editor_route_silently_flattens_a_dressed_native_source() {
    let nonce = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let room =
        std::env::temp_dir().join(format!("rozz-stock-top-cli-{}-{nonce}", std::process::id()));
    std::fs::create_dir(&room).unwrap();
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(room.clone());
    let mut authored: Value =
        serde_json::from_str(include_str!("../examples/human.scene.json")).unwrap();
    authored["stock_athletic_top"] = json!({
        "actor":"adult_manikin", "profile":"stock_athletic_top_v1", "base_color":[0.1,0.35,0.6]
    });
    let input = room.join("authored.json");
    let input_bytes = authored.to_string().into_bytes();
    std::fs::write(&input, &input_bytes).unwrap();
    let cases: &[(&[&str], Option<&str>)] = &[
        (&["inspect"], None),
        (&["mcp"], None),
        (
            &["render", "--width", "80", "--height", "80"],
            Some("frame.png"),
        ),
        (
            &["trace", "--width", "64", "--height", "64"],
            Some("trace.png"),
        ),
        (&["export"], Some("plain.glb")),
        (
            &[
                "export-animation",
                "--actor",
                "adult_manikin",
                "--clip",
                "walk",
            ],
            Some("ordinary.glb"),
        ),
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
            ],
            Some("legacy-top.glb"),
        ),
        (
            &["import", "--asset", "not-a-requested-file.glb"],
            Some("other.json"),
        ),
        (
            &["window", "--commands", "not-an-authorized-edit.json"],
            None,
        ),
        (
            &[
                "pick-rig-surface",
                "--actor",
                "adult_manikin",
                "--origin",
                "0,1.3,1",
                "--direction",
                "0,0,-1",
            ],
            None,
        ),
    ];
    for (args, output) in cases {
        for preexisting in [false, true] {
            let mut cmd = Command::new(env!("CARGO_BIN_EXE_rozzmodeling"));
            cmd.current_dir(&room)
                .env_remove("DISPLAY")
                .env_remove("WAYLAND_DISPLAY")
                .env_remove("WAYLAND_SOCKET")
                .args(*args)
                .args(["--scene", "authored.json"]);
            let target = output.map(|path| room.join(path));
            if let (Some(name), Some(path)) = (output, target.as_ref()) {
                if preexisting {
                    std::fs::write(path, b"preserve existing").unwrap();
                }
                cmd.args(["--out", name]);
            }
            let reply = cmd.output().unwrap();
            assert!(
                !reply.status.success() && reply.stdout.is_empty(),
                "{args:?}"
            );
            let error: Value = serde_json::from_slice(&reply.stderr).unwrap();
            assert_eq!(
                error["error"]["code"], "stock_top_editor_required",
                "{args:?}: {error}"
            );
            assert_eq!(error["error"]["path"], "stock_athletic_top", "{args:?}");
            assert_eq!(std::fs::read(&input).unwrap(), input_bytes);
            if let Some(path) = target {
                if preexisting {
                    assert_eq!(std::fs::read(&path).unwrap(), b"preserve existing");
                    std::fs::remove_file(path).unwrap();
                } else {
                    assert!(!path.exists());
                }
            }
            assert_eq!(std::fs::read_dir(&room).unwrap().count(), 1, "{args:?}");
            if output.is_none() {
                break;
            }
        }
    }
}
