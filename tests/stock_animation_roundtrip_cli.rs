#![cfg(any(
    all(
        target_os = "linux",
        target_arch = "x86_64",
        target_pointer_width = "64"
    ),
    all(target_os = "windows", target_arch = "x86_64")
))]

use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

const ACTOR: &str = "adult_manikin";
const SEED: &str = "Автор 画.scene.json";
const INPUT: &str = "Исходный 画.GLB";
const OUTPUT: &str = "Восстановлен 画.SCENE.JSON";
const TEXTURED: &str = "--stock-top-textured";
const PNG: &[u8] = include_bytes!("../examples/stock-top-pattern-64.png");
const SHIRT: &str = "stock_athletic_top";

struct Work(PathBuf);
impl Work {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("Раздел 画 Stock {}-{n}", std::process::id()));
        fs::create_dir(&p).unwrap();
        Self(p)
    }

    fn call(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
            .current_dir(&self.0)
            .args(args)
            .output()
            .unwrap()
    }

    fn import(&self, asset: &str, out: &str, textured: bool) -> Output {
        let mut args = vec!["import-stock-animation", "--asset", asset, "--out", out];
        if textured {
            args.push(TEXTURED);
        }
        self.call(&args)
    }

    fn export(&self, scene: &str, out: &str, clip: &str, textured: bool) -> Value {
        let mut args = vec![
            "export-animation",
            "--scene",
            scene,
            "--actor",
            ACTOR,
            "--clip",
            clip,
            "--fps",
            "60",
            "--out",
            out,
        ];
        if textured {
            args.push(TEXTURED);
        }
        good(self.call(&args))
    }

    fn render(&self, scene: &str, out: &str, clip: &str) -> Output {
        self.call(&[
            "render",
            "--scene",
            scene,
            "--actor",
            ACTOR,
            "--clip",
            clip,
            "--time",
            "0.213",
            "--backend",
            "cpu",
            "--width",
            "65",
            "--height",
            "73",
            "--out",
            out,
        ])
    }

    fn seed(&self, textured: bool) -> Value {
        let mut doc: Value =
            serde_json::from_str(include_str!("../examples/human-stock-top.scene.json")).unwrap();
        doc["objects"].as_array_mut().unwrap().truncate(1);
        doc["objects"][0]["material"] =
            json!({"base_color":[0.75,0.5,0.25],"roughness":0.375,"metallic":0.125});
        if textured {
            doc[SHIRT]["base_color"] = json!([0.125, 0.5, 0.75]);
            doc[SHIRT]["texture"] =
                json!({"chart":"stock_athletic_top_uv_v1","png":STANDARD.encode(PNG)});
        } else {
            doc.as_object_mut().unwrap().remove(SHIRT);
        }
        fs::write(self.0.join(SEED), serde_json::to_vec(&doc).unwrap()).unwrap();
        doc
    }
}
impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn good(reply: Output) -> Value {
    assert!(
        reply.status.success() && reply.stderr.is_empty(),
        "{}",
        String::from_utf8_lossy(&reply.stderr)
    );
    let reply: Value = serde_json::from_slice(&reply.stdout).unwrap();
    assert_eq!(reply["ok"], true);
    reply
}

fn refused(reply: Output, code: &str, path: &str) {
    assert!(!reply.status.success() && reply.stdout.is_empty());
    let reply: Value = serde_json::from_slice(&reply.stderr).unwrap();
    assert_eq!(reply["error"]["code"], code, "{reply}");
    assert_eq!(reply["error"]["path"], path, "{reply}");
}

#[test]
fn checked_stock_walk_and_run_reopen_and_edit_without_the_source_glb() {
    for textured in [false, true] {
        for (clip, name, key_count) in [("walk", "Walk", 70), ("run", "Run", 47)] {
            let w = Work::new();
            let seed = w.seed(textured);
            let expected = if textured {
                refused(
                    w.render(SEED, "before.png", clip),
                    "stock_top_editor_required",
                    SHIRT,
                );
                seed
            } else {
                good(w.render(SEED, "before.png", clip));
                good(w.call(&["inspect", "--scene", SEED]))["scene"].clone()
            };
            assert_eq!(w.export(SEED, INPUT, clip, textured)["keys"], key_count);
            let glb = fs::read(w.0.join(INPUT)).unwrap();
            let reply = good(w.import(INPUT, OUTPUT, textured));
            assert_eq!(reply["command"], "import-stock-animation");
            assert_eq!(reply["actor"], ACTOR);
            assert_eq!(reply["clip"], name);
            assert_eq!(reply["joints"], 163);
            assert_eq!(reply["key_count"], key_count);
            assert_eq!(reply["matches_stock_60_profile"], true);
            assert_eq!(reply["sampled_tracks_saved"], false);
            let output = fs::read(w.0.join(OUTPUT)).unwrap();
            assert_eq!(reply["output_bytes"], output.len());
            assert_eq!(fs::read(w.0.join(INPUT)).unwrap(), glb);
            let restored: Value = serde_json::from_slice(&output).unwrap();
            assert_eq!(restored, expected);
            if textured {
                assert_eq!(reply["scope"], "canonical_stock_human_textured_top");
                assert_eq!(reply["garment"]["texture"]["embedded_bytes"], PNG.len());
                assert_eq!(reply["garment"]["texture"]["width"], 64);
                assert_eq!(reply["garment"]["texture"]["height"], 64);
                assert_eq!(
                    STANDARD
                        .decode(restored[SHIRT]["texture"]["png"].as_str().unwrap())
                        .unwrap(),
                    PNG
                );
            } else {
                assert_eq!(reply["scope"], "canonical_stock_human");
                assert!(reply.get("garment").is_none());
            }

            fs::create_dir(w.0.join("Только сцена 画")).unwrap();
            let moved = "Только сцена 画/Сохранённая 画.scene.json";
            fs::rename(w.0.join(OUTPUT), w.0.join(moved)).unwrap();
            fs::remove_file(w.0.join(INPUT)).unwrap();
            fs::remove_file(w.0.join(SEED)).unwrap();
            if textured {
                refused(
                    w.render(moved, "after.png", clip),
                    "stock_top_editor_required",
                    SHIRT,
                );
                assert!(!w.0.join("after.png").exists());
            } else {
                good(w.render(moved, "after.png", clip));
                assert_eq!(
                    fs::read(w.0.join("after.png")).unwrap(),
                    fs::read(w.0.join("before.png")).unwrap()
                );
            }
            w.export(moved, "after.glb", clip, textured);
            assert_eq!(fs::read(w.0.join("after.glb")).unwrap(), glb);
            assert_eq!(
                fs::read_dir(w.0.join("Только сцена 画")).unwrap().count(),
                1
            );

            let material = json!({"base_color":[0.25,0.625,0.25],"roughness":0.5,"metallic":0.125});
            fs::write(
                w.0.join("edit.json"),
                serde_json::to_vec(
                    &json!({"version":1,"commands":[{"op":"modify_object","id":ACTOR,"material":material}]}),
                )
                .unwrap(),
            )
            .unwrap();
            let edit = w.call(&[
                "apply",
                "--scene",
                moved,
                "--commands",
                "edit.json",
                "--out",
                "edited.scene.json",
            ]);
            let mut expected = restored;
            expected["objects"][0]["material"] = material;
            if textured {
                // This headless apply mode still refuses stock-top projects.
                // A direct native JSON edit is admitted on reopen by the
                // exact textured animation exporter, which keeps the PNG.
                refused(edit, "stock_top_editor_required", SHIRT);
                assert!(!w.0.join("edited.scene.json").exists());
                fs::write(
                    w.0.join("edited.scene.json"),
                    serde_json::to_vec(&expected).unwrap(),
                )
                .unwrap();
                w.export("edited.scene.json", "edited.glb", clip, textured);
                let from_edit = fs::read(w.0.join("edited.glb")).unwrap();
                assert_ne!(from_edit, glb);
                assert!(from_edit.windows(PNG.len()).any(|bytes| bytes == PNG));
            } else {
                good(edit);
            }
            let edited: Value =
                serde_json::from_slice(&fs::read(w.0.join("edited.scene.json")).unwrap()).unwrap();
            assert_eq!(edited, expected);
            assert_eq!(fs::read(w.0.join(moved)).unwrap(), output);
        }
    }
}

#[test]
fn checked_stock_roundtrip_does_not_publish_bad_profiles_or_clobber() {
    for (textured, cap) in [(false, 1024 * 1024), (true, 1_245_556)] {
        let w = Work::new();
        w.seed(textured);
        w.export(SEED, INPUT, "walk", textured);
        let original = fs::read(w.0.join(INPUT)).unwrap();
        assert_eq!(original.len() % 4, 0);
        let gone = "absent.scene.json";
        refused(
            w.import(INPUT, gone, !textured),
            "unsupported_stock_animation",
            "--asset",
        );
        let mut broken = original.clone();
        *broken.last_mut().unwrap() ^= 1;
        fs::write(w.0.join("tampered.glb"), &broken).unwrap();
        refused(
            w.import("tampered.glb", gone, textured),
            "unsupported_stock_animation",
            "--asset",
        );
        fs::write(w.0.join("oversize.glb"), vec![0; cap + 1]).unwrap();
        refused(
            w.import("oversize.glb", gone, textured),
            "input_too_large",
            "--asset",
        );
        fs::write(w.0.join(OUTPUT), b"already occupied").unwrap();
        refused(
            w.import(INPUT, OUTPUT, textured),
            "output_conflict",
            "--out",
        );
        fs::hard_link(w.0.join(INPUT), w.0.join("alias.glb")).unwrap();
        refused(
            w.import("alias.glb", gone, textured),
            "input_file_type",
            "--asset",
        );
        refused(
            w.import(INPUT, gone, textured),
            "input_file_type",
            "--asset",
        );
        assert_eq!(fs::read(w.0.join(INPUT)).unwrap(), original);
        assert_eq!(fs::read(w.0.join("alias.glb")).unwrap(), original);
        assert_eq!(fs::read(w.0.join("tampered.glb")).unwrap(), broken);
        assert_eq!(fs::read(w.0.join(OUTPUT)).unwrap(), b"already occupied");
        assert!(!w.0.join(gone).exists());
        assert_eq!(fs::read_dir(&w.0).unwrap().count(), 6);
    }
}

#[cfg(target_os = "windows")]
#[test]
fn windows_checked_stock_input_does_not_accept_win32_alias_spellings() {
    let w = Work::new();
    for path in [
        r"\\remote\share\here.glb",
        r"\\?\C:\here.glb",
        r"C:relative.glb",
        r"C:\some\..\here.glb",
        r"here:alternate.glb",
        r"NUL.glb",
    ] {
        refused(w.import(path, OUTPUT, false), "usage", "--asset");
    }
    assert_eq!(fs::read_dir(&w.0).unwrap().count(), 0);
}
