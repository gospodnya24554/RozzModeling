//! Run all three public envelope commands against a real independently authored GLB.
#![cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    time::{SystemTime, UNIX_EPOCH},
};

struct Room(PathBuf);
impl Room {
    fn new() -> Self {
        let clock = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("rozz-rig-{}-{clock}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn call(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
            .args(args)
            .current_dir(&self.0)
            .output()
            .unwrap()
    }
    fn run(&self, args: &[&str]) -> Value {
        let reply = self.call(args);
        assert!(
            reply.status.success() && reply.stderr.is_empty(),
            "{args:?}: {}",
            String::from_utf8_lossy(&reply.stderr)
        );
        serde_json::from_slice(&reply.stdout).unwrap()
    }
}
impl Drop for Room {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn raw_glb_packages_samples_and_exports_without_the_original() {
    let dir = Room::new();
    let asset = "Курьер 画.GLB";
    let project = "portable rig.rig.scene.json";
    let output = "recovered rig.GLB";
    let original = STANDARD
        .decode(
            include_str!("fixtures/external-rig-r114-ribbon.glb.b64")
                .split_whitespace()
                .collect::<String>(),
        )
        .unwrap();
    fs::write(dir.0.join(asset), &original).unwrap();
    let imported = dir.run(&["import-external-rig", "--asset", asset, "--out", project]);
    assert_eq!(imported["scope"], "portable_external_rig");
    assert_eq!(imported["animation"], "RibbonFlex");
    assert_eq!(imported["embedded_bytes"], original.len());
    let saved = fs::read(dir.0.join(project)).unwrap();
    let envelope: Value = serde_json::from_slice(&saved).unwrap();
    assert_eq!(envelope["kind"], "external_rig");
    assert_eq!(
        STANDARD
            .decode(envelope["glb_base64"].as_str().unwrap())
            .unwrap(),
        original
    );
    assert_eq!(fs::read(dir.0.join(asset)).unwrap(), original);
    fs::rename(dir.0.join(asset), dir.0.join("withheld.bin")).unwrap();

    let sample = |out: &str, when: &str, value: &str| {
        let proof = dir.run(&[
            "sample-external-rig",
            "--scene",
            project,
            "--clip",
            "RibbonFlex",
            when,
            value,
            "--out",
            out,
        ]);
        assert_eq!(proof["scope"], "external_rig_static_sample");
        assert_eq!(proof["animation"], "RibbonFlex");
        assert_eq!(proof["rig_saved"], false);
        (proof, fs::read(dir.0.join(out)).unwrap())
    };
    let (a, first) = sample("start.scene.json", "--key", "1");
    let (b, next) = sample("between.scene.json", "--time", "0.625");
    assert_eq!(a["interval"], json!([1, 1]));
    assert_eq!(b["interval"], json!([1, 2]));
    assert_ne!(first, next);

    let export = ["export-external-rig", "--scene", project, "--out", output];
    assert_eq!(dir.run(&export)["output_bytes"], original.len());
    assert_eq!(fs::read(dir.0.join(output)).unwrap(), original);
    let refused = dir.call(&export);
    assert!(!refused.status.success() && refused.stdout.is_empty());
    let error: Value = serde_json::from_slice(&refused.stderr).unwrap();
    assert_eq!(error["error"]["code"], "output_conflict");
    assert_eq!(fs::read(dir.0.join(output)).unwrap(), original);
    assert_eq!(fs::read(dir.0.join(project)).unwrap(), saved);
}

#[test]
fn explicit_blend_four_round_trips_the_second_envelope_version_exactly() {
    let dir = Room::new();
    let raw = STANDARD
        .decode(
            include_str!("fixtures/external-rig-r121-wide.glb.b64")
                .split_whitespace()
                .collect::<String>(),
        )
        .unwrap();
    fs::write(dir.0.join("four.glb"), &raw).unwrap();
    let made = dir.run(&[
        "import-external-rig",
        "--asset",
        "four.glb",
        "--blend-four-weights",
        "--out",
        "four.rig.scene.json",
    ]);
    assert_eq!(made["weight_mode"], "blend_four");
    let checked = dir.run(&[
        "sample-external-rig",
        "--scene",
        "four.rig.scene.json",
        "--key",
        "0",
        "--out",
        "four.scene.json",
    ]);
    assert_eq!(checked["weight_mode"], "blend_four");
    dir.run(&[
        "export-external-rig",
        "--scene",
        "four.rig.scene.json",
        "--out",
        "recovered.glb",
    ]);
    assert_eq!(fs::read(dir.0.join("recovered.glb")).unwrap(), raw);
}
