use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

const BIN: &str = env!("CARGO_BIN_EXE_rozzmodeling");
const SCENE: &str = include_str!("../examples/trace-composed-media.scene.json");
const AREA: u64 = 176 * 128;
static NEXT: AtomicU64 = AtomicU64::new(0);

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let serial = NEXT.fetch_add(1, Ordering::Relaxed);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "rozz-system-media-{}-{stamp}-{serial}",
            std::process::id()
        ));
        fs::create_dir(&path).unwrap();
        fs::write(path.join("scene.json"), SCENE).unwrap();
        Self(path)
    }

    fn run(&self, command: &str, scene: &str, output: &str, flags: &[&str]) -> Output {
        Command::new(BIN)
            .current_dir(&self.0)
            .args([
                command, "--scene", scene, "--out", output, "--width", "176", "--height", "128",
                "--seed", "5",
            ])
            .args(flags)
            .output()
            .unwrap()
    }

    fn ok(&self, command: &str, scene: &str, output: &str, flags: &[&str]) -> Value {
        let got = self.run(command, scene, output, flags);
        assert!(
            got.status.success(),
            "{command}: {}",
            String::from_utf8_lossy(&got.stderr)
        );
        serde_json::from_slice(&got.stdout).unwrap()
    }

    fn file(&self, path: impl AsRef<Path>) -> Vec<u8> {
        fs::read(self.0.join(path)).unwrap()
    }

    fn write(&self, name: &str, value: &Value) {
        fs::write(self.0.join(name), serde_json::to_vec(value).unwrap()).unwrap();
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn composited_checkpoint_denoising_matches_identical_one_shot_samples() {
    let tmp = Scratch::new();
    let steps = tmp.ok(
        "trace-progressive",
        "scene.json",
        "stream.png",
        &["--preview-dir", "stages", "--denoise"],
    );
    assert_eq!(steps["denoise"], true);
    assert_eq!(
        steps["stages"],
        json!([4, 8, 16, 32].map(|spp| { json!({"samples":spp,"traced_samples":AREA * spp}) }))
    );
    let names = [
        "stages/0004.png",
        "stages/0008.png",
        "stages/0016.png",
        "stream.png",
    ];
    let mut previous = Vec::new();
    for (name, spp) in names.into_iter().zip(["4", "8", "16", "32"]) {
        tmp.ok(
            "trace",
            "scene.json",
            "one-shot.png",
            &["--samples", spp, "--denoise"],
        );
        let actual = tmp.file(name);
        assert!(
            actual == tmp.file("one-shot.png"),
            "checkpoint {spp} spp differs"
        );
        assert_ne!(actual, previous);
        previous = actual;
    }
    tmp.ok("trace", "scene.json", "raw.png", &["--samples", "32"]);
    assert_ne!(
        tmp.file("raw.png"),
        tmp.file("stream.png"),
        "the composed scene has real filtered, not pass-through, pixels"
    );
    assert_eq!(tmp.file("scene.json"), SCENE.as_bytes());
}

#[test]
fn fog_and_subsurface_tint_light_without_switching_random_streams() {
    let tmp = Scratch::new();
    let authored: Value = serde_json::from_str(SCENE).unwrap();
    tmp.ok("trace", "scene.json", "light.png", &["--samples", "8"]);
    let reference = tmp.file("light.png");

    let mut fog = authored.clone();
    fog["trace_media"]["fog"]["albedo"] = json!([0.24, 0.31, 0.49]);
    tmp.write("fog.json", &fog);
    tmp.ok("trace", "fog.json", "fog.png", &["--samples", "8"]);
    assert_ne!(reference, tmp.file("fog.png"));

    let mut subsurface = authored;
    subsurface["trace_media"]["subsurface"][0]["albedo"] = json!([0.1, 0.85, 0.78]);
    tmp.write("subsurface.json", &subsurface);
    tmp.ok(
        "trace",
        "subsurface.json",
        "subsurface.png",
        &["--samples", "8"],
    );
    assert_ne!(reference, tmp.file("subsurface.png"));
}

#[test]
fn invalid_media_owner_does_not_replace_output_or_create_preview_directory() {
    let tmp = Scratch::new();
    let mut authored: Value = serde_json::from_str(SCENE).unwrap();
    authored["trace_media"]["subsurface"][0]["object"] = json!("embossed-copper");
    tmp.write("invalid.json", &authored);
    fs::write(tmp.0.join("prior.png"), b"keep original").unwrap();
    let rejected = tmp.run(
        "trace-progressive",
        "invalid.json",
        "prior.png",
        &["--denoise", "--preview-dir", "absent"],
    );
    assert!(!rejected.status.success() && rejected.stdout.is_empty());
    let report: Value = serde_json::from_slice(&rejected.stderr).unwrap();
    assert_eq!(report["error"]["code"], "trace_medium_owner");
    assert_eq!(tmp.file("prior.png"), b"keep original");
    assert!(!tmp.0.join("absent").exists());
}
