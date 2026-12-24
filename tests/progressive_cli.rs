use serde_json::Value;
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

static NEXT: AtomicUsize = AtomicUsize::new(0);
const STUDIO: &[u8] = include_bytes!("../examples/studio.scene.json");

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "rozz-progressive-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        let v = Self(p);
        fs::write(v.0.join("studio.json"), STUDIO).unwrap();
        v
    }

    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
            .current_dir(&self.0)
            .args(args)
            .output()
            .unwrap()
    }

    fn reject(&self, args: &[&str], code: &str) {
        let r = self.run(args);
        assert!(!r.status.success());
        let result: Value = serde_json::from_slice(&r.stderr).unwrap();
        assert_eq!(
            result["error"]["code"],
            code,
            "{}",
            String::from_utf8_lossy(&r.stderr)
        );
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn strictly_refuses_unsupported_options_and_area_before_writes() {
    let p = Scratch::new();
    fs::write(p.0.join("existing.png"), b"unchanged").unwrap();
    for unsupported in [
        "--adaptive-error",
        "--lens-radius",
        "--clip",
        "--pose-joint",
        "--water-optics",
        "--shore-foam",
        "--samples",
        "--exr",
    ] {
        p.reject(
            &[
                "trace-progressive",
                "--scene",
                "studio.json",
                "--out",
                "existing.png",
                "--preview-dir",
                "reject",
                unsupported,
            ],
            "unsupported_progressive",
        );
    }
    p.reject(
        &[
            "trace-progressive",
            "--scene",
            "studio.json",
            "--out",
            "existing.png",
            "--preview-dir",
            "reject",
            "--width",
            "1024",
            "--height",
            "257",
        ],
        "progressive_budget",
    );
    p.reject(
        &[
            "trace-progressive",
            "--scene",
            "studio.json",
            "--out",
            "existing.exr",
            "--preview-dir",
            "reject",
        ],
        "output_format",
    );
    p.reject(
        &[
            "trace-progressive",
            "--scene",
            "studio.json",
            "--out",
            "existing.png",
            "--seed",
            "3",
            "--seed",
            "4",
            "--preview-dir",
            "reject",
        ],
        "usage",
    );
    assert_eq!(fs::read(p.0.join("existing.png")).unwrap(), b"unchanged");
    assert!(!p.0.join("reject").exists() && !p.0.join("existing.exr").exists());
}

#[test]
fn refuses_input_and_preview_aliases_without_writes() {
    let p = Scratch::new();
    fs::write(p.0.join("source.png"), STUDIO).unwrap();
    p.reject(
        &[
            "trace-progressive",
            "--scene",
            "./source.png",
            "--out",
            "source.png",
            "--preview-dir",
            "nojob",
        ],
        "output_conflict",
    );
    p.reject(
        &[
            "trace-progressive",
            "--scene",
            "studio.json",
            "--out",
            "final.png",
            "--preview-dir",
            "./final.png",
        ],
        "output_conflict",
    );
    fs::create_dir(p.0.join("occupied")).unwrap();
    fs::write(p.0.join("occupied/0004.png"), b"other").unwrap();
    p.reject(
        &[
            "trace-progressive",
            "--scene",
            "studio.json",
            "--out",
            "final.png",
            "--preview-dir",
            "occupied",
        ],
        "output_conflict",
    );
    #[cfg(unix)]
    {
        fs::hard_link(p.0.join("source.png"), p.0.join("alias.png")).unwrap();
        p.reject(
            &[
                "trace-progressive",
                "--scene",
                "source.png",
                "--out",
                "alias.png",
                "--preview-dir",
                "nojob",
            ],
            "output_conflict",
        );
        assert_eq!(fs::read(p.0.join("alias.png")).unwrap(), STUDIO);
    }
    assert_eq!(fs::read(p.0.join("source.png")).unwrap(), STUDIO);
    assert_eq!(fs::read(p.0.join("occupied/0004.png")).unwrap(), b"other");
    assert!(!p.0.join("nojob").exists() && !p.0.join("final.png").exists());
}
