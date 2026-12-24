use serde_json::Value;
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

static NEXT: AtomicUsize = AtomicUsize::new(0);

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "rozz-shore-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
            .current_dir(&self.0)
            .args(args)
            .output()
            .unwrap()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn shore_selector_is_reported_only_on_supported_opt_in_trace() {
    let p = Scratch::new();
    let run = |out, flags: &[&str]| {
        let mut args = vec![
            "trace",
            "--preset",
            "island",
            "--water-optics",
            "ocean",
            "--width",
            "20",
            "--height",
            "14",
            "--samples",
            "6",
            "--out",
            out,
        ];
        args.extend_from_slice(flags);
        let r = p.run(&args);
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        serde_json::from_slice::<Value>(&r.stdout).unwrap()
    };
    let clear = run("clear.png", &[]);
    let foam = run("foam.png", &["--shore-foam", "island"]);
    assert!(clear.get("shore_foam").is_none());
    assert_eq!(foam["water_optics"], clear["water_optics"]);
    assert_eq!(foam["shore_foam"]["island"], "island");
    assert_eq!(foam["geometry"], clear["geometry"]);
    assert_eq!(foam["traced_samples"], clear["traced_samples"]);
    assert!(
        foam["tracer_bytes"].as_u64().unwrap() - clear["tracer_bytes"].as_u64().unwrap() < 120_000
    );
}

#[test]
fn invalid_shore_selectors_and_backends_are_atomic() {
    let p = Scratch::new();
    let file = p.0.join("existing.png");
    fs::write(&file, b"previous bytes").unwrap();
    for (args, code) in [
        (
            &["trace", "--shore-foam", "island"][..],
            "unsupported_shore_foam",
        ),
        (
            &[
                "trace",
                "--water-optics",
                "ocean",
                "--shore-foam",
                "missing",
            ],
            "unsupported_shore_foam",
        ),
        (
            &["trace", "--water-optics", "ocean", "--shore-foam", "ocean"],
            "unsupported_shore_foam",
        ),
        (
            &[
                "trace",
                "--water-optics",
                "island",
                "--shore-foam",
                "island",
            ],
            "unsupported_water_optics",
        ),
        (
            &[
                "trace",
                "--water-optics",
                "ocean",
                "--shore-foam",
                "island",
                "--denoise",
            ],
            "unsupported_water_optics",
        ),
        (
            &[
                "trace",
                "--water-optics",
                "ocean",
                "--shore-foam",
                "island",
                "--lens-radius",
                "0.1",
            ],
            "unsupported_water_optics",
        ),
        (&["render", "--shore-foam", "island"], "usage"),
        (
            &["render", "--backend", "gpu", "--shore-foam", "island"],
            "usage",
        ),
        (&["export", "--shore-foam", "island"], "usage"),
    ] {
        for out in ["existing.png", "absent.png"] {
            let mut call = args.to_vec();
            call.extend_from_slice(&["--out", out]);
            let r = p.run(&call);
            assert!(!r.status.success(), "{call:?}");
            let got: Value = serde_json::from_slice(&r.stderr).unwrap();
            assert_eq!(got["error"]["code"], code, "{call:?} {got}");
        }
        assert_eq!(fs::read(&file).unwrap(), b"previous bytes");
        assert!(!p.0.join("absent.png").exists());
    }
}
