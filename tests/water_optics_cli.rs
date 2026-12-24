use serde_json::{json, Value};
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
            "rozz-water-{}-{}",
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
    fn put(&self, path: &str, data: impl AsRef<[u8]>) {
        fs::write(self.0.join(path), data).unwrap();
    }
    fn read(&self, path: &str) -> Vec<u8> {
        fs::read(self.0.join(path)).unwrap()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn scene(y: f32, wrapped: bool) -> Value {
    let water = json!({"kind":"water","size":7.0,"resolution":8,"amplitude":0});
    let geometry = if wrapped {
        json!({"kind":"modified","source":water,"modifiers":[{"kind":"scale","factors":[1,1,1]}]})
    } else {
        water
    };
    json!({
        "version":1, "camera":{"eye":[-2,y,0],"target":[0,0,0],"fov_y_deg":9},
        "light":{"direction":[1,1,0],"color":[1,1,1],"intensity":0},
        "objects":[
            {"id":"dry","position":[5,0,0],"geometry":{"kind":"box","size":[1,1,1]},
                "material":{"base_color":[0.3,0.3,0.3],"roughness":0.5,"metallic":0}},
            {"id":"sheet","position":[0,0,0],"geometry":geometry,
                "material":{"base_color":[0.03,0.06,0.075],"roughness":0.82,"metallic":0}}
        ]
    })
}

#[test]
fn finite_optics_uses_existing_trace_and_is_only_reported_when_selected() {
    let p = Scratch::new();
    p.put("scene.json", scene(1.3, false).to_string());
    let run = |path, extra: &[&str]| {
        let mut args = vec![
            "trace",
            "--scene",
            "scene.json",
            "--width",
            "11",
            "--height",
            "9",
            "--samples",
            "8",
            "--exr",
            "--out",
            path,
        ];
        args.extend_from_slice(extra);
        let r = p.run(&args);
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        serde_json::from_slice::<Value>(&r.stdout).unwrap()
    };
    let a = run("optical-a.exr", &["--water-optics", "sheet"]);
    let b = run("optical-b.exr", &["--water-optics", "sheet"]);
    let old = run("legacy.exr", &[]);
    assert_eq!(a["water_optics"]["object"], "sheet");
    assert_eq!(a["backend"], "path_trace_cpu");
    assert_eq!(a["traced_samples"], 11 * 9 * 8);
    assert_eq!(a["geometry"], b["geometry"]);
    assert_eq!(a["geometry"], old["geometry"]);
    assert!(old.get("water_optics").is_none());
    assert_eq!(p.read("optical-a.exr"), p.read("optical-b.exr"));
    assert_ne!(p.read("optical-a.exr"), p.read("legacy.exr"));
}

#[test]
fn unsupported_optics_scope_refuses_before_atomic_output() {
    let p = Scratch::new();
    for (name, y, wrapped) in [
        ("above.json", 1.3, false),
        ("at.json", 0.0, false),
        ("under.json", -0.5, false),
        ("wrapped.json", 1.3, true),
    ] {
        p.put(name, scene(y, wrapped).to_string());
    }
    for (command, input, id, tail, code) in [
        (
            "trace",
            "above.json",
            "unknown",
            &[][..],
            "unsupported_water_optics",
        ),
        (
            "trace",
            "above.json",
            "dry",
            &[][..],
            "unsupported_water_optics",
        ),
        (
            "trace",
            "wrapped.json",
            "sheet",
            &[][..],
            "unsupported_water_optics",
        ),
        ("trace", "at.json", "sheet", &[][..], "water_camera"),
        ("trace", "under.json", "sheet", &[][..], "water_camera"),
        (
            "trace",
            "above.json",
            "sheet",
            &["--lens-radius", "0.01"],
            "unsupported_water_optics",
        ),
        (
            "trace",
            "above.json",
            "sheet",
            &["--denoise"],
            "unsupported_water_optics",
        ),
        (
            "trace",
            "above.json",
            "sheet",
            &["--clip", "jaw"],
            "unsupported_water_optics",
        ),
        ("render", "above.json", "sheet", &[][..], "usage"),
        (
            "render",
            "above.json",
            "sheet",
            &["--backend", "gpu"],
            "usage",
        ),
        ("export", "above.json", "sheet", &[][..], "usage"),
    ] {
        p.put("existing.png", b"untouched");
        for out in ["existing.png", "not-created.png"] {
            let mut args = vec![
                command,
                "--scene",
                input,
                "--water-optics",
                id,
                "--out",
                out,
            ];
            args.extend_from_slice(tail);
            let r = p.run(&args);
            assert!(!r.status.success(), "{args:?}");
            let got: Value = serde_json::from_slice(&r.stderr).unwrap();
            assert_eq!(got["error"]["code"], code, "{args:?} {got}");
        }
        assert_eq!(p.read("existing.png"), b"untouched");
        assert!(!p.0.join("not-created.png").exists());
    }
}
