#![cfg(all(target_os = "linux", target_arch = "x86_64", feature = "desktop"))]
use serde_json::{json, Value};
use std::fs;
use std::process::Command;

fn run(args: &[&str]) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
        .args(args)
        .env_remove("DISPLAY")
        .output()
        .expect("launch real CLI");
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    serde_json::from_slice::<Value>(&output.stderr).unwrap()["error"].clone()
}

#[test]
fn explicit_height_view_requires_both_paths_and_refuses_other_modes() {
    assert_eq!(
        run(&["window", "--height-atlas", "x.rzhf"])["path"],
        "--scene"
    );
    for extra in ["--out", "--indexed-context", "--preset", "--smoke-frames"] {
        let why = run(&[
            "window",
            "--scene",
            "s.json",
            "--height-atlas",
            "a.rzhf",
            extra,
            "x",
        ]);
        assert_eq!(why["code"], "usage", "{why}");
    }
    let missing = run(&[
        "window",
        "--scene",
        "absent.scene.json",
        "--height-atlas",
        "a.rzhf",
    ]);
    assert_eq!(missing["code"], "atlas_view_source", "{missing}");
}

#[test]
fn preflight_refuses_nonterrain_and_unmatched_full_detail_before_window() {
    let dir = std::env::temp_dir().join(format!("rozz-rzhf-cli-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let scene = dir.join("scene.json");
    let atlas = dir.join("absent.rzhf");
    let args = [
        "window",
        "--scene",
        scene.to_str().unwrap(),
        "--height-atlas",
        atlas.to_str().unwrap(),
    ];
    for geometry in [
        json!({"kind":"box","size":[1.,1.,1.]}),
        json!({"kind":"terrain","seed":1,"min_chunk":[-2,0],"chunks":[3,2],"chunk_size":1.1,"height":3.0,"resolution":32,"lod_pixels":0}),
        json!({"kind":"terrain","seed":1,"min_chunk":[-2,0],"chunks":[3,2],"chunk_size":1.1,"height":3.0,"resolution":16,"lod_pixels":0.5}),
    ] {
        let s = json!({"version":1,"camera":{"eye":[2.,3.,5.],"target":[0.,0.,0.],"fov_y_deg":50.},
            "light":{"direction":[0.5,1.,0.5],"color":[1.,1.,1.],"intensity":2.},
            "objects":[{"id":"ground","position":[0.1,0.,0.],"geometry":geometry,
             "material":{"base_color":[0.2,0.6,0.3],"roughness":0.7,"metallic":0.}}]});
        fs::write(&scene, serde_json::to_vec(&s).unwrap()).unwrap();
        let why = run(&args);
        assert_eq!(why["code"], "atlas_view_scope", "{why}");
    }
    fs::remove_dir_all(&dir).unwrap();
}
