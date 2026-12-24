#![cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]

use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Scratch {
    fn new() -> Self {
        let time = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("rozz-pack-cli-{}-{time}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn run(&self, args: &[&str]) -> Value {
        let reply = Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
            .args(args)
            .current_dir(&self.0)
            .output()
            .unwrap();
        assert!(
            reply.status.success() && reply.stderr.is_empty(),
            "{args:?}: {}",
            String::from_utf8_lossy(&reply.stderr)
        );
        serde_json::from_slice(&reply.stdout).unwrap()
    }
}

#[test]
fn actual_pack_cli_produces_a_tile_catalog_the_actual_reader_can_open() {
    let scratch = Scratch::new();
    let source = include_bytes!("fixtures/indexed-pack-native.scene.json");
    fs::write(scratch.0.join("source mesh.JSON"), source).unwrap();
    let response = scratch.run(&[
        "pack-indexed",
        "--scene",
        "source mesh.JSON",
        "--out",
        "new archive.RzIm",
    ]);
    assert_eq!(response["profile"], "RZIMT1");
    assert_eq!(response["tiles"], 2);
    assert_eq!(response["vertices"], 7);
    assert_eq!(response["triangles"], 3);
    let bytes = fs::read(scratch.0.join("new archive.RzIm")).unwrap();
    assert_eq!(bytes.len(), 396);
    assert_eq!(&bytes[..8], b"RZIMT1\0\0");
    let world_first = [-0.75_f32, 0.125, -0.5, 0.6, 0.0, 0.8].map(f32::to_le_bytes);
    assert_eq!(&bytes[192..216], world_first.as_flattened());

    let scene: Value = serde_json::from_slice(source).unwrap();
    let route = json!({"version":1,"light": scene["light"],"visits":[
        {"camera":scene["camera"],"tiles":[0,1]}
    ]});
    fs::write(scratch.0.join("route.json"), route.to_string()).unwrap();
    let read = scratch.run(&[
        "render-indexed",
        "--atlas",
        "new archive.RzIm",
        "--route",
        "route.json",
        "--out",
        "frame.png",
    ]);
    assert_eq!(read["frames"][0]["vertices"], 7);
    assert_eq!(read["frames"][0]["triangles"], 3);
    assert_eq!(
        read["atlas"]["read_ranges"],
        json!([[0, 64], [64, 128], [192, 84], [276, 120]])
    );
    assert_eq!(
        &fs::read(scratch.0.join("frame.png")).unwrap()[..8],
        b"\x89PNG\r\n\x1a\n"
    );
    let extracted = scratch.run(&[
        "extract-indexed",
        "--atlas",
        "new archive.RzIm",
        "--route",
        "route.json",
        "--visit",
        "0",
        "--out",
        "selected.Scene.JSON",
    ]);
    assert_eq!(extracted["visit"], 0);
    assert_eq!(extracted["tiles"], json!([0, 1]));
    assert_eq!(
        extracted["atlas"]["read_ranges"],
        read["atlas"]["read_ranges"]
    );
    let selected_bytes = fs::read(scratch.0.join("selected.Scene.JSON")).unwrap();
    let selected: Value = serde_json::from_slice(&selected_bytes).unwrap();
    assert_eq!(
        selected["camera"],
        json!({
            "eye":[2.,2.,4.], "target":[0.,0.5,0.], "fov_y_deg":40.
        })
    );
    assert_eq!(
        selected["light"],
        json!({
            "direction":[0.2,0.8,0.3], "color":[1.,1.,1.], "intensity":2.
        })
    );
    assert_eq!(selected["objects"].as_array().unwrap().len(), 2);

    for args in [
        &[
            "pack-indexed",
            "--scene",
            "source mesh.JSON",
            "--out",
            "new archive.RzIm",
        ][..],
        &[
            "extract-indexed",
            "--atlas",
            "new archive.RzIm",
            "--route",
            "route.json",
            "--visit",
            "0",
            "--out",
            "selected.Scene.JSON",
        ],
    ] {
        let reply = Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
            .args(args)
            .current_dir(&scratch.0)
            .output()
            .unwrap();
        assert!(
            !reply.status.success() && reply.stdout.is_empty(),
            "{args:?}"
        );
        let err: Value = serde_json::from_slice(&reply.stderr).unwrap();
        assert_eq!(err["error"]["code"], "output_conflict", "{err}");
    }
    assert_eq!(fs::read(scratch.0.join("new archive.RzIm")).unwrap(), bytes);
    assert_eq!(
        fs::read(scratch.0.join("selected.Scene.JSON")).unwrap(),
        selected_bytes
    );
    assert_eq!(
        fs::read(scratch.0.join("source mesh.JSON")).unwrap(),
        source
    );
}

#[test]
fn rzhf1_pack_reads_only_the_requested_window_and_preserves_input() {
    let scratch = Scratch::new();
    let atlas = include_bytes!("../examples/person-place-bo.rzhf");
    let shot: Value =
        serde_json::from_slice(include_bytes!("../examples/person-place-bo.shot.json")).unwrap();
    let mut scene = shot["scene"].clone();
    scene["objects"] = json!([scene["objects"][1]]);
    fs::write(
        scratch.0.join("terrain.json"),
        serde_json::to_vec(&scene).unwrap(),
    )
    .unwrap();
    fs::write(scratch.0.join("signed atlas.rzhf"), atlas).unwrap();
    let response = scratch.run(&[
        "pack-indexed",
        "--scene",
        "terrain.json",
        "--height-atlas",
        "signed atlas.rzhf",
        "--out",
        "selected.rzim",
    ]);
    assert_eq!(response["terrain_window"]["min_chunk"], json!([-2, -1]));
    assert_eq!(response["terrain_window"]["chunks"], json!([4, 3]));
    assert_eq!(response["tiles"], 12);
    assert_eq!(response["vertices"], 12 * 17 * 17);
    assert_eq!(response["triangles"], 12 * 16 * 16 * 2);
    assert_eq!(response["height_atlas"]["file_bytes"], atlas.len());
    let read = response["height_atlas"]["logical_bytes"].as_u64().unwrap();
    assert!(read > 64 && read < atlas.len() as u64);
    assert_eq!(
        fs::read(scratch.0.join("signed atlas.rzhf")).unwrap(),
        atlas
    );
}
