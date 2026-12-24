use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};
use std::{fs, path::PathBuf, process::Command};

struct Project(PathBuf);

impl Project {
    fn new(label: &str) -> Self {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!(
            "rozz-compact-{label}-{}-{stamp}",
            std::process::id()
        ));
        fs::create_dir(&base).unwrap();
        Self(base)
    }

    fn write(&self, name: &str, data: impl AsRef<[u8]>) {
        fs::write(self.0.join(name), data).unwrap();
    }

    fn read(&self, name: &str) -> Vec<u8> {
        fs::read(self.0.join(name)).unwrap()
    }

    fn run(&self, args: &[&str], success: bool) -> Value {
        let result = Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
            .current_dir(&self.0)
            .args(args)
            .output()
            .unwrap();
        assert_eq!(
            result.status.success(),
            success,
            "{args:?}: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert!((if success {
            &result.stderr
        } else {
            &result.stdout
        })
        .is_empty());
        serde_json::from_slice(if success {
            &result.stdout
        } else {
            &result.stderr
        })
        .unwrap()
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn no_op(p: &Project) {
    p.write(
        "same.json",
        json!({"version":1,"commands":[{"op":"modify_object","id":"sample","position":[0,0,0]}]})
            .to_string(),
    );
}

fn f32_le(values: Vec<f32>) -> String {
    STANDARD.encode(
        values
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>(),
    )
}

fn native(geometry: Value) -> Value {
    json!({
        "version": 1,
        "camera":{"eye":[2,3,5],"target":[0,0,0],"fov_y_deg":45},
        "light":{"direction":[0,1,0],"color":[1,1,1],"intensity":1},
        "objects":[{"id":"sample","position":[0,0,0],
            "material":{"base_color":[0.4,0.5,0.6],"roughness":0.8,"metallic":0},
            "geometry":geometry}]
    })
}

fn tri(kind: &str, indices: Value) -> Value {
    native(json!({
        "kind":kind,
        "positions":f32_le(vec![0.,0.,0.,1.,0.,0.,0.,1.,0.]),
        "normals":f32_le([0.,0.,1.].repeat(3)),
        "indices":indices,
        "uv":[[0.,0.],[1.,0.],[0.,1.]]
    }))
}

#[test]
fn packed_index_formats_keep_old_arrays_and_both_use_identical_geometry() {
    let p = Project::new("old-array");
    let old = tri("mesh_packed", json!([2, 0, 1]));
    p.write("old.json", old.to_string());
    no_op(&p);
    p.run(
        &[
            "apply",
            "--scene",
            "old.json",
            "--commands",
            "same.json",
            "--out",
            "older-resaved.json",
        ],
        true,
    );
    let legacy: Value = serde_json::from_slice(&p.read("older-resaved.json")).unwrap();
    assert_eq!(legacy["objects"][0]["geometry"]["kind"], "mesh_packed");
    assert_eq!(
        legacy["objects"][0]["geometry"]["indices"],
        json!([2, 0, 1])
    );
    let compact = tri("mesh_compact", json!("u16le:AgAAAAEA"));
    p.write("compact.json", compact.to_string());
    for name in ["old", "compact"] {
        p.run(
            &[
                "export",
                "--scene",
                &format!("{name}.json"),
                "--out",
                &format!("{name}.glb"),
            ],
            true,
        );
        p.run(
            &[
                "export",
                "--scene",
                &format!("{name}.json"),
                "--out",
                &format!("{name}.ply"),
            ],
            true,
        );
    }
    assert!(p.read("old.ply") == p.read("compact.ply"));
    assert!(p.read("old.glb") == p.read("compact.glb"));
}

#[test]
fn wide_index_values_are_accepted_in_canonical_u32_and_never_truncated() {
    let p = Project::new("wide-indices");
    let vertices = [0., 0., 0., 1., 0., 0., 0., 1., 0.].repeat(21846);
    let raw = (0..65538u32).flat_map(u32::to_le_bytes).collect::<Vec<_>>();
    let doc = native(json!({
        "kind":"mesh_compact",
        "positions":f32_le(vertices),
        "indices": format!("u32le:{}",STANDARD.encode(raw)),
    }));
    p.write("wide.json", doc.to_string());
    let r = p.run(
        &["export", "--scene", "wide.json", "--out", "wide.ply"],
        true,
    );
    assert_eq!(r["geometry"]["vertices"], 65538);
    let data = p.read("wide.ply");
    let end = data.windows(11).position(|d| d == b"end_header\n").unwrap() + 11;
    let header = std::str::from_utf8(&data[..end]).unwrap();
    assert!(!header.contains("property float nx"));
    assert_eq!(
        &data[data.len() - 13..],
        &[3, 255, 255, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0]
    );
    no_op(&p);
    let saved = p.run(
        &[
            "apply",
            "--scene",
            "wide.json",
            "--commands",
            "same.json",
            "--out",
            "wide-again.json",
        ],
        true,
    );
    assert!(saved["output_bytes"].as_u64().unwrap() <= 2 * 1024 * 1024);
    let round: Value = serde_json::from_slice(&p.read("wide-again.json")).unwrap();
    assert_eq!(
        round["objects"][0]["geometry"]["indices"],
        doc["objects"][0]["geometry"]["indices"]
    );
}

#[test]
fn malformed_or_aliased_compact_indices_never_replace_a_destination() {
    let p = Project::new("bad-index");
    p.write("existing.ply", b"sentinel");
    let wide_small = [0u32, 1, 2]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>();
    let wide_outside = [0u32, 1, 262144]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>();
    for indices in [
        json!("u16:AgAAAAEA"),
        json!("U16LE:AgAAAAEA"),
        json!("u16le:AgAAAAEA="),
        json!("u16le:AgA="),
        json!("u16le:AgAAAAE"),
        json!("u16le:AgAAAE==="),
        json!("u16le:AgAA\nAAEA"),
        json!("u16le:"),
        json!("AgAAAAEA"),
        json!([2, 0, 1]),
        json!(format!("u32le:{}", STANDARD.encode(&wide_small))),
        json!(format!("u32le:{}", STANDARD.encode(&wide_outside))),
    ] {
        p.write("failed.json", tri("mesh_compact", indices).to_string());
        let r = p.run(
            &["export", "--scene", "failed.json", "--out", "existing.ply"],
            false,
        );
        assert_eq!(r["error"]["code"], "invalid_json", "{r}");
        assert_eq!(p.read("existing.ply"), b"sentinel");
    }
    p.write(
        "failed.json",
        tri("mesh_compact", json!("u16le:AAAAAAIA")).to_string(),
    );
    let bad = p.run(
        &[
            "export",
            "--scene",
            "failed.json",
            "--out",
            "not-created.ply",
        ],
        false,
    );
    assert_eq!(bad["error"]["code"], "invalid_mesh", "{bad}");
    assert!(!p.0.join("not-created.ply").exists());
}

#[test]
fn compact_index_wire_does_not_change_embedded_png_or_uv0() {
    let p = Project::new("paint");
    let mut png_data = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut png_data, 2, 1);
        encoder.set_color(png::ColorType::Rgb);
        encoder
            .write_header()
            .unwrap()
            .write_image_data(&[201, 43, 20, 13, 173, 62])
            .unwrap();
    }
    for (name, mut doc) in [
        ("old", tri("mesh_packed", json!([2, 0, 1]))),
        ("new", tri("mesh_compact", json!("u16le:AgAAAAEA"))),
    ] {
        doc["images"] = json!([STANDARD.encode(&png_data)]);
        doc["objects"][0]["base_color_texture"] = json!({"image":0,"alpha_factor":1.0});
        p.write(&format!("{name}.json"), doc.to_string());
        p.run(
            &[
                "export",
                "--scene",
                &format!("{name}.json"),
                "--out",
                &format!("{name}.glb"),
            ],
            true,
        );
        p.run(
            &[
                "render",
                "--scene",
                &format!("{name}.json"),
                "--width",
                "32",
                "--height",
                "32",
                "--out",
                &format!("{name}.png"),
            ],
            true,
        );
    }
    let glb = p.read("new.glb");
    assert_eq!(glb, p.read("old.glb"));
    assert_eq!(p.read("new.png"), p.read("old.png"));
    let len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let desc: Value = serde_json::from_slice(&glb[20..20 + len]).unwrap();
    assert_eq!(desc["images"][0]["mimeType"], "image/png");
    assert!(desc["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"].is_number());
}
