#![cfg(all(target_os = "windows", target_arch = "x86_64"))]

use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

const SCENE: &str = "Панели 画.scene.json";
const PNG: &str = "Краска 画.PNG";
const OUTPUT: &str = "Новый проект.scene.json";
const NEW_PIXELS: &[u8] = &[
    250, 30, 12, 0, 20, 45, 205, 230, 22, 185, 71, 123, 130, 10, 168, 255,
];

struct Work(PathBuf);
impl Work {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("Раздел 2 Paint {}-{n}", std::process::id()));
        fs::create_dir(&p).unwrap();
        Self(p)
    }

    fn bind(&self, command: &str, scene: &Path, id: &str, png: &Path, out: &Path) -> Output {
        Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
            .current_dir(&self.0)
            .args([command, "--scene"])
            .arg(scene)
            .args(["--object", id, "--png"])
            .arg(png)
            .arg("--out")
            .arg(out)
            .output()
            .unwrap()
    }
}
impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn png(color: png::ColorType, values: &[u8]) -> Vec<u8> {
    let mut image = Vec::new();
    {
        let mut writer = png::Encoder::new(&mut image, 2, 2);
        writer.set_depth(png::BitDepth::Eight);
        writer.set_color(color);
        let mut writer = writer.write_header().unwrap();
        writer.write_image_data(values).unwrap();
        writer.finish().unwrap();
    }
    image
}

fn scene(old: &[u8]) -> Value {
    let panel = |id, x| {
        json!({
            "id":id,"position":[x,0,0],
            "geometry":{"kind":"mesh","positions":[[-0.625,-0.75,0],[0.625,-0.75,0],[0.625,0.75,0],[-0.625,0.75,0]],
                        "normals":[[0,0,1],[0,0,1],[0,0,1],[0,0,1]],"indices":[2,0,1,3,0,2],"uv":[[-0.25,1.25],[1.25,1.25],[1.25,-0.25],[-0.25,-0.25]]},
            "material":{"base_color":[0.75,0.5,0.875],"roughness":0.625,"metallic":0.125},
            "base_color_texture":{"image":0,"alpha_factor":0.625,"filter":"linear"},
        })
    };
    json!({"version":1,"camera":{"eye":[0,0,4],"target":[0,0,0],"fov_y_deg":40},
           "light":{"direction":[0,0,1],"color":[1,1,1],"intensity":2},
           "objects":[panel("chosen",-0.8125),panel("sibling",0.8125)],"images":[STANDARD.encode(old)]})
}

fn fixture(w: &Work) -> (Value, Vec<u8>, Vec<u8>) {
    let old = png(
        png::ColorType::Rgb,
        &[40, 190, 130, 180, 90, 60, 40, 130, 180, 220, 200, 30],
    );
    let new = png(png::ColorType::Rgba, NEW_PIXELS);
    let source_scene = scene(&old);
    let text = format!(
        "\u{feff}{}",
        serde_json::to_string_pretty(&source_scene)
            .unwrap()
            .replace('\n', "\r\n")
    );
    fs::write(w.0.join(SCENE), &text).unwrap();
    fs::write(w.0.join(PNG), &new).unwrap();
    (source_scene, text.into_bytes(), new)
}

fn good(output: Output) -> Value {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stderr.is_empty());
    let reply: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(reply["ok"], true);
    reply
}

fn refusal(output: Output, code: &str) -> Value {
    assert!(
        !output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(output.stdout.is_empty());
    let reply: Value = serde_json::from_slice(&output.stderr).unwrap();
    assert_eq!(reply["error"]["code"], code, "{reply}");
    reply
}

#[test]
fn checked_ntfs_texture_is_editable_and_reopens_without_either_source() {
    let w = Work::new();
    let (mut expected, source_bytes, new) = fixture(&w);
    let output_path = w.0.join(OUTPUT);
    let result = good(w.bind(
        "texture-base-color",
        &w.0.join(SCENE),
        "chosen",
        Path::new(PNG),
        &output_path,
    ));
    assert_eq!(result["image"], 1);
    assert_eq!(result["disposition"], "appended");
    assert_eq!(result["alpha_mode"], "opaque");
    assert_eq!(result["embedded_bytes"], new.len());
    assert_eq!(fs::read(w.0.join(SCENE)).unwrap(), source_bytes);
    assert_eq!(fs::read(w.0.join(PNG)).unwrap(), new);
    expected["images"]
        .as_array_mut()
        .unwrap()
        .push(json!(STANDARD.encode(&new)));
    expected["objects"][0]["base_color_texture"]["image"] = json!(1);
    let saved = fs::read(&output_path).unwrap();
    assert_eq!(result["output_bytes"], saved.len());
    let actual: Value = serde_json::from_slice(&saved).unwrap();
    // Rust Value distinguishes integer and float JSON spellings. Compare
    // exact images and texture edges; the full independent CPU reference
    // below also checks the unchanged authored camera/light and geometry.
    assert_eq!(actual["images"], expected["images"]);
    for i in [0, 1] {
        assert_eq!(
            actual["objects"][i]["base_color_texture"],
            expected["objects"][i]["base_color_texture"]
        );
    }
    let independent = w.0.join("Контроль.scene.json");
    fs::write(&independent, serde_json::to_vec(&expected).unwrap()).unwrap();
    let alone = w.0.join("Самостоятельное открытие");
    fs::create_dir(&alone).unwrap();
    let reopened = alone.join("Только сцена.scene.json");
    fs::rename(output_path, &reopened).unwrap();
    fs::remove_file(w.0.join(SCENE)).unwrap();
    fs::remove_file(w.0.join(PNG)).unwrap();
    let draw = |scene: &Path, name: &str| {
        let out = w.0.join(name);
        good(
            Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
                .current_dir(&alone)
                .args(["render", "--scene"])
                .arg(scene)
                .args([
                    "--width",
                    "37",
                    "--height",
                    "35",
                    "--backend",
                    "cpu",
                    "--out",
                ])
                .arg(&out)
                .output()
                .unwrap(),
        );
        fs::read(out).unwrap()
    };
    assert_eq!(
        draw(&reopened, "действительный.png"),
        draw(&independent, "контроль.png")
    );
}

#[test]
fn old_data_roles_protect_the_old_image_during_base_color_edits() {
    let w = Work::new();
    let old = png(
        png::ColorType::Rgb,
        &[128, 128, 255, 158, 96, 230, 144, 155, 241, 111, 125, 249],
    );
    let new = png(png::ColorType::Rgba, NEW_PIXELS);
    fs::write(w.0.join(PNG), &new).unwrap();
    let tangent: Vec<u8> = [-1.0_f32, -0.0, 0.0, -1.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    for (role, data) in [
        ("metallic_roughness_texture", json!({"image":0})),
        (
            "normal_texture",
            json!({"image":0,"scale":0.625,"tangents_f32le":STANDARD.encode(tangent.repeat(4))}),
        ),
    ] {
        let mut fixture = scene(&old);
        fixture["objects"][0]["base_color_texture"]["filter"] = json!("nearest");
        fixture["objects"][0][role] = data.clone();
        fixture["objects"].as_array_mut().unwrap().truncate(1);
        fs::write(w.0.join(SCENE), serde_json::to_vec(&fixture).unwrap()).unwrap();
        let name = format!("new-{role}.scene.json");
        let result = good(w.bind(
            "texture-base-color",
            Path::new(SCENE),
            "chosen",
            Path::new(PNG),
            Path::new(&name),
        ));
        assert_eq!(result["image"], 1, "{role}");
        assert_eq!(result["disposition"], "appended", "{role}");
        let scene: Value = serde_json::from_slice(&fs::read(w.0.join(name)).unwrap()).unwrap();
        assert_eq!(scene["objects"][0][role], data);
        assert_eq!(
            scene["images"],
            json!([STANDARD.encode(&old), STANDARD.encode(&new)])
        );
    }
}

#[test]
fn ntfs_file_and_opaque_scope_guards_never_publish() {
    let w = Work::new();
    let (mut expected, source_bytes, _) = fixture(&w);
    let s = Path::new(SCENE);
    let p = Path::new(PNG);
    let o = Path::new(OUTPUT);
    let mask = w.0.join("Маска.scene.json");
    expected["objects"][0]["base_color_texture"]["filter"] = json!("nearest");
    expected["objects"][0]["base_color_texture"]["alpha_cutoff"] = json!(0.5);
    fs::write(&mask, serde_json::to_vec(&expected).unwrap()).unwrap();
    refusal(
        w.bind("texture-base-color", &mask, "chosen", p, o),
        "base_color_texture_mask",
    );
    let alias = w.0.join("Второе имя.PNG");
    fs::hard_link(w.0.join(p), &alias).unwrap();
    let reply = refusal(
        w.bind("texture-base-color", s, "chosen", &alias, o),
        "input_file_type",
    );
    assert_eq!(reply["error"]["path"], "--png");
    assert!(!w.0.join(o).exists());
    fs::write(w.0.join(o), b"already occupied").unwrap();
    refusal(
        w.bind("texture-base-color", s, "chosen", p, o),
        "output_conflict",
    );
    assert_eq!(fs::read(w.0.join(o)).unwrap(), b"already occupied");
    assert_eq!(fs::read(w.0.join(s)).unwrap(), source_bytes);
    assert_eq!(fs::read_dir(&w.0).unwrap().count(), 5);
}
