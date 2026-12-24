#![cfg(any(
    all(
        target_os = "linux",
        target_arch = "x86_64",
        target_pointer_width = "64"
    ),
    all(target_os = "windows", target_arch = "x86_64")
))]

use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

struct Project(PathBuf);

impl Project {
    fn new() -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("Карта MR {}-{stamp}", std::process::id()));
        fs::create_dir(&root).unwrap();
        Self(root)
    }

    fn write(&self, name: &str, bytes: impl AsRef<[u8]>) {
        fs::write(self.0.join(name), bytes).unwrap();
    }

    fn read(&self, name: &str) -> Vec<u8> {
        fs::read(self.0.join(name)).unwrap()
    }

    fn run(&self, args: &[&str], success: bool) -> Value {
        let out = Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
            .args(args)
            .current_dir(&self.0)
            .output()
            .unwrap();
        assert_eq!(
            out.status.success(),
            success,
            "{args:?}: stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let (body, other) = if success {
            (&out.stdout, &out.stderr)
        } else {
            (&out.stderr, &out.stdout)
        };
        assert!(other.is_empty());
        serde_json::from_slice(body).unwrap()
    }

    fn texture(&self, scene: &str, id: &str, png: &str, out: &str, success: bool) -> Value {
        self.run(
            &[
                "texture-metallic-roughness",
                "--scene",
                scene,
                "--object",
                id,
                "--png",
                png,
                "--out",
                out,
            ],
            success,
        )
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn native_scene(objects: Vec<Value>) -> Value {
    json!({
        "version": 1,
        "camera": {"eye": [0, 0, 4], "target": [0, 0, 0], "fov_y_deg": 40},
        "light": {"direction": [0, 0, 1], "color": [1, 1, 1], "intensity": 2},
        "objects": objects,
    })
}

fn quad(id: &str, x: f32) -> Value {
    json!({
        "id": id, "position": [x, 0, 0],
        "geometry": {
            "kind": "mesh",
            "positions": [[-0.625,-0.75,0],[0.625,-0.75,0],[0.625,0.75,0],[-0.625,0.75,0]],
            "normals": [[0,0,1],[0,0,1],[0,0,1],[0,0,1]],
            "indices": [2,0,1,3,0,2],
            "uv": [[-0.25,1.25],[1.25,1.25],[1.25,-0.25],[-0.25,-0.25]],
        },
        "material": {"base_color": [0.75,0.5,0.875], "roughness":0.625, "metallic":0.125},
    })
}

fn png_bytes(w: u32, h: u32, color: png::ColorType, pixels: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::new();
    let mut encoder = png::Encoder::new(&mut bytes, w, h);
    encoder.set_color(color);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(pixels).unwrap();
    writer.finish().unwrap();
    bytes
}

fn first_png() -> Vec<u8> {
    // Distinct unused R/A and used G/B bytes, with a non-square UV0 texture.
    png_bytes(
        3,
        2,
        png::ColorType::Rgba,
        &[
            249, 20, 231, 0, 21, 202, 37, 255, 89, 127, 127, 13, 11, 20, 232, 255, 202, 0, 255, 8,
            64, 255, 0, 63,
        ],
    )
}

#[test]
fn actual_cli_attaches_png_as_raw_metallic_roughness_to_a_direct_uv0_mesh() {
    let project = Project::new();
    let source = native_scene(vec![quad("target", 0.)]).to_string();
    let map = first_png();
    project.write("original.json", &source);
    project.write("roughness-metallic.png", &map);
    assert!(!project.0.join("bound.json").exists());
    let receipt = project.texture(
        "original.json",
        "target",
        "roughness-metallic.png",
        "bound.json",
        true,
    );
    assert_eq!(receipt["ok"], true);
    assert_eq!(receipt["width"], 3);
    assert_eq!(receipt["height"], 2);
    let output: Value = serde_json::from_slice(&project.read("bound.json")).unwrap();
    let object = &output["objects"][0];
    assert_eq!(object["metallic_roughness_texture"]["image"], 0);
    assert!(object.get("base_color_texture").is_none());
    assert_eq!(
        STANDARD
            .decode(output["images"][0].as_str().unwrap())
            .unwrap(),
        map
    );
    assert_eq!(project.read("original.json"), source.as_bytes());
    assert_eq!(project.read("roughness-metallic.png"), map);
}

const WIDTH: u32 = 192;
const HEIGHT: u32 = 128;
const ROUGH: f32 = 0.75;
const METAL: f32 = 0.875;

fn raw_data(green: u8, blue: u8, alternate_ra: bool) -> Vec<u8> {
    let rows = if alternate_ra {
        [
            (249, 253),
            (9, 0),
            (111, 2),
            (43, 61),
            (255, 17),
            (207, 240),
        ]
    } else {
        [(3, 0), (204, 255), (15, 13), (114, 255), (192, 8), (57, 63)]
    };
    let raw: Vec<_> = rows
        .into_iter()
        .flat_map(|(r, a)| [r, green, blue, a])
        .collect();
    png_bytes(3, 2, png::ColorType::Rgba, &raw)
}

fn seeded_scene() -> (Value, [Vec<u8>; 2]) {
    let old = first_png();
    let normal = png_bytes(2, 1, png::ColorType::Rgb, &[128, 128, 255, 158, 96, 230]);
    let tangent: Vec<_> = [1_f32, 0., 0., 1.]
        .into_iter()
        .cycle()
        .take(16)
        .flat_map(f32::to_le_bytes)
        .collect();
    let mut left = quad("target", -0.8125);
    left["base_color_texture"] = json!({"image": 0, "alpha_factor": 0.625});
    left["normal_texture"] =
        json!({"image": 1, "scale": 0.5, "tangents_f32le": STANDARD.encode(tangent)});
    left["metallic_roughness_texture"] = json!({"image": 0});
    left["material"]["roughness"] = json!(ROUGH);
    left["material"]["metallic"] = json!(METAL);
    let mut right = quad("other-owner", 0.8125);
    right["base_color_texture"] = json!({"image": 0, "alpha_factor": 0.875});
    right["metallic_roughness_texture"] = json!({"image": 0});
    let mut doc = native_scene(vec![left, right]);
    doc["light"]["direction"] = json!([0.26, 0.12, 1.0]);
    doc["images"] = json!([STANDARD.encode(&old), STANDARD.encode(&normal)]);
    (doc, [old, normal])
}

fn normalize_numbers(value: Value) -> Value {
    match value {
        Value::Number(v) => json!((v.as_f64().unwrap() as f32).to_bits()),
        Value::Array(values) => Value::Array(values.into_iter().map(normalize_numbers).collect()),
        Value::Object(object) => Value::Object(
            object
                .into_iter()
                .map(|(key, value)| (key, normalize_numbers(value)))
                .collect(),
        ),
        v => v,
    }
}

fn only_expected_binding_changed(before: &Value, mut actual: Value, slot: usize, png: &[u8]) {
    assert_eq!(
        actual["objects"][0]["metallic_roughness_texture"],
        json!({"image": slot})
    );
    let mut expected = before.clone();
    let removed = actual.as_object_mut().unwrap().remove("images").unwrap();
    let mut expected_images = expected.as_object_mut().unwrap().remove("images").unwrap();
    expected_images
        .as_array_mut()
        .unwrap()
        .push(json!(STANDARD.encode(png)));
    assert_eq!(removed, expected_images);
    actual["objects"][0]["metallic_roughness_texture"] =
        before["objects"][0]["metallic_roughness_texture"].clone();
    // Native JSON can print 0.0 rather than the authored 0. Compare exactly
    // in the native f32 domain, with structure, arrays and all strings intact.
    assert_eq!(normalize_numbers(actual), normalize_numbers(expected));
}

fn assert_target_changes(before: &[u8], after: &[u8]) {
    let changed = before
        .as_chunks::<3>()
        .0
        .iter()
        .zip(after.as_chunks::<3>().0)
        .enumerate()
        .filter_map(|(i, (a, b))| (a != b).then_some(i))
        .collect::<Vec<_>>();
    assert!(
        changed.len() > 900,
        "only {} different pixels",
        changed.len()
    );
    assert!(changed
        .iter()
        .all(|i| i % (WIDTH as usize) < WIDTH as usize / 2));
    let right = |x: usize| {
        let at = (57 * WIDTH as usize + x) * 3;
        &after[at..at + 3]
    };
    assert_ne!(right(119), right(142));
}

fn render(project: &Project, scene: &str, png: &str) -> Vec<u8> {
    let w = WIDTH.to_string();
    let h = HEIGHT.to_string();
    project.run(
        &[
            "render",
            "--scene",
            scene,
            "--backend",
            "cpu",
            "--width",
            &w,
            "--height",
            &h,
            "--out",
            png,
        ],
        true,
    );
    let blob = project.read(png);
    let mut reader = png::Decoder::new(blob.as_slice()).read_info().unwrap();
    let mut pixels = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut pixels).unwrap();
    assert_eq!((info.width, info.height), (WIDTH, HEIGHT));
    assert_eq!(
        (info.color_type, info.bit_depth),
        (png::ColorType::Rgb, png::BitDepth::Eight)
    );
    assert_eq!(info.buffer_size(), (WIDTH * HEIGHT * 3) as usize);
    pixels.truncate(info.buffer_size());
    pixels
}

fn number(value: &Value) -> usize {
    value.as_u64().unwrap() as usize
}

fn optional_number(value: &Value) -> usize {
    value.as_u64().unwrap_or(0) as usize
}

fn glb_sections(bytes: &[u8]) -> (Value, &[u8]) {
    let word = |at| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
    assert_eq!(&bytes[..4], b"glTF");
    assert_eq!(word(4), 2);
    assert_eq!(word(8), bytes.len());
    assert_eq!(&bytes[16..20], b"JSON");
    let end = 20 + word(12);
    assert_eq!(&bytes[end + 4..end + 8], b"BIN\0");
    assert_eq!(bytes.len(), end + 8 + word(end));
    let doc: Value = serde_json::from_slice(&bytes[20..end]).unwrap();
    assert!(doc["buffers"][0].get("uri").is_none());
    (doc, &bytes[end + 8..])
}

fn glb_texture<'a>(doc: &Value, binary: &'a [u8], index: &Value) -> &'a [u8] {
    let texture = &doc["textures"][number(index)];
    let image = &doc["images"][number(&texture["source"])];
    assert_eq!(image["mimeType"], "image/png");
    assert!(image.get("uri").is_none());
    let sampler = &doc["samplers"][number(&texture["sampler"])];
    for (key, value) in [
        ("magFilter", 9728),
        ("minFilter", 9728),
        ("wrapS", 10497),
        ("wrapT", 10497),
    ] {
        assert_eq!(sampler[key], value);
    }
    let view = &doc["bufferViews"][number(&image["bufferView"])];
    assert_eq!(view["buffer"], 0);
    let offset = optional_number(&view["byteOffset"]);
    &binary[offset..offset + number(&view["byteLength"])]
}

#[test]
fn actual_metallic_roughness_revisions_match_scalar_factors_and_ignore_red_alpha() {
    let project = Project::new();
    let (source, old_assets) = seeded_scene();
    let original = source.to_string();
    project.write("original.json", &original);
    let states = [
        (52, 184, false),
        (52, 184, true),
        (214, 184, false),
        (214, 37, false),
    ];
    let assets: Vec<_> = states
        .into_iter()
        .map(|(g, b, ra)| raw_data(g, b, ra))
        .collect();
    assert_ne!(assets[0], assets[1]);
    let mut prev = "original.json".to_owned();
    let mut captures = Vec::new();
    for (i, ((g, b, _), png)) in states.into_iter().zip(&assets).enumerate() {
        let source_png = format!("new data {i}.PnG");
        let out = format!("mapped {i}.JSON");
        let prev_bytes = project.read(&prev);
        project.write(&source_png, png);
        let receipt = project.texture(&prev, "target", &source_png, &out, true);
        assert_eq!(receipt["command"], "texture-metallic-roughness");
        assert_eq!(receipt["data_channels"], "linear_gb");
        assert_eq!(receipt["object"], "target");
        assert_eq!(receipt["image"], 2);
        assert_eq!(
            receipt["disposition"],
            if i == 0 { "appended" } else { "replaced" }
        );
        assert_eq!(receipt["embedded_bytes"], png.len());
        let native = project.read(&out);
        assert_eq!(receipt["output_bytes"], native.len());
        only_expected_binding_changed(&source, serde_json::from_slice(&native).unwrap(), 2, png);
        assert_eq!(project.read(&prev), prev_bytes);
        assert_eq!(project.read(&source_png), *png);
        let frame = render(&project, &out, &format!("mapped {i}.png"));
        if i != 1 {
            // No data map on the target. Author the predicted linear scalar
            // roughness/metallic directly, retaining base/normal and sibling
            // data maps separately. All chosen roughness values clear 0.045.
            let mut scalar = source.clone();
            let target = scalar["objects"][0].as_object_mut().unwrap();
            target.remove("metallic_roughness_texture");
            let roughness = ROUGH * (f32::from(g) / 255.0);
            let metallic = METAL * (f32::from(b) / 255.0);
            assert!(roughness > 0.045);
            target.get_mut("material").unwrap()["roughness"] = json!(roughness);
            target.get_mut("material").unwrap()["metallic"] = json!(metallic);
            let control = format!("independent scalar {i}.json");
            project.write(&control, scalar.to_string());
            let expected = render(&project, &control, &format!("scalar {i}.png"));
            assert_eq!(
                frame, expected,
                "G={g}, B={b} must act only as linear scalar factors"
            );
        }
        prev = out;
        captures.push(frame);
    }
    let original_pixels = render(&project, "original.json", "original frame.png");
    assert_target_changes(&original_pixels, &captures[0]);
    assert_eq!(
        captures[0], captures[1],
        "changing only R/A cannot shade as MR"
    );
    assert_eq!(project.read("mapped 0.png"), project.read("mapped 1.png"));
    assert_target_changes(&captures[1], &captures[2]); // G only
    assert_target_changes(&captures[2], &captures[3]); // B only
    assert_eq!(project.read("original.json"), original.as_bytes());

    let isolated = Project::new();
    isolated.write("only native.json", project.read(&prev));
    for i in 0..assets.len() {
        fs::remove_file(project.0.join(format!("new data {i}.PnG"))).unwrap();
    }
    assert_eq!(fs::read_dir(&isolated.0).unwrap().count(), 1);
    assert_eq!(
        render(&isolated, "only native.json", "moved.png"),
        captures[3]
    );
    assert_eq!(isolated.read("moved.png"), project.read("mapped 3.png"));
    isolated.run(
        &[
            "export",
            "--scene",
            "only native.json",
            "--out",
            "independent.glb",
        ],
        true,
    );
    let blob = isolated.read("independent.glb");
    let (glb, body) = glb_sections(&blob);
    assert_eq!(glb["images"].as_array().unwrap().len(), 3);
    assert_eq!(glb["meshes"].as_array().unwrap().len(), 2);
    for i in 0..2 {
        let primitive = &glb["meshes"][i]["primitives"][0];
        assert!(primitive["attributes"]["TEXCOORD_0"].is_number());
        let material = &glb["materials"][number(&primitive["material"])];
        assert!(material["alphaMode"].is_null() || material["alphaMode"] == "OPAQUE");
        let pbr = &material["pbrMetallicRoughness"];
        let color = &pbr["baseColorTexture"]["index"];
        let data = &pbr["metallicRoughnessTexture"]["index"];
        assert_eq!(pbr["metallicRoughnessTexture"]["texCoord"], 0);
        assert_eq!(glb_texture(&glb, body, color), old_assets[0]);
        if i == 0 {
            assert_ne!(color, data);
            assert_eq!(glb_texture(&glb, body, data), assets[3]);
            assert_eq!(
                glb_texture(&glb, body, &material["normalTexture"]["index"]),
                old_assets[1]
            );
            assert_eq!(pbr["roughnessFactor"].as_f64(), Some(f64::from(ROUGH)));
            assert_eq!(pbr["metallicFactor"].as_f64(), Some(f64::from(METAL)));
            assert_eq!(pbr["baseColorFactor"], json!([0.75, 0.5, 0.875, 0.625]));
        } else {
            assert_eq!(color, data);
            assert_eq!(glb_texture(&glb, body, data), old_assets[0]);
            assert!(material.get("normalTexture").is_none());
        }
    }
}

fn assert_code(report: Value, code: &str, path: Option<&str>) {
    assert_eq!(report["ok"], false, "{report}");
    assert_eq!(report["error"]["code"], code, "{report}");
    if let Some(path) = path {
        assert_eq!(report["error"]["path"], path, "{report}");
    }
}

#[test]
fn a_declared_zero_cutoff_blocks_only_that_owner_and_zero_roughness_is_preserved() {
    let project = Project::new();
    let initial = first_png();
    let fresh = raw_data(219, 39, false);
    let mut selected = quad("--help", -0.8125);
    selected["material"]["roughness"] = json!(0.0);
    selected["metallic_roughness_texture"] = json!({"image": 0});
    let mut neighbor = quad("mask", 0.8125);
    neighbor["base_color_texture"] = json!({"image": 0, "alpha_factor": 0.75, "alpha_cutoff": 0.0});
    let mut source = native_scene(vec![selected, neighbor]);
    source["images"] = json!([STANDARD.encode(&initial)]);
    let before = source.to_string();
    project.write("original.json", &before);
    project.write("same.png", &initial);
    project.write("different.png", &fresh);
    // Cutoff zero keeps every sample; the declared binding mode nevertheless
    // disqualifies this one selected object, even for an identical image.
    assert_code(
        project.texture("original.json", "mask", "same.png", "absent.json", false),
        "metallic_roughness_texture_mask",
        Some("objects[1].base_color_texture.alpha_cutoff"),
    );
    assert!(!project.0.join("absent.json").exists());
    assert_eq!(project.read("original.json"), before.as_bytes());
    let receipt = project.texture(
        "original.json",
        "--help",
        "different.png",
        "bound.json",
        true,
    );
    assert_eq!(receipt["object"], "--help");
    assert_eq!(receipt["disposition"], "appended");
    let output: Value = serde_json::from_slice(&project.read("bound.json")).unwrap();
    only_expected_binding_changed(&source, output.clone(), 1, &fresh);
    assert_eq!(
        output["objects"][0]["material"]["roughness"].as_f64(),
        Some(0.0)
    );
    let painted = render(&project, "bound.json", "visible.png");
    assert!(painted
        .as_chunks::<3>()
        .0
        .iter()
        .any(|p| p != &painted[..3]));
    assert_eq!(project.read("original.json"), before.as_bytes());
    assert_eq!(project.read("same.png"), initial);
    assert_eq!(project.read("different.png"), fresh);
}

#[test]
fn metallic_roughness_refusals_leave_inputs_and_occupied_outputs_untouched() {
    let project = Project::new();
    let source = native_scene(vec![quad("target", 0.)]);
    let original = source.to_string();
    let image = first_png();
    project.write("original.json", &original);
    project.write("data.png", &image);
    project.write("existing.json", b"already occupied");
    assert_code(
        project.texture(
            "original.json",
            "target",
            "data.png",
            "existing.json",
            false,
        ),
        "output_conflict",
        None,
    );
    assert_code(
        project.texture(
            "original.json",
            "Target",
            "missing.png",
            "absent.json",
            false,
        ),
        "unknown_id",
        Some("--object"),
    );
    let mut missing_uv = source;
    missing_uv["objects"][0]["geometry"]
        .as_object_mut()
        .unwrap()
        .remove("uv");
    let missing_uv_bytes = missing_uv.to_string();
    project.write("no UV.json", &missing_uv_bytes);
    assert_code(
        project.texture("no UV.json", "target", "missing.png", "absent.json", false),
        "metallic_roughness_texture_target",
        Some("objects[0].geometry"),
    );
    let corrupt = &image[..image.len() - 3];
    project.write("truncated.png", corrupt);
    assert_code(
        project.texture(
            "original.json",
            "target",
            "truncated.png",
            "absent.json",
            false,
        ),
        "invalid_texture",
        Some("--png"),
    );
    assert!(!project.0.join("absent.json").exists());
    assert_eq!(project.read("existing.json"), b"already occupied");
    assert_eq!(project.read("original.json"), original.as_bytes());
    assert_eq!(project.read("no UV.json"), missing_uv_bytes.as_bytes());
    assert_eq!(project.read("data.png"), image);
    assert_eq!(project.read("truncated.png"), corrupt);
    assert_eq!(fs::read_dir(&project.0).unwrap().count(), 5);
}
