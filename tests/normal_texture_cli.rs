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
        let root =
            std::env::temp_dir().join(format!("Карта нормалей {}-{stamp}", std::process::id()));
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
                "texture-normal",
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

fn old_png() -> Vec<u8> {
    png_bytes(2, 1, png::ColorType::Rgb, &[128, 128, 255, 158, 96, 230])
}

fn next_png() -> Vec<u8> {
    // Asymmetric, non-square, exclusively forward RGB, with deliberately
    // varying alpha. The independent encoder doesn't know about the engine.
    png_bytes(
        3,
        2,
        png::ColorType::Rgba,
        &[
            249, 20, 231, 0, 21, 202, 237, 255, 89, 127, 241, 13, 11, 20, 232, 255, 202, 0, 255, 8,
            64, 255, 230, 63,
        ],
    )
}

fn tangent_bytes() -> Vec<u8> {
    [-1_f32, -0.0, 0.0, -1.0]
        .into_iter()
        .cycle()
        .take(16)
        .flat_map(f32::to_le_bytes)
        .collect()
}

#[test]
fn actual_normal_command_replaces_only_the_png_of_an_authored_tangent_frame() {
    let project = Project::new();
    let mut object = quad("target", 0.);
    let tangents = STANDARD.encode(tangent_bytes());
    object["normal_texture"] = json!({"image": 0, "scale": 0.625, "tangents_f32le": tangents});
    let mut scene = native_scene(vec![object]);
    scene["images"] = json!([STANDARD.encode(old_png())]);
    let original = scene.to_string();
    let map = next_png();
    project.write("original.json", &original);
    project.write("normal.png", &map);
    assert!(!project.0.join("bound.json").exists());
    let receipt = project.texture("original.json", "target", "normal.png", "bound.json", true);
    assert_eq!(receipt["ok"], true);
    assert_eq!(receipt["width"], 3);
    assert_eq!(receipt["height"], 2);
    let output: Value = serde_json::from_slice(&project.read("bound.json")).unwrap();
    let object = &output["objects"][0];
    assert_eq!(
        object["normal_texture"],
        scene["objects"][0]["normal_texture"]
    );
    assert!(object.get("base_color_texture").is_none());
    assert_eq!(
        STANDARD
            .decode(output["images"][0].as_str().unwrap())
            .unwrap(),
        map
    );
    assert_eq!(project.read("original.json"), original.as_bytes());
    assert_eq!(project.read("normal.png"), map);
}

const WIDTH: u32 = 192;
const HEIGHT: u32 = 128;

fn next_png_alpha_only() -> Vec<u8> {
    png_bytes(
        3,
        2,
        png::ColorType::Rgba,
        &[
            249, 20, 231, 255, 21, 202, 237, 0, 89, 127, 241, 207, 11, 20, 232, 9, 202, 0, 255, 1,
            64, 255, 230, 129,
        ],
    )
}

fn changed_forward_rgb() -> Vec<u8> {
    // Blue exactly 128 is forward enough, including at the most oblique texel.
    png_bytes(
        3,
        2,
        png::ColorType::Rgb,
        &[
            91, 239, 128, 191, 26, 231, 183, 101, 227, 222, 193, 194, 89, 250, 231, 248, 56, 210,
        ],
    )
}

fn shared_frame() -> (Value, Vec<u8>) {
    let old = old_png();
    let mut left = quad("target", -0.8125);
    left["base_color_texture"] = json!({"image": 0, "alpha_factor": 0.625});
    left["metallic_roughness_texture"] = json!({"image":0});
    left["normal_texture"] =
        json!({"image": 0, "scale": 0.625, "tangents_f32le": STANDARD.encode(tangent_bytes())});
    let mut right = quad("other-owner", 0.8125);
    right["base_color_texture"] = json!({"image": 0, "alpha_factor": 0.875});
    right["normal_texture"] =
        json!({"image":0, "scale":0.375, "tangents_f32le": STANDARD.encode(tangent_bytes())});
    let mut source = native_scene(vec![left, right]);
    source["light"]["direction"] = json!([0.45, 0.64, 1.0]);
    source["images"] = json!([STANDARD.encode(&old)]);
    (source, old)
}

fn assert_normal_only_changed(before: &Value, mut actual: Value, slot: usize, png: &[u8]) {
    assert_eq!(actual["objects"][0]["normal_texture"]["image"], slot);
    assert_eq!(
        actual["objects"][0]["normal_texture"]["tangents_f32le"],
        before["objects"][0]["normal_texture"]["tangents_f32le"]
    );
    let mut expected = before.clone();
    let current = actual.as_object_mut().unwrap().remove("images").unwrap();
    let mut images = expected.as_object_mut().unwrap().remove("images").unwrap();
    images
        .as_array_mut()
        .unwrap()
        .push(json!(STANDARD.encode(png)));
    assert_eq!(current, images);
    actual["objects"][0]["normal_texture"]["image"] =
        before["objects"][0]["normal_texture"]["image"].clone();
    // Native serialization prints e.g. 0.0 instead of 0; compare numeric
    // fields bitwise within their f32 representation, and encoded tangents
    // separately (including authored -0 and handedness -1).
    assert_eq!(normalize_numbers(actual), normalize_numbers(expected));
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

fn glb_attr_bits(doc: &Value, binary: &[u8], index: &Value, channels: usize) -> Vec<u32> {
    let a = &doc["accessors"][number(index)];
    assert_eq!(a["componentType"], 5126);
    assert_eq!(a["type"], format!("VEC{channels}"));
    let view = &doc["bufferViews"][number(&a["bufferView"])];
    assert_eq!(view["buffer"], 0);
    let step = view["byteStride"].as_u64().unwrap_or((channels * 4) as u64) as usize;
    let start = optional_number(&a["byteOffset"]) + optional_number(&view["byteOffset"]);
    (0..number(&a["count"]))
        .flat_map(|i| {
            let row = start + i * step;
            binary[row..row + channels * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_le_bytes(*w))
        })
        .collect()
}

fn glb_indices(doc: &Value, binary: &[u8], index: &Value) -> Vec<u32> {
    let a = &doc["accessors"][number(index)];
    assert_eq!(a["type"], "SCALAR");
    let view = &doc["bufferViews"][number(&a["bufferView"])];
    assert_eq!(view["buffer"], 0);
    let offset = optional_number(&a["byteOffset"]) + optional_number(&view["byteOffset"]);
    let count = number(&a["count"]);
    match number(&a["componentType"]) {
        5123 => binary[offset..offset + count * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|v| u32::from(u16::from_le_bytes(*v)))
            .collect(),
        5125 => binary[offset..offset + count * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| u32::from_le_bytes(*v))
            .collect(),
        other => panic!("unexpected index component {other}"),
    }
}

#[test]
fn actual_normal_revisions_change_only_target_lighting_and_reopen_with_the_exact_glb_frame() {
    let project = Project::new();
    let (source, old) = shared_frame();
    let original = source.to_string();
    project.write("original.json", &original);
    let assets = [next_png(), next_png_alpha_only(), changed_forward_rgb()];
    assert_ne!(assets[0], assets[1]);
    let untouched = render(&project, "original.json", "original frame.png");
    let mut prev = "original.json".to_owned();
    let mut captures = Vec::new();
    for (i, png) in assets.iter().enumerate() {
        let input = format!("normal source {i}.PnG");
        let out = format!("normal bound {i}.JSON");
        let before = project.read(&prev);
        project.write(&input, png);
        let receipt = project.texture(&prev, "target", &input, &out, true);
        assert_eq!(receipt["command"], "texture-normal");
        assert_eq!(receipt["data_channels"], "linear_rgb_forward");
        assert_eq!(receipt["object"], "target");
        assert_eq!(receipt["image"], 1);
        assert_eq!(
            receipt["disposition"],
            if i == 0 { "appended" } else { "replaced" }
        );
        assert_eq!(receipt["embedded_bytes"], png.len());
        assert_eq!(receipt["width"], 3);
        assert_eq!(receipt["height"], 2);
        let native = project.read(&out);
        assert_eq!(receipt["output_bytes"], native.len());
        let doc = serde_json::from_slice(&native).unwrap();
        assert_normal_only_changed(&source, doc, 1, png);
        assert_eq!(project.read(&prev), before);
        assert_eq!(project.read(&input), *png);
        captures.push(render(&project, &out, &format!("frame {i}.png")));
        prev = out;
    }
    assert_target_changes(&untouched, &captures[0]);
    assert_eq!(
        captures[0], captures[1],
        "raw alpha must not change normal lighting"
    );
    assert_eq!(project.read("frame 0.png"), project.read("frame 1.png"));
    assert_target_changes(&captures[1], &captures[2]);
    assert_eq!(project.read("original.json"), original.as_bytes());

    let isolated = Project::new();
    isolated.write("only native project.json", project.read(&prev));
    for i in 0..assets.len() {
        fs::remove_file(project.0.join(format!("normal source {i}.PnG"))).unwrap();
    }
    assert_eq!(fs::read_dir(&isolated.0).unwrap().count(), 1);
    assert_eq!(
        render(&isolated, "only native project.json", "relocated.png"),
        captures[2]
    );
    assert_eq!(isolated.read("relocated.png"), project.read("frame 2.png"));
    isolated.run(
        &[
            "export",
            "--scene",
            "only native project.json",
            "--out",
            "normal frame.glb",
        ],
        true,
    );
    let blob = isolated.read("normal frame.glb");
    let (glb, body) = glb_sections(&blob);
    assert_eq!(glb["images"].as_array().unwrap().len(), 2);
    assert_eq!(glb["meshes"].as_array().unwrap().len(), 2);
    let tangent_bits: Vec<_> = tangent_bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect();
    for i in 0..2 {
        let primitive = &glb["meshes"][i]["primitives"][0];
        assert_eq!(primitive["mode"], 4);
        let material = &glb["materials"][number(&primitive["material"])];
        let pbr = &material["pbrMetallicRoughness"];
        let normal = &material["normalTexture"];
        let base = &pbr["baseColorTexture"]["index"];
        assert_eq!(glb_texture(&glb, body, base), old);
        assert_eq!(normal["texCoord"], 0);
        if i == 0 {
            assert_ne!(normal["index"], *base);
            assert_eq!(normal["scale"].as_f64(), Some(0.625));
            assert_eq!(glb_texture(&glb, body, &normal["index"]), assets[2]);
            assert_eq!(pbr["metallicRoughnessTexture"]["index"], *base);
        } else {
            assert_eq!(normal["index"], *base);
            assert_eq!(normal["scale"].as_f64(), Some(0.375));
            assert!(pbr.get("metallicRoughnessTexture").is_none());
        }
        assert!(material["alphaMode"].is_null() || material["alphaMode"] == "OPAQUE");
        assert!(material.get("alphaCutoff").is_none());
        let attrs = &primitive["attributes"];
        assert_eq!(
            glb_indices(&glb, body, &primitive["indices"]),
            [2, 0, 1, 3, 0, 2]
        );
        assert_eq!(
            glb_attr_bits(&glb, body, &attrs["TANGENT"], 4),
            tangent_bits
        );
        assert_eq!(
            glb_attr_bits(&glb, body, &attrs["TEXCOORD_0"], 2),
            [-0.25_f32, 1.25, 1.25, 1.25, 1.25, -0.25, -0.25, -0.25].map(f32::to_bits)
        );
        let x = if i == 0 { -0.8125_f32 } else { 0.8125 };
        assert_eq!(
            glb_attr_bits(&glb, body, &attrs["POSITION"], 3),
            [
                x - 0.625,
                -0.75,
                0.,
                x + 0.625,
                -0.75,
                0.,
                x + 0.625,
                0.75,
                0.,
                x - 0.625,
                0.75,
                0.
            ]
            .map(f32::to_bits)
        );
        assert_eq!(
            glb_attr_bits(&glb, body, &attrs["NORMAL"], 3),
            [0_f32, 0., 1., 0., 0., 1., 0., 0., 1., 0., 0., 1.].map(f32::to_bits)
        );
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
fn backward_blue_is_refused_even_when_raw_bytes_already_exist_in_the_base_and_data_roles() {
    let project = Project::new();
    // Only the last texel is backward; its alpha zero must not make it safe.
    let backward = png_bytes(
        2,
        1,
        png::ColorType::Rgba,
        &[23, 236, 128, 255, 190, 17, 127, 0],
    );
    project.write("backward.png", &backward);
    for (name, reused) in [("novel.json", false), ("cached role.json", true)] {
        let mut target = quad("target", 0.);
        target["normal_texture"] =
            json!({"image": 0, "scale": 0.0, "tangents_f32le": STANDARD.encode(tangent_bytes())});
        let mut images = vec![STANDARD.encode(old_png())];
        if reused {
            // The input is already valid and decoded under other roles. It
            // is not already validated as a normal map, and has exact bytes.
            target["base_color_texture"] = json!({"image": 1, "alpha_factor": 0.75});
            target["metallic_roughness_texture"] = json!({"image": 1});
            images.push(STANDARD.encode(&backward));
        }
        let mut source = native_scene(vec![target]);
        source["images"] = json!(images);
        let bytes = source.to_string();
        project.write(name, &bytes);
        let check = project.run(&["inspect", "--scene", name], true);
        assert_eq!(check["ok"], true);
        assert_code(
            project.texture(name, "target", "backward.png", "absent.json", false),
            "unsupported_texture",
            Some("--png"),
        );
        assert!(!project.0.join("absent.json").exists());
        assert_eq!(project.read(name), bytes.as_bytes());
        assert_eq!(project.read("backward.png"), backward);
    }
    assert_eq!(fs::read_dir(&project.0).unwrap().count(), 3);
}

#[test]
fn declared_mask_refuses_only_the_selected_owner_and_missing_frames_do_not_attach() {
    let project = Project::new();
    let (mut source, old) = shared_frame();
    // A declared cutoff of zero keeps every sample but remains a MASK.
    source["objects"][1]["base_color_texture"]["alpha_cutoff"] = json!(0.0);
    let bytes = source.to_string();
    let forward = next_png();
    project.write("original.json", &bytes);
    project.write("identical.png", &old);
    project.write("forward.png", &forward);
    assert_code(
        project.texture(
            "original.json",
            "other-owner",
            "identical.png",
            "absent.json",
            false,
        ),
        "normal_texture_mask",
        Some("objects[1].base_color_texture.alpha_cutoff"),
    );
    assert!(!project.0.join("absent.json").exists());
    project.texture("original.json", "target", "forward.png", "bound.json", true);
    let changed = serde_json::from_slice(&project.read("bound.json")).unwrap();
    assert_normal_only_changed(&source, changed, 1, &forward);
    assert_eq!(project.read("original.json"), bytes.as_bytes());
    assert_eq!(project.read("identical.png"), old);
    assert_eq!(project.read("forward.png"), forward);

    let no_tangents = native_scene(vec![quad("target", 0.)]).to_string();
    project.write("no binding.json", &no_tangents);
    assert_code(
        project.texture(
            "no binding.json",
            "target",
            "forward.png",
            "absent.json",
            false,
        ),
        "normal_texture_target",
        None,
    );
    assert_code(
        project.texture(
            "original.json",
            "Target",
            "unread.png",
            "absent.json",
            false,
        ),
        "unknown_id",
        Some("--object"),
    );
    assert!(!project.0.join("absent.json").exists());
    assert_eq!(project.read("no binding.json"), no_tangents.as_bytes());
}

#[test]
fn caps_corruption_and_occupied_or_aliased_paths_never_publish() {
    #[cfg(target_os = "linux")]
    use std::os::unix::fs::symlink;

    let project = Project::new();
    let (source, _) = shared_frame();
    let original = source.to_string();
    let map = next_png();
    project.write("original.json", &original);
    project.write("forward.png", &map);
    project.write("held.json", b"old valid path reservation");
    #[cfg(target_os = "linux")]
    let link = {
        let link = project.0.join("alias.json");
        symlink("original.json", &link).unwrap();
        link
    };
    fs::hard_link(project.0.join("held.json"), project.0.join("hard.json")).unwrap();
    #[cfg(target_os = "linux")]
    let destinations = ["held.json", "original.json", "alias.json", "hard.json"];
    #[cfg(target_os = "windows")]
    let destinations = ["held.json", "original.json", "hard.json"];
    for dest in destinations {
        assert_code(
            project.texture("original.json", "target", "forward.png", dest, false),
            "output_conflict",
            None,
        );
        assert_eq!(project.read("original.json"), original.as_bytes());
        assert_eq!(project.read("held.json"), b"old valid path reservation");
        assert_eq!(project.read("hard.json"), b"old valid path reservation");
        #[cfg(target_os = "linux")]
        assert_eq!(
            fs::read_link(&link).unwrap(),
            PathBuf::from("original.json")
        );
    }
    #[cfg(target_os = "linux")]
    symlink("forward.png", project.0.join("alias.png")).unwrap();
    // Native Windows symlink creation often needs elevation or Developer
    // Mode. A real second link independently exercises the file-boundary
    // refusal without requiring either; R135 has a privileged reparse test.
    #[cfg(target_os = "windows")]
    fs::hard_link(project.0.join("forward.png"), project.0.join("alias.png")).unwrap();
    assert_code(
        project.texture("original.json", "target", "alias.png", "absent.json", false),
        "input_file_type",
        None,
    );
    let wide = png_bytes(8193, 1, png::ColorType::Rgb, &vec![240; 8193 * 3]);
    let mut oversize = map.clone();
    oversize.resize(64 * 1024 * 1024 + 1, 0);
    for (raw, code) in [
        (&map[..map.len() - 3], "invalid_texture"),
        (wide.as_slice(), "texture_budget"),
        (oversize.as_slice(), "input_too_large"),
    ] {
        project.write("refused.png", raw);
        assert_code(
            project.texture(
                "original.json",
                "target",
                "refused.png",
                "absent.json",
                false,
            ),
            code,
            None,
        );
        assert!(!project.0.join("absent.json").exists());
        assert_eq!(project.read("refused.png"), raw);
    }
    assert_eq!(project.read("original.json"), original.as_bytes());
    assert_eq!(project.read("forward.png"), map);
    assert_eq!(project.read("held.json"), b"old valid path reservation");
    assert_eq!(
        fs::read_dir(&project.0).unwrap().count(),
        if cfg!(target_os = "linux") { 7 } else { 6 }
    );
}
