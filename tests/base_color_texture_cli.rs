#![cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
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
            std::env::temp_dir().join(format!("rozz-base-color-{}-{stamp}", std::process::id()));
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
                "texture-base-color",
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
    png_bytes(
        2,
        2,
        png::ColorType::Rgb,
        &[235, 21, 33, 22, 185, 71, 41, 52, 219, 211, 199, 18],
    )
}

#[test]
fn actual_cli_attaches_png_to_a_direct_native_uv0_mesh() {
    let project = Project::new();
    let source = native_scene(vec![quad("target", 0.)]).to_string();
    let artwork = first_png();
    project.write("original.json", &source);
    project.write("paint.png", &artwork);
    assert!(!project.0.join("painted.json").exists());
    let receipt = project.texture("original.json", "target", "paint.png", "painted.json", true);
    assert_eq!(receipt["ok"], true);
    let result: Value = serde_json::from_slice(&project.read("painted.json")).unwrap();
    let binding = &result["objects"][0]["base_color_texture"];
    assert_eq!(binding["image"], 0);
    assert_eq!(binding["alpha_factor"].as_f64(), Some(1.0));
    assert!(binding.get("alpha_cutoff").is_none());
    assert_eq!(
        STANDARD
            .decode(result["images"][0].as_str().unwrap())
            .unwrap(),
        artwork
    );
    assert_eq!(project.read("original.json"), source.as_bytes());
    assert_eq!(project.read("paint.png"), artwork);
}

const WIDTH: u32 = 192;
const HEIGHT: u32 = 128;

fn successor_png() -> (Vec<u8>, Vec<u8>) {
    // Asymmetric, non-square, with mixed alpha including zero. The same RGB
    // without an alpha channel is an independent opaque-coverage control.
    let rows = [
        [32, 219, 218, 0],
        [238, 29, 173, 255],
        [213, 144, 24, 4],
        [161, 41, 217, 96],
        [181, 236, 51, 255],
        [23, 71, 229, 0],
    ];
    let rgba: Vec<_> = rows.into_iter().flatten().collect();
    let rgb: Vec<_> = rows.into_iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
    (
        png_bytes(3, 2, png::ColorType::Rgba, &rgba),
        png_bytes(3, 2, png::ColorType::Rgb, &rgb),
    )
}

fn shared_scene() -> (Value, [Vec<u8>; 3]) {
    let initial = png_bytes(
        2,
        2,
        png::ColorType::Rgb,
        &[85, 107, 163, 151, 70, 125, 99, 183, 41, 174, 77, 42],
    );
    let normal = png_bytes(2, 1, png::ColorType::Rgb, &[128, 128, 255, 158, 96, 230]);
    let mr = png_bytes(2, 1, png::ColorType::Rgb, &[22, 126, 181, 249, 167, 107]);
    let tangents: Vec<_> = [1.0_f32, 0.0, 0.0, 1.0]
        .into_iter()
        .cycle()
        .take(16)
        .flat_map(f32::to_le_bytes)
        .collect();
    let mut target = quad("target", -0.8125);
    target["base_color_texture"] = json!({"image": 0, "alpha_factor": 0.625});
    target["normal_texture"] =
        json!({"image": 1, "scale": 0.5, "tangents_f32le": STANDARD.encode(tangents)});
    target["metallic_roughness_texture"] = json!({"image": 2});
    let mut sibling = quad("other-owner", 0.8125);
    sibling["base_color_texture"] = json!({"image": 0, "alpha_factor": 0.875});
    let mut scene = native_scene(vec![target, sibling]);
    let original_images = [initial, normal, mr];
    scene["images"] = json!(original_images
        .iter()
        .map(|png| STANDARD.encode(png))
        .collect::<Vec<_>>());
    (scene, original_images)
}

fn f32_bits(value: &Value) -> u32 {
    (value.as_f64().unwrap() as f32).to_bits()
}

fn components(value: &Value) -> Vec<u32> {
    value.as_array().unwrap().iter().map(f32_bits).collect()
}

fn rows(value: &Value) -> Vec<u32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .flat_map(components)
        .collect()
}

fn preserve_authorship(actual: &Value, before: &Value) {
    assert_eq!(actual["version"], before["version"]);
    assert_eq!(
        components(&actual["camera"]["eye"]),
        components(&before["camera"]["eye"])
    );
    assert_eq!(
        components(&actual["camera"]["target"]),
        components(&before["camera"]["target"])
    );
    assert_eq!(
        f32_bits(&actual["camera"]["fov_y_deg"]),
        f32_bits(&before["camera"]["fov_y_deg"])
    );
    assert_eq!(
        components(&actual["light"]["direction"]),
        components(&before["light"]["direction"])
    );
    assert_eq!(
        components(&actual["light"]["color"]),
        components(&before["light"]["color"])
    );
    assert_eq!(
        f32_bits(&actual["light"]["intensity"]),
        f32_bits(&before["light"]["intensity"])
    );
    let a = actual["objects"].as_array().unwrap();
    let b = before["objects"].as_array().unwrap();
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().zip(b) {
        assert_eq!(a["id"], b["id"]);
        assert_eq!(components(&a["position"]), components(&b["position"]));
        let (ga, gb) = (&a["geometry"], &b["geometry"]);
        assert_eq!(ga["kind"], gb["kind"]);
        assert_eq!(ga["indices"], gb["indices"]);
        for attribute in ["positions", "normals", "uv"] {
            assert_eq!(rows(&ga[attribute]), rows(&gb[attribute]), "{attribute}");
        }
        let (ma, mb) = (&a["material"], &b["material"]);
        assert_eq!(components(&ma["base_color"]), components(&mb["base_color"]));
        for factor in ["roughness", "metallic"] {
            assert_eq!(f32_bits(&ma[factor]), f32_bits(&mb[factor]));
        }
        for role in ["normal_texture", "metallic_roughness_texture"] {
            assert_eq!(a.get(role), b.get(role), "{role}");
        }
        let (aa, ab) = (&a["base_color_texture"], &b["base_color_texture"]);
        assert_eq!(f32_bits(&aa["alpha_factor"]), f32_bits(&ab["alpha_factor"]));
        assert_eq!(aa.get("alpha_cutoff"), ab.get("alpha_cutoff"));
    }
}

fn image_bytes(scene: &Value, image: usize) -> Vec<u8> {
    STANDARD
        .decode(scene["images"][image].as_str().unwrap())
        .unwrap()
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

fn only_left_repainted(before: &[u8], after: &[u8]) {
    assert_eq!(before.len(), after.len());
    let changed = before
        .as_chunks::<3>()
        .0
        .iter()
        .zip(after.as_chunks::<3>().0)
        .enumerate()
        .filter_map(|(i, (a, b))| (a != b).then_some(i))
        .collect::<Vec<_>>();
    assert!(changed.len() > 900, "only {} pixels changed", changed.len());
    assert!(changed
        .iter()
        .all(|i| i % (WIDTH as usize) < WIDTH as usize / 2));
    // The counterpart isn't an empty-image equality: at its interior on
    // the same scanline, separate UV texels produce different painted RGB.
    let right = |x: usize| {
        let at = (57 * WIDTH as usize + x) * 3;
        &after[at..at + 3]
    };
    assert_ne!(right(119), right(142));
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
fn two_real_texture_revisions_repaint_only_target_and_export_from_a_standalone_copy() {
    let project = Project::new();
    let (source, original_images) = shared_scene();
    let source_bytes = source.to_string();
    let first = first_png();
    let (second, no_alpha) = successor_png();
    project.write("original.json", &source_bytes);
    project.write("first paint.PnG", &first);
    project.write("second paint.PNG", &second);
    let a = project.texture(
        "original.json",
        "target",
        "first paint.PnG",
        "painted A.json",
        true,
    );
    let b = project.texture(
        "painted A.json",
        "target",
        "second paint.PNG",
        "painted B.JSON",
        true,
    );
    assert_eq!(a["disposition"], "appended");
    assert_eq!(b["disposition"], "replaced");
    for (file, new) in [("painted A.json", &first), ("painted B.JSON", &second)] {
        let doc: Value = serde_json::from_slice(&project.read(file)).unwrap();
        preserve_authorship(&doc, &source);
        assert_eq!(doc["objects"][0]["base_color_texture"]["image"], 3);
        assert_eq!(doc["objects"][1]["base_color_texture"]["image"], 0);
        assert_eq!(doc["images"].as_array().unwrap().len(), 4);
        for (i, old) in original_images.iter().enumerate() {
            assert_eq!(image_bytes(&doc, i), *old);
        }
        assert_eq!(image_bytes(&doc, 3), *new);
    }
    assert_eq!(project.read("original.json"), source_bytes.as_bytes());
    assert_eq!(project.read("first paint.PnG"), first);
    assert_eq!(project.read("second paint.PNG"), second);
    let original_pixels = render(&project, "original.json", "before.png");
    let a_pixels = render(&project, "painted A.json", "first frame.png");
    let b_pixels = render(&project, "painted B.JSON", "second frame.png");
    only_left_repainted(&original_pixels, &a_pixels);
    only_left_repainted(&a_pixels, &b_pixels);
    let mut manually_authored = source.clone();
    manually_authored["images"]
        .as_array_mut()
        .unwrap()
        .push(json!(STANDARD.encode(no_alpha)));
    manually_authored["objects"][0]["base_color_texture"]["image"] = json!(3);
    project.write("opaque RGB control.json", manually_authored.to_string());
    assert_eq!(
        render(&project, "opaque RGB control.json", "opaque control.png"),
        b_pixels
    );

    let isolated = Project::new();
    isolated.write("only native project.json", project.read("painted B.JSON"));
    fs::remove_file(project.0.join("first paint.PnG")).unwrap();
    fs::remove_file(project.0.join("second paint.PNG")).unwrap();
    assert_eq!(fs::read_dir(&isolated.0).unwrap().count(), 1);
    assert_eq!(
        render(&isolated, "only native project.json", "relocated.png"),
        b_pixels
    );
    assert_eq!(
        isolated.read("relocated.png"),
        project.read("second frame.png")
    );
    isolated.run(
        &[
            "export",
            "--scene",
            "only native project.json",
            "--out",
            "relocated.glb",
        ],
        true,
    );
    let bytes = isolated.read("relocated.glb");
    let (glb, body) = glb_sections(&bytes);
    assert_eq!(glb["meshes"].as_array().unwrap().len(), 2);
    assert_eq!(glb["images"].as_array().unwrap().len(), 4);
    for (i, (active, alpha)) in [(&second, 0.625_f32), (&original_images[0], 0.875)]
        .into_iter()
        .enumerate()
    {
        let primitive = &glb["meshes"][i]["primitives"][0];
        assert_eq!(primitive["mode"], 4);
        let mat = &glb["materials"][number(&primitive["material"])];
        assert!(mat["alphaMode"].is_null() || mat["alphaMode"] == "OPAQUE");
        assert!(mat.get("alphaCutoff").is_none());
        let pbr = &mat["pbrMetallicRoughness"];
        assert_eq!(
            components(&pbr["baseColorFactor"]),
            [0.75, 0.5, 0.875, alpha].map(f32::to_bits)
        );
        assert_eq!(f32_bits(&pbr["roughnessFactor"]), 0.625_f32.to_bits());
        assert_eq!(f32_bits(&pbr["metallicFactor"]), 0.125_f32.to_bits());
        assert_eq!(
            glb_texture(&glb, body, &pbr["baseColorTexture"]["index"]),
            active.as_slice()
        );
        assert_eq!(
            glb_indices(&glb, body, &primitive["indices"]),
            [2, 0, 1, 3, 0, 2]
        );
        let attributes = &primitive["attributes"];
        assert_eq!(
            glb_attr_bits(&glb, body, &attributes["TEXCOORD_0"], 2),
            [-0.25_f32, 1.25, 1.25, 1.25, 1.25, -0.25, -0.25, -0.25].map(f32::to_bits)
        );
        let x = if i == 0 { -0.8125_f32 } else { 0.8125_f32 };
        assert_eq!(
            glb_attr_bits(&glb, body, &attributes["POSITION"], 3),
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
            glb_attr_bits(&glb, body, &attributes["NORMAL"], 3),
            [0_f32, 0., 1., 0., 0., 1., 0., 0., 1., 0., 0., 1.].map(f32::to_bits)
        );
        if i == 0 {
            assert_eq!(
                glb_texture(&glb, body, &mat["normalTexture"]["index"]),
                original_images[1]
            );
            assert_eq!(
                glb_texture(&glb, body, &pbr["metallicRoughnessTexture"]["index"]),
                original_images[2]
            );
            assert_eq!(f32_bits(&mat["normalTexture"]["scale"]), 0.5_f32.to_bits());
            assert_eq!(
                glb_attr_bits(&glb, body, &attributes["TANGENT"], 4),
                [1_f32, 0., 0., 1., 1., 0., 0., 1., 1., 0., 0., 1., 1., 0., 0., 1.]
                    .map(f32::to_bits)
            );
        } else {
            assert!(mat.get("normalTexture").is_none());
            assert!(pbr.get("metallicRoughnessTexture").is_none());
        }
    }
}

#[test]
fn actual_cli_reuses_raw_bytes_stably_without_orphan_pruning_or_clobbering_own_data_role() {
    let project = Project::new();
    let old = first_png();
    let (fresh, _) = successor_png();
    project.write("incoming.png", &fresh);
    // When current already matches, keep its exact slot. Otherwise find the
    // first identical raw resource, even if the old slot could be replaced.
    let cases = [
        (
            "current",
            2,
            vec![&old, &fresh, &fresh],
            false,
            2,
            "unchanged",
        ),
        ("lowest", 0, vec![&old, &fresh, &fresh], false, 1, "reused"),
        ("own-data", 0, vec![&old], true, 1, "appended"),
    ];
    for (name, old_index, mut table, use_as_mr, new_index, action) in cases {
        let mut target = quad("target", 0.);
        target["base_color_texture"] = json!({"image": old_index, "alpha_factor": 0.625});
        if use_as_mr {
            target["metallic_roughness_texture"] = json!({"image": 0});
        }
        let mut source = native_scene(vec![target]);
        source["images"] = json!(table
            .iter()
            .map(|png| STANDARD.encode(png))
            .collect::<Vec<_>>());
        let bytes = source.to_string();
        let input = format!("{name} before.json");
        let latest = format!("{name} after.json");
        project.write(&input, &bytes);
        let reported = project.texture(&input, "target", "incoming.png", &latest, true);
        assert_eq!(reported["command"], "texture-base-color");
        assert_eq!(reported["object"], "target");
        assert_eq!(reported["disposition"], action);
        assert_eq!(reported["image"], new_index);
        assert_eq!(reported["width"], 3);
        assert_eq!(reported["height"], 2);
        assert_eq!(reported["embedded_bytes"], fresh.len());
        assert_eq!(reported["alpha_mode"], "opaque");
        let raw = project.read(&latest);
        assert_eq!(reported["output_bytes"], raw.len());
        let doc: Value = serde_json::from_slice(&raw).unwrap();
        preserve_authorship(&doc, &source);
        assert_eq!(doc["objects"][0]["base_color_texture"]["image"], new_index);
        if use_as_mr {
            table.push(&fresh);
        }
        assert_eq!(doc["images"].as_array().unwrap().len(), table.len());
        for (i, png) in table.into_iter().enumerate() {
            assert_eq!(image_bytes(&doc, i), *png);
        }
        assert_eq!(project.read(&input), bytes.as_bytes());
        assert_eq!(project.read("incoming.png"), fresh);
    }
}

fn assert_code(report: Value, expected: &str) {
    assert_eq!(report["ok"], false, "{report}");
    assert_eq!(report["error"]["code"], expected, "{report}");
    assert!(report["error"]["path"].is_string(), "{report}");
}

#[test]
fn invalid_png_size_or_target_never_makes_a_ready_native_file() {
    let project = Project::new();
    let source = native_scene(vec![quad("target", 0.)]);
    let raw = source.to_string();
    project.write("source.json", &raw);
    let art = first_png();
    project.write("ready.png", &art);

    let mut bad_crc = art.clone();
    let start = bad_crc
        .windows(4)
        .position(|bytes| bytes == b"IDAT")
        .unwrap();
    let idat_bytes = u32::from_be_bytes(bad_crc[start - 4..start].try_into().unwrap()) as usize;
    bad_crc[start + 4 + idat_bytes] ^= 1;
    let mut trailing = art.clone();
    trailing.push(0);
    let too_wide = png_bytes(8193, 1, png::ColorType::Rgb, &vec![37; 8193 * 3]);
    let grayscale = png_bytes(2, 1, png::ColorType::Grayscale, &[41, 207]);
    let mut oversize = art.clone();
    oversize.resize(64 * 1024 * 1024 + 1, 0);
    for (bad, expected) in [
        (bad_crc, "invalid_texture"),
        (trailing, "invalid_texture"),
        (art[..art.len() - 3].to_vec(), "invalid_texture"),
        (too_wide, "texture_budget"),
        (grayscale, "unsupported_texture"),
        (oversize, "input_too_large"),
    ] {
        project.write("bad.png", &bad);
        assert_code(
            project.texture("source.json", "target", "bad.png", "absent.json", false),
            expected,
        );
        assert!(!project.0.join("absent.json").exists());
        assert_eq!(project.read("bad.png"), bad);
        assert_eq!(project.read("source.json"), raw.as_bytes());
    }
    let mut no_uv = quad("target", 0.);
    no_uv["geometry"].as_object_mut().unwrap().remove("uv");
    let mut masked = quad("target", 0.);
    masked["base_color_texture"] = json!({"image": 0, "alpha_factor": 0.75, "alpha_cutoff": 0.5});
    let mut masked = native_scene(vec![masked]);
    masked["images"] = json!([STANDARD.encode(&art)]);
    let mut primitive = quad("target", 0.);
    primitive["geometry"] = json!({"kind": "box", "size": [1, 1, 1]});
    for (native, object, image, expected) in [
        (source, "Target", "missing.png", "unknown_id"),
        (
            native_scene(vec![no_uv]),
            "target",
            "missing.png",
            "base_color_texture_target",
        ),
        (
            native_scene(vec![primitive]),
            "target",
            "missing.png",
            "base_color_texture_target",
        ),
        (masked, "target", "ready.png", "base_color_texture_mask"),
    ] {
        let guard = native.to_string();
        project.write("bad target.json", &guard);
        assert_code(
            project.texture("bad target.json", object, image, "absent.json", false),
            expected,
        );
        assert!(!project.0.join("absent.json").exists());
        assert_eq!(project.read("bad target.json"), guard.as_bytes());
        assert_eq!(project.read("ready.png"), art);
    }
    assert_eq!(fs::read_dir(&project.0).unwrap().count(), 4);
}

#[test]
fn occupied_destination_and_nonregular_or_aliased_inputs_are_never_replaced() {
    use std::os::unix::fs::symlink;

    let project = Project::new();
    let source = native_scene(vec![quad("target", 0.)]).to_string();
    let art = first_png();
    project.write("source.json", &source);
    project.write("source.png", &art);
    project.write("already.json", b"keep the old project");
    let link = project.0.join("alias.json");
    let hard = project.0.join("hard.json");
    symlink("source.json", &link).unwrap();
    fs::hard_link(project.0.join("already.json"), &hard).unwrap();
    for out in ["source.json", "already.json", "alias.json", "hard.json"] {
        assert_code(
            project.texture("source.json", "target", "source.png", out, false),
            "output_conflict",
        );
        assert_eq!(project.read("source.json"), source.as_bytes());
        assert_eq!(project.read("source.png"), art);
        assert_eq!(project.read("already.json"), b"keep the old project");
        assert_eq!(project.read("hard.json"), b"keep the old project");
        assert_eq!(fs::read_link(&link).unwrap(), PathBuf::from("source.json"));
    }
    symlink("source.png", project.0.join("linked.png")).unwrap();
    fs::create_dir(project.0.join("directory.png")).unwrap();
    fs::hard_link(
        project.0.join("source.png"),
        project.0.join("hard linked.png"),
    )
    .unwrap();
    for image in ["linked.png", "directory.png", "hard linked.png"] {
        assert_code(
            project.texture("source.json", "target", image, "absent.json", false),
            "input_file_type",
        );
        assert!(!project.0.join("absent.json").exists());
        assert_eq!(project.read("source.png"), art);
    }
    assert_eq!(fs::read_dir(&project.0).unwrap().count(), 8);
}

#[test]
fn actual_color_cli_distinguishes_literal_hyphen_ids_from_help() {
    let project = Project::new();
    project.write("color.png", first_png());
    for id in ["-h", "--help", "--version"] {
        let native = native_scene(vec![quad(id, 0.)]).to_string();
        let input = format!("source {id}.json");
        let output = format!("new {id}.json");
        project.write(&input, &native);
        let receipt = project.texture(&input, id, "color.png", &output, true);
        assert_eq!(receipt["object"], id);
        let doc: Value = serde_json::from_slice(&project.read(&output)).unwrap();
        assert_eq!(doc["objects"][0]["id"], id);
        assert_eq!(doc["objects"][0]["base_color_texture"]["image"], 0);
        assert_eq!(project.read(&input), native.as_bytes());
    }
    let help = Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
        .args(["texture-base-color", "--help"])
        .output()
        .unwrap();
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("texture-base-color --scene"));
}
