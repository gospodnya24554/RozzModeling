use serde_json::{json, Value};
use std::{fs, path::PathBuf, process::Command};

struct Sandbox(PathBuf);

impl Sandbox {
    fn new() -> Self {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("rozz-ply-{}-{stamp}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn write(&self, name: &str, bytes: impl AsRef<[u8]>) {
        fs::write(self.0.join(name), bytes).unwrap();
    }

    fn read(&self, name: &str) -> Vec<u8> {
        fs::read(self.0.join(name)).unwrap()
    }

    fn run(&self, args: &[&str], ok: bool) -> Value {
        let r = Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
            .args(args)
            .current_dir(&self.0)
            .output()
            .unwrap();
        assert_eq!(
            r.status.success(),
            ok,
            "{args:?}: {:?}",
            String::from_utf8_lossy(&r.stderr)
        );
        let (doc, empty) = if ok {
            (&r.stdout, &r.stderr)
        } else {
            (&r.stderr, &r.stdout)
        };
        assert!(empty.is_empty());
        serde_json::from_slice(doc).unwrap()
    }

    fn assert_protected(&self, failures: &[(&[&str], &str)]) {
        self.write("keep.PLY", b"sentinel");
        for (args, code) in failures {
            let r = self.run(args, false);
            assert_eq!(r["error"]["code"], *code, "{r}");
            assert_eq!(self.read("keep.PLY"), b"sentinel");
        }
        assert!(!fs::read_dir(&self.0)
            .unwrap()
            .flatten()
            .any(|f| f.file_name().to_string_lossy().ends_with(".tmp")));
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn scene(objects: Vec<Value>) -> Value {
    json!({
        "version":1,
        "camera":{"eye":[2,3,5],"target":[0,0,0],"fov_y_deg":45},
        "light":{"direction":[0,1,0],"color":[1,1,1],"intensity":1},
        "objects":objects,
    })
}

fn triangle(id: &str, uv: bool, normals: bool) -> Value {
    let mut v = json!({"id":id,"position":[0,0,0],
        "material":{"base_color":[1,0,0],"roughness":1,"metallic":0},
        "geometry":{"kind":"mesh","positions":[[0,0,0],[1,0,0],[0,1,0]],"indices":[2,0,1]}});
    if uv {
        v["geometry"]["uv"] = json!([[-0.25, 1.5], [0.0, 0.125], [1.25, -0.125]]);
    }
    if normals {
        v["geometry"]["normals"] = json!([[0.6, 0, 0.8], [0, 0.6, 0.8], [0, 0, 1]]);
    }
    v
}

fn split(bytes: &[u8]) -> (&str, &[u8]) {
    let tag = b"end_header\n";
    let end = bytes.windows(tag.len()).position(|s| s == tag).unwrap() + tag.len();
    (std::str::from_utf8(&bytes[..end]).unwrap(), &bytes[end..])
}

fn f32s(values: &[u8]) -> Vec<f32> {
    let (rows, tail) = values.as_chunks::<4>();
    assert!(tail.is_empty());
    rows.iter().copied().map(f32::from_le_bytes).collect()
}

#[test]
fn ply_binary_export_keeps_world_positions_normals_uv_winding_and_batch_offsets() {
    let project = Sandbox::new();
    let mut second = triangle("second", true, true);
    second["position"] = json!([2, 3, 4]);
    project.write(
        "project.json",
        scene(vec![triangle("first", true, true), second]).to_string(),
    );
    let r = project.run(
        &["export", "--scene", "project.json", "--out", "test.PLY"],
        true,
    );
    assert_eq!(r["format"], "ply");
    assert!(r["warnings"]
        .to_string()
        .to_lowercase()
        .contains("material"));
    let bytes = project.read("test.PLY");
    let (h, data) = split(&bytes);
    assert!(h.starts_with("ply\nformat binary_little_endian 1.0\n"));
    assert!(
        h.contains("element vertex 6\n")
            && h.contains("element face 2\nproperty list uchar int vertex_indices\n")
    );
    assert!(h.contains("property float nx\nproperty float ny\nproperty float nz\n"));
    assert!(h.contains("property float s\nproperty float t\n"));
    assert_eq!(data.len(), 6 * 32 + 2 * 13);
    assert_eq!(&f32s(&data[..32]), &[0., 0., 0., 0.6, 0., 0.8, -0.25, -0.5]);
    assert_eq!(
        &f32s(&data[96..128]),
        &[2., 3., 4., 0.6, 0., 0.8, -0.25, -0.5]
    );
    let face_bytes = &data[192..];
    assert_eq!(
        face_bytes,
        [3, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 3, 5, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0,]
    );
}

#[test]
fn ply_binary_import_keeps_declared_attribute_order_and_singular_indices_alias() {
    let project = Sandbox::new();
    let mut bytes = b"ply\r\nformat binary_little_endian 1.0\r\ncomment fixture\r\nelement vertex 3\r\nproperty float z\r\nproperty float t\r\nproperty float nx\r\nproperty float y\r\nproperty float nz\r\nproperty float x\r\nproperty float ny\r\nproperty float s\r\nelement face 1\r\nproperty list uchar uint vertex_index\r\nend_header\r\n".to_vec();
    for x in [
        0_f32, -0.5, 0.6, 0., 0.8, 0., 0., -0.25, 0., 0.875, 0., 0., 0.8, 1., 0.6, 0., 0., 1.125,
        0., 1., 1., 0., 0., 1.25,
    ] {
        bytes.extend(x.to_le_bytes());
    }
    bytes.extend([3, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]);
    project.write("test.Ply", bytes);
    project.run(
        &["import", "--asset", "test.Ply", "--out", "saved.json"],
        true,
    );
    let doc: Value = serde_json::from_slice(&project.read("saved.json")).unwrap();
    let g = &doc["objects"][0]["geometry"];
    assert_eq!(g["indices"], json!([2, 0, 1]));
    assert_eq!(
        g["positions"],
        json!([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    );
    assert_eq!(
        g["normals"],
        json!([[0.6, 0., 0.8], [0., 0.6, 0.8], [0., 0., 1.]])
    );
    assert_eq!(g["uv"], json!([[-0.25, 1.5], [0., 0.125], [1.25, -0.125]]));
}

const ASCII: &str = "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n1 0 0\n0 1 0\n3 2 0 1\n";

#[test]
fn ply_ascii_roundtrip_does_not_add_an_absent_normal_or_uv() {
    let project = Sandbox::new();
    project.write("test.ply", ASCII);
    let r = project.run(
        &["import", "--asset", "test.ply", "--out", "saved.json"],
        true,
    );
    assert!(r["import"]["warnings"]
        .to_string()
        .to_lowercase()
        .contains("derived"));
    let doc: Value = serde_json::from_slice(&project.read("saved.json")).unwrap();
    let g = &doc["objects"][0]["geometry"];
    assert!(g.get("normals").is_none() && g.get("uv").is_none());
    project.run(
        &["export", "--scene", "saved.json", "--out", "again.ply"],
        true,
    );
    let bytes = project.read("again.ply");
    let (h, data) = split(&bytes);
    assert!(!h.contains("property float n") && !h.contains("property float s"));
    assert_eq!(data.len(), 3 * 12 + 13);
    assert_eq!(data[36..], [3, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]);
}

#[test]
fn ply_rejects_nonrepresentable_or_malformed_inputs_without_touching_output() {
    let project = Sandbox::new();
    project.write("keep.json", b"sentinel");
    for (source, code) in [
        (
            ASCII.replace("element face", "property uchar red\nelement face"),
            "unsupported_ply",
        ),
        (
            ASCII.replace(
                "element vertex",
                "comment TextureFile external.png\nelement vertex",
            ),
            "unsupported_ply",
        ),
        (
            ASCII.replace("element face", "element material 1\nelement face"),
            "unsupported_ply",
        ),
        (
            ASCII.replace("element face", "property float density\nelement face"),
            "unsupported_ply",
        ),
        (
            ASCII.replace(
                "end_header",
                "property list uchar float texcoord\nend_header",
            ),
            "unsupported_ply",
        ),
        (
            // Recognized header with a non-binary, truncated payload.
            ASCII.replace("format ascii", "format binary_big_endian"),
            "invalid_ply",
        ),
        (
            ASCII.replace("format ascii 1.0", "format binary_big_endian 1.1"),
            "unsupported_ply",
        ),
        (ASCII.replace("3 2 0 1", "4 2 0 1 2"), "unsupported_ply"),
        (ASCII.replace("3 2 0 1", "3 -1 0 1"), "invalid_ply"),
        (ASCII.replace("3 2 0 1", "3 3 0 1"), "invalid_ply"),
        (ASCII.replace("1 0 0", "nan 0 0"), "invalid_ply"),
        (ASCII.replace("1 0 0", "1 0"), "invalid_ply"),
        (ASCII.replace("vertex 3", "vertex 262145"), "import_limit"),
        (
            ASCII.replace("property float x", "property float64 x"),
            "unsupported_ply",
        ),
        (
            ASCII.replace("property float x", "property float x\nproperty float x"),
            "invalid_ply",
        ),
        (
            ASCII.replace("property float z", "property float nz"),
            "invalid_ply",
        ),
        (ASCII.replace("3 2 0 1", "3 2 0 1 trailing"), "invalid_ply"),
    ] {
        project.write("bad.ply", source);
        let r = project.run(
            &["import", "--asset", "bad.ply", "--out", "keep.json"],
            false,
        );
        assert_eq!(r["error"]["code"], code, "{r}");
        assert_eq!(project.read("keep.json"), b"sentinel");
    }
}

#[test]
fn ply_export_refuses_mixed_attribute_tables_and_other_commands() {
    let project = Sandbox::new();
    project.write(
        "normal-mix.json",
        scene(vec![
            triangle("first", false, true),
            triangle("second", false, false),
        ])
        .to_string(),
    );
    project.write(
        "uv-mix.json",
        scene(vec![
            triangle("first", true, true),
            triangle("second", false, true),
        ])
        .to_string(),
    );
    project.assert_protected(&[
        (
            &["export", "--scene", "normal-mix.json", "--out", "keep.PLY"],
            "unsupported_ply",
        ),
        (
            &["export", "--scene", "uv-mix.json", "--out", "keep.PLY"],
            "unsupported_ply",
        ),
        (&["export-animation", "--out", "keep.PLY"], "output_format"),
        (&["render", "--out", "keep.PLY"], "output_format"),
    ]);
}

#[test]
fn ply_binary_bounds_truncation_and_schema_fail_atomically() {
    let project = Sandbox::new();
    let mut valid = b"ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n".to_vec();
    let data_start = valid.len();
    for x in [0f32, 0., 0., 1., 0., 0., 0., 1., 0.] {
        valid.extend(x.to_le_bytes());
    }
    valid.extend([3, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0]);
    let mut long_header = valid.clone();
    let comment = format!("comment {}\n", " ".repeat(16 * 1024));
    let after_format = b"ply\nformat binary_little_endian 1.0\n".len();
    long_header.splice(after_format..after_format, comment.bytes());
    let mut trailing = valid.clone();
    trailing.push(0);
    let mut bad_norm_number = valid.clone();
    bad_norm_number[data_start..data_start + 4].copy_from_slice(&f32::INFINITY.to_le_bytes());
    let mut bad_count = valid.clone();
    bad_count[data_start + 36] = 4;
    let mut bad_index = valid.clone();
    bad_index[data_start + 37..data_start + 41].copy_from_slice(&(-1_i32).to_le_bytes());
    project.write("keep.json", b"sentinel");
    for (asset, code) in [
        (&valid[..data_start + 35], "invalid_ply"),
        (&valid[..valid.len() - 1], "invalid_ply"),
        (&trailing, "invalid_ply"),
        (&bad_norm_number, "invalid_ply"),
        (&bad_count, "unsupported_ply"),
        (&bad_index, "invalid_ply"),
        (&long_header, "import_limit"),
    ] {
        project.write("bad.ply", asset);
        let r = project.run(
            &["import", "--asset", "bad.ply", "--out", "keep.json"],
            false,
        );
        assert_eq!(r["error"]["code"], code, "{r}");
        assert_eq!(project.read("keep.json"), b"sentinel");
    }
    assert_eq!(fs::read_dir(&project.0).unwrap().count(), 2);
}

#[test]
fn ply_rebases_world_vertices_only_when_float32_coordinates_are_kept() {
    let project = Sandbox::new();
    let good = ASCII.replace("0 0 0\n1 0 0\n0 1 0", "10000 0 0\n10001 0 0\n10000 1 0");
    project.write("far.ply", good);
    project.run(
        &["import", "--asset", "far.ply", "--out", "saved.json"],
        true,
    );
    let doc: Value = serde_json::from_slice(&project.read("saved.json")).unwrap();
    assert_eq!(doc["objects"][0]["position"], json!([1809., 0., 0.]));
    project.run(
        &["export", "--scene", "saved.json", "--out", "far-again.ply"],
        true,
    );
    let bytes = project.read("far-again.ply");
    let (_, body) = split(&bytes);
    assert_eq!(
        f32s(&body[..36]),
        [10000., 0., 0., 10001., 0., 0., 10000., 1., 0.]
    );

    let quantized = ASCII.replace("0 0 0\n1 0 0\n0 1 0", "0.0001 0 0\n10001 0 0\n10000 1 0");
    project.write("far-lossy.ply", quantized);
    project.write("protected.json", b"sentinel");
    let r = project.run(
        &[
            "import",
            "--asset",
            "far-lossy.ply",
            "--out",
            "protected.json",
        ],
        false,
    );
    assert_eq!(r["error"]["code"], "unsupported_ply");
    assert_eq!(project.read("protected.json"), b"sentinel");
}

#[test]
fn ply_textured_pipeline_requires_glb_and_leaves_new_and_existing_paths_alone() {
    use base64::Engine;
    let project = Sandbox::new();
    let mut pixels = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut pixels, 1, 1);
        encoder.set_color(png::ColorType::Rgb);
        encoder
            .write_header()
            .unwrap()
            .write_image_data(&[241, 14, 8])
            .unwrap();
    }
    let mut plate = triangle("painted", true, true);
    plate["base_color_texture"] = json!({"image":0,"alpha_factor":1.0});
    let mut native = scene(vec![plate]);
    native["images"] = json!([base64::engine::general_purpose::STANDARD.encode(&pixels)]);
    project.write("painted.json", native.to_string());
    project.run(
        &["export", "--scene", "painted.json", "--out", "intact.glb"],
        true,
    );
    let intact = project.read("intact.glb");
    let len = u32::from_le_bytes(intact[12..16].try_into().unwrap()) as usize;
    let desc: Value = serde_json::from_slice(&intact[20..20 + len]).unwrap();
    assert_eq!(desc["images"][0]["mimeType"], "image/png");
    assert_eq!(
        desc["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"],
        0
    );

    project.assert_protected(&[(
        &["export", "--scene", "painted.json", "--out", "keep.PLY"],
        "unsupported_texture_backend",
    )]);
    let r = project.run(
        &["export", "--scene", "painted.json", "--out", "missing.Ply"],
        false,
    );
    assert_eq!(r["error"]["code"], "unsupported_texture_backend");
    assert_eq!(r["error"]["path"], "--out");
    assert!(r["error"]["message"].as_str().unwrap().contains("GLB"));
    assert!(!project.0.join("missing.Ply").exists());
}

#[test]
fn island_ply_becomes_editable_below_the_existing_cap_without_losing_geometry() {
    use base64::Engine;
    let project = Sandbox::new();
    let export = project.run(
        &["export", "--preset", "island", "--out", "island.ply"],
        true,
    );
    assert_eq!(export["geometry"]["vertices"], 36926);
    assert_eq!(export["geometry"]["triangles"], 67896);
    let report = project.run(
        &["import", "--asset", "island.ply", "--out", "editable.json"],
        true,
    );
    assert_eq!(report["import"]["vertices"], 36926);
    assert_eq!(report["import"]["triangles"], 67896);
    let edited = project.read("editable.json");
    assert!(edited.len() <= 48 * 1024 * 1024);
    let doc: Value = serde_json::from_slice(&edited).unwrap();
    assert_eq!(doc["version"], 1);
    let geometry = &doc["objects"][0]["geometry"];
    if geometry["kind"] == "mesh_compact" {
        assert!(geometry.get("uv").is_none());
        let indices = base64::engine::general_purpose::STANDARD
            .decode(
                geometry["indices"]
                    .as_str()
                    .unwrap()
                    .strip_prefix("u16le:")
                    .unwrap(),
            )
            .unwrap();
        let source = project.read("island.ply");
        let (_, body) = split(&source);
        let triangle_table = &body[36926 * 24..];
        for (n, word) in indices.as_chunks::<2>().0.iter().enumerate() {
            let offset = n / 3 * 13 + 1 + n % 3 * 4;
            let expected =
                u32::from_le_bytes(triangle_table[offset..offset + 4].try_into().unwrap());
            assert_eq!(u32::from(u16::from_le_bytes(*word)), expected);
        }
        assert_eq!(indices.len(), 67896 * 6);
    }
    let source = project.read("island.ply");
    project.run(
        &["export", "--scene", "editable.json", "--out", "exact.ply"],
        true,
    );
    assert!(
        project.read("exact.ply") == source,
        "PLY changed after native reopen"
    );
    let id = doc["objects"][0]["id"].as_str().unwrap();
    project.write(
        "same.json",
        json!({"version":1,"commands":[{"op":"modify_object","id":id,"position":[0,0,0]}]})
            .to_string(),
    );
    project.run(
        &[
            "apply",
            "--scene",
            "editable.json",
            "--commands",
            "same.json",
            "--out",
            "resaved.json",
        ],
        true,
    );
    assert!(
        project.read("resaved.json") == edited,
        "canonical save drifted"
    );
}

fn write_padded_scene(project: &Sandbox, name: &str, exact_png_bytes: usize) -> usize {
    use base64::Engine;
    let seed = {
        let mut bytes = Vec::new();
        let mut enc = png::Encoder::new(&mut bytes, 1, 1);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header()
            .unwrap()
            .write_image_data(&[1, 2, 3])
            .unwrap();
        bytes
    };
    let ins = seed.len() - 12;
    let chunk_bytes = exact_png_bytes - seed.len() - 12;
    let mut padded = Vec::with_capacity(exact_png_bytes);
    padded.extend_from_slice(&seed[..ins]);
    padded.extend_from_slice(&(chunk_bytes as u32).to_be_bytes());
    let crc_at = padded.len();
    padded.extend_from_slice(b"tEXtComment\0");
    padded.resize(crc_at + 4 + chunk_bytes, b'x');
    let crc = crc32fast::hash(&padded[crc_at..]);
    padded.extend_from_slice(&crc.to_be_bytes());
    padded.extend_from_slice(&seed[ins..]);
    let scene = json!({
        "version": 1,
        "camera": {"eye": [0.0, 2.0, 6.0], "target": [0.0, 0.0, 0.0], "fov_y_deg": 45.0},
        "light": {"direction": [1.0, 2.0, 3.0], "color": [1.0, 1.0, 1.0], "intensity": 1.0},
        "images": [base64::engine::general_purpose::STANDARD.encode(&padded)],
        "objects": []
    });
    let bytes = serde_json::to_vec(&scene).unwrap();
    let len = bytes.len();
    project.write(name, bytes);
    len
}

#[test]
fn compact_ply_checks_the_final_camera_against_the_exact_project_byte_cap() {
    const MAX_SCENE: usize = 48 * 1024 * 1024;
    let project = Sandbox::new();
    let vertex_count = 58_500u32;
    let natural_faces = vertex_count / 3;
    let points = [
        [0f32, 0., 0., 0., 0., 1.],
        [1., 0., 0., 0., 0., 1.],
        [0., 1., 0., 0., 0., 1.],
    ];
    let build = |faces: u32| {
        let mut data = format!(
            "ply\nformat binary_little_endian 1.0\ncomment Generated by RozzModeling\nelement vertex {vertex_count}\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz\nelement face {faces}\nproperty list uchar int vertex_indices\nend_header\n"
        ).into_bytes();
        for _ in 0..natural_faces {
            for vertex in points {
                data.extend(vertex.into_iter().flat_map(f32::to_le_bytes));
            }
        }
        for face in 0..faces {
            // Extra valid triangles reuse the last three indices, with the
            // same winding. They alter the wire length but not the camera.
            let first = face.min(natural_faces - 1) * 3;
            data.push(3);
            data.extend((first..first + 3).flat_map(u32::to_le_bytes));
        }
        data
    };
    // Measure standalone compact PLY size first, then pad a base scene so
    // appending 28,094 faces lands under MAX_SCENE (compacted) and 28,095+
    // faces overflows with budget_exceeded.
    project.write("exact.ply", build(28_094));
    project.run(
        &["import", "--asset", "exact.ply", "--out", "exact.json"],
        true,
    );
    let exact = project.read("exact.json");
    assert!(exact.len() <= MAX_SCENE);
    project.run(
        &["export", "--scene", "exact.json", "--out", "again.ply"],
        true,
    );
    assert!(project.read("again.ply") == project.read("exact.ply"));

    // 36,200,000 raw PNG bytes base64-encode to ~48.27 MiB, leaving ~2.06 MiB
    // so 28,095 faces (~2.097 MiB compacted) overflows with budget_exceeded.
    let pad_len = write_padded_scene(&project, "pad.json", 36_200_000);
    assert!(pad_len < MAX_SCENE);
    project.write("plus-face.ply", build(28_095));
    project.write("keep.json", b"sentinel");
    for name in ["keep.json", "absent.json"] {
        let r = project.run(
            &[
                "import",
                "--scene",
                "pad.json",
                "--asset",
                "plus-face.ply",
                "--out",
                name,
            ],
            false,
        );
        assert_eq!(r["error"]["code"], "budget_exceeded");
        assert_eq!(r["error"]["path"], "$");
    }
    assert_eq!(project.read("keep.json"), b"sentinel");
    assert!(!project.0.join("absent.json").exists());
    assert!(!fs::read_dir(&project.0)
        .unwrap()
        .flatten()
        .any(|f| f.file_name().to_string_lossy().ends_with(".tmp")));
}

fn ordinary_ply_at_camera_budget(faces: u32, third_x: f32) -> Vec<u8> {
    let mut data = format!(
        "ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face {faces}\nproperty list uchar int vertex_indices\nend_header\n"
    )
    .into_bytes();
    let xyz = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, third_x, 1.0, 0.0];
    data.extend(xyz.into_iter().flat_map(f32::to_le_bytes));
    // Keep the face record bounded. All triangles use the same points and
    // winding. Adding one face appends exactly six bytes to ordinary JSON.
    let triangle = [3, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0];
    data.reserve_exact(faces as usize * triangle.len());
    for _ in 0..faces {
        data.extend_from_slice(&triangle);
    }
    data
}

#[test]
fn ordinary_ply_keeps_preferred_form_at_and_below_the_final_camera_cap() {
    let project = Sandbox::new();
    // Changing only the third vertex X from 0.0 to 0.0625 contributes
    // exactly three JSON bytes, with the same bounds and framing camera.
    for (third_x, bytes) in [(0.0, 2_097_149), (0.0625, 2_097_152)] {
        project.write(
            "profile.ply",
            ordinary_ply_at_camera_budget(349_456, third_x),
        );
        project.run(
            &["import", "--asset", "profile.ply", "--out", "profile.json"],
            true,
        );
        let saved = project.read("profile.json");
        assert_eq!(saved.len(), bytes);
        let result = project.run(&["inspect", "--scene", "profile.json"], true);
        assert_eq!(result["scene"]["objects"][0]["geometry"]["kind"], "mesh");
    }
}

#[test]
fn ordinary_ply_over_final_camera_cap_refuses_when_compact_indices_do_not_fit() {
    let project = Sandbox::new();
    // Leave ~1.99 MiB headroom inside 48 MiB so 349,457 faces (~2.097 MiB)
    // cannot fit even after compaction.
    write_padded_scene(&project, "pad.json", 36_250_000);
    project.write("oversize.ply", ordinary_ply_at_camera_budget(349_457, 0.0));
    project.write("keep.json", b"sentinel");
    // A one-digit face costs six bytes as an array but eight bytes in the
    // existing u16/base64 form. There is no smaller supported encoding here.
    for name in ["keep.json", "missing.json"] {
        let result = project.run(
            &[
                "import",
                "--scene",
                "pad.json",
                "--asset",
                "oversize.ply",
                "--out",
                name,
            ],
            false,
        );
        assert_eq!(result["error"]["code"], "budget_exceeded");
        assert_eq!(result["error"]["path"], "$");
    }
    assert_eq!(project.read("keep.json"), b"sentinel");
    assert!(!project.0.join("missing.json").exists());
    assert!(!fs::read_dir(&project.0)
        .unwrap()
        .flatten()
        .any(|f| f.file_name().to_string_lossy().ends_with(".tmp")));
}

#[test]
fn ordinary_ply_over_final_camera_cap_reopens_after_lossless_compaction() {
    let project = Sandbox::new();
    let faces = 232_956;
    let mut source = format!(
        "ply\nformat binary_little_endian 1.0\nelement vertex 15\nproperty float x\nproperty float y\nproperty float z\nelement face {faces}\nproperty list uchar int vertex_indices\nend_header\n"
    )
    .into_bytes();
    let xyz = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    for _ in 0..5 {
        source.extend(xyz.into_iter().flat_map(f32::to_le_bytes));
    }
    for i in 0..faces {
        // Use every vertex. The last three indices use nine bytes per face
        // in ordinary JSON and eight bytes in the compact encoding.
        let a = 3 * i.min(4);
        source.push(3);
        source.extend((a..a + 3u32).flat_map(u32::to_le_bytes));
    }
    // Leave ~2.09 MiB headroom so ordinary JSON (~2.10 MiB) overflows and
    // triggers lossless compaction to mesh_compact (~1.95 MiB).
    write_padded_scene(&project, "pad.json", 36_180_000);
    project.write("oversize.ply", &source);
    project.run(
        &[
            "import",
            "--scene",
            "pad.json",
            "--asset",
            "oversize.ply",
            "--out",
            "saved.json",
        ],
        true,
    );
    let saved = project.read("saved.json");
    assert!(
        saved.len() <= 48 * 1024 * 1024,
        "unreadable native project: {} bytes",
        saved.len()
    );
    let result = project.run(&["inspect", "--scene", "saved.json"], true);
    let objects = result["scene"]["objects"].as_array().unwrap();
    let mesh = objects.last().unwrap();
    assert_eq!(mesh["geometry"]["kind"], "mesh_compact");
    let mut only = serde_json::from_slice::<Value>(&saved).unwrap();
    only["images"] = json!([]);
    only["objects"] = json!([mesh]);
    project.write("only.json", serde_json::to_vec(&only).unwrap());
    project.run(
        &["export", "--scene", "only.json", "--out", "round.ply"],
        true,
    );
    assert!(
        split(&source).1 == split(&project.read("round.ply")).1,
        "lossless fallback changed the source vertices or index order"
    );
}
