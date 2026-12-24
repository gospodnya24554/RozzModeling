use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

const MIME: &str = "data:application/gltf-buffer;base64,";
const OCTET: &str = "data:application/octet-stream;base64,";

struct Project(PathBuf);
impl Project {
    fn new(tag: &str) -> Self {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
        let path = std::env::temp_dir().join(format!(
            "rozz-gltf-{tag}-{}-{}",
            std::process::id(),
            now.as_nanos()
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn write(&self, path: &str, bytes: impl AsRef<[u8]>) {
        fs::write(self.0.join(path), bytes).unwrap();
    }

    fn write_json(&self, path: &str, v: &Value) {
        self.write(path, serde_json::to_vec(v).unwrap());
    }

    fn bytes(&self, path: &str) -> Vec<u8> {
        fs::read(self.0.join(path)).unwrap()
    }

    fn run(&self, args: &[&str], ok: bool) -> Value {
        let out = Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
            .current_dir(&self.0)
            .args(args)
            .output()
            .unwrap();
        assert_eq!(
            out.status.success(),
            ok,
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let (data, empty) = if ok {
            (out.stdout, out.stderr)
        } else {
            (out.stderr, out.stdout)
        };
        assert!(empty.is_empty());
        let report: Value = serde_json::from_slice(&data).unwrap();
        assert_eq!(report["ok"], ok);
        report
    }

    fn import(&self, asset: &str, out: &str) -> Value {
        self.run(&["import", "--asset", asset, "--out", out], true)
    }

    fn export(&self, scene: &str, out: &str) -> Value {
        self.run(&["export", "--scene", scene, "--out", out], true)
    }

    fn reject(&self, args: &[&str], filename: &str, code: &str) {
        let mut command = args.to_vec();
        command.extend(["--out", filename]);
        for exists in [false, true] {
            let path = self.0.join(filename);
            if exists {
                self.write(filename, b"unchanged existing file");
            }
            let before = fs::read_dir(&self.0).unwrap().count();
            let out = self.run(&command, false);
            assert_eq!(out["error"]["code"], code, "{out}");
            assert_eq!(fs::read_dir(&self.0).unwrap().count(), before);
            if exists {
                assert_eq!(self.bytes(filename), b"unchanged existing file");
                fs::remove_file(path).unwrap();
            } else {
                assert!(!path.exists());
            }
        }
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn fixture() -> (Value, Vec<u8>) {
    let mut image = Vec::new();
    {
        let mut p = png::Encoder::new(&mut image, 2, 2);
        p.set_color(png::ColorType::Rgb);
        p.set_depth(png::BitDepth::Eight);
        let mut p = p.write_header().unwrap();
        p.write_image_data(&[255, 23, 11, 4, 218, 35, 19, 14, 199, 224, 202, 13])
            .unwrap();
        p.finish().unwrap();
    }
    let positions: [f32; 9] = [0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let normals: [f32; 9] = [0.6, 0.0, 0.8, 0.6, 0.0, 0.8, 0.6, 0.0, 0.8];
    let uv: [f32; 6] = [0.04, 0.06, 0.95, 0.12, 0.25, 0.94];
    let mut bytes: Vec<u8> = positions
        .into_iter()
        .chain(normals)
        .chain(uv)
        .flat_map(f32::to_le_bytes)
        .collect();
    bytes.extend([0u16, 1, 2].into_iter().flat_map(u16::to_le_bytes));
    bytes.resize(104, 0);
    bytes.extend_from_slice(&image);
    let doc = json!({
        "asset":{"version":"2.0"},
        "scene":0,
        "scenes":[{"nodes":[0]}],
        "nodes":[{"mesh":0}],
        "meshes":[{"name":"asymmetric","primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2},"indices":3,"material":0}]}],
        "accessors":[
            {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[2,1,0]},
            {"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"},
            {"bufferView":2,"componentType":5126,"count":3,"type":"VEC2"},
            {"bufferView":3,"componentType":5123,"count":3,"type":"SCALAR"}
        ],
        "buffers":[{"byteLength":bytes.len()}],
        "bufferViews":[
            {"buffer":0,"byteOffset":0,"byteLength":36,"target":34962},
            {"buffer":0,"byteOffset":36,"byteLength":36,"target":34962},
            {"buffer":0,"byteOffset":72,"byteLength":24,"target":34962},
            {"buffer":0,"byteOffset":96,"byteLength":6,"target":34963},
            {"buffer":0,"byteOffset":104,"byteLength":image.len()}
        ],
        "materials":[{"pbrMetallicRoughness":{"baseColorFactor":[0.75,0.875,0.5,1.0],"baseColorTexture":{"index":0},"roughnessFactor":0.5,"metallicFactor":0.0}}],
        "textures":[{"source":0,"sampler":0}],
        "samplers":[{"minFilter":9728,"magFilter":9728,"wrapS":10497,"wrapT":10497}],
        "images":[{"mimeType":"image/png","bufferView":4}]
    });
    (doc, bytes)
}

fn glb(doc: &Value, bin: &[u8]) -> Vec<u8> {
    let mut json = serde_json::to_vec(doc).unwrap();
    json.resize(json.len().next_multiple_of(4), b' ');
    let end = bin.len().next_multiple_of(4);
    let mut out = b"glTF\x02\0\0\0".to_vec();
    out.extend_from_slice(&((28 + json.len() + end) as u32).to_le_bytes());
    out.extend_from_slice(&(json.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json);
    out.extend_from_slice(&(end as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(bin);
    out.resize(28 + json.len() + end, 0);
    out
}

#[test]
fn independent_text_inputs_preserve_authored_uv_normals_and_png() {
    let project = Project::new("import");
    let (mut doc, bin) = fixture();
    project.write("binary.glb", glb(&doc, &bin));
    project.import("binary.glb", "reference.json");
    let reference = project.bytes("reference.json");
    // Canonical base64 and legal escaped JSON both carry the same data URI.
    for (mime, escape) in [(MIME, false), (OCTET, true)] {
        doc["buffers"][0]["uri"] = json!(format!("{mime}{}", STANDARD.encode(&bin)));
        let mut text = serde_json::to_string(&doc).unwrap();
        if escape {
            text = text.replace("application/", "application\\/");
        }
        project.write("asset.GlTF", text);
        let report = project.import("asset.GlTF", "text.json");
        assert_eq!(report["import"]["triangles"], 1);
        assert_eq!(report["import"]["vertices"], 3);
        assert_eq!(project.bytes("text.json"), reference);
        let loaded: Value = serde_json::from_slice(&reference).unwrap();
        let geometry = &loaded["objects"][0]["geometry"];
        assert_eq!(geometry["normals"][0], json!([0.6, 0.0, 0.8]));
        assert_eq!(geometry["uv"][2], json!([0.25, 0.94]));
        assert_eq!(loaded["images"].as_array().unwrap().len(), 1);
    }
}

#[test]
fn exported_text_and_binary_contain_identical_geometry_and_texture_assets() {
    let project = Project::new("export");
    let (doc, bin) = fixture();
    project.write("source.glb", glb(&doc, &bin));
    project.import("source.glb", "source.json");
    let report = project.export("source.json", "mesh.GlTF");
    project.export("source.json", "mesh.GlB");
    project.export("source.json", "no-suffix");
    let binary = project.bytes("mesh.GlB");
    assert_eq!(binary, project.bytes("no-suffix"));
    let text = project.bytes("mesh.GlTF");
    assert_eq!(
        text.len(),
        report["output_bytes"].as_u64().unwrap() as usize
    );
    let mut text: Value = serde_json::from_slice(&text).unwrap();
    assert_eq!(text["asset"]["version"], "2.0");
    assert!(text["images"][0]["uri"].is_null());
    assert_eq!(text["images"][0]["mimeType"], "image/png");
    let uri = text["buffers"][0]
        .as_object_mut()
        .unwrap()
        .remove("uri")
        .unwrap();
    let data = STANDARD
        .decode(uri.as_str().unwrap().strip_prefix(MIME).unwrap())
        .unwrap();
    let h = 20 + u32::from_le_bytes(binary[12..16].try_into().unwrap()) as usize;
    let old_doc: Value = serde_json::from_slice(&binary[20..h]).unwrap();
    assert_eq!(text, old_doc);
    assert_eq!(data, binary[h + 8..]);
    project.import("mesh.GlTF", "reopened.json");
    let comparable = |name| {
        let mut native: Value = serde_json::from_slice(&project.bytes(name)).unwrap();
        // The native flattening importer creates an object ID from the input
        // mesh name, which does not represent material or geometry.
        native["objects"][0].as_object_mut().unwrap().remove("id");
        native
    };
    assert_eq!(comparable("reopened.json"), comparable("source.json"));
    let render = |scene, out| {
        project.run(
            &[
                "render", "--scene", scene, "--width", "48", "--height", "32", "--out", out,
            ],
            true,
        )
    };
    render("source.json", "before.png");
    render("reopened.json", "after.png");
    assert_eq!(project.bytes("before.png"), project.bytes("after.png"));
}

#[test]
fn rejects_uri_resources_and_keeps_file_suffix_contracts() {
    let project = Project::new("no-uri");
    let (mut doc, bin) = fixture();
    project.write("existing.bin", &bin);
    let args = ["import", "--asset", "asset.gltf"];
    for uri in [
        "existing.bin",
        "file:///example.bin",
        "https://example.invalid/example.bin",
        "data:image/png;base64,AAAA",
        "data:application/gltf-buffer,AAAA",
    ] {
        doc["buffers"][0]["uri"] = json!(uri);
        project.write_json("asset.gltf", &doc);
        project.reject(&args, "guard.json", "unsupported_gltf");
    }
    doc["buffers"][0]["uri"] = json!(format!("{MIME}{}", STANDARD.encode(&bin)));
    for uri in ["atlas.png", "data:image/png;base64,iVBORw0KGgo="] {
        let mut with_uri = doc.clone();
        with_uri["images"][0] = json!({"uri":uri});
        project.write_json("asset.gltf", &with_uri);
        project.reject(&args, "guard.json", "unsupported_texture");
    }
    let mut multi = doc.clone();
    multi["buffers"]
        .as_array_mut()
        .unwrap()
        .push(doc["buffers"][0].clone());
    project.write_json("asset.gltf", &multi);
    project.reject(&args, "guard.json", "unsupported_gltf");
    project.write("asset.gltf", glb(&doc, &bin));
    project.reject(&args, "guard.json", "invalid_gltf");
    project.write_json("asset.glb", &doc);
    project.reject(
        &["import", "--asset", "asset.glb"],
        "guard.json",
        "invalid_glb",
    );
    project.reject(
        &["export-animation", "--preset", "human"],
        "guard.gltf",
        "output_format",
    );
    project.reject(
        &[
            "export",
            "--scene",
            "missing.json",
            "--actor",
            "someone",
            "--bake-point-bend",
            "nose",
        ],
        "guard.gltf",
        "output_format",
    );
    assert_eq!(project.bytes("existing.bin"), bin);
}

#[test]
fn rejects_base64_length_view_errors_and_unbounded_metadata_atomically() {
    let project = Project::new("bounded");
    let (mut doc, bin) = fixture();
    let data = STANDARD.encode(&bin);
    doc["buffers"][0]["uri"] = json!(format!("{MIME}{data}"));
    let args = ["import", "--asset", "asset.gltf"];
    for (candidate, code) in [
        (
            {
                let mut v = doc.clone();
                v["buffers"][0]["byteLength"] = json!(bin.len() + 1);
                v
            },
            "invalid_gltf",
        ),
        (
            {
                let mut v = doc.clone();
                v["buffers"][0]["uri"] = json!(format!("{MIME}!{}", &data[1..]));
                v
            },
            "invalid_gltf",
        ),
        (
            {
                let mut v = doc.clone();
                v["buffers"][0]["byteLength"] = json!(16 * 1024 * 1024 + 1);
                v
            },
            "import_limit",
        ),
        (
            {
                let mut v = doc.clone();
                v["bufferViews"][0]["byteLength"] = json!(bin.len() + 1);
                v
            },
            "invalid_gltf",
        ),
        (
            {
                let mut v = doc.clone();
                v["extras"] = json!(" ".repeat(2 * 1024 * 1024));
                v
            },
            "import_limit",
        ),
    ] {
        project.write_json("asset.gltf", &candidate);
        project.reject(&args, "guard.json", code);
    }
    fs::OpenOptions::new()
        .write(true)
        .open(project.0.join("asset.gltf"))
        .unwrap()
        .set_len(16 * 1024 * 1024 + 1)
        .unwrap();
    project.reject(&args, "guard.json", "input_too_large");
}
