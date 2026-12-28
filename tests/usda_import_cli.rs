use serde_json::{json, Value};
use std::{fs, path::PathBuf, process::Command, str::FromStr};

struct Project(PathBuf);

impl Project {
    fn new() -> Self {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("rozz-usda-{}-{stamp}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn write(&self, name: &str, data: impl AsRef<[u8]>) {
        fs::write(self.0.join(name), data).unwrap();
    }

    fn read(&self, name: &str) -> Vec<u8> {
        fs::read(self.0.join(name)).unwrap()
    }

    fn run(&self, args: &[&str], success: bool) -> Value {
        let result = Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
            .args(args)
            .current_dir(&self.0)
            .output()
            .unwrap();
        assert_eq!(
            result.status.success(),
            success,
            "{args:?}: stdout={} stderr={}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr),
        );
        let (document, silent) = if success {
            (&result.stdout, &result.stderr)
        } else {
            (&result.stderr, &result.stdout)
        };
        assert!(silent.is_empty(), "{args:?}: unexpected output stream");
        serde_json::from_slice(document).unwrap()
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn scene(objects: Value) -> Value {
    json!({
        "version": 1,
        "camera": {"eye": [1, 3, 10], "target": [0, -1, 2], "fov_y_deg": 47},
        "light": {"direction": [0, 1, 0], "color": [1, 1, 1], "intensity": 1},
        "objects": objects,
    })
}

fn sample() -> Value {
    scene(json!([
        {
            "id": "first", "position": [2, -3, 4],
            "material": {"base_color": [1, 0, 0], "roughness": 1, "metallic": 0},
            "geometry": {
                "kind": "mesh",
                "positions": [[0.25, 0, -0.5], [1.25, 0, -0.5], [1.25, 1, -0.5], [0.25, 1, -0.5]],
                "normals": [[0, 0.6, 0.8], [0.6, 0, 0.8], [0, 0, 1], [-0.8, 0, 0.6]],
                "indices": [2, 0, 1, 3, 0, 2],
                "uv": [[-0.25, 1.5], [0.5, 0.125], [1.25, -0.125], [0.75, 0.1]],
            }
        },
        {
            "id": "second", "position": [-4, 0.5, -2],
            "material": {"base_color": [0, 0, 1], "roughness": 0.5, "metallic": 0},
            "geometry": {
                "kind": "mesh", "positions": [[0, 0, 0], [0, 0, 2], [1, 0, 0]],
                "normals": [[0, 1, 0], [0.8, 0.6, 0], [-0.6, 0.8, 0]], "indices": [1, 2, 0],
            }
        }
    ]))
}

// Read only the exact arrays the existing exporter writes. Expectations below
// are literal model-space values, not calculated by either USDA implementation.
fn stage_array<T: FromStr>(mesh: &str, attribute: &str) -> Vec<T>
where
    T::Err: std::fmt::Debug,
{
    let prefix = format!("{attribute} = [");
    let (_, values) = mesh.split_once(&prefix).unwrap();
    values
        .split_once(']')
        .unwrap()
        .0
        .split(['(', ')', ','])
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(|value| value.parse().unwrap())
        .collect()
}

fn assert_f32(actual: impl IntoIterator<Item = f32>, expected: &[f32]) {
    assert_eq!(
        actual.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
        expected
            .iter()
            .copied()
            .map(f32::to_bits)
            .collect::<Vec<_>>()
    );
}

fn json_f32(value: &Value) -> f32 {
    value.as_f64().unwrap() as f32
}

fn native_values(value: &Value) -> impl Iterator<Item = f32> + '_ {
    value
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|row| row.as_array().unwrap().iter().map(json_f32))
}

const WORLD_0: [f32; 12] = [
    2.25, -3., 3.5, 3.25, -3., 3.5, 3.25, -2., 3.5, 2.25, -2., 3.5,
];
const WORLD_1: [f32; 9] = [-4., 0.5, -2., -4., 0.5, 0., -3., 0.5, -2.];
const NORMALS_0: [f32; 12] = [0., 0.6, 0.8, 0.6, 0., 0.8, 0., 0., 1., -0.8, 0., 0.6];
const NORMALS_1: [f32; 9] = [0., 1., 0., 0.8, 0.6, 0., -0.6, 0.8, 0.];
const USD_ST: [f32; 8] = [-0.25, -0.5, 0.5, 0.875, 1.25, 1.125, 0.75, 0.9];

fn assert_usda_geometry(bytes: &[u8]) {
    let stage = std::str::from_utf8(bytes).unwrap();
    let meshes: Vec<_> = stage.split("def Mesh ").skip(1).collect();
    assert_eq!(meshes.len(), 2);
    for (i, (points, normals, faces, indices)) in [
        (
            &WORLD_0[..],
            &NORMALS_0[..],
            &[3, 3][..],
            &[2, 0, 1, 3, 0, 2][..],
        ),
        (&WORLD_1[..], &NORMALS_1[..], &[3][..], &[1, 2, 0][..]),
    ]
    .into_iter()
    .enumerate()
    {
        let mesh = meshes[i];
        assert_f32(stage_array(mesh, "point3f[] points"), points);
        assert_f32(stage_array(mesh, "normal3f[] normals"), normals);
        assert_eq!(stage_array::<u32>(mesh, "int[] faceVertexCounts"), faces);
        assert_eq!(stage_array::<u32>(mesh, "int[] faceVertexIndices"), indices);
    }
    assert_f32(stage_array(meshes[0], "texCoord2f[] primvars:st"), &USD_ST);
    assert!(!meshes[1].contains("primvars:st"));
}

#[test]
fn exporter_usda_opens_as_editable_native_geometry_and_reexports() {
    let project = Project::new();
    project.write("author.json", sample().to_string());
    let exported = project.run(
        &["export", "--scene", "author.json", "--out", "world.UsDa"],
        true,
    );
    assert_eq!(exported["format"], "usda");
    let source = project.read("world.UsDa");
    assert_usda_geometry(&source);
    let imported = project.run(
        &["import", "--asset", "world.UsDa", "--out", "native.json"],
        true,
    );
    assert_eq!(imported["import"]["objects"], 2);
    assert_eq!(imported["import"]["vertices"], 7);
    assert_eq!(imported["import"]["triangles"], 3);
    let native: Value = serde_json::from_slice(&project.read("native.json")).unwrap();
    let objects = native["objects"].as_array().unwrap();
    assert_eq!(objects.len(), 2);
    assert_eq!(objects[0]["geometry"]["kind"], "mesh");
    assert_eq!(objects[0]["geometry"]["indices"], json!([2, 0, 1, 3, 0, 2]));
    assert_eq!(objects[1]["geometry"]["indices"], json!([1, 2, 0]));
    for (object, (points, normals)) in objects.iter().zip([
        (&WORLD_0[..], &NORMALS_0[..]),
        (&WORLD_1[..], &NORMALS_1[..]),
    ]) {
        let geometry = &object["geometry"];
        let origin = object["position"].as_array().unwrap();
        let world = native_values(&geometry["positions"])
            .enumerate()
            .map(|(i, value)| json_f32(&origin[i % 3]) + value);
        assert_f32(world, points);
        assert_f32(native_values(&geometry["normals"]), normals);
    }
    // 0.1f32 round-trips through the USD convention as 1f32 - 0.9f32,
    // whose bits differ from the original 0.1f32. The binary fractions and
    // out-of-[0,1] tiled coordinates must instead round-trip exactly.
    let roundoff = f32::from_bits(0x3dcc_ccd0);
    assert_ne!(roundoff.to_bits(), 0.1_f32.to_bits());
    assert_f32(
        native_values(&objects[0]["geometry"]["uv"]),
        &[-0.25, 1.5, 0.5, 0.125, 1.25, -0.125, 0.75, roundoff],
    );
    assert!(objects[1]["geometry"].get("uv").is_none());
    project.run(
        &["export", "--scene", "native.json", "--out", "again.usda"],
        true,
    );
    assert_eq!(project.read("world.UsDa"), source);
    assert_usda_geometry(&project.read("again.usda"));
}

const HEADER: &str = "#usda 1.0\n(\n    defaultPrim = \"RozzModeling\"\n    upAxis = \"Y\"\n    metersPerUnit = 1\n)\n\ndef Xform \"RozzModeling\"\n{\n";
const TRIANGLE: &str = r#"    def Mesh "Mesh_0"
    {
        uniform token subdivisionScheme = "none"
        uniform token orientation = "rightHanded"
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        normal3f[] normals = [(0, 0, 1), (0, 0, 1), (0, 0, 1)] (
            interpolation = "vertex"
        )
        texCoord2f[] primvars:st = [(0e0, 1e0), (1e0, 5e-1), (0e0, 0e0)] (
            interpolation = "vertex"
        )
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [2, 0, 1]
    }
"#;

fn triangle_stage() -> String {
    format!("{HEADER}{TRIANGLE}}}\n")
}

fn edits(base: &str, target: &str, replacement: &str) -> String {
    assert_eq!(
        base.match_indices(target).count(),
        1,
        "fixture target: {target}"
    );
    base.replacen(target, replacement, 1)
}

fn reject(project: &Project, source: &str, destination: &str, scene: Option<&str>, expected: &str) {
    let mut args = vec!["import", "--asset", source, "--out", destination];
    if let Some(scene) = scene {
        args.extend(["--scene", scene]);
    }
    let report = project.run(&args, false);
    assert_eq!(report["error"]["code"], expected, "{args:?}: {report}");
    assert!(report["error"]["path"].is_string(), "{report}");
}

#[test]
fn malformed_last_mesh_does_not_touch_either_input_or_publish_a_partial_project() {
    let project = Project::new();
    let existing = scene(json!([])).to_string();
    project.write("base.json", &existing);
    let prior = sample().to_string();
    project.write("prior.json", &prior);
    let first = TRIANGLE;
    let last = TRIANGLE.replace("Mesh_0", "Mesh_1");
    let cases = [
        edits(&last, "[2, 0, 1]", "[2, 0, 3]"),
        edits(&last, "[2, 0, 1]", "[2, -1, 1]"),
        edits(&last, "[2, 0, 1]", "[2, 0, 2]"),
        edits(&last, "faceVertexCounts = [3]", "faceVertexCounts = [3, 3]"),
        edits(&last, "(1, 0, 0), (0, 1, 0)", "(1, 0, 0), (0, 1)"),
        edits(&last, "(1, 0, 0)", "(1e999, 0, 0)"),
        edits(&last, "(0, 0, 1)]", "(0, 0, 2)]"),
        edits(&last, "(0, 0, 1), (0, 0, 1)]", "(0, 0, 1)]"),
        edits(&last, ", (0e0, 0e0)", ""),
    ];
    let complete = format!("{HEADER}{first}{last}}}\n");
    for bad in cases
        .into_iter()
        .map(|last| format!("{HEADER}{first}{last}}}\n"))
        .chain([complete[..complete.len() - 2].to_string()])
    {
        project.write("broken.usda", &bad);
        reject(&project, "broken.usda", "new.json", None, "invalid_usda");
        reject(
            &project,
            "broken.usda",
            "prior.json",
            Some("base.json"),
            "invalid_usda",
        );
        assert_eq!(project.read("broken.usda"), bad.as_bytes());
        assert_eq!(project.read("base.json"), existing.as_bytes());
        assert_eq!(project.read("prior.json"), prior.as_bytes());
        assert!(!project.0.join("new.json").exists());
        assert_eq!(fs::read_dir(&project.0).unwrap().count(), 3);
    }
}

#[test]
fn unsupported_usd_features_are_not_silently_discarded_or_applied() {
    let project = Project::new();
    let valid = triangle_stage();
    let root = "def Xform \"RozzModeling\"\n{";
    let protected = scene(json!([])).to_string();
    project.write("keep.json", &protected);
    project.write("payload.usda", &valid);
    let cases = [
        edits(&valid, "upAxis = \"Y\"", "upAxis = \"Z\""),
        edits(&valid, "metersPerUnit = 1", "metersPerUnit = 0.01"),
        edits(
            &valid,
            root,
            "def Xform \"RozzModeling\" (\n    prepend references = @payload.usda@\n)\n{",
        ),
        edits(
            &valid,
            root,
            "def Xform \"RozzModeling\"\n{\n    double3 xformOp:translate = (1, 2, 3)\n    uniform token[] xformOpOrder = [\"xformOp:translate\"]",
        ),
        edits(&valid, "\"rightHanded\"", "\"leftHanded\""),
        edits(
            &valid,
            "(0e0, 0e0)] (\n            interpolation = \"vertex\"",
            "(0e0, 0e0)] (\n            interpolation = \"varying\"",
        ),
        edits(
            &valid,
            "int[] faceVertexCounts",
            "int[] primvars:st:indices = [0, 1, 2]\n        int[] faceVertexCounts",
        ),
        edits(
            &edits(
                &edits(
                    &edits(&valid, "(0, 1, 0)]", "(0, 1, 0), (1, 1, 0)]"),
                    "(0, 0, 1)]",
                    "(0, 0, 1), (0, 0, 1)]",
                ),
                "(0e0, 0e0)]",
                "(0e0, 0e0), (1e0, 0e0)]",
            ),
            "faceVertexCounts = [3]\n        int[] faceVertexIndices = [2, 0, 1]",
            "faceVertexCounts = [4]\n        int[] faceVertexIndices = [2, 0, 1, 3]",
        ),
        edits(&valid, "(1, 0, 0)", "(16385, 0, 0)"),
    ];
    for unsupported in cases {
        project.write("unsupported.usda", &unsupported);
        reject(
            &project,
            "unsupported.usda",
            "keep.json",
            None,
            "unsupported_usda",
        );
        assert_eq!(project.read("unsupported.usda"), unsupported.as_bytes());
        assert_eq!(project.read("keep.json"), protected.as_bytes());
        assert_eq!(project.read("payload.usda"), valid.as_bytes());
        assert_eq!(fs::read_dir(&project.0).unwrap().count(), 3);
    }
    for name in ["asset.usd", "asset.usdc", "asset.usdz"] {
        project.write(name, &valid);
        reject(&project, name, "keep.json", None, "asset_format");
        assert_eq!(project.read(name), valid.as_bytes());
        assert_eq!(project.read("keep.json"), protected.as_bytes());
    }
}

#[test]
fn bounded_asset_or_staged_native_file_never_replaces_a_prior_project() {
    let project = Project::new();
    let prior = scene(json!([])).to_string();
    project.write("keep.json", &prior);
    // A complete, canonically numbered geometry stage, but one more object
    // than the native project can store. Do not rely on early syntax failure.
    let mut too_many = String::from(HEADER);
    for i in 0..257 {
        too_many.push_str(&TRIANGLE.replace("Mesh_0", &format!("Mesh_{i}")));
    }
    too_many.push_str("}\n");
    project.write("objects.usda", &too_many);
    reject(&project, "objects.usda", "keep.json", None, "import_limit");
    assert_eq!(project.read("objects.usda"), too_many.as_bytes());
    assert_eq!(project.read("keep.json"), prior.as_bytes());

    let valid = triangle_stage();
    project.write("huge.usda", &valid);
    let huge = project.0.join("huge.usda");
    let too_large = 64 * 1024 * 1024 + 1;
    fs::OpenOptions::new()
        .write(true)
        .open(&huge)
        .unwrap()
        .set_len(too_large)
        .unwrap();
    reject(&project, "huge.usda", "keep.json", None, "input_too_large");
    assert_eq!(fs::metadata(huge).unwrap().len(), too_large);
    assert_eq!(&project.read("huge.usda")[..valid.len()], valid.as_bytes());
    assert_eq!(project.read("keep.json"), prior.as_bytes());
    assert_eq!(fs::read_dir(&project.0).unwrap().count(), 3);
}

#[test]
fn appended_geometry_uses_a_distinct_native_file_and_keeps_base_view() {
    let project = Project::new();
    let stage = triangle_stage();
    project.write("asset.usda", &stage);
    project.run(
        &["import", "--asset", "asset.usda", "--out", "base.json"],
        true,
    );
    let base_before = project.read("base.json");
    let added = project.run(
        &[
            "import",
            "--asset",
            "asset.usda",
            "--scene",
            "base.json",
            "--out",
            "added.json",
        ],
        true,
    );
    assert_eq!(added["import"]["objects"], 1);
    let base: Value = serde_json::from_slice(&base_before).unwrap();
    let result: Value = serde_json::from_slice(&project.read("added.json")).unwrap();
    assert_eq!(result["camera"], base["camera"]);
    assert_eq!(result["light"], base["light"]);
    assert_eq!(result["objects"].as_array().unwrap().len(), 2);
    assert_eq!(result["objects"][0], base["objects"][0]);
    assert_eq!(
        result["objects"][1]["geometry"],
        base["objects"][0]["geometry"]
    );
    let output_before = project.read("added.json");
    reject(
        &project,
        "asset.usda",
        "asset.usda",
        None,
        "output_conflict",
    );
    reject(
        &project,
        "asset.usda",
        "base.json",
        Some("base.json"),
        "output_conflict",
    );
    #[cfg(unix)]
    {
        let link = project.0.join("alias.json");
        std::os::unix::fs::symlink("asset.usda", &link).unwrap();
        reject(
            &project,
            "asset.usda",
            "alias.json",
            None,
            "output_conflict",
        );
        assert_eq!(fs::read_link(link).unwrap(), PathBuf::from("asset.usda"));
    }
    assert_eq!(project.read("asset.usda"), stage.as_bytes());
    assert_eq!(project.read("base.json"), base_before);
    assert_eq!(project.read("added.json"), output_before);
}

fn dense_triangles(triangles: usize) -> String {
    use std::fmt::Write as _;

    let (header, _) = TRIANGLE.split_once("point3f[] points").unwrap();
    let mut stage = format!("{HEADER}{header}point3f[] points = [");
    let points = "(0, 0, 0), (1, 0, 0), (0, 1, 0)";
    stage.push_str(&format!("{points}, ").repeat(triangles - 1));
    write!(stage, "{points}]\n        normal3f[] normals = [").unwrap();
    stage.push_str(&"(0, 0, 1), ".repeat(triangles * 3 - 1));
    stage.push_str("(0, 0, 1)] (\n            interpolation = \"vertex\"\n        )\n");
    stage.push_str("        int[] faceVertexCounts = [");
    stage.push_str(&"3, ".repeat(triangles - 1));
    stage.push_str("3]\n        int[] faceVertexIndices = [0");
    for i in 1..triangles * 3 {
        write!(stage, ", {i}").unwrap();
    }
    stage.push_str("]\n    }\n}\n");
    stage
}

#[test]
fn valid_bounded_geometry_that_cannot_fit_native_save_preserves_the_destination() {
    let project = Project::new();
    let control = dense_triangles(2);
    project.write("control.usda", &control);
    let ok = project.run(
        &["import", "--asset", "control.usda", "--out", "keep.json"],
        true,
    );
    assert_eq!(ok["import"]["vertices"], 6);
    let prior = project.read("keep.json");

    // Pad a base scene near the 48 MiB inline JSON cap so appending 22,000
    // triangles (2.23 MiB) genuinely hits budget_exceeded without exceeding MAX_IMPORT_BYTES.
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
    let exact = 36_800_000usize;
    let ins = seed.len() - 12;
    let chunk_bytes = exact - seed.len() - 12;
    let mut padded = Vec::with_capacity(exact);
    padded.extend_from_slice(&seed[..ins]);
    padded.extend_from_slice(&(chunk_bytes as u32).to_be_bytes());
    let crc_at = padded.len();
    padded.extend_from_slice(b"tEXtComment\0");
    padded.resize(crc_at + 4 + chunk_bytes, b'x');
    let crc = crc32fast::hash(&padded[crc_at..]);
    padded.extend_from_slice(&crc.to_be_bytes());
    padded.extend_from_slice(&seed[ins..]);
    let mut pad = scene(json!([]));
    pad["images"] = json!([base64::Engine::encode(
        &base64::engine::general_purpose::STANDARD,
        &padded
    )]);
    project.write("pad.json", pad.to_string());

    let over = dense_triangles(22_000);
    assert!(over.len() < 64 * 1024 * 1024);
    project.write("over.usda", &over);
    let refusal = project.run(
        &[
            "import",
            "--scene",
            "pad.json",
            "--asset",
            "over.usda",
            "--out",
            "keep.json",
        ],
        false,
    );
    assert_eq!(refusal["error"]["code"], "budget_exceeded", "{refusal}");
    assert_eq!(refusal["error"]["path"], "$");
    assert_eq!(project.read("over.usda"), over.as_bytes());
    assert_eq!(project.read("keep.json"), prior);
    assert_eq!(fs::read_dir(&project.0).unwrap().count(), 4);
}

#[test]
fn usda_world_coordinates_rebase_only_when_native_f32_positions_are_exact() {
    let project = Project::new();
    let world = edits(
        &triangle_stage(),
        "[(0, 0, 0), (1, 0, 0), (0, 1, 0)]",
        "[(10000, 0, 0), (10001, 0, 0), (10000, 1, 0)]",
    );
    project.write("far.usda", &world);
    project.run(
        &["import", "--asset", "far.usda", "--out", "saved.json"],
        true,
    );
    let saved = project.read("saved.json");
    let doc: Value = serde_json::from_slice(&saved).unwrap();
    let object = &doc["objects"][0];
    let origin = object["position"].as_array().unwrap();
    let locals = &object["geometry"]["positions"];
    assert!(json_f32(&origin[0]) > 0.0 && json_f32(&origin[0]) <= 8192.0);
    assert!(native_values(locals).all(|value| value.abs() <= 8192.0));
    let expected = [10000., 0., 0., 10001., 0., 0., 10000., 1., 0.];
    assert_f32(
        native_values(locals)
            .enumerate()
            .map(|(i, value)| json_f32(&origin[i % 3]) + value),
        &expected,
    );
    project.run(
        &["export", "--scene", "saved.json", "--out", "again.usda"],
        true,
    );
    let again = project.read("again.usda");
    assert_f32(
        stage_array(std::str::from_utf8(&again).unwrap(), "point3f[] points"),
        &expected,
    );

    // 10,001 needs an x origin at least 1,809; at such an origin the
    // local float32 spacing cannot reconstruct a 0.0001 world coordinate.
    let lossy = edits(&world, "(10000, 0, 0)", "(0.0001, 0, 0)");
    project.write("lossy.usda", &lossy);
    reject(
        &project,
        "lossy.usda",
        "saved.json",
        None,
        "unsupported_usda",
    );
    assert_eq!(project.read("saved.json"), saved);
    assert_eq!(project.read("far.usda"), world.as_bytes());
    assert_eq!(project.read("lossy.usda"), lossy.as_bytes());
    assert_eq!(fs::read_dir(&project.0).unwrap().count(), 4);
}
