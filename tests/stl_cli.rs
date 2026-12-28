use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

struct Project(PathBuf);

impl Project {
    fn new(tag: &str) -> Self {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
        let path = std::env::temp_dir().join(format!(
            "rozz-stl-{tag}-{}-{}",
            std::process::id(),
            now.as_nanos()
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn write(&self, path: &str, bytes: impl AsRef<[u8]>) {
        fs::write(self.0.join(path), bytes).unwrap();
    }

    fn bytes(&self, path: &str) -> Vec<u8> {
        fs::read(self.0.join(path)).unwrap()
    }

    fn run(&self, args: &[&str], success: bool) -> Value {
        let out = Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
            .current_dir(&self.0)
            .args(args)
            .output()
            .unwrap();
        assert_eq!(
            out.status.success(),
            success,
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let (data, empty) = if success {
            (out.stdout, out.stderr)
        } else {
            (out.stderr, out.stdout)
        };
        assert!(empty.is_empty());
        let report: Value = serde_json::from_slice(&data).unwrap();
        assert_eq!(report["ok"], success);
        report
    }

    fn import(&self, name: &str, out: &str, success: bool) -> Value {
        self.run(&["import", "--asset", name, "--out", out], success)
    }

    fn rejection(&self, args: &[&str], out: &str, expected: &str) {
        let contents = || {
            let mut paths = fs::read_dir(&self.0)
                .unwrap()
                .map(|e| e.unwrap().file_name())
                .collect::<Vec<_>>();
            paths.sort_unstable();
            paths
        };
        let mut command = args.to_vec();
        command.extend(["--out", out]);
        for exists in [false, true] {
            if exists {
                self.write(out, b"keep unrelated prior output");
            }
            let before = contents();
            let report = self.run(&command, false);
            assert_eq!(report["error"]["code"], expected, "{report}");
            assert_eq!(contents(), before);
            if exists {
                assert_eq!(self.bytes(out), b"keep unrelated prior output");
                fs::remove_file(self.0.join(out)).unwrap();
            } else {
                assert!(!self.0.join(out).exists());
            }
        }
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

type Vec3 = [f32; 3];
type Triangle = [Vec3; 3];
const A: Vec3 = [2.5, -1.0, 0.25];
const B: Vec3 = [4.5, -1.0, 0.25];
const C: Vec3 = [2.5, 2.0, 0.25];
const D: Vec3 = [2.5, -1.0, 3.25];

fn file(facets: &[(Vec3, Triangle, u16)]) -> Vec<u8> {
    let mut bytes = vec![b' '; 80];
    // "solid" is allowed in the 80-byte binary header.
    bytes[..13].copy_from_slice(b"solid fixture");
    bytes.extend_from_slice(&(facets.len() as u32).to_le_bytes());
    for (normal, triangle, attribute) in facets {
        for v in std::iter::once(normal).chain(triangle.iter()) {
            for scalar in v {
                bytes.extend_from_slice(&scalar.to_le_bytes());
            }
        }
        bytes.extend_from_slice(&attribute.to_le_bytes());
    }
    bytes
}

fn facet_bytes(bytes: &[u8], facet: usize) -> &[u8; 50] {
    bytes[84 + 50 * facet..134 + 50 * facet].try_into().unwrap()
}

fn read_vec(facet: &[u8; 50], at: usize) -> Vec3 {
    std::array::from_fn(|i| {
        f32::from_le_bytes(facet[at + 4 * i..at + 4 * i + 4].try_into().unwrap())
    })
}

fn saved_mesh(project: &Project, path: &str) -> Value {
    let saved: Value = serde_json::from_slice(&project.bytes(path)).unwrap();
    assert_eq!(saved["objects"][0]["position"], json!([0.0, 0.0, 0.0]));
    saved["objects"][0]["geometry"].clone()
}

#[test]
fn binary_stl_import_keeps_world_coordinates_winding_and_facet_normals() {
    let project = Project::new("import");
    project.write(
        "shape.StL",
        file(&[
            ([0.0, 0.0, 1.0], [A, B, C], 42),
            ([0.0, 3.0, 0.0], [A, D, B], 0),
        ]),
    );
    let report = project.import("shape.StL", "mesh.json", true);
    assert_eq!(report["import"]["vertices"], 6); // no welding of two shared positions
    assert_eq!(report["import"]["triangles"], 2);
    assert_eq!(report["import"]["objects"], 1);
    assert_eq!(report["import"]["min"], json!(A));
    assert_eq!(report["import"]["max"], json!([4.5, 2.0, 3.25]));
    let warnings = report["import"]["warnings"].as_array().unwrap();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].as_str().unwrap().contains("attributes"));
    let mesh = saved_mesh(&project, "mesh.json");
    assert_eq!(mesh["positions"], json!([A, B, C, A, D, B]));
    assert_eq!(mesh["indices"], json!([0, 1, 2, 3, 4, 5]));
    assert_eq!(
        mesh["normals"],
        json!([
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ])
    );
    project.run(
        &[
            "render",
            "--scene",
            "mesh.json",
            "--width",
            "32",
            "--height",
            "20",
            "--out",
            "preview.png",
        ],
        true,
    );
    assert!(project
        .bytes("preview.png")
        .starts_with(b"\x89PNG\r\n\x1a\n"));
}

#[test]
fn zero_or_opposed_normals_fall_back_without_flipping_winding() {
    let project = Project::new("facet-normals");
    project.write(
        "input.stl",
        file(&[([0.0; 3], [A, B, C], 0), ([0.0, -1.0, 0.0], [A, D, B], 0)]),
    );
    let report = project.import("input.stl", "mesh.json", true);
    let warnings = report["import"]["warnings"].as_array().unwrap();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].as_str().unwrap().contains("normals"));
    let mesh = saved_mesh(&project, "mesh.json");
    assert_eq!(mesh["positions"], json!([A, B, C, A, D, B]));
    assert_eq!(mesh["normals"][0], json!([0.0, 0.0, 1.0]));
    assert_eq!(mesh["normals"][3], json!([0.0, 1.0, 0.0]));
}

#[test]
fn static_stl_export_bakes_world_offsets_and_writes_geometric_normals() {
    let project = Project::new("export");
    let origin = [2.5, -1.0, 0.25];
    let make_mesh = |id, positions: Triangle| {
        json!({
            "id":id, "position":origin,
            "material":{"base_color":[0.2,0.5,0.7],"roughness":0.4,"metallic":0.8},
            "geometry":{"kind":"mesh", "positions":positions, "indices":[0,1,2],
                        "normals":[[1.0,0.0,0.0],[1.0,0.0,0.0],[1.0,0.0,0.0]]}
        })
    };
    let scene = json!({
        "version":1,
        "camera":{"eye":[0.0,4.0,8.0],"target":[2.5,0.0,0.25],"fov_y_deg":55.0},
        "light":{"direction":[1.0,1.0,1.0],"color":[1.0,1.0,1.0],"intensity":1.0},
        "objects":[make_mesh("side-a", [[0.0;3],[2.0,0.0,0.0],[0.0,3.0,0.0]]),
                   make_mesh("side-b", [[0.0;3],[0.0,0.0,3.0],[2.0,0.0,0.0]])]
    });
    project.write("original.json", serde_json::to_vec(&scene).unwrap());
    project.write("output.STL", b"replace only on success");
    let report = project.run(
        &["export", "--scene", "original.json", "--out", "output.STL"],
        true,
    );
    let bytes = project.bytes("output.STL");
    assert_eq!(report["output_bytes"], 184);
    assert_eq!(bytes.len(), 184);
    assert_eq!(&bytes[80..84], &[2, 0, 0, 0]);
    for (i, (f, n)) in [([A, B, C], [0.0, 0.0, 1.0]), ([A, D, B], [0.0, 1.0, 0.0])]
        .into_iter()
        .enumerate()
    {
        let row = facet_bytes(&bytes, i);
        assert_eq!(read_vec(row, 0), n);
        for (corner, expected) in f.into_iter().enumerate() {
            assert_eq!(read_vec(row, 12 + 12 * corner), expected);
        }
        assert_eq!(&row[48..50], &[0, 0]);
    }
    project.import("output.STL", "editable.json", true);
    project.run(
        &["export", "--scene", "editable.json", "--out", "copy.stl"],
        true,
    );
    assert_eq!(bytes, project.bytes("copy.stl"));
}

#[test]
fn malformed_stl_is_rejected_without_touching_destinations() {
    let project = Project::new("invalid");
    let valid = file(&[([0.0, 0.0, 1.0], [A, B, C], 0)]);
    let (mut bad_count, mut trailing, mut extreme_count) =
        (valid.clone(), valid.clone(), valid.clone());
    bad_count[80..84].copy_from_slice(&2u32.to_le_bytes());
    extreme_count[80..84].copy_from_slice(&u32::MAX.to_le_bytes());
    trailing.push(0);
    for bytes in [
        b"solid ascii\nendsolid other\n".to_vec(),
        valid[..83].to_vec(),
        valid[..133].to_vec(),
        bad_count,
        extreme_count,
        trailing,
        file(&[([f32::NAN, 0.0, 1.0], [A, B, C], 0)]),
        file(&[([0.0, 0.0, 1.0], [A, B, [0.0, f32::INFINITY, 0.0]], 0)]),
        file(&[([0.0, 0.0, 1.0], [A, B, [8193.0, 0.0, 0.5]], 0)]),
        file(&[([0.0, 0.0, 1.0], [A, A, B], 0)]),
    ] {
        project.write("bad.stl", bytes);
        project.rejection(
            &["import", "--asset", "bad.stl"],
            "guard.json",
            "invalid_stl",
        );
    }
    for bytes in [file(&[]), b"solid ascii\nendsolid ascii\n".to_vec()] {
        project.write("bad.stl", bytes);
        project.rejection(
            &["import", "--asset", "bad.stl"],
            "guard.json",
            "empty_import",
        );
    }
}

#[test]
fn exact_size_stl_that_exceeds_scene_vertex_cap_never_changes_existing_json() {
    let project = Project::new("budget");
    let facet = file(&[([0.0, 0.0, 1.0], [A, B, C], 0)]);
    let mut bytes = facet[..84].to_vec();
    bytes[80..84].copy_from_slice(&87_382u32.to_le_bytes());
    bytes.extend_from_slice(&facet[84..].repeat(87_382));
    project.write("crowded.stl", bytes);
    project.rejection(
        &["import", "--asset", "crowded.stl"],
        "guard.json",
        "import_limit",
    );
}

#[test]
fn large_stl_uses_lossless_native_packing_but_cannot_raise_json_cap() {
    let project = Project::new("persisted-budget");
    let points = [
        [0.12345679, -1.2345679, 2.3456788],
        [4.1234565, -0.4567891, 3.3456788],
        [-2.2345679, 5.345678, 6.7890124],
    ];
    let one = file(&[([0.0; 3], points, 0)]);
    let fixture = |count: u32| {
        let mut data = one[..84].to_vec();
        data[80..84].copy_from_slice(&count.to_le_bytes());
        data.extend_from_slice(&one[84..].repeat(count as usize));
        data
    };
    project.write("many.stl", fixture(14_000));
    project.import("many.stl", "compact.json", true);
    assert!(project.bytes("compact.json").len() <= 48 * 1024 * 1024);
    let mesh = saved_mesh(&project, "compact.json");
    assert!(matches!(
        mesh["kind"].as_str(),
        Some("mesh" | "mesh_packed" | "mesh_compact")
    ));
    let last = project.run(&["inspect", "--scene", "compact.json"], true);
    assert_eq!(last["geometry"]["triangles"], 14_000);
    project.run(
        &[
            "export",
            "--scene",
            "compact.json",
            "--out",
            "large-roundtrip.stl",
        ],
        true,
    );
    let exported = project.bytes("large-roundtrip.stl");
    for i in [0, 13_999] {
        let facet = facet_bytes(&exported, i);
        for (c, p) in points.into_iter().enumerate() {
            assert_eq!(read_vec(facet, 12 + c * 12), p);
        }
    }

    // Pad a base scene near the 48 MiB inline JSON cap so appending 26,000
    // STL facets genuinely exceeds MAX_SCENE_BYTES even after compaction.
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
    let pad_scene = serde_json::json!({
        "version": 1,
        "camera": {"eye": [0.0, 2.0, 6.0], "target": [0.0, 0.0, 0.0], "fov_y_deg": 45.0},
        "light": {"direction": [1.0, 2.0, 3.0], "color": [1.0, 1.0, 1.0], "intensity": 1.0},
        "images": [base64::Engine::encode(&base64::engine::general_purpose::STANDARD, &padded)],
        "objects": []
    });
    project.write("pad.json", serde_json::to_vec(&pad_scene).unwrap());
    project.write("many.stl", fixture(26_000));
    project.rejection(
        &["import", "--scene", "pad.json", "--asset", "many.stl"],
        "guard.json",
        "budget_exceeded",
    );
}

#[test]
fn stl_export_preflights_out_of_range_world_geometry_before_writing() {
    let project = Project::new("export-reject");
    let scene = json!({
        "version":1,
        "camera":{"eye":[0.0,4.0,8.0],"target":[0.0,0.0,0.0],"fov_y_deg":55.0},
        "light":{"direction":[1.0,1.0,1.0],"color":[1.0,1.0,1.0],"intensity":1.0},
        "objects":[{
            "id":"edge","position":[8192.0,0.0,0.0],
            "material":{"base_color":[0.2,0.5,0.7],"roughness":0.4,"metallic":0.0},
            "geometry":{"kind":"box", "size":[2.0,2.0,2.0]}
        }]
    });
    project.write("edge.json", serde_json::to_vec(&scene).unwrap());
    project.rejection(
        &["export", "--scene", "edge.json"],
        "guard.stl",
        "output_io",
    );
    project.rejection(
        &["export-animation", "--preset", "human"],
        "guard.stl",
        "output_format",
    );
    // A static GLB accepts and preserves any finite generated positions, as before.
    for name in ["mesh.GlB", "mesh-no-suffix"] {
        project.run(&["export", "--scene", "edge.json", "--out", name], true);
    }
    let glb = project.bytes("mesh.GlB");
    assert_eq!(&glb[..8], b"glTF\x02\0\0\0");
    assert_eq!(glb, project.bytes("mesh-no-suffix"));
    assert!(project.0.join("edge.json").exists());
}
