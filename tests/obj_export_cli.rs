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
    fn new(tag: &str) -> Self {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
        let path = std::env::temp_dir().join(format!(
            "rozz-obj-export-{tag}-{}-{}",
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
        let (data, unused) = if success {
            (out.stdout, out.stderr)
        } else {
            (out.stderr, out.stdout)
        };
        assert!(unused.is_empty());
        let report: Value = serde_json::from_slice(&data).unwrap();
        assert_eq!(report["ok"], success);
        report
    }

    fn reject(&self, args: &[&str], filename: &str, code: &str, field: &str) {
        let mut command = args.to_vec();
        command.extend(["--out", filename]);
        for exists in [false, true] {
            let path = self.0.join(filename);
            if exists {
                self.write(filename, b"keep original file");
            }
            let before = fs::read_dir(&self.0).unwrap().count();
            let out = self.run(&command, false);
            assert_eq!(out["error"]["code"], code, "{out}");
            assert_eq!(out["error"]["path"], field, "{out}");
            assert_eq!(fs::read_dir(&self.0).unwrap().count(), before);
            if exists {
                assert_eq!(self.bytes(filename), b"keep original file");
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

fn scene() -> Value {
    let make = |id, position: [f32; 3], n: [f32; 3], uv| {
        json!({
            "id":id, "position":position,
            "material":{"base_color":[0.5,0.7,0.6],"roughness":0.5,"metallic":0.0},
            "geometry":{
                "kind":"mesh","positions":[[0.0,0.0,0.0],[2.0,0.0,0.0],[0.0,1.0,0.0]],
                "normals":[n,n,n],"uv":uv,"indices":[0,1,2]
            },
        })
    };
    json!({
        "version":1,
        "camera":{"eye":[3.0,4.0,8.0],"target":[0.0,0.0,0.0],"fov_y_deg":55.0},
        "light":{"direction":[1.0,1.0,1.0],"color":[1.0,1.0,1.0],"intensity":2.0},
        "objects":[
            make("one", [2.25,-1.0,0.125], [0.6,0.0,0.8], json!([[0.125,0.25],[-0.25,1.5],[1.125,-0.25]])),
            make("two", [-4.0,2.0,1.25], [0.0,0.6,0.8], json!([])),
            make("three", [1.0,3.0,-3.5], [-0.6,0.0,0.8], json!([[0.375,0.625],[0.75,0.875],[-0.5,0.0625]]))
        ]
    })
}

fn numbers<const N: usize>(data: &str, prefix: &str) -> Vec<[f32; N]> {
    data.lines()
        .filter_map(|s| s.strip_prefix(prefix))
        .map(|line| {
            line.split_ascii_whitespace()
                .map(|s| s.parse().unwrap())
                .collect::<Vec<f32>>()
                .try_into()
                .unwrap()
        })
        .collect()
}

#[test]
fn obj_exports_world_positions_authored_normals_and_independent_uv_offsets() {
    let p = Project::new("mesh");
    p.write("scene.json", serde_json::to_vec(&scene()).unwrap());
    p.write("answer.OBJ", "previous material-less result");
    let report = p.run(
        &["export", "--scene", "scene.json", "--out", "answer.OBJ"],
        true,
    );
    assert_eq!(report["format"], "obj");
    assert_eq!(report["scope"], "geometry_only");
    let output = p.bytes("answer.OBJ");
    assert_eq!(report["output_bytes"], output.len());
    let obj = std::str::from_utf8(&output).unwrap();
    assert_eq!(
        numbers::<3>(obj, "v "),
        [
            [2.25, -1.0, 0.125],
            [4.25, -1.0, 0.125],
            [2.25, 0.0, 0.125],
            [-4.0, 2.0, 1.25],
            [-2.0, 2.0, 1.25],
            [-4.0, 3.0, 1.25],
            [1.0, 3.0, -3.5],
            [3.0, 3.0, -3.5],
            [1.0, 4.0, -3.5]
        ]
    );
    assert_eq!(
        numbers::<3>(obj, "vn "),
        [
            [0.6, 0.0, 0.8],
            [0.6, 0.0, 0.8],
            [0.6, 0.0, 0.8],
            [0.0, 0.6, 0.8],
            [0.0, 0.6, 0.8],
            [0.0, 0.6, 0.8],
            [-0.6, 0.0, 0.8],
            [-0.6, 0.0, 0.8],
            [-0.6, 0.0, 0.8]
        ]
    );
    assert_eq!(
        numbers::<2>(obj, "vt "),
        [
            [0.125, 0.75],
            [-0.25, -0.5],
            [1.125, 1.25],
            [0.375, 0.375],
            [0.75, 0.125],
            [-0.5, 0.9375]
        ]
    );
    assert_eq!(
        obj.lines()
            .filter(|s| s.starts_with("f "))
            .collect::<Vec<_>>(),
        [
            "f 1/1/1 2/2/2 3/3/3",
            "f 4//4 5//5 6//6",
            "f 7/4/7 8/5/8 9/6/9"
        ]
    );
    assert_eq!(obj.lines().filter(|s| s.starts_with("o ")).count(), 3);
    assert!(!obj
        .lines()
        .any(|s| s.starts_with("mtllib ") || s.starts_with("usemtl ")));
    assert_eq!(fs::read_dir(&p.0).unwrap().count(), 2);
    // For this supported static subset, our OBJ writer and reader agree
    // on every authored vertex component and the absence of UV in mesh 2.
    let round = p.run(
        &["import", "--asset", "answer.OBJ", "--out", "round.json"],
        true,
    );
    assert_eq!(round["import"]["triangles"], 3);
    assert_eq!(round["import"]["vertices"], 9);
    assert_eq!(round["import"]["warnings"], json!([]));
    p.run(
        &["export", "--scene", "round.json", "--out", "again.obj"],
        true,
    );
    assert_eq!(p.bytes("again.obj"), output);
}

#[test]
fn mapped_material_refusal_keeps_existing_and_missing_destinations_untouched() {
    let p = Project::new("mapped");
    let mut project = scene();
    let mut image = Vec::new();
    {
        let mut png = png::Encoder::new(&mut image, 1, 1);
        png.set_color(png::ColorType::Rgba);
        png.set_depth(png::BitDepth::Eight);
        let mut png = png.write_header().unwrap();
        png.write_image_data(&[220, 24, 91, 77]).unwrap();
        png.finish().unwrap();
    }
    project["images"] = json!([STANDARD.encode(image)]);
    for cutout in [false, true] {
        let mut binding = json!({"image":0,"alpha_factor":1.0});
        if cutout {
            binding["alpha_cutoff"] = json!(0.5);
        }
        project["objects"][0]["base_color_texture"] = binding;
        p.write("mapped.json", serde_json::to_vec(&project).unwrap());
        p.reject(
            &["export", "--scene", "mapped.json"],
            "guard.obj",
            "unsupported_texture_backend",
            "--out",
        );
        p.run(
            &["export", "--scene", "mapped.json", "--out", "kept.glb"],
            true,
        );
        let glb = p.bytes("kept.glb");
        assert!(glb.starts_with(b"glTF\x02\0\0\0"));
        let count = 20 + u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        let doc: Value = serde_json::from_slice(&glb[20..count]).unwrap();
        assert_eq!(
            doc["materials"][0]["alphaMode"].as_str(),
            cutout.then_some("MASK")
        );
    }
}

#[test]
fn obj_never_bakes_an_active_bend_and_animated_commands_require_glb() {
    let p = Project::new("bend");
    p.write("human.json", include_bytes!("../examples/human.scene.json"));
    p.write(
        "bend.json",
        include_bytes!("../examples/human-nose.commands.json"),
    );
    p.run(
        &[
            "apply",
            "--scene",
            "human.json",
            "--commands",
            "bend.json",
            "--out",
            "bent.json",
        ],
        true,
    );
    p.reject(
        &["export", "--scene", "bent.json"],
        "guard.OBJ",
        "point_bend_export",
        "adult_manikin",
    );
    p.reject(
        &[
            "export",
            "--scene",
            "bent.json",
            "--actor",
            "adult_manikin",
            "--bake-point-bend",
            "nose",
        ],
        "guard.OBJ",
        "output_format",
        "--out",
    );
    p.reject(
        &["export-animation", "--preset", "human", "--clip", "wave"],
        "guard.obj",
        "output_format",
        "--out",
    );
}

#[test]
fn default_glb_and_explicit_text_gltf_keep_distinct_names_and_bytes() {
    let p = Project::new("existing");
    p.write("scene.json", serde_json::to_vec(&scene()).unwrap());
    for name in ["still", "still.GLb", "still.GlTf"] {
        p.run(&["export", "--scene", "scene.json", "--out", name], true);
    }
    let glb = p.bytes("still.GLb");
    assert_eq!(&glb[..8], b"glTF\x02\0\0\0");
    assert_eq!(glb, p.bytes("still"));
    let gltf: Value = serde_json::from_slice(&p.bytes("still.GlTf")).unwrap();
    let uri = gltf["buffers"][0]["uri"].as_str().unwrap();
    let bin = STANDARD
        .decode(
            uri.strip_prefix("data:application/gltf-buffer;base64,")
                .unwrap(),
        )
        .unwrap();
    let n = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    assert_eq!(bin, glb[28 + n..]);
}

const HINGE_HEAD: &str = "o Hinge\nv 0 0 0\nv 2 0 0\nv 0 1 0\nv 0 0 1\n\
     vt .125 .25\nvt .375 .875\nvt 1.25 -.25\nvt -.375 .625\nvt .875 1.5\nvt .5 0\n\
     vn .6 0 .8\nvn 0 .6 .8\ns 1\n";

#[test]
fn obj_import_retains_independent_relative_uvs_and_authored_tilted_normals() {
    let p = Project::new("read-hinge");
    p.write(
        "sample.obj",
        format!("{HINGE_HEAD}f 1/1/1 2/2/1 3/3/1\nf -4/-3/-1 -2/-2/-1 -1/-1/-1\n"),
    );
    let report = p.run(
        &["import", "--asset", "sample.obj", "--out", "loaded.json"],
        true,
    );
    assert_eq!(report["import"]["vertices"], 6);
    assert_eq!(report["import"]["triangles"], 2);
    assert_eq!(report["import"]["warnings"], json!([]));
    let saved: Value = serde_json::from_slice(&p.bytes("loaded.json")).unwrap();
    let g = &saved["objects"][0]["geometry"];
    assert_eq!(
        g["positions"],
        json!([
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ])
    );
    assert_eq!(
        g["uv"],
        json!([
            [0.125, 0.75],
            [0.375, 0.125],
            [1.25, 1.25],
            [-0.375, 0.375],
            [0.875, -0.5],
            [0.5, 1.0]
        ])
    );
    assert_eq!(
        g["normals"],
        json!([
            [0.6, 0.0, 0.8],
            [0.6, 0.0, 0.8],
            [0.6, 0.0, 0.8],
            [0.0, 0.6, 0.8],
            [0.0, 0.6, 0.8],
            [0.0, 0.6, 0.8]
        ])
    );
    p.run(
        &["export", "--scene", "loaded.json", "--out", "reopened.obj"],
        true,
    );
    let b = p.bytes("reopened.obj");
    assert_eq!(
        numbers::<2>(std::str::from_utf8(&b).unwrap(), "vt "),
        [
            [0.125, 0.25],
            [0.375, 0.875],
            [1.25, -0.25],
            [-0.375, 0.625],
            [0.875, 1.5],
            [0.5, 0.0]
        ]
    );
}

#[test]
fn uv_splits_do_not_make_a_crease_when_no_normal_was_authored() {
    let p = Project::new("read-shared-smooth");
    p.write(
        "smooth.obj",
        format!("{HINGE_HEAD}f 1/1 2/2 3/3\nf 1/4 3/5 4/6\n"),
    );
    let report = p.run(
        &["import", "--asset", "smooth.obj", "--out", "loaded.json"],
        true,
    );
    assert_eq!(report["import"]["vertices"], 6);
    let saved: Value = serde_json::from_slice(&p.bytes("loaded.json")).unwrap();
    let g = &saved["objects"][0]["geometry"];
    let derived = g["normals"].as_array().unwrap();
    let m = 5.0f64.sqrt();
    for i in [0, 2, 3, 4] {
        for (c, expected) in [1.0 / m, 0.0, 2.0 / m].into_iter().enumerate() {
            assert!((derived[i][c].as_f64().unwrap() - expected).abs() < 1e-6);
        }
    }
    assert_eq!(derived[1], json!([0.0, 0.0, 1.0]));
    assert_eq!(derived[5], json!([1.0, 0.0, 0.0]));
}

#[test]
fn obj_import_bounds_mixed_face_modes_without_creating_one_object_per_face() {
    let p = Project::new("read-modes");
    let tail =
        "f 1/1/1 2/2/1 3/3/1\nf 1 3 4\nf 1/4 3/5 4/6\nf 1//2 2//2 4//2\nf 1/1/1 2/2/1 3/3/1\n";
    p.write("mixed.obj", format!("{HINGE_HEAD}{tail}"));
    let report = p.run(
        &["import", "--asset", "mixed.obj", "--out", "loaded.json"],
        true,
    );
    assert_eq!(report["import"]["objects"], 4);
    assert_eq!(report["import"]["triangles"], 5);
    let saved: Value = serde_json::from_slice(&p.bytes("loaded.json")).unwrap();
    let objects = saved["objects"].as_array().unwrap();
    assert_eq!(
        objects[0]["geometry"]["indices"].as_array().unwrap().len(),
        6
    );
    for (i, want) in [true, false, true, false].into_iter().enumerate() {
        assert_eq!(objects[i]["geometry"]["uv"].as_array().is_some(), want);
    }
    let mut full = scene();
    full["objects"] = json!((0..255)
        .map(|i| json!({
            "id":format!("existing_{i}"),"position":[0,0,0],
            "material":{"base_color":[1,1,1],"roughness":0.6,"metallic":0},
            "geometry":{"kind":"box","size":[1,1,1]}
        }))
        .collect::<Vec<_>>());
    p.write("crowded.json", serde_json::to_vec(&full).unwrap());
    p.reject(
        &["import", "--asset", "mixed.obj", "--scene", "crowded.json"],
        "guard.json",
        "import_limit",
        "line 16",
    );
}

#[test]
fn obj_read_rejects_unsafe_or_unrepresentable_attributes_before_mutating_project() {
    let p = Project::new("read-limits");
    let head = "v 0 0 0\nv 2 0 0\nv 0 1 0\n";
    for (tail, code, line) in [
        (
            "vt 0 0\nvn 0 0 1\nf 1/1/1 2/1/1 3//1\n",
            "invalid_obj",
            "line 6",
        ),
        ("vt 0 0\nf 1/-2 2/1 3/1\n", "invalid_obj", "line 5"),
        ("vt 1e100 0\nf 1/1 2/1 3/1\n", "invalid_obj", "line 4"),
        ("vt 0 0 1\nf 1/1 2/1 3/1\n", "unsupported_obj", "line 5"),
        ("vn 0 0 0\nf 1//1 2//1 3//1\n", "invalid_obj", "line 4"),
    ] {
        p.write("bad.obj", format!("{head}{tail}"));
        p.reject(&["import", "--asset", "bad.obj"], "guard.json", code, line);
    }
    p.write("good.obj",format!(
        "{head}vt .5\nvt 1 0 0\nvt 1 0 2\nvn 3e300 0 4e300\nmtllib blocked.mtl\nf 1/1/1 2/2/1 3/2/1\n"
    ));
    p.write("blocked.mtl", b"not parsed even if present");
    let out = p.run(&["import", "--asset", "good.obj", "--out", "uv.json"], true);
    assert_eq!(out["import"]["warnings"].as_array().unwrap().len(), 1);
    assert!(out["import"]["warnings"][0]
        .as_str()
        .unwrap()
        .contains("MTL"));
    let data: Value = serde_json::from_slice(&p.bytes("uv.json")).unwrap();
    assert_eq!(data["objects"][0]["geometry"]["uv"][0], json!([0.5, 1.0]));
    assert_eq!(
        data["objects"][0]["geometry"]["normals"][0],
        json!([0.6, 0.0, 0.8])
    );
    assert_eq!(p.bytes("blocked.mtl"), b"not parsed even if present");
}

#[test]
fn obj_import_charges_pending_split_vertices_across_attribute_modes() {
    use std::fmt::Write as _;

    let p = Project::new("read-split-cap");
    const N: usize = 43_691; // 3*N corners per mode, 2 past MAX_VERTICES total.
    let mut text = String::from("v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 1\ns 1\n");
    text.push_str(&"vt .125 .75\n".repeat(3 * N));
    for authored in [false, true] {
        for i in 0..N {
            let a = 3 * i + 1;
            let suffix = if authored { "/1" } else { "" };
            writeln!(
                &mut text,
                "f 1/{a}{suffix} 2/{}{suffix} 3/{}{suffix}",
                a + 1,
                a + 2
            )
            .unwrap();
        }
    }
    assert!(text.len() < 16 * 1024 * 1024);
    p.write("too-many-splits.obj", text);
    p.write("keep.json", b"existing native scene");
    let out = p.run(
        &[
            "import",
            "--asset",
            "too-many-splits.obj",
            "--out",
            "keep.json",
        ],
        false,
    );
    assert_eq!(out["error"]["code"], "import_limit");
    assert_eq!(out["error"]["path"], format!("line {}", 5 + 3 * N + 2 * N));
    assert_eq!(p.bytes("keep.json"), b"existing native scene");
    assert_eq!(fs::read_dir(&p.0).unwrap().count(), 2);
}
