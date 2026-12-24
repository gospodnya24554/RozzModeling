use serde_json::Value;
use std::{
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let next = NEXT.fetch_add(1, Ordering::Relaxed);
        let clock = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "rozz-release-{}-{clock}-{next}",
            std::process::id()
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
    fn run(&self, opts: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
            .current_dir(&self.0)
            .args(opts)
            .output()
            .unwrap()
    }
    fn ok(&self, opts: &[&str]) -> Value {
        let r = self.run(opts);
        assert!(
            r.status.success(),
            "{opts:?}: {}",
            String::from_utf8_lossy(&r.stderr)
        );
        serde_json::from_slice(&r.stdout).unwrap()
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn png(p: &Path) -> (u32, u32, Vec<u8>) {
    let data = std::fs::read(p).unwrap();
    let mut reader = png::Decoder::new(data.as_slice()).read_info().unwrap();
    let mut bytes = vec![0; reader.output_buffer_size()];
    let frame = reader.next_frame(&mut bytes).unwrap();
    bytes.truncate(frame.buffer_size());
    (frame.width, frame.height, bytes)
}

#[test]
fn script_compile_apply_and_static_asset_round_trip() {
    let tmp = Scratch::new();
    std::fs::write(
        tmp.file("new.rozz"),
        "box \"Metre\" {size:[100cm,1m,1000mm]}\ndelete \"ocean\"\ndelete \"island\"",
    )
    .unwrap();
    tmp.ok(&["compile", "--script", "new.rozz", "--out", "batch.json"]);
    let compiled: Value =
        serde_json::from_slice(&std::fs::read(tmp.file("batch.json")).unwrap()).unwrap();
    assert_eq!(compiled["commands"][0]["object"]["id"], "Metre");
    tmp.ok(&["apply", "--commands", "batch.json", "--out", "cube.json"]);
    tmp.ok(&["export", "--scene", "cube.json", "--out", "cube.glb"]);
    let r = tmp.ok(&["import", "--asset", "cube.glb", "--out", "imported.json"]);
    assert_eq!(r["geometry"]["triangles"], 12);
    assert_eq!(r["import"]["objects"], 1);
    tmp.ok(&[
        "render",
        "--scene",
        "imported.json",
        "--out",
        "imported.png",
        "--width",
        "96",
        "--height",
        "64",
    ]);
    let (w, h, bytes) = png(&tmp.file("imported.png"));
    assert_eq!((w, h), (96, 64));
    assert!(bytes.windows(3).any(|p| p != &bytes[..3]));
}

#[test]
fn human_preset_is_real_and_path_trace_is_deterministic() {
    let tmp = Scratch::new();
    let h = tmp.ok(&["inspect", "--preset", "human"]);
    assert_eq!(h["scene"]["objects"][0]["geometry"]["kind"], "human");
    assert!(h["geometry"]["triangles"].as_u64().unwrap() > 26_000);
    for name in ["a.png", "b.png"] {
        let r = tmp.ok(&[
            "trace",
            "--preset",
            "studio",
            "--samples",
            "4",
            "--seed",
            "91",
            "--width",
            "64",
            "--height",
            "40",
            "--out",
            name,
        ]);
        assert_eq!(r["backend"], "path_trace_cpu");
        assert_eq!(r["samples"], 4);
    }
    let (w, h, frame) = png(&tmp.file("a.png"));
    assert_eq!((w, h), (64, 40));
    assert_eq!(frame, png(&tmp.file("b.png")).2);
    assert!(frame.windows(3).any(|p| p != &frame[..3]));
}

#[test]
fn walking_glb_contains_skeletal_motion_and_renders_different_poses() {
    let tmp = Scratch::new();
    let motion = tmp.ok(&[
        "export-animation",
        "--preset",
        "human",
        "--clip",
        "walk",
        "--fps",
        "20",
        "--out",
        "walk.glb",
    ]);
    assert_eq!(motion["joints"], 163);
    let glb = std::fs::read(tmp.file("walk.glb")).unwrap();
    assert_eq!(&glb[..4], b"glTF");
    let n = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let doc: Value = serde_json::from_slice(&glb[20..20 + n]).unwrap();
    assert_eq!(doc["animations"][0]["name"], "Walk");
    assert!(doc["skins"][0]["inverseBindMatrices"].is_number());
    assert_eq!(doc["skins"][0]["joints"].as_array().unwrap().len(), 163);
    for (at, path) in [("0", "pose-a.png"), ("0.29", "pose-b.png")] {
        tmp.ok(&[
            "render", "--preset", "human", "--clip", "walk", "--time", at, "--width", "96",
            "--height", "96", "--out", path,
        ]);
    }
    assert_ne!(
        png(&tmp.file("pose-a.png")).2,
        png(&tmp.file("pose-b.png")).2
    );
}

#[test]
fn low_fps_export_metadata_matches_the_actual_loop_keys() {
    let tmp = Scratch::new();
    let motion = tmp.ok(&[
        "export-animation",
        "--preset",
        "human",
        "--clip",
        "run",
        "--fps",
        "1",
        "--out",
        "run.glb",
    ]);
    let bytes = std::fs::read(tmp.file("run.glb")).unwrap();
    let n = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let doc: Value = serde_json::from_slice(&bytes[20..20 + n]).unwrap();
    let timestamp_accessor = doc["animations"][0]["samplers"][0]["input"]
        .as_u64()
        .unwrap() as usize;
    assert_eq!(motion["keys"], 5);
    assert_eq!(
        doc["accessors"][timestamp_accessor]["count"],
        motion["keys"]
    );
}

#[test]
fn quality_and_hdr_optics_exercise_real_format_and_statistics() {
    let tmp = Scratch::new();
    let quality = tmp.ok(&["quality", "--preset", "studio"]);
    assert!(quality["assessment"]["status"].is_string());
    let hdr = tmp.ok(&[
        "trace",
        "--preset",
        "studio",
        "--width",
        "52",
        "--height",
        "36",
        "--samples",
        "24",
        "--adaptive-error",
        "0.08",
        "--lens-radius",
        "0.02",
        "--focus-distance",
        "5",
        "--hdr",
        "--out",
        "studio.hdr",
    ]);
    assert_eq!(hdr["format"], "hdr");
    assert!(hdr["traced_samples"].as_u64().unwrap() <= 52 * 36 * 24);
    let contents = std::fs::read(tmp.file("studio.hdr")).unwrap();
    assert!(contents.starts_with(b"#?RADIANCE"));
    assert!(String::from_utf8_lossy(&contents[..256]).contains("-Y 36 +X 52"));
    assert!(contents.len() > 500);
    assert!(!tmp
        .run(&["trace", "--hdr", "--exposure", "3", "--out", "bad.hdr"])
        .status
        .success());
}

#[test]
fn imported_island_is_framed_above_water_without_overriding_existing_camera() {
    let tmp = Scratch::new();
    tmp.ok(&["export", "--out", "island.glb"]);
    tmp.ok(&["import", "--asset", "island.glb", "--out", "framed.json"]);
    let framed = tmp.ok(&["inspect", "--scene", "framed.json"]);
    let camera = &framed["scene"]["camera"];
    let eye_y = camera["eye"][1].as_f64().unwrap();
    let target_y = camera["target"][1].as_f64().unwrap();
    assert!(
        eye_y > target_y + 2.0,
        "import camera should look down on the island: {camera}"
    );

    tmp.ok(&["demo", "--out", "existing.json"]);
    let before = tmp.ok(&["inspect", "--scene", "existing.json"]);
    tmp.ok(&[
        "import",
        "--asset",
        "island.glb",
        "--scene",
        "existing.json",
        "--out",
        "merged.json",
    ]);
    let after = tmp.ok(&["inspect", "--scene", "merged.json"]);
    assert_eq!(after["scene"]["camera"], before["scene"]["camera"]);
}

#[test]
fn explicit_empty_project_saves_reopens_and_renders_only_sky() {
    let tmp = Scratch::new();
    tmp.ok(&["demo", "--out", "default.json"]);
    tmp.ok(&["demo", "--preset", "island", "--out", "island.json"]);
    let default = std::fs::read(tmp.file("default.json")).unwrap();
    assert_eq!(default, std::fs::read(tmp.file("island.json")).unwrap());
    let default: Value = serde_json::from_slice(&default).unwrap();
    assert_eq!(default["objects"][0]["id"], "island");
    assert_eq!(default["objects"][1]["id"], "ocean");

    let created = tmp.ok(&["demo", "--preset", "empty", "--out", "empty.json"]);
    let saved = std::fs::read(tmp.file("empty.json")).unwrap();
    let native: Value = serde_json::from_slice(&saved).unwrap();
    assert_eq!(native["version"], 1);
    assert_eq!(native["objects"], serde_json::json!([]));
    assert!(native
        .get("images")
        .is_none_or(|v| v.as_array().is_some_and(Vec::is_empty)));
    let inspected = tmp.ok(&["inspect", "--scene", "empty.json"]);
    assert_eq!(inspected["scene"], native);
    for kind in ["meshes", "vertices", "triangles", "buffer_bytes"] {
        assert_eq!(created["geometry"][kind], 0, "{kind}");
        assert_eq!(inspected["geometry"][kind], 0, "{kind}");
    }
    for (flag, source, out) in [
        ("--preset", "empty", "preset-sky.png"),
        ("--scene", "empty.json", "sky.png"),
    ] {
        let report = tmp.ok(&[
            "render",
            flag,
            source,
            "--backend",
            "cpu",
            "--width",
            "73",
            "--height",
            "45",
            "--out",
            out,
        ]);
        assert_eq!(report["backend"], "software");
        assert_eq!(report["geometry"]["meshes"], 0);
    }
    let (w, h, pixels) = png(&tmp.file("sky.png"));
    assert_eq!((w, h), (73, 45));
    let (rgb, remainder) = pixels.as_chunks::<3>();
    assert!(remainder.is_empty());
    assert!(rgb.iter().any(|pixel| pixel != &rgb[0]));
    assert_eq!((w, h, pixels), png(&tmp.file("preset-sky.png")));
    assert_eq!(std::fs::read(tmp.file("empty.json")).unwrap(), saved);

    let quality = tmp.ok(&["quality", "--scene", "empty.json"]);
    let q = &quality["assessment"];
    assert_eq!(q["mesh_count"], 0);
    assert!(q["bounds"].is_null() && q["rating"]["percent"].is_null());
    assert_eq!(q["status"], "invalid"); // geometry assessment, not scene validity
    let schema: Value = serde_json::from_str(include_str!("../schemas/scene.schema.json")).unwrap();
    assert_eq!(schema["properties"]["objects"]["minItems"], 0);
    assert_eq!(schema["properties"]["objects"]["maxItems"], 256);
    assert!(schema["required"]
        .as_array()
        .unwrap()
        .iter()
        .any(|v| v == "objects"));
}

#[test]
fn empty_project_geometry_exports_refuse_without_touching_files() {
    let tmp = Scratch::new();
    for extension in ["glb", "gltf", "obj", "usda", "ply", "stl"] {
        let name = format!("keep.{extension}");
        for existing in [false, true] {
            if existing {
                std::fs::write(tmp.file(&name), b"keep this geometry").unwrap();
            }
            let result = tmp.run(&["export", "--preset", "empty", "--out", &name]);
            assert!(!result.status.success(), "{extension}");
            let error: Value = serde_json::from_slice(&result.stderr).unwrap();
            assert_eq!(error["error"]["code"], "empty_geometry", "{error}");
            if existing {
                assert_eq!(
                    std::fs::read(tmp.file(&name)).unwrap(),
                    b"keep this geometry"
                );
            } else {
                assert!(!tmp.file(&name).exists());
            }
        }
    }
    assert_eq!(std::fs::read_dir(&tmp.0).unwrap().count(), 6);
}

#[test]
fn wave_arm_modes_are_explicit_skeletal_and_distinct_cpu_outputs() {
    let tmp = Scratch::new();
    let render = |mode: &str, out: &str| {
        let mut args = vec![
            "render",
            "--preset",
            "human",
            "--actor",
            "adult_manikin",
            "--clip",
            "wave",
            "--time",
            "0.8666666",
            "--width",
            "196",
            "--height",
            "180",
            "--out",
            out,
        ];
        if !mode.is_empty() {
            args.extend(["--wave-arm-mode", mode]);
        }
        tmp.ok(&args)
    };
    assert!(render("", "stock.png").get("wave_arm").is_none());
    for (mode, clip, joint) in [
        ("forearm", "WaveForearm", "lowerarm02.R"),
        ("wrist", "WaveWrist", "wrist.R"),
    ] {
        let png = format!("{mode}.png");
        let glb = format!("{mode}.glb");
        let cpu = render(mode, &png);
        assert_eq!(cpu["wave_arm"]["mode"], mode);
        assert_eq!(cpu["wave_arm"]["joint"], joint);
        assert!(cpu["wave_arm"]["offset_deg"].as_f64().unwrap() > 9.999);
        let export = tmp.ok(&[
            "export-animation",
            "--preset",
            "human",
            "--actor",
            "adult_manikin",
            "--clip",
            "wave",
            "--wave-arm-mode",
            mode,
            "--fps",
            "60",
            "--out",
            &glb,
        ]);
        assert_eq!(export["clip"], clip);
        assert_eq!(export["joints"], 163);
        assert_eq!(export["keys"], 157);
        assert_eq!(export["wave_arm"]["joint"], joint);
        let glb = std::fs::read(tmp.file(&glb)).unwrap();
        assert_eq!(&glb[..4], b"glTF");
        let len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        let doc: Value = serde_json::from_slice(&glb[20..20 + len]).unwrap();
        assert_eq!(doc["animations"][0]["name"], clip);
        assert_eq!(doc["skins"][0]["joints"].as_array().unwrap().len(), 163);
        let has_channel = doc["animations"][0]["channels"]
            .as_array()
            .unwrap()
            .iter()
            .any(|ch| {
                let target = &ch["target"];
                target["path"] == "rotation"
                    && doc["nodes"][target["node"].as_u64().unwrap() as usize]["name"] == joint
            });
        assert!(has_channel);
    }
    let stock = png(&tmp.file("stock.png"));
    let forearm = png(&tmp.file("forearm.png"));
    let wrist = png(&tmp.file("wrist.png"));
    assert_ne!(stock.2, forearm.2);
    assert_ne!(stock.2, wrist.2);
    assert_ne!(forearm.2, wrist.2);
}

#[test]
fn invalid_wave_arm_routes_fail_before_replacing_existing_artifacts() {
    let tmp = Scratch::new();
    let mut morph: Value =
        serde_json::from_str(include_str!("../examples/human.scene.json")).unwrap();
    morph["objects"][0]["geometry"]["height"] =
        serde_json::json!(f32::from_bits(1.76_f32.to_bits() + 1));
    std::fs::write(tmp.file("morph.json"), morph.to_string()).unwrap();
    let commands = tmp.file("bend.commands.json");
    std::fs::write(
        &commands,
        include_bytes!("../examples/human-nose.commands.json"),
    )
    .unwrap();
    tmp.ok(&[
        "apply",
        "--preset",
        "human",
        "--commands",
        "bend.commands.json",
        "--out",
        "bent.json",
    ]);
    std::fs::write(
        tmp.file("pose.commands.json"),
        serde_json::json!({"version":1,"commands":[{"op":"set_joint_pose","id":"adult_manikin",
            "pose":{"joint":"lowerarm01.R","axis":[0,0,1],"angle_deg":15,
                    "base_clip":"wave","base_seconds":0.48749998}}]})
        .to_string(),
    )
    .unwrap();
    tmp.ok(&[
        "apply",
        "--preset",
        "human",
        "--commands",
        "pose.commands.json",
        "--out",
        "posed.json",
    ]);
    let reject = |args: &[&str], out: &str, code: &str| {
        let path = tmp.file(out);
        std::fs::write(&path, b"keep").unwrap();
        let mut args = args.to_vec();
        args.extend(["--out", out]);
        let result = tmp.run(&args);
        assert!(!result.status.success(), "{args:?}");
        let body: Value = serde_json::from_slice(&result.stderr).unwrap();
        assert_eq!(body["error"]["code"], code, "{args:?}: {body}");
        assert_eq!(std::fs::read(path).unwrap(), b"keep");
    };
    reject(
        &[
            "export-animation",
            "--scene",
            "posed.json",
            "--clip",
            "wave",
            "--actor",
            "adult_manikin",
            "--wave-arm-mode",
            "forearm",
        ],
        "guard.glb",
        "unsupported_wave_arm_actor",
    );
    reject(
        &[
            "export-animation",
            "--scene",
            "posed.json",
            "--clip",
            "wave",
            "--actor",
            "adult_manikin",
            "--wave-arm-mode",
            "forearm",
            "--saved-joint-pose",
        ],
        "guard.glb",
        "usage",
    );
    for (args, out, code) in [
        (
            vec![
                "export-animation",
                "--clip",
                "jaw",
                "--actor",
                "adult_manikin",
                "--wave-arm-mode",
                "wrist",
            ],
            "guard.glb",
            "usage",
        ),
        (
            vec![
                "export-animation",
                "--clip",
                "wave",
                "--wave-arm-mode",
                "wrist",
            ],
            "guard.glb",
            "usage",
        ),
        (
            vec![
                "export-animation",
                "--scene",
                "morph.json",
                "--clip",
                "wave",
                "--actor",
                "adult_manikin",
                "--wave-arm-mode",
                "wrist",
            ],
            "guard.glb",
            "unsupported_wave_arm_actor",
        ),
        (
            vec![
                "export-animation",
                "--scene",
                "bent.json",
                "--clip",
                "wave",
                "--actor",
                "adult_manikin",
                "--wave-arm-mode",
                "wrist",
            ],
            "guard.glb",
            "unsupported_wave_arm_actor",
        ),
        (
            vec![
                "export-animation",
                "--scene",
                "bent.json",
                "--clip",
                "wave",
                "--actor",
                "adult_manikin",
                "--wave-arm-mode",
                "forearm",
                "--bake-point-bend",
                "nose",
            ],
            "guard.glb",
            "usage",
        ),
        (
            vec![
                "render",
                "--preset",
                "human",
                "--clip",
                "wave",
                "--actor",
                "adult_manikin",
                "--wave-arm-mode",
                "wrist",
                "--backend",
                "gpu",
            ],
            "guard.png",
            "usage",
        ),
        (
            vec![
                "render",
                "--preset",
                "human",
                "--clip",
                "wave",
                "--actor",
                "adult_manikin",
                "--wave-arm-mode",
                "wrist",
            ],
            "guard.jpg",
            "output_format",
        ),
        (
            vec![
                "export-animation",
                "--clip",
                "wave",
                "--actor",
                "adult_manikin",
                "--wave-arm-mode",
                "forearm",
            ],
            "guard.gltf",
            "output_format",
        ),
        (
            vec![
                "export-animation",
                "--clip",
                "wave",
                "--actor",
                "studio_ground",
                "--wave-arm-mode",
                "wrist",
            ],
            "guard.glb",
            "not_human",
        ),
    ] {
        reject(&args, out, code);
    }
}

#[test]
fn one_authored_nose_joint_round_trips_and_exports_a_real_weighted_leaf() {
    let tmp = Scratch::new();
    let commands = |name: &str, value: Value| {
        std::fs::write(
            tmp.file(name),
            serde_json::json!({"version":1,"commands":[value]}).to_string(),
        )
        .unwrap();
    };
    commands(
        "camera.json",
        serde_json::json!({"op":"set_camera","camera":{
            "eye":[0.18,1.626,0.37],"target":[0.0,1.609,0.053],"fov_y_deg":28.0
        }}),
    );
    tmp.ok(&[
        "apply",
        "--preset",
        "human",
        "--commands",
        "camera.json",
        "--out",
        "stock.json",
    ]);
    commands(
        "create.json",
        serde_json::json!({"op":"add_custom_joint","id":"adult_manikin","joint":{
            "id":"nose_tip_demo","profile":"stock_nose_v1","parent":"head","axis":"x",
            "triangle_index":346,"barycentric":[1./3.,1./3.,1./3.],"radius_m":0.018,"angle_deg":10
        }}),
    );
    tmp.ok(&[
        "apply",
        "--scene",
        "stock.json",
        "--commands",
        "create.json",
        "--out",
        "posed.json",
    ]);
    let info = tmp.ok(&[
        "inspect-rig",
        "--scene",
        "posed.json",
        "--actor",
        "adult_manikin",
    ]);
    assert_eq!(info["rig"]["joint_count"], 164);
    assert_eq!(info["rig"]["joints"][163]["name"], "nose_tip_demo");
    assert_eq!(info["rig"]["joints"][163]["parent_index"], 103);
    assert_eq!(info["rig"]["custom_joint"]["weighted_vertices"], 74);
    let refuse = |args: Vec<&str>, file: &str, code: &str, path: &str| {
        let target = tmp.file(file);
        std::fs::write(&target, b"keep this sentinel").unwrap();
        let args = [&args[..], &["--scene", "posed.json", "--out", file]].concat();
        let result = tmp.run(&args);
        assert!(!result.status.success(), "{args:?}");
        let error: Value = serde_json::from_slice(&result.stderr).unwrap();
        assert_eq!(error["error"]["code"], code, "{error}");
        assert_eq!(error["error"]["path"], path, "{error}");
        assert_eq!(std::fs::read(&target).unwrap(), b"keep this sentinel");
    };
    for (command, out) in [("render", "guard.png"), ("export-animation", "guard.glb")] {
        let mut args = vec![
            command,
            "--clip",
            "wave",
            "--actor",
            "adult_manikin",
            "--wave-arm-mode",
            "forearm",
        ];
        args.extend(["--custom-joint-pose", "nose_tip_demo"]);
        refuse(args, out, "usage", "--custom-joint-pose");
    }
    refuse(
        vec![
            "export-animation",
            "--clip",
            "wave",
            "--actor",
            "adult_manikin",
            "--wave-arm-mode",
            "wrist",
        ],
        "guard.glb",
        "unsupported_wave_arm_actor",
        "adult_manikin",
    );
    for (command, out) in [
        ("render", "guard.png"),
        ("trace", "guard.png"),
        ("export", "guard.glb"),
        ("export-animation", "guard.glb"),
    ] {
        refuse(
            vec![command],
            out,
            "custom_joint_pose_required",
            "adult_manikin",
        );
    }
    let quality = tmp.run(&["quality", "--scene", "posed.json"]);
    assert!(!quality.status.success());
    let error: Value = serde_json::from_slice(&quality.stderr).unwrap();
    assert_eq!(error["error"]["code"], "custom_joint_pose_required");
    let preview = |name: &str, out: &str| {
        tmp.ok(&[
            "render",
            "--scene",
            name,
            "--actor",
            "adult_manikin",
            "--custom-joint-pose",
            "nose_tip_demo",
            "--width",
            "192",
            "--height",
            "144",
            "--out",
            out,
        ]);
    };
    preview("posed.json", "positive.png");
    let r = tmp.ok(&[
        "export-animation",
        "--scene",
        "posed.json",
        "--actor",
        "adult_manikin",
        "--custom-joint-pose",
        "nose_tip_demo",
        "--out",
        "pose.glb",
    ]);
    assert_eq!(r["clip"], "CustomNosePose");
    assert_eq!(r["keys"], 2);
    let bytes = std::fs::read(tmp.file("pose.glb")).unwrap();
    let len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let glb: Value = serde_json::from_slice(&bytes[20..20 + len]).unwrap();
    let joints = glb["skins"][0]["joints"].as_array().unwrap();
    assert_eq!(joints.len(), 164);
    let child = joints[163].as_u64().unwrap() as usize;
    assert_eq!(glb["nodes"][child]["name"], "nose_tip_demo");
    assert_eq!(
        glb["nodes"][child]["rotation"],
        serde_json::json!([0.0, 0.0, 0.0, 1.0])
    );
    assert!(
        glb["nodes"][joints[103].as_u64().unwrap() as usize]["children"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!(child))
    );
    assert_eq!(
        glb["animations"][0]["channels"],
        serde_json::json!([{"sampler":0,
        "target":{"node":child,"path":"rotation"}}])
    );

    commands(
        "angle.json",
        serde_json::json!({"op":"set_custom_joint_angle","id":"adult_manikin","joint_id":"nose_tip_demo","angle_deg":-10}),
    );
    tmp.ok(&[
        "apply",
        "--scene",
        "posed.json",
        "--commands",
        "angle.json",
        "--out",
        "negative.json",
    ]);
    preview("negative.json", "negative.png");
    assert_ne!(
        png(&tmp.file("positive.png")).2,
        png(&tmp.file("negative.png")).2
    );
    commands(
        "clear.json",
        serde_json::json!({"op":"clear_custom_joint","id":"adult_manikin","joint_id":"nose_tip_demo"}),
    );
    tmp.ok(&[
        "apply",
        "--scene",
        "negative.json",
        "--commands",
        "clear.json",
        "--out",
        "cleared.json",
    ]);
    assert_eq!(
        std::fs::read(tmp.file("cleared.json")).unwrap(),
        std::fs::read(tmp.file("stock.json")).unwrap()
    );
    tmp.ok(&[
        "export-animation",
        "--scene",
        "cleared.json",
        "--clip",
        "wave",
        "--out",
        "cleared.glb",
    ]);
    tmp.ok(&[
        "export-animation",
        "--scene",
        "stock.json",
        "--clip",
        "wave",
        "--out",
        "stock.glb",
    ]);
    assert_eq!(
        std::fs::read(tmp.file("cleared.glb")).unwrap(),
        std::fs::read(tmp.file("stock.glb")).unwrap()
    );
}
