//! Black-box tests: the contract here is the same JSON a calling agent sees.
use serde_json::Value;
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

struct Project(PathBuf);

impl Project {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let next = NEXT.fetch_add(1, Ordering::Relaxed);
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("rozz-cli-{}-{next}-{nonce}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn run(&self, args: &[&str], success: bool) -> Value {
        let output = Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
            .current_dir(&self.0)
            .args(args)
            .output()
            .unwrap();
        assert_eq!(output.status.success(), success, "{args:?}: {output:?}");
        let (data, empty) = if success {
            (&output.stdout, &output.stderr)
        } else {
            (&output.stderr, &output.stdout)
        };
        assert!(empty.is_empty(), "unexpected extra output: {output:?}");
        let result: Value = serde_json::from_slice(data)
            .unwrap_or_else(|e| panic!("expected one JSON document: {e}: {output:?}"));
        assert_eq!(result["ok"], success, "{result}");
        if !success {
            for field in ["code", "path", "message"] {
                assert!(result["error"][field].is_string(), "{result}");
            }
        }
        result
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn demo_edit_in_place_and_inspect_round_trip() {
    let project = Project::new();
    let file = "scene with spaces.json";
    project.run(&["demo", "--out", file], true);
    let before = project.run(&["inspect", "--scene", file], true);
    assert_eq!(before["scene"]["version"], 1);
    // The agent must see the same editable decimals that were written to disk.
    let saved: Value = serde_json::from_slice(&fs::read(project.0.join(file)).unwrap()).unwrap();
    assert_eq!(saved, before["scene"]);
    assert!(before["geometry"]["triangles"].as_u64().unwrap() > 0);
    let commands =
        r#"{"version":1,"commands":[{"op":"modify_object","id":"island","position":[0,0.125,0]}]}"#;
    fs::write(project.0.join("move.json"), commands).unwrap();
    let preview = project.run(
        &["inspect", "--scene", file, "--commands", "move.json"],
        true,
    );
    assert_ne!(preview["scene"], before["scene"]);
    let unchanged = project.run(&["inspect", "--scene", file], true);
    assert_eq!(unchanged["scene"], before["scene"]);
    project.run(
        &[
            "apply",
            "--scene",
            file,
            "--commands",
            "move.json",
            "--out",
            file,
        ],
        true,
    );
    let after = project.run(&["inspect", "--scene", file], true);
    assert_eq!(after["scene"], preview["scene"]);
    let island = after["scene"]["objects"]
        .as_array()
        .unwrap()
        .iter()
        .find(|o| o["id"] == "island")
        .unwrap();
    assert_eq!(island["position"][1], 0.125);
}

#[test]
fn invalid_batch_does_not_truncate_project() {
    let project = Project::new();
    project.run(&["demo", "--out", "scene.json"], true);
    let original = fs::read(project.0.join("scene.json")).unwrap();
    let commands = r#"{"version":1,"commands":[{"op":"delete_object","id":"island"},{"op":"delete_object","id":"missing"}]}"#;
    fs::write(project.0.join("batch.json"), commands).unwrap();
    let failure = project.run(
        &[
            "apply",
            "--scene",
            "scene.json",
            "--commands",
            "batch.json",
            "--out",
            "scene.json",
        ],
        false,
    );
    assert_eq!(failure["error"]["path"], "commands[1].id");
    assert_eq!(failure["error"]["code"], "unknown_id");
    assert_eq!(fs::read(project.0.join("scene.json")).unwrap(), original);
}

#[test]
fn render_writes_reproducible_non_flat_rgb_png() {
    let project = Project::new();
    let args = [
        "render", "--out", "shot.png", "--width", "160", "--height", "90",
    ];
    let report = project.run(&args, true);
    assert_eq!(report["width"], 160);
    assert_eq!(report["height"], 90);
    let bytes = fs::read(project.0.join("shot.png")).unwrap();
    let mut reader = png::Decoder::new(bytes.as_slice()).read_info().unwrap();
    let mut pixels = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut pixels).unwrap();
    assert_eq!((info.width, info.height), (160, 90));
    assert_eq!(info.color_type, png::ColorType::Rgb);
    assert!(pixels
        .as_chunks::<3>()
        .0
        .iter()
        .any(|rgb| rgb != &pixels[..3]));
    project.run(&args, true);
    assert_eq!(fs::read(project.0.join("shot.png")).unwrap(), bytes);
    // A command preview must affect the rendered pixels, not just the report.
    let commands = r#"{"version":1,"commands":[{"op":"delete_object","id":"island"}]}"#;
    fs::write(project.0.join("edit.json"), format!("\u{feff}{commands}")).unwrap();
    let mut edited = args.to_vec();
    edited.extend(["--commands", "edit.json"]);
    project.run(&edited, true);
    assert_ne!(fs::read(project.0.join("shot.png")).unwrap(), bytes);
}

#[test]
fn bench_separates_warmup_and_reports_memory_and_latency() {
    let project = Project::new();
    let report = project.run(
        &[
            "bench",
            "--backend",
            "cpu",
            "--width",
            "96",
            "--height",
            "60",
            "--warmup",
            "2",
            "--frames",
            "5",
        ],
        true,
    );
    assert_eq!(report["backend"], "software");
    assert_eq!(report["frames"], 5);
    assert_eq!(report["warmup"], 2);
    assert_eq!(report["uncached_shadows"], false);
    let fresh = project.run(
        &[
            "bench",
            "--width",
            "96",
            "--height",
            "60",
            "--frames",
            "1",
            "--warmup",
            "0",
            "--uncached-shadows",
        ],
        true,
    );
    assert_eq!(fresh["uncached_shadows"], true);
    assert_eq!(fresh["p50_ms"], fresh["p95_ms"]);
    assert!(report["fps"].as_f64().unwrap() > 0.);
    let median = report["p50_ms"].as_f64().unwrap();
    assert!(median > 0. && report["p95_ms"].as_f64().unwrap() >= median);
    assert!(report["renderer_bytes"].as_u64().unwrap() >= 96 * 60 * 4);
    assert!(report["geometry"]["buffer_bytes"].as_u64().unwrap() > 0);
    #[cfg(any(windows, target_os = "linux"))]
    assert!(report["rss_bytes"].as_u64().unwrap() > 0);
    assert_eq!(fs::read_dir(&project.0).unwrap().count(), 0);
}

fn bench_phase_timing(report: &Value) {
    let phases = report["phase_timings"].as_object().unwrap();
    assert_eq!(phases.len(), 2);
    assert_eq!(phases["version"], 1);
    let elapsed = phases["scene_input_ms"].as_f64().unwrap();
    assert!(elapsed.is_finite() && elapsed >= 0.);
    assert!(report["generation_ms"]
        .as_f64()
        .is_some_and(|v| v.is_finite() && v >= 0.));
}

#[test]
fn bench_phase_timings_opt_in_preserves_legacy_shape() {
    let project = Project::new();
    let cpu = [
        "bench",
        "--backend",
        "cpu",
        "--preset",
        "empty",
        "--width",
        "17",
        "--height",
        "11",
        "--frames",
        "1",
        "--warmup",
        "0",
    ];
    let legacy = project.run(&cpu, true);
    let legacy_keys = [
        "ok",
        "command",
        "generation_ms",
        "geometry",
        "warmup",
        "warmup_ms",
        "frames",
        "uncached_shadows",
        "elapsed_ms",
        "fps",
        "min_ms",
        "max_ms",
        "mean_ms",
        "p50_ms",
        "p95_ms",
        "renderer_bytes_after_warmup",
        "rss_bytes_after_warmup",
        "rss_bytes",
        "executable_bytes",
        "debug_assertions",
        "backend",
        "renderer_bytes",
        "width",
        "height",
    ];
    let ordinary = legacy.as_object().unwrap();
    assert_eq!(ordinary.len(), legacy_keys.len());
    assert!(legacy_keys.iter().all(|key| ordinary.contains_key(*key)));
    let args = [cpu.as_slice(), &["--phase-timings"]].concat();
    let mut measured = project.run(&args, true);
    bench_phase_timing(&measured);
    measured.as_object_mut().unwrap().remove("phase_timings");
    assert!(ordinary.keys().eq(measured.as_object().unwrap().keys()));
    for field in [
        "ok",
        "command",
        "geometry",
        "warmup",
        "frames",
        "uncached_shadows",
        "debug_assertions",
        "backend",
        "renderer_bytes",
        "renderer_bytes_after_warmup",
        "width",
        "height",
    ] {
        assert_eq!(legacy[field], measured[field], "{field}");
    }
    assert_eq!(measured["backend"], "software");
    assert_eq!(measured["p50_ms"], measured["p95_ms"]);
    assert_eq!(measured["geometry"]["triangles"], 0);
    assert_eq!(fs::read_dir(&project.0).unwrap().count(), 0);
}

#[test]
fn bench_phase_timings_reads_native_file_and_applies_edits() {
    let project = Project::new();
    project.run(&["demo", "--preset", "empty", "--out", "empty.json"], true);
    let native = fs::read(project.0.join("empty.json")).unwrap();
    fs::write(
        project.0.join("add.json"),
        r#"{"version":1,"commands":[{"op":"create_object","object":{"id":"first","position":[0,0,0],"geometry":{"kind":"box","size":[1,1,1]},"material":{"base_color":[0.5,0.5,0.5],"roughness":0.5,"metallic":0}}}]}"#,
    )
    .unwrap();
    let input = [
        "bench",
        "--phase-timings",
        "--scene",
        "empty.json",
        "--width",
        "17",
        "--height",
        "11",
        "--frames",
        "1",
        "--warmup",
        "0",
    ];
    let plain = project.run(&input, true);
    bench_phase_timing(&plain);
    assert_eq!(plain["geometry"]["triangles"], 0);
    let edited_args = [input.as_slice(), &["--commands", "add.json"]].concat();
    let edited = project.run(&edited_args, true);
    bench_phase_timing(&edited);
    assert_eq!(edited["geometry"]["triangles"], 12);
    assert_eq!(fs::read(project.0.join("empty.json")).unwrap(), native);
}

#[test]
fn bench_phase_timings_preserves_errors_and_is_not_a_global_option() {
    let project = Project::new();
    for command in ["inspect", "render", "mcp", "window", "trace"] {
        let rejected = project.run(&[command, "--phase-timings"], false);
        assert_eq!(rejected["error"]["code"], "usage");
        assert_eq!(rejected["error"]["path"], "--phase-timings");
        assert!(rejected.get("phase_timings").is_none());
    }
    let duplicate = project.run(&["bench", "--phase-timings", "--phase-timings"], false);
    assert_eq!(duplicate["error"]["path"], "--phase-timings");
    assert_eq!(duplicate["error"]["message"], "duplicate option");
    // Adapter availability is intentionally irrelevant: invalid scene input
    // is rejected first and must use the same envelope on either route.
    for backend in ["cpu", "gpu"] {
        let args = ["bench", "--backend", backend, "--scene", "absent.json"];
        let before = project.run(&args, false);
        let opted_in = [args.as_slice(), &["--phase-timings"]].concat();
        assert_eq!(project.run(&opted_in, false), before);
        assert_eq!(before["error"]["code"], "input_io");
        assert_eq!(before["error"]["path"], "absent.json");
    }
    assert_eq!(fs::read_dir(&project.0).unwrap().count(), 0);
}

#[test]
fn rejects_invalid_flags_and_oversized_inputs_without_writing() {
    let project = Project::new();
    let rejected: &[&[&str]] = &[
        &["unknown"],
        &["render", "--out", "x", "--width", "0"],
        &[
            "render", "--out", "x", "--width", "4096", "--height", "4096",
        ],
        &["bench", "--frames", "0"],
        &["bench", "--warmup", "not-a-number"],
        &["bench", "--width", "1", "--width", "2"],
        &["apply", "--out", "x"],
        &["inspect", "--out", "x"],
        &["demo", "--out"],
        &["window", "--smoke-frames", "0"],
    ];
    for args in rejected {
        project.run(args, false);
    }
    assert_eq!(fs::read_dir(&project.0).unwrap().count(), 0);
    let large = project.0.join("large.json");
    for (flag, limit) in [("--scene", 48 * 1024 * 1024), ("--commands", 256 * 1024)] {
        fs::File::create(&large)
            .unwrap()
            .set_len(limit + 1)
            .unwrap();
        let report = project.run(&["inspect", flag, "large.json"], false);
        assert_eq!(report["error"]["code"], "input_too_large");
    }
}

#[test]
fn render_does_not_destroy_input_when_output_aliases_scene() {
    let project = Project::new();
    project.run(&["demo", "--out", "scene.json"], true);
    let path = project.0.join("scene.json");
    let before = fs::read(&path).unwrap();
    project.run(
        &["render", "--scene", "scene.json", "--out", "./scene.json"],
        false,
    );
    assert_eq!(fs::read(path).unwrap(), before);
}

#[test]
fn failed_output_does_not_leave_temp_files() {
    let project = Project::new();
    fs::create_dir(project.0.join("taken")).unwrap();
    project.run(&["demo", "--out", "taken"], false);
    assert_eq!(fs::read_dir(&project.0).unwrap().count(), 1);
    assert!(project.0.join("taken").is_dir());
    #[cfg(unix)]
    {
        let link = project.0.join("link.json");
        let original = project.0.join("asset.json");
        fs::write(&original, "keep me").unwrap();
        std::os::unix::fs::symlink(&original, &link).unwrap();
        project.run(&["demo", "--out", "link.json"], false);
        assert!(link.is_symlink());
        assert_eq!(fs::read_to_string(original).unwrap(), "keep me");
    }
}

#[cfg(not(feature = "desktop"))]
#[test]
fn default_command_explains_missing_desktop_feature() {
    let project = Project::new();
    let report = project.run(&[], false);
    assert_eq!(report["error"]["code"], "desktop_disabled");
}

#[test]
fn export_publishes_a_complete_glb() {
    let project = Project::new();
    let report = project.run(&["export", "--out", "model.glb"], true);
    let bytes = fs::read(project.0.join("model.glb")).unwrap();
    assert_eq!(&bytes[..8], b"glTF\x02\x00\x00\x00");
    assert_eq!(
        u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize,
        bytes.len()
    );
    assert_eq!(report["output_bytes"], bytes.len());
    assert_eq!(fs::read_dir(&project.0).unwrap().count(), 1);
}

#[test]
fn explicit_backend_selection_never_silently_falls_back() {
    let project = Project::new();
    let bad = project.run(&["render", "--backend", "other", "--out", "x.png"], false);
    assert_eq!(bad["error"]["code"], "usage");
    assert_eq!(bad["error"]["path"], "--backend");
    #[cfg(not(feature = "gpu"))]
    {
        let disabled = project.run(&["render", "--backend", "gpu", "--out", "x.png"], false);
        assert_eq!(disabled["error"]["code"], "gpu_disabled");
    }
    assert!(!project.0.join("x.png").exists());
}

#[test]
fn refuses_mislabeled_outputs_without_touching_existing_or_new_paths() {
    let project = Project::new();
    project.run(
        &["export", "--preset", "studio", "--out", "source.glb"],
        true,
    );
    fs::write(
        project.0.join("box.rozz"),
        "box \"Box\" {size:[1m,1m,1m]}\n",
    )
    .unwrap();
    let cases: &[(&[&str], &str)] = &[
        (&["export", "--preset", "studio"], "usd"),
        (&["export-animation", "--preset", "human"], "gltf"),
        (&["render", "--preset", "studio"], "webp"),
        (&["trace", "--preset", "studio", "--hdr"], "exr"),
        (&["import", "--asset", "source.glb"], "glb"),
        (&["demo", "--preset", "studio"], "png"),
        (
            &["apply", "--preset", "studio", "--script", "box.rozz"],
            "ply",
        ),
        (&["compile", "--script", "box.rozz"], "glb"),
    ];
    for (command, ext) in cases {
        let out = format!("existing.{ext}");
        let new = format!("missing.{ext}");
        fs::write(project.0.join(&out), b"unrelated bytes").unwrap();
        for path in [&out, &new] {
            let mut args = command.to_vec();
            args.extend(["--out", path]);
            let report = project.run(&args, false);
            assert_eq!(report["error"]["code"], "output_format");
            assert_eq!(report["error"]["path"], "--out");
        }
        assert_eq!(fs::read(project.0.join(out)).unwrap(), b"unrelated bytes");
        assert!(!project.0.join(new).exists());
    }
    for name in ["native.JsOn", "native"] {
        project.run(&["demo", "--preset", "studio", "--out", name], true);
    }
    assert_eq!(
        fs::read(project.0.join("native.JsOn")).unwrap(),
        fs::read(project.0.join("native")).unwrap()
    );
}

#[test]
fn cpu_render_jpeg_is_sequential_444_and_case_insensitive() {
    let project = Project::new();
    let mut encoded = None;
    for name in ["raster.jpg", "Raster.JpEg"] {
        let report = project.run(
            &[
                "render",
                "--preset",
                "studio",
                "--backend",
                "cpu",
                "--out",
                name,
                "--width",
                "159",
                "--height",
                "91",
            ],
            true,
        );
        assert_eq!(report["format"], "jpeg");
        assert_eq!(report["backend"], "software");
        assert!(report["jpeg_ms"].as_f64().is_some());
        assert!(report.get("png_ms").is_none());
        let bytes = fs::read(project.0.join(name)).unwrap();
        assert!(bytes.starts_with(&[0xff, 0xd8]));
        assert!(bytes.ends_with(&[0xff, 0xd9]));
        // Walk length-bearing image header markers. JPEG baseline SOF0
        // describes exact dimensions and each component's sampling.
        let mut i = 2;
        let mut saw_frame = false;
        while i + 4 < bytes.len() && bytes[i] == 0xff {
            let marker = bytes[i + 1];
            let len = usize::from(u16::from_be_bytes([bytes[i + 2], bytes[i + 3]]));
            assert!(len >= 2 && i + 2 + len <= bytes.len());
            if marker == 0xc0 {
                let header = &bytes[i + 4..i + 2 + len];
                assert_eq!(&header[..6], &[8, 0, 91, 0, 159, 3]);
                assert_eq!([header[7], header[10], header[13]], [0x11; 3]);
                saw_frame = true;
                break;
            }
            assert_ne!(marker, 0xda, "scan before baseline frame");
            i += 2 + len;
        }
        assert!(saw_frame);
        if let Some(expected) = &encoded {
            assert_eq!(expected, &bytes);
        }
        encoded = Some(bytes);
    }
}

#[test]
fn jpeg_incompatible_backends_and_formats_leave_destinations_untouched() {
    let project = Project::new();
    let existing = project.0.join("existing.jpg");
    fs::write(&existing, b"exact original bytes").unwrap();
    let cases: &[&[&str]] = &[
        &["render", "--backend", "gpu"],
        &["trace"],
        &["trace", "--hdr"],
    ];
    for command in cases {
        for name in ["existing.jpg", "missing.jpeg"] {
            let mut args = command.to_vec();
            args.extend(["--out", name]);
            let report = project.run(&args, false);
            assert_eq!(report["error"]["code"], "output_format");
            assert_eq!(report["error"]["path"], "--out");
        }
        assert_eq!(fs::read(&existing).unwrap(), b"exact original bytes");
        assert!(!project.0.join("missing.jpeg").exists());
    }
    assert_eq!(fs::read_dir(&project.0).unwrap().count(), 1);
}

#[test]
fn jpeg_render_does_not_replace_read_only_destination_or_leave_temp_files() {
    let project = Project::new();
    let existing = project.0.join("existing.jpeg");
    let original = b"exact read-only original";
    fs::write(&existing, original).unwrap();
    let permissions = fs::metadata(&existing).unwrap().permissions();
    let mut read_only = permissions.clone();
    read_only.set_readonly(true);
    fs::set_permissions(&existing, read_only).unwrap();
    let report = project.run(
        &[
            "render",
            "--preset",
            "studio",
            "--out",
            "existing.jpeg",
            "--width",
            "16",
            "--height",
            "16",
        ],
        false,
    );
    fs::set_permissions(&existing, permissions).unwrap();
    assert_eq!(report["error"]["code"], "output_io");
    assert_eq!(fs::read(existing).unwrap(), original);
    assert_eq!(fs::read_dir(&project.0).unwrap().count(), 1);
}

#[test]
fn usda_static_export_writes_world_space_triangles_and_authored_normals() {
    let project = Project::new();
    let scene = serde_json::json!({
        "version": 1,
        "camera": {"eye": [0, 2, 6], "target": [0, 0, 0], "fov_y_deg": 45},
        "light": {"direction": [0, 1, 0], "color": [1, 1, 1], "intensity": 1},
        "objects": [{
            "id": "plate", "position": [2, 3, 4],
            "material": {"base_color": [1, 0, 0], "roughness": 1, "metallic": 0},
            "geometry": {
                "kind": "mesh",
                "positions": [[0, 0, 0], [0, 0, 1], [1, 0, 0]],
                "indices": [0, 1, 2],
                "normals": [[0, 0.6, 0.8], [0, 0.6, 0.8], [0, 0.6, 0.8]]
            }
        }]
    });
    fs::write(project.0.join("plate.json"), scene.to_string()).unwrap();
    let report = project.run(
        &["export", "--scene", "plate.json", "--out", "plate.UsDa"],
        true,
    );
    let output = fs::read_to_string(project.0.join("plate.UsDa")).unwrap();
    assert!(output.starts_with("#usda 1.0\n"));
    assert!(output.contains("upAxis = \"Y\""));
    assert!(output.contains("metersPerUnit = 1"));
    assert!(output.contains("def Mesh \"Mesh_0\""));
    assert!(output.contains("uniform token subdivisionScheme = \"none\""));
    assert!(output.contains("int[] faceVertexCounts = [3]"));
    assert!(output.contains("int[] faceVertexIndices = [0, 1, 2]"));
    assert!(output.contains("point3f[] points = [(2, 3, 4), (2, 3, 5), (3, 3, 4)]"));
    assert!(output.contains("normal3f[] normals = [(0, 0.6, 0.8), (0, 0.6, 0.8), (0, 0.6, 0.8)]"));
    assert!(output.contains("interpolation = \"vertex\""));
    assert!(!output.contains("primvars:st"));
    assert_eq!(report["format"], "usda");
    assert_eq!(report["scope"], "geometry_only");
    assert_eq!(report["output_bytes"], output.len());
    assert_eq!(fs::read_dir(&project.0).unwrap().count(), 2);
}

#[test]
fn usda_is_export_only_and_does_not_enable_other_usd_suffixes() {
    let project = Project::new();
    for (cmd, out) in [
        ("export-animation", "asset.usda"),
        ("export", "asset.usd"),
        ("export", "asset.usdc"),
        ("export", "asset.usdz"),
    ] {
        let path = project.0.join(out);
        fs::write(&path, b"existing").unwrap();
        let report = project.run(&[cmd, "--out", out], false);
        assert_eq!(report["error"]["code"], "output_format");
        assert_eq!(fs::read(path).unwrap(), b"existing");
    }
    project.run(&["export", "--out", "asset"], true);
    assert_eq!(&fs::read(project.0.join("asset")).unwrap()[..4], b"glTF");
}

#[test]
fn usda_uv0_is_vertex_st_with_unclamped_lower_left_image_origin() {
    let project = Project::new();
    let mut base: Value =
        serde_json::from_str(include_str!("../examples/studio.scene.json")).unwrap();
    base["objects"] = serde_json::json!([{
        "id": "plate", "position": [0, 0, 0],
        "material": {"base_color": [1, 0, 0], "roughness": 1, "metallic": 0},
        "geometry": {"kind": "mesh", "positions": [[0,0,0],[1,0,0],[0,1,0]], "indices": [0,1,2],
            "uv": [[-0.25,1.5],[0.5,0.125],[1.25,-0.125]]}
    }]);
    fs::write(project.0.join("uv.json"), base.to_string()).unwrap();
    project.run(&["export", "--scene", "uv.json", "--out", "uv.usda"], true);
    let output = fs::read_to_string(project.0.join("uv.usda")).unwrap();
    let (_, st) = output.split_once("texCoord2f[] primvars:st = [").unwrap();
    let (values, metadata) = st.split_once("] (").unwrap();
    let coords: Vec<f32> = values
        .split(['(', ')', ','])
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(|v| v.parse().unwrap())
        .collect();
    assert_eq!(coords, [-0.25, -0.5, 0.5, 0.875, 1.25, 1.125]);
    assert!(metadata
        .trim_start()
        .starts_with("interpolation = \"vertex\""));
}

#[test]
fn texture_convert_retains_authored_mip_alpha_and_reports_source_chain() {
    let project = Project::new();
    fs::write(
        project.0.join("sample.KTX2"),
        include_bytes!("fixtures/ktx2-khronos-4.4.2-rgba8-srgb-5x3.ktx2"),
    )
    .unwrap();
    let r = project.run(
        &[
            "texture-convert",
            "--asset",
            "sample.KTX2",
            "--out",
            "level.PNG",
            "--mip",
            "1",
        ],
        true,
    );
    assert_eq!(
        r["authored_mips"],
        serde_json::json!([{"level":0,"width":5,"height":3},{"level":1,"width":2,"height":1},{"level":2,"width":1,"height":1}])
    );
    assert_eq!(r["selected_mip"], 1);
    assert_eq!(r["source_orientation"], "rd");
    let decoder = png::Decoder::new(fs::File::open(project.0.join("level.PNG")).unwrap());
    let mut reader = decoder.read_info().unwrap();
    assert_eq!(
        reader.info().srgb,
        Some(png::SrgbRenderingIntent::Perceptual)
    );
    let mut out = vec![0; reader.output_buffer_size()];
    let frame = reader.next_frame(&mut out).unwrap();
    assert_eq!(
        (frame.width, frame.height, frame.color_type, frame.bit_depth),
        (2, 1, png::ColorType::Rgba, png::BitDepth::Eight)
    );
    assert_eq!(out, [0xef, 0xdd, 0xbb, 0x02, 0x3a, 0xb5, 0x71, 0xa5]);
}

#[test]
fn texture_convert_invalid_input_leaves_existing_output_intact() {
    let project = Project::new();
    let good = include_bytes!("fixtures/ktx2-rgba8-srgb-5x3.ktx2");
    fs::write(project.0.join("broken.ktx2"), &good[..good.len() - 1]).unwrap();
    let output = project.0.join("out.png");
    fs::write(&output, b"keep").unwrap();
    let err = project.run(
        &[
            "texture-convert",
            "--asset",
            "broken.ktx2",
            "--out",
            "out.png",
        ],
        false,
    );
    assert_eq!(err["error"]["code"], "ktx2_invalid");
    assert_eq!(fs::read(output).unwrap(), b"keep");
}

fn bake_source(project: &Project) {
    fs::write(
        project.0.join("base.json"),
        include_str!("../examples/human.scene.json"),
    )
    .unwrap();
    fs::write(
        project.0.join("nose.json"),
        include_str!("../examples/human-nose.commands.json"),
    )
    .unwrap();
    project.run(
        &[
            "apply",
            "--scene",
            "base.json",
            "--commands",
            "nose.json",
            "--out",
            "bent.json",
        ],
        true,
    );
}

fn named_bake<'a>(scene: &'a str, actor: &'a str, name: &'a str) -> [&'a str; 7] {
    [
        "export",
        "--scene",
        scene,
        "--actor",
        actor,
        "--bake-point-bend",
        name,
    ]
}

#[test]
fn explicit_static_glb_point_bend_bakes_only_the_named_geometry() {
    let project = Project::new();
    bake_source(&project);
    project.run(
        &["export", "--scene", "base.json", "--out", "before.glb"],
        true,
    );
    let source = fs::read(project.0.join("bent.json")).unwrap();
    let report = project.run(
        &[
            &named_bake("bent.json", "adult_manikin", "nose")[..],
            &["--out", "model.GLB"],
        ]
        .concat(),
        true,
    );
    assert_eq!(
        report["point_bend_bake"],
        serde_json::json!({
            "actor":"adult_manikin","controller_id":"nose","mode":"static_bind",
            "editable_controller":false,"rig":false,"animation":false
        })
    );
    assert_eq!(fs::read(project.0.join("bent.json")).unwrap(), source);
    let read = |name| {
        let bytes = fs::read(project.0.join(name)).unwrap();
        assert_eq!(&bytes[..4], b"glTF");
        let json_end = 20 + u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let doc: Value = serde_json::from_slice(&bytes[20..json_end]).unwrap();
        assert!(
            doc.get("skins").is_none()
                && doc.get("animations").is_none()
                && doc.get("extras").is_none()
        );
        (doc, bytes[json_end + 8..].to_vec())
    };
    let (old, a) = read("before.glb");
    let (new, b) = read("model.GLB");
    assert_eq!(old["meshes"], new["meshes"]);
    assert_eq!(old["materials"], new["materials"]);
    assert_eq!(old["bufferViews"], new["bufferViews"]);
    let offset = |i: usize| {
        new["bufferViews"].as_array().unwrap()[i]["byteOffset"]
            .as_u64()
            .unwrap() as usize
    };
    let first_indices = offset(1);
    assert_eq!(&a[first_indices..], &b[first_indices..]); // all indices plus all ground geometry
    let data = &a[..first_indices];
    let alt = &b[..first_indices];
    let changed = data
        .as_chunks::<24>()
        .0
        .iter()
        .zip(alt.as_chunks::<24>().0)
        .filter(|(x, y)| x[..12] != y[..12])
        .count();
    assert!((290..=300).contains(&changed), "{changed}");
    assert_ne!(data, alt);
}

#[test]
fn explicit_static_glb_point_bend_rejects_without_touching_outputs() {
    let project = Project::new();
    bake_source(&project);
    let mut scene: Value =
        serde_json::from_slice(&fs::read(project.0.join("bent.json")).unwrap()).unwrap();
    let mut other = scene["objects"][0].clone();
    other["id"] = serde_json::json!("other");
    scene["objects"].as_array_mut().unwrap().push(other);
    fs::write(
        project.0.join("two.json"),
        serde_json::to_vec(&scene).unwrap(),
    )
    .unwrap();
    fs::write(
        project.0.join("bent.glb"),
        fs::read(project.0.join("bent.json")).unwrap(),
    )
    .unwrap();
    let bake = |scene, actor, name| named_bake(scene, actor, name).to_vec();
    let attempted = bake("bent.json", "adult_manikin", "nose");
    let mut as_animation = attempted.clone();
    as_animation[0] = "export-animation";
    let reject = |args: Vec<&str>, filename, code| {
        let output = project.0.join(filename);
        let full = [args.as_slice(), &["--out", filename]].concat();
        for exists in [false, true] {
            if output.exists() {
                fs::remove_file(&output).unwrap();
            }
            if exists {
                fs::write(&output, b"unchanged").unwrap();
            }
            let report = project.run(&full, false);
            assert_eq!(report["error"]["code"], code, "{full:?}: {report}");
            if exists {
                assert_eq!(fs::read(&output).unwrap(), b"unchanged");
            } else {
                assert!(!output.exists(), "{full:?}");
            }
        }
    };
    reject(attempted[..3].to_vec(), "sentinel.glb", "point_bend_export");
    reject(
        as_animation[..5].to_vec(),
        "sentinel.glb",
        "point_bend_export",
    );
    reject(as_animation, "sentinel.glb", "usage");
    reject(
        vec![
            "render",
            "--scene",
            "bent.json",
            "--bake-point-bend",
            "nose",
        ],
        "sentinel.png",
        "usage",
    );
    reject(attempted[..5].to_vec(), "sentinel.glb", "usage");
    reject(
        [&attempted[..3], &attempted[5..]].concat(),
        "sentinel.glb",
        "usage",
    );
    reject(
        [&["export", "--preset", "human"], &attempted[3..]].concat(),
        "sentinel.glb",
        "usage",
    );
    for extra in [
        ["--commands", "nose.json"],
        ["--script", "edit.rozz"],
        ["--clip", "wave"],
        ["--time", "0"],
    ] {
        reject(
            [attempted.as_slice(), &extra].concat(),
            "sentinel.glb",
            "usage",
        );
    }
    for id in ["absent", "studio_ground"] {
        reject(bake("bent.json", id, "nose"), "sentinel.glb", "not_human");
    }
    for (file, name) in [
        ("bent.json", "Nose"),
        ("bent.json", "missing"),
        ("base.json", "nose"),
    ] {
        reject(
            bake(file, "adult_manikin", name),
            "sentinel.glb",
            "unknown_point_bend",
        );
    }
    reject(
        bake("two.json", "adult_manikin", "nose"),
        "sentinel.glb",
        "point_bend_export",
    );
    for name in ["sentinel", "sentinel.usda", "sentinel.obj", ".glb"] {
        reject(attempted.clone(), name, "output_format");
    }
    let input = project.0.join("bent.glb");
    let before = fs::read(&input).unwrap();
    let report = project.run(
        &[
            "export",
            "--scene",
            "bent.glb",
            "--actor",
            "adult_manikin",
            "--bake-point-bend",
            "nose",
            "--out",
            "bent.glb",
        ],
        false,
    );
    assert_eq!(report["error"]["code"], "output_conflict");
    assert_eq!(fs::read(input).unwrap(), before);
}

#[test]
fn an_explicit_neutral_controller_bake_has_identical_plain_glb_bytes() {
    let project = Project::new();
    bake_source(&project);
    let mut scene: Value =
        serde_json::from_slice(&fs::read(project.0.join("bent.json")).unwrap()).unwrap();
    scene["objects"][0]["geometry"]["point_bend"]["angle_deg"] = serde_json::json!(0);
    let path = project.0.join("neutral.json");
    fs::write(&path, serde_json::to_vec(&scene).unwrap()).unwrap();
    assert_eq!(
        project.run(
            &["export", "--scene", "neutral.json", "--out", "ignored.glb"],
            false
        )["error"]["code"],
        "point_bend_export"
    );
    let neutral = project.run(
        &[
            "export",
            "--scene",
            "neutral.json",
            "--actor",
            "adult_manikin",
            "--bake-point-bend",
            "nose",
            "--out",
            "neutral.glb",
        ],
        true,
    );
    let plain = project.run(
        &[
            "export",
            "--scene",
            "base.json",
            "--out",
            "legacy_extensionless",
        ],
        true,
    );
    assert!(neutral.get("point_bend_bake").is_some());
    assert!(plain.get("point_bend_bake").is_none());
    assert_eq!(
        fs::read(project.0.join("neutral.glb")).unwrap(),
        fs::read(project.0.join("legacy_extensionless")).unwrap()
    );
}

#[test]
fn texture_convert_png_round_trip_keeps_straight_alpha_and_rgb_under_zero() {
    let project = Project::new();
    let px = [
        19, 62, 179, 0, 50, 63, 62, 1, 157, 42, 182, 127, 190, 87, 231, 255,
    ];
    let file = fs::File::create(project.0.join("original.png")).unwrap();
    let mut input = png::Encoder::new(file, 4, 1);
    input.set_depth(png::BitDepth::Eight);
    input.set_color(png::ColorType::Rgba);
    input.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    let mut writer = input.write_header().unwrap();
    writer.write_image_data(&px).unwrap();
    writer.finish().unwrap();
    let r = project.run(
        &[
            "texture-convert",
            "--asset",
            "original.png",
            "--out",
            "packed.ktx2",
        ],
        true,
    );
    assert_eq!(
        r["authored_mips"],
        serde_json::json!([{"level": 0, "width": 4, "height": 1}])
    );
    let r = project.run(
        &[
            "texture-convert",
            "--asset",
            "packed.ktx2",
            "--out",
            "again.png",
        ],
        true,
    );
    assert_eq!(r["source_orientation"], "rd");
    let input = fs::File::open(project.0.join("again.png")).unwrap();
    let mut dec = png::Decoder::new(input).read_info().unwrap();
    let mut image = [0u8; 16];
    dec.next_frame(&mut image).unwrap();
    assert_eq!(image, px);
}

#[test]
fn texture_convert_untagged_png_is_rejected_without_replacing_destination() {
    let project = Project::new();
    let file = fs::File::create(project.0.join("unknown.png")).unwrap();
    let mut input = png::Encoder::new(file, 1, 1);
    input.set_color(png::ColorType::Rgb);
    let mut writer = input.write_header().unwrap();
    writer.write_image_data(&[17, 230, 125]).unwrap();
    writer.finish().unwrap();
    let output = project.0.join("existing.ktx2");
    fs::write(&output, b"keep").unwrap();
    let r = project.run(
        &[
            "texture-convert",
            "--asset",
            "unknown.png",
            "--out",
            "existing.ktx2",
        ],
        false,
    );
    assert_eq!(r["error"]["code"], "png_unsupported");
    assert_eq!(fs::read(output).unwrap(), b"keep");
}

#[test]
fn opt_in_wave_point_bend_bind_bake_is_named_and_keeps_source_and_legacy_controls() {
    let project = Project::new();
    bake_source(&project);
    let path = project.0.join("bent.json");
    let mut scene: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    let mut other = scene["objects"][0].clone();
    other["id"] = serde_json::json!("another_actor");
    other["geometry"]["point_bend"]["id"] = serde_json::json!("other_bend");
    scene["objects"].as_array_mut().unwrap().insert(0, other);
    let source = serde_json::to_vec(&scene).unwrap();
    fs::write(&path, &source).unwrap();
    let use_bake = [
        "export-animation",
        "--scene",
        "bent.json",
        "--actor",
        "adult_manikin",
        "--clip",
        "wave",
        "--bake-point-bend",
        "nose",
    ];
    let outcome = project.run(
        &[use_bake.as_slice(), &["--fps", "12", "--out", "wave.GLB"]].concat(),
        true,
    );
    assert_eq!(outcome["joints"], 163);
    assert_eq!(outcome["keys"], 33);
    assert_eq!(
        outcome["point_bend_bake"],
        serde_json::json!({
            "actor":"adult_manikin","controller_id":"nose","mode":"animated_wave_bind",
            "editable_controller":false,"rig":true,"animation":true
        })
    );
    assert_eq!(fs::read(&path).unwrap(), source);
    assert_eq!(&fs::read(project.0.join("wave.GLB")).unwrap()[..4], b"glTF");
    let reject = |args: &[&str], dest, code| {
        let full = [args, &["--out", dest]].concat();
        let file = project.0.join(dest);
        for existing in [false, true] {
            if file.exists() {
                fs::remove_file(&file).unwrap();
            }
            if existing {
                fs::write(&file, b"prior").unwrap();
            }
            let err = project.run(&full, false);
            assert_eq!(err["error"]["code"], code, "{full:?}: {err}");
            if existing {
                assert_eq!(fs::read(&file).unwrap(), b"prior");
            } else {
                assert!(!file.exists(), "{full:?}");
            }
        }
    };
    reject(&use_bake[..7], "sentinel.glb", "point_bend_export");
    reject(
        &[&use_bake[..5], &use_bake[7..]].concat(),
        "sentinel.glb",
        "usage",
    );
    reject(
        &[&use_bake[..3], &use_bake[5..]].concat(),
        "sentinel.glb",
        "usage",
    );
    for (index, replacement, code) in [
        (2, "base.json", "unknown_point_bend"),
        (4, "studio_ground", "not_human"),
        (4, "another_actor", "unknown_point_bend"),
        (4, "absent", "not_human"),
        (6, "idle", "usage"),
        (6, "walk", "usage"),
        (6, "run", "usage"),
        (8, "Nose", "unknown_point_bend"),
    ] {
        let mut bad = use_bake;
        bad[index] = replacement;
        reject(&bad, "sentinel.glb", code);
    }
    for suffix in ["sentinel", "sentinel.usda", "sentinel.stl", ".glb"] {
        reject(&use_bake, suffix, "output_format");
    }
    reject(
        &[use_bake.as_slice(), &["--commands", "nose.json"]].concat(),
        "sentinel.glb",
        "usage",
    );
    let mut one: Value = serde_json::from_slice(&source).unwrap();
    one["objects"].as_array_mut().unwrap().remove(0);
    fs::write(&path, serde_json::to_vec(&one).unwrap()).unwrap();
    let stat = project.run(
        &[
            named_bake("bent.json", "adult_manikin", "nose").as_slice(),
            &["--out", "static.glb"],
        ]
        .concat(),
        true,
    );
    assert_eq!(stat["point_bend_bake"]["mode"], "static_bind");
    one["objects"][0]["geometry"]["point_bend"]["angle_deg"] = serde_json::json!(0.);
    fs::write(&path, serde_json::to_vec(&one).unwrap()).unwrap();
    project.run(
        &[use_bake.as_slice(), &["--out", "neutral.glb"]].concat(),
        true,
    );
    let normal = project.run(
        &[
            "export-animation",
            "--scene",
            "base.json",
            "--actor",
            "adult_manikin",
            "--clip",
            "wave",
            "--out",
            "extensionless",
        ],
        true,
    );
    assert!(normal.get("point_bend_bake").is_none());
    assert_eq!(
        fs::read(project.0.join("neutral.glb")).unwrap(),
        fs::read(project.0.join("extensionless")).unwrap()
    );
}

#[test]
fn rig_surface_tutorials_follow_the_selected_morphed_actor_in_bind_space() {
    let project = Project::new();
    let path = project.0.join("two-actors.json");
    let mut scene: Value =
        serde_json::from_str(include_str!("../examples/human.scene.json")).unwrap();
    let mut second = scene["objects"][0].clone();
    second["id"] = serde_json::json!("other");
    second["position"] = serde_json::json!([23.4, -0.17, 3.23]);
    for (key, value) in [
        ("height", 2.05),
        ("build", 0.8),
        ("shoulder_width", -0.55),
        ("age", 64.0),
    ] {
        second["geometry"][key] = serde_json::json!(value);
    }
    scene["objects"].as_array_mut().unwrap().push(second);
    let source = serde_json::to_vec(&scene).unwrap();
    fs::write(&path, &source).unwrap();

    // Independent f32 decode of the compact base asset and two actual morph profiles.
    for (actor, height, expected) in [
        (
            "adult_manikin",
            1.76,
            [
                [-0.0012868316, 1.60813665, 0.0530748963],
                [0.0501966327, 1.59123516, 0.0224447157],
            ],
        ),
        (
            "other",
            2.05,
            [
                [-0.0015160549, 1.87311363, 0.0703080148],
                [0.0592279024, 1.85342729, 0.0343302302],
            ],
        ),
    ] {
        let report = project.run(
            &[
                "inspect-rig",
                "--scene",
                "two-actors.json",
                "--actor",
                actor,
            ],
            true,
        );
        let rig = &report["rig"];
        assert_eq!(rig["actor"], actor);
        let surface = &rig["point_bend"]["surface_placement"];
        assert_eq!(surface["sample_set"], "canonical_human_demo_v1");
        assert_eq!(surface["state"], "unbent_morphed_bind");
        assert_eq!(surface["sample_method"], "triangle_centroid");
        let samples = surface["samples"].as_array().unwrap();
        assert_eq!(samples.len(), 2);
        for ((sample, expected_anchor), (name, triangle, vertices, radius)) in
            samples.iter().zip(expected).zip([
                ("nose_demo", 346, [291, 201, 200], 0.028),
                ("cheek_demo", 23291, [11927, 11909, 11937], 0.022),
            ])
        {
            assert_eq!(sample["id"], name);
            assert_eq!(sample["triangle_index"], triangle);
            assert_eq!(sample["vertex_indices"], serde_json::json!(vertices));
            for (coordinate, want) in sample["anchor_m"]
                .as_array()
                .unwrap()
                .iter()
                .zip(expected_anchor)
            {
                assert!(
                    (coordinate.as_f64().unwrap() - want).abs() < 4e-7,
                    "{actor}:{name}"
                );
            }
            assert!(
                (sample["example_radius_m"].as_f64().unwrap() - radius * height / 1.76).abs()
                    < 5e-9
            );
        }
    }
    assert_eq!(fs::read(&path).unwrap(), source);
}

#[test]
fn rig_inspection_reads_the_actual_canonical_bind_used_by_glb() {
    let project = Project::new();
    bake_source(&project);
    let path = project.0.join("bent.json");
    let mut doc: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    doc["objects"][0]["position"] = serde_json::json!([0.43, 0.72, -0.17]);
    doc["objects"][0]["geometry"]["height"] = serde_json::json!(1.97);
    let mut neutral = doc.clone();
    neutral["objects"][0]["geometry"]
        .as_object_mut()
        .unwrap()
        .remove("point_bend");
    fs::write(
        project.0.join("neutral.json"),
        serde_json::to_vec(&neutral).unwrap(),
    )
    .unwrap();
    let source = serde_json::to_vec(&doc).unwrap();
    fs::write(&path, &source).unwrap();
    let report = project.run(
        &[
            "inspect-rig",
            "--scene",
            "bent.json",
            "--actor",
            "adult_manikin",
        ],
        true,
    );
    let info = &report["rig"];
    assert_eq!(report["command"], "inspect-rig");
    assert_eq!(info["actor"], "adult_manikin");
    assert_eq!(info["space"], "object_local_m");
    assert_eq!(
        info["origin_world_m"],
        serde_json::json!([0.43_f32, 0.72_f32, -0.17_f32])
    );
    assert_eq!(info["joint_count"], 163);
    assert_eq!(info["joint_axes"]["anatomical_limits_available"], false);
    assert_eq!(
        info["joint_axes"]["bind_basis_xyz"],
        serde_json::json!([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    );
    assert_eq!(info["point_bend"]["owner"], "adult_manikin");
    assert_eq!(info["point_bend"]["controller"]["id"], "nose");
    assert_eq!(info["point_bend"]["adds_joint"], false);
    assert_eq!(fs::read(&path).unwrap(), source);
    let no_bend = project.run(&["inspect-rig", "--scene", "neutral.json"], true);
    assert!(no_bend["rig"]["point_bend"]["controller"].is_null());
    assert_eq!(no_bend["rig"]["joints"], info["joints"]);
    assert_eq!(
        info["clips"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x["name"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["Idle", "Walk", "Run", "Wave", "Jaw"]
    );
    project.run(
        &[
            "export-animation",
            "--scene",
            "neutral.json",
            "--actor",
            "adult_manikin",
            "--clip",
            "wave",
            "--fps",
            "1",
            "--out",
            "rig.glb",
        ],
        true,
    );
    let glb = fs::read(project.0.join("rig.glb")).unwrap();
    let bin_json_end = 20 + u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let imported: Value = serde_json::from_slice(&glb[20..bin_json_end]).unwrap();
    let bytes = &glb[bin_json_end + 8..];
    let acc = imported["skins"][0]["inverseBindMatrices"]
        .as_u64()
        .unwrap() as usize;
    let view = imported["accessors"][acc]["bufferView"].as_u64().unwrap() as usize;
    let offset = imported["bufferViews"][view]["byteOffset"]
        .as_u64()
        .unwrap() as usize;
    let joints = info["joints"].as_array().unwrap();
    assert_eq!(joints.len(), 163);
    for (i, joint) in joints.iter().enumerate() {
        let from_export = &imported["nodes"][i + 1];
        assert_eq!(joint["index"], i);
        assert_eq!(joint["name"], from_export["name"]);
        assert_eq!(
            joint["bind_translation_to_parent_m"],
            from_export["translation"]
        );
        if let Some(parent) = joint["parent_index"].as_u64().map(|n| n as usize) {
            assert!(parent < i);
            assert!(imported["nodes"][parent + 1]["children"]
                .as_array()
                .unwrap()
                .iter()
                .any(|j| j.as_u64() == Some((i + 1) as u64)));
        } else {
            assert_eq!(i, 0);
        }
        for k in 0..3 {
            let start = offset + i * 64 + (12 + k) * 4;
            let inverse = f32::from_le_bytes(bytes[start..start + 4].try_into().unwrap());
            let head = joint["bind_head_object_m"][k].as_f64().unwrap() as f32;
            assert_eq!((-inverse).to_bits(), head.to_bits(), "{i}:{k}");
        }
    }
}

#[test]
fn rig_inspection_requires_explicit_owner_only_when_ambiguous() {
    let project = Project::new();
    bake_source(&project);
    let mut scene: Value =
        serde_json::from_slice(&fs::read(project.0.join("bent.json")).unwrap()).unwrap();
    let mut second = scene["objects"][0].clone();
    second["id"] = serde_json::json!("other");
    scene["objects"].as_array_mut().unwrap().push(second);
    fs::write(
        project.0.join("two.json"),
        serde_json::to_vec(&scene).unwrap(),
    )
    .unwrap();
    let base = project.run(&["inspect-rig"], true);
    assert_eq!(base["rig"]["joint_count"], 163);
    let error = project.run(&["inspect-rig", "--scene", "two.json"], false);
    assert_eq!(error["error"]["code"], "ambiguous_actor");
    for id in ["missing", "studio_ground"] {
        let error = project.run(
            &["inspect-rig", "--scene", "two.json", "--actor", id],
            false,
        );
        assert_eq!(error["error"]["code"], "not_human");
    }
    assert_eq!(
        project.run(
            &["inspect-rig", "--scene", "two.json", "--actor", "other"],
            true
        )["rig"]["actor"],
        "other"
    );
    assert_eq!(
        project.run(&["inspect-rig", "--preset", "island"], false)["error"]["code"],
        "not_human"
    );
    assert_eq!(
        project.run(&["inspect-rig", "--out", "never.json"], false)["error"]["code"],
        "usage"
    );
    assert!(!project.0.join("never.json").exists());
}

#[test]
fn jaw_is_explicit_and_described_without_changing_motion_export_guards() {
    let project = Project::new();
    bake_source(&project);
    let report = project.run(&["inspect-rig", "--scene", "base.json"], true);
    let clips = report["rig"]["clips"].as_array().unwrap();
    assert_eq!(clips.len(), 5);
    assert!(clips[..4].iter().all(|c| c.get("driver").is_none()));
    assert_eq!(clips[4]["name"], "Jaw");
    assert_eq!(clips[4]["driver"]["joint_index"], 104);
    assert_eq!(
        clips[4]["driver"]["rotation_axis_parent_local"],
        serde_json::json!([1, 0, 0])
    );
    assert_eq!(clips[4]["driver"]["tongue_deformation"], false);
    assert_eq!(clips[4]["driver"]["separate_teeth"], false);
    let result = project.run(
        &[
            "export-animation",
            "--scene",
            "base.json",
            "--clip",
            "jaw",
            "--fps",
            "1",
            "--out",
            "jaw.glb",
        ],
        true,
    );
    assert_eq!(result["clip"], "Jaw");
    assert_eq!(result["joints"], 163);
    assert_eq!(result["keys"], 5);
    let original = fs::read(project.0.join("jaw.glb")).unwrap();
    assert_eq!(&original[..8], b"glTF\x02\0\0\0");
    let n = u32::from_le_bytes(original[12..16].try_into().unwrap()) as usize;
    let json: Value = serde_json::from_slice(&original[20..20 + n]).unwrap();
    let channels = json["animations"][0]["channels"].as_array().unwrap();
    assert_eq!(channels.len(), 1);
    let target = &channels[0]["target"];
    let node = target["node"].as_u64().unwrap() as usize;
    assert_eq!(target["path"], "rotation");
    assert_eq!(json["nodes"][node]["name"], "jaw");
    assert_eq!(
        project.run(
            &[
                "export-animation",
                "--scene",
                "bent.json",
                "--clip",
                "jaw",
                "--out",
                "jaw.glb"
            ],
            false
        )["error"]["code"],
        "point_bend_export"
    );
    assert_eq!(
        project.run(
            &[
                "export-animation",
                "--scene",
                "bent.json",
                "--clip",
                "jaw",
                "--actor",
                "adult_manikin",
                "--bake-point-bend",
                "Nose",
                "--out",
                "jaw.glb"
            ],
            false
        )["error"]["code"],
        "unknown_point_bend"
    );
    assert_eq!(fs::read(project.0.join("jaw.glb")).unwrap(), original);
}

#[test]
fn opaque_authored_normal_map_survives_native_and_static_glb() {
    let project = Project::new();
    let input = include_bytes!("fixtures/normal-authored-uv0.glb");
    fs::write(project.0.join("normal.glb"), input).unwrap();
    project.run(
        &["import", "--asset", "normal.glb", "--out", "normal.json"],
        true,
    );
    let source: Value =
        serde_json::from_slice(&fs::read(project.0.join("normal.json")).unwrap()).unwrap();
    let binding = &source["objects"][0]["normal_texture"];
    assert_eq!(binding["scale"], 1.0);
    assert!(binding["tangents_f32le"]
        .as_str()
        .is_some_and(|s| s.len() == 172));
    project.run(
        &["export", "--scene", "normal.json", "--out", "saved.glb"],
        true,
    );
    project.run(
        &["import", "--asset", "saved.glb", "--out", "round.json"],
        true,
    );
    let round: Value =
        serde_json::from_slice(&fs::read(project.0.join("round.json")).unwrap()).unwrap();
    let rb = &round["objects"][0]["normal_texture"];
    assert_eq!(rb["tangents_f32le"], binding["tangents_f32le"]);
    assert_eq!(
        round["images"][rb["image"].as_u64().unwrap() as usize],
        source["images"][binding["image"].as_u64().unwrap() as usize],
    );
    let rejected = project.run(
        &[
            "export",
            "--scene",
            "normal.json",
            "--out",
            "not-an-obj.obj",
        ],
        false,
    );
    assert_eq!(rejected["error"]["code"], "unsupported_texture_backend");
    assert!(!project.0.join("not-an-obj.obj").exists());
}

#[test]
fn manual_joint_pose_changes_only_opted_in_cpu_frames() {
    let project = Project::new();
    bake_source(&project);
    let path = project.0.join("base.json");
    let source = fs::read(&path).unwrap();
    let base = [
        "render",
        "--scene",
        "base.json",
        "--actor",
        "adult_manikin",
        "--clip",
        "jaw",
        "--time",
        "0",
        "--width",
        "144",
        "--height",
        "136",
    ];
    let ordinary = project.run(
        &[base.as_slice(), &["--out", "ordinary.png"]].concat(),
        true,
    );
    assert!(ordinary.get("joint_pose").is_none());
    let query = [
        "--pose-joint",
        "lowerarm01.L",
        "--pose-axis",
        "0,0,1",
        "--pose-angle-deg",
    ];
    let posed = project.run(
        &[base.as_slice(), &query, &["15", "--out", "active.png"]].concat(),
        true,
    );
    assert_eq!(posed["joint_pose"]["actor"], "adult_manikin");
    assert_eq!(posed["joint_pose"]["joint"], "lowerarm01.L");
    assert_eq!(posed["joint_pose"]["joint_index"], 52);
    assert_eq!(posed["joint_pose"]["direct_weighted_vertices"], 365);
    assert_eq!(posed["joint_pose"]["subtree_weighted_vertices"], 1941);
    assert_eq!(posed["joint_pose"]["composition"], "post_clip_joint_local");
    assert_eq!(posed["joint_pose"]["saved"], false);
    assert_eq!(posed["joint_pose"]["geometry_export_supported"], false);
    let zero = project.run(
        &[base.as_slice(), &query, &["0", "--out", "zero.png"]].concat(),
        true,
    );
    assert_eq!(zero["joint_pose"]["angle_deg"], 0.0);
    assert_eq!(zero["joint_pose"]["fold_check_applied"], false);
    let read = |filename| fs::read(project.0.join(filename)).unwrap();
    assert_ne!(read("ordinary.png"), read("active.png"));
    assert_eq!(read("ordinary.png"), read("zero.png"));
    assert_eq!(fs::read(path).unwrap(), source);
}

#[test]
fn manual_joint_pose_rejects_unweighted_invalid_or_folded_requests_before_output() {
    let project = Project::new();
    bake_source(&project);
    let baseline = [
        "render",
        "--scene",
        "base.json",
        "--actor",
        "adult_manikin",
        "--clip",
        "jaw",
        "--time",
        "0",
    ];
    let fields = |name, axis, angle| {
        vec![
            "--pose-joint",
            name,
            "--pose-axis",
            axis,
            "--pose-angle-deg",
            angle,
        ]
    };
    let reject = |args: &[&str], filename, code| {
        let output = project.0.join(filename);
        let full = [args, &["--out", filename]].concat();
        for exists in [false, true] {
            if output.exists() {
                fs::remove_file(&output).unwrap();
            }
            if exists {
                fs::write(&output, b"sentinel").unwrap();
            }
            let err = project.run(&full, false);
            assert_eq!(err["error"]["code"], code, "{full:?}: {err}");
            if exists {
                assert_eq!(fs::read(&output).unwrap(), b"sentinel");
            } else {
                assert!(!output.exists(), "{full:?}");
            }
        }
    };
    for (name, axis, angle, code) in [
        ("tongue03", "1,0,0", "7", "joint_without_skin"),
        ("nose", "1,0,0", "7", "unknown_joint"),
        ("lowerarm01.l", "0,0,1", "7", "unknown_joint"),
        ("lowerarm01.L", "0,0,0", "7", "invalid_joint_rotation"),
        ("lowerarm01.L", "NaN,0,1", "7", "invalid_joint_rotation"),
        ("lowerarm01.L", "0,0,1,0", "7", "invalid_joint_rotation"),
        ("lowerarm01.L", "0,0,1", "inf", "invalid_joint_rotation"),
        ("lowerarm01.L", "0,0,1", "15.01", "invalid_joint_rotation"),
        ("special05.L", "0,1,0", "8", "joint_pose_geometry"),
    ] {
        reject(
            &[baseline.as_slice(), fields(name, axis, angle).as_slice()].concat(),
            "hold.png",
            code,
        );
    }
    let command = fields("lowerarm01.L", "0,0,1", "7");
    reject(
        &[baseline.as_slice(), &command[..4]].concat(),
        "hold.png",
        "usage",
    );
    reject(
        &[&baseline[..3], &baseline[5..], command.as_slice()].concat(),
        "hold.png",
        "usage",
    );
    reject(
        &[
            baseline.as_slice(),
            command.as_slice(),
            &["--backend", "gpu"],
        ]
        .concat(),
        "hold.png",
        "unsupported_joint_pose_backend",
    );
    reject(
        &[
            baseline.as_slice(),
            command.as_slice(),
            &["--commands", "nose.json"],
        ]
        .concat(),
        "hold.png",
        "usage",
    );
    for (op, destination) in [
        ("trace", "hold.png"),
        ("export-animation", "hold.glb"),
        ("export", "hold.glb"),
        ("apply", "hold.json"),
    ] {
        reject(
            &[&[op], &baseline[1..3], command.as_slice()].concat(),
            destination,
            "usage",
        );
    }
}

#[test]
fn rig_surface_ray_picks_real_morphed_bind_not_world_or_tutorial_points() {
    let project = Project::new();
    let mut world: Value =
        serde_json::from_str(include_str!("../examples/human.scene.json")).unwrap();
    let mut alternate = world["objects"][0].clone();
    alternate["id"] = serde_json::json!("alternate");
    alternate["position"] = serde_json::json!([2.1, 0.12, -0.4]);
    for (p, v) in [
        ("height", 2.05),
        ("build", 0.8),
        ("shoulder_width", -0.55),
        ("age", 64.),
    ] {
        alternate["geometry"][p] = serde_json::json!(v);
    }
    world["objects"].as_array_mut().unwrap().push(alternate);
    // A genuine world blocker in front of the original torso isn't part of
    // the requested actor's unbent mesh.
    world["objects"][1]["position"] = serde_json::json!([0.083, 1.02, 0.28]);
    world["objects"][1]["geometry"]["size"] = serde_json::json!([0.3, 0.3, 0.1]);
    let input = serde_json::to_vec(&world).unwrap();
    fs::write(project.0.join("two.json"), &input).unwrap();
    let query = [
        "pick-rig-surface",
        "--scene",
        "two.json",
        "--origin",
        "0.083,1.02,0.5",
        "--direction",
        "0,0,-1",
    ];
    assert_eq!(
        project.run(&query, false)["error"]["code"],
        "ambiguous_actor"
    );
    let mut queried = Vec::new();
    // Independent RZM decode + XY triangle plane intersections. Each ray
    // crosses the much farther back of the body too.
    for (actor, face, ids, weights, z) in [
        (
            "adult_manikin",
            21472,
            [10812, 10988, 10987],
            [0.346296, 0.598390, 0.055315],
            0.017570079,
        ),
        (
            "alternate",
            21393,
            [10966, 10969, 10971],
            [0.327912, 0.652884, 0.019204],
            0.007864134,
        ),
    ] {
        let response = project.run(&[query.as_slice(), &["--actor", actor]].concat(), true);
        let surface = &response["surface"];
        assert_eq!(surface["actor"], actor);
        assert_eq!(surface["space"], "object_local_m");
        assert_eq!(surface["state"], "unbent_morphed_bind");
        let hit = &surface["hit"];
        assert_eq!(hit["triangle_index"], face);
        assert_eq!(hit["vertex_indices"], serde_json::json!(ids));
        for (actual, expected) in hit["barycentric"].as_array().unwrap().iter().zip(weights) {
            assert!((actual.as_f64().unwrap() - expected).abs() < 2e-6, "{hit}");
        }
        for (actual, expected) in hit["anchor_m"]
            .as_array()
            .unwrap()
            .iter()
            .zip([0.083, 1.02, z])
        {
            assert!((actual.as_f64().unwrap() - expected).abs() < 1e-6, "{hit}");
        }
        assert!((hit["distance_m"].as_f64().unwrap() - (0.5 - z)).abs() < 1e-6);
        queried.push(response["surface"].clone());
    }
    assert_eq!(fs::read(project.0.join("two.json")).unwrap(), input);

    // The bind query must ignore pre-existing local mesh deformation.
    let batch = serde_json::json!({"version":1,"commands":[{
        "op":"set_point_bend", "id":"alternate",
        "controller":{"id":"torso","space":"object_local_m",
            "anchor_m":[0.095,1.03,0.013], "axis":[0,1,0],
            "radius_m":0.05,"angle_deg":35,"falloff":"quartic_sphere"}
    }]});
    fs::write(project.0.join("edit.json"), batch.to_string()).unwrap();
    project.run(
        &[
            "apply",
            "--scene",
            "two.json",
            "--commands",
            "edit.json",
            "--out",
            "bent.json",
        ],
        true,
    );
    let mut bent_query = query;
    bent_query[2] = "bent.json";
    let got = project.run(
        &[bent_query.as_slice(), &["--actor", "alternate"]].concat(),
        true,
    );
    assert_eq!(got["surface"], queried[1]);
}

#[test]
fn rig_surface_ray_rejects_malformed_input_or_unsupported_owner_without_writes() {
    let project = Project::new();
    fs::write(project.0.join("prior.json"), b"sentinel").unwrap();
    let query = [
        "pick-rig-surface",
        "--origin",
        "0.083,1.02,0.5",
        "--direction",
        "0,0,-1",
    ];
    for (flag_index, value) in [
        (2, "0,8.001,0"),
        (2, "NaN,0,0"),
        (2, "1e999,0,0"),
        (2, "0,1"),
        (4, "0,0,0"),
        (4, "0,0,-2"),
        (4, "0,0,-1,0"),
        (4, "x,0,1"),
    ] {
        let mut q = query;
        q[flag_index] = value;
        assert_eq!(
            project.run(&q, false)["error"]["code"],
            "invalid_surface_ray"
        );
    }
    for suffix in [
        &["--out", "prior.json"][..],
        &["--commands", "prior.json"],
        &["--clip", "wave"],
    ] {
        assert_eq!(
            project.run(&[query.as_slice(), suffix].concat(), false)["error"]["code"],
            "usage"
        );
    }
    assert_eq!(project.run(&query[..3], false)["error"]["code"], "usage");
    assert_eq!(fs::read(project.0.join("prior.json")).unwrap(), b"sentinel");
    for owner in ["studio_ground", "Adult_Manikin", "none"] {
        assert_eq!(
            project.run(&[query.as_slice(), &["--actor", owner]].concat(), false)["error"]["code"],
            "not_human"
        );
    }
    for miss in [
        [
            "pick-rig-surface",
            "--origin",
            "0.083,1.02,0.5",
            "--direction",
            "0,0,1",
        ],
        [
            "pick-rig-surface",
            "--origin",
            "3,1,0.5",
            "--direction",
            "0,0,-1",
        ],
    ] {
        assert!(project.run(&miss, true)["surface"]["hit"].is_null());
    }
}

#[test]
fn named_jaw_bakes_single_selected_saved_human_and_keeps_refusals_atomic() {
    use serde_json::json;
    let project = Project::new();
    let mut scene: Value =
        serde_json::from_str(include_str!("../examples/human.scene.json")).unwrap();
    let mut second = scene["objects"][0].clone();
    second["id"] = json!("second");
    second["position"] = json!([-2.0, 0.19, 0.13]);
    scene["objects"][0]["position"] = json!([0.43, 0.72, -0.17]);
    scene["objects"].as_array_mut().unwrap().push(second);
    let bend = |id, controller| {
        json!({
            "op":"set_point_bend","id":id,
            "controller":{"id":controller,"space":"object_local_m",
                "anchor_m":[0.0501966327,1.59123516,0.0224447157],"axis":[1,0,0],"radius_m":0.022,
                "angle_deg":-35,"falloff":"quartic_sphere"}
        })
    };
    fs::write(project.0.join("plain.json"), scene.to_string()).unwrap();
    fs::write(
        project.0.join("edit.json"),
        json!({
            "version":1,"commands":[bend("adult_manikin","cheek"),bend("second","different")]
        })
        .to_string(),
    )
    .unwrap();
    project.run(
        &[
            "apply",
            "--scene",
            "plain.json",
            "--commands",
            "edit.json",
            "--out",
            "bent.json",
        ],
        true,
    );
    let snapshot = fs::read(project.0.join("bent.json")).unwrap();
    let args = [
        "export-animation",
        "--scene",
        "bent.json",
        "--actor",
        "adult_manikin",
        "--clip",
        "jaw",
        "--bake-point-bend",
        "cheek",
        "--fps",
        "2",
    ];
    let receipt = project.run(&[args.as_slice(), &["--out", "named.glb"]].concat(), true);
    assert_eq!(
        receipt["point_bend_bake"],
        json!({"actor":"adult_manikin","controller_id":"cheek",
        "mode":"animated_jaw_bind","editable_controller":false,"rig":true,"animation":true})
    );
    assert_eq!(receipt["clip"], "Jaw");
    assert_eq!(receipt["joints"], 163);
    assert_eq!(receipt["keys"], 5);
    let output = fs::read(project.0.join("named.glb")).unwrap();
    let mut variants = Vec::new();
    for (i, replace, kind) in [
        (2, "plain.json", "unknown_point_bend"),
        (4, "second", "unknown_point_bend"),
        (4, "studio_ground", "not_human"),
        (4, "missing", "not_human"),
        (6, "idle", "usage"),
        (6, "walk", "usage"),
        (6, "run", "usage"),
        (8, "Cheek", "unknown_point_bend"),
    ] {
        let mut request = args;
        request[i] = replace;
        variants.push((request.to_vec(), kind));
    }
    variants.extend([
        (
            args[..5].iter().chain(args[7..].iter()).copied().collect(),
            "usage",
        ),
        (
            args[..3].iter().chain(args[5..].iter()).copied().collect(),
            "usage",
        ),
        (args[..7].to_vec(), "point_bend_export"),
        (
            [args.as_slice(), &["--commands", "edit.json"]].concat(),
            "usage",
        ),
    ]);
    for (request, code) in variants {
        for file in ["named.glb", "unused.glb"] {
            let all = [request.as_slice(), &["--out", file]].concat();
            assert_eq!(project.run(&all, false)["error"]["code"], code);
        }
        assert_eq!(fs::read(project.0.join("named.glb")).unwrap(), output);
        assert!(!project.0.join("unused.glb").exists());
    }
    for file in ["bad.gltf", "bad", "bad.OBJ"] {
        assert_eq!(
            project.run(&[args.as_slice(), &["--out", file]].concat(), false)["error"]["code"],
            "output_format"
        );
        assert!(!project.0.join(file).exists());
    }
    assert_eq!(fs::read(project.0.join("bent.json")).unwrap(), snapshot);
}

fn static_bend_fixture(prefix: Value) -> (Value, Value) {
    use serde_json::json;
    let mut scene: Value =
        serde_json::from_str(include_str!("../examples/human.scene.json")).unwrap();
    let geometry = json!({"kind":"modified","source":{
        "kind":"mesh","positions":[[0,0,0],[0.1,0,0.04],[0,0.12,0.03],[0.12,0.12,0.05],
                                    [0.72,0,0.05],[0.72,0.12,0.15]],
        "normals":[[0,0,1],[0,0,1],[0,0,1],[0,0,1],[0,0,1],[0,0,1]],
        "uv":[[-0.23,0.02],[0.25,0],[0.02,0.5],[0.3,0.52],[1.3,0],[1.2,0.49]],
        "indices":[0,1,2,1,3,2,1,4,3,4,5,3]
    },"modifiers":[prefix]});
    let controller = json!({"id":"bend","space":"object_local_m","anchor_m":[0,0,0],
                           "axis":[0,1,0],"radius_m":0.29,"angle_deg":-31,"falloff":"quartic_sphere"});
    let mut panel = scene["objects"][1].clone();
    panel["id"] = json!("panel");
    panel["geometry"] = geometry;
    panel["position"] = json!([2.1, 0.42, -0.35]);
    scene["objects"] = json!([panel, scene["objects"][1].clone()]);
    (scene, controller)
}

#[test]
fn static_bend_appends_updates_clears_and_bakes_only_the_named_final_stage() {
    use serde_json::json;
    let project = Project::new();
    for prefix in [
        json!({"kind":"rotate","degrees":[10,17,21]}),
        json!({"kind":"scale","factors":[2.0,0.5,1.25]}),
    ] {
        let (scene, mut request) = static_bend_fixture(prefix);
        fs::write(project.0.join("base.json"), scene.to_string()).unwrap();
        let baseline = fs::read(project.0.join("base.json")).unwrap();
        let plain = project.run(&["inspect", "--scene", "base.json"], true)["scene"].clone();
        project.run(
            &["export", "--scene", "base.json", "--out", "plain.glb"],
            true,
        );
        let plain_glb = fs::read(project.0.join("plain.glb")).unwrap();
        let batch = project.0.join("commands.json");

        let set = |controller| json!({"version":1,"commands":[{"op":"set_point_bend","id":"panel","controller":controller}]});
        let apply = |from, to, ok| {
            project.run(
                &[
                    "apply",
                    "--scene",
                    from,
                    "--commands",
                    "commands.json",
                    "--out",
                    to,
                ],
                ok,
            )
        };
        fs::write(&batch, set(request.clone()).to_string()).unwrap();
        apply("base.json", "bent.json", true);
        let bent = project.run(&["inspect", "--scene", "bent.json"], true)["scene"].clone();
        assert_eq!(bent["objects"][1], plain["objects"][1]);
        let mods = bent["objects"][0]["geometry"]["modifiers"]
            .as_array()
            .unwrap();
        assert_eq!(mods.len(), 2);
        assert_eq!(mods[0], plain["objects"][0]["geometry"]["modifiers"][0]);
        assert_eq!(mods[1]["kind"], "local_bend");
        assert_eq!(mods[1]["controller"]["id"], "bend");
        let mut before = plain.clone();
        before["objects"][0]["geometry"]["modifiers"]
            .as_array_mut()
            .unwrap()
            .push(mods[1].clone());
        assert_eq!(before, bent, "only a final controller is added");

        for ext in ["glb", "gltf", "obj", "stl", "ply", "usda"] {
            let sentinel = format!("sentinel.{ext}");
            let path = project.0.join(&sentinel);
            fs::write(&path, b"keep existing").unwrap();
            assert_eq!(
                project.run(
                    &["export", "--scene", "bent.json", "--out", &sentinel],
                    false
                )["error"]["code"],
                "point_bend_export"
            );
            assert_eq!(fs::read(path).unwrap(), b"keep existing");
        }
        let call = [
            "export",
            "--scene",
            "bent.json",
            "--actor",
            "panel",
            "--bake-point-bend",
            "bend",
            "--out",
            "named.glb",
        ];
        let report = project.run(&call, true);
        assert_eq!(
            report["point_bend_bake"],
            json!({"actor":"panel","controller_id":"bend","mode":"static_modifier",
            "editable_controller":false,"rig":false,"animation":false})
        );
        assert_ne!(fs::read(project.0.join("named.glb")).unwrap(), plain_glb);
        let intact = fs::read(project.0.join("bent.json")).unwrap();

        // Export writes the whole static scene; selecting a controller cannot
        // implicitly bake either another static bend or a direct Human bend.
        let mut extra_static = bent["objects"][0].clone();
        extra_static["id"] = json!("extra");
        extra_static["position"] = json!([-1.2, 0.3, 0.1]);
        let mut extra_human: Value =
            serde_json::from_str(include_str!("../examples/human.scene.json")).unwrap();
        extra_human = extra_human["objects"][0].clone();
        extra_human["id"] = json!("extra");
        extra_human["geometry"]["point_bend"] = request.clone();
        for unselected in [extra_static, extra_human] {
            let mut two = bent.clone();
            two["objects"].as_array_mut().unwrap().push(unselected);
            fs::write(project.0.join("two.json"), two.to_string()).unwrap();
            let mut with_second = call;
            with_second[2] = "two.json";
            with_second[8] = "sentinel.glb";
            let error = project.run(&with_second, false);
            assert_eq!(error["error"]["code"], "point_bend_export", "{error}");
            assert_eq!(error["error"]["path"], "extra", "{error}");
            assert_eq!(
                fs::read(project.0.join("sentinel.glb")).unwrap(),
                b"keep existing"
            );
        }

        let missing = project.0.join("missing.glb");
        for (selected, name, code) in [
            ("panel", "different", "unknown_point_bend"),
            ("studio_ground", "bend", "not_human"),
        ] {
            assert_eq!(
                project.run(
                    &[
                        "export",
                        "--scene",
                        "bent.json",
                        "--actor",
                        selected,
                        "--bake-point-bend",
                        name,
                        "--out",
                        "missing.glb"
                    ],
                    false
                )["error"]["code"],
                code
            );
            assert!(!missing.exists());
        }
        assert_eq!(
            project.run(
                &[
                    "export-animation",
                    "--scene",
                    "bent.json",
                    "--actor",
                    "panel",
                    "--clip",
                    "wave",
                    "--bake-point-bend",
                    "bend",
                    "--out",
                    "missing.glb"
                ],
                false
            )["error"]["code"],
            "not_human"
        );
        assert!(!missing.exists());
        let mut wrong = request.clone();
        wrong["id"] = json!("wrong");
        fs::write(&batch, set(wrong).to_string()).unwrap();
        assert_eq!(
            apply("bent.json", "bent.json", false)["error"]["code"],
            "point_bend_conflict"
        );
        assert_eq!(fs::read(project.0.join("bent.json")).unwrap(), intact);

        request["angle_deg"] = json!(0);
        fs::write(&batch, set(request.clone()).to_string()).unwrap();
        apply("bent.json", "zero.json", true);
        assert_eq!(
            project.run(
                &["export", "--scene", "zero.json", "--out", "missing.glb"],
                false
            )["error"]["code"],
            "point_bend_export"
        );
        project.run(
            &[
                "export",
                "--scene",
                "zero.json",
                "--actor",
                "panel",
                "--bake-point-bend",
                "bend",
                "--out",
                "zero.glb",
            ],
            true,
        );
        assert_eq!(fs::read(project.0.join("zero.glb")).unwrap(), plain_glb);

        fs::write(
            &batch,
            json!({"version":1,"commands":[{
                "op":"clear_point_bend","id":"panel","controller_id":"wrong"
            }]})
            .to_string(),
        )
        .unwrap();
        assert_eq!(
            apply("bent.json", "bent.json", false)["error"]["code"],
            "unknown_point_bend"
        );
        assert_eq!(fs::read(project.0.join("bent.json")).unwrap(), intact);
        fs::write(
            &batch,
            json!({"version":1,"commands":[{
                "op":"clear_point_bend","id":"panel","controller_id":"bend"
            }]})
            .to_string(),
        )
        .unwrap();
        apply("bent.json", "reset.json", true);
        assert_eq!(
            project.run(&["inspect", "--scene", "reset.json"], true)["scene"],
            plain
        );
        assert_eq!(fs::read(project.0.join("base.json")).unwrap(), baseline);
    }
}

#[test]
fn static_bend_rejects_unsupported_layouts_and_real_world_precision_collapse() {
    use serde_json::json;
    let project = Project::new();
    let r = json!({"kind":"rotate","degrees":[0,25,0]});
    let (normal, request) = static_bend_fixture(r.clone());
    let bend = json!({"kind":"local_bend","controller":request});
    for modifiers in [
        json!([bend]),
        json!([bend, r]),
        json!([r, bend, bend]),
        json!([r, r, bend]),
        json!([{"kind":"twist","degrees":25},bend]),
        json!([{"kind":"scale","factors":[2,2,2]},bend]),
    ] {
        let mut scene = normal.clone();
        scene["objects"][0]["geometry"]["modifiers"] = modifiers;
        fs::write(project.0.join("bad.json"), scene.to_string()).unwrap();
        assert_eq!(
            project.run(&["inspect", "--scene", "bad.json"], false)["error"]["code"],
            "invalid_point_bend"
        );
    }
    let mut procedural = normal.clone();
    procedural["objects"][0]["geometry"]["source"] = json!({"kind":"box","size":[1,1,1]});
    procedural["objects"][0]["geometry"]["modifiers"] = json!([r, bend]);
    fs::write(project.0.join("bad.json"), procedural.to_string()).unwrap();
    assert_eq!(
        project.run(&["inspect", "--scene", "bad.json"], false)["error"]["code"],
        "invalid_point_bend"
    );

    let mut nested = normal.clone();
    nested["objects"][0]["geometry"] = json!({"kind":"modified","source":normal["objects"][0]["geometry"],
               "modifiers":[r,bend]});
    fs::write(project.0.join("bad.json"), nested.to_string()).unwrap();
    assert_eq!(
        project.run(&["inspect", "--scene", "bad.json"], false)["error"]["code"],
        "invalid_modifier"
    );

    // Existing base-color binding validation also covers this newly authored
    // modifier suffix; it may not silently detach a texture or its UV frame.
    let mut textured = normal.clone();
    let mut bytes = Vec::new();
    {
        let mut png = png::Encoder::new(&mut bytes, 2, 1);
        png.set_color(png::ColorType::Rgb);
        png.write_header()
            .unwrap()
            .write_image_data(&[24, 80, 200, 112, 150, 11])
            .unwrap();
    }
    use base64::Engine as _;
    textured["images"] = json!([base64::engine::general_purpose::STANDARD.encode(&bytes)]);
    textured["objects"][0]["geometry"]["modifiers"] = json!([r, bend]);
    textured["objects"][0]["base_color_texture"] = json!({"image":0,"alpha_factor":1});
    fs::write(project.0.join("bad.json"), textured.to_string()).unwrap();
    assert_eq!(
        project.run(&["inspect", "--scene", "bad.json"], false)["error"]["code"],
        "unsupported_texture"
    );

    let mut collapsed = normal;
    let mut vertex = request;
    vertex["axis"] = json!([0, 0, 1]);
    vertex["radius_m"] = json!(0.1);
    vertex["angle_deg"] = json!(45);
    collapsed["objects"][0]["position"] = json!([7000, 7000, 0]);
    collapsed["objects"][0]["geometry"] = json!({"kind":"modified",
        "source":{"kind":"mesh","positions":[[0.00028,0,0],[0.0002,0,0],[0,0,0.01]],"indices":[0,1,2]},
        "modifiers":[{"kind":"scale","factors":[1,1.25,0.75]}]});
    fs::write(project.0.join("collapse.json"), collapsed.to_string()).unwrap();
    project.run(
        &["export", "--scene", "collapse.json", "--out", "keep.glb"],
        true,
    );
    let original = fs::read(project.0.join("collapse.json")).unwrap();
    let command = |controller| {
        json!({"version":1,"commands":[
        {"op":"modify_object","id":"studio_ground","position":[0,-0.3,0]},
        {"op":"set_point_bend","id":"panel","controller":controller}]})
    };
    let mut invalid = vertex.clone();
    invalid["axis"] = json!([0, 0, 0]);
    for (c, code) in [
        (invalid, "invalid_point_bend"),
        (vertex, "invalid_modifier"),
    ] {
        fs::write(project.0.join("batch.json"), command(c).to_string()).unwrap();
        let e = project.run(
            &[
                "apply",
                "--scene",
                "collapse.json",
                "--commands",
                "batch.json",
                "--out",
                "collapse.json",
            ],
            false,
        );
        assert_eq!(e["error"]["code"], code, "{e}");
        if code == "invalid_modifier" {
            assert!(
                e["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("collapses a triangle"),
                "{e}"
            );
        }
        assert_eq!(fs::read(project.0.join("collapse.json")).unwrap(), original);
    }
}
