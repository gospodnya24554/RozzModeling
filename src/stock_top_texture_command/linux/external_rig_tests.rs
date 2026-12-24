use super::portable::{run, run_with, MAX_BASE64, MAX_GLB, PREFIX, SUFFIX};
use crate::{
    render::Renderer,
    scene::{Scene, MAX_SCENE_BYTES},
};
use base64::{engine::general_purpose::STANDARD, Engine};
use glam::Vec3;
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

const RIBBON: &str = include_str!("../../../tests/fixtures/external-rig-r114-ribbon.glb.b64");
const INDICES: [u32; 24] = [
    0, 2, 3, 0, 3, 1, 2, 4, 5, 2, 5, 3, 4, 6, 7, 4, 7, 5, 6, 8, 9, 6, 9, 7,
];

struct Room(PathBuf);
impl Room {
    fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("rozz-external-rig-{}-{nonce}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Room {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn saved_rig_args(input: &Path, out: &Path) -> [String; 4] {
    [
        "--asset",
        input.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
    ]
    .map(str::to_owned)
}

fn sample_args(input: &Path, flag: &str, time: &str, out: &Path) -> [String; 6] {
    [
        "--scene",
        input.to_str().unwrap(),
        flag,
        time,
        "--out",
        out.to_str().unwrap(),
    ]
    .map(str::to_owned)
}

pub(super) fn oracle(scene: &Scene, midpoint: bool) -> crate::scene::Generated {
    // Independent scalar oracle for the actual R114 ribbon. The authored
    // key is a cyclic permutation. At the second interval midpoint,
    // slerp is (0,1,1,1)/sqrt(3) after removing the authored bind rotation.
    let rotate = |[x, y, z]: [f64; 3]| {
        if midpoint {
            [
                (-x - 2. * y + 2. * z) / 3.,
                (2. * x + y + 2. * z) / 3.,
                (-2. * x + 2. * y + z) / 3.,
            ]
        } else {
            [z, x, y]
        }
    };
    let add = |a: [f64; 3], b: [f64; 3]| -> [f64; 3] { std::array::from_fn(|i| a[i] + b[i]) };
    let sub = |a: [f64; 3], b: [f64; 3]| -> [f64; 3] { std::array::from_fn(|i| a[i] - b[i]) };
    let normal = [0x3e5f7483, 0x3edf7483, 0x3f5f7483].map(|i| f64::from(f32::from_bits(i)));
    let (root, child_world) = if midpoint {
        ([-0.3125, 0.125, 0.25], [0.6875, 0.34375, 0.25])
    } else {
        ([-0.25, 0.25, 0.125], [0.875, 0.4375, 0.25])
    };
    let root_bind = [-0.5, 0.125, 0.25];
    let child_bind = [0.5, 0.25, 0.25];
    let weights = [1., 1., 0.875, 0.75, 0.625, 0.375, 0.25, 0.125, 0., 0.];
    let mut p = [[0.; 3]; 10];
    let mut n = [[0.; 3]; 10];
    for (i, w) in weights.into_iter().enumerate() {
        let x = [-1., -0.5, 0., 0.5, 1.][i / 2];
        let y = if i % 2 == 0 { -0.375 } else { 0.375 };
        let v = [x, y, 0.1875 - x / 4. - y / 2.];
        let a = add(sub(v, root_bind), root);
        let b = add(rotate(sub(v, child_bind)), child_world);
        p[i] = std::array::from_fn(|j| (a[j] * w + b[j] * (1. - w)) as f32);
        let b = rotate(normal);
        let dir: [f64; 3] = std::array::from_fn(|j| normal[j] * w + b[j] * (1. - w));
        let len = dir.iter().map(|x| x * x).sum::<f64>().sqrt();
        n[i] = dir.map(|x| (x / len) as f32);
    }
    let model = json!({
        "version":1,"camera":scene.camera,"light":scene.light,
        "objects":[{"id":"hand-word-control","position":[0.,0.,0.],
            "geometry":{"kind":"mesh","positions":p,"normals":n,"indices":INDICES},
            "material":{"base_color":[0.15625,0.59375,0.4375],"roughness":0.5,"metallic":0.1875}}],
    });
    Scene::parse(&model.to_string())
        .unwrap()
        .generate()
        .unwrap()
}

#[test]
fn external_rig_relocated_ribbon_exact_key_and_midpoint_have_independent_rgb_and_depth() {
    let room = Room::new();
    let source = room.0.join("actual weighted.glb");
    let initial = room.0.join("original.rig.scene.json");
    let raw = STANDARD.decode(RIBBON.trim()).unwrap();
    assert_eq!(raw.len(), 3108);
    fs::write(&source, &raw).unwrap();
    run("import-external-rig", &saved_rig_args(&source, &initial)).unwrap();
    let portable = room.0.join("portable");
    fs::create_dir(&portable).unwrap();
    let moved = portable.join("rig.rig.scene.json");
    fs::rename(initial, &moved).unwrap();
    fs::remove_file(source).unwrap();
    let mut renderer = Renderer::new();
    renderer.enable_replay_phases();
    let mut views = Vec::new();
    for (flag, value, midpoint) in [("--key", "1", false), ("--time", ".625", true)] {
        let out = portable.join(format!("{value}.scene.json"));
        let receipt: Value = serde_json::from_str(
            &run(
                "sample-external-rig",
                &sample_args(&moved, flag, value, &out),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            receipt["time_seconds"],
            if midpoint { 0.625 } else { 0.375 }
        );
        assert_eq!(
            receipt["interval"],
            json!(if midpoint { [1, 2] } else { [1, 1] })
        );
        let scene = Scene::parse(&fs::read_to_string(out).unwrap()).unwrap();
        let actual = scene.generate().unwrap();
        let hand = oracle(&scene, midpoint);
        let words = |v: &crate::scene::Vertex| {
            let bits = |v: Vec3| v.to_array().map(|x| if x == 0. { 0 } else { x.to_bits() });
            (bits(v.position), bits(v.normal))
        };
        assert_eq!(actual.meshes[0].indices, INDICES);
        assert_eq!(actual.meshes[0].material, hand.meshes[0].material);
        assert!(actual.meshes[0]
            .vertices
            .iter()
            .map(words)
            .eq(hand.meshes[0].vertices.iter().map(words)));
        let mut frame = |world: &crate::scene::Generated| {
            let camera = crate::scene::Camera {
                eye: Vec3::new(2.675, 2.155, 4.25),
                target: Vec3::new(0.45, 0.42, 0.25),
                fov_y_deg: 40.,
            };
            let rgb = renderer.render(world, &camera, 195, 153).unwrap().to_vec();
            let depth = renderer
                .replay_frame()
                .1
                .iter()
                .map(|d| d.to_bits())
                .collect::<Vec<_>>();
            assert!(depth
                .iter()
                .any(|&v| f32::from_bits(v).is_finite() && f32::from_bits(v) > 0.));
            (rgb, depth)
        };
        let observed = frame(&actual);
        assert_eq!(observed, frame(&hand));
        views.push(observed);
    }
    assert_ne!(views[0].0, views[1].0);
    assert_ne!(views[0].1, views[1].1);
}

#[test]
fn external_rig_pinned_source_and_new_destination_are_rechecked_before_publication() {
    let room = Room::new();
    let source = room.0.join("actual weighted.glb");
    let replaced = room.0.join("other inode.glb");
    let project = room.0.join("rig.rig.scene.json");
    let raw = STANDARD.decode(RIBBON.trim()).unwrap();
    fs::write(&source, &raw).unwrap();
    fs::write(&replaced, &raw).unwrap();
    let err = run_with(
        "import-external-rig",
        &saved_rig_args(&source, &project),
        || {
            fs::rename(&replaced, &source).unwrap();
            Ok(())
        },
    )
    .unwrap_err();
    assert_eq!((err.code, err.path.as_str()), ("input_changed", "--asset"));
    assert!(!project.exists());
    assert_eq!(fs::read(&source).unwrap(), raw);

    run("import-external-rig", &saved_rig_args(&source, &project)).unwrap();
    let serialized = fs::read(&project).unwrap();
    let out = room.0.join("held.scene.json");
    let err = run_with(
        "sample-external-rig",
        &sample_args(&project, "--time", ".625", &out),
        || {
            fs::write(&out, b"other creator owns this output").unwrap();
            Ok(())
        },
    )
    .unwrap_err();
    assert_eq!((err.code, err.path.as_str()), ("output_conflict", "--out"));
    assert_eq!(fs::read(&out).unwrap(), b"other creator owns this output");

    let other_project = room.0.join("other.rig.scene.json");
    fs::write(&other_project, &serialized).unwrap();
    let export = room.0.join("unpublished.glb");
    let args = [
        "--scene",
        project.to_str().unwrap(),
        "--out",
        export.to_str().unwrap(),
    ]
    .map(str::to_owned);
    let err = run_with("export-external-rig", &args, || {
        fs::rename(&other_project, &project).unwrap();
        Ok(())
    })
    .unwrap_err();
    assert_eq!((err.code, err.path.as_str()), ("input_changed", "--scene"));
    assert!(!export.exists());
    assert_eq!(fs::read(project).unwrap(), serialized);
}

#[test]
fn external_rig_refuses_noncanonical_untrusted_envelope_and_both_physical_caps() {
    let room = Room::new();
    let input = room.0.join("foreign.rig.scene.json");
    let out = room.0.join("never.glb");
    let args = [
        "--scene",
        input.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
    ]
    .map(str::to_owned);
    let reject = |bytes: &str, code, path| {
        fs::write(&input, bytes).unwrap();
        let err = run("export-external-rig", &args).unwrap_err();
        assert_eq!((err.code, err.path.as_str()), (code, path));
        assert!(!out.exists());
    };
    for bad in [
        format!("{PREFIX}AB=={SUFFIX}"),       // nonzero Base64 padding bits
        format!("{PREFIX}A\\u0041=={SUFFIX}"), // escaped lexeme, not borrowed Base64
        format!("{PREFIX}{} {SUFFIX}", "A".repeat(MAX_BASE64)),
        format!("{PREFIX}{}{SUFFIX}", "A".repeat(MAX_BASE64)), // >1 MiB decoded without padding
        r#"{"version":1,"version":1,"kind":"external_rig","glb_base64":"AA=="}"#.to_owned(),
        r#"{"version":1,"kind":"external_rig","glb_base64":"AA==","path":"no follow"}"#.to_owned(),
        r#"[1,"external_rig","AA=="]"#.to_owned(),
    ] {
        reject(&bad, "invalid_external_rig", "--scene");
    }
    reject(
        &format!("{PREFIX}AA=={SUFFIX}"),
        "invalid_skeletal_glb",
        "header",
    );
    reject(
        &" ".repeat(MAX_SCENE_BYTES + 1),
        "input_too_large",
        "--scene",
    );

    let asset = room.0.join("over raw limit.glb");
    let target = room.0.join("never.rig.scene.json");
    let file = fs::File::create(&asset).unwrap();
    file.set_len((MAX_GLB + 1) as u64).unwrap();
    let err = run("import-external-rig", &saved_rig_args(&asset, &target)).unwrap_err();
    assert_eq!(
        (err.code, err.path.as_str()),
        ("input_too_large", "--asset")
    );
    assert!(!target.exists());
}
