use super::super::{
    profile::{prepare_at, Sampling, WeightMode},
    tests::oracle,
};
use super::{first_view, grid, run, run_with, PreparedClip, Renderer, MAX_OUTPUT};
use crate::scene::{Generated, Mesh, Vertex};
use base64::{engine::general_purpose::STANDARD, Engine};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

const RIBBON: &str = include_str!("../../../tests/fixtures/external-rig-r114-ribbon.glb.b64");

#[test]
fn external_rig_two_identity_roots_match_the_one_palette_pni_rgb_and_raw_depth() {
    let split_bytes = STANDARD
        .decode(include_str!("../../../tests/fixtures/external-rig-r123-split.glb.b64").trim())
        .unwrap();
    let one_bytes = STANDARD
        .decode(include_str!("../../../tests/fixtures/external-rig-r123-one.glb.b64").trim())
        .unwrap();
    for (name, count) in [("Mantle turn", 5), ("Shoulder shift", 3)] {
        let split = PreparedClip::with_name(&split_bytes, Some(name)).unwrap();
        let one = PreparedClip::with_name(&one_bytes, Some(name)).unwrap();
        assert_eq!(split.mesh_root_order, Some([2, 0]));
        assert_eq!(one.mesh_root_order, None);
        assert_eq!(split.material_order, Some([1, 0]));
        assert_eq!(split.material_order, one.material_order);
        assert_eq!(
            (
                split.joints(),
                split.blended_vertices,
                split.vertex_color_rows()
            ),
            (2, 6, 6)
        );
        let times = grid(&split, 4).unwrap();
        assert_eq!(times.len(), count);
        assert_eq!(times, grid(&one, 4).unwrap());
        let mut a = split.scratch();
        let mut b = one.scratch();
        let (camera, light) = first_view(&one, &one.pose(times[0], &mut b).unwrap());
        assert_eq!(
            (camera, light),
            first_view(&split, &split.pose(times[0], &mut a).unwrap())
        );
        let mut current = Renderer::new();
        current.enable_replay_phases();
        let mut existing = Renderer::new();
        existing.enable_replay_phases();
        let mut math = Renderer::new();
        math.enable_replay_phases();
        for t in times {
            let a = split.pose(t, &mut a).unwrap();
            let b = one.pose(t, &mut b).unwrap();
            assert_eq!(a.interval, b.interval);
            let [torso, mantle] = a.meshes.as_slice() else {
                panic!("two ordered owned parts")
            };
            assert_eq!((torso.vertices.len(), mantle.vertices.len()), (12, 6));
            assert!(!torso.double_sided && mantle.double_sided);
            assert!(torso.vertex_rgb.is_none() && mantle.vertex_rgb.is_some());
            assert_eq!(a.meshes.len(), b.meshes.len());
            for (p, q) in a.meshes.iter().zip(&b.meshes) {
                geometry(p, q);
                assert_eq!(p.double_sided, q.double_sided);
                let bits = |m: &Mesh| {
                    m.vertex_rgb.as_ref().map(|colors| {
                        colors
                            .iter()
                            .map(|v| v.to_array().map(f32::to_bits))
                            .collect::<Vec<_>>()
                    })
                };
                assert_eq!(bits(p), bits(q));
            }
            let actual = Generated {
                meshes: a.meshes,
                camera,
                light,
            };
            let baseline = Generated {
                meshes: b.meshes,
                camera,
                light,
            };
            let rgb_depth = image(&mut current, &actual);
            assert_eq!(rgb_depth, image(&mut existing, &baseline));
            let literal = match (name, t) {
                ("Mantle turn", 0.75) => {
                    include_str!("../../../tests/fixtures/external-rig-r123-key.scene.json")
                }
                ("Mantle turn", 1.) => {
                    include_str!("../../../tests/fixtures/external-rig-r123-interior.scene.json")
                }
                _ => continue,
            };
            // These fixed poses come from independent rational quaternion,
            // bind and scalar skin calculations, not a second cache render.
            let mut independent = crate::scene::Scene::parse(literal)
                .unwrap()
                .generate()
                .unwrap();
            independent.camera = camera;
            independent.light = light;
            assert_eq!(rgb_depth, image(&mut math, &independent));
            for part in 0..2 {
                let mut missing = independent.clone();
                missing.meshes.remove(part);
                let rgb_and_depth = image(&mut math, &missing);
                assert_ne!(rgb_depth.0, rgb_and_depth.0);
                assert_ne!(rgb_depth.1, rgb_and_depth.1);
            }
        }
    }
}

struct Room(PathBuf);
impl Room {
    fn new() -> Self {
        let n = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let folder = std::env::temp_dir().join(format!("rozz-playback-{}-{n}", std::process::id()));
        fs::create_dir(&folder).unwrap();
        Self(folder)
    }
}

#[test]
fn external_rig_rgb_retains_raw_rows_and_raw_depth_over_clipped_backfaces_and_row_swaps() {
    let colored = STANDARD
        .decode(include_str!("../../../tests/fixtures/external-rig-r122-colored.glb.b64").trim())
        .unwrap();
    let uncolored = STANDARD
        .decode(include_str!("../../../tests/fixtures/external-rig-r122-ordinary.glb.b64").trim())
        .unwrap();
    let words = [
        [0x80000000, 0x00000001, 0x3f034567],
        [0x3f5abcde, 0x3e108ace, 0x3e122351],
        [0x3e29999b, 0x3f611159, 0x3e303030],
        [0x3f041234, 0x3c911237, 0x3f217ace],
    ];
    let rgb = Arc::new(
        words
            .into_iter()
            .map(|row| glam::Vec3::from_array(row.map(f32::from_bits)))
            .collect(),
    );
    let mut actual_renderer = Renderer::new();
    actual_renderer.enable_replay_phases();
    let mut expected_renderer = Renderer::new();
    expected_renderer.enable_replay_phases();
    let mut legacy_renderer = Renderer::new();
    legacy_renderer.enable_replay_phases();
    for (name, count) in [("Turn pane", 5), ("Translate only", 3)] {
        let current = PreparedClip::with_name(&colored, Some(name)).unwrap();
        let old = PreparedClip::with_name(&uncolored, Some(name)).unwrap();
        assert_eq!(current.vertex_color_rows(), 4);
        assert_eq!(old.vertex_color_rows(), 0);
        let times = grid(&current, 4).unwrap();
        assert_eq!(times, grid(&old, 4).unwrap());
        assert_eq!(times.len(), count);
        let mut a = current.scratch();
        let mut b = old.scratch();
        let first = current.pose(times[0], &mut a).unwrap();
        let (camera, light) = first_view(&current, &first);
        let owner = first.meshes[0].vertex_rgb.as_ref().unwrap();
        assert_eq!(
            owner
                .iter()
                .map(|v| v.to_array().map(f32::to_bits))
                .collect::<Vec<_>>(),
            words
        );
        for t in times {
            let colored = current.pose(t, &mut a).unwrap();
            let plain = old.pose(t, &mut b).unwrap();
            assert_eq!(colored.interval, plain.interval);
            assert!(Arc::ptr_eq(
                colored.meshes[0].vertex_rgb.as_ref().unwrap(),
                owner
            ));
            assert!(colored.meshes[1].vertex_rgb.is_none());
            assert_eq!(colored.meshes.len(), plain.meshes.len());
            for (shade, legacy) in colored.meshes.iter().zip(&plain.meshes) {
                geometry(shade, legacy);
                assert_eq!(shade.double_sided, legacy.double_sided);
            }
            let actual = Generated {
                meshes: colored.meshes,
                camera,
                light,
            };
            let plain = Generated {
                meshes: plain.meshes,
                camera,
                light,
            };
            let observed = image(&mut actual_renderer, &actual);
            let legacy = image(&mut legacy_renderer, &plain);
            assert_eq!(observed.1, legacy.1, "raw f32 camera depth at {name}/{t}");
            assert_ne!(observed.0, legacy.0);
            let mut independent_colors = plain;
            independent_colors.meshes[0].vertex_rgb = Some(Arc::clone(&rgb));
            assert_eq!(observed, image(&mut expected_renderer, &independent_colors));
            let literal = match (name, t) {
                ("Turn pane", 0.75) => {
                    include_str!("../../../tests/fixtures/external-rig-r122-key.scene.json")
                }
                ("Turn pane", 1.) => {
                    include_str!("../../../tests/fixtures/external-rig-r122-interior.scene.json")
                }
                _ => continue,
            };
            let mut expected = crate::scene::Scene::parse(literal)
                .unwrap()
                .generate()
                .unwrap();
            expected.camera = camera;
            expected.light = light;
            assert_eq!(observed, image(&mut expected_renderer, &expected));
            let mut rearranged = actual;
            Arc::make_mut(rearranged.meshes[0].vertex_rgb.as_mut().unwrap()).swap(0, 1);
            let swapped = image(&mut expected_renderer, &rearranged);
            assert_eq!(observed.1, swapped.1);
            assert_ne!(observed.0, swapped.0);
        }
        if name == "Turn pane" {
            let near = crate::scene::Scene::parse(include_str!(
                "../../../tests/fixtures/external-rig-r122-near.scene.json"
            ))
            .unwrap();
            let mut known = near.generate().unwrap();
            known.camera = near.camera;
            known.light = near.light;
            let fixture = current.pose(0.25, &mut a).unwrap();
            let fixture = Generated {
                meshes: fixture.meshes,
                camera: near.camera,
                light: near.light,
            };
            let forward = (near.camera.target - near.camera.eye).normalize();
            assert_eq!(
                fixture.meshes[0]
                    .vertices
                    .iter()
                    .map(|v| (v.position - near.camera.eye).dot(forward) < 0.02)
                    .collect::<Vec<_>>(),
                [true, false, false, false]
            );
            let actual = image(&mut actual_renderer, &fixture);
            assert_eq!(actual, image(&mut expected_renderer, &known));
            let plain = old.pose(0.25, &mut b).unwrap();
            let plain = Generated {
                meshes: plain.meshes,
                camera: near.camera,
                light: near.light,
            };
            let uncolored = image(&mut legacy_renderer, &plain);
            assert_eq!(actual.1, uncolored.1);
            assert_ne!(actual.0, uncolored.0);
        }
    }
}
impl Drop for Room {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn args(project: &Path, out: &Path) -> [String; 10] {
    [
        "--scene",
        project.to_str().unwrap(),
        "--fps",
        "8",
        "--width",
        "195",
        "--height",
        "153",
        "--out",
        out.to_str().unwrap(),
    ]
    .map(str::to_owned)
}

fn geometry(actual: &Mesh, expected: &Mesh) {
    let words = |v: &Vertex| {
        (
            v.position.to_array().map(f32::to_bits),
            v.normal.to_array().map(f32::to_bits),
        )
    };
    assert!(actual
        .vertices
        .iter()
        .map(words)
        .eq(expected.vertices.iter().map(words)));
    assert_eq!(actual.indices, expected.indices);
    assert_eq!(actual.material, expected.material);
    assert_eq!(actual.uv, expected.uv);
}

fn image(renderer: &mut Renderer, world: &Generated) -> (Vec<u32>, Vec<u32>) {
    let rgb = renderer
        .render(world, &world.camera, 195, 153)
        .unwrap()
        .to_vec();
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
}

#[test]
fn external_playback_cached_ribbon_eight_frames_match_f32_mesh_rgb_and_raw_depth() {
    let asset = STANDARD.decode(RIBBON.trim()).unwrap();
    let clip = PreparedClip::new(&asset).unwrap();
    let mut scratch = clip.scratch();
    let times = grid(&clip, 8).unwrap();
    assert_eq!(times, [0., 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875]);
    assert_eq!(clip.validated_track_rows, 9);
    let first = clip.pose(times[0], &mut scratch).unwrap();
    let (camera, light) = first_view(&clip, &first);
    let mut playback = Renderer::new();
    playback.enable_replay_phases();
    let mut expected = Renderer::new();
    expected.enable_replay_phases();
    let mut earlier = None;
    for (i, time) in times.into_iter().enumerate() {
        let posed = clip.pose(time, &mut scratch).unwrap();
        let world = Generated {
            meshes: posed.meshes,
            camera,
            light,
        };
        let single = prepare_at(&asset, Sampling::Time(time), WeightMode::BlendTwo).unwrap();
        assert_eq!(posed.interval, single.sample_interval);
        let mut native = single.scene.generate().unwrap();
        native.camera = camera;
        native.light = light;
        geometry(&world.meshes[0], &native.meshes[0]);
        let observed = image(&mut playback, &world);
        assert_eq!(observed, image(&mut expected, &native));
        if matches!(i, 3 | 5) {
            // Independent analytic 120-degree key/midpoint rotations in
            // the R115 oracle, not the cached evaluator.
            let mut hand = oracle(&single.scene, i == 5);
            hand.camera = camera;
            hand.light = light;
            assert_eq!(observed, image(&mut expected, &hand));
        }
        if let Some((rgb, depth)) = earlier {
            assert_ne!(observed.0, rgb);
            assert_ne!(observed.1, depth);
        }
        earlier = Some(observed);
    }
    assert_eq!(clip.validated_track_rows, 9);
}

#[test]
fn external_playback_refuses_real_late_footer_cap_and_post_render_path_races() {
    let room = Room::new();
    let source = room.0.join("source.glb");
    let project = room.0.join("pack.rig.scene.json");
    fs::write(&source, STANDARD.decode(RIBBON.trim()).unwrap()).unwrap();
    let asset_args = [
        "--asset",
        source.to_str().unwrap(),
        "--out",
        project.to_str().unwrap(),
    ]
    .map(str::to_owned);
    super::super::run("import-external-rig", &asset_args).unwrap();
    let completed = room.0.join("completed.png");
    run(&args(&project, &completed)).unwrap();
    let valid = fs::read(&completed).unwrap();
    // Remove just the last byte from the measured deterministic budget:
    // actual encoding reaches IEND and fails before the publication guard.
    assert_eq!(&valid[valid.len() - 8..valid.len() - 4], b"IEND");
    let denied = room.0.join("unpublished.png");
    let attempt = args(&project, &denied);
    let err = run_with(&attempt, valid.len() - 1, || {
        panic!("a partial APNG may not reach publication")
    })
    .unwrap_err();
    assert_eq!(
        (err.code, err.path.as_str()),
        ("external_playback_budget", "--out")
    );
    assert!(!denied.exists());

    let saved = fs::read(&project).unwrap();
    let replaced = room.0.join("same bytes new inode.rig.scene.json");
    fs::write(&replaced, &saved).unwrap();
    let err = run_with(&attempt, MAX_OUTPUT, || {
        fs::rename(&replaced, &project).unwrap();
        Ok(())
    })
    .unwrap_err();
    assert_eq!((err.code, err.path.as_str()), ("input_changed", "--scene"));
    assert!(!denied.exists());
    assert_eq!(fs::read(&project).unwrap(), saved);

    let err = run_with(&attempt, MAX_OUTPUT, || {
        fs::write(&denied, b"other creator").unwrap();
        Ok(())
    })
    .unwrap_err();
    assert_eq!((err.code, err.path.as_str()), ("output_conflict", "--out"));
    assert_eq!(fs::read(denied).unwrap(), b"other creator");
    assert_eq!(fs::read(completed).unwrap(), valid);
}

#[test]
fn external_playback_two_ordered_materials_and_math_pose_match_full_rgb_and_raw_depth() {
    // Same exact external bytes as the frozen one-primitive refusal. The
    // two ordinary Scene controls were generated by the independent scalar
    // quaternion/weight algebra in verify_external_rig_materials.py.
    let raw = STANDARD
        .decode(include_str!("../../../tests/fixtures/external-rig-r117-ribbon-fin.glb.b64").trim())
        .unwrap();
    let room = Room::new();
    let source = room.0.join("ribbon fin.glb");
    let project = room.0.join("two materials.rig.scene.json");
    fs::write(&source, &raw).unwrap();
    let asset_args = [
        "--asset",
        source.to_str().unwrap(),
        "--out",
        project.to_str().unwrap(),
    ]
    .map(str::to_owned);
    super::super::run("import-external-rig", &asset_args).unwrap();
    fs::remove_file(source).unwrap();
    let clip = PreparedClip::new(&raw).unwrap();
    let mut scratch = clip.scratch();
    assert_eq!(
        (clip.vertices(), clip.triangles(), clip.joints()),
        (14, 10, 2)
    );
    assert_eq!(clip.material_order, Some([1, 0]));
    assert_eq!(clip.validated_track_rows, 9);
    let mut renderer = Renderer::new();
    renderer.enable_replay_phases();
    let mut taken = Vec::new();
    for (flag, value, seconds, expected) in [
        (
            "--key",
            "1",
            0.375f64,
            include_str!("../../../tests/fixtures/external-rig-r117-authored.scene.json"),
        ),
        (
            "--time",
            ".625",
            0.625f64,
            include_str!("../../../tests/fixtures/external-rig-r117-interior.scene.json"),
        ),
    ] {
        let destination = room.0.join(format!("{value}.scene.json"));
        let args = [
            "--scene",
            project.to_str().unwrap(),
            flag,
            value,
            "--out",
            destination.to_str().unwrap(),
        ]
        .map(str::to_owned);
        super::super::run("sample-external-rig", &args).unwrap();
        let actual = crate::scene::Scene::parse(&fs::read_to_string(destination).unwrap()).unwrap();
        assert_eq!(
            actual
                .objects
                .iter()
                .map(|o| o.id.as_str())
                .collect::<Vec<_>>(),
            ["skeletal-snapshot-1", "skeletal-snapshot-2"]
        );
        let mut native = actual.generate().unwrap();
        let hand = crate::scene::Scene::parse(expected)
            .unwrap()
            .generate()
            .unwrap();
        native.camera = hand.camera;
        native.light = hand.light;
        let cached = clip.pose(seconds, &mut scratch).unwrap();
        let playback = Generated {
            meshes: cached.meshes,
            camera: hand.camera,
            light: hand.light,
        };
        for (mesh, (stored, oracle)) in playback
            .meshes
            .iter()
            .zip(native.meshes.iter().zip(&hand.meshes))
        {
            geometry(mesh, stored);
            // Math controls have the same f32 values, with geometric zero
            // compared as zero regardless of incidental arithmetic sign.
            assert_eq!(mesh.vertices, oracle.vertices);
            assert_eq!(mesh.indices, oracle.indices);
            assert_eq!(mesh.material, oracle.material);
        }
        let observed = image(&mut renderer, &playback);
        assert_eq!(observed, image(&mut renderer, &native));
        assert_eq!(observed, image(&mut renderer, &hand));
        let mut swap = hand.clone();
        swap.meshes[0].material = hand.meshes[1].material;
        swap.meshes[1].material = hand.meshes[0].material;
        let swapped = image(&mut renderer, &swap);
        assert_ne!(observed.0, swapped.0);
        assert_eq!(observed.1, swapped.1);
        for omit in 0..2 {
            let mut missing = hand.clone();
            missing.meshes.remove(omit);
            let visible = image(&mut renderer, &missing);
            assert_ne!(observed.0, visible.0);
            assert_ne!(observed.1, visible.1);
        }
        taken.push(observed);
    }
    assert_ne!(taken[0].0, taken[1].0);
    assert_ne!(taken[0].1, taken[1].1);
}

#[test]
fn external_playback_interleaved_vertex_rows_match_packed_f32_geometry_rgb_and_depth() {
    // Frozen R117 accepts the split asset and refuses the strided one. The
    // independent GLB author verified each accessor element is byte-identical.
    let split_bytes = STANDARD
        .decode(
            include_str!("../../../tests/fixtures/external-rig-r118-same-data-split.glb.b64")
                .trim(),
        )
        .unwrap();
    let record_bytes = STANDARD
        .decode(
            include_str!(
                "../../../tests/fixtures/external-rig-r118-independent-interleaved.glb.b64"
            )
            .trim(),
        )
        .unwrap();
    let split = PreparedClip::new(&split_bytes).unwrap();
    let strided = PreparedClip::new(&record_bytes).unwrap();
    let mut sa = split.scratch();
    let mut sb = strided.scratch();
    let times = grid(&split, 8).unwrap();
    assert_eq!(times, grid(&strided, 8).unwrap());
    assert_eq!(strided.material_order, Some([1, 0]));
    assert_eq!(
        (
            strided.vertices(),
            strided.triangles(),
            strided.blended_vertices
        ),
        (14, 10, 6)
    );
    let (camera, light) = first_view(&split, &split.pose(times[0], &mut sa).unwrap());
    assert_eq!(
        (camera, light),
        first_view(&strided, &strided.pose(times[0], &mut sb).unwrap())
    );
    let mut split_renderer = Renderer::new();
    split_renderer.enable_replay_phases();
    let mut record_renderer = Renderer::new();
    record_renderer.enable_replay_phases();
    let mut hand_renderer = Renderer::new();
    hand_renderer.enable_replay_phases();
    for (i, time) in times.into_iter().enumerate() {
        let a = split.pose(time, &mut sa).unwrap();
        let b = strided.pose(time, &mut sb).unwrap();
        assert_eq!(a.interval, b.interval);
        assert_eq!(a.meshes.len(), b.meshes.len());
        for (split, record) in a.meshes.iter().zip(&b.meshes) {
            geometry(split, record);
        }
        let a = Generated {
            meshes: a.meshes,
            camera,
            light,
        };
        let b = Generated {
            meshes: b.meshes,
            camera,
            light,
        };
        let packed = image(&mut split_renderer, &a);
        let records = image(&mut record_renderer, &b);
        assert_eq!(packed, records);
        let independent = match i {
            3 => include_str!("../../../tests/fixtures/external-rig-r117-authored.scene.json"),
            5 => include_str!("../../../tests/fixtures/external-rig-r117-interior.scene.json"),
            _ => continue,
        };
        let mut world = crate::scene::Scene::parse(independent)
            .unwrap()
            .generate()
            .unwrap();
        world.camera = camera;
        world.light = light;
        assert_eq!(packed, image(&mut hand_renderer, &world));
    }
}

#[test]
fn external_playback_two_named_clips_match_distinct_rig_geometry_rgb_and_raw_depth() {
    let both = STANDARD
        .decode(include_str!("../../../tests/fixtures/external-rig-r119-two.glb.b64").trim())
        .unwrap();
    let mut at_shared_time = Vec::new();
    for (name, solo, grid_endpoints, hand) in [
        (
            "RibbonAndFin",
            include_str!("../../../tests/fixtures/external-rig-r119-sweep.glb.b64"),
            (0., 0.875, 8),
            [
                (
                    0.375,
                    include_str!("../../../tests/fixtures/external-rig-r117-authored.scene.json"),
                ),
                (
                    0.625,
                    include_str!("../../../tests/fixtures/external-rig-r117-interior.scene.json"),
                ),
            ],
        ),
        (
            "Side Reach",
            include_str!("../../../tests/fixtures/external-rig-r119-reach.glb.b64"),
            (0.25, 1., 7),
            [
                (
                    0.5,
                    include_str!(
                        "../../../tests/fixtures/external-rig-r119-reach-authored.scene.json"
                    ),
                ),
                (
                    0.75,
                    include_str!(
                        "../../../tests/fixtures/external-rig-r119-reach-interior.scene.json"
                    ),
                ),
            ],
        ),
    ] {
        let solo = STANDARD.decode(solo.trim()).unwrap();
        let solo = PreparedClip::new(&solo).unwrap();
        let paired = PreparedClip::with_name(&both, Some(name)).unwrap();
        assert_eq!(paired.animation, name);
        assert_eq!(paired.validated_timeline_rows, 6);
        assert_eq!(paired.validated_track_rows, 18);
        assert_eq!(paired.material_order, Some([1, 0]));
        let (start, end, frame_count) = grid_endpoints;
        let frames = grid(&paired, 8).unwrap();
        assert_eq!(frames, grid(&solo, 8).unwrap());
        assert_eq!(
            (frames[0], frames[frames.len() - 1], frames.len()),
            (start, end, frame_count)
        );
        let mut a = solo.scratch();
        let mut b = paired.scratch();
        let (camera, light) = first_view(&solo, &solo.pose(start, &mut a).unwrap());
        assert_eq!(
            (camera, light),
            first_view(&paired, &paired.pose(start, &mut b).unwrap())
        );
        let mut reference_renderer = Renderer::new();
        reference_renderer.enable_replay_phases();
        let mut selected_renderer = Renderer::new();
        selected_renderer.enable_replay_phases();
        let mut analytic_renderer = Renderer::new();
        analytic_renderer.enable_replay_phases();
        for t in frames {
            let one = solo.pose(t, &mut a).unwrap();
            let two = paired.pose(t, &mut b).unwrap();
            assert_eq!(one.interval, two.interval);
            assert_eq!(one.meshes.len(), two.meshes.len());
            for (p, q) in one.meshes.iter().zip(&two.meshes) {
                geometry(p, q);
            }
            let one = Generated {
                meshes: one.meshes,
                camera,
                light,
            };
            let two = Generated {
                meshes: two.meshes,
                camera,
                light,
            };
            let observed = image(&mut selected_renderer, &two);
            let baseline = image(&mut reference_renderer, &one);
            assert_eq!(observed, baseline);
            if let Some((_, scene)) = hand.iter().find(|(seconds, _)| *seconds == t) {
                let mut world = crate::scene::Scene::parse(scene)
                    .unwrap()
                    .generate()
                    .unwrap();
                world.camera = camera;
                world.light = light;
                assert_eq!(observed, image(&mut analytic_renderer, &world));
            }
            if t == 0.625 {
                at_shared_time.push(two);
            }
        }
    }
    // Both clips can sample .625, but must actually move/ shade the same rig
    // differently; put them under one exact camera instead of allowing the
    // first-pose framing difference to explain all the raster differences.
    assert_eq!(at_shared_time.len(), 2);
    at_shared_time[1].camera = at_shared_time[0].camera;
    at_shared_time[1].light = at_shared_time[0].light;
    assert_ne!(
        at_shared_time[0].meshes[0].vertices,
        at_shared_time[1].meshes[0].vertices
    );
    let mut renderer = Renderer::new();
    renderer.enable_replay_phases();
    let a = image(&mut renderer, &at_shared_time[0]);
    let b = image(&mut renderer, &at_shared_time[1]);
    assert_ne!(a.0, b.0);
    assert_ne!(a.1, b.1);
}

#[test]
fn external_playback_keeps_authored_sides_at_pose_and_flips_only_the_moving_backface_rgb() {
    let authored = STANDARD
        .decode(include_str!("../../../tests/fixtures/external-rig-r120-sided.glb.b64").trim())
        .unwrap();
    let ordinary = STANDARD
        .decode(include_str!("../../../tests/fixtures/external-rig-r120-ordinary.glb.b64").trim())
        .unwrap();
    for (name, backs) in [
        ("Turn pane", &[false, false, true, true, true][..]),
        ("Translate only", &[false, false, false][..]),
    ] {
        let flagged = PreparedClip::with_name(&authored, Some(name)).unwrap();
        let old = PreparedClip::with_name(&ordinary, Some(name)).unwrap();
        let mut a = flagged.scratch();
        let mut b = old.scratch();
        let times = grid(&flagged, 4).unwrap();
        assert_eq!(times, grid(&old, 4).unwrap());
        assert_eq!(times.len(), backs.len());
        assert_eq!(flagged.material_order, Some([1, 0]));
        assert_eq!(flagged.double_sided_primitives(), 1);
        let (camera, light) = first_view(&flagged, &flagged.pose(times[0], &mut a).unwrap());
        assert_eq!(
            (camera, light),
            first_view(&old, &old.pose(times[0], &mut b).unwrap())
        );
        let mut ro = Renderer::new();
        ro.enable_replay_phases();
        let mut rn = Renderer::new();
        rn.enable_replay_phases();
        let mut expected = Renderer::new();
        expected.enable_replay_phases();
        for (t, &back) in times.into_iter().zip(backs) {
            let a = flagged.pose(t, &mut a).unwrap();
            let b = old.pose(t, &mut b).unwrap();
            assert_eq!(a.interval, b.interval);
            assert_eq!(a.meshes.len(), 2);
            assert_eq!(b.meshes.len(), 2);
            for (fresh, legacy) in a.meshes.iter().zip(&b.meshes) {
                geometry(fresh, legacy);
                assert!(fresh.vertices.iter().all(|v| v.normal.is_normalized()));
            }
            assert!(a.meshes[0].double_sided);
            assert!(!a.meshes[1].double_sided);
            assert!(b.meshes.iter().all(|m| !m.double_sided));
            let actual = Generated {
                meshes: a.meshes,
                camera,
                light,
            };
            let old = Generated {
                meshes: b.meshes,
                camera,
                light,
            };
            let before = image(&mut ro, &old);
            let after = image(&mut rn, &actual);
            assert_eq!(after.1, before.1, "raw f32 camera depth at {name}/{t}");
            assert_eq!(
                after.0 != before.0,
                back,
                "only the moving pane backface should re-shade"
            );
            let mut reference = old;
            if back {
                for v in &mut reference.meshes[0].vertices {
                    v.normal = -v.normal;
                }
            }
            assert_eq!(after, image(&mut expected, &reference));
            let independent = match (name, t) {
                ("Turn pane", 0.75) => {
                    include_str!("../../../tests/fixtures/external-rig-r120-flipped-key.scene.json")
                }
                ("Turn pane", 1.) => include_str!(
                    "../../../tests/fixtures/external-rig-r120-flipped-interior.scene.json"
                ),
                _ => continue,
            };
            // Authored independently using exact rational midpoint and
            // winding sign, not by negating the skinning implementation.
            let mut oracle = crate::scene::Scene::parse(independent)
                .unwrap()
                .generate()
                .unwrap();
            oracle.camera = camera;
            oracle.light = light;
            assert_eq!(after, image(&mut expected, &oracle));
        }
    }
}

#[test]
fn external_rig_wide_weights_match_rational_poses_rgb_and_raw_depth_without_changing_one_two() {
    let bytes = STANDARD
        .decode(include_str!("../../../tests/fixtures/external-rig-r121-wide.glb.b64").trim())
        .unwrap();
    let legacy_bytes = STANDARD
        .decode(include_str!("../../../tests/fixtures/external-rig-r121-legacy.glb.b64").trim())
        .unwrap();
    let refused = PreparedClip::new(&bytes)
        .err()
        .expect("legacy mode must refuse three/four active lanes");
    assert_eq!(
        (refused.code, refused.path.as_str()),
        ("unsupported_skeletal_snapshot", "WEIGHTS_0")
    );
    let wide = PreparedClip::with_name_and_mode(&bytes, None, WeightMode::BlendFour).unwrap();
    let legacy = PreparedClip::new(&legacy_bytes).unwrap();
    assert_eq!(wide.wide_vertices, [4, 4]);
    assert_eq!(legacy.wide_vertices, [0, 0]);
    let mut a = wide.scratch();
    let mut b = legacy.scratch();
    let times = grid(&wide, 4).unwrap();
    assert_eq!(times, [0.25, 0.5, 0.75, 1., 1.25]);
    let (camera, light) = first_view(&wide, &wide.pose(times[0], &mut a).unwrap());
    let mut current = Renderer::new();
    current.enable_replay_phases();
    let mut expected = Renderer::new();
    expected.enable_replay_phases();
    let mut original = Renderer::new();
    original.enable_replay_phases();
    let words = |v: &Vertex| {
        (
            v.position.to_array().map(f32::to_bits),
            v.normal.to_array().map(f32::to_bits),
        )
    };
    for (i, t) in times.into_iter().enumerate() {
        let frame = wide.pose(t, &mut a).unwrap();
        let old = legacy.pose(t, &mut b).unwrap();
        assert_eq!(frame.interval, old.interval);
        let manual = [
            include_str!("../../../tests/fixtures/external-rig-r121-analytic-0.scene.json"),
            include_str!("../../../tests/fixtures/external-rig-r121-analytic-1.scene.json"),
            include_str!("../../../tests/fixtures/external-rig-r121-analytic-2.scene.json"),
            include_str!("../../../tests/fixtures/external-rig-r121-analytic-3.scene.json"),
            include_str!("../../../tests/fixtures/external-rig-r121-analytic-4.scene.json"),
        ][i];
        // Fixture author evaluates exact rational quaternion matrices and
        // independently normalizes the f64 weighted directions, including
        // both in-between times. No reference cache or duplicate evaluator.
        let mut world = crate::scene::Scene::parse(manual)
            .unwrap()
            .generate()
            .unwrap();
        world.camera = camera;
        world.light = light;
        geometry(&frame.meshes[0], &world.meshes[0]);
        assert!(frame.meshes[0].vertices[..8]
            .iter()
            .map(words)
            .eq(old.meshes[0].vertices[..8].iter().map(words)));
        let actual = Generated {
            meshes: frame.meshes,
            camera,
            light,
        };
        let old = Generated {
            meshes: old.meshes,
            camera,
            light,
        };
        let observed = image(&mut current, &actual);
        assert_eq!(observed, image(&mut expected, &world));
        if i == 2 {
            let old = image(&mut original, &old);
            assert_ne!(
                observed.0, old.0,
                "discarding the 3/4th weights changes real shading"
            );
            assert_ne!(
                observed.1, old.1,
                "discarding the 3/4th weights changes real geometry/depth"
            );
        }
    }
}

const DIRECT_THREE: &str =
    include_str!("../../../tests/fixtures/external-rig-r124-three-root.glb.b64");

fn direct_args(asset: &Path, out: &Path) -> [String; 12] {
    [
        "--asset",
        asset.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--clip",
        "Courier shift",
        "--fps",
        "4",
        "--width",
        "195",
        "--height",
        "153",
    ]
    .map(str::to_owned)
}

#[test]
fn external_direct_three_roots_keeps_shared_high_joint_slots_and_raw_depth() {
    use crate::scene::{Material, Vertex};
    use glam::Vec3;
    let bytes = STANDARD
        .decode(DIRECT_THREE.split_whitespace().collect::<String>())
        .unwrap();
    // This is a separate profile. No one can bypass old packaged caps by
    // relabelling a raw source as the JSON envelope.
    assert!(PreparedClip::with_name(&bytes, Some("Courier shift")).is_err());
    let original_parts = [
        [[0.5, -0.25, 0.], [1., -0.25, 0.], [0.75, 0.25, 0.]],
        [
            [0., 0.75, -0.125],
            [-0.25, 0.25, -0.125],
            [0.25, 0.25, -0.125],
        ],
        [[-1., -0.25, 0.], [-0.5, -0.25, 0.], [-0.75, 0.25, 0.]],
    ];
    let cold = Material {
        base_color: Vec3::new(0.1875, 0.375, 0.8125),
        roughness: 0.625,
        metallic: 0.0625,
    };
    let warm = Material {
        base_color: Vec3::new(0.875, 0.5625, 0.3125),
        roughness: 0.5,
        metallic: 0.25,
    };
    let authored_rgb = Arc::new(vec![
        Vec3::new(-0.0, f32::from_bits(1), 0.49819),
        Vec3::new(0.07215, 0.8143, 0.02415),
        Vec3::new(0.6271, 0.03121, 0.72991),
    ]);
    for (name, axis, sign) in [
        ("Courier shift", Vec3::X, 1.),
        ("Courier rise", Vec3::Y, -1.),
    ] {
        let (clip, graph) = PreparedClip::from_glb(&bytes, name).unwrap();
        assert_eq!(
            (
                clip.joints(),
                clip.vertices(),
                clip.triangles(),
                clip.wide_vertices
            ),
            (67, 9, 3, [0, 3])
        );
        assert_eq!((graph.nodes, graph.material_slots), (70, 2));
        assert_eq!(graph.mesh_root_order, [68, 69, 67]);
        assert_eq!(graph.material_order, [1, 0, 1]);
        let times = grid(&clip, 4).unwrap();
        let mut scratch = clip.scratch();
        let (camera, light) = first_view(&clip, &clip.pose(times[0], &mut scratch).unwrap());
        let mut raster = Renderer::new();
        let mut oracle = Renderer::new();
        raster.enable_replay_phases();
        oracle.enable_replay_phases();
        let mut previous = None;
        for (frame, time) in times.into_iter().enumerate() {
            let actual = clip.pose(time, &mut scratch).unwrap();
            // The authored root advances k/32 and children advance
            // +2k/32, +3k/32 and +4k/32 locally. Slot 66 selects root,
            // 65 its first child, etc. A half key is exact dyadic math.
            let k = sign * frame as f32 * 0.5;
            let motions = [k * 1.5 / 32., k * 2.375 / 32., k / 32.];
            let mut reference = Vec::new();
            for (i, positions) in original_parts.iter().enumerate() {
                let mesh = Mesh {
                    material: if i == 1 { warm } else { cold },
                    double_sided: i == 1,
                    vertex_rgb: (i == 1).then(|| authored_rgb.clone()),
                    normal_paint: None,
                    metallic_roughness: None,
                    paint: None,
                    uv: Vec::new(),
                    vertices: positions
                        .iter()
                        .map(|&p| Vertex {
                            position: Vec3::from_array(p) + axis * motions[i],
                            normal: Vec3::Z,
                        })
                        .collect(),
                    indices: vec![0, 1, 2],
                };
                geometry(&actual.meshes[i], &mesh);
                assert_eq!(actual.meshes[i].double_sided, mesh.double_sided);
                let rgb_bits = |m: &Mesh| {
                    m.vertex_rgb.as_ref().map(|colors| {
                        colors
                            .iter()
                            .map(|v| v.to_array().map(f32::to_bits))
                            .collect::<Vec<_>>()
                    })
                };
                assert_eq!(rgb_bits(&actual.meshes[i]), rgb_bits(&mesh));
                reference.push(mesh);
            }
            let actual = Generated {
                meshes: actual.meshes,
                camera,
                light,
            };
            let expected = Generated {
                meshes: reference,
                camera,
                light,
            };
            let current = image(&mut raster, &actual);
            assert_eq!(current, image(&mut oracle, &expected));
            if let Some(last) = previous.replace(current.clone()) {
                assert_ne!(last.0, current.0);
                assert_ne!(last.1, current.1);
            }
        }
    }
}

#[test]
fn external_direct_pinned_glb_and_atomic_output_are_checked_after_real_render() {
    let room = Room::new();
    let source = room.0.join("original.glb");
    let complete = room.0.join("complete.png");
    let unpublished = room.0.join("unpublished.png");
    let alternate = room.0.join("same bytes new inode.glb");
    let raw = STANDARD
        .decode(DIRECT_THREE.split_whitespace().collect::<String>())
        .unwrap();
    fs::write(&source, &raw).unwrap();
    fs::write(&alternate, &raw).unwrap();
    run(&direct_args(&source, &complete)).unwrap();
    let valid = fs::read(&complete).unwrap();
    assert_eq!(&valid[valid.len() - 8..valid.len() - 4], b"IEND");
    let args = direct_args(&source, &unpublished);
    let error = run_with(&args, valid.len() - 1, || {
        panic!("never publish a truncated APNG")
    })
    .unwrap_err();
    assert_eq!(
        (error.code, error.path.as_str()),
        ("external_playback_budget", "--out")
    );
    assert!(!unpublished.exists());
    let error = run_with(&args, MAX_OUTPUT, || {
        fs::rename(&alternate, &source).unwrap();
        Ok(())
    })
    .unwrap_err();
    assert_eq!(
        (error.code, error.path.as_str()),
        ("input_changed", "--asset")
    );
    assert!(!unpublished.exists());
    assert_eq!(fs::read(&source).unwrap(), raw);
    let error = run_with(&args, MAX_OUTPUT, || {
        fs::write(&unpublished, b"unchanged competing file").unwrap();
        Ok(())
    })
    .unwrap_err();
    assert_eq!(
        (error.code, error.path.as_str()),
        ("output_conflict", "--out")
    );
    assert_eq!(fs::read(unpublished).unwrap(), b"unchanged competing file");
    assert_eq!(fs::read(complete).unwrap(), valid);
}

#[derive(serde::Deserialize)]
struct ExternalArchivePose {
    clip: String,
    time: f64,
    scene: String,
}

#[test]
#[ignore = "requires unchanged archived Bo GLB and the independent full-model replay data"]
fn external_direct_archived_bo_compares_independent_pni_roles_and_raw_f32_depth() {
    use crate::scene::Scene;
    let source = std::env::var_os("ROZZ_R124_BO").expect("ROZZ_R124_BO");
    let directory = PathBuf::from(std::env::var_os("ROZZ_R124_ORACLE").expect("ROZZ_R124_ORACLE"));
    let bytes = fs::read(source).unwrap();
    assert_eq!(bytes.len(), 1_660_968);
    let cases: Vec<ExternalArchivePose> =
        serde_json::from_slice(&fs::read(directory.join("cases.json")).unwrap()).unwrap();
    assert_eq!(cases.len(), 6);
    let mut raster = Renderer::new();
    let mut control = Renderer::new();
    raster.enable_replay_phases();
    control.enable_replay_phases();
    let mut gate = true;
    for name in ["Walk", "Run"] {
        let (clip, _) = PreparedClip::from_glb(&bytes, name).unwrap();
        let mut scratch = clip.scratch();
        let (camera, light) = first_view(&clip, &clip.pose(clip.extent().0, &mut scratch).unwrap());
        for case in cases.iter().filter(|case| case.clip == name) {
            let scene =
                Scene::parse(&fs::read_to_string(directory.join(&case.scene)).unwrap()).unwrap();
            let actual = Generated {
                meshes: clip.pose(case.time, &mut scratch).unwrap().meshes,
                camera,
                light,
            };
            let mut expected = scene.generate().unwrap();
            // Match the raw first-view light. Generic Scene::generate and the
            // CPU renderer would otherwise each normalize the direction.
            expected.camera = camera;
            expected.light = light;
            assert_eq!(actual.meshes.len(), 40);
            assert_eq!(expected.meshes.len(), actual.meshes.len());
            let mut differing_pni = [0; 2];
            let mut max_pni = [0_f32; 2];
            for (m, n) in actual.meshes.iter().zip(&expected.meshes) {
                assert_eq!(m.material, n.material);
                assert_eq!(m.double_sided, n.double_sided);
                assert_eq!(m.indices, n.indices);
                assert_eq!(m.vertices.len(), n.vertices.len());
                let rgb_bits = |g: &Mesh| {
                    g.vertex_rgb.as_ref().map(|v| {
                        v.iter()
                            .map(|v| v.to_array().map(f32::to_bits))
                            .collect::<Vec<_>>()
                    })
                };
                assert_eq!(rgb_bits(m), rgb_bits(n));
                for (u, v) in m.vertices.iter().zip(&n.vertices) {
                    for (i, (a, b)) in [(u.position, v.position), (u.normal, v.normal)]
                        .into_iter()
                        .enumerate()
                    {
                        max_pni[i] = max_pni[i].max((a - b).abs().max_element());
                        for (a, b) in a.to_array().into_iter().zip(b.to_array()) {
                            differing_pni[i] += usize::from(a.to_bits() != b.to_bits());
                        }
                    }
                }
            }
            let a = raster.render(&actual, &camera, 320, 240).unwrap().to_vec();
            let b = control
                .render(&expected, &camera, 320, 240)
                .unwrap()
                .to_vec();
            let differing_pixels = a.iter().zip(&b).filter(|(a, b)| a != b).count();
            let aa = raster.replay_frame().1;
            let bb = control.replay_frame().1;
            let mut differing_depth = 0;
            let mut differing_coverage = 0;
            let mut max_depth = 0_f32;
            for (&a, &b) in aa.iter().zip(bb) {
                differing_depth += usize::from(a.to_bits() != b.to_bits());
                differing_coverage += usize::from((a > 0.) != (b > 0.));
                max_depth = max_depth.max((a - b).abs());
            }
            assert!(aa.iter().any(|d| d.is_finite() && *d > 0.));
            eprintln!("{name} {:.17}: P/N differing components {differing_pni:?} max {max_pni:?}; RGB {differing_pixels}, raw f32 depth {differing_depth}, foreground coverage {differing_coverage}, max depth {max_depth}", case.time);
            gate &= max_pni[0] <= 1e-6
                && max_pni[1] <= 1e-6
                && differing_pixels <= 3
                && differing_coverage == 0
                && max_depth <= 1e-5;
        }
    }
    assert!(
        gate,
        "independent Bo authored pose and raster tolerances exceeded"
    );
}

fn authored_normal_fixture(mode: &str) -> Vec<u8> {
    let source = match mode {
        "cancel" => include_str!("../../../tests/fixtures/external-rig-r125-cancel.glb.b64"),
        "unused" => include_str!("../../../tests/fixtures/external-rig-r125-unused.glb.b64"),
        "zero-normal" => {
            include_str!("../../../tests/fixtures/external-rig-r125-zero-normal.glb.b64")
        }
        "late-degenerate" => {
            include_str!("../../../tests/fixtures/external-rig-r125-late-degenerate.glb.b64")
        }
        _ => unreachable!("fixture"),
    };
    STANDARD
        .decode(source.split_whitespace().collect::<String>())
        .unwrap()
}

fn authored_normal_args(source: &Path, out: &Path) -> [String; 12] {
    [
        "--asset",
        source.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--clip",
        "Authored turn",
        "--fps",
        "4",
        "--width",
        "195",
        "--height",
        "153",
    ]
    .map(str::to_owned)
}

#[test]
fn external_direct_authored_normals_do_not_require_synthesized_face_sums() {
    use crate::scene::Material;
    use glam::Vec3;
    let bytes = authored_normal_fixture("cancel");
    let (clip, _) = PreparedClip::from_glb(&bytes, "Authored turn").unwrap();
    let mut scratch = clip.scratch();
    let camera_light = first_view(&clip, &clip.pose(0., &mut scratch).unwrap());
    // Each face is valid, and row 0 is referenced by both. Their opposite
    // area normals are +Z and -Z; only the irrelevant synthesized sum
    // cancels there. Editable/portable mesh checks must remain unchanged.
    let points = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::NEG_X, Vec3::NEG_Y];
    let order = vec![0, 1, 2, 0, 4, 3];
    let colors = Arc::new(vec![
        Vec3::new(-0., 0.271, 0.733),
        Vec3::new(0.899, 0.216, 0.145),
        Vec3::new(0.201, 0.817, 0.417),
        Vec3::new(0.571, 0.177, 0.169),
        Vec3::new(0.219, 0.404, 0.711),
    ]);
    assert_eq!(points[1].cross(points[2]), Vec3::Z);
    assert_eq!(points[4].cross(points[3]), Vec3::NEG_Z);
    let mut current = Renderer::new();
    let mut oracle = Renderer::new();
    current.enable_replay_phases();
    oracle.enable_replay_phases();
    let mut first_pixels = None;
    for (frame, time) in grid(&clip, 4).unwrap().into_iter().enumerate() {
        let w = (frame as i32).min(4 - frame as i32) as f32 * 0.5;
        let delta = Vec3::new(w * 0.25, w * 0.125, 0.);
        let expected = Generated {
            meshes: vec![Mesh {
                material: Material {
                    base_color: Vec3::new(0.875, 0.5625, 0.3125),
                    roughness: 0.5,
                    metallic: 0.25,
                },
                vertices: points
                    .into_iter()
                    .map(|p| Vertex {
                        position: p + delta,
                        normal: Vec3::Z,
                    })
                    .collect(),
                indices: order.clone(),
                double_sided: true,
                vertex_rgb: Some(colors.clone()),
                paint: None,
                metallic_roughness: None,
                normal_paint: None,
                uv: Vec::new(),
            }],
            camera: camera_light.0,
            light: camera_light.1,
        };
        let actual = Generated {
            meshes: clip.pose(time, &mut scratch).unwrap().meshes,
            camera: camera_light.0,
            light: camera_light.1,
        };
        geometry(&actual.meshes[0], &expected.meshes[0]);
        assert!(actual.meshes[0].double_sided);
        let rgb_bits = |v: &Vec<glam::Vec3>| {
            v.iter()
                .map(|v| v.to_array().map(f32::to_bits))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            rgb_bits(actual.meshes[0].vertex_rgb.as_deref().unwrap()),
            rgb_bits(&colors)
        );
        let rendered = image(&mut current, &actual);
        assert_eq!(rendered, image(&mut oracle, &expected));
        if frame == 0 {
            first_pixels = Some(rendered);
        } else if frame == 2 {
            assert_ne!(rendered.0, first_pixels.as_ref().unwrap().0);
            assert_ne!(rendered.1, first_pixels.as_ref().unwrap().1);
        }
    }

    let portable = PreparedClip::with_name(&bytes, Some("Authored turn")).unwrap();
    let rejected = portable
        .pose(0., &mut portable.scratch())
        .err()
        .expect("legacy native-compatible smoothing is still strict");
    assert_eq!(
        (rejected.code, rejected.path.as_str()),
        ("invalid_mesh", "objects[0].geometry.positions[0]")
    );
    let room = Room::new();
    let source = room.0.join("authored.glb");
    let output = room.0.join("new.png");
    fs::write(&source, &bytes).unwrap();
    let receipt: serde_json::Value =
        serde_json::from_str(&run(&authored_normal_args(&source, &output)).unwrap()).unwrap();
    assert_eq!(receipt["frames"], 5);
    assert_eq!(receipt["vertex_color_rows"], 5);
    let png = fs::read(output).unwrap();
    assert_eq!(&png[png.len() - 8..png.len() - 4], b"IEND");
    assert_eq!(fs::read(source).unwrap(), bytes);
}

#[test]
fn external_direct_authored_normals_keep_index_usage_pose_area_and_bad_normal_guards() {
    let room = Room::new();
    for (mode, code, path) in [
        ("unused", "invalid_mesh", "objects[0].geometry.positions[5]"),
        ("zero-normal", "invalid_skeletal_glb", "mesh attributes"),
        (
            "late-degenerate",
            "invalid_mesh",
            "objects[0].geometry.indices[0]",
        ),
    ] {
        let bytes = authored_normal_fixture(mode);
        let file = room.0.join(format!("{mode}.glb"));
        let output = room.0.join(format!("{mode}.png"));
        fs::write(&file, &bytes).unwrap();
        if mode == "late-degenerate" {
            let (clip, _) = PreparedClip::from_glb(&bytes, "Authored turn").unwrap();
            let mut cache = clip.scratch();
            assert!(clip.pose(0., &mut cache).is_ok());
            assert!(clip.pose(0.25, &mut cache).is_ok());
            assert!(clip.pose(0.5, &mut cache).is_err());
        }
        let failure = run_with(&authored_normal_args(&file, &output), MAX_OUTPUT, || {
            panic!("a bad or partial direct result may not reach publication")
        })
        .unwrap_err();
        assert_eq!(
            (failure.code, failure.path.as_str()),
            (code, path),
            "{mode}"
        );
        assert!(!output.exists());
        assert_eq!(fs::read(file).unwrap(), bytes);
    }
}

#[derive(serde::Deserialize)]
struct AuthoredArchivePose {
    clip: String,
    time: f64,
    scene: String,
    decoded_apng_frame: Option<String>,
}

#[test]
#[ignore = "requires unchanged archived Rina GLB and the independent authored-pose replay data"]
fn external_direct_archived_rina_authored_poses_match_full_rgb_and_raw_depth() {
    use crate::scene::{Geometry, Scene};
    let source = std::env::var_os("ROZZ_R125_RINA").expect("ROZZ_R125_RINA");
    let directory = PathBuf::from(std::env::var_os("ROZZ_R125_ORACLE").expect("ROZZ_R125_ORACLE"));
    let bytes = fs::read(source).unwrap();
    let cases: Vec<AuthoredArchivePose> =
        serde_json::from_slice(&fs::read(directory.join("cases.json")).unwrap()).unwrap();
    assert_eq!(cases.len(), 6);
    let mut current = Renderer::new();
    let mut independent = Renderer::new();
    current.enable_replay_phases();
    independent.enable_replay_phases();
    let mut raster_exact = true;
    let mut pni_bounded = true;
    for clip_name in ["Walk", "Run"] {
        let (clip, graph) = PreparedClip::from_glb(&bytes, clip_name).unwrap();
        assert_eq!((clip.joints(), graph.mesh_root_order.len()), (163, 29));
        let mut scratch = clip.scratch();
        let start = clip.pose(clip.extent().0, &mut scratch).unwrap();
        let (camera, light) = first_view(&clip, &start);
        for case in cases.iter().filter(|case| case.clip == clip_name) {
            // The independently computed descriptor is a compact wire for
            // this test's float arrays. Do not call Scene::parse/generate:
            // that would intentionally reject the affected native edit mesh.
            let oracle: Scene =
                serde_json::from_slice(&fs::read(directory.join(&case.scene)).unwrap()).unwrap();
            assert_eq!(oracle.camera, camera);
            assert_eq!(oracle.light, light);
            let expected = Generated {
                meshes: oracle
                    .objects
                    .into_iter()
                    .map(|object| {
                        let (positions, normals, indices, color) = match object.geometry {
                            Geometry::MeshCompactRgb {
                                positions,
                                normals,
                                indices,
                                rgb,
                            } => (positions, normals, indices, Some(rgb)),
                            Geometry::MeshCompact {
                                positions,
                                normals,
                                indices,
                                uv,
                            } => {
                                assert!(uv.is_empty());
                                (positions, normals, indices, None)
                            }
                            _ => panic!("oracle authored draw format"),
                        };
                        Mesh {
                            vertices: positions
                                .into_iter()
                                .zip(normals)
                                .map(|(position, normal)| Vertex {
                                    position: object.position + position,
                                    normal,
                                })
                                .collect(),
                            indices,
                            material: object.material,
                            double_sided: object.double_sided,
                            vertex_rgb: color,
                            normal_paint: None,
                            paint: None,
                            metallic_roughness: None,
                            uv: Vec::new(),
                        }
                    })
                    .collect(),
                camera,
                light,
            };
            let actual = Generated {
                meshes: clip.pose(case.time, &mut scratch).unwrap().meshes,
                camera,
                light,
            };
            assert_eq!(actual.meshes.len(), expected.meshes.len());
            let rows = |rgb: &Arc<Vec<glam::Vec3>>| {
                rgb.iter()
                    .map(|v| v.to_array().map(f32::to_bits))
                    .collect::<Vec<_>>()
            };
            let mut word_diff = [0; 2];
            let mut max_delta = [0_f64; 2];
            let mut first_words = [None; 2];
            for (part, (p, q)) in actual.meshes.iter().zip(&expected.meshes).enumerate() {
                assert_eq!(p.indices, q.indices);
                assert_eq!(p.vertices.len(), q.vertices.len());
                for (vertex, (u, v)) in p.vertices.iter().zip(&q.vertices).enumerate() {
                    for (stream, (a, b)) in [(u.position, v.position), (u.normal, v.normal)]
                        .into_iter()
                        .enumerate()
                    {
                        for (component, (x, y)) in
                            a.to_array().into_iter().zip(b.to_array()).enumerate()
                        {
                            if x.to_bits() != y.to_bits() {
                                word_diff[stream] += 1;
                                let delta = (f64::from(x) - f64::from(y)).abs();
                                max_delta[stream] = max_delta[stream].max(delta);
                                let ulp = f64::from(x.abs().max(y.abs())) * f64::from(f32::EPSILON);
                                pni_bounded &= delta <= ulp.max(4e-15);
                                first_words[stream].get_or_insert((
                                    part,
                                    vertex,
                                    component,
                                    x,
                                    y,
                                    x.to_bits(),
                                    y.to_bits(),
                                ));
                            }
                        }
                    }
                }
                assert_eq!(p.double_sided, q.double_sided);
                assert_eq!(
                    p.vertex_rgb.as_ref().map(rows),
                    q.vertex_rgb.as_ref().map(rows)
                );
                let bits = |m: &Mesh| {
                    let [r, g, b] = m.material.base_color.to_array();
                    [r, g, b, m.material.roughness, m.material.metallic].map(f32::to_bits)
                };
                assert_eq!(bits(p), bits(q));
            }
            let a = current.render(&actual, &camera, 320, 240).unwrap().to_vec();
            let b = independent.render(&expected, &camera, 320, 240).unwrap();
            let rgb_diff = a.iter().zip(b).filter(|(p, q)| p != q).count();
            let aa = current.replay_frame().1;
            let bb = independent.replay_frame().1;
            let depth_diff = aa
                .iter()
                .zip(bb)
                .filter(|(p, q)| p.to_bits() != q.to_bits())
                .count();
            let depth_delta = aa
                .iter()
                .zip(bb)
                .map(|(&p, &q)| (p - q).abs())
                .fold(0., f32::max);
            raster_exact &= rgb_diff == 0 && depth_diff == 0;
            assert!(aa.iter().any(|d| d.is_finite() && *d > 0.));
            if let Some(frame) = &case.decoded_apng_frame {
                let rgb = fs::read(directory.join(frame)).unwrap();
                assert_eq!(rgb.len(), a.len() * 3);
                assert!(a
                    .iter()
                    .zip(rgb.as_chunks::<3>().0)
                    .all(|(packed, raw)| packed.to_be_bytes()[1..] == raw[..]));
            }
            eprintln!("{clip_name} {:.17}: P/N words {word_diff:?}, max f64 delta {max_delta:?}, first {first_words:?}; ordered I/material/COLOR exact; RGB {rgb_diff}, f32 depth {depth_diff}, depth max {depth_delta}{}",
                      case.time, if case.decoded_apng_frame.is_some() {"; decoded APNG RGB exact to direct"} else {""});
        }
    }
    assert!(
        pni_bounded,
        "independent skin arithmetic exceeded one f32 epsilon or a near-zero f64 bound"
    );
    assert!(
        raster_exact,
        "independent full-frame RGB and raw f32 depth mismatch"
    );
}
