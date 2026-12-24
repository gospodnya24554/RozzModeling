use super::*;

fn args(p: &str, suffix: &str, more: &[&str]) -> Vec<String> {
    [FLAG, p, "--out", suffix]
        .into_iter()
        .chain(more.iter().copied())
        .map(str::to_owned)
        .collect()
}

#[test]
fn actor_pose_cli_refuses_wrong_key_joint_and_outside_angle_before_file_io() {
    let source = "does-not-exist.rzactor";
    let dest = "not-created.rzactor";
    for (flag, val, code) in [
        ("--key", "48", "actor_pose_scope"),
        ("--key", "12.0", "actor_pose_scope"),
        ("--clip", "Jump", "actor_pose_scope"),
        ("--joint", "lowerarm01.L", "actor_pose_scope"),
        ("--local-z-deg", "10.0000001", "actor_pose_angle"),
        ("--local-z-deg", "-10.0001", "actor_pose_angle"),
        ("--local-z-deg", "NaN", "actor_pose_angle"),
        ("--local-z-deg", "1e-50", "actor_pose_angle"),
    ] {
        let options = [
            ("--clip", "Walk"),
            ("--key", "12"),
            ("--joint", "lowerarm01.R"),
            ("--local-z-deg", "5"),
        ]
        .into_iter()
        .flat_map(|(k, v)| [k, if k == flag { val } else { v }])
        .collect::<Vec<_>>();
        let got = run_with(EDIT, &args(source, dest, &options), || {
            panic!("invalid option must not publish")
        })
        .unwrap_err();
        assert_eq!((got.code, got.path.as_str()), (code, flag));
    }
}

#[test]
fn actor_pose_new_envelope_is_hard_bound_on_scope_and_exact_payload() {
    // Hand-authored 40-byte test header, intentionally not a valid GLB body.
    // Header version, declared bytes, +zero XYZ, key/node/time/5.0 degrees.
    let mut blob = [
        b"RZACTR2\0".as_slice(),
        &[4, 0, 0, 0],
        &[0; 12],
        &[
            12, 0, 0, 0, 78, 0, 0, 0, 0xed, 0x40, 0x9a, 0x3e, 0, 0, 0xa0, 0x40,
        ],
        b"glTF",
    ]
    .concat();
    let ingress = split(&blob).unwrap();
    assert_eq!(ingress.translation.words(), [0.; 3]);
    assert_eq!(
        ingress
            .pose
            .unwrap()
            .arm
            .for_joint(ArmJoint::Lower)
            .degrees(),
        5.
    );
    assert_eq!(ingress.asset, b"glTF");
    for (at, value) in [(0, 0), (8, 5), (24, 13), (28, 52), (32, 0), (39, 0x7f)] {
        let old = std::mem::replace(&mut blob[at], value);
        let Err(fault) = split(&blob) else {
            panic!("bad header accepted at {at}");
        };
        assert_eq!(fault.code, "invalid_actor_project", "offset {at}");
        blob[at] = old;
    }
    blob.push(0);
    assert!(matches!(split(&blob), Err(e) if e.code=="invalid_actor_project"));
    assert!(matches!(split(&blob[..38]), Err(e) if e.code=="invalid_actor_project"));
    let mut over = vec![0; 2 * 1024 * 1024 + 25];
    over[..8].copy_from_slice(b"RZACTR1\0");
    assert!(matches!(split(&over), Err(e) if e.code=="input_too_large"));
}

#[cfg(feature = "desktop")]
mod witnessed {
    use super::*;
    use crate::scene::Scene;
    use glam::Vec3;
    use std::{
        fs,
        io::BufWriter,
        path::{Path, PathBuf},
    };

    fn words(path: &Path) -> Vec<u32> {
        fs::read(path)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect()
    }
    fn shape(actual: &Generated) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        let p = actual
            .meshes
            .iter()
            .flat_map(|m| m.vertices.iter())
            .flat_map(|v| v.position.to_array().map(f32::to_bits))
            .collect();
        let n = actual
            .meshes
            .iter()
            .flat_map(|m| m.vertices.iter())
            .flat_map(|v| v.normal.to_array().map(f32::to_bits))
            .collect();
        let i = actual
            .meshes
            .iter()
            .flat_map(|m| m.indices.iter().copied())
            .collect();
        (p, n, i)
    }

    fn raster(world: &Generated) -> (Vec<u8>, Vec<u32>) {
        let mut r = Renderer::new();
        r.enable_replay_phases();
        let colors = r.render(world, &world.camera, 320, 240).unwrap();
        let rgb = colors
            .iter()
            .flat_map(|x| {
                let [_, r, g, b] = x.to_be_bytes();
                [r, g, b]
            })
            .collect();
        let depth = r.replay_frame().1.iter().map(|d| d.to_bits()).collect();
        (rgb, depth)
    }
    fn put_words(path: &Path, words: &[u32]) {
        let mut f = BufWriter::new(fs::File::create_new(path).unwrap());
        for v in words {
            f.write_all(&v.to_le_bytes()).unwrap();
        }
        f.flush().unwrap();
    }

    #[test]
    #[ignore = "requires externally staged source-free Bo projects and the frozen and independent exact-key poses"]
    fn laboratory_r129_actor_saved_pose_exact_key_and_source_races() {
        let param =
            |name| PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("{name}")));
        let evidence = param("ROZZ_R129_POSE_EVIDENCE");
        let project_dir = param("ROZZ_R129_POSE_PROJECTS");
        let capture = param("ROZZ_R129_POSE_CAPTURE");
        fs::create_dir(&capture).unwrap();
        let frozen = evidence.join("frozen-key");
        let independent = evidence.join("independent");
        let base_pos = words(&frozen.join("positions.f32le"));
        let base_nor = words(&frozen.join("normals.f32le"));
        let base_idx = words(&frozen.join("indices.u32le"));
        let base_depth = words(&frozen.join("depth.f32le"));
        let base_palette = fs::read(frozen.join("palette.f64le")).unwrap();
        let base_palette = base_palette.as_chunks::<128>().0;
        assert_eq!(base_palette.len(), 163);
        let fixture: serde_json::Value =
            serde_json::from_slice(&fs::read(independent.join("oracle.json")).unwrap()).unwrap();
        let changed_arm: Vec<usize> =
            serde_json::from_value(fixture["affected_palette_slots"].clone()).unwrap();
        let base_color = fs::read(frozen.join("rgb8")).unwrap();
        let right = fs::read(independent.join("affected-mask.u8")).unwrap();
        let left = fs::read(independent.join("opposite-mask.u8")).unwrap();
        assert_eq!(right.iter().filter(|&&m| m != 0).count(), 2067);
        assert_eq!(left.iter().filter(|&&m| m != 0).count(), 2073);
        assert_eq!(base_pos.len(), 25_381 * 3);
        assert_eq!(base_idx.len(), 48_789 * 3);
        for (project, f, reference) in [
            ("neutral", 0., "+0"),
            ("angle0", 0., "+0"),
            ("angle-0", 0., "+0"),
            ("clear", 0., "+0"),
            ("angle+5", 5., "+5"),
            ("angle-5", -5., "-5"),
            ("angle+10", 10., "+10"),
            ("angle-10", -10., "-10"),
            ("placed", 5., "+5"),
        ] {
            let b = fs::read(project_dir.join(format!("{project}.rzactor"))).unwrap();
            let actor = split(&b).unwrap();
            let arm = actor.pose.map_or_else(ArmZ::default, |p| p.arm);
            assert_eq!(arm.for_joint(ArmJoint::Lower).degrees(), f);
            let (rig, _) = SavedPoseRig::open(actor.asset, "Walk").unwrap();
            let mut observed = rig.view().base().scratch();
            drop(rig.at_authored(saved::LEGACY, arm, &mut observed).unwrap());
            let mut changed_joint_matrices = 0;
            for (slot, (matrix, neutral)) in observed.joint_palette().zip(base_palette).enumerate()
            {
                let exact = matrix
                    .iter()
                    .zip(neutral.as_chunks::<8>().0)
                    .all(|(m, bits)| m.to_le_bytes() == *bits);
                if f == 0. || !changed_arm.contains(&slot) {
                    assert!(exact, "{project}: unchanged palette slot {slot}");
                }
                changed_joint_matrices += usize::from(!exact);
            }
            if f != 0. {
                assert_eq!(changed_joint_matrices, changed_arm.len());
            }
            let actual = world(&actor, &rig, saved::LEGACY).unwrap();
            let (p, n, i) = shape(&actual);
            assert_eq!(i, base_idx, "{project}: unchanged triangle words");
            let (c, z) = raster(&actual);
            let expect = independent.join(format!("angle_{reference}/scene.json"));
            let mut reference_scene = Scene::parse(&fs::read_to_string(expect).unwrap()).unwrap();
            for object in &mut reference_scene.objects {
                object.position = Vec3::from_array(actor.translation.words());
            }
            let mut expected = reference_scene.generate().unwrap();
            // The ordinary native scene parser normalizes the light vector
            // during scene validation. The external route takes the frozen
            // source-view vector itself; check against that exact view and
            // use it with the independently authored static geometry.
            let frozen_camera = serde_json::from_value(fixture["camera"].clone()).unwrap();
            let frozen_light = serde_json::from_value(fixture["light"].clone()).unwrap();
            assert_eq!(actual.camera, frozen_camera);
            assert_eq!(actual.light, frozen_light);
            assert_eq!(expected.camera, frozen_camera);
            expected.light = frozen_light;
            for (p, q) in actual.meshes.iter().zip(&expected.meshes) {
                assert_eq!((p.material, p.double_sided), (q.material, q.double_sided));
                assert_eq!(p.vertex_rgb, q.vertex_rgb);
            }
            let (p2, n2, i2) = shape(&expected);
            assert_eq!(i, i2);
            let close = |x: &[u32], y: &[u32]| {
                let mut delta = 0_f32;
                let mut changed = 0;
                for (&x, &y) in x.iter().zip(y) {
                    delta = delta.max((f32::from_bits(x) - f32::from_bits(y)).abs());
                    changed += usize::from(x != y);
                }
                (delta, changed)
            };
            let (pd, pw) = close(&p, &p2);
            let (nd, nw) = close(&n, &n2);
            assert!(
                pd <= 2e-7 && nd <= 2e-7,
                "{project}: P/N oracle deltas {pd} {nd}"
            );
            if project != "placed" {
                for (j, (&is_right, &is_left)) in right.iter().zip(&left).enumerate() {
                    if is_right == 0 || is_left != 0 {
                        let j = j * 3;
                        assert_eq!(
                            &p[j..j + 3],
                            &base_pos[j..j + 3],
                            "{project}: unchanged unaffected position {j}"
                        );
                        assert_eq!(
                            &n[j..j + 3],
                            &base_nor[j..j + 3],
                            "{project}: unchanged unaffected normal {j}"
                        );
                    }
                }
            }
            let (cr, zr) = raster(&expected);
            let cd = c
                .as_chunks::<3>()
                .0
                .iter()
                .zip(cr.as_chunks::<3>().0)
                .filter(|(a, b)| a != b)
                .count();
            let zd = z.iter().zip(&zr).filter(|(a, b)| a != b).count();
            if f == 0. {
                assert_eq!(p, base_pos);
                assert_eq!(n, base_nor);
                assert_eq!(c, base_color);
                assert_eq!(z, base_depth);
                assert_eq!(zd, 0, "{project}: frozen depth and independent depth");
            } else {
                assert_ne!(z, base_depth);
                assert_ne!(c, base_color);
            }
            println!("{project}: independent P words={pw} abs={pd:.2e}, N words={nw} abs={nd:.2e}, RGB cells={cd}, depth words={zd}");
            let stem = capture.join(project);
            fs::create_dir(&stem).unwrap();
            fs::write(stem.join("rgb8"), c).unwrap();
            put_words(&stem.join("depth.f32le"), &z);
            put_words(&stem.join("positions.f32le"), &p);
            put_words(&stem.join("normals.f32le"), &n);
        }

        // Two race moments are injected only at the actual guarded link point.
        let original = fs::read(project_dir.join("neutral.rzactor")).unwrap();
        let first = capture.join("input.rzactor");
        let replacement = capture.join("different-inode.rzactor");
        let edited = capture.join("never-published.rzactor");
        fs::write(&first, &original).unwrap();
        fs::write(&replacement, &original).unwrap();
        let cli = args(
            first.to_str().unwrap(),
            edited.to_str().unwrap(),
            &[
                "--clip",
                "Walk",
                "--key",
                "12",
                "--joint",
                "lowerarm01.R",
                "--local-z-deg",
                "5",
            ],
        );
        let fault = run_with(EDIT, &cli, || {
            fs::rename(&replacement, &first).unwrap();
            Ok(())
        })
        .unwrap_err();
        assert_eq!((fault.code, fault.path.as_str()), ("input_changed", FLAG));
        assert!(!edited.exists());
        let pic = capture.join("existing-preview.png");
        let cli = args(
            first.to_str().unwrap(),
            pic.to_str().unwrap(),
            &[
                "--clip", "Walk", "--key", "12", "--width", "320", "--height", "240",
            ],
        );
        let fault = run_with(PREVIEW, &cli, || {
            fs::write(&pic, b"competing publish").unwrap();
            Ok(())
        })
        .unwrap_err();
        assert_eq!(fault.code, "output_conflict");
        assert_eq!(fs::read(&pic).unwrap(), b"competing publish");
        println!("caught exact-file replacement and late competing destination before publish");
    }
}
