use super::*;

#[test]
fn actor_arm_v3_checks_closed_fields_exact_length_and_legacy_caps() {
    // Hand-authored 44-byte header for Run key 8 and +5/-7, with a tiny
    // placeholder body to exercise the envelope boundary only.
    let mut blob = [
        b"RZACTR3\0".as_slice(),
        &[4, 0, 0, 0],
        &[0; 12],
        &[
            1, 0, 0, 0, 8, 0, 0, 0, 0xcd, 0xcc, 0x4c, 0x3e, 0, 0, 0xa0, 0x40, 0, 0, 0xe0, 0xc0,
        ],
        b"glTF",
    ]
    .concat();
    let got = split(&blob).unwrap();
    let pose = got.pose.unwrap();
    assert_eq!(pose.selection.clip.name(), "Run");
    assert_eq!(pose.selection.key, 8);
    assert_eq!(pose.time_bits, 0x3e4ccccd);
    assert_eq!(pose.arm.angles.map(LocalZ::degrees), [5., -7.]);
    assert_eq!(got.asset, b"glTF");
    for (offset, byte) in [
        (0, 0),
        (24, 2),
        (28, 33),
        (35, 0xff),
        (39, 0x7f),
        (43, 0x7f),
    ] {
        let keep = std::mem::replace(&mut blob[offset], byte);
        assert!(
            matches!(split(&blob),Err(e) if e.code=="invalid_actor_project"),
            "byte {offset}"
        );
        blob[offset] = keep;
    }
    blob.push(0);
    assert!(matches!(split(&blob),Err(e) if e.code=="invalid_actor_project"));
    assert!(matches!(split(&blob[..43]),Err(e) if e.code=="invalid_actor_project"));
    for (magic, extra) in [(b"RZACTR1\0", 24), (b"RZACTR2\0", 40), (b"RZACTR3\0", 44)] {
        let mut outcome = vec![0; 2 * 1024 * 1024 + extra + 1];
        outcome[..8].copy_from_slice(magic);
        let Err(e) = split(&outcome) else {
            panic!("version cap accepted");
        };
        assert_eq!(e.code, "input_too_large");
        assert_eq!(
            e.message,
            format!("maximum {} bytes", 2 * 1024 * 1024 + extra)
        );
    }
}

#[test]
fn actor_arm_accepts_two_distinct_offsets_and_refuses_duplicate_or_bad_joint() {
    let parse = |tail: &[&str]| -> Result<Operation> {
        let opts = [
            "--actor-project",
            "in.rzactor",
            "--out",
            "out.rzactor",
            "--clip",
            "Run",
            "--key",
            "8",
        ]
        .into_iter()
        .chain(tail.iter().copied())
        .map(str::to_owned)
        .collect::<Vec<_>>();
        let got = Args::parse(EDIT, &opts)?;
        Ok(got.operation)
    };
    let Operation::Set {
        at,
        joints,
        replace_selection: false,
    } = parse(&[
        "--joint-z",
        "lowerarm01.R=-7",
        "--joint-z",
        "upperarm01.R=5",
    ])
    .unwrap()
    else {
        panic!("expected two edit slots");
    };
    assert_eq!(at.clip.name(), "Run");
    assert_eq!(at.key, 8);
    assert_eq!(joints.map(|j| j.unwrap().degrees()), [5., -7.]);
    for (bad, code) in [
        (
            [
                "--joint-z",
                "upperarm01.R=5",
                "--joint-z",
                "upperarm01.R=-7",
            ],
            "actor_pose_scope",
        ),
        (
            [
                "--joint-z",
                "upperarm01.L=5",
                "--joint-z",
                "lowerarm01.R=-7",
            ],
            "actor_pose_scope",
        ),
        (
            [
                "--joint-z",
                "upperarm01.R=5",
                "--joint-z",
                "lowerarm01.R=11",
            ],
            "actor_pose_angle",
        ),
    ] {
        assert!(matches!(parse(&bad),Err(e) if e.code==code));
    }
}

#[cfg(feature = "desktop")]
mod witnessed {
    use super::*;
    use crate::scene::{Light, Scene};
    use std::{
        fs,
        io::BufWriter,
        path::{Path, PathBuf},
    };

    fn bits(path: &Path) -> Vec<u32> {
        fs::read(path)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect()
    }
    fn words(path: &Path, vals: &[u32]) {
        let mut out = BufWriter::new(File::create_new(path).unwrap());
        for v in vals {
            out.write_all(&v.to_le_bytes()).unwrap();
        }
        out.flush().unwrap();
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
    fn render(w: &Generated) -> (Vec<u8>, Vec<u32>) {
        let mut r = Renderer::new();
        r.enable_replay_phases();
        let p = r.render(w, &w.camera, 320, 240).unwrap();
        let rgb = p
            .iter()
            .flat_map(|a| {
                let [_, r, g, b] = a.to_be_bytes();
                [r, g, b]
            })
            .collect();
        let z = r.replay_frame().1.iter().map(|z| z.to_bits()).collect();
        (rgb, z)
    }
    fn budget(a: &[u32], b: &[u32]) -> (f32, usize) {
        assert_eq!(a.len(), b.len());
        let mut max = 0_f32;
        let mut changed = 0;
        for (&a, &b) in a.iter().zip(b) {
            changed += usize::from(a != b);
            max = max.max((f32::from_bits(a) - f32::from_bits(b)).abs());
        }
        (max, changed)
    }

    #[test]
    #[ignore = "requires staged R2 Bo projects and independent/frozen exact-depth controls"]
    fn laboratory_r130_arm_exact_authored_geometry_depth_and_publish() {
        let env = |name| PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("{name}")));
        let ev = env("ROZZ_R130_ARM_PROOFS");
        let projects = env("ROZZ_R130_ARM_PROJECTS");
        let out = env("ROZZ_R130_ARM_CAPTURE");
        fs::create_dir(&out).unwrap();
        let independent = ev.join("independent");
        let issued = ev.join("frozen-exact");
        let meta: serde_json::Value =
            serde_json::from_slice(&fs::read(independent.join("oracle.json")).unwrap()).unwrap();
        let upper = fs::read(independent.join("upper_descendants.u8")).unwrap();
        let lower = fs::read(independent.join("lower_descendants.u8")).unwrap();
        let opposite = fs::read(independent.join("opposite_arm.u8")).unwrap();
        assert_eq!(upper.iter().filter(|&&m| m != 0).count(), 2679);
        assert_eq!(lower.iter().filter(|&&m| m != 0).count(), 2067);
        assert_eq!(opposite.iter().filter(|&&m| m != 0).count(), 2691);
        for at in [
            Selection {
                clip: ActorClip::Run,
                key: 8,
            },
            Selection {
                clip: ActorClip::Walk,
                key: 24,
            },
        ] {
            let case = format!("{}_{}", at.clip.name(), at.key);
            let dst = out.join(&case);
            fs::create_dir(&dst).unwrap();
            let frozen = issued.join(&case);
            let raw_p = bits(&frozen.join("positions.f32le"));
            let raw_n = bits(&frozen.join("normals.f32le"));
            let raw_i = bits(&frozen.join("indices.u32le"));
            let raw_z = bits(&frozen.join("depth.f32le"));
            let raw_c = fs::read(frozen.join("rgb8")).unwrap();
            let matrices = fs::read(frozen.join("palette.f64le")).unwrap();
            let matrices = matrices.as_chunks::<128>().0;
            assert_eq!(matrices.len(), 163);
            let checked: &serde_json::Value = &meta["controls"][&case];
            for v in ["neutral", "clear", "zero", "parent", "child", "both"] {
                let b = fs::read(projects.join(&case).join(format!("{v}.rzactor"))).unwrap();
                let a = split(&b).unwrap();
                let (rig, _) = SavedPoseRig::open(a.asset, at.clip.name()).unwrap();
                let (class, mask) = match v {
                    "child" => ("child", lower.as_slice()),
                    "parent" | "both" => ("parent", upper.as_slice()),
                    _ => ("neutral", &[][..]),
                };
                let touched: Vec<usize> = if class == "neutral" {
                    Vec::new()
                } else {
                    serde_json::from_value(meta["affected_slots"][class].clone()).unwrap()
                };
                let mut scratch = rig.view().base().scratch();
                let offsets = a.arm_for_selected(&rig, at).unwrap();
                drop(rig.at_authored(at, offsets, &mut scratch).unwrap());
                for (i, (x, y)) in scratch.joint_palette().zip(matrices).enumerate() {
                    let same = x
                        .iter()
                        .zip(y.as_chunks::<8>().0)
                        .all(|(m, bits)| m.to_le_bytes() == *bits);
                    assert_eq!(!same, touched.contains(&i), "{case}/{v} palette {i}");
                }
                let actual = world(&a, &rig, at).unwrap();
                let (p, n, i) = shape(&actual);
                assert_eq!(i, raw_i);
                assert_eq!(p.len(), 25_381 * 3);
                let unedited = class == "neutral";
                let known = if unedited { "neutral" } else { v };
                let path = independent.join(&case).join(known).join("scene.json");
                let mut control = Scene::parse(&fs::read_to_string(path).unwrap())
                    .unwrap()
                    .generate()
                    .unwrap();
                let fixed_light: Light = serde_json::from_value(checked["light"].clone()).unwrap();
                assert_eq!(
                    actual.camera,
                    serde_json::from_value(checked["camera"].clone()).unwrap()
                );
                assert_eq!(actual.light, fixed_light);
                assert_eq!(actual.camera, control.camera);
                // Scene validates and normalizes its parsed light vector;
                // use the actual independently captured first-view vector.
                control.light = fixed_light;
                for (a, b) in actual.meshes.iter().zip(&control.meshes) {
                    assert_eq!((a.material, a.double_sided), (b.material, b.double_sided));
                    assert_eq!(a.vertex_rgb, b.vertex_rgb);
                }
                let (p0, n0, i0) = shape(&control);
                assert_eq!(i, i0);
                let (pd, pw) = budget(&p, &p0);
                let (nd, nw) = budget(&n, &n0);
                assert!(pd <= 2e-7 && nd <= 2e-7);
                for i in 0..p.len() / 3 {
                    if unedited || mask[i] == 0 || opposite[i] != 0 {
                        let j = i * 3;
                        assert_eq!(
                            &p[j..j + 3],
                            &raw_p[j..j + 3],
                            "{case}/{v} untouched position {i}"
                        );
                        assert_eq!(
                            &n[j..j + 3],
                            &raw_n[j..j + 3],
                            "{case}/{v} untouched normal {i}"
                        );
                    }
                }
                let (c, z) = render(&actual);
                let (c0, z0) = render(&control);
                assert_eq!(c, c0, "{case}/{v} full independent color");
                assert_eq!(z, z0, "{case}/{v} full independent depth");
                let changed = c
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .zip(raw_c.as_chunks::<3>().0)
                    .filter(|(a, b)| a != b)
                    .count();
                let depth_changed = z.iter().zip(&raw_z).filter(|(a, b)| a != b).count();
                if unedited {
                    assert_eq!((changed, depth_changed), (0, 0));
                } else {
                    assert!(changed > 20 && depth_changed > 20);
                }
                println!("{case}/{v}: P words {pw} (max {pd:.2e}), N words {nw} (max {nd:.2e}), RGB {changed} depth {depth_changed} vs neutral; exact independent RGB/depth");
                let d = dst.join(v);
                fs::create_dir(&d).unwrap();
                fs::write(d.join("rgb8"), c).unwrap();
                words(&d.join("depth.f32le"), &z);
                words(&d.join("positions.f32le"), &p);
                words(&d.join("normals.f32le"), &n);
            }
        }

        // Verify every valid zero-based authored key, not just the two
        // witness scenes, against R129's ordinary checked direct evaluator.
        let p = fs::read(projects.join("neutral.rzactor")).unwrap();
        let source = split(&p).unwrap();
        for clip in [ActorClip::Walk, ActorClip::Run] {
            let (rig, _) = SavedPoseRig::open(source.asset, clip.name()).unwrap();
            let old = rig.view().base();
            let mut a = old.scratch();
            let mut b = old.scratch();
            for key in 0..old.keys() {
                let t = old.time(key);
                let ab = rig
                    .at_authored(Selection { clip, key }, ArmZ::default(), &mut a)
                    .unwrap();
                let cd = old.pose(t, &mut b).unwrap();
                assert_eq!(ab.interval, [key; 2]);
                assert_eq!(ab.interval, cd.interval);
                for (l, r) in ab.meshes.iter().zip(&cd.meshes) {
                    assert_eq!(l.indices, r.indices);
                    for (l, r) in l.vertices.iter().zip(&r.vertices) {
                        assert_eq!(
                            l.position.to_array().map(f32::to_bits),
                            r.position.to_array().map(f32::to_bits)
                        );
                        assert_eq!(
                            l.normal.to_array().map(f32::to_bits),
                            r.normal.to_array().map(f32::to_bits)
                        );
                    }
                }
            }
        }

        let seed = fs::read(projects.join("Run_8/both.rzactor")).unwrap();
        let src = out.join("stage-input.rzactor");
        fs::write(&src, &seed).unwrap();
        let moved = out.join("replacement.rzactor");
        fs::write(&moved, &seed).unwrap();
        let unused = out.join("never.png");
        let cli = |to: &Path, rest: &[&str]| {
            [
                FLAG,
                src.to_str().unwrap(),
                "--out",
                to.to_str().unwrap(),
                "--clip",
                "Run",
                "--key",
                "8",
            ]
            .into_iter()
            .chain(rest.iter().copied())
            .map(str::to_owned)
            .collect::<Vec<_>>()
        };
        let fault = run_with(
            PREVIEW,
            &cli(&unused, &["--width", "320", "--height", "240"]),
            || {
                fs::rename(&moved, &src).unwrap();
                Ok(())
            },
        )
        .unwrap_err();
        assert_eq!(fault.code, "input_changed");
        assert!(!unused.exists());
        let sentinel = out.join("occupied.rzactor");
        let fault = run_with(
            EDIT,
            &cli(&sentinel, &["--joint-z", "upperarm01.R=5"]),
            || {
                fs::write(&sentinel, b"competing save").unwrap();
                Ok(())
            },
        )
        .unwrap_err();
        assert_eq!(fault.code, "output_conflict");
        assert_eq!(fs::read(sentinel).unwrap(), b"competing save");
        println!("81 exact authored neutral keys and two guarded publication races passed");
    }
}
