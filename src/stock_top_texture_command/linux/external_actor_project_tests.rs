use super::*;
use base64::{engine::general_purpose::STANDARD, Engine};
use std::{
    fs,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

struct Room(PathBuf);
impl Room {
    fn new() -> Self {
        let n = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("rozz-actor-project-{}-{n}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}
impl Drop for Room {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// Retitle the two synthetic dyadic clips while preserving every BIN row and
// JSON chunk length. This fixture is not the separately tested Bo character.
fn pair() -> Vec<u8> {
    let mut b = STANDARD
        .decode(include_str!("../../../tests/fixtures/external-rig-r123-split.glb.b64").trim())
        .unwrap();
    for (before, after) in [
        (r#""Mantle turn""#, r#""Walk""#),
        (r#""Shoulder shift""#, r#""Run""#),
    ] {
        let i = b
            .windows(before.len())
            .position(|v| v == before.as_bytes())
            .unwrap();
        b[i..i + before.len()].fill(b' ');
        b[i..i + after.len()].copy_from_slice(after.as_bytes());
    }
    b
}

fn args(input: &Path, flag: &str, xyz: Option<&str>, dest: &Path) -> Vec<String> {
    let mut a = vec![
        flag.to_owned(),
        input.to_str().unwrap().to_owned(),
        "--out".into(),
        dest.to_str().unwrap().to_owned(),
    ];
    if let Some(xyz) = xyz {
        a.extend(["--translate".to_owned(), xyz.to_owned()]);
    }
    a
}

#[test]
fn actor_project_commits_absolute_edits_and_reopens_without_asset() {
    let room = Room::new();
    let source = room.path("source.glb");
    let first = room.path("first.rzactor");
    let second = room.path("second.rzactor");
    let decoded = room.path("export.glb");
    let b = pair();
    fs::write(&source, &b).unwrap();
    let place = "place-external-actor";
    run_with(
        place,
        &args(&source, "--asset", Some("0.5,-0,1.25"), &first),
        || Ok(()),
    )
    .unwrap();
    fs::remove_file(&source).unwrap();
    let saved = fs::read(&first).unwrap();
    assert_eq!(&saved[..8], b"RZACTR1\0");
    assert_eq!(&saved[8..12], &(b.len() as u32).to_le_bytes());
    assert_eq!(&saved[12..24], &[0, 0, 0, 63, 0, 0, 0, 0, 0, 0, 160, 63]);
    assert_eq!(&saved[24..], b.as_slice());
    run_with(
        place,
        &args(&first, FLAG, Some("-0.25,0,0.125"), &second),
        || Ok(()),
    )
    .unwrap();
    assert_eq!(fs::read(&first).unwrap(), saved);
    let revised = fs::read(&second).unwrap();
    assert_eq!(&revised[..12], &saved[..12]);
    assert_eq!(&revised[12..24], &[0, 0, 128, 190, 0, 0, 0, 0, 0, 0, 0, 62]);
    assert_eq!(&revised[24..], b.as_slice());
    run_with(
        "extract-external-actor",
        &args(&second, FLAG, None, &decoded),
        || Ok(()),
    )
    .unwrap();
    assert_eq!(fs::read(&decoded).unwrap(), b);
}

#[test]
fn actor_project_aborts_same_byte_source_swap_and_late_noclobber() {
    let room = Room::new();
    let src = room.path("selected.glb");
    let other = room.path("identical.glb");
    let out = room.path("out.rzactor");
    let b = pair();
    fs::write(&src, &b).unwrap();
    fs::write(&other, &b).unwrap();
    let a = args(&src, "--asset", Some("0,0,0"), &out);
    let e = run_with("place-external-actor", &a, || {
        fs::rename(&other, &src).unwrap();
        Ok(())
    })
    .unwrap_err();
    assert_eq!((e.code, e.path.as_str()), ("input_changed", "--asset"));
    assert!(!out.exists());
    let e = run_with("place-external-actor", &a, || {
        fs::write(&out, b"competing").unwrap();
        Ok(())
    })
    .unwrap_err();
    assert_eq!((e.code, e.path.as_str()), ("output_conflict", "--out"));
    assert_eq!(fs::read(&out).unwrap(), b"competing");
    assert_eq!(fs::read_dir(&room.0).unwrap().count(), 2);
}

#[test]
fn actor_project_refuses_nonrepresentable_world_edits_and_bad_envelopes() {
    let room = Room::new();
    let src = room.path("source.glb");
    let out = room.path("new.rzactor");
    fs::write(&src, pair()).unwrap();
    for text in [
        "32.0000001,0,0",
        "-32.0001,0,0",
        "nan,0,0",
        "0,0,inf",
        "1e-50,0,0",
        "1e-9999,0,0",
        "0,0",
        "0,0,0,0",
    ] {
        let e = run_with(
            "place-external-actor",
            &args(&src, "--asset", Some(text), &out),
            || Ok(()),
        )
        .unwrap_err();
        assert_eq!(e.code, "actor_translation", "{text}");
        assert!(!out.exists());
    }
    let e = run_with(
        "place-external-actor",
        &args(&src, "--asset", Some("1e-42,0,0"), &out),
        || Ok(()),
    )
    .unwrap_err();
    assert_eq!(e.code, "actor_placement_precision");
    assert!(!out.exists());
    // Independently authored malformed header: embedded length is zero, not 4.
    let bad = room.path("bad.rzactor");
    let mut bytes = Vec::from(&b"RZACTR1\0"[..]);
    bytes.extend([0; 16]);
    bytes.extend(b"glTF");
    fs::write(&bad, bytes).unwrap();
    let decoded = room.path("unpublished.glb");
    let e = run_with(
        "extract-external-actor",
        &args(&bad, FLAG, None, &decoded),
        || Ok(()),
    )
    .unwrap_err();
    assert_eq!(e.code, "invalid_actor_project");
    assert!(!decoded.exists());
}

#[cfg(feature = "desktop")]
mod frames {
    use super::super::super::{
        playback::first_view,
        profile::playback_cache::{ApngPoseSequence, PreparedClip},
    };
    use super::*;
    use crate::{
        render::Renderer,
        scene::{Generated, Scene},
    };

    fn image(r: &mut Renderer, w: &Generated) -> (Vec<u32>, Vec<u32>) {
        r.enable_replay_phases();
        let rows = r.render(w, &w.camera, 153, 119).unwrap().to_vec();
        let depth = r.replay_frame().1.iter().map(|d| d.to_bits()).collect();
        (rows, depth)
    }

    /// The expected world comes from unplaced source poses, not the placed
    /// sequence. Add the exactly representable shift in f64 and narrow once.
    fn compare(b: &[u8], name: &str, times: &[f64], known_static: bool) -> usize {
        let (raw, _) = PreparedClip::from_glb(b, name).unwrap();
        let container = [
            b"RZACTR1\0".as_slice(),
            &(b.len() as u32).to_le_bytes(),
            &[0, 0, 192, 62, 0, 0, 0, 0, 0, 0, 0, 190],
            b,
        ]
        .concat();
        let parsed = split(&container).unwrap();
        let (asset, offset) = (parsed.asset, parsed.translation);
        let (wrapped, _) = PreparedClip::from_glb(asset, name).unwrap();
        let mut sequence = ApngPoseSequence::new(&wrapped, times, |p| first_view(&wrapped, p))
            .unwrap()
            .placed(offset)
            .unwrap();
        let mut scratch = raw.scratch();
        let source_view = first_view(&raw, &raw.pose(raw.extent().0, &mut scratch).unwrap());
        assert_eq!(source_view, sequence.view());
        let mut actual = Renderer::new();
        let mut control = Renderer::new();
        let mut rows = 0;
        for &t in times {
            let pose = raw.pose(t, &mut scratch).unwrap();
            let (world, interval) = sequence.next_frame([0; 2]).unwrap().unwrap();
            assert_eq!(interval, pose.interval);
            let mut independent = Generated {
                meshes: pose.meshes,
                camera: source_view.0,
                light: source_view.1,
            };
            // For two carefully chosen small dyadic fixture poses the expected
            // source geometry is instead a hand-derived, native static scene.
            if known_static && name == "Walk" && (t == 0.75 || t == 1.) {
                let text = if t == 0.75 {
                    include_str!("../../../tests/fixtures/external-rig-r123-key.scene.json")
                } else {
                    include_str!("../../../tests/fixtures/external-rig-r123-interior.scene.json")
                };
                independent.meshes = Scene::parse(text).unwrap().generate().unwrap().meshes;
            }
            for mesh in &mut independent.meshes {
                for v in &mut mesh.vertices {
                    v.position.x = (f64::from(v.position.x) + 0.375) as f32;
                    v.position.z = (f64::from(v.position.z) - 0.125) as f32;
                }
            }
            assert_eq!(world.meshes.len(), independent.meshes.len());
            for (p, q) in world.meshes.iter().zip(&independent.meshes) {
                assert_eq!(p, q);
                for (p, q) in p.vertices.iter().zip(&q.vertices) {
                    assert_eq!(
                        p.position.to_array().map(f32::to_bits),
                        q.position.to_array().map(f32::to_bits)
                    );
                    assert_eq!(
                        p.normal.to_array().map(f32::to_bits),
                        q.normal.to_array().map(f32::to_bits)
                    );
                }
                rows += p.vertices.len();
            }
            let (rgb, z) = image(&mut actual, world);
            assert!(z
                .iter()
                .any(|bits| f32::from_bits(*bits).is_finite() && f32::from_bits(*bits) > 0.));
            assert_eq!((rgb, z), image(&mut control, &independent));
        }
        assert!(sequence.next_frame([0; 2]).unwrap().is_none());
        rows
    }

    #[test]
    fn actor_project_matches_hand_placed_fixture_pni_material_color_and_raw_depth() {
        let b = pair();
        assert_eq!(compare(&b, "Walk", &[0.25, 0.75, 1., 1.25], true), 4 * 18);
        assert_eq!(compare(&b, "Run", &[0.125, 0.25, 0.5, 0.625], true), 4 * 18);
    }

    #[test]
    #[ignore = "requires original sealed Bo asset, not bundled in source"]
    fn laboratory_actor_project_bo_placement_geometry_and_f32_depth() {
        let b = fs::read(std::env::var_os("ROZZ_ACTOR_GLB").expect("Bo GLB")).unwrap();
        for name in ["Walk", "Run"] {
            let (clip, _) = PreparedClip::from_glb(&b, name).unwrap();
            let times = [
                clip.extent().0,
                clip.time(7),
                (clip.time(7) + clip.time(8)) * 0.5,
                clip.extent().1,
            ];
            let rows = compare(&b, name, &times, false);
            assert_eq!(rows, 4 * 25_381);
            println!(
                "{name}: {} poses, {rows} positions and normals, RGB and raw f32 depth identical",
                times.len()
            );
        }
    }
}

#[cfg(feature = "desktop")]
#[path = "external_actor_pose_frozen_tests.rs"]
mod frozen_r129;

#[cfg(feature = "desktop")]
#[path = "external_actor_arm_r130_frozen_tests.rs"]
mod frozen_r130_arm;
