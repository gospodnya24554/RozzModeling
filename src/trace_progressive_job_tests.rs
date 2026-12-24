use super::*;
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

const STUDIO: &str = include_str!("../examples/studio.scene.json");
const PAINTED_STUDIO: &str = include_str!("../tests/fixtures/progressive-opaque-studio.scene.json");
const PRIOR: &[u8] = b"previous complete image";
const CHANGED: &[u8] = b"changed by another actor at the real commit boundary";
static NEXT: AtomicU64 = AtomicU64::new(0);

struct Work(PathBuf);
impl Work {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "rozz-progressive-job-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        let result = Self(path);
        fs::write(result.0.join("studio.json"), STUDIO).unwrap();
        result
    }

    fn args(&self) -> Vec<String> {
        let mut v = ["--width", "23", "--height", "15", "--seed", "641"]
            .map(str::to_owned)
            .to_vec();
        for (flag, name) in [
            ("--scene", "studio.json"),
            ("--out", "final.png"),
            ("--preview-dir", "progress"),
        ] {
            v.extend([flag.to_owned(), self.0.join(name).display().to_string()]);
        }
        v
    }

    fn painted_args(&self) -> Vec<String> {
        fs::write(self.0.join("studio.json"), PAINTED_STUDIO).unwrap();
        let mut args = self.args();
        args.push("--opaque-base-color".into());
        args
    }

    fn assert_no_temporary(&self) {
        for dir in [self.0.clone(), self.0.join("progress")] {
            if let Ok(list) = fs::read_dir(dir) {
                assert!(list
                    .filter_map(std::result::Result::ok)
                    .all(|p| !p.file_name().to_string_lossy().starts_with(".rozz-")));
            }
        }
    }

    fn at_commit_confirm_encoded(&self) {
        let mut staged = Vec::new();
        for item in fs::read_dir(&self.0).unwrap() {
            let item = item.unwrap();
            if item.file_name().to_string_lossy().starts_with(".rozz-") {
                staged.push(fs::read(item.path()).unwrap());
            }
        }
        let [png] = staged.as_slice() else {
            panic!("not at real PNG commit barrier")
        };
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(&png[png.len() - 8..png.len() - 4], b"IEND");
    }
}
impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn cancellation_after_first_or_second_checkpoint_keeps_prior_finals() {
    for checkpoints in [1, 2] {
        let expected = &progressive::STAGES[..checkpoints];
        for had_final in [false, true] {
            let w = Work::new();
            let out = w.0.join("final.png");
            if had_final {
                fs::write(&out, PRIOR).unwrap();
            }
            let mut observed = Vec::new();
            let failure = run_with(&w.args(), |count| {
                observed.push(count);
                if observed.len() == checkpoints {
                    assert!(w.0.join(format!("progress/{count:04}.png")).is_file());
                    fs::write(w.0.join("progress/CANCEL"), "").unwrap();
                }
                Ok(())
            })
            .unwrap_err();
            assert_eq!(failure.code, "progressive_cancelled");
            assert_eq!(observed, expected);
            let mut published: Vec<_> = fs::read_dir(w.0.join("progress"))
                .unwrap()
                .map(|entry| entry.unwrap().file_name().into_string().unwrap())
                .collect();
            published.sort_unstable();
            let expected: Vec<_> = expected
                .iter()
                .map(|count| format!("{count:04}.png"))
                .chain(std::iter::once("CANCEL".into()))
                .collect();
            assert_eq!(published, expected);
            if had_final {
                assert_eq!(fs::read(out).unwrap(), PRIOR);
            } else {
                assert!(!out.exists());
            }
            w.assert_no_temporary();
        }
    }
}

#[test]
fn cancellation_after_completed_encoding_precedes_final_rename() {
    for had_final in [false, true] {
        let w = Work::new();
        let out = w.0.join("final.png");
        if had_final {
            fs::write(&out, PRIOR).unwrap();
        }
        let failure = run_with(&w.args(), |count| {
            if count == 32 {
                w.at_commit_confirm_encoded();
                fs::write(w.0.join("progress/CANCEL"), "").unwrap();
            }
            Ok(())
        })
        .unwrap_err();
        assert_eq!(failure.code, "progressive_cancelled");
        assert!(w.0.join("progress/0016.png").is_file());
        if had_final {
            assert_eq!(fs::read(out).unwrap(), PRIOR);
        } else {
            assert!(!out.exists());
        }
        w.assert_no_temporary();
    }
}

#[test]
fn different_final_at_commit_is_not_overwritten() {
    for had_final in [false, true] {
        let w = Work::new();
        let out = w.0.join("final.png");
        if had_final {
            fs::write(&out, PRIOR).unwrap();
        }
        let failure = run_with(&w.args(), |count| {
            if count == 32 {
                w.at_commit_confirm_encoded();
                fs::write(&out, CHANGED).unwrap();
            }
            Ok(())
        })
        .unwrap_err();
        assert_eq!(failure.code, "output_changed");
        assert_eq!(fs::read(out).unwrap(), CHANGED);
        w.assert_no_temporary();
    }
}

#[test]
fn atomic_destination_replacement_at_encoded_commit_is_not_overwritten() {
    let w = Work::new();
    let out = w.0.join("final.png");
    let other = w.0.join("concurrent.png");
    fs::write(&out, PRIOR).unwrap();
    fs::write(&other, CHANGED).unwrap();
    let failure = run_with(&w.painted_args(), |count| {
        if count == 32 {
            w.at_commit_confirm_encoded();
            assert_eq!(fs::read(&out).unwrap(), PRIOR);
            fs::rename(&other, &out).unwrap();
        }
        Ok(())
    })
    .unwrap_err();
    assert_eq!(failure.code, "output_changed");
    assert_eq!(fs::read(out).unwrap(), CHANGED);
    assert!(!other.exists());
    w.assert_no_temporary();
}

#[test]
fn preview_collision_fails_without_replacing_either_file() {
    let w = Work::new();
    let out = w.0.join("final.png");
    let threatened = w.0.join("progress/0008.png");
    fs::write(&out, PRIOR).unwrap();
    let failure = run_with(&w.args(), |count| {
        if count == 4 {
            fs::write(&threatened, CHANGED).unwrap();
        }
        Ok(())
    })
    .unwrap_err();
    assert_eq!(failure.code, "output_io");
    assert_eq!(fs::read(out).unwrap(), PRIOR);
    assert_eq!(fs::read(threatened).unwrap(), CHANGED);
    w.assert_no_temporary();
}

#[test]
fn mapped_scene_uses_canonical_checkpoints_and_still_refuses_oversized_frames() {
    use crate::{
        scene::Geometry,
        texture::{make_test_image, Binding},
    };
    use glam::{Vec2, Vec3};

    let w = Work::new();
    let mut scene = Scene::parse(STUDIO).unwrap();
    scene.images.push(make_test_image(1, 1, 3, &[120, 65, 25]));
    scene.objects[0].geometry = Geometry::Mesh {
        positions: vec![Vec3::ZERO, Vec3::X, Vec3::Y],
        indices: vec![0, 1, 2],
        normals: vec![Vec3::Z; 3],
        uv: vec![Vec2::ZERO, Vec2::X, Vec2::Y],
    };
    scene.objects[0].base_color_texture = Some(Binding {
        filter: crate::texture::BaseColorFilter::Nearest,
        image: 0,
        alpha_factor: 1.,
        alpha_cutoff: None,
    });
    assert!(scene.generate().unwrap().textured());
    let input = w.0.join("studio.json");
    let original = serde_json::to_vec(&scene).unwrap();
    fs::write(&input, &original).unwrap();
    let final_path = w.0.join("final.png");
    fs::write(&final_path, PRIOR).unwrap();
    let mut over_limit = w.args();
    over_limit[1] = "1025".into();
    let failure =
        run_with(&over_limit, |_| panic!("oversized frame reached rendering")).unwrap_err();
    assert_eq!(failure.code, "progressive_budget");
    assert!(!w.0.join("progress").exists());
    assert_eq!(fs::read(&final_path).unwrap(), PRIOR);

    let mut stages = Vec::new();
    let value = run_with(&w.args(), |spp| {
        stages.push(spp);
        assert_eq!(fs::read(&final_path).unwrap(), PRIOR);
        if spp < progressive::FINAL {
            let png = fs::read(w.0.join(format!("progress/{spp:04}.png"))).unwrap();
            assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(stages, progressive::STAGES);
    let report: serde_json::Value = serde_json::from_str(&value).unwrap();
    assert_eq!(report["profile"], "fixed32_system_pinhole");
    assert_eq!(report["traced_samples"], 23 * 15 * 32);
    assert!(fs::read(final_path)
        .unwrap()
        .starts_with(b"\x89PNG\r\n\x1a\n"));
    assert_eq!(fs::read(input).unwrap(), original);
    w.assert_no_temporary();
}

#[test]
fn geometry_profile_refuses_direct_and_wrapped_water_before_run_directory() {
    use crate::scene::{Geometry, Modifier};
    use glam::Vec3;

    for wrapped in [false, true] {
        let w = Work::new();
        let mut scene = Scene::parse(STUDIO).unwrap();
        let water = Geometry::Water {
            size: 4.,
            resolution: 4,
            amplitude: 0.08,
        };
        scene.objects[0].geometry = if wrapped {
            Geometry::Modified {
                source: Box::new(water),
                modifiers: vec![Modifier::Scale { factors: Vec3::ONE }],
            }
        } else {
            water
        };
        assert!(!scene.generate().unwrap().textured());
        fs::write(w.0.join("studio.json"), serde_json::to_vec(&scene).unwrap()).unwrap();
        let failure =
            run_with(&w.args(), |_| panic!("unsupported water reached rendering")).unwrap_err();
        assert_eq!(failure.code, "unsupported_progressive");
        assert!(!w.0.join("progress").exists() && !w.0.join("final.png").exists());
    }
}

#[test]
fn painted_cancel_and_concurrent_final_change_use_the_real_publish_barrier() {
    for (stage, replace, expected) in [
        (8, false, "progressive_cancelled"),
        (32, false, "progressive_cancelled"),
        (32, true, "output_changed"),
    ] {
        for had_final in [false, true] {
            let w = Work::new();
            let args = w.painted_args();
            let out = w.0.join("final.png");
            if had_final {
                fs::write(&out, PRIOR).unwrap();
            }
            let mut observed = Vec::new();
            let failure = run_with(&args, |spp| {
                observed.push(spp);
                if spp == stage {
                    if spp == 32 {
                        w.at_commit_confirm_encoded();
                    } else {
                        assert!(w.0.join("progress/0008.png").is_file());
                    }
                    if replace {
                        fs::write(&out, CHANGED).unwrap();
                    } else {
                        fs::write(w.0.join("progress/CANCEL"), "").unwrap();
                    }
                }
                Ok(())
            })
            .unwrap_err();
            assert_eq!(failure.code, expected);
            assert_eq!(
                observed,
                progressive::STAGES[..if stage == 8 { 2 } else { 4 }]
            );
            assert_eq!(w.0.join("progress/0016.png").exists(), stage == 32);
            if replace {
                assert_eq!(fs::read(out).unwrap(), CHANGED);
            } else if had_final {
                assert_eq!(fs::read(out).unwrap(), PRIOR);
            } else {
                assert!(!out.exists());
            }
            assert_eq!(
                fs::read_to_string(w.0.join("studio.json")).unwrap(),
                PAINTED_STUDIO
            );
            w.assert_no_temporary();
        }
    }
}

#[cfg(all(
    feature = "desktop",
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
#[test]
fn native_painted_job_inflates_its_shared_rgba_once_across_all_four_stages() {
    let w = Work::new();
    let args = w.painted_args();
    // At 23x15 even the full 32-SPP pass has <=16,384 paths, so the existing
    // diagnostic's thread-local observation covers all sampling as well.
    let (result, visits) = crate::texture::measured_generic_inflate(|| run(&args));
    let receipt: serde_json::Value = serde_json::from_str(&result.unwrap()).unwrap();
    assert_eq!(visits, [1, 1, 1]);
    assert_eq!(receipt["profile"], "fixed32_opaque_base_color_pinhole");
    assert_eq!(receipt["traced_samples"], 23 * 15 * 32);
    assert!(receipt["tracer_bytes"].as_u64().unwrap() > 0);
    assert!(w.0.join("final.png").is_file());
    w.assert_no_temporary();
}
