use super::*;
use std::{
    fs,
    os::unix::fs::symlink,
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT: AtomicU64 = AtomicU64::new(0);
const HELD: &[u8] = b"original final";
const LATER: &[u8] = b"new unrelated final at the commit boundary";

fn crc(data: &[u8]) -> u32 {
    !data.iter().fold(u32::MAX, |crc, b| {
        (0..8).fold(crc ^ u32::from(*b), |s, _| {
            (s >> 1) ^ if s & 1 != 0 { 0xedb88320 } else { 0 }
        })
    })
}

fn archive() -> Vec<u8> {
    let mut payload = Vec::new();
    for points in [[-1.0_f32, 0., -1.], [-1., 0., 1.], [1., 0., -1.]] {
        for v in points.into_iter().chain([0., 1., 0.]) {
            payload.extend(v.to_le_bytes());
        }
    }
    for i in [0_u32, 1, 2] {
        payload.extend(i.to_le_bytes());
    }
    let mut dir = Vec::new();
    for v in [0_u32, 3, 1, crc(&payload)] {
        dir.extend(v.to_le_bytes());
    }
    dir.extend(128_u64.to_le_bytes());
    dir.extend((payload.len() as u32).to_le_bytes());
    dir.extend(0_u32.to_le_bytes());
    for v in [0.1_f32, 0.5, 0.65, 0.7, 0.] {
        dir.extend(v.to_le_bytes());
    }
    dir.extend([0; 12]);
    let mut h = b"RZIMT1\0\0".to_vec();
    for v in [64_u32, 0, 1, 64] {
        h.extend(v.to_le_bytes());
    }
    h.extend(64_u64.to_le_bytes());
    h.extend((128 + payload.len() as u64).to_le_bytes());
    h.extend(crc(&dir).to_le_bytes());
    h.extend([0; 16]);
    let header_crc = crc(&h);
    h.extend(header_crc.to_le_bytes());
    h.extend(dir);
    h.extend(payload);
    h
}

struct Work(PathBuf);

impl Work {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "rozz-indexed-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        let work = Self(p);
        fs::write(work.0.join("atlas.rzim"), archive()).unwrap();
        fs::write(
            work.0.join("route.json"),
            r#"{
            "version":1,
            "light":{"direction":[0.2,0.8,0.3],"color":[1,1,1],"intensity":2},
            "visits":[{"camera":{"eye":[2,2,3],"target":[0,0,0],"fov_y_deg":45},"tiles":[0]}]
        }"#,
        )
        .unwrap();
        work
    }

    fn args(&self, atlas: &str, route: &str, out: &str) -> Vec<String> {
        [
            "--atlas",
            atlas,
            "--route",
            route,
            "--out",
            out,
            "--cancel-file",
            "CANCEL",
        ]
        .into_iter()
        .enumerate()
        .map(|(i, s)| {
            if i % 2 == 0 {
                s.to_owned()
            } else {
                self.0.join(s).display().to_string()
            }
        })
        .collect()
    }

    fn final_path(&self) -> PathBuf {
        self.0.join("final.png")
    }

    fn at_commit_confirm_png(&self) {
        let staged = fs::read_dir(&self.0)
            .unwrap()
            .map(|p| p.unwrap())
            .filter(|p| p.file_name().to_string_lossy().starts_with(".rozz-"))
            .map(|p| fs::read(p.path()).unwrap())
            .collect::<Vec<_>>();
        let [png] = staged.as_slice() else {
            panic!("missing encoded commit candidate")
        };
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(&png[png.len() - 8..png.len() - 4], b"IEND");
    }

    fn no_temp(&self) {
        assert!(fs::read_dir(&self.0).unwrap().all(|p| !p
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".rozz-")));
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn late_cancel_after_encoded_png_prevents_existing_or_missing_final() {
    for prior in [true, false] {
        let w = Work::new();
        let out = w.final_path();
        if prior {
            fs::write(&out, HELD).unwrap();
        }
        let fail = run_with(&w.args("atlas.rzim", "route.json", "final.png"), || {
            w.at_commit_confirm_png();
            fs::write(w.0.join("CANCEL"), "").unwrap();
            Ok(())
        })
        .unwrap_err();
        assert_eq!(fail.code, "indexed_cancelled");
        if prior {
            assert_eq!(fs::read(out).unwrap(), HELD);
        } else {
            assert!(!out.exists());
        }
        w.no_temp();
    }
}

#[test]
fn changed_descriptor_or_route_after_render_prevents_replacing_final() {
    for replace_atlas in [true, false] {
        let w = Work::new();
        let out = w.final_path();
        fs::write(&out, HELD).unwrap();
        let fail = run_with(&w.args("atlas.rzim", "route.json", "final.png"), || {
            w.at_commit_confirm_png();
            if replace_atlas {
                fs::write(w.0.join("replacement.rzim"), archive()).unwrap();
                fs::rename(w.0.join("replacement.rzim"), w.0.join("atlas.rzim")).unwrap();
            } else {
                fs::OpenOptions::new()
                    .write(true)
                    .open(w.0.join("route.json"))
                    .unwrap()
                    .set_len(0)
                    .unwrap();
            }
            Ok(())
        })
        .unwrap_err();
        assert_eq!(fail.code, "indexed_changed");
        assert_eq!(fs::read(out).unwrap(), HELD);
        w.no_temp();
    }
}

#[test]
fn late_changed_destination_is_not_overwritten() {
    for prior in [true, false] {
        let w = Work::new();
        let out = w.final_path();
        if prior {
            fs::write(&out, HELD).unwrap();
        }
        let fail = run_with(&w.args("atlas.rzim", "route.json", "final.png"), || {
            w.at_commit_confirm_png();
            fs::write(&out, LATER).unwrap();
            Ok(())
        })
        .unwrap_err();
        assert_eq!(fail.code, "output_changed");
        assert_eq!(fs::read(out).unwrap(), LATER);
        w.no_temp();
    }
}

#[test]
fn rejects_linked_inputs_and_output_aliases_before_commit() {
    let w = Work::new();
    symlink(w.0.join("atlas.rzim"), w.0.join("link.rzim")).unwrap();
    let no_commit = || panic!("invalid path reached the writer");
    let fail = run_with(&w.args("link.rzim", "route.json", "final.png"), no_commit).unwrap_err();
    assert_eq!(fail.code, "indexed_source");
    symlink(w.0.join("route.json"), w.0.join("link.json")).unwrap();
    let fail = run_with(&w.args("atlas.rzim", "link.json", "final.png"), no_commit).unwrap_err();
    assert_eq!(fail.code, "indexed_source");
    for input in ["atlas.rzim", "route.json"] {
        let out = w.0.join("alias.png");
        fs::hard_link(w.0.join(input), &out).unwrap();
        let prior = fs::read(&out).unwrap();
        let fail =
            run_with(&w.args("atlas.rzim", "route.json", "alias.png"), no_commit).unwrap_err();
        assert_eq!(fail.code, "output_conflict");
        assert_eq!(fs::read(&out).unwrap(), prior);
        fs::remove_file(out).unwrap();
    }
    assert!(!w.final_path().exists());
    w.no_temp();
}

#[test]
fn a_duplicate_tile_in_the_route_fails_before_publication() {
    let w = Work::new();
    let p = w.0.join("route.json");
    let mut v: serde_json::Value = serde_json::from_slice(&fs::read(&p).unwrap()).unwrap();
    v["visits"][0]["tiles"] = serde_json::json!([0, 0]);
    fs::write(&p, serde_json::to_vec(&v).unwrap()).unwrap();
    fs::write(w.final_path(), HELD).unwrap();
    let err = run_with(&w.args("atlas.rzim", "route.json", "final.png"), || {
        panic!("invalid route reached writer")
    })
    .unwrap_err();
    assert_eq!(err.code, "indexed_route");
    assert_eq!(fs::read(w.final_path()).unwrap(), HELD);
}

fn multiple_archive() -> Vec<u8> {
    let one = archive();
    let tile = &one[128..];
    let mut dir = Vec::new();
    for i in 0..3 {
        let mut entry = one[64..128].to_vec();
        entry[..4].copy_from_slice(&(i as u32).to_le_bytes());
        entry[16..24].copy_from_slice(&((256 + i * tile.len()) as u64).to_le_bytes());
        dir.extend(entry);
    }
    let mut h = one[..64].to_vec();
    h[16..20].copy_from_slice(&3_u32.to_le_bytes());
    h[32..40].copy_from_slice(&((256 + 3 * tile.len()) as u64).to_le_bytes());
    h[40..44].copy_from_slice(&crc(&dir).to_le_bytes());
    let checksum = crc(&h[..60]);
    h[60..64].copy_from_slice(&checksum.to_le_bytes());
    h.extend(dir);
    for _ in 0..3 {
        h.extend(tile);
    }
    h
}

fn with_prefetch(w: &Work) -> Vec<String> {
    let p = w.0.join("route.json");
    let mut v: serde_json::Value = serde_json::from_slice(&fs::read(&p).unwrap()).unwrap();
    let first = v["visits"][0].clone();
    let mut second = first.clone();
    let mut third = first.clone();
    second["tiles"] = serde_json::json!([1]);
    third["tiles"] = serde_json::json!([2]);
    v["visits"] = serde_json::json!([first, second, third]);
    fs::write(&p, serde_json::to_vec(&v).unwrap()).unwrap();
    fs::write(w.0.join("atlas.rzim"), multiple_archive()).unwrap();
    let mut args = w.args("atlas.rzim", "route.json", "final.png");
    args.push("--prefetch".into());
    args
}

#[test]
fn the_new_mode_never_publishes_after_a_dispatched_source_replacement() {
    let w = Work::new();
    let args = with_prefetch(&w);
    let out = w.final_path();
    fs::write(&out, HELD).unwrap();
    let mut injected = false;
    let failure = run_with_hooks(
        &args,
        || panic!("changed source must not reach publication"),
        |i| {
            assert_eq!(i, 0);
            assert!(!injected);
            injected = true;
            fs::write(w.0.join("replacement.rzim"), multiple_archive()).unwrap();
            fs::rename(w.0.join("replacement.rzim"), w.0.join("atlas.rzim")).unwrap();
        },
    )
    .unwrap_err();
    assert!(injected);
    assert_eq!(failure.code, "indexed_changed");
    assert_eq!(fs::read(out).unwrap(), HELD);
    w.no_temp();
}

#[test]
fn cancellation_with_a_pending_read_joins_and_never_reaches_publication() {
    for prior in [true, false] {
        let w = Work::new();
        let args = with_prefetch(&w);
        let out = w.final_path();
        if prior {
            fs::write(&out, HELD).unwrap();
        }
        let mut injected = false;
        let failure = run_with_hooks(
            &args,
            || panic!("cancelled route must not reach publication"),
            |i| {
                assert_eq!(i, 0);
                assert!(!injected);
                injected = true;
                fs::write(w.0.join("CANCEL"), "").unwrap();
            },
        )
        .unwrap_err();
        assert!(injected);
        assert_eq!(failure.code, "indexed_cancelled");
        if prior {
            assert_eq!(fs::read(out).unwrap(), HELD);
        } else {
            assert!(!out.exists());
        }
        w.no_temp();
    }
}

#[test]
fn prefetched_late_cancel_after_complete_png_preserves_existing_and_absent_finals() {
    for prior in [true, false] {
        let w = Work::new();
        let args = with_prefetch(&w);
        let out = w.final_path();
        if prior {
            fs::write(&out, HELD).unwrap();
        }
        let mut dispatched = Vec::new();
        let failure = run_with_hooks(
            &args,
            || {
                w.at_commit_confirm_png();
                fs::write(w.0.join("CANCEL"), "").unwrap();
                Ok(())
            },
            |i| dispatched.push(i),
        )
        .unwrap_err();
        assert_eq!(dispatched, [0, 1]);
        assert_eq!(failure.code, "indexed_cancelled");
        if prior {
            assert_eq!(fs::read(out).unwrap(), HELD);
        } else {
            assert!(!out.exists());
        }
        w.no_temp();
    }
}

#[cfg(feature = "desktop")]
#[test]
fn packed_payloads_read_back_into_exact_native_cpu_rgb_and_depth() {
    let work = Work::new();
    let reference = include_str!("../tests/fixtures/indexed-pack-native.scene.json");
    let input = work.0.join("native.json");
    let output = work.0.join("packed.rzim");
    fs::write(&input, reference).unwrap();
    let args = [
        "--scene",
        input.to_str().unwrap(),
        "--out",
        output.to_str().unwrap(),
    ]
    .map(str::to_owned);
    crate::indexed_tiles::pack(&args).unwrap();
    let original = Scene::parse(reference).unwrap();
    let mut wire = Source::open(&output).unwrap();
    let catalog = Catalog::read(&mut wire).unwrap();
    assert_eq!(catalog.entries.len(), 2);
    let mut restored = original.clone();
    restored.objects.clear();
    for (id, tile) in catalog.entries.iter().enumerate() {
        let mut bytes = vec![0; tile.bytes];
        tile.read_validated(&mut wire, &mut bytes).unwrap();
        restored.objects.push(tile.object(id, &bytes).unwrap());
    }
    let old = original.generate().unwrap();
    let new = restored.generate().unwrap();
    assert_eq!(old.meshes, new.meshes);
    let bits = |v: &crate::scene::Vertex| {
        (
            v.position.to_array().map(f32::to_bits),
            v.normal.to_array().map(f32::to_bits),
        )
    };
    for (x, y) in old.meshes.iter().zip(&new.meshes) {
        assert!(x.vertices.iter().map(bits).eq(y.vertices.iter().map(bits)));
        assert_eq!(x.indices, y.indices);
    }
    let (mut native, mut indexed) = (Renderer::new(), Renderer::new());
    native.enable_replay_phases();
    indexed.enable_replay_phases();
    let other = Camera {
        eye: glam::Vec3::new(-1.75, 1.5, 4.0),
        ..old.camera
    };
    let mut previous = None;
    for camera in [old.camera, other] {
        let a = native.render(&old, &camera, WIDTH, HEIGHT).unwrap();
        let b = indexed.render(&new, &camera, WIDTH, HEIGHT).unwrap();
        assert_eq!(a, b);
        assert!(a.iter().any(|&pixel| pixel != a[0]));
        let crc = rgba_crc32(a);
        assert_ne!(previous, Some(crc));
        previous = Some(crc);
        let (_, a_depth) = native.replay_frame();
        let (_, b_depth) = indexed.replay_frame();
        assert_eq!(a_depth.len(), (WIDTH * HEIGHT) as usize);
        assert!(a_depth.iter().any(|&z| z.is_finite() && z > 0.0));
        assert!(a_depth
            .iter()
            .map(|z| z.to_bits())
            .eq(b_depth.iter().map(|z| z.to_bits())));
    }
}

#[test]
fn replaced_indexed_context_cannot_publish_encoded_finite_candidate() {
    for prior in [true, false] {
        let w = Work::new();
        let out = w.final_path();
        if prior {
            fs::write(&out, HELD).unwrap();
        }
        let context = w.0.join("authored context.scene.json");
        let replacement = w.0.join("competing context.scene.json");
        let json = br#"{
          "version":1,"camera":{"eye":[3,2,2],"target":[0,0,0],"fov_y_deg":40},
          "light":{"direction":[0.9,0.2,0.1],"color":[0.4,0.8,1],"intensity":0.1},
          "objects":[{"id":"small-block","position":[-0.2,0.32,-0.36],
          "geometry":{"kind":"box","size":[0.75,0.8,0.6]},
          "material":{"base_color":[0.6,0.1,0.2],"roughness":0.4,"metallic":0.2}}]
        }"#;
        fs::write(&context, json).unwrap();
        let mut args = w.args("atlas.rzim", "route.json", "final.png");
        args.extend([
            "--context".to_owned(),
            context.to_string_lossy().into_owned(),
        ]);
        let fail = run_with(&args, || {
            w.at_commit_confirm_png();
            fs::write(&replacement, json).unwrap();
            fs::rename(&replacement, &context).unwrap();
            Ok(())
        })
        .unwrap_err();
        assert_eq!(fail.code, "indexed_changed");
        assert_eq!(fail.path, context.to_string_lossy());
        if prior {
            assert_eq!(fs::read(out).unwrap(), HELD);
        } else {
            assert!(!out.exists());
        }
        w.no_temp();
    }
}
