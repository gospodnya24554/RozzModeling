use super::*;
use crate::scene::{Geometry, Mesh, Scene, Vertex};
use base64::{engine::general_purpose::STANDARD, Engine};
use std::{
    fs,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

const CLIP: &str = "Mantle turn";
const TWO_ROOTS: &str = include_str!("../../../tests/fixtures/external-rig-r123-split.glb.b64");

struct Room(PathBuf);
impl Room {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "rozz-authored-view-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn asset(&self) -> PathBuf {
        let path = self.0.join("original rig.glb");
        fs::write(&path, STANDARD.decode(TWO_ROOTS.trim()).unwrap()).unwrap();
        path
    }
}
impl Drop for Room {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn ms(n: u64) -> Duration {
    Duration::from_millis(n)
}

fn commit(view: &mut Viewer<'_>, now: Duration) -> Ticket {
    view.stage(now);
    let ticket = view.staged().expect("frame due");
    assert!(view.present(ticket, |pixels| {
        assert_eq!(pixels.len(), PIXELS);
        Ok(Submission::Accepted)
    }));
    assert_eq!(view.displayed, Some(ticket));
    ticket
}

fn cli(asset: &Path, clip: &str) -> [String; 4] {
    [RIG_VIEW_ASSET_FLAG, asset.to_str().unwrap(), "--clip", clip].map(str::to_owned)
}

#[test]
fn authored_clip_viewer_orders_real_nonzero_keys_pause_terminal_and_restart() {
    let room = Room::new();
    let p = room.asset();
    let args = cli(&p, CLIP);
    with_view(Args::parse(&args).unwrap(), |view, bytes| {
        let first = commit(view, ms(0));
        assert_eq!((first.time, first.interval), (0.25, [0, 0]));
        assert_eq!(view.status(), "Paused");
        assert!(bytes > 0);
        view.stage(ms(3000));
        assert!(view.staged().is_none());
        assert_eq!(view.rendered, 1);
        assert!(view.deadline(ms(3000)).is_none());

        // Choose a true intermediate frame and then supersede that
        // particular rendered candidate with a seek to the real next key.
        view.event(Input::Toggle, ms(3000));
        view.stage(ms(3250));
        let old = view.staged().unwrap();
        assert_eq!((old.time, old.interval), (0.5, [0, 1]));
        view.event(Input::Next, ms(3250));
        view.stage(ms(3250));
        assert!(!view.present(old, |_| panic!("obsolete playback target")));
        let key = commit(view, ms(3250));
        assert_eq!((key.time, key.interval), (0.75, [1, 1]));
        assert_eq!(view.status(), "Paused");
        let key_image = view.front.clone();
        let same_report = view.present(key, |_| panic!("a promoted ticket is consumed once"));
        assert!(!same_report);
        view.event(Input::Toggle, ms(4000));
        let next = commit(view, ms(4250));
        assert_eq!((next.time, next.interval), (1.0, [1, 2]));
        assert_ne!(view.front, key_image);
        view.event(Input::Toggle, ms(4280));
        view.stage(ms(9000));
        assert_eq!(view.displayed, Some(next));
        assert!(view.staged().is_none());
        view.event(Input::Previous, ms(9000));
        assert_eq!(commit(view, ms(9000)).time, 0.75);
        assert_eq!(view.front, key_image);

        view.event(Input::Toggle, ms(10_000));
        // Exact terminal is a one-shot, including elapsed overshoot.
        let end = commit(view, ms(12_000));
        assert_eq!((end.time, end.interval), (1.25, [2, 2]));
        assert_eq!(view.status(), "Finished");
        view.stage(ms(40_000));
        assert!(view.staged().is_none());
        assert!(view.deadline(ms(40_000)).is_none());
        view.event(Input::Toggle, ms(40_000));
        // A slow first submission after explicit restart still shows key zero.
        let restart = commit(view, ms(40_125));
        assert_eq!(restart.time, first.time);
        assert_eq!(view.status(), "Playing");
        view.stage(ms(40_250));
        let in_flight = view.staged().unwrap();
        view.event(Input::Blurred, ms(40_250));
        assert!(!view.present(in_flight, |_| panic!("focus-loss cancels timed submission")));
        assert_eq!(view.status(), "Paused");
        view.event(Input::Last, ms(40_300));
        assert_eq!(commit(view, ms(40_300)).time, 1.25);
        assert_eq!(view.status(), "Finished");
        Ok(())
    })
    .unwrap();
}

#[test]
fn authored_clip_viewer_pins_source_and_keeps_last_frame_on_failures_or_close() {
    let room = Room::new();
    let p = room.asset();
    let bytes = fs::read(&p).unwrap();
    let args = cli(&p, CLIP);
    let sentinel = room.0.join("existing file");
    fs::write(&sentinel, b"unchanged").unwrap();
    with_view(Args::parse(&args).unwrap(), |view, _| {
        let first = commit(view, ms(0));
        let rgb = view.front.clone();
        view.event(Input::Next, ms(1));
        view.stage(ms(1));
        let staged = view.staged().unwrap();
        let alternate = room.0.join("same bytes different inode.glb");
        fs::write(&alternate, &bytes).unwrap();
        fs::rename(alternate, &p).unwrap();
        assert!(!view.present(staged, |_| panic!("changed source must not submit")));
        assert_eq!(view.displayed, Some(first));
        assert_eq!(view.front, rgb);
        let why = view.stopped.as_ref().unwrap();
        assert_eq!(
            (why.code, why.path.as_str()),
            ("input_changed", RIG_VIEW_ASSET_FLAG)
        );
        view.event(Input::Toggle, ms(2));
        view.stage(ms(1024));
        assert!(view.staged().is_none());
        assert_eq!(view.presented, 1);
        Ok(())
    })
    .unwrap();
    with_view(Args::parse(&args).unwrap(), |view, _| {
        let first = commit(view, ms(0));
        let rgb = view.front.clone();
        view.event(Input::Next, ms(1));
        view.stage(ms(1));
        assert!(!view.present(view.staged().unwrap(), |_| Err(error(
            "desktop",
            "window",
            "failed simulated submission"
        ))));
        assert_eq!(view.displayed, Some(first));
        assert_eq!(view.front, rgb);
        view.event(Input::Close, ms(2));
        assert!(view.staged().is_none());
        Ok(())
    })
    .unwrap();
    with_view(Args::parse(&args).unwrap(), |view, _| {
        let first = commit(view, ms(0));
        view.event(Input::Next, ms(1));
        view.stage(ms(1));
        let pending = view.staged().unwrap();
        view.event(Input::Close, ms(2));
        assert!(!view.present(pending, |_| panic!("closed source window cannot submit")));
        assert_eq!(view.displayed, Some(first));
        assert_eq!(view.presented, 1);
        Ok(())
    })
    .unwrap();
    assert_eq!(fs::read(&p).unwrap(), bytes);
    assert_eq!(fs::read(&sentinel).unwrap(), b"unchanged");
    assert_eq!(fs::read_dir(&room.0).unwrap().count(), 2);
    for other in ["--scene", "--indexed-atlas", "--smoke-frames", "--out"] {
        let mut mixed = args.to_vec();
        mixed.extend([other.to_owned(), "ignored".into()]);
        assert!(Args::parse(&mixed).is_err());
    }
}

// Read independently calculated authored poses, not the native Scene
// generation path: the sealed viewer intentionally supports a valid Rina
// authored draw even when the unused editable smooth-normal sum cancels.
fn oracle(path: &Path) -> Generated {
    let flat: Scene = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    let meshes = flat
        .objects
        .into_iter()
        .map(|o| {
            let (p, n, indices, rgb) = match o.geometry {
                Geometry::MeshCompact {
                    positions,
                    normals,
                    indices,
                    uv,
                } => {
                    assert!(uv.is_empty());
                    (positions, normals, indices, None)
                }
                Geometry::MeshCompactRgb {
                    positions,
                    normals,
                    indices,
                    rgb,
                } => (positions, normals, indices, Some(rgb)),
                _ => panic!("expected independent P/N/I arrays"),
            };
            Mesh {
                vertices: p
                    .into_iter()
                    .zip(n)
                    .map(|(position, normal)| Vertex {
                        position: o.position + position,
                        normal,
                    })
                    .collect(),
                indices,
                material: o.material,
                double_sided: o.double_sided,
                vertex_rgb: rgb,
                paint: None,
                metallic_roughness: None,
                normal_paint: None,
                uv: Vec::new(),
            }
        })
        .collect();
    Generated {
        meshes,
        camera: flat.camera,
        light: flat.light,
    }
}

fn equal_pni(a: &Generated, b: &Generated) -> [usize; 2] {
    let mut diff = [0; 2];
    let bits = |m: &Mesh| {
        let [r, g, b] = m.material.base_color.to_array();
        [r, g, b, m.material.roughness, m.material.metallic].map(f32::to_bits)
    };
    let rgb_bits = |m: &Mesh| {
        m.vertex_rgb.as_ref().map(|rgb| {
            rgb.iter()
                .map(|p| p.to_array().map(f32::to_bits))
                .collect::<Vec<_>>()
        })
    };
    assert_eq!(a.meshes.len(), b.meshes.len());
    for (a, b) in a.meshes.iter().zip(&b.meshes) {
        assert_eq!(a.indices, b.indices);
        assert_eq!(a.vertices.len(), b.vertices.len());
        assert_eq!(a.double_sided, b.double_sided);
        assert_eq!(bits(a), bits(b));
        assert_eq!(rgb_bits(a), rgb_bits(b));
        for (u, v) in a.vertices.iter().zip(&b.vertices) {
            for (k, (s, t)) in [(u.position, v.position), (u.normal, v.normal)]
                .into_iter()
                .enumerate()
            {
                for (s, t) in s.to_array().into_iter().zip(t.to_array()) {
                    if s.to_bits() != t.to_bits() {
                        diff[k] += 1;
                        let ulp = f64::from(s.abs().max(t.abs())) * f64::from(f32::EPSILON);
                        assert!((f64::from(s) - f64::from(t)).abs() <= ulp.max(4e-15));
                    }
                }
            }
        }
    }
    diff
}

#[derive(serde::Deserialize)]
struct Witness {
    tag: String,
    time: f64,
    scene: String,
    apng_rgb: Option<String>,
    palette: Option<String>,
}

fn frame(view: &Viewer<'_>, raster: &mut Renderer, directory: &Path, case: &Witness) {
    let expected = oracle(&directory.join(&case.scene));
    assert_eq!(expected.camera, view.camera);
    assert_eq!(expected.light, view.light);
    let actual = view.last_drawn_world.as_ref().unwrap();
    let delta = equal_pni(actual, &expected);
    assert!((view.displayed.unwrap().time - case.time).abs() <= 2e-16);
    let rgb = raster
        .render(&expected, &view.camera, DIMS.0, DIMS.1)
        .unwrap();
    assert!(view.front == rgb, "{} exact independent color", case.tag);
    if let Some(raw) = &case.apng_rgb {
        let data = fs::read(directory.join(raw)).unwrap();
        assert_eq!(data.len(), PIXELS * 3);
        assert!(rgb
            .iter()
            .zip(data.as_chunks::<3>().0)
            .all(|(packed, raw)| packed.to_be_bytes()[1..] == raw[..]));
    }
    let a = view.renderer.replay_frame().1;
    let b = raster.replay_frame().1;
    assert!(
        a.iter().zip(b).all(|(&x, &y)| x.to_bits() == y.to_bits()),
        "{} exact raw f32 depth",
        case.tag
    );
    assert!(a.iter().any(|d| d.is_finite() && *d > 0.));
    eprintln!(
        "{} {:.17} original pose P/N differing words {:?}; exact I/material/COLOR/RGB/f32 depth{}",
        case.tag,
        case.time,
        delta,
        if case.apng_rgb.is_some() {
            " and issued APNG RGB"
        } else {
            ""
        }
    );
}

#[test]
#[ignore = "requires both unchanged archived originals and independent CPU pose/APNG controls"]
fn authored_clip_viewer_archive_bo_rina_exact_keys_latest_ticks_rgb_and_depth() {
    let reference = PathBuf::from(std::env::var_os("ROZZ_R126_ORACLE").expect("ROZZ_R126_ORACLE"));
    for (part, var, parts) in [("bo", "ROZZ_R126_BO", 40), ("rina", "ROZZ_R126_RINA", 29)] {
        let asset = PathBuf::from(std::env::var_os(var).expect(var));
        let directory = reference.join(part);
        let cases: Vec<Witness> =
            serde_json::from_slice(&fs::read(directory.join("cases.json")).unwrap()).unwrap();
        let case = |tag: &str| cases.iter().find(|r| r.tag == tag).unwrap();
        let args = cli(&asset, "Walk");
        let render_schedule = |regular: bool| {
            with_view(Args::parse(&args).unwrap(), |view, _| {
                assert_eq!(view.rig.base().joints(), 163);
                assert_eq!(view.last_drawn_world.as_ref().unwrap().meshes.len(), parts);
                view.renderer.enable_replay_phases();
                let mut static_cpu = Renderer::new();
                static_cpu.enable_replay_phases();
                let first = commit(view, ms(0));
                assert_eq!(first.interval, [0, 0]);
                frame(view, &mut static_cpu, &directory, case("start"));
                view.event(Input::Next, ms(10));
                let key = commit(view, ms(10));
                assert_eq!(key.interval, [1, 1]);
                frame(view, &mut static_cpu, &directory, case("authored-key1"));
                view.event(Input::First, ms(20));
                commit(view, ms(20));
                let wall = ms(100);
                view.event(Input::Toggle, wall);
                // Both schedules hit the same authored 24Hz time, yet one
                // deliberately skips all backlog before frame number six.
                let at = |i: u64| wall + Duration::from_nanos((i * 1_000_000_000).div_ceil(24));
                if regular {
                    for i in 1..6 {
                        commit(view, at(i));
                    }
                }
                let middle = commit(view, at(6));
                assert_eq!(middle.time, 0.25);
                frame(view, &mut static_cpu, &directory, case("grid6"));
                let first_depth = view
                    .renderer
                    .replay_frame()
                    .1
                    .iter()
                    .map(|d| d.to_bits())
                    .collect::<Vec<_>>();
                let first_rgb = view.front.clone();
                view.event(Input::Toggle, at(6) + ms(10));
                view.stage(ms(1800));
                assert_eq!(view.displayed, Some(middle));
                assert!(view.staged().is_none());
                view.event(Input::First, ms(1900));
                commit(view, ms(1900));
                let wall = ms(2000);
                view.event(Input::Toggle, wall);
                let at = |i: u64| wall + Duration::from_nanos((i * 1_000_000_000).div_ceil(24));
                if regular {
                    for i in 1..10 {
                        commit(view, at(i));
                    }
                }
                commit(view, at(10));
                frame(view, &mut static_cpu, &directory, case("grid10"));
                let end_clock = wall + view.playing.unwrap().until_end(view.timeline().extent().1);
                let terminal = commit(
                    view,
                    end_clock + if regular { Duration::ZERO } else { ms(300) },
                );
                assert_eq!(terminal.time, view.timeline().extent().1);
                let end_key = view.timeline().keys() - 1;
                assert_eq!(terminal.interval, [end_key, end_key]);
                assert_eq!(view.status(), "Finished");
                frame(view, &mut static_cpu, &directory, case("exact-end"));
                let end_depth = view
                    .renderer
                    .replay_frame()
                    .1
                    .iter()
                    .map(|d| d.to_bits())
                    .collect::<Vec<_>>();
                let end_rgb = view.front.clone();
                let work = view.presented;
                view.stage(end_clock + ms(1300));
                assert!(view.staged().is_none());
                view.event(Input::Toggle, end_clock + ms(1500));
                commit(view, end_clock + ms(1500));
                frame(view, &mut static_cpu, &directory, case("start"));
                assert_eq!(view.status(), "Playing");
                Ok((first_rgb, first_depth, end_rgb, end_depth, work))
            })
            .unwrap()
        };
        let regular = render_schedule(true);
        let delayed = render_schedule(false);
        assert!(regular.0 == delayed.0 && regular.1 == delayed.1);
        assert!(regular.2 == delayed.2 && regular.3 == delayed.3);
        assert!(regular.4 > delayed.4);
        eprintln!(
            "{part}: regular {} presentations, delayed {}; same elapsed and terminal exact",
            regular.4, delayed.4
        );
    }
}

const OTHER: &str = "Shoulder shift";
const SINGLE: &str = include_str!("../../../tests/fixtures/external-rig-r114-ribbon.glb.b64");

fn checked(args: &[String]) -> Args<'_> {
    Args::parse(args).unwrap()
}

fn view_receipt(view: &Viewer<'_>, bytes: usize) -> serde_json::Value {
    serde_json::from_str(&view.report(bytes)).unwrap()
}

#[test]
fn authored_clip_viewer_switch_uses_exact_first_key_only_after_acceptance() {
    let room = Room::new();
    let p = room.asset();
    let args = cli(&p, CLIP);
    with_view(checked(&args), |view, bytes| {
        let request = Input::Switch;
        let original = view.staged().unwrap();
        view.event(request, ms(0));
        assert_eq!(view.staged(), Some(original)); // no C before startup has presented
        let first = commit(view, ms(0));
        assert_eq!(first.slot, ViewClipSlot::Initial);
        assert!(view.title().starts_with(CLIP));
        assert!(view.title().contains("C switch clip"));
        let lens = (view.camera, view.light);

        view.event(Input::Toggle, ms(1000));
        view.stage(ms(1250));
        let old_tick = view.staged().unwrap();
        assert_eq!((old_tick.time, old_tick.interval), (0.50, [0, 1]));
        view.event(request, ms(1250));
        view.stage(ms(1250));
        let staged = view.staged().unwrap();
        assert_eq!(
            (staged.slot, staged.time, staged.interval),
            (ViewClipSlot::Other, 0.125, [0, 0])
        );
        assert!(!view.present(old_tick, |_| panic!("old timed frame must not submit")));
        assert_eq!(view.displayed, Some(first));
        assert_eq!(view_receipt(view, bytes)["animation"], CLIP);
        assert!(view.deadline(ms(1250)).is_none());

        // Cancel and request the same clip and time again. The old ticket
        // is not interchangeable with the new one, despite equal P/N/time.
        let old_front = view.front.clone();
        view.event(request, ms(1251));
        view.stage(ms(1251));
        assert!(view.staged().is_none());
        view.event(request, ms(1252));
        view.stage(ms(1252));
        assert!(!view.present(staged, |_| panic!("ABA clip selection must not submit")));
        assert_eq!(view.front, old_front);
        assert_eq!(view.displayed, Some(first));

        let accepted = commit(view, ms(1252));
        assert_eq!(
            (accepted.slot, accepted.time, accepted.interval),
            (ViewClipSlot::Other, 0.125, [0, 0])
        );
        assert!(view.title().starts_with(OTHER));
        let out = view_receipt(view, bytes);
        assert_eq!(out["animation"], OTHER);
        assert_eq!(out["keys"], 3);
        assert_eq!(
            out["work"],
            json!({
                "source_reads": 1, "source_bytes": bytes, "base64_decodes": 0,
                "profile_parses": 1, "renderers": 1
            })
        );
        assert_eq!((view.camera, view.light), lens);
        assert_ne!(view.front, old_front);
        assert_eq!(view.status(), "Paused");

        view.event(Input::Next, ms(1260));
        assert_eq!(commit(view, ms(1260)).time, 0.375);
        view.event(Input::Toggle, ms(1300));
        let middle = commit(view, ms(1425));
        assert_eq!((middle.time, middle.interval), (0.5, [1, 2]));
        view.event(Input::Last, ms(1430));
        assert_eq!(commit(view, ms(1430)).time, 0.625);
        assert_eq!(view.status(), "Finished");
        view.event(request, ms(1440));
        let back = commit(view, ms(1440));
        assert_eq!(
            (back.slot, back.time, back.interval),
            (ViewClipSlot::Initial, 0.25, [0, 0])
        );
        assert_eq!(view.front, old_front);
        assert_eq!(view.status(), "Paused");
        assert_eq!((view.camera, view.light), lens);
        Ok(())
    })
    .unwrap();
    // Initial slot is the requested clip, not animation array row zero.
    let other_args = cli(&p, OTHER);
    with_view(checked(&other_args), |view, _| {
        assert_eq!(commit(view, ms(0)).time, 0.125);
        assert_eq!(view.timeline().name, OTHER);
        view.event(Input::Switch, ms(1));
        assert_eq!(commit(view, ms(1)).time, 0.25);
        assert_eq!(view.timeline().name, CLIP);
        Ok(())
    })
    .unwrap();
}

#[test]
fn authored_clip_viewer_switch_preserves_front_on_supersede_blur_close_and_source_swap() {
    let room = Room::new();
    let p = room.asset();
    let bytes = fs::read(&p).unwrap();
    let args = cli(&p, CLIP);
    with_view(checked(&args), |view, _| {
        let first = commit(view, ms(0));
        let front = view.front.clone();
        let switching = |view: &mut Viewer<'_>, t| {
            view.event(Input::Switch, ms(t));
            view.stage(ms(t));
            view.staged().expect("second clip staged")
        };
        let want = switching(view, 100);
        view.event(Input::Blurred, ms(101));
        assert!(!view.present(want, |_| panic!("queued blur is not a switch")));
        let want = switching(view, 200);
        assert!(!view.present(want, |_| Ok(Submission::LostFocus)));
        assert_eq!(view.displayed, Some(first));
        assert_eq!(view.front, front);
        assert_eq!(view.active, ViewClipSlot::Initial);

        let want = switching(view, 300);
        view.event(Input::Next, ms(301));
        let still_old_clip = commit(view, ms(301));
        assert_eq!(
            (still_old_clip.slot, still_old_clip.time),
            (ViewClipSlot::Initial, 0.75)
        );
        assert!(!view.present(want, |_| panic!("seek superseded the clip request")));

        let want = switching(view, 400);
        let front = view.front.clone();
        assert!(!view.present(want, |_| Err(error(
            "desktop",
            "window",
            "no presentation receipt"
        ))));
        assert_eq!(view.displayed, Some(still_old_clip));
        assert_eq!(view.active, ViewClipSlot::Initial);
        assert_eq!(view.front, front);
        assert_eq!(view.status(), "Stopped");
        Ok(())
    })
    .unwrap();
    with_view(checked(&args), |view, _| {
        let first = commit(view, ms(0));
        let front = view.front.clone();
        view.event(Input::Switch, ms(10));
        view.stage(ms(10));
        let want = view.staged().unwrap();
        view.event(Input::Close, ms(11));
        assert!(!view.present(want, |_| panic!("closed window cannot accept a switch")));
        assert_eq!(view.displayed, Some(first));
        assert_eq!(view.front, front);
        Ok(())
    })
    .unwrap();
    with_view(checked(&args), |view, _| {
        let first = commit(view, ms(0));
        let front = view.front.clone();
        view.event(Input::Switch, ms(10));
        view.stage(ms(10));
        let want = view.staged().unwrap();
        let replacement = room.0.join("same byte content, distinct inode.glb");
        fs::write(&replacement, &bytes).unwrap();
        fs::rename(replacement, &p).unwrap();
        assert!(!view.present(want, |_| panic!(
            "replaced original cannot publish a switch"
        )));
        assert_eq!(view.stopped.as_ref().unwrap().code, "input_changed");
        assert_eq!(view.displayed, Some(first));
        assert_eq!(view.front, front);
        assert_eq!(view.active, ViewClipSlot::Initial);
        Ok(())
    })
    .unwrap();
    assert_eq!(fs::read(&p).unwrap(), bytes);
    assert_eq!(fs::read_dir(&room.0).unwrap().count(), 1);
}

/// Rewrite only the alternate clip's raw time/translation field in the
/// genuine external fixture, keeping the unchanged first clip and all graph
/// roles valid. Large but individually valid local translations can still
/// push actual selected skin rows beyond the permitted world range.
fn out_of_view_other(long: bool) -> Vec<u8> {
    let raw = STANDARD.decode(TWO_ROOTS.trim()).unwrap();
    let old_len = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
    let mut json: serde_json::Value = serde_json::from_slice(&raw[20..20 + old_len]).unwrap();
    let mut bin = raw[28 + old_len..].to_vec();
    let sampler = &json["animations"][1]["samplers"][0];
    let row = sampler[if long { "input" } else { "output" }]
        .as_u64()
        .unwrap() as usize;
    let view = json["accessors"][row]["bufferView"].as_u64().unwrap() as usize;
    let start = json["bufferViews"][view]["byteOffset"].as_u64().unwrap() as usize;
    if long {
        json["accessors"][row]["max"] = json!([35.125]);
        bin[start + 8..start + 12].copy_from_slice(&35.125_f32.to_le_bytes());
    } else {
        bin[start..start + 4].copy_from_slice(&8192.0_f32.to_le_bytes());
    }
    let mut metadata = serde_json::to_vec(&json).unwrap();
    metadata.resize(metadata.len().next_multiple_of(4), b' ');
    let mut whole = b"glTF\x02\0\0\0".to_vec();
    whole.extend(((28 + metadata.len() + bin.len()) as u32).to_le_bytes());
    whole.extend((metadata.len() as u32).to_le_bytes());
    whole.extend(b"JSON");
    whole.extend(metadata);
    whole.extend((bin.len() as u32).to_le_bytes());
    whole.extend(b"BIN\0");
    whole.extend(bin);
    whole
}

#[test]
fn authored_clip_viewer_inadmissible_switch_keeps_prior_paused_clip_and_single_c_is_noop() {
    let room = Room::new();
    let p = room.asset();
    let args = cli(&p, CLIP);
    for (long, code, path) in [
        (true, "external_rig_view_budget", "--clip"),
        (false, "invalid_skeletal_glb", "POSITION"),
    ] {
        let raw = out_of_view_other(long);
        fs::write(&p, &raw).unwrap();
        // Direct start here must actually reject the alternate, not be a
        // comparison which requires a successful X11 initialization.
        let alternate = cli(&p, OTHER);
        let err = with_view::<()>(checked(&alternate), |_, _| unreachable!()).unwrap_err();
        assert_eq!((err.code, err.path.as_str()), (code, path));
        with_view(checked(&args), |view, _| {
            let first = commit(view, ms(0));
            let front = view.front.clone();
            view.event(Input::Switch, ms(10));
            view.stage(ms(10));
            assert!(view.staged().is_none());
            assert_eq!(view.displayed, Some(first));
            assert_eq!(view.front, front);
            assert_eq!(view.rendered, 1);
            let why = view.switch_error.as_ref().unwrap();
            assert_eq!((why.code, why.path.as_str()), (code, path));
            assert!(view.title().starts_with(CLIP));
            assert_eq!(view.status(), "Paused");
            assert!(view.stopped.is_none());
            view.event(Input::Next, ms(20));
            assert_eq!(commit(view, ms(20)).time, 0.75);
            assert!(view.switch_error.is_none());
            Ok(())
        })
        .unwrap();
        assert_eq!(fs::read(&p).unwrap(), raw);
    }
    fs::write(&p, STANDARD.decode(SINGLE.trim()).unwrap()).unwrap();
    let single = cli(&p, "RibbonFlex");
    with_view(checked(&single), |view, _| {
        assert_eq!(commit(view, ms(0)).time, 0.0);
        view.event(Input::Toggle, ms(1000));
        view.stage(ms(1250));
        let playback = view.staged().unwrap();
        let due = view.deadline(ms(1250));
        view.event(Input::Switch, ms(1250));
        assert_eq!(view.staged(), Some(playback));
        assert_eq!(view.deadline(ms(1250)), due);
        assert_eq!(commit(view, ms(1250)).time, 0.25);
        assert!(!view.title().contains("switch clip"));
        assert_eq!(view.status(), "Playing");
        Ok(())
    })
    .unwrap();
}

fn equal_joint_palette(view: &Viewer<'_>, expected: &Path) -> f64 {
    let source = fs::read(expected).unwrap();
    let (matrices, tail) = source.as_chunks::<128>();
    assert!(tail.is_empty());
    assert_eq!(matrices.len(), view.rig.base().joints());
    let mut max_error: f64 = 0.0;
    for (got, expected) in view.scratch.joint_palette().zip(matrices) {
        for (x, y) in got.into_iter().zip(expected.as_chunks::<8>().0) {
            let y = f64::from_le_bytes(*y);
            max_error = max_error.max((x - y).abs());
        }
    }
    assert!(
        max_error <= 4e-14,
        "joint palette matrix error {max_error:.3e}"
    );
    max_error
}

#[test]
#[ignore = "requires exact released Locomotion R1 Bo/Cato, both modes, and independent fixed-view CPU references"]
fn authored_clip_viewer_switch_real_r1_in_place_and_travel_exact_pixels_and_depth() {
    let files = PathBuf::from(std::env::var_os("ROZZ_R127_FIXTURES").expect("ROZZ_R127_FIXTURES"));
    let reference = PathBuf::from(std::env::var_os("ROZZ_R127_ORACLE").expect("ROZZ_R127_ORACLE"));
    let captures = std::env::var_os("ROZZ_R127_CAPTURE").map(PathBuf::from);
    for (actor, parts, vertices, triangles) in [
        ("bo-aster", 40, 25381, 48789),
        ("cato-lin", 43, 24635, 47285),
    ] {
        for mode in ["", "-travel"] {
            let name = format!("{actor}-gait-r1{mode}");
            let asset = files.join(&name).join(format!("{name}.glb"));
            let directory = reference.join(&name);
            let cases: Vec<Witness> =
                serde_json::from_slice(&fs::read(directory.join("cases.json")).unwrap()).unwrap();
            let capture = captures.as_ref().map(|root| {
                let folder = root.join(&name);
                fs::create_dir(&folder).unwrap();
                folder
            });
            let args = cli(&asset, "Walk");
            with_view(checked(&args), |view, bytes| {
                assert_eq!(view.rig.base().joints(), 163);
                assert_eq!(view.rig.base().vertices(), vertices);
                assert_eq!(view.rig.base().triangles(), triangles);
                let mut control_raster = Renderer::new();
                control_raster.enable_replay_phases();
                view.renderer.enable_replay_phases();
                let mut max_palette: f64 = 0.0;
                let mut see = |v: &Viewer<'_>, tag: &str| {
                    let case = cases.iter().find(|row| row.tag == tag).unwrap();
                    assert_eq!(v.last_drawn_world.as_ref().unwrap().meshes.len(), parts);
                    frame(v, &mut control_raster, &directory, case);
                    max_palette = max_palette.max(equal_joint_palette(v, &directory.join(case.palette.as_ref().unwrap())));
                    let depth = v.renderer.replay_frame().1;
                    let mut lo = [320,240];
                    let mut hi = [0,0];
                    let mut covered = 0;
                    for (i,d) in depth.iter().enumerate() {
                        if d.is_finite() && *d > 0.0 {
                            let [x,y] = [i % DIMS.0 as usize, i / DIMS.0 as usize];
                            lo = [lo[0].min(x), lo[1].min(y)];
                            hi = [hi[0].max(x), hi[1].max(y)];
                            covered += 1;
                        }
                    }
                    // Frozen CPU coverage against an independently rendered empty sky
                    // puts the smallest fully framed travel endpoint at 2,821 pixels.
                    assert!(covered >= 2800 && lo[0] > 4 && lo[1] > 4
                        && hi[0] < 315 && hi[1] < 235, "{name} {tag}: {covered} covered at {lo:?}..{hi:?}");
                    if let Some(ref folder) = capture {
                        crate::output::write_png_guarded(&folder.join(format!("{tag}.png")),
                            DIMS.0, DIMS.1, &v.front, true, || Ok(())).unwrap();
                        let depth_bytes = depth.iter().flat_map(|d| d.to_le_bytes()).collect::<Vec<_>>();
                        fs::write(folder.join(format!("{tag}.depth-f32le")), depth_bytes).unwrap();
                    }
                };
                commit(view, ms(0));
                see(view, "walk-start");
                let walk_start = view.front.clone();

                for (label, clock) in [("walk", 1000), ("run", 2000)] {
                    if label == "run" {
                        let before = view.displayed;
                        let prior_rgb = view.front.clone();
                        view.event(Input::Switch, ms(clock));
                        view.stage(ms(clock));
                        let pending = view.staged().expect("real Run first pose rendered");
                        assert_eq!((pending.slot, pending.interval), (ViewClipSlot::Other, [0,0]));
                        assert_eq!(view.displayed, before);
                        assert_eq!(view.timeline().name, "Walk");
                        assert_eq!(view.front, prior_rgb);
                        commit(view, ms(clock));
                        assert_eq!(view.timeline().name, "Run");
                        assert_ne!(view.front, prior_rgb);
                        assert_eq!(view.status(), "Paused");
                        see(view, "run-start");
                    }
                    view.event(Input::Next, ms(clock+10));
                    assert_eq!(commit(view, ms(clock+10)).interval, [1,1]);
                    see(view, &format!("{label}-key1"));
                    view.event(Input::First, ms(clock+20));
                    commit(view, ms(clock+20));
                    view.event(Input::Toggle, ms(clock+30));
                    let due = ms(clock + 30) + Duration::from_nanos(5_000_000_000_u64.div_ceil(24));
                    let interior = commit(view, due);
                    assert_ne!(interior.interval[0], interior.interval[1]);
                    see(view, &format!("{label}-grid5"));
                    view.event(Input::Last, ms(clock+290));
                    commit(view, ms(clock+290));
                    assert_eq!(view.status(), "Finished");
                    see(view, &format!("{label}-end"));
                }
                view.event(Input::Switch, ms(3000));
                assert_eq!(commit(view, ms(3000)).slot, ViewClipSlot::Initial);
                assert_eq!(view.front, walk_start);
                assert_eq!(view.status(), "Paused");
                let receipt = view_receipt(view, bytes);
                assert_eq!(receipt["animation"], "Walk");
                assert_eq!(receipt["work"]["profile_parses"], 1);
                assert_eq!(receipt["work"]["source_reads"], 1);
                eprintln!("{name}: 8 selected paired authored poses; all CPU RGB and f32 depth exact, joint palette max absolute error {max_palette:.3e}");
                Ok(())
            }).unwrap();
        }
    }
}
