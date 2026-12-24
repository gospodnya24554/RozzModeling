//! Exercise the real executable, the checked filesystem backend, and decoded
//! animation frames. On a Windows x64 host this test needs a local fixed NTFS
//! temp directory; a target-only cross check does not exercise that adapter.
#![cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};
use std::{
    fs,
    io::Cursor,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

struct Room(PathBuf);
impl Room {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("Раздел rig 画 {}-{id}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn call(&self, command: &str, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
            .current_dir(&self.0)
            .arg(command)
            .args(args)
            .output()
            .unwrap()
    }
    fn play(&self, asset: &str, clip: &str, out: &str) -> Output {
        self.call(
            "play-external-rig",
            &[
                "--asset", asset, "--fps", "4", "--width", "195", "--height", "153", "--clip",
                clip, "--out", out,
            ],
        )
    }
}
impl Drop for Room {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

const ASSET: &str = "Курьер 画.GLB";
fn source() -> Vec<u8> {
    STANDARD
        .decode(
            include_str!("fixtures/external-rig-r124-three-root.glb.b64")
                .split_whitespace()
                .collect::<String>(),
        )
        .unwrap()
}
fn refusal(out: Output, code: &str) {
    assert!(!out.status.success());
    assert!(out.stdout.is_empty());
    let v: Value = serde_json::from_slice(&out.stderr).unwrap();
    assert_eq!(v["error"]["code"], code, "{v}");
}
fn frames(bytes: &[u8]) -> Vec<Vec<u8>> {
    let mut r = png::Decoder::new(Cursor::new(bytes)).read_info().unwrap();
    let control = r.info().animation_control.unwrap();
    assert_eq!((control.num_frames, control.num_plays), (5, 1));
    (0..5)
        .map(|_| {
            let mut pixels = vec![0; r.output_buffer_size()];
            let frame = r.next_frame(&mut pixels).unwrap();
            assert_eq!(
                (frame.width, frame.height, frame.color_type, frame.bit_depth),
                (195, 153, png::ColorType::Rgb, png::BitDepth::Eight)
            );
            assert_eq!(frame.buffer_size(), pixels.len());
            let info = r.info().frame_control.unwrap();
            assert_eq!(
                (
                    info.delay_num,
                    info.delay_den,
                    info.x_offset,
                    info.y_offset,
                    info.blend_op
                ),
                (1, 4, 0, 0, png::BlendOp::Source)
            );
            pixels
        })
        .collect()
}
#[test]
fn raw_rig_reads_two_named_clips_and_emits_distinct_animated_frames() {
    let room = Room::new();
    let data = source();
    fs::write(room.0.join(ASSET), &data).unwrap();
    let run = |clip: &str, name: &str, start: f64| {
        let out = room.play(ASSET, clip, name);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(out.stderr.is_empty());
        let v: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(v["scope"], "external_rig_direct_apng");
        assert_eq!(v["animation"], clip);
        assert_eq!(v["joints"], 67);
        assert_eq!(v["work"]["profile_parses"], 1);
        assert_eq!(v["work"]["source_reads"], 1);
        assert_eq!(v["work"]["source_bytes"], data.len());
        assert_eq!(v["work"]["base64_decodes"], 0);
        assert_eq!(v["mesh_root_order"], json!([68, 69, 67]));
        assert_eq!(
            v["intervals"],
            json!([[0, 0], [0, 1], [1, 1], [1, 2], [2, 2]])
        );
        assert_eq!(
            v["times_seconds"],
            json!((0..5)
                .map(|i| start + f64::from(i) * 0.25)
                .collect::<Vec<_>>())
        );
        let apng = fs::read(room.0.join(name)).unwrap();
        assert_eq!(v["output_bytes"], apng.len());
        frames(&apng)
    };
    let shift = run("Courier shift", "Движение X.PNG", 0.25);
    let rise = run("Courier rise", "Движение Y.PNG", 0.125);
    assert_eq!(shift[0], rise[0]); // same bind pose, camera and light
    let changed = |a: &[u8], b: &[u8]| {
        a.as_chunks::<3>()
            .0
            .iter()
            .zip(b.as_chunks::<3>().0)
            .filter(|(p, q)| p != q)
            .count()
    };
    for i in 1..5 {
        assert!(changed(&shift[0], &shift[i]) > 50);
        assert!(changed(&rise[0], &rise[i]) > 50);
        assert!(changed(&shift[i], &rise[i]) > 50);
    }
    assert_eq!(fs::read(room.0.join(ASSET)).unwrap(), data);
}
#[test]
fn direct_rig_preserves_existing_output_and_rejects_bad_source_and_clip() {
    let room = Room::new();
    let good = source();
    fs::write(room.0.join(ASSET), &good).unwrap();
    fs::write(room.0.join("bad.glb"), b"broken").unwrap();
    fs::write(room.0.join("used.png"), b"first owner").unwrap();
    refusal(
        room.play(ASSET, "Courier shift", "used.png"),
        "output_conflict",
    );
    refusal(
        room.play("bad.glb", "Courier shift", "new.png"),
        "invalid_skeletal_glb",
    );
    refusal(
        room.play(ASSET, "missing clip", "new.png"),
        "external_rig_clip",
    );
    assert_eq!(fs::read(room.0.join(ASSET)).unwrap(), good);
    assert_eq!(fs::read(room.0.join("bad.glb")).unwrap(), b"broken");
    assert_eq!(fs::read(room.0.join("used.png")).unwrap(), b"first owner");
    assert!(!room.0.join("new.png").exists());
    assert_eq!(fs::read_dir(&room.0).unwrap().count(), 3);
}
#[cfg(windows)]
#[test]
fn windows_actor_envelope_person_place_and_rig_project_routes_remain_closed() {
    let room = Room::new();
    for (command, args) in [
        (
            "play-external-rig",
            &["--scene", "missing.rig.scene.json"][..],
        ),
        (
            "play-external-rig",
            &["--actor-project", "missing.rzactor"][..],
        ),
        (
            "play-external-rig",
            &["--asset", "A.glb", "--scene", "missing.rig.scene.json"][..],
        ),
        ("render-person-place", &["--asset", "A.glb"][..]),
    ] {
        refusal(room.call(command, args), "external_rig_platform");
    }
    // sample-external-rig was made portable in R146/R148 and now validates its CLI syntax.
    refusal(
        room.call("sample-external-rig", &["--asset", "A.glb"][..]),
        "usage",
    );
    assert_eq!(fs::read_dir(&room.0).unwrap().count(), 0);
}
