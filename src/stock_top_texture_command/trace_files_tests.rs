use super::*;
use std::{
    fs,
    io::Write,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

struct Room(PathBuf);

impl Room {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let temp = std::env::temp_dir();
        loop {
            let path = temp.join(format!(
                "rozz-trace-files-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => (),
                Err(e) => panic!("test directory: {e}"),
            }
        }
    }

    fn files(&self) -> (PathBuf, PathBuf) {
        let input = self.0.join("panel.json");
        fs::write(&input, b"saved scene").unwrap();
        (input, self.0.join("result.png"))
    }
}

impl Drop for Room {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn encode(file: &mut File) -> Result<()> {
    file.write_all(b"complete frame")
        .map_err(|why| error("output_io", "--out", why))
}

#[test]
fn normal_trace_publishes_one_complete_new_file_without_replacing_the_source() {
    let room = Room::new();
    let (scene, out) = room.files();
    let io = TraceFiles::open(&scene, &out).unwrap();
    assert_eq!(io.scene_bytes(), b"saved scene");
    assert!(!out.exists());
    assert_eq!(io.publish(encode).unwrap(), b"complete frame".len());
    assert_eq!(fs::read(&out).unwrap(), b"complete frame");
    assert_eq!(fs::read(&scene).unwrap(), b"saved scene");
    assert_eq!(
        TraceFiles::open(&scene, &out).err().unwrap().code,
        "output_conflict"
    );
    assert_eq!(
        TraceFiles::open(&scene, &scene).err().unwrap().code,
        "output_conflict"
    );
}

#[test]
fn normal_trace_after_successful_preflight_rejects_a_new_destination_and_discards_failed_encoding()
{
    let room = Room::new();
    let (scene, out) = room.files();
    let io = TraceFiles::open(&scene, &out).unwrap();
    let reason = io
        .publish(|staged| {
            encode(staged)?;
            fs::write(&out, b"other complete frame").unwrap();
            Ok(())
        })
        .unwrap_err();
    assert_eq!(reason.code, "output_changed");
    assert_eq!(fs::read(&out).unwrap(), b"other complete frame");
    let other = room.0.join("other.png");
    let io = TraceFiles::open(&scene, &other).unwrap();
    assert_eq!(
        io.publish(|staged| {
            encode(staged)?;
            Err(error("encode_failed", "--out", "interrupted encode"))
        })
        .unwrap_err()
        .code,
        "encode_failed"
    );
    assert!(!other.exists());
    assert_eq!(fs::read_dir(&room.0).unwrap().count(), 2);
}

#[cfg(unix)]
#[test]
fn normal_trace_detects_source_replacement_and_changed_output_directory_before_commit() {
    let room = Room::new();
    let (scene, out) = room.files();
    let io = TraceFiles::open(&scene, &out).unwrap();
    let replacement = room.0.join("new.json");
    fs::write(&replacement, b"newer scene").unwrap();
    let reason = io
        .publish(|staged| {
            encode(staged)?;
            fs::rename(&replacement, &scene).unwrap();
            Ok(())
        })
        .unwrap_err();
    assert_eq!(reason.code, "source_changed");
    assert_eq!(fs::read(&scene).unwrap(), b"newer scene");
    assert!(!out.exists());

    let named = room.0.join("frames");
    fs::create_dir(&named).unwrap();
    let out = named.join("frame.png");
    let io = TraceFiles::open(&scene, &out).unwrap();
    let old = room.0.join("old");
    let reason = io
        .publish(|staged| {
            encode(staged)?;
            fs::rename(&named, &old).unwrap();
            fs::create_dir(&named).unwrap();
            Ok(())
        })
        .unwrap_err();
    assert_eq!(reason.code, "output_changed");
    assert_eq!(fs::read_dir(&named).unwrap().count(), 0);
    assert_eq!(fs::read_dir(&old).unwrap().count(), 0);
}

#[cfg(windows)]
#[test]
fn normal_trace_pins_the_ntfs_scene_until_publication() {
    let room = Room::new();
    let (scene, out) = room.files();
    let io = TraceFiles::open(&scene, &out).unwrap();
    assert!(File::options().write(true).open(&scene).is_err());
    assert_eq!(io.publish(encode).unwrap(), b"complete frame".len());
    assert!(File::options().write(true).open(&scene).is_ok());
}

#[test]
fn normal_trace_rejects_oversized_scene_and_nonliteral_output_leaf_before_rendering() {
    let room = Room::new();
    let (scene, out) = room.files();
    let crossed = out.join(".");
    assert_eq!(
        TraceFiles::open(&scene, &crossed).err().unwrap().code,
        "usage"
    );
    let file = File::create(&scene).unwrap();
    file.set_len(MAX_SCENE_BYTES as u64 + 1).unwrap();
    drop(file);
    assert_eq!(
        TraceFiles::open(&scene, &out).err().unwrap().code,
        "input_too_large"
    );
    assert!(!out.exists());
}
