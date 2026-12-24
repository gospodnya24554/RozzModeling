use super::{error, OpenOptions};
use crate::stock_top_texture_command::{IndexedInput, IndexedPngOutput};
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

struct Work(PathBuf);
impl Work {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("Карта RZIMT1 {}-{n}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }

    fn entries(&self) -> usize {
        fs::read_dir(&self.0).unwrap().count()
    }
}
impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn indexed_windows_reads_are_absolute_short_and_independent() {
    let w = Work::new();
    let atlas = w.0.join("mixed.rzim");
    let case_alias = w.0.join("MIXED.RZIM");
    let route = w.0.join("route.json");
    fs::write(&atlas, b"abcdefghijkl").unwrap();
    fs::write(&route, b"route-012345").unwrap();
    let mut a = IndexedInput::open(&atlas, "--atlas").unwrap();
    let alias = IndexedInput::open(&case_alias, "--atlas").unwrap();
    let mut r = IndexedInput::open(&route, "--route").unwrap();
    assert_eq!(a.len(), 12);
    assert!(a.same_file(&alias));
    assert!(!a.same_file(&r));
    let mut bytes = [0xff; 4];
    assert_eq!(a.read_at(&mut bytes, 8).unwrap(), 4);
    assert_eq!(&bytes, b"ijkl");
    assert_eq!(r.read_at(&mut bytes, 8).unwrap(), 4);
    assert_eq!(&bytes, b"2345");
    assert_eq!(a.read_at(&mut bytes, 1).unwrap(), 4);
    assert_eq!(&bytes, b"bcde");
    assert_eq!(a.read_at(&mut bytes, 10).unwrap(), 2);
    assert_eq!(&bytes, b"klde");
    assert_eq!(a.read_at(&mut bytes, 12).unwrap(), 0);
    a.check().unwrap();
    r.check().unwrap();
}

#[test]
fn indexed_windows_holds_both_inputs_against_write_and_rename() {
    let w = Work::new();
    let atlas = w.0.join("map.rzim");
    let route = w.0.join("route.json");
    let moved = w.0.join("moved");
    fs::write(&atlas, b"map").unwrap();
    fs::write(&route, b"route").unwrap();
    let a = IndexedInput::open(&atlas, "--atlas").unwrap();
    let r = IndexedInput::open(&route, "--route").unwrap();
    for path in [&atlas, &route] {
        assert_eq!(
            OpenOptions::new()
                .write(true)
                .open(path)
                .unwrap_err()
                .raw_os_error(),
            Some(32) // ERROR_SHARING_VIOLATION.
        );
        assert!(fs::rename(path, &moved).is_err());
        assert!(!moved.exists());
    }
    a.check().unwrap();
    r.check().unwrap();
    drop((a, r));
    fs::rename(&route, &moved).unwrap();
    assert_eq!(fs::read(moved).unwrap(), b"route");
    let writer = OpenOptions::new().write(true).open(&atlas).unwrap();
    assert_eq!(
        IndexedInput::open(&atlas, "--atlas").err().unwrap().code,
        "indexed_source"
    );
    drop(writer);
    IndexedInput::open(&atlas, "--atlas").unwrap();
}

#[test]
fn indexed_windows_rejects_nonlocal_and_ambiguous_spellings_without_opening_them() {
    for value in [
        r"\\server.invalid\share\map.rzim",
        r"\\?\C:\Project\map.rzim",
        r"\\.\GLOBALROOT\map.rzim",
        r"C:drive-relative.rzim",
        r"C:\next\..\map.rzim",
        r"C:\hidden.\map.rzim",
        r"folder\map.rzim:alternate",
        r"folder\NUL.rzim",
        r"map.rzim\",
        r"map.rzim\.",
    ] {
        let why = IndexedInput::open(Path::new(value), "--atlas")
            .err()
            .unwrap();
        assert_eq!(why.code, "indexed_path", "{value}");
    }
    let why = IndexedPngOutput::open(Path::new(r"new.png\."))
        .err()
        .unwrap();
    assert_eq!(why.code, "indexed_path");
}

#[test]
fn indexed_windows_refuses_hardlinks_and_occupied_destinations() {
    let w = Work::new();
    let atlas = w.0.join("atlas.rzim");
    let route = w.0.join("route.json");
    let out = w.0.join("final.png");
    fs::write(&atlas, b"do not edit").unwrap();
    fs::hard_link(&atlas, &route).unwrap();
    assert_eq!(
        IndexedInput::open(&atlas, "--atlas").err().unwrap().code,
        "indexed_source"
    );
    fs::write(&out, b"prior contents").unwrap();
    assert_eq!(
        IndexedPngOutput::open(&out).err().unwrap().code,
        "output_conflict"
    );
    assert_eq!(fs::read(out).unwrap(), b"prior contents");
    assert_eq!(fs::read(atlas).unwrap(), b"do not edit");
    assert_eq!(fs::read(route).unwrap(), b"do not edit");
    assert_eq!(w.entries(), 3);
}

#[test]
fn indexed_windows_publishes_one_complete_rgb_png_after_the_guard() {
    let w = Work::new();
    let atlas = w.0.join("atlas.rzim");
    let route = w.0.join("route.json");
    let out = w.0.join("final.png");
    fs::write(&atlas, b"stable atlas").unwrap();
    fs::write(&route, b"stable route").unwrap();
    let a = IndexedInput::open(&atlas, "--atlas").unwrap();
    let r = IndexedInput::open(&route, "--route").unwrap();
    let png = IndexedPngOutput::open(&out).unwrap();
    png.publish_png(2, 1, &[0x12_34_56, 0x78_ab_cd], || {
        assert!(!out.exists());
        a.check()?;
        r.check()
    })
    .unwrap();
    let mut decoded = png::Decoder::new(File::open(&out).unwrap())
        .read_info()
        .unwrap();
    let mut bytes = [0; 6];
    let info = decoded.next_frame(&mut bytes).unwrap();
    assert_eq!((info.width, info.height, info.buffer_size()), (2, 1, 6));
    assert_eq!(bytes, [0x12, 0x34, 0x56, 0x78, 0xab, 0xcd]);
    assert_eq!(w.entries(), 3);
}

#[test]
fn indexed_windows_late_competitor_wins_without_a_private_stage_leftover() {
    let w = Work::new();
    let out = w.0.join("final.png");
    let png = IndexedPngOutput::open(&out).unwrap();
    let why = png
        .publish_png(1, 1, &[0x00_00_ff], || {
            fs::write(&out, b"other writer").unwrap();
            Ok(())
        })
        .unwrap_err();
    assert_eq!(why.code, "output_changed");
    assert_eq!(fs::read(out).unwrap(), b"other writer");
    assert_eq!(w.entries(), 1);
}

#[test]
fn indexed_windows_guard_error_is_not_rewritten_and_leaves_no_output() {
    let w = Work::new();
    let out = w.0.join("final.png");
    let png = IndexedPngOutput::open(&out).unwrap();
    let why = png
        .publish_png(1, 1, &[0], || {
            Err(error("output_conflict", "--out", "guard refused"))
        })
        .unwrap_err();
    assert_eq!(
        (why.code, why.path.as_str(), why.message.as_str()),
        ("output_conflict", "--out", "guard refused")
    );
    assert!(!out.exists());
    assert_eq!(w.entries(), 0);
}

#[test]
#[ignore = "requires Windows Developer Mode or an account with symlink permission"]
fn indexed_windows_does_not_follow_file_or_directory_reparse_points() {
    use std::os::windows::fs::{symlink_dir, symlink_file};
    let w = Work::new();
    let physical = w.0.join("physical");
    let via_dir = w.0.join("link");
    let atlas = physical.join("map.rzim");
    let via_file = w.0.join("map.rzim");
    fs::create_dir(&physical).unwrap();
    fs::write(&atlas, b"untouched").unwrap();
    symlink_file(&atlas, &via_file).unwrap();
    symlink_dir(&physical, &via_dir).unwrap();
    for path in [via_file, via_dir.join("map.rzim")] {
        assert_eq!(
            IndexedInput::open(&path, "--atlas").err().unwrap().code,
            "indexed_source"
        );
    }
    assert!(IndexedPngOutput::open(&via_dir.join("new.png")).is_err());
    assert_eq!(fs::read_dir(physical).unwrap().count(), 1);
}
