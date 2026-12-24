use super::*;
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

struct Work(PathBuf);
impl Work {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("Раздел 2 Handles {}-{n}", std::process::id()));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
}
impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn literal_windows_paths_reject_namespace_shortcuts_and_win32_alias_spellings() {
    for path in [
        r"C:\Проект 01\сцена.scene.json",
        r"c:/Проект 01/сцена.scene.json",
        r".\Проект 01\сцена.SCENE.JSON",
    ] {
        let admitted = direct_path(path, "--out").unwrap();
        assert!(has_literal_suffix(admitted, path, ".scene.json"));
    }
    for path in [
        r"\server\share\here.scene.json",
        r"\\server\share\here.scene.json",
        r"\\?\C:\here.scene.json",
        r"\\.\GLOBALROOT\here.scene.json",
        r"C:drive-relative.scene.json",
        r"C:\next\..\here.scene.json",
        r"C:\hidden.\here.scene.json",
        r"before \here.scene.json",
        r"here:alternate.scene.json",
        r"NUL.scene.json",
        r"AmBiGuOuS\Com¹.scene.json",
    ] {
        assert_eq!(
            direct_path(path, "--out").unwrap_err().code,
            "usage",
            "{path}"
        );
    }
    assert!(!has_literal_suffix(
        Path::new("here.scene.json/."),
        "here.scene.json/.",
        ".scene.json"
    ));
}

#[test]
fn live_source_denies_write_and_late_destination_wins_without_stage_leftovers() {
    let w = Work::new();
    let from = w.0.join("source.scene.json");
    let to = w.0.join("final.scene.json");
    let original = b"source payload";
    fs::write(&from, original).unwrap();
    let source = LocalLeaf::pin(&from, "--scene").unwrap();
    let frozen = source.read_pinned(&DescriptorFiles, 128).unwrap();
    assert_eq!(frozen.bytes, original);
    let out = LocalLeaf::pin(&to, "--out").unwrap();
    let e = out
        .publish_with(
            &DescriptorFiles,
            |stage| {
                stage.write_all(b"finished output").unwrap();
                Ok(b"finished output".len())
            },
            || {
                // No second writer of the source may open a live snapshot.
                let competitor = OpenOptions::new().write(true).open(&from).unwrap_err();
                assert_eq!(competitor.raw_os_error(), Some(32)); // ERROR_SHARING_VIOLATION.
                fs::write(&to, b"other writer").unwrap();
                source.verify_snapshot(&frozen.file, frozen.stamp, frozen.bytes.len())
            },
        )
        .unwrap_err();
    assert_eq!(e.code, "output_conflict");
    assert_eq!(fs::read(&to).unwrap(), b"other writer");
    assert_eq!(fs::read(&from).unwrap(), original);
    assert_eq!(fs::read_dir(&w.0).unwrap().count(), 2);
}

#[test]
#[ignore = "requires Windows Developer Mode or an account with symlink permission"]
fn terminal_file_links_and_directory_links_are_not_followed() {
    use std::os::windows::fs::{symlink_dir, symlink_file};
    let w = Work::new();
    let physical = w.0.join("physical");
    fs::create_dir(&physical).unwrap();
    let real_file = physical.join("source.scene.json");
    fs::write(&real_file, b"must not follow").unwrap();
    let via_file = w.0.join("other.scene.json");
    symlink_file(&real_file, &via_file).unwrap();
    let leaf = LocalLeaf::pin(&via_file, "--scene").unwrap();
    assert_eq!(
        leaf.read_pinned(&DescriptorFiles, 128).err().unwrap().code,
        "input_file_type"
    );
    let via_dir = w.0.join("other-dir");
    symlink_dir(&physical, &via_dir).unwrap();
    let via_dir = via_dir.join("new.scene.json");
    assert_eq!(
        LocalLeaf::pin(&via_dir, "--out").err().unwrap().code,
        "local_path"
    );
    assert_eq!(fs::read_dir(&physical).unwrap().count(), 1);
}
