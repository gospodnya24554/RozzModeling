use super::*;
use std::{
    fs::{self, OpenOptions},
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

struct Room(PathBuf);
impl Drop for Room {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn stock_top_attachment_holds_both_ntfs_sources_and_preserves_a_late_destination() {
    let n = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let w =
        Room(std::env::temp_dir().join(format!("Раздел 画 Stock Top {}-{n}", std::process::id())));
    fs::create_dir(&w.0).unwrap();
    let scene = w.0.join("Штатная сцена.scene.json");
    let png = w.0.join("Ткань.png");
    let out = w.0.join("Новый проект.scene.json");
    let scene_bytes = include_bytes!("../../../examples/human-stock-top.scene.json");
    let png_bytes = include_bytes!("../../../examples/stock-top-pattern-64.png");
    fs::write(&scene, scene_bytes).unwrap();
    fs::write(&png, png_bytes).unwrap();
    let args = [
        "--scene",
        scene.to_str().unwrap(),
        "--png",
        png.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
    ]
    .map(str::to_owned);

    let held = || {
        for p in [&scene, &png] {
            let denied = OpenOptions::new().write(true).open(p).unwrap_err();
            assert_eq!(denied.raw_os_error(), Some(32)); // ERROR_SHARING_VIOLATION.
            assert!(fs::remove_file(p).is_err());
        }
    };
    let stopped = run_with(&args, || {
        held();
        Err(error(
            "test_only_stop",
            "--out",
            "stop immediately before publication",
        ))
    })
    .unwrap_err();
    assert_eq!(stopped.code, "test_only_stop");
    assert!(!out.exists());
    assert_eq!(fs::read_dir(&w.0).unwrap().count(), 2);

    let prior = b"a late writer owns this destination";
    let decline = run_with(&args, || {
        held();
        fs::write(&out, prior).unwrap();
        Ok(())
    })
    .unwrap_err();
    assert_eq!(
        (decline.code, decline.path.as_str()),
        ("output_conflict", "--out")
    );
    assert_eq!(fs::read(&out).unwrap(), prior);
    assert_eq!(fs::read(&scene).unwrap(), scene_bytes);
    assert_eq!(fs::read(&png).unwrap(), png_bytes);
    assert_eq!(fs::read_dir(&w.0).unwrap().count(), 3);
}
