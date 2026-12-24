//! Real sync CLI and output-image smoke, including its Windows admission rule.
//! Use a fixed local NTFS temp directory on Windows x64.
#![cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};
use std::{
    fs,
    io::Cursor,
    path::{Path, PathBuf},
    process::{Command, Output},
};

// 64-byte header + 64-byte directory + three P/N vertices and three indices.
// Independent single-triangle RZIMT1 fixture, not produced with pack-indexed
// (which is deliberately not an input requirement on Windows).
const ATLAS: &str = concat!(
    "UlpJTVQxAABAAAAAAAAAAAEAAABAAAAAQAAAAAAAAADUAAAAAAAAAMEJT28AAAAAAAAAAAAAAAAAAAAA/ZUmBwAAAAADAAAAAQAAAPxlkhuAAAAAAAAAAFQAAAAAAAAA",
    "zczMPQAAAD9mZiY/MzMzPwAAAAAAAAAAAAAAAAAAAAAAAIC/AAAAAAAAgL8AAAAAAACAPwAAAAAAAIC/AAAAAAAAgD8AAAAAAACAPwAAAAAAAIA/AAAAAAAAgL8AAAAAAACAPwAAAAAAAAAAAQAAAAIAAAA="
);
struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn run(cwd: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
        .current_dir(cwd)
        .arg("render-indexed")
        .args(args)
        .output()
        .unwrap()
}
fn png_crc(bytes: &[u8]) -> u32 {
    let mut dec = png::Decoder::new(Cursor::new(bytes)).read_info().unwrap();
    let mut rgb = vec![0; dec.output_buffer_size()];
    let info = dec.next_frame(&mut rgb).unwrap();
    assert_eq!(
        (info.width, info.height, info.color_type, info.bit_depth),
        (640, 360, png::ColorType::Rgb, png::BitDepth::Eight)
    );
    let (pixels, tail) = rgb[..info.buffer_size()].as_chunks::<3>();
    assert!(tail.is_empty());
    let mut hash = crc32fast::Hasher::new();
    for &[r, g, b] in pixels {
        hash.update(&[r, g, b, 255]);
    }
    hash.finalize()
}
#[test]
fn sync_render_two_visits_reuses_one_tile_and_writes_only_the_last_frame() {
    let path = std::env::temp_dir().join(format!("rozz-rzimt1-sync-{}", std::process::id()));
    fs::create_dir(&path).unwrap();
    let dir = Scratch(path);
    let atlas = STANDARD.decode(ATLAS).unwrap();
    assert_eq!(atlas.len(), 212);
    let route = json!({
        "version":1,"light":{"direction":[0.2,0.8,0.3],"color":[1,1,1],"intensity":2},
        "visits":[{"camera":{"eye":[2,2,3],"target":[0,0,0],"fov_y_deg":45},"tiles":[0]},
                  {"camera":{"eye":[-1.75,1.5,4],"target":[0,0,0],"fov_y_deg":45},"tiles":[0]}]
    })
    .to_string();
    fs::write(dir.0.join("tile.rzim"), &atlas).unwrap();
    fs::write(dir.0.join("route.json"), &route).unwrap();
    let args = [
        "--atlas",
        "tile.rzim",
        "--route",
        "route.json",
        "--out",
        "final.png",
    ];
    let result = run(&dir.0, &args);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(report["profile"], "RZIMT1_sync");
    assert_eq!(report["frames"].as_array().unwrap().len(), 2);
    assert_eq!(report["frames"][0]["rgba_crc32"], 2_085_809_170u32);
    assert_eq!(report["frames"][1]["rgba_crc32"], 518_557_504u32);
    assert_eq!(
        report["atlas"]["read_ranges"],
        json!([[0, 64], [64, 64], [128, 84]])
    );
    assert_eq!(report["atlas"]["tile_misses"], json!([0]));
    assert_eq!(report["atlas"]["tile_hits"], json!([0]));
    let output = fs::read(dir.0.join("final.png")).unwrap();
    assert_eq!(png_crc(&output), 518_557_504);
    assert_eq!(fs::read(dir.0.join("tile.rzim")).unwrap(), atlas);
    assert_eq!(fs::read_to_string(dir.0.join("route.json")).unwrap(), route);
    if cfg!(windows) {
        // A separate writer's file is never replaced on the NTFS route.
        fs::write(dir.0.join("final.png"), b"occupied").unwrap();
        let refused = run(&dir.0, &args);
        assert!(!refused.status.success());
        let err: Value = serde_json::from_slice(&refused.stderr).unwrap();
        assert_eq!(err["error"]["code"], "output_conflict");
        assert_eq!(fs::read(dir.0.join("final.png")).unwrap(), b"occupied");
    }
}
