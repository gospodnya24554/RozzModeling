#![cfg(any(
    all(
        target_os = "linux",
        target_arch = "x86_64",
        target_pointer_width = "64"
    ),
    all(target_os = "windows", target_arch = "x86_64")
))]
//! The standalone command, not a mocked window or a generic importer.
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::Value;
#[cfg(target_os = "linux")]
use std::{
    ffi::{c_char, c_int, c_uint, CString},
    os::unix::{ffi::OsStrExt, fs::symlink},
};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

const ORIGINAL: &[u8] = include_bytes!("../examples/human-stock-top.scene.json");

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let t = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "rozz-top-{}-{t}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        let fixture = Self(root);
        fs::write(fixture.root().join("проект образец.scene.json"), ORIGINAL).unwrap();
        fs::write(fixture.root().join("ткань образец.png"), sample(64, None)).unwrap();
        fixture
    }

    fn root(&self) -> &Path {
        &self.0
    }

    fn invoke(&self, scene: &str, png: &str, output: &str) -> Output {
        self.command()
            .args([
                "stock-top-texture",
                "--scene",
                scene,
                "--png",
                png,
                "--out",
                output,
            ])
            .output()
            .unwrap()
    }

    fn command(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_rozzmodeling"));
        command
            .current_dir(self.root())
            .env_remove("DISPLAY")
            .env_remove("WAYLAND_DISPLAY")
            .env_remove("WAYLAND_SOCKET");
        command
    }

    fn no_temps(&self) {
        assert!(!fs::read_dir(self.root()).unwrap().any(|entry| entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".rozz-")));
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(self.root());
    }
}

const SCENE: &str = "проект образец.scene.json";
const PNG: &str = "ткань образец.png";
const OUT: &str = "новый результат.scene.json";

// Asymmetric simple sRGB pixels just for the I/O contract. Runtime atlas
// sampling is tested with a separate purpose-built calibrated UV chart.
fn sample(edge: u32, alpha: Option<u8>) -> Vec<u8> {
    sample_dimensions(edge, edge, alpha)
}

fn sample_dimensions(width: u32, height: u32, alpha: Option<u8>) -> Vec<u8> {
    let mut pixels = Vec::new();
    for y in 0..height {
        for x in 0..width {
            pixels.extend_from_slice(&[(x * 3 + y) as u8, (y * 3 + 11) as u8, (x + 33) as u8]);
            if let Some(a) = alpha {
                // A single bad alpha at the very last texel must be seen.
                pixels.push(if x + 1 == width && y + 1 == height {
                    a
                } else {
                    255
                });
            }
        }
    }
    let mut bytes = Vec::new();
    let mut e = png::Encoder::new(&mut bytes, width, height);
    e.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    e.set_color(if alpha.is_some() {
        png::ColorType::Rgba
    } else {
        png::ColorType::Rgb
    });
    let mut w = e.write_header().unwrap();
    w.write_image_data(&pixels).unwrap();
    w.finish().unwrap();
    bytes
}

// Whole empty DEFLATE stored blocks after the zlib header leave all scanlines
// and the Adler checksum unchanged. They exercise real file-size limits
// without relying on encoder heuristics or introducing forbidden PNG chunks.
fn pad_png_to(mut png: Vec<u8>, minimum: usize) -> Vec<u8> {
    const EMPTY_BLOCK: [u8; 5] = [0, 0, 0, 255, 255];
    let n = (minimum - png.len()).div_ceil(EMPTY_BLOCK.len());
    let mut start = 8;
    loop {
        let len = u32::from_be_bytes(png[start..start + 4].try_into().unwrap()) as usize;
        let end = start + 8 + len;
        if &png[start + 4..start + 8] == b"IDAT" {
            let added = n * EMPTY_BLOCK.len();
            let zlib_payload = start + 10;
            drop(png.splice(zlib_payload..zlib_payload, EMPTY_BLOCK.repeat(n)));
            let new_len = u32::try_from(len + added).unwrap();
            png[start..start + 4].copy_from_slice(&new_len.to_be_bytes());
            let crc_offset = end + added;
            let crc = crc32fast::hash(&png[start + 4..crc_offset]);
            png[crc_offset..crc_offset + 4].copy_from_slice(&crc.to_be_bytes());
            return png;
        }
        start = end + 4;
    }
}

fn reply_error(result: Output, code: &str) -> Value {
    assert_eq!(result.status.code(), Some(1));
    assert!(result.stdout.is_empty());
    let error: Value = serde_json::from_slice(&result.stderr).unwrap();
    assert_eq!(error["ok"], false);
    assert_eq!(error["error"]["code"], code, "{error}");
    error
}

#[test]
fn command_embeds_exact_atlas_creates_only_new_scene_and_preserves_legacy_refusals() {
    let f = Fixture::new();
    let reply = f.invoke(SCENE, PNG, OUT);
    assert!(
        reply.status.success(),
        "{}",
        String::from_utf8_lossy(&reply.stderr)
    );
    let meta: Value = serde_json::from_slice(&reply.stdout).unwrap();
    let png = fs::read(f.root().join(PNG)).unwrap();
    assert_eq!(meta["ok"], true);
    assert_eq!(meta["actor"], "adult_manikin");
    assert_eq!(meta["chart"], "stock_athletic_top_uv_v1");
    assert_eq!(meta["width"], 64);
    assert_eq!(meta["height"], 64);
    assert_eq!(meta["embedded_bytes"], png.len());
    let committed = fs::read(f.root().join(OUT)).unwrap();
    let mut new: Value = serde_json::from_slice(&committed).unwrap();
    let field = new["stock_athletic_top"]
        .as_object_mut()
        .unwrap()
        .remove("texture")
        .unwrap();
    assert_eq!(field["chart"], "stock_athletic_top_uv_v1");
    assert_eq!(
        field.as_object().unwrap().len(),
        2,
        "no asset path, only owned data"
    );
    assert_eq!(
        STANDARD.decode(field["png"].as_str().unwrap()).unwrap(),
        png
    );
    let old: Value = serde_json::from_slice(ORIGINAL).unwrap();
    for key in [
        "version",
        "camera",
        "light",
        "objects",
        "stock_athletic_top",
    ] {
        assert_eq!(new[key], old[key], "unrelated {key} field changed");
    }
    assert_eq!(fs::read(f.root().join(SCENE)).unwrap(), ORIGINAL);
    assert_eq!(fs::read(f.root().join(PNG)).unwrap(), sample(64, None));
    assert_eq!(fs::read_dir(f.root()).unwrap().count(), 3);

    // A second import refuses before opening its absent PNG. An ordinary
    // CLI route also cannot silently render/export a flattened outfit.
    reply_error(
        f.invoke(OUT, "asset-not-present.png", "not-created.scene.json"),
        "stock_top_texture_exists",
    );
    reply_error(
        f.command()
            .args(["inspect", "--scene", OUT])
            .output()
            .unwrap(),
        "stock_top_editor_required",
    );
    assert!(!f.root().join("not-created.scene.json").exists());
    assert_eq!(fs::read(f.root().join(OUT)).unwrap(), committed);
    f.no_temps();
}

#[test]
fn command_embeds_larger_atlases_exactly_and_reopens_a_relocated_copy() {
    for (edge, alpha) in [(128, None), (256, Some(255))] {
        let f = Fixture::new();
        let png = sample(edge, alpha);
        let png = if edge == 256 {
            pad_png_to(png, 271 * 1024)
        } else {
            png
        };
        fs::write(f.root().join(PNG), &png).unwrap();
        let reply = f.invoke(SCENE, PNG, OUT);
        assert!(
            reply.status.success(),
            "{edge}×{edge}: {}",
            String::from_utf8_lossy(&reply.stderr)
        );
        let report: Value = serde_json::from_slice(&reply.stdout).unwrap();
        assert_eq!(report["ok"], true);
        assert_eq!(report["actor"], "adult_manikin");
        assert_eq!(report["chart"], "stock_athletic_top_uv_v1");
        assert_eq!(report["width"], edge);
        assert_eq!(report["height"], edge);
        assert_eq!(report["embedded_bytes"], png.len());

        let committed = fs::read(f.root().join(OUT)).unwrap();
        let mut new: Value = serde_json::from_slice(&committed).unwrap();
        let texture = new["stock_athletic_top"]
            .as_object_mut()
            .unwrap()
            .remove("texture")
            .unwrap();
        assert_eq!(texture["chart"], "stock_athletic_top_uv_v1");
        assert_eq!(texture.as_object().unwrap().len(), 2);
        assert_eq!(
            STANDARD.decode(texture["png"].as_str().unwrap()).unwrap(),
            png
        );
        assert_eq!(new, serde_json::from_slice::<Value>(ORIGINAL).unwrap());
        assert_eq!(fs::read(f.root().join(SCENE)).unwrap(), ORIGINAL);
        assert_eq!(fs::read(f.root().join(PNG)).unwrap(), png);
        assert_eq!(fs::read_dir(f.root()).unwrap().count(), 3);

        reply_error(f.invoke(SCENE, PNG, OUT), "output_conflict");
        assert_eq!(fs::read(f.root().join(OUT)).unwrap(), committed);
        let portable = f.root().join("portable");
        fs::create_dir(&portable).unwrap();
        let moved = "portable/только проект.scene.json";
        fs::rename(f.root().join(OUT), f.root().join(moved)).unwrap();
        fs::remove_file(f.root().join(PNG)).unwrap();
        // The real CLI validates and decodes the reopened embedded atlas
        // before reporting that this project cannot accept a second one.
        reply_error(
            f.invoke(moved, PNG, "portable/unwanted.scene.json"),
            "stock_top_texture_exists",
        );
        assert_eq!(fs::read(f.root().join(moved)).unwrap(), committed);
        assert_eq!(fs::read_dir(portable).unwrap().count(), 1);
        f.no_temps();
    }
}

#[test]
fn command_rejects_near_miss_dimensions_and_late_transparency() {
    let f = Fixture::new();
    for (width, height, alpha) in [
        (64, 128, None),
        (128, 256, None),
        (256, 128, None),
        (127, 127, None),
        (255, 255, None),
        (257, 257, None),
        (128, 128, Some(254)),
        (256, 256, Some(254)),
    ] {
        let bad = sample_dimensions(width, height, alpha);
        fs::write(f.root().join(PNG), &bad).unwrap();
        let err = reply_error(f.invoke(SCENE, PNG, OUT), "unsupported_stock_top_texture");
        let path = if alpha.is_some() {
            "stock_athletic_top.texture.png"
        } else {
            "--png"
        };
        assert_eq!(err["error"]["path"], path);
        assert!(!f.root().join(OUT).exists());
        assert_eq!(fs::read(f.root().join(PNG)).unwrap(), bad);
    }
    assert_eq!(fs::read(f.root().join(SCENE)).unwrap(), ORIGINAL);
    assert_eq!(fs::read_dir(f.root()).unwrap().count(), 2);
    f.no_temps();
}

#[test]
fn command_limits_the_larger_read_to_exact_256_and_caps_it_at_272_kib() {
    let f = Fixture::new();
    for (edge, cap) in [(64, 256 * 1024), (128, 256 * 1024), (256, 272 * 1024)] {
        let over = pad_png_to(sample(edge, Some(255)), cap + 1);
        fs::write(f.root().join(PNG), &over).unwrap();
        let err = reply_error(f.invoke(SCENE, PNG, OUT), "input_too_large");
        assert_eq!(err["error"]["path"], "--png");
        assert!(!f.root().join(OUT).exists());
        assert_eq!(fs::read(f.root().join(PNG)).unwrap(), over);
    }
    assert_eq!(fs::read(f.root().join(SCENE)).unwrap(), ORIGINAL);
    assert_eq!(fs::read_dir(f.root()).unwrap().count(), 2);
    f.no_temps();
}

#[cfg(target_os = "linux")]
#[test]
fn command_rejects_out_aliases_and_unsafe_local_inputs_without_side_effects() {
    let f = Fixture::new();
    let original_png = fs::read(f.root().join(PNG)).unwrap();
    reply_error(f.invoke(SCENE, PNG, SCENE), "output_conflict");
    fs::write(f.root().join(OUT), b"do not clobber").unwrap();
    reply_error(f.invoke(SCENE, PNG, OUT), "output_conflict");
    assert_eq!(fs::read(f.root().join(OUT)).unwrap(), b"do not clobber");

    symlink("missing-target", f.root().join("dangling.scene.json")).unwrap();
    reply_error(
        f.invoke(SCENE, PNG, "dangling.scene.json"),
        "output_conflict",
    );
    assert!(fs::symlink_metadata(f.root().join("dangling.scene.json"))
        .unwrap()
        .file_type()
        .is_symlink());
    fs::hard_link(f.root().join(SCENE), f.root().join("alias.scene.json")).unwrap();
    reply_error(f.invoke(SCENE, PNG, "alias.scene.json"), "output_conflict");
    fs::remove_file(f.root().join("alias.scene.json")).unwrap();

    let fresh = "never-produced.scene.json";
    symlink(PNG, f.root().join("soft.png")).unwrap();
    reply_error(f.invoke(SCENE, "soft.png", fresh), "input_file_type");
    fs::hard_link(f.root().join(PNG), f.root().join("hard.png")).unwrap();
    reply_error(f.invoke(SCENE, "hard.png", fresh), "input_file_type");
    fs::remove_file(f.root().join("hard.png")).unwrap();
    fs::create_dir(f.root().join("directory.png")).unwrap();
    reply_error(f.invoke(SCENE, "directory.png", fresh), "input_file_type");
    unsafe extern "C" {
        fn mkfifo(path: *const c_char, mode: c_uint) -> c_int;
    }
    let fifo = CString::new(f.root().join("not-an-image.png").as_os_str().as_bytes()).unwrap();
    // SAFETY: private fixture path, a live nul-terminated string and a
    // conventional Linux mode. The CLI rejects it before any data read.
    assert_eq!(unsafe { mkfifo(fifo.as_ptr(), 0o600) }, 0);
    reply_error(
        f.invoke(SCENE, "not-an-image.png", fresh),
        "input_file_type",
    );
    symlink(".", f.root().join("indirect")).unwrap();
    reply_error(
        f.invoke(SCENE, &format!("indirect/{PNG}"), fresh),
        "local_path",
    );
    reply_error(
        f.invoke(SCENE, PNG, "indirect/unwanted.scene.json"),
        "local_path",
    );
    reply_error(
        f.invoke(SCENE, &format!("indirect/../{PNG}"), fresh),
        "usage",
    );
    reply_error(
        f.invoke(SCENE, "https://example.invalid/a.png", fresh),
        "usage",
    );
    assert_eq!(fs::read(f.root().join(PNG)).unwrap(), original_png);
    assert_eq!(fs::read(f.root().join(SCENE)).unwrap(), ORIGINAL);
    assert!(!f.root().join(fresh).exists());
    assert!(!f.root().join("unwanted.scene.json").exists());
    f.no_temps();
}

#[test]
fn command_rejects_raw_directory_like_terminal_components_before_writing() {
    let f = Fixture::new();
    let scene = format!("{SCENE}/.");
    let png = format!("{PNG}/.");
    for (scene, png, out, flag) in [
        (scene.as_str(), PNG, OUT, "--scene"),
        (SCENE, png.as_str(), OUT, "--png"),
        (SCENE, PNG, "новый результат.scene.json/.", "--out"),
        (SCENE, PNG, "новый результат.scene.json/./.", "--out"),
        (SCENE, PNG, "новый результат.scene.json//", "--out"),
        (SCENE, PNG, "новый результат.scene.json/..", "--out"),
        (SCENE, PNG, ".", "--out"),
    ] {
        let error = reply_error(f.invoke(scene, png, out), "usage");
        assert_eq!(error["error"]["path"], flag);
        assert!(
            !f.root().join(OUT).exists(),
            "created a normalized destination"
        );
    }
    assert_eq!(fs::read(f.root().join(SCENE)).unwrap(), ORIGINAL);
    assert_eq!(fs::read(f.root().join(PNG)).unwrap(), sample(64, None));
    assert_eq!(fs::read_dir(f.root()).unwrap().count(), 2);
    f.no_temps();
}

#[test]
fn command_checks_committed_owner_then_rejects_unusable_png_profiles_before_writing() {
    let f = Fixture::new();
    for flags in [
        vec!["--scene", SCENE, "--png", PNG],
        vec!["--scene", SCENE, "--png", PNG, "--out", OUT, "--png", PNG],
        vec!["--scene", SCENE, "--png", PNG, "--out", OUT, "--asset", PNG],
    ] {
        reply_error(
            f.command()
                .arg("stock-top-texture")
                .args(flags)
                .output()
                .unwrap(),
            "usage",
        );
    }

    let mut bare: Value = serde_json::from_slice(ORIGINAL).unwrap();
    bare.as_object_mut()
        .unwrap()
        .remove("stock_athletic_top")
        .unwrap();
    fs::write(
        f.root().join("bare.json"),
        serde_json::to_vec(&bare).unwrap(),
    )
    .unwrap();
    // No owner: the missing PNG must not have been opened.
    let no_owner = reply_error(f.invoke("bare.json", "missing.png", OUT), "stock_top_owner");
    assert_eq!(no_owner["error"]["path"], "stock_athletic_top");

    let mut corrupt = sample(64, Some(255));
    let last = corrupt.last_mut().unwrap();
    *last ^= 1;
    for (bad, expected) in [
        (sample(32, None), "unsupported_stock_top_texture"),
        (sample(64, Some(254)), "unsupported_stock_top_texture"),
        (corrupt, "invalid_stock_top_texture"),
        (vec![0; 256 * 1024 + 1], "input_too_large"),
    ] {
        fs::write(f.root().join("bad.png"), bad).unwrap();
        reply_error(f.invoke(SCENE, "bad.png", OUT), expected);
        assert!(!f.root().join(OUT).exists());
    }
    assert_eq!(fs::read(f.root().join(SCENE)).unwrap(), ORIGINAL);
    assert_eq!(fs::read(f.root().join(PNG)).unwrap(), sample(64, None));
    f.no_temps();
}

#[cfg(target_os = "windows")]
#[test]
fn checked_ntfs_attachment_keeps_hard_links_and_refuses_win32_alias_spellings() {
    let f = Fixture::new();
    let png = fs::read(f.root().join(PNG)).unwrap();
    let missing = "never-created.scene.json";
    let at = |reply, code, path| {
        let typed = reply_error(reply, code);
        assert_eq!(typed["error"]["path"], path);
    };
    fs::write(f.root().join(OUT), b"destination already present").unwrap();
    at(f.invoke(SCENE, PNG, OUT), "output_conflict", "--out");
    at(f.invoke(SCENE, PNG, SCENE), "output_conflict", "--out");
    fs::hard_link(
        f.root().join(OUT),
        f.root().join("occupied alias.scene.json"),
    )
    .unwrap();
    at(
        f.invoke(SCENE, PNG, "occupied alias.scene.json"),
        "output_conflict",
        "--out",
    );
    fs::hard_link(f.root().join(SCENE), f.root().join("scene alias.json")).unwrap();
    at(
        f.invoke("scene alias.json", PNG, missing),
        "input_file_type",
        "--scene",
    );
    fs::remove_file(f.root().join("scene alias.json")).unwrap();
    fs::hard_link(f.root().join(PNG), f.root().join("png alias.png")).unwrap();
    at(
        f.invoke(SCENE, "png alias.png", missing),
        "input_file_type",
        "--png",
    );
    fs::remove_file(f.root().join("png alias.png")).unwrap();
    for path in [
        r"\\remote\share\here.png",
        r"\\?\C:\here.png",
        r"C:relative.png",
        r"C:\some\..\here.png",
        r"here:alternate.png",
        r"NUL.png",
    ] {
        at(f.invoke(SCENE, path, missing), "usage", "--png");
    }
    assert_eq!(fs::read(f.root().join(SCENE)).unwrap(), ORIGINAL);
    assert_eq!(fs::read(f.root().join(PNG)).unwrap(), png);
    assert_eq!(
        fs::read(f.root().join(OUT)).unwrap(),
        b"destination already present"
    );
    assert_eq!(
        fs::read(f.root().join("occupied alias.scene.json")).unwrap(),
        b"destination already present"
    );
    assert!(!f.root().join(missing).exists());
    assert_eq!(fs::read_dir(f.root()).unwrap().count(), 4);
    f.no_temps();
}

#[test]
fn committed_bom_scene_reexports_without_the_loose_inputs() {
    let f = Fixture::new();
    let bom = format!(
        "\u{feff}{}",
        std::str::from_utf8(ORIGINAL).unwrap().replace('\n', "\r\n")
    );
    fs::write(f.root().join(SCENE), &bom).unwrap();
    let png = fs::read(f.root().join(PNG)).unwrap();
    let receipt = f.invoke(SCENE, PNG, OUT);
    assert!(
        receipt.status.success(),
        "{}",
        String::from_utf8_lossy(&receipt.stderr)
    );
    assert_eq!(fs::read(f.root().join(SCENE)).unwrap(), bom.as_bytes());
    assert_eq!(fs::read(f.root().join(PNG)).unwrap(), png);
    let mut independent: Value = serde_json::from_slice(ORIGINAL).unwrap();
    independent["stock_athletic_top"]["texture"] = serde_json::json!({
        "chart":"stock_athletic_top_uv_v1", "png":STANDARD.encode(&png),
    });
    let docs = ["reference.scene.json", "sole copy 画/preserved.scene.json"];
    fs::write(
        f.root().join(docs[0]),
        serde_json::to_vec(&independent).unwrap(),
    )
    .unwrap();
    fs::create_dir(f.root().join("sole copy 画")).unwrap();
    fs::rename(f.root().join(OUT), f.root().join(docs[1])).unwrap();
    fs::remove_file(f.root().join(PNG)).unwrap();
    fs::remove_file(f.root().join(SCENE)).unwrap();
    let readback: Value =
        serde_json::from_slice(&fs::read(f.root().join(docs[1])).unwrap()).unwrap();
    assert_eq!(readback, independent);

    for clip in ["walk", "run"] {
        let mut glbs = Vec::new();
        for (src, out) in docs.into_iter().zip(["reference.glb", "actual.glb"]) {
            let got = f
                .command()
                .args([
                    "export-animation",
                    "--scene",
                    src,
                    "--actor",
                    "adult_manikin",
                    "--clip",
                    clip,
                    "--fps",
                    "60",
                    "--stock-top-textured",
                    "--out",
                    out,
                ])
                .output()
                .unwrap();
            assert!(
                got.status.success(),
                "{}",
                String::from_utf8_lossy(&got.stderr)
            );
            glbs.push(fs::read(f.root().join(out)).unwrap());
            fs::remove_file(f.root().join(out)).unwrap();
        }
        assert_eq!(glbs[0], glbs[1]);
        assert!(glbs[1].windows(png.len()).any(|stored| stored == png));
    }
    assert_eq!(
        fs::read_dir(f.root().join("sole copy 画")).unwrap().count(),
        1
    );
    f.no_temps();
}
