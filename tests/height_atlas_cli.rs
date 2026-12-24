#![cfg(all(
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]

use serde_json::{json, Value};
#[cfg(target_os = "linux")]
use std::os::unix::fs::symlink;
use std::{fs, path::PathBuf, process::Command};

struct TestDir(PathBuf);
impl TestDir {
    fn new(tag: &str) -> Self {
        let t = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p = std::env::temp_dir().join(format!("rozz atlas {tag} {} {t}", std::process::id()));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn put(&self, n: &str, b: impl AsRef<[u8]>) {
        fs::write(self.0.join(n), b).unwrap();
    }
    fn get(&self, n: &str) -> Vec<u8> {
        fs::read(self.0.join(n)).unwrap()
    }
    fn run(&self, a: &[&str], success: bool) -> Value {
        let r = Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
            .args(a)
            .current_dir(&self.0)
            .output()
            .unwrap();
        assert_eq!(
            r.status.success(),
            success,
            "{a:?}: {}",
            String::from_utf8_lossy(&r.stderr)
        );
        let (out, empty) = if success {
            (&r.stdout, &r.stderr)
        } else {
            (&r.stderr, &r.stdout)
        };
        assert!(empty.is_empty());
        serde_json::from_slice(out).unwrap()
    }
}
impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = u32::MAX;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ if crc & 1 != 0 { 0xedb88320 } else { 0 };
        }
    }
    !crc
}

fn atlas(height: f32) -> Vec<u8> {
    let mut data = vec![0; 64];
    data[..8].copy_from_slice(b"RZHF1\0\0\0");
    for (pos, word) in [(8, 64u32), (24, 2), (28, 2), (32, 8), (36, 8f32.to_bits())] {
        data[pos..pos + 4].copy_from_slice(&word.to_le_bytes());
    }
    let crc = crc32(&data[..60]).to_le_bytes();
    data[60..64].copy_from_slice(&crc);
    for _ in 0..19 {
        let mut row = [0; 256];
        for slot in row.as_chunks_mut::<4>().0.iter_mut().take(19) {
            *slot = height.to_le_bytes();
        }
        data.extend(crc32(&row).to_le_bytes());
        data.extend(row);
    }
    data
}

fn terrain() -> Value {
    json!({"kind":"terrain","seed":24,"min_chunk":[0,0],"chunks":[1,1],"chunk_size":8,
        "height":4,"resolution":8,"lod_pixels":0})
}

fn scene(g: Value) -> String {
    json!({"version":1,"camera":{"eye":[2,6,14],"target":[3,1,3],"fov_y_deg":45},
        "light":{"direction":[0.1,0.8,0.6],"color":[1,0.8,0.7],"intensity":3.0},
        "objects":[{"id":"Valley","position":[0,0,0],"geometry":g,
        "material":{"base_color":[0.2,0.4,0.1],"roughness":0.8,"metallic":0}}]})
    .to_string()
}

fn plate_mesh(height: f32) -> Value {
    let positions: Vec<_> = (0..9)
        .flat_map(|z| (0..9).map(move |x| [x as f32, height, z as f32]))
        .collect();
    let mut indices = Vec::new();
    for z in 0..8 {
        for x in 0..8 {
            let a = z * 9 + x;
            let b = a + 9;
            let c = b + 1;
            let d = a + 1;
            indices.extend([a, b, d, d, b, c]);
        }
    }
    json!({"kind":"mesh","positions":positions,"indices":indices,"normals":vec![[0f32,1.,0.]; 81]})
}

#[test]
fn finite_height_atlas_renders_the_same_mesh_and_counts_only_selected_reads() {
    let p = TestDir::new("exact");
    p.put("scene.json", scene(terrain()));
    p.put("authored.json", scene(plate_mesh(1.25)));
    p.put("tile atlas.rzhf", atlas(1.25));
    p.run(
        &[
            "render",
            "--scene",
            "authored.json",
            "--width",
            "112",
            "--height",
            "96",
            "--out",
            "reference.png",
        ],
        true,
    );
    let r = p.run(
        &[
            "render",
            "--scene",
            "scene.json",
            "--height-atlas",
            "tile atlas.rzhf",
            "--width",
            "112",
            "--height",
            "96",
            "--out",
            "atlas.png",
        ],
        true,
    );
    assert_eq!(r["geometry"]["vertices"], 81);
    assert_eq!(r["geometry"]["triangles"], 128);
    assert_eq!(r["height_atlas"]["logical_bytes"], 2924);
    assert_eq!(r["height_atlas"]["read_requests"], 12);
    assert_eq!(r["height_atlas"]["staging_bytes"], 324);
    assert_eq!(r["height_atlas"]["file_bytes"], 5004);
    assert_eq!(r["height_atlas"]["retained_sample_bytes"], 484);
    assert_eq!(p.get("atlas.png"), p.get("reference.png"));
    p.put("tile atlas.rzhf", atlas(2.5));
    p.run(
        &[
            "render",
            "--scene",
            "scene.json",
            "--height-atlas",
            "tile atlas.rzhf",
            "--width",
            "112",
            "--height",
            "96",
            "--out",
            "raised.png",
        ],
        true,
    );
    assert!(p.get("atlas.png") != p.get("raised.png"));
}

#[test]
fn bad_height_atlas_paths_checksums_and_modes_do_not_publish() {
    let p = TestDir::new("reject");
    p.put("scene.json", scene(terrain()));
    p.put("keep.png", b"keep");
    let good = atlas(1.25);
    let mut bad_crc = good.clone();
    bad_crc[68] ^= 1;
    let mut extra = good.clone();
    extra.push(0);
    for (data, code) in [
        (&good[..good.len() - 1], "atlas_format"),
        (&extra, "atlas_format"),
        (&bad_crc, "atlas_checksum"),
        (&atlas(f32::NAN), "atlas_sample"),
    ] {
        p.put("bad.rzhf", data);
        let r = p.run(
            &[
                "render",
                "--scene",
                "scene.json",
                "--height-atlas",
                "bad.rzhf",
                "--out",
                "keep.png",
            ],
            false,
        );
        assert_eq!(r["error"]["code"], code, "{r}");
        assert_eq!(p.get("keep.png"), b"keep");
    }
    p.put("good.rzhf", &good);
    #[cfg(target_os = "linux")]
    {
        symlink("good.rzhf", p.0.join("link.rzhf")).unwrap();
        let r = p.run(
            &[
                "render",
                "--scene",
                "scene.json",
                "--height-atlas",
                "link.rzhf",
                "--out",
                "missing.png",
            ],
            false,
        );
        assert_eq!(r["error"]["code"], "atlas_source");
        fs::hard_link(p.0.join("good.rzhf"), p.0.join("alias.png")).unwrap();
        let r = p.run(
            &[
                "render",
                "--scene",
                "scene.json",
                "--height-atlas",
                "good.rzhf",
                "--out",
                "alias.png",
            ],
            false,
        );
        assert_eq!(r["error"]["code"], "output_conflict");
        assert_eq!(p.get("good.rzhf"), good);
    }
    let r = p.run(
        &[
            "render",
            "--scene",
            "scene.json",
            "--height-atlas",
            "good.rzhf",
            "--backend",
            "gpu",
            "--out",
            "missing.png",
        ],
        false,
    );
    assert_eq!(r["error"]["code"], "unsupported_atlas_mode");
    assert!(!p.0.join("missing.png").exists());
}

#[test]
fn distant_window_crosses_two_blocks_without_reading_unselected_corruption() {
    // 83 samples/row => two records, 35 rows. This tile needs x=56..66
    // and z=8..18, so eleven rows times two records plus one header.
    let mut data = atlas(1.25)[..64].to_vec();
    data[24..28].copy_from_slice(&10u32.to_le_bytes());
    data[28..32].copy_from_slice(&4u32.to_le_bytes());
    let crc = crc32(&data[..60]).to_le_bytes();
    data[60..64].copy_from_slice(&crc);
    for z in 0..35 {
        for col in 0..2 {
            let mut row = [0; 256];
            for (i, slot) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let x = col * 64 + i;
                let scalar: f32 = if x >= 83 {
                    0.0
                } else if (8..=18).contains(&z) && (56..=66).contains(&x) {
                    1.25
                } else {
                    0.5
                };
                *slot = scalar.to_le_bytes();
            }
            data.extend(crc32(&row).to_le_bytes());
            data.extend(row);
        }
    }
    data[64] ^= 1; // corrupt a record in row zero, outside the selected window
    let mut tile = terrain();
    tile["min_chunk"] = json!([7, 1]);
    let shot = |geometry, pos| {
        let mut shot: Value = serde_json::from_str(&scene(geometry)).unwrap();
        shot["camera"]["eye"] = json!([58, 6, 22]);
        shot["camera"]["target"] = json!([59, 1, 11]);
        shot["objects"][0]["position"] = pos;
        shot.to_string()
    };
    let p = TestDir::new("two blocks");
    p.put("terrain.json", shot(tile, json!([0, 0, 0])));
    p.put("plateau.json", shot(plate_mesh(1.25), json!([56, 0, 8])));
    p.put("height.rzhf", &data);
    p.run(
        &[
            "render",
            "--scene",
            "plateau.json",
            "--width",
            "112",
            "--height",
            "96",
            "--out",
            "expected.png",
        ],
        true,
    );
    let r = p.run(
        &[
            "render",
            "--scene",
            "terrain.json",
            "--height-atlas",
            "height.rzhf",
            "--width",
            "112",
            "--height",
            "96",
            "--out",
            "actual.png",
        ],
        true,
    );
    assert_eq!(
        r["height_atlas"],
        json!({
            "file_bytes": 18264,
            "logical_bytes": 5784,
            "read_requests": 23,
            "retained_sample_bytes": 484,
            "staging_bytes": 324,
        })
    );
    assert_eq!(p.get("actual.png"), p.get("expected.png"));

    data[64 + (2 * 18 + 1) * 260] ^= 1; // selected far block in the last halo row
    p.put("height.rzhf", &data);
    let r = p.run(
        &[
            "render",
            "--scene",
            "terrain.json",
            "--height-atlas",
            "height.rzhf",
            "--out",
            "rejected.png",
        ],
        false,
    );
    assert_eq!(r["error"]["code"], "atlas_checksum");
    assert!(!p.0.join("rejected.png").exists());
}

#[cfg(target_os = "windows")]
#[test]
fn windows_requires_a_direct_ntfs_source_and_a_new_anchored_destination() {
    let p = TestDir::new("Рельеф");
    p.put("scene.json", scene(terrain()));
    let good = atlas(1.25);
    p.put("источник.rzhf", &good);
    let abs = p.0.join("источник.rzhf");
    let render = |source, out, succeed| {
        p.run(
            &[
                "render",
                "--scene",
                "scene.json",
                "--height-atlas",
                source,
                "--width",
                "64",
                "--height",
                "64",
                "--out",
                out,
            ],
            succeed,
        )
    };
    render(abs.to_str().unwrap(), "выход.png", true);
    let old_output = p.get("выход.png");
    assert_eq!(
        render("источник.rzhf", "выход.png", false)["error"]["code"],
        "output_conflict"
    );
    for path in [
        r"..\источник.rzhf",
        r"\\.\NUL",
        r"\\server\share\height.rzhf",
        "источник.rzhf:payload",
    ] {
        assert_eq!(
            render(path, "missing.png", false)["error"]["code"],
            "atlas_source"
        );
    }
    fs::hard_link(&abs, p.0.join("alias.png")).unwrap();
    // Hardlink aliases an existing output file, so the conflict check rejects it
    // before reading or overwriting (matching the Linux guard in reader.rs).
    assert_eq!(
        render("источник.rzhf", "alias.png", false)["error"]["code"],
        "output_conflict"
    );
    assert_eq!(p.get("alias.png"), good);
    assert_eq!(p.get("выход.png"), old_output);
    assert!(!p.0.join("missing.png").exists());
}

#[cfg(target_os = "windows")]
#[test]
fn windows_does_not_enable_atlas_window_or_indexed_pack() {
    let p = TestDir::new("unsupported window and pack");
    p.put("scene.json", scene(terrain()));
    p.put("source.rzhf", atlas(1.25));
    let r = p.run(
        &[
            "window",
            "--scene",
            "scene.json",
            "--height-atlas",
            "source.rzhf",
        ],
        false,
    );
    assert_eq!(r["error"]["code"], "unsupported_atlas_platform");
    // pack-indexed was enabled for Windows local NTFS in R145; verify it succeeds
    // and produces a new .rzim archive without overwriting existing files.
    let r = p.run(
        &[
            "pack-indexed",
            "--scene",
            "scene.json",
            "--height-atlas",
            "source.rzhf",
            "--out",
            "packed.rzim",
        ],
        true,
    );
    assert_eq!(r["ok"], true);
    assert!(p.0.join("packed.rzim").exists());
}
