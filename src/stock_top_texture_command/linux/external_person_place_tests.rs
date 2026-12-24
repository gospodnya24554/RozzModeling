//! Planned test-only capture of actual combined output, and late publication races.
use super::*;
use std::path::PathBuf;
use std::{fs::File, io::BufWriter};

fn env_path(name: &str) -> PathBuf {
    std::env::var_os(name)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("missing {name}"))
}

fn flags(asset: &Path, scene: &Path, atlas: &Path, out: &Path) -> Vec<String> {
    [
        "--asset",
        asset.to_str().unwrap(),
        "--scene",
        scene.to_str().unwrap(),
        "--height-atlas",
        atlas.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
    ]
    .map(str::to_owned)
    .to_vec()
}

fn new_writer(path: &Path) -> std::io::Result<BufWriter<File>> {
    File::options()
        .create_new(true)
        .write(true)
        .open(path)
        .map(BufWriter::new)
}

/// Byte witnesses are stream-written in CPU ownership order, not serialized
/// via a second Scene or copied into a second renderer.
fn capture(
    folder: &Path,
    i: usize,
    world: &crate::scene::Generated,
    rgb: &[u8],
    depth: &[f32],
) -> Result<()> {
    let save = || -> std::io::Result<()> {
        let slug = format!("frame-{i:02}");
        let mut f = new_writer(&folder.join(format!("{slug}.rgb8")))?;
        f.write_all(rgb)?;
        f.flush()?;
        let mut d = new_writer(&folder.join(format!("{slug}.depth-f32le")))?;
        for v in depth {
            d.write_all(&v.to_le_bytes())?;
        }
        d.flush()?;

        let mut x = new_writer(&folder.join(format!("{slug}.world")))?;
        x.write_all(b"RZPW1\0\0\0")?;
        x.write_all(&(world.meshes.len() as u32).to_le_bytes())?;
        for m in &world.meshes {
            x.write_all(&(m.vertices.len() as u32).to_le_bytes())?;
            x.write_all(&(m.indices.len() as u32).to_le_bytes())?;
            let role = u32::from(m.double_sided) | (u32::from(m.vertex_rgb.is_some()) << 1);
            x.write_all(&role.to_le_bytes())?;
            for v in m
                .material
                .base_color
                .to_array()
                .into_iter()
                .chain([m.material.roughness, m.material.metallic])
            {
                x.write_all(&v.to_le_bytes())?;
            }
            for (j, v) in m.vertices.iter().enumerate() {
                for p in v.position.to_array().into_iter().chain(v.normal.to_array()) {
                    x.write_all(&p.to_le_bytes())?;
                }
                if let Some(rgb) = &m.vertex_rgb {
                    for l in rgb[j].to_array() {
                        x.write_all(&l.to_le_bytes())?;
                    }
                }
            }
            for k in &m.indices {
                x.write_all(&k.to_le_bytes())?;
            }
        }
        x.flush()
    };
    save().map_err(|why| error("person_place_test_io", "witness", why))
}

#[test]
#[ignore = "uses the pinned external R2 Bo and authored corridor, and a fresh raw output directory"]
fn laboratory_r131_person_place_actual_native_buffers() {
    let asset = env_path("ROZZ_R131_BO");
    let scene = env_path("ROZZ_R131_SHOT");
    let atlas = env_path("ROZZ_R131_ATLAS");
    let out = env_path("ROZZ_R131_CAPTURE");
    std::fs::create_dir(&out).unwrap();
    let apng = out.join("walk.png");
    let args = flags(&asset, &scene, &atlas, &apng);
    let mut draws = 0;
    let mut observe = |i: usize, world: &crate::scene::Generated, rgb: &[u8], depth: &[f32]| {
        assert_eq!(i, draws);
        assert_eq!(world.meshes.len(), 48);
        assert_eq!((rgb.len(), depth.len()), (640 * 360 * 3, 640 * 360));
        assert!(depth.iter().any(|d| d.is_finite() && *d > 0.0));
        draws += 1;
        capture(&out, i, world, rgb, depth)
    };
    let (receipt, reads) =
        place::capture_reads(&atlas, || run_with(&args, || Ok(()), Some(&mut observe)));
    let receipt = receipt.unwrap();
    assert_eq!(reads.len(), 105);
    assert_eq!([reads[0], reads[1], reads[72]], [[0, 64]; 3]);
    assert_eq!(reads[73..].iter().filter(|r| r[1] == 260).count(), 32);
    std::fs::write(
        out.join("actual-positioned-reads.json"),
        serde_json::to_vec(&reads).unwrap(),
    )
    .unwrap();
    assert_eq!(draws, 29);
    std::fs::write(out.join("receipt.json"), receipt).unwrap();
}

#[test]
#[ignore = "uses copies of the pinned fixtures; exercises real late same-byte inode changes"]
fn laboratory_r131_person_place_all_three_pins_and_destination_are_guarded_at_publish() {
    let src = [
        env_path("ROZZ_R131_BO"),
        env_path("ROZZ_R131_SHOT"),
        env_path("ROZZ_R131_ATLAS"),
    ];
    let d = env_path("ROZZ_R131_RACES");
    std::fs::create_dir(&d).unwrap();
    let p = [
        d.join("actor.glb"),
        d.join("shot.json"),
        d.join("atlas.rzhf"),
    ];
    for (a, b) in src.iter().zip(&p) {
        std::fs::copy(a, b).unwrap();
    }
    for (i, pin) in p.iter().enumerate() {
        let replacement = d.join(format!("same-bytes-new-inode-{i}"));
        std::fs::copy(pin, &replacement).unwrap();
        let out = d.join(format!("not-published-{i}.png"));
        let args = flags(&p[0], &p[1], &p[2], &out);
        let got = run_with(
            &args,
            || {
                std::fs::rename(&replacement, pin).unwrap();
                Ok(())
            },
            None,
        )
        .unwrap_err();
        assert!(
            matches!(got.code, "input_changed" | "atlas_changed"),
            "{got}"
        );
        assert!(!out.exists());
    }
    let out = d.join("competing-finished.png");
    let got = run_with(
        &flags(&p[0], &p[1], &p[2], &out),
        || {
            std::fs::write(&out, b"late writer").unwrap();
            Ok(())
        },
        None,
    )
    .unwrap_err();
    assert_eq!(got.code, "output_conflict");
    assert_eq!(std::fs::read(out).unwrap(), b"late writer");
}

fn indoor_flags(asset: &Path, shot: &Path, out: &Path) -> Vec<String> {
    [
        "--asset",
        asset.to_str().unwrap(),
        "--interior-shot",
        shot.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
    ]
    .map(str::to_owned)
    .to_vec()
}

#[test]
#[ignore = "uses the external pinned R2 Bo and indoor authored shot"]
fn laboratory_r132_person_place_indoor_native_buffers() {
    let asset = env_path("ROZZ_R132_BO");
    let shot = env_path("ROZZ_R132_SHOT");
    let out = env_path("ROZZ_R132_CAPTURE");
    std::fs::create_dir(&out).unwrap();
    let apng = out.join("walk.png");
    let args = indoor_flags(&asset, &shot, &apng);
    let mut draws = 0;
    let mut observe = |i: usize, world: &Generated, rgb: &[u8], depth: &[f32]| {
        assert_eq!(i, draws);
        assert_eq!(world.meshes.len(), 59); // actual frozen 19 room + 40 actor
        assert_eq!((rgb.len(), depth.len()), (640 * 360 * 3, 640 * 360));
        assert!(depth.iter().any(|d| d.is_finite() && *d > 0.));
        draws += 1;
        capture(&out, i, world, rgb, depth)
    };
    let (result, reads) =
        place::capture_all_reads(|| run_with(&args, || Ok(()), Some(&mut observe)));
    let receipt = result.unwrap();
    assert!(reads.is_empty()); // existing actual RZHF1 positioned reader; not syscall tracing
    std::fs::write(
        out.join("actual-positioned-reads.json"),
        serde_json::to_vec(&reads).unwrap(),
    )
    .unwrap();
    assert_eq!(draws, 29);
    std::fs::write(out.join("receipt.json"), receipt).unwrap();
}

#[test]
#[ignore = "uses copied pinned fixtures and races real late publication"]
fn laboratory_r132_person_place_indoor_pins_and_destination_are_guarded() {
    let src = [env_path("ROZZ_R132_BO"), env_path("ROZZ_R132_SHOT")];
    let room = env_path("ROZZ_R132_RACES");
    std::fs::create_dir(&room).unwrap();
    let p = [room.join("actor.glb"), room.join("shot.json")];
    for (a, b) in src.iter().zip(&p) {
        std::fs::copy(a, b).unwrap();
    }
    for (i, pin) in p.iter().enumerate() {
        let replacement = room.join(format!("same-bytes-new-inode-{i}"));
        std::fs::copy(pin, &replacement).unwrap();
        let out = room.join(format!("not-published-{i}.png"));
        let err = run_with(
            &indoor_flags(&p[0], &p[1], &out),
            || {
                std::fs::rename(&replacement, pin).unwrap();
                Ok(())
            },
            None,
        )
        .unwrap_err();
        assert_eq!(err.code, "input_changed");
        assert!(!out.exists());
    }
    let out = room.join("competing-finished.png");
    let err = run_with(
        &indoor_flags(&p[0], &p[1], &out),
        || {
            std::fs::write(&out, b"late writer").unwrap();
            Ok(())
        },
        None,
    )
    .unwrap_err();
    assert_eq!(err.code, "output_conflict");
    assert_eq!(std::fs::read(out).unwrap(), b"late writer");
}
