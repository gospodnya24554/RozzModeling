use super::*;
use serde_json::json;
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};
static SERIAL: AtomicU64 = AtomicU64::new(0);

struct Fixture(PathBuf);
impl Fixture {
    fn new(n: u32) -> Self {
        let p = std::env::temp_dir().join(format!(
            "rozz-rzhf-view-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        let ext = [12u32, 8];
        let min = [-4i32, -3];
        let size = 1.1f32;
        let (cols, rows) = (ext[0] * n + 3, ext[1] * n + 3);
        let mut bytes = vec![0u8; 64];
        bytes[..8].copy_from_slice(b"RZHF1\0\0\0");
        for (i, v) in [
            64u32,
            0,
            min[0] as u32,
            min[1] as u32,
            ext[0],
            ext[1],
            n,
            size.to_bits(),
        ]
        .into_iter()
        .enumerate()
        {
            bytes[8 + 4 * i..12 + 4 * i].copy_from_slice(&v.to_le_bytes());
        }
        let crc = crc32fast::hash(&bytes[..60]);
        bytes[60..64].copy_from_slice(&crc.to_le_bytes());
        for z in 0..rows {
            for b in (0..cols).step_by(64) {
                let mut block = [0u8; 256];
                for x in b..(b + 64).min(cols) {
                    let ix = x as i32 + min[0] * n as i32 - 1;
                    let iz = z as i32 + min[1] * n as i32 - 1;
                    let h = (ix * 3 + iz * 7).rem_euclid(19) as f32 / 256.
                        + (24 - (ix + 5).abs() - (iz - 3).abs()).max(0) as f32 / 64.;
                    let i = 4 * (x - b) as usize;
                    block[i..i + 4].copy_from_slice(&h.to_le_bytes());
                }
                bytes.extend_from_slice(&crc32fast::hash(&block).to_le_bytes());
                bytes.extend_from_slice(&block);
            }
        }
        fs::write(p.join("atlas.rzhf"), bytes).unwrap();
        let s = json!({"version":1,"camera":{"eye":[-1.6,2.,2.8],"target":[-1.45,0.2,-0.75],"fov_y_deg":47.},
            "light":{"direction":[-0.537,0.94,0.31],"color":[1.,0.94,0.89],"intensity":3.},
            "objects":[{"id":"authored","position":[0.1,0.,-0.3],
            "geometry":{"kind":"terrain","seed":382,"min_chunk":[-2,-1],"chunks":[4,3],"chunk_size":size,"height":3.,"resolution":n,"lod_pixels":0.},
            "material":{"base_color":[0.2,0.6,0.3],"roughness":0.7,"metallic":0.}}]});
        fs::write(p.join("terrain.json"), serde_json::to_vec(&s).unwrap()).unwrap();
        Self(p)
    }
    fn paths(&self) -> (PathBuf, PathBuf) {
        (self.0.join("terrain.json"), self.0.join("atlas.rzhf"))
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn translated(home: Camera, x: f32, z: f32) -> Camera {
    let t = Vec3::new(x, home.target.y, z);
    Camera {
        target: t,
        eye: home.eye + (t - home.target),
        ..home
    }
}

#[test]
fn owns_native_f32_lower_upper_and_internal_edges_with_one_ulp_neighbors() {
    for n in [8, 16] {
        let f = Fixture::new(n);
        let (sp, ap) = f.paths();
        let view = Viewport::open(&sp, &ap).unwrap();
        let at = |x, z| view.region.packet([x, z]).map(|p| (p.min, p.chunks));
        // Independent spelling of the world position actually emitted for a lattice vertex.
        let edge = |origin: f32, tile: i32| origin + (tile * n as i32) as f32 * (1.1f32 / n as f32);
        let x = edge(0.1, -2);
        let z = edge(-0.3, -1);
        assert_eq!(f64::from(x), -2.1000001430511475);
        assert_eq!(at(x, z).unwrap(), ([-2, -1], [2, 2]));
        for (axis, first, last, origin) in [(0, -2, 2, 0.1), (1, -1, 2, -0.3)] {
            let at_value = |v| {
                let mut p = [x, z];
                p[axis] = v;
                view.region.packet(p).map(|p| p.min[axis])
            };
            for tile in first..=last {
                let e = edge(origin, tile);
                if tile > first {
                    assert_eq!(at_value(e.next_down()).unwrap(), tile - 1);
                } else {
                    assert_eq!(
                        at_value(e.next_down()).unwrap_err().code,
                        "atlas_view_bounds"
                    );
                }
                if tile < last {
                    assert_eq!(at_value(e).unwrap(), tile);
                    assert_eq!(at_value(e.next_up()).unwrap(), tile);
                } else {
                    assert_eq!(at_value(e).unwrap_err().code, "atlas_view_bounds");
                    assert_eq!(at_value(e.next_up()).unwrap_err().code, "atlas_view_bounds");
                }
            }
        }
        assert_eq!(
            at(edge(0.1, 2).next_down(), edge(-0.3, 2).next_down()).unwrap(),
            ([1, 1], [1, 1])
        );
        assert!(at(f32::NAN, z).is_err());
        assert!(at(x, f32::INFINITY).is_err());
    }
    // Never hand ownership to a zero-width or nonfinite lattice interval.
    assert!(Axis::new(-1, [1., 1., 2.]).is_err());
    assert!(Axis::new(-1, [0., 1., f32::INFINITY]).is_err());
    assert!(Axis::new(-1, [0., 2., 1.]).is_err());
}

#[test]
fn ownership_borders_are_the_emitted_vertices_and_adjacent_halos_match_bitwise() {
    // Independent check against the actual complete native mesh, not the
    // ownership helper: find emitted extremal rows and compare P/N words.
    for n in [8, 16] {
        let f = Fixture::new(n);
        let (sp, ap) = f.paths();
        let v = Viewport::open(&sp, &ap).unwrap();
        let (world, _) =
            crate::height_atlas::render_world(&v.scene, &ap, &f.0.join("unused.png")).unwrap();
        let [nx, nz] = [4usize, 3];
        let edge = |mesh: &crate::scene::Mesh, a: usize, high: bool| {
            let k = [0, 2][a];
            let line = mesh
                .vertices
                .iter()
                .map(|p| p.position[k])
                .reduce(if high { f32::max } else { f32::min })
                .unwrap();
            let mut rows: Vec<_> = mesh
                .vertices
                .iter()
                .filter(|p| p.position[k].to_bits() == line.to_bits())
                .map(|p| {
                    (
                        p.position.to_array().map(f32::to_bits),
                        p.normal.to_array().map(f32::to_bits),
                    )
                })
                .collect();
            rows.sort_unstable();
            (line, rows)
        };
        let mut pairs = 0usize;
        for z in 0..nz {
            for x in 0..nx {
                let id = z * nx + x;
                let mesh = &world.meshes[id];
                for (a, ordinal, past, stride) in [(0, x, nx, 1), (1, z, nz, nx)] {
                    let (lo, lower) = edge(mesh, a, false);
                    let (hi, upper) = edge(mesh, a, true);
                    assert_eq!(v.region.axis[a].borders[ordinal].to_bits(), lo.to_bits());
                    assert_eq!(
                        v.region.axis[a].borders[ordinal + 1].to_bits(),
                        hi.to_bits()
                    );
                    assert_eq!(lower.len(), n as usize + 1);
                    assert_eq!(upper.len(), n as usize + 1);
                    if ordinal + 1 < past {
                        let (next, adjacent) = edge(&world.meshes[id + stride], a, false);
                        assert_eq!(hi.to_bits(), next.to_bits());
                        assert_eq!(upper, adjacent);
                        pairs += adjacent.len();
                    }
                }
            }
        }
        assert_eq!(pairs, 17 * (n as usize + 1));
    }
}

#[test]
fn descriptors_and_atlases_are_distinct_open_regular_sources_and_the_full_region_must_fit() {
    use std::os::unix::fs::symlink;
    let f = Fixture::new(8);
    let (sp, ap) = f.paths();
    let alias = f.0.join("same.rzhf");
    fs::hard_link(&sp, &alias).unwrap();
    assert_eq!(
        Viewport::open(&sp, &alias).err().unwrap().code,
        "atlas_view_alias"
    );
    let link = f.0.join("link.rzhf");
    symlink(&ap, &link).unwrap();
    assert_eq!(
        Viewport::open(&sp, &link).err().unwrap().code,
        "atlas_source"
    );
    let descriptor_link = f.0.join("link.json");
    symlink(&sp, &descriptor_link).unwrap();
    assert_eq!(
        Viewport::open(&descriptor_link, &ap).err().unwrap().code,
        "atlas_view_source"
    );
    // The target itself would fit the atlas, but not the complete saved extent.
    let mut scene: serde_json::Value = serde_json::from_slice(&fs::read(&sp).unwrap()).unwrap();
    scene["objects"][0]["geometry"]["chunks"] = json!([11, 3]);
    fs::write(&sp, serde_json::to_vec(&scene).unwrap()).unwrap();
    assert_eq!(Viewport::open(&sp, &ap).err().unwrap().code, "atlas_window");
}
fn exact_frames(n: u32, proof: Option<&Path>) {
    let f = Fixture::new(n);
    let (sp, ap) = f.paths();
    let mut view = Viewport::open(&sp, &ap).unwrap();
    let scene: Scene = serde_json::from_slice(&fs::read(&sp).unwrap()).unwrap();
    // Specified camera targets and packet answers, not derived from the session's resolution.
    let seam = 0.1f32 + (-16f32) * (1.1f32 / 16.);
    let cases = [
        (scene.camera, [-2, -1], [2, 2]),
        (
            translated(scene.camera, seam.next_down(), -0.32),
            [-2, -1],
            [2, 2],
        ),
        (translated(scene.camera, seam, -0.3), [-1, 0], [2, 2]),
        (translated(scene.camera, 0.1, 0.1), [0, 0], [2, 2]),
        (translated(scene.camera, 1.35, 1.1), [1, 1], [1, 1]),
        (translated(scene.camera, 1.35, 0.1), [1, 0], [1, 2]),
    ];
    if let Some(dir) = proof {
        fs::create_dir_all(dir).unwrap();
        fs::copy(&ap, dir.join("atlas.rzhf")).unwrap();
        fs::copy(&sp, dir.join("full.json")).unwrap();
    }
    for (i, (camera, min, chunks)) in cases.into_iter().enumerate() {
        view.stage(camera).unwrap();
        view.present(|rgb| {
            assert_eq!(rgb.len(), (WIDTH * HEIGHT) as usize);
            Ok(())
        })
        .unwrap();
        let frame = view.current.as_ref().unwrap();
        assert_eq!(frame.camera, camera);
        assert_eq!(frame.packet.min, min);
        assert_eq!(frame.packet.chunks, chunks);
        let mut cropped = scene.clone();
        cropped.camera = camera;
        let Geometry::Terrain(t) = &mut cropped.objects[0].geometry else {
            unreachable!()
        };
        t.min_chunk = min;
        t.chunks = chunks;
        let (world, stats) =
            crate::height_atlas::render_world(&cropped, &ap, &f.0.join("unused.png")).unwrap();
        assert_eq!(world.meshes.len(), (chunks[0] * chunks[1]) as usize);
        // Logical source demand may shrink, but the native height sample
        // buffer and selected raster/tessellation stay exactly the same.
        assert_eq!(frame.stats.file_bytes, stats.file_bytes);
        assert_eq!(
            frame.stats.retained_sample_bytes,
            stats.retained_sample_bytes
        );
        assert!(frame.stats.logical_bytes <= stats.logical_bytes);
        assert!(stats.logical_bytes < (stats.file_bytes as usize));
        let mut expected = Renderer::new();
        expected.enable_replay_phases();
        expected.render(&world, &camera, WIDTH, HEIGHT).unwrap();
        assert!(frame.rgb == expected.pixels());
        let depth = expected.replay_frame().1;
        assert!(depth.iter().any(|d| *d > 0.0));
        assert!(depth
            .iter()
            .map(|d| d.to_bits())
            .eq(frame.depth.iter().map(|d| d.to_bits())));
        if let Some(dir) = proof {
            fs::write(
                dir.join(format!("{i}.json")),
                serde_json::to_vec(&cropped).unwrap(),
            )
            .unwrap();
            let rgb: Vec<u8> = frame
                .rgb
                .iter()
                .flat_map(|c| [(c >> 16) as u8, (c >> 8) as u8, *c as u8])
                .collect();
            let depth: Vec<u8> = frame.depth.iter().flat_map(|d| d.to_le_bytes()).collect();
            fs::write(dir.join(format!("{i}.rgb")), rgb).unwrap();
            fs::write(dir.join(format!("{i}.depth")), depth).unwrap();
        }
    }
}

#[test]
fn two_resolutions_match_bounded_reference_color_and_depth() {
    exact_frames(8, None);
    exact_frames(16, None);
}

#[test]
#[ignore = "explicit frozen-R127 replay; use a new output directory"]
fn write_height_view_reference_inputs() {
    let root =
        PathBuf::from(std::env::var_os("ROZZ_HEIGHT_VIEW_PROOF").expect("new proof directory"));
    fs::create_dir(&root).unwrap();
    for n in [8, 16] {
        exact_frames(n, Some(&root.join(format!("n{n}"))));
    }
}

fn signature(view: &Viewport<'_>) -> (Camera, Packet, Vec<u32>, Vec<u32>) {
    let f = view.current.as_ref().unwrap();
    (
        f.camera,
        f.packet,
        f.rgb.clone(),
        f.depth.iter().map(|d| d.to_bits()).collect(),
    )
}

#[test]
fn never_commits_an_unsubmitted_or_failed_camera_color_or_depth() {
    for victim in ["scene", "atlas"] {
        let f = Fixture::new(16);
        let (sp, ap) = f.paths();
        let mut v = Viewport::open(&sp, &ap).unwrap();
        let home = v.home;
        v.stage(home).unwrap();
        assert!(v.current.is_none());
        v.present(|_| Ok(())).unwrap();
        let keep = signature(&v);
        let valid = translated(home, 0.1, 0.1);
        v.stage(valid).unwrap();
        assert_eq!(signature(&v), keep);
        let why = v
            .present(|_| Err(crate::error("desktop", "window", "submission refused")))
            .unwrap_err();
        assert_eq!(why.code, "desktop");
        assert_eq!(signature(&v), keep);
        v.stage(valid).unwrap();
        let bad = translated(home, 8191., 8191.);
        assert_eq!(v.stage(bad).unwrap_err().code, "atlas_view_bounds");
        assert!(v
            .present(|_| panic!("stale candidate cannot reach submit"))
            .is_err());
        assert_eq!(signature(&v), keep);
        v.stage(valid).unwrap();
        let path = if victim == "scene" { &sp } else { &ap };
        let replacement = f.0.join("new.bin");
        fs::copy(path, &replacement).unwrap();
        fs::rename(replacement, path).unwrap();
        let why = v
            .present(|_| panic!("changed source was submitted"))
            .unwrap_err();
        assert_eq!(
            why.code,
            if victim == "scene" {
                "atlas_view_changed"
            } else {
                "atlas_changed"
            }
        );
        assert_eq!(signature(&v), keep);
        assert!(v.stage(valid).is_err());
    }
}

#[test]
fn replacement_during_submit_preserves_last_good_pair() {
    let f = Fixture::new(8);
    let (sp, ap) = f.paths();
    let mut v = Viewport::open(&sp, &ap).unwrap();
    let home = v.home;
    v.stage(home).unwrap();
    v.present(|_| Ok(())).unwrap();
    let keep = signature(&v);
    v.stage(translated(home, 0.1, 0.1)).unwrap();
    let replacement = f.0.join("replacement.rzhf");
    fs::copy(&ap, &replacement).unwrap();
    let why = v
        .present(|_| {
            fs::rename(&replacement, &ap).unwrap();
            Ok(())
        })
        .unwrap_err();
    assert_eq!(why.code, "atlas_changed");
    assert_eq!(signature(&v), keep);
}

#[test]
fn unchecked_remote_damage_waits_until_requested_no_procedural_substitution() {
    let f = Fixture::new(16);
    let (sp, ap) = f.paths();
    let mut bytes = fs::read(&ap).unwrap();
    // At N16, full atlas has 195 columns / 4 blocks per row. Last packet
    // touches +X block 1 while the initial one already touches block 1;
    // a far Z row, unlike X, is disjoint from the initial demand plus halo.
    let row = 80;
    bytes[64 + row * 4 * 260 + 260 + 5] ^= 1;
    fs::write(&ap, bytes).unwrap();
    let mut v = Viewport::open(&sp, &ap).unwrap();
    v.stage(v.home).unwrap();
    v.present(|_| Ok(())).unwrap();
    let keep = signature(&v);
    let far = translated(v.home, 1.35, 1.1);
    assert_eq!(v.stage(far).unwrap_err().code, "atlas_checksum");
    assert_eq!(signature(&v), keep);
}

mod checked_record_reuse;

mod frozen_landmark_oracle;
mod landmark_stage;
