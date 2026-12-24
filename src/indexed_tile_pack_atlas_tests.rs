use super::*;
use std::{
    fs, io,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT: AtomicU64 = AtomicU64::new(0);
const ATLAS: &str = "non-flat source.rzhf";
const SCENE: &str = "signed origin.scene.json";
const OUT: &str = "new authored archive.rzim";
const N: i32 = 16;
const MIN_ATLAS: [i32; 2] = [-19, -11];
const EXT_ATLAS: [u32; 2] = [64, 48];

fn light() -> serde_json::Value {
    json!({"direction":[-0.625,0.875,0.4375],"color":[1.,0.9375,0.8125],"intensity":3.375})
}

fn cameras() -> [serde_json::Value; 4] {
    [
        json!({"eye":[-7.75,11.5,10.75],"target":[-7.75,2.,-4.25],"fov_y_deg":43.}),
        json!({"eye":[8.5,10.75,11.25],"target":[0.25,2.,-4.25],"fov_y_deg":48.}),
        json!({"eye":[-12.25,10.25,10.75],"target":[-3.75,2.,-0.75],"fov_y_deg":48.}),
        json!({"eye":[11.5,10.5,15.75],"target":[0.25,2.,3.5],"fov_y_deg":43.}),
    ]
}

fn scene(camera: &serde_json::Value, min: [i32; 2], ext: [u32; 2]) -> serde_json::Value {
    json!({"version":1,"camera":camera,"light":light(),"objects":[{
        "id":"authored-valley","position":[0.25,1.5,-0.5],
        "geometry":{"kind":"terrain","seed":861186,"min_chunk":min,"chunks":ext,
            "chunk_size":8.,"height":8.125,"resolution":N,"lod_pixels":0.},
        "material":{"base_color":[0.1875,0.40625,0.25],"roughness":0.8125,"metallic":0.125}
    }]})
}

fn value(x: i32, z: i32) -> f32 {
    let a = (29 - (2 * x + 17).abs() - (z + 6).abs()).max(0);
    let b = (28 - (x - 7).abs() - (2 * z - 4).abs()).max(0);
    let c = (16 - (x + 14).abs() - (z - 5).abs()).max(0);
    (35 + 4 * a + 3 * b - 3 * c + (3 * x + 7 * z).rem_euclid(17) - 8) as f32 / 64.
}

fn write_source(path: &Path) {
    let (columns, rows) = (EXT_ATLAS[0] * N as u32 + 3, EXT_ATLAS[1] * N as u32 + 3);
    let mut h = vec![0_u8; 64];
    h[..8].copy_from_slice(b"RZHF1\0\0\0");
    for (i, w) in [
        64,
        0,
        MIN_ATLAS[0] as u32,
        MIN_ATLAS[1] as u32,
        EXT_ATLAS[0],
        EXT_ATLAS[1],
        N as u32,
        8.0_f32.to_bits(),
    ]
    .into_iter()
    .enumerate()
    {
        h[8 + 4 * i..12 + 4 * i].copy_from_slice(&w.to_le_bytes());
    }
    let sum = crc32(&h[..60]);
    h[60..64].copy_from_slice(&sum.to_le_bytes());
    let mut f = io::BufWriter::new(File::create_new(path).unwrap());
    f.write_all(&h).unwrap();
    for j in 0..rows {
        for block in (0..columns).step_by(64) {
            let mut row = [0; 256];
            for i in block..(block + 64).min(columns) {
                let a = 4 * (i - block) as usize;
                row[a..a + 4].copy_from_slice(
                    &value(
                        MIN_ATLAS[0] * N - 1 + i as i32,
                        MIN_ATLAS[1] * N - 1 + j as i32,
                    )
                    .to_le_bytes(),
                );
            }
            f.write_all(&crc32(&row).to_le_bytes()).unwrap();
            f.write_all(&row).unwrap();
        }
    }
    f.flush().unwrap();
}

struct Work(PathBuf);
impl Work {
    fn new() -> Self {
        let root = std::env::temp_dir().join(format!(
            "rozz-atlas-packer-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        let w = Self(root);
        write_source(&w.0.join(ATLAS));
        w.json(SCENE, &scene(&cameras()[0], [-2, -1], [3, 2]));
        w
    }
    fn args(&self) -> Vec<String> {
        [
            "--scene",
            self.0.join(SCENE).to_str().unwrap(),
            "--height-atlas",
            self.0.join(ATLAS).to_str().unwrap(),
            "--out",
            self.0.join(OUT).to_str().unwrap(),
        ]
        .map(str::to_owned)
        .into()
    }
    fn json(&self, name: &str, value: &serde_json::Value) {
        fs::write(self.0.join(name), serde_json::to_vec(value).unwrap()).unwrap();
    }
    fn staged(&self) -> Vec<PathBuf> {
        fs::read_dir(&self.0)
            .unwrap()
            .map(|r| r.unwrap().path())
            .filter(|p| {
                p.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with(".rozz-")
            })
            .collect()
    }
    fn exact_encoded_at_commit(&self) {
        let staged = self.staged();
        let [file] = staged.as_slice() else {
            panic!("expected one real fully encoded stage")
        };
        let mut source = Source::open(file).unwrap();
        let catalog = super::super::Catalog::read(&mut source).unwrap();
        assert_eq!(catalog.entries.len(), 6);
        assert_eq!(source.stamp.len, 78_928);
        assert!(!self.0.join(OUT).exists());
    }
}
impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn rzhf_source_and_native_scene_are_checked_after_full_rzim_stage() {
    for (target, replacement, reason) in [
        (ATLAS, "replacement.rzhf", "atlas_changed"),
        (SCENE, "replacement.json", "indexed_changed"),
    ] {
        let w = Work::new();
        let before = fs::read(w.0.join(target)).unwrap();
        let failed = run_with_commit(&w.args(), || {
            w.exact_encoded_at_commit();
            fs::write(w.0.join(replacement), &before).unwrap();
            fs::rename(w.0.join(replacement), w.0.join(target)).unwrap();
            Ok(())
        })
        .unwrap_err();
        assert_eq!(failed.code, reason);
        assert_eq!(fs::read(w.0.join(target)).unwrap(), before);
        assert!(!w.0.join(OUT).exists() && w.staged().is_empty());
    }
}

#[test]
fn rzhf_new_output_keeps_writers_competing_after_full_rzim_stage() {
    let w = Work::new();
    let sources = [
        fs::read(w.0.join(ATLAS)).unwrap(),
        fs::read(w.0.join(SCENE)).unwrap(),
    ];
    let occupied = b"rightful competing output";
    let failed = run_with_commit(&w.args(), || {
        w.exact_encoded_at_commit();
        File::create_new(w.0.join(OUT))
            .unwrap()
            .write_all(occupied)
            .unwrap();
        Ok(())
    })
    .unwrap_err();
    assert_eq!(failed.code, "output_conflict");
    assert_eq!(fs::read(w.0.join(OUT)).unwrap(), occupied);
    assert_eq!(fs::read(w.0.join(ATLAS)).unwrap(), sources[0]);
    assert_eq!(fs::read(w.0.join(SCENE)).unwrap(), sources[1]);
    assert!(w.staged().is_empty());
}

#[cfg(feature = "desktop")]
fn frame(world: &crate::scene::Generated) -> (Vec<u32>, Vec<u32>) {
    let mut renderer = crate::render::Renderer::new();
    renderer.enable_replay_phases();
    let rgb = renderer
        .render(world, &world.camera, 640, 360)
        .unwrap()
        .to_vec();
    let depth = renderer.replay_frame().1;
    assert!(depth.iter().any(|d| d.is_finite() && *d > 0.));
    (rgb, depth.iter().map(|d| d.to_bits()).collect())
}

#[cfg(feature = "desktop")]
fn assert_pni(actual: &Mesh, reference: &Mesh) {
    let row = |v: &crate::scene::Vertex| {
        (
            v.position.to_array().map(f32::to_bits),
            v.normal.to_array().map(f32::to_bits),
        )
    };
    assert!(actual
        .vertices
        .iter()
        .map(row)
        .eq(reference.vertices.iter().map(row)));
    assert_eq!(actual.indices, reference.indices);
    assert_eq!(
        actual.material.base_color.to_array().map(f32::to_bits),
        reference.material.base_color.to_array().map(f32::to_bits)
    );
    assert_eq!(
        actual.material.roughness.to_bits(),
        reference.material.roughness.to_bits()
    );
    assert_eq!(
        actual.material.metallic.to_bits(),
        reference.material.metallic.to_bits()
    );
}

#[cfg(feature = "desktop")]
#[test]
fn rzhf_atlas_bridge_matches_four_native_routes_composition_and_raw_depth() {
    let w = Work::new();
    let asset = w.0.join(OUT);
    let src = w.0.join(ATLAS);
    let produced: serde_json::Value = serde_json::from_str(&run(&w.args()).unwrap()).unwrap();
    assert_eq!(produced["output_bytes"], 78_928);
    assert_eq!(produced["height_atlas"]["logical_bytes"], 18_264);
    assert_eq!(produced["height_atlas"]["read_requests"], 71);
    assert_eq!(
        produced["terrain_window"],
        json!({"min_chunk":[-2,-1],"chunks":[3,2],"resolution":16,"tile_order":"z_then_x"})
    );
    let cams = cameras();
    let specs = [
        ([0, 1], [-2, -1], [2, 1]),
        ([1, 2], [-1, -1], [2, 1]),
        ([1, 4], [-1, -1], [1, 2]),
        ([4, 5], [-1, 0], [2, 1]),
    ];
    let visits = cams
        .iter()
        .zip(specs.iter())
        .map(|(camera, (tiles, ..))| json!({"camera":camera,"tiles":tiles}))
        .collect::<Vec<_>>();
    w.json(
        "visits.json",
        &json!({"version":1,"visits":visits,"light":light()}),
    );
    let route = w.0.join("visits.json");
    let mut expected_frames = Vec::new();
    let mut expected_context = Vec::new();
    let mut presented_rgb = Vec::new();
    let mut overlay_hit = 0;
    let overlay = json!({"id":"ridge-survey-hut","position":[-5.25,3.8,1.75],"geometry":{"kind":"box","size":[2.,2.75,2.25]},"material":{"base_color":[0.625,0.25,0.125],"roughness":0.625,"metallic":0.0625}});
    for (i, (tiles, min, ext)) in specs.into_iter().enumerate() {
        let camera = &cams[i];
        let extracted = w.0.join(format!("extracted-{i}.scene.json"));
        let check: serde_json::Value = serde_json::from_str(
            &crate::indexed_tiles::extract(
                &[
                    "--atlas",
                    asset.to_str().unwrap(),
                    "--route",
                    route.to_str().unwrap(),
                    "--visit",
                    &i.to_string(),
                    "--out",
                    extracted.to_str().unwrap(),
                ]
                .map(str::to_owned),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(check["tiles"], json!(tiles));
        let native_scene =
            Scene::parse(&serde_json::to_string(&scene(camera, min, ext)).unwrap()).unwrap();
        let mut reference =
            height_atlas::render_world(&native_scene, &src, &w.0.join("not-written.png"))
                .unwrap()
                .0;
        let mut saved = Scene::parse(&fs::read_to_string(&extracted).unwrap()).unwrap();
        let actual = saved.generate().unwrap();
        assert_eq!(actual.meshes.len(), 2);
        for (a, b) in actual.meshes.iter().zip(&reference.meshes) {
            assert_pni(a, b);
        }
        assert_eq!(actual.camera, reference.camera);
        assert_eq!(actual.light, reference.light);
        let direct = frame(&reference);
        assert_eq!(frame(&actual), direct);
        expected_frames.push(direct);
        let authored_context = Scene::parse(
            &serde_json::to_string(
                &json!({"version":1,"camera":camera,"light":light(),"objects":[overlay.clone()]}),
            )
            .unwrap(),
        )
        .unwrap();
        let mut context_meshes = authored_context.generate().unwrap().meshes;
        assert_eq!(context_meshes.len(), 1);
        reference.meshes.append(&mut context_meshes);
        saved.objects.extend(authored_context.objects);
        let actual = saved.generate().unwrap();
        for (a, b) in actual.meshes.iter().zip(&reference.meshes) {
            assert_pni(a, b);
        }
        let composed = frame(&actual);
        assert_eq!(composed, frame(&reference));
        overlay_hit += composed
            .1
            .iter()
            .zip(&expected_frames[i].1)
            .filter(|(hi, lo)| {
                let [a, b] = [**hi, **lo].map(f32::from_bits);
                a.is_finite() && b.is_finite() && a > b && b > 0.
            })
            .count();
        expected_context.push((reference, composed.1));
        presented_rgb.push(composed.0);
        fs::rename(extracted, w.0.join(format!("reopened-{i}.scene.json"))).unwrap();
    }
    assert!(
        overlay_hit > 100,
        "positive reciprocal-depth context overlap required"
    );
    // Existing native window worker and exact presenter (no display server).
    use crate::indexed_tiles::view::{IndexedViewer, Probe};
    use std::{sync::mpsc::sync_channel, time::Duration};
    let (rendered, received) = sync_channel(1);
    let context = w.0.join("static context.json");
    w.json("static context.json", &json!({"version":1,"camera":cameras()[1],
        "light":{"direction":[0.125,0.5,-0.5],"color":[0.5,0.25,0.75],"intensity":1.25},"objects":[overlay]}));
    fs::remove_file(src).unwrap();
    let mut viewer =
        IndexedViewer::with_context_hook(&asset, &route, &context, false, move |probe| {
            if let Probe::Rendered {
                demand,
                world,
                depth,
            } = probe
            {
                let expected = &expected_context[demand.visit].0;
                assert_eq!(world.camera, expected.camera);
                assert_eq!(world.light, expected.light);
                assert_eq!(world.meshes.len(), 3);
                for (a, b) in world.meshes.iter().zip(&expected.meshes) {
                    assert_pni(a, b);
                }
                assert!(depth
                    .iter()
                    .map(|d| d.to_bits())
                    .eq(expected_context[demand.visit].1.iter().copied()));
                rendered.send(demand).unwrap();
            }
        })
        .unwrap();
    const TIMEOUT: Duration = Duration::from_secs(10);
    // The viewer retains only the last raw staging tile, not the finite CLI's
    // two-slot LRU. `[1, 2]` leaves tile 2, so `[1, 4]` misses both tiles.
    let demands = [&[0, 1][..], &[2][..], &[1, 4][..], &[5][..]];
    for (i, ids) in demands.into_iter().enumerate() {
        if i > 0 {
            assert!(viewer.request(i).unwrap());
            assert_eq!(viewer.current().unwrap().demand.visit, i - 1);
        }
        while viewer.ready().is_none() {
            assert!(
                viewer.wait_ready_for_test(TIMEOUT),
                "indexed bridge frame {i} timed out"
            );
            assert!(viewer.is_open(), "{:?}", viewer.error());
        }
        let demand = viewer.ready().unwrap().demand;
        assert_eq!(demand.visit, i);
        assert_eq!(received.recv_timeout(TIMEOUT).unwrap(), demand);
        assert!(viewer
            .submit_ready(demand, |_, frame| {
                assert_eq!(frame.pixels, presented_rgb[i]);
                let ranges = ids
                    .iter()
                    .map(|j| [448 + j * 13_080, 13_080])
                    .collect::<Vec<[u64; 2]>>();
                assert_eq!(frame.read_ranges, ranges);
                Ok::<(), ()>(())
            })
            .unwrap());
        assert_eq!(viewer.current().unwrap().demand, demand);
    }
    viewer.close();
    fs::remove_file(asset).unwrap();
    for (i, expected) in expected_frames.into_iter().enumerate() {
        let reopened = Scene::parse(
            &fs::read_to_string(w.0.join(format!("reopened-{i}.scene.json"))).unwrap(),
        )
        .unwrap();
        assert_eq!(frame(&reopened.generate().unwrap()), expected);
    }
}
