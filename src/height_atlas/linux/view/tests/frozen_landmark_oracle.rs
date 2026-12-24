use super::*;
use crate::{height_atlas::linux::read_probe, scene::Generated};

fn root() -> PathBuf {
    PathBuf::from(std::env::var_os("R130_HEIGHT_PROOF").expect("path to the authored proof inputs"))
}

fn exact<T: Eq + std::fmt::Debug>(a: &[T], b: &[T], description: &str) {
    assert_eq!(a.len(), b.len(), "{description} extent");
    if let Some(i) = a.iter().zip(b).position(|(a, b)| a != b) {
        panic!(
            "{description} first difference at {i}: {:?} / {:?}",
            a[i], b[i]
        );
    }
}

fn evaluated(path: &Path) -> Generated {
    let descriptor = fs::read_to_string(path).unwrap();
    // Calls the ordinary issued native scene generation, not a viewport or
    // an RZHF1 read. Every observer input tile is an independently decoded
    // authored mesh from the actual original RZIMT1 CLI output.
    Scene::parse(&descriptor).unwrap().generate().unwrap()
}

fn planes(world: &Generated) -> (Vec<u8>, Vec<u8>) {
    let mut r = Renderer::new();
    r.enable_replay_phases();
    r.render(world, &world.camera, WIDTH, HEIGHT).unwrap();
    let rgb = r
        .pixels()
        .iter()
        .flat_map(|u| [(u >> 16) as u8, (u >> 8) as u8, *u as u8])
        .collect();
    let depth = r
        .replay_frame()
        .1
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    (rgb, depth)
}

#[test]
#[ignore = "explicit R130 RED frozen CPU control fixture, set R130_HEIGHT_PROOF"]
fn frozen_r129_plain_static_combined_controls() {
    let root = root();
    for n in [8, 16] {
        let d = root.join(format!("n{n}"));
        for i in 0..3 {
            let from = |suffix: &str| d.join(format!("{i}.{suffix}"));
            let terrain = evaluated(&from("baked-terrain.json"));
            let mixed = evaluated(&from("combined.json"));
            for (name, flat) in [("terrain", terrain), ("combined", mixed)] {
                let (rgb, depth) = planes(&flat);
                let witness = read_probe::world_words(&flat);
                exact(
                    &witness,
                    &fs::read(from(&format!("{name}.pni"))).unwrap(),
                    &format!("independent ordered N{n} {i} {name} P/N/I/material words"),
                );
                exact(
                    &rgb,
                    &fs::read(from(&format!("{name}.rgb"))).unwrap(),
                    &format!("actual issued CLI N{n} {i} {name} decoded RGB"),
                );
                if name == "terrain" {
                    exact(
                        &depth,
                        &fs::read(from("terrain.depth")).unwrap(),
                        &format!("actual issued controller N{n} {i} terrain f32 depth"),
                    );
                } else {
                    assert_eq!(depth.len(), WIDTH as usize * HEIGHT as usize * 4);
                    fs::write(from("combined.depth"), depth).unwrap();
                }
            }
            for name in ["red-only", "blue-only"] {
                let prop = evaluated(&from(&format!("{name}.json")));
                let (_, depth) = planes(&prop);
                fs::write(from(&format!("{name}.depth")), depth).unwrap();
            }
        }
    }
}

#[test]
#[ignore = "explicit R130 optimized witness; set R130_HEIGHT_PROOF and new R130_HEIGHT_OUT"]
fn write_finite_landmark_viewport_witness() {
    let source = root();
    let out = PathBuf::from(std::env::var_os("R130_HEIGHT_OUT").expect("new raw output directory"));
    fs::create_dir(&out).unwrap();
    let original: Vec<serde_json::Value> =
        serde_json::from_slice(&fs::read(source.join("r129-positioned-reads.json")).unwrap())
            .unwrap();
    let mut report = vec![];
    for (n, original) in [8, 16].into_iter().zip(original) {
        assert_eq!(original["n"], n);
        let d = source.join(format!("n{n}"));
        let dest = out.join(format!("n{n}"));
        fs::create_dir(&dest).unwrap();
        let scene = d.join("two-landmarks.scene.json");
        let atlas = d.join("hills.rzhf");
        let mut v = Viewport::open(&scene, &atlas).unwrap();
        assert_eq!(v.landmark_ids(), ["red-threshold", "blue-cairn"]);
        let backing = |view: &Viewport<'_>| {
            view.landmark_meshes
                .iter()
                .map(|m| (m.vertices.as_ptr() as usize, m.indices.as_ptr() as usize))
                .collect::<Vec<_>>()
        };
        let resident = backing(&v);
        for (i, before) in original["visits"].as_array().unwrap().iter().enumerate() {
            let from = |suffix: &str| d.join(format!("{i}.{suffix}"));
            let camera: Camera = serde_json::from_value(before["camera"].clone()).unwrap();
            let (stage, obs) = read_probe::capture(&atlas, || v.stage(camera));
            stage.unwrap();
            assert_eq!(
                serde_json::to_value(&obs.reads).unwrap(),
                before["positioned_reads"]
            );
            assert_eq!(backing(&v), resident);
            v.present(|_| Ok(())).unwrap();
            assert_eq!(backing(&v), resident);
            let f = v.current.as_ref().unwrap();
            assert_eq!(f.camera, camera);
            assert_eq!(
                serde_json::to_value(f.packet.min).unwrap(),
                before["packet"]
            );
            let rgb = f
                .rgb
                .iter()
                .flat_map(|u| [(u >> 16) as u8, (u >> 8) as u8, *u as u8])
                .collect::<Vec<_>>();
            let depth = f
                .depth
                .iter()
                .flat_map(|d| d.to_le_bytes())
                .collect::<Vec<_>>();
            let pni = obs.pni.expect("actual mixed viewport world");
            for (name, data) in [("pni", pni), ("rgb", rgb), ("depth", depth)] {
                exact(
                    &data,
                    &fs::read(from(&format!("combined.{name}"))).unwrap(),
                    name,
                );
                fs::write(dest.join(format!("{i}.{name}")), data).unwrap();
            }
            report.push(
                json!({"n":n,"visit":i,"target":camera.target,"packet":f.packet.min,
                "positioned_reads":obs.reads,"demand":f.demand_stats(),"ids":v.landmark_ids(),
                "all_resident_backings_kept":true}),
            );
        }
    }
    fs::write(
        out.join("landmark-view.json"),
        serde_json::to_vec_pretty(&report).unwrap(),
    )
    .unwrap();
}
