// Test-only measurement harness on the exact R127 sources. No production changes.
#[test]
#[ignore]
fn reference_raw_depth() {
    use crate::{height_atlas, render::Renderer, scene::Scene};
    use std::{fs, path::PathBuf};
    let root = PathBuf::from(std::env::var_os("ROZZ_HEIGHT_VIEW_PROOF").unwrap());
    for n in [8, 16] {
        let dir = root.join(format!("n{n}"));
        let ap = dir.join("atlas.rzhf");
        for i in 0..6 {
            let text = fs::read_to_string(dir.join(format!("{i}.json"))).unwrap();
            let scene = Scene::parse(&text).unwrap();
            let (world, _) =
                height_atlas::render_world(&scene, &ap, &dir.join("unused.png")).unwrap();
            let mut r = Renderer::new();
            r.enable_replay_phases();
            r.render(&world, &world.camera, 640, 360).unwrap();
            let raw: Vec<u8> = r
                .replay_frame()
                .1
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect();
            let expected = fs::read(dir.join(format!("{i}.depth"))).unwrap();
            assert!(
                raw == expected,
                "R127/final raw f32 mismatch for N{n} view {i}"
            );
            fs::write(dir.join(format!("{i}.r127.depth")), raw).unwrap();
        }
    }
}
