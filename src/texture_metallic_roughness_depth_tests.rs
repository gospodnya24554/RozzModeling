//! Private CPU depth proof for files emitted by the real metallic-roughness route.
use crate::{render::Renderer, scene::Scene, stock_top_texture_command::run_metallic_roughness};
use serde_json::json;
use std::{
    fs,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn repaint(scene: &Path, image: &Path, out: &Path) {
    run_metallic_roughness(
        &[
            "--scene",
            scene.to_str().unwrap(),
            "--object",
            "left",
            "--png",
            image.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
        ]
        .map(str::to_owned),
    )
    .unwrap();
}

#[test]
fn actual_metallic_roughness_revisions_change_rgb_without_changing_one_depth_bit() {
    let t = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = Scratch(std::env::temp_dir().join(format!(
        "rozz-metallic-roughness-depth-{}-{t}",
        std::process::id()
    )));
    fs::create_dir(&root.0).unwrap();
    let original = root.0.join("original.json");
    let first = root.0.join("first.json");
    let second = root.0.join("second.json");
    let paint_a = root.0.join("A.png");
    let paint_b = root.0.join("B.png");
    let quad = |id: &str, x: f32, z: f32| {
        json!({
            "id": id, "position": [x, 0, z],
            "geometry": {
                "kind": "mesh",
                "positions": [[-0.8,-0.75,0],[0.8,-0.75,0],[0.8,0.75,0],[-0.8,0.75,0]],
                "indices": [2,0,1,3,0,2],
                "normals": [[0,0,1],[0,0,1],[0,0,1],[0,0,1]],
                "uv": [[-0.25,1.25],[1.25,1.25],[1.25,-0.25],[-0.25,-0.25]],
            },
            "material": {"base_color": [0.75,0.5,0.875], "roughness": 0.75, "metallic": 0.875},
        })
    };
    fs::write(
        &original,
        json!({
            "version": 1,
            "camera": {"eye":[0,0,4], "target":[0,0,0], "fov_y_deg":40},
            "light": {"direction":[0.25,0.35,1], "color":[1,1,1], "intensity":2},
            "objects": [quad("left", -0.625, 0.125), quad("right-receiver", 0.625, -0.25)],
        })
        .to_string(),
    )
    .unwrap();
    fs::write(
        &paint_a,
        include_bytes!("../examples/stock-top-pattern-64.png"),
    )
    .unwrap();
    fs::write(
        &paint_b,
        include_bytes!("../examples/stock-top-detail-256.png"),
    )
    .unwrap();
    repaint(&original, &paint_a, &first);
    repaint(&first, &paint_b, &second);
    let [base, a, b] = [original, first, second].map(|f| {
        Scene::parse(&fs::read_to_string(f).unwrap())
            .unwrap()
            .generate()
            .unwrap()
    });
    let bits = |v: &crate::scene::Vertex| {
        (
            v.position.to_array().map(f32::to_bits),
            v.normal.to_array().map(f32::to_bits),
        )
    };
    for painted in [&a, &b] {
        assert_eq!(painted.meshes.len(), base.meshes.len());
        assert_eq!(painted.meshes[1], base.meshes[1]);
        for (old, new) in base.meshes.iter().zip(&painted.meshes) {
            assert!(old
                .vertices
                .iter()
                .map(bits)
                .eq(new.vertices.iter().map(bits)));
            let uv = |v: &glam::Vec2| v.to_array().map(f32::to_bits);
            assert!(old.uv.iter().map(uv).eq(new.uv.iter().map(uv)));
            assert_eq!(old.indices, new.indices);
            assert_eq!(old.material, new.material);
        }
        assert!(painted.meshes[0].paint.is_none());
        assert!(painted.meshes[0].metallic_roughness.is_some());
    }

    let mut second_view = base.camera;
    second_view.eye.x = -0.45;
    for camera in [base.camera, second_view] {
        let [(old_rgb, old_depth), (a_rgb, a_depth), (b_rgb, b_depth)] =
            [&base, &a, &b].map(|world| {
                let mut renderer = Renderer::new();
                renderer.enable_replay_phases();
                let rgb = renderer.render(world, &camera, 192, 128).unwrap().to_vec();
                let (_, depth) = renderer.replay_frame();
                assert_eq!(depth.len(), rgb.len());
                assert!(depth.iter().any(|z| z.is_finite() && *z > 0.0));
                (rgb, depth.iter().map(|z| z.to_bits()).collect::<Vec<_>>())
            });
        assert_ne!(old_rgb, a_rgb);
        assert_ne!(a_rgb, b_rgb);
        assert_eq!(old_depth, a_depth);
        assert_eq!(old_depth, b_depth);
    }
}
