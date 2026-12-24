//! Private CPU depth proof for files emitted by the real normal map route.
use crate::{render::Renderer, scene::Scene, stock_top_texture_command::run_normal};
use base64::{engine::general_purpose::STANDARD, Engine};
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
    run_normal(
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

fn forward(x: u8, y: u8, z: u8, alpha: u8) -> Vec<u8> {
    let mut written = Vec::new();
    let mut encode = png::Encoder::new(&mut written, 1, 1);
    encode.set_depth(png::BitDepth::Eight);
    encode.set_color(png::ColorType::Rgba);
    let mut writer = encode.write_header().unwrap();
    writer.write_image_data(&[x, y, z, alpha]).unwrap();
    writer.finish().unwrap();
    written
}

#[test]
fn actual_normal_map_revisions_change_rgb_without_changing_one_depth_bit() {
    let t = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root =
        Scratch(std::env::temp_dir().join(format!("rozz-normal-depth-{}-{t}", std::process::id())));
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
    let mut left = quad("left", -0.625, 0.125);
    let tangents: Vec<_> = [-1_f32, -0.0, 0., -1.]
        .into_iter()
        .cycle()
        .take(16)
        .flat_map(f32::to_le_bytes)
        .collect();
    left["normal_texture"] =
        json!({"image":0,"scale":0.875,"tangents_f32le":STANDARD.encode(tangents)});
    fs::write(
        &original,
        json!({
            "version": 1,
            "camera": {"eye":[0,0,4], "target":[0,0,0], "fov_y_deg":40},
            "light": {"direction":[0.25,0.35,1], "color":[1,1,1], "intensity":2},
            "objects": [left, quad("right-receiver", 0.625, -0.25)],
            "images": [STANDARD.encode(forward(128,128,255,255))],
        })
        .to_string(),
    )
    .unwrap();
    fs::write(&paint_a, forward(230, 92, 205, 0)).unwrap();
    fs::write(&paint_b, forward(51, 220, 211, 255)).unwrap();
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
        let (old_map, new_map) = (
            base.meshes[0].normal_paint.as_ref().unwrap(),
            painted.meshes[0].normal_paint.as_ref().unwrap(),
        );
        assert_eq!(
            new_map.scale.value().to_bits(),
            old_map.scale.value().to_bits()
        );
        assert!(old_map
            .tangents
            .iter()
            .zip(new_map.tangents.iter())
            .all(|(a, b)| a.to_array().map(f32::to_bits) == b.to_array().map(f32::to_bits)));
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
