use super::*;
use crate::{
    import::{into_scene, ImportKind},
    render::Renderer,
};
use glam::Vec3;
use std::path::PathBuf;

fn authored() -> String {
    let objects = [
        ("copper-1", [-1.125, 0.125, 0.1875], [0.875, 0.3125, 0.1875]),
        ("deep-water", [0.25, 0.0, 0.3125], [-0.0, 0.625, 0.875]),
        ("copper-2", [1.50, -0.125, 0.0], [0.875, 0.3125, 0.1875]),
    ]
    .map(|(name, position, base_color)| {
        let (roughness, metallic) = if name == "deep-water" {
            (0.71875, -0.0)
        } else {
            (0.34375, 0.625)
        };
        json!({
            "id":name,
            "position":position,
            "material":{"base_color":base_color,"roughness":roughness,"metallic":metallic},
            "geometry":{
                "kind":"mesh",
                "positions":[[-0.625,-0.75,0.0625],[0.6875,-0.625,0.125],[0.0,0.75,0.25]],
                "normals":[[-0.0,0.6,0.8],[0.6,0.0,0.8],[0.0,-0.6,0.8]],
                "indices":[2,0,1],
                "uv":[[-0.0,0.875],[1.125,-0.25],[-0.3125,0.1875]],
            },
        })
    });
    json!({
        "version":1,"objects":objects,
        "camera":{"eye":[0.75,0.625,5.25],"target":[0.125,0.0,0.25],"fov_y_deg":49.0},
        "light":{"direction":[0.3125,0.375,1.0],"color":[0.9375,1.0,0.875],"intensity":3.25},
    })
    .to_string()
}

fn material_stage(scene: &Scene) -> Vec<u8> {
    source_scope(scene).unwrap();
    let world = scene.generate().unwrap();
    let table = Table::prepare(&world).unwrap();
    assert_eq!(table.values.len(), 2);
    assert_eq!(table.bindings, [0, 1, 0]);
    let mut bytes = Vec::new();
    write_stage(&world, Some(&table), &mut bytes).unwrap();
    bytes
}

#[cfg(feature = "desktop")]
#[test]
fn explicit_usda_materials_reopen_exact_world_scalar_cpu_rgb_and_raw_depth() {
    let scene = Scene::parse(&authored()).unwrap();
    let old = scene.generate().unwrap();
    let exported = material_stage(&scene);
    let mut restored = Scene::empty();
    restored.camera = scene.camera;
    restored.light = scene.light;
    let receipt = into_scene(&exported, ImportKind::Usda, &mut restored).unwrap();
    assert_eq!(
        (receipt.objects, receipt.vertices, receipt.triangles),
        (3, 9, 3)
    );
    assert_eq!(
        receipt.warnings,
        ["USDA UsdPreviewSurface scalar materials were flattened into native OPAQUE factors."]
    );
    let loaded = Scene::parse(&serde_json::to_string(&restored).unwrap()).unwrap();
    let actual = loaded.generate().unwrap();
    for (a, b) in actual.meshes.iter().zip(&old.meshes) {
        assert_eq!(key(a.material), key(b.material));
        assert_eq!(a.indices, b.indices);
        assert!(a.vertices.iter().zip(&b.vertices).all(|(a, b)| a
            .position
            .to_array()
            .map(f32::to_bits)
            == b.position.to_array().map(f32::to_bits)
            && a.normal.to_array().map(f32::to_bits) == b.normal.to_array().map(f32::to_bits)));
        assert!(a
            .uv
            .iter()
            .map(|uv| uv.to_array().map(f32::to_bits))
            .eq(b.uv.iter().map(|uv| uv.to_array().map(f32::to_bits))));
    }
    let mut without_material = Scene::empty();
    without_material.camera = scene.camera;
    without_material.light = scene.light;
    let mut geometry_only = Vec::new();
    super::super::write_usda(&old, &mut geometry_only).unwrap();
    into_scene(&geometry_only, ImportKind::Usda, &mut without_material).unwrap();
    let without = without_material.generate().unwrap();

    let mut renderer = Renderer::new();
    renderer.enable_replay_phases();
    for eye in [scene.camera.eye, Vec3::new(-1.25, 1.0, 5.75)] {
        let camera = crate::scene::Camera {
            eye,
            ..scene.camera
        };
        let mut raster = |world: &Generated| {
            let rgb = renderer.render(world, &camera, 177, 139).unwrap().to_vec();
            let depth: Vec<_> = renderer
                .replay_frame()
                .1
                .iter()
                .map(|d| d.to_bits())
                .collect();
            assert!(depth.iter().filter(|&&d| d != 0).count() > 900);
            (rgb, depth)
        };
        let expected = raster(&old);
        assert_eq!(expected, raster(&actual));
        let dropped = raster(&without);
        assert_ne!(expected.0, dropped.0, "the material values must be visible");
        assert_eq!(expected.1, dropped.1, "only the appearance role may differ");
    }
}

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "rozz-usda-material-atomic-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn exact_stage_byte_budget_and_late_occupied_leaf_are_atomic() {
    let dir = Scratch::new();
    let root = &dir.0;
    let source = root.join("original.scene.json");
    let authored = authored();
    fs::write(&source, &authored).unwrap();
    let expected = material_stage(&Scene::parse(&authored).unwrap());
    let limit = expected.len();

    let too_large = root.join("too short to publish.usda");
    let fault = run_with(&source, &too_large, limit - 1, || {
        panic!("must not publish a capped stage")
    })
    .unwrap_err();
    assert_eq!(
        (fault.code, fault.path.as_str()),
        ("usda_output_limit", "--out")
    );
    assert!(!too_large.exists());
    assert_eq!(fs::read_dir(root).unwrap().count(), 1);
    let out = root.join("exact byte threshold.usda");
    run_with(&source, &out, limit, || Ok(())).unwrap();
    assert_eq!(fs::read(&out).unwrap(), expected);

    let late = root.join("competing final.usda");
    let fault = run_with(&source, &late, limit, || {
        assert!(!late.exists());
        fs::File::options()
            .create_new(true)
            .write(true)
            .open(&late)?
            .write_all(b"competitor")
    })
    .unwrap_err();
    assert_eq!(fault.code, "output_conflict");
    assert_eq!(fs::read(&late).unwrap(), b"competitor");
    assert_eq!(fs::read(&source).unwrap(), authored.as_bytes());
    assert_eq!(fs::read_dir(root).unwrap().count(), 3);
}
