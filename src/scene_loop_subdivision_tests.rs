//! Independent baked reference and the native CPU planes, not a second Loop implementation.
use crate::scene::{Geometry, Scene};
use glam::Vec3;
use serde_json::{json, Value};

fn fixture() -> Vec<Value> {
    serde_json::from_str(include_str!("../tests/fixtures/loop-subdivision-r134.json")).unwrap()
}

fn wrapped(source: Value) -> Value {
    json!({"kind":"modified","source":source,"modifiers":[{"kind":"loop_subdivide","levels":1}]})
}

fn cases() -> impl Iterator<Item = (Value, Value, Value)> {
    fixture().into_iter().map(|case| {
        let source = case["scene"].clone();
        let mut modified = source.clone();
        modified["objects"][0]["geometry"] = wrapped(source["objects"][0]["geometry"].clone());
        let mut baked = source.clone();
        baked["objects"][0]["geometry"] = case["baked_geometry"].clone();
        (source, modified, baked)
    })
}

fn parse(value: &Value) -> Scene {
    Scene::parse(&value.to_string()).unwrap()
}

#[test]
fn exact_reference_points_indices_normals_and_scene_structure() {
    let bits = |v: Vec3| v.to_array().map(f32::to_bits);
    for (coarse, modified, baked) in cases() {
        let source = parse(&coarse);
        let mut edit = source.clone();
        let orig = &coarse["objects"][0]["geometry"];
        let active = &modified["objects"][0]["geometry"];
        let replace = |g: &Value| {
            json!({"version":1,"commands":[{"op":"modify_object","id":"specimen","geometry":g}]})
                .to_string()
        };
        edit.apply_json(&replace(active)).unwrap();
        let reopened = Scene::parse(&serde_json::to_string(&edit).unwrap()).unwrap();
        assert_eq!(parse(&modified), reopened);
        let Geometry::Modified { source: kept, .. } = &reopened.objects[0].geometry else {
            panic!("the saved scene replaced its authored mesh")
        };
        assert_eq!(kept.as_ref(), &source.objects[0].geometry);
        let actual = reopened.generate().unwrap();
        let expected = parse(&baked).generate().unwrap();
        assert_eq!(actual.camera, expected.camera);
        assert_eq!(actual.light, expected.light);
        assert_eq!(actual.meshes.len(), expected.meshes.len());
        for (mesh, native) in actual.meshes.iter().zip(&expected.meshes) {
            assert_eq!(mesh.vertices.len(), native.vertices.len());
            assert_eq!(mesh.indices, native.indices);
            assert_eq!(mesh.material, native.material);
            assert!(!mesh.double_sided && mesh.uv.is_empty() && mesh.vertex_rgb.is_none());
            assert!(
                mesh.paint.is_none()
                    && mesh.normal_paint.is_none()
                    && mesh.metallic_roughness.is_none()
            );
            for (p, reference) in mesh.vertices.iter().zip(&native.vertices) {
                assert_eq!(bits(p.position), bits(reference.position));
                assert_eq!(bits(p.normal), bits(reference.normal));
                assert!(p.position.is_finite() && p.normal.is_normalized());
            }
        }
        edit.apply_json(&replace(orig)).unwrap();
        let restored = edit.generate().unwrap();
        assert_eq!(restored.meshes, source.generate().unwrap().meshes);
        assert_eq!(edit, source);
    }
}

#[cfg(feature = "desktop")]
#[test]
fn actual_cpu_rgb_and_raw_inverse_depth_match_baked_reference() {
    use crate::{
        render::Renderer,
        scene::{Camera, Generated},
    };
    let draw = |world: &Generated, camera: Camera| {
        let mut renderer = Renderer::new();
        renderer.enable_replay_phases();
        let rgb = renderer.render(world, &camera, 137, 83).unwrap().to_vec();
        let depth = renderer.replay_frame().1;
        assert_eq!(rgb.len(), depth.len());
        assert!(depth.iter().any(|&v| v > 0. && v.is_finite()));
        assert!(depth.iter().all(|v| v.is_finite()));
        (rgb, depth.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
    };
    for (coarse, modified, baked) in cases() {
        let [coarse, actual, baked] =
            [coarse, modified, baked].map(|s| parse(&s).generate().unwrap());
        let mut quarter = actual.camera;
        quarter.eye.x -= 2.1875;
        quarter.eye.y += 0.4375;
        for camera in [actual.camera, quarter] {
            let expected = draw(&baked, camera);
            let candidate = draw(&actual, camera);
            let previous = draw(&coarse, camera);
            assert_eq!(candidate, expected);
            assert_ne!(candidate.0, previous.0);
            assert_ne!(candidate.1, previous.1);
        }
    }
}

fn grid(width: u32, height: u32) -> Geometry {
    let stride = width + 1;
    let mut positions = Vec::new();
    let mut indices = Vec::new();
    for y in 0..=height {
        for x in 0..=width {
            positions.push(Vec3::new(x as f32 / 64., y as f32 / 64., 0.));
            if y < height && x < width {
                let a = y * stride + x;
                indices.extend([a, a + 1, a + stride, a + 1, a + 1 + stride, a + stride]);
            }
        }
    }
    Geometry::Mesh {
        positions,
        indices,
        normals: Vec::new(),
        uv: Vec::new(),
    }
}

fn programmatic_wrap(source: Geometry) -> Geometry {
    // Use the same public opt-in spelling; direct constructor API is not the witness.
    serde_json::from_value(wrapped(serde_json::to_value(source).unwrap())).unwrap()
}

#[test]
fn exact_face_cap_within_scene_budget_and_first_over_rejected() {
    let mut scene = parse(&fixture()[0]["scene"]);
    scene.objects[0].geometry = programmatic_wrap(grid(128, 64));
    scene.validate().unwrap();
    let world = scene.generate().unwrap();
    assert_eq!(
        world.meshes[0].vertices.len(),
        (129 * 65) + (128 * 65 + 64 * 129 + 128 * 64)
    );
    assert_eq!(world.meshes[0].indices.len(), 16_384 * 4 * 3);
    // Add just one legal disjoint triangle to the old cap specimen.
    let Geometry::Mesh {
        positions,
        indices,
        normals,
        uv,
    } = grid(128, 64)
    else {
        unreachable!()
    };
    let start = positions.len() as u32;
    let positions = positions
        .into_iter()
        .chain([
            Vec3::new(4., 0., 0.),
            Vec3::new(5., 0., 0.),
            Vec3::new(4., 1., 0.),
        ])
        .collect();
    let indices = indices
        .into_iter()
        .chain([start, start + 1, start + 2])
        .collect();
    scene.objects[0].geometry = programmatic_wrap(Geometry::Mesh {
        positions,
        indices,
        normals,
        uv,
    });
    assert_eq!(scene.validate().unwrap_err().code, "budget_exceeded");
}

#[test]
fn aggregate_count_preflight_beats_first_invalid_topology_and_preserves_input() {
    let mut scene = parse(&fixture()[0]["scene"]);
    let first = &mut scene.objects[0];
    let Geometry::Mesh { indices, .. } = &mut first.geometry else {
        unreachable!()
    };
    indices.extend([0, 2, 1]); // Would refuse as duplicate in the first kernel invocation.
    first.geometry = programmatic_wrap(first.geometry.clone());
    let mut big = first.clone();
    big.geometry = programmatic_wrap(grid(128, 64));
    scene.objects.extend((0..5).map(|i| {
        let mut b = big.clone();
        b.id = format!("budget-{i}");
        b
    }));
    let before = scene.clone();
    let error = scene.validate().unwrap_err();
    assert_eq!(error.code, "budget_exceeded");
    assert_eq!(error.path, "objects[5]");
    assert_eq!(scene, before);
}
