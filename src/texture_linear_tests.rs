//! Independent controls for the bounded base-color sampler. The Python CLI
//! witness separately authors the external 10-swatch GLB and scalar oracle.
use super::{make_test_image, BaseColorFilter};
use crate::{glb, import, scene::Scene};
use glam::{DVec2, Vec3};
use serde_json::{json, Value};

#[test]
fn decode_then_interpolate_non_power_of_two_and_singleton_repeat_axes() {
    // Transparent mid-gray retains its RGB.  Positive and negative repeated
    // borders mix the first and last texels, not the nearest two interior texels.
    let data = [0, 0, 0, 255, 128, 128, 128, 0, 255, 255, 255, 73];
    let midpoint = ((128.0_f64 / 255.0 + 0.055) / 1.055).powf(2.4) as f32;
    for (w, h) in [(3, 1), (1, 3)] {
        let image = make_test_image(w, h, 4, &data);
        let p = image.pixels().unwrap();
        let axis = |u| {
            if w == 3 {
                DVec2::new(u, 1.0e120)
            } else {
                DVec2::new(-1.0e120, u)
            }
        };
        for (u, scalar) in [
            (-2., 0.5),
            (-1.0 / 6.0, 1.0),
            (0., 0.5),
            (1.0 / 6.0, 0.),
            (1.0 / 3.0, midpoint / 2.),
            (0.5, midpoint),
            (2. / 3., (1. + midpoint) / 2.),
            (5. / 6., 1.),
            (4., 0.5),
            (f64::from(f32::MAX), 0.5),
        ] {
            assert!(
                p.linear_repeat(axis(u))
                    .abs_diff_eq(Vec3::splat(scalar), 1.0e-6),
                "{w}x{h}, {u}"
            );
        }
    }
    let rgb = make_test_image(1, 1, 3, &[0, 128, 255]);
    let unique = rgb.pixels().unwrap();
    assert!(unique
        .linear_repeat(DVec2::new(-1.0e240, 1.0e240))
        .abs_diff_eq(Vec3::new(0., midpoint, 1.), 1.0e-6));
}

fn fixture() -> Value {
    let img = make_test_image(
        2,
        2,
        4,
        &[
            5, 16, 222, 0, 255, 2, 10, 81, 19, 213, 50, 255, 121, 111, 131, 197,
        ],
    );
    let panel = |id, x, filter| {
        json!({
            "id":id,"position":[x,0,0], "material":{"base_color":[0.75,0.875,0.625],"roughness":0.5,"metallic":0},
            "geometry":{"kind":"mesh","positions":[[-0.66,-0.75,0],[0.66,-0.75,0],[0.66,0.75,0],[-0.66,0.75,0]],
                "normals":[[0,0,1],[0,0,1],[0,0,1],[0,0,1]],"uv":[[-0.25,1.25],[1.75,1.25],[1.75,-0.5],[-0.25,-0.5]],"indices":[0,1,2,0,2,3]},
            "base_color_texture":{"image":0,"alpha_factor":0.2,"filter":filter}
        })
    };
    json!({"version":1,"images":[img],"camera":{"eye":[0,0,3.8],"target":[0,0,0],"fov_y_deg":38},
        "light":{"direction":[0.1,0.3,1],"color":[1,1,1],"intensity":1.5},
        "objects":[panel("left",-0.7,"linear"),panel("right",0.7,"nearest")]})
}

#[test]
fn shared_native_binding_round_trip_keeps_independent_filters_and_original_png() {
    let scene = Scene::parse(&fixture().to_string()).unwrap();
    let saved = serde_json::to_value(&scene).unwrap();
    assert_eq!(
        saved["objects"][0]["base_color_texture"]["filter"],
        "linear"
    );
    assert!(saved["objects"][1]["base_color_texture"]
        .get("filter")
        .is_none());
    let world = scene.generate().unwrap();
    let mesh_paint: Vec<_> = world
        .meshes
        .iter()
        .map(|m| m.paint.as_ref().unwrap())
        .collect();
    assert!(mesh_paint[0].image.same_storage(&mesh_paint[1].image));
    assert_eq!(
        (mesh_paint[0].filter, mesh_paint[1].filter),
        (BaseColorFilter::Linear, BaseColorFilter::Nearest)
    );
    let mut bytes = Vec::new();
    glb::write_glb(&world, &mut bytes).unwrap();
    let mut recovered = Scene::empty();
    assert_eq!(
        import::into_scene(&bytes, import::ImportKind::Glb, &mut recovered)
            .unwrap_err()
            .code,
        "unsupported_texture"
    );
    assert!(recovered.objects.is_empty() && recovered.images.is_empty());
    let report = import::into_scene(
        &bytes,
        import::ImportKind::GlbLinearBaseColor,
        &mut recovered,
    )
    .unwrap();
    assert_eq!(
        (report.objects, report.vertices, report.triangles),
        (2, 8, 4)
    );
    assert_eq!(scene.images, recovered.images);
    let mut roundtrip = recovered.generate().unwrap();
    assert_eq!(world.meshes, roundtrip.meshes);
    // This geometry-only GLB round trip does not restore the authored shot.
    // Pin both camera and lighting before asserting image parity.
    roundtrip.camera = world.camera;
    roundtrip.light = world.light;
    let opts = crate::trace::TraceOptions {
        width: 23,
        height: 15,
        samples: 2,
        ..Default::default()
    };
    let trace = |world: &crate::scene::Generated| {
        crate::trace::Tracer::new(world)
            .unwrap()
            .render_hdr(&world.camera, opts)
            .unwrap()
            .pixels
    };
    assert_eq!(trace(&world), trace(&roundtrip));
    #[cfg(feature = "gpu")]
    {
        assert!(crate::gpu::Prepared::new(&world).is_ok());
        assert!(crate::gpu::Prepared::new(&roundtrip).is_ok());

        let mut outside = roundtrip.clone();
        outside.meshes[0].paint.as_mut().unwrap().alpha_cutoff = Some(0.0);
        assert_eq!(
            crate::gpu::Prepared::new(&outside).err().as_deref(),
            Some(crate::texture::LINEAR_PROFILE.1)
        );
        outside.meshes[0].paint.as_mut().unwrap().alpha_cutoff = None;
        outside.meshes[0].uv[0].x = 129.0;
        assert!(crate::gpu::Prepared::new(&outside)
            .err()
            .is_some_and(|error| error.contains("UV0")));
    }
}

#[test]
fn even_zero_cutoff_cannot_enter_linear_opaque_and_non_enumerated_filter_does_not_fall_back() {
    let mut masked = fixture();
    masked["objects"][0]["base_color_texture"]["alpha_cutoff"] = json!(0.0);
    assert_eq!(
        Scene::parse(&masked.to_string()).unwrap_err().code,
        "unsupported_texture"
    );
    for invalid in [json!("bilinear"), json!("mipmap"), Value::Null, json!(9)] {
        let mut malformed = fixture();
        malformed["objects"][0]["base_color_texture"]["filter"] = invalid;
        assert!(Scene::parse(&malformed.to_string()).is_err());
    }
}

#[test]
fn native_opaque_linear_color_and_nearest_mr_keep_both_roles_on_one_image() {
    let mut input = fixture();
    input["objects"][0]["metallic_roughness_texture"] = json!({"image":0});
    input["objects"][0]["material"]["metallic"] = json!(0.7);
    let bound = Scene::parse(&input.to_string()).unwrap();
    let bind = serde_json::to_value(&bound).unwrap();
    assert_eq!(bind["objects"][0]["base_color_texture"]["filter"], "linear");
    assert_eq!(bind["objects"][0]["metallic_roughness_texture"]["image"], 0);
    let actual = bound.generate().unwrap();
    let material = &actual.meshes[0];
    assert!(material
        .paint
        .as_ref()
        .unwrap()
        .image
        .same_storage(material.metallic_roughness.as_ref().unwrap()));
    let mut without_mr = actual.clone();
    without_mr.meshes[0].metallic_roughness = None;
    let mut nearest = actual.clone();
    nearest.meshes[0].paint.as_mut().unwrap().filter = BaseColorFilter::Nearest;
    let opts = crate::trace::TraceOptions {
        width: 31,
        height: 23,
        samples: 4,
        ..Default::default()
    };
    let trace = |world: &crate::scene::Generated| {
        crate::trace::Tracer::new(world)
            .unwrap()
            .render_hdr(&world.camera, opts)
            .unwrap()
            .pixels
    };
    let expected = trace(&actual);
    assert!(expected.iter().all(|rgb| rgb.is_finite()));
    for changed in [trace(&without_mr), trace(&nearest)] {
        assert!(
            expected
                .iter()
                .zip(changed)
                .filter(|(a, b)| **a != *b)
                .count()
                > 20
        );
    }
}

#[cfg(feature = "desktop")]
#[test]
fn varying_uv_tilted_views_filter_shading_not_camera_depth() {
    use crate::render::Renderer;
    let scene = Scene::parse(&fixture().to_string()).unwrap();
    let world = scene.generate().unwrap();
    let mut nearest = world.clone();
    nearest.meshes[0].paint.as_mut().unwrap().filter = BaseColorFilter::Nearest;
    let mut plain = world.clone();
    for m in &mut plain.meshes {
        m.paint = None;
    }
    let mut second = world.camera;
    second.eye.x = -1.375;
    second.eye.y = 0.25;
    for camera in [world.camera, second] {
        let frames = [&world, &nearest, &plain].map(|w| {
            let mut r = Renderer::new();
            r.enable_replay_phases();
            let rgb = r.render(w, &camera, 173, 93).unwrap().to_vec();
            let depth: Vec<_> = r.replay_frame().1.iter().map(|z| z.to_bits()).collect();
            assert_eq!(depth.len(), 173 * 93);
            assert!(depth.iter().any(|&v| v != 0));
            (rgb, depth)
        });
        assert_eq!(frames[0].1, frames[1].1);
        assert_eq!(frames[0].1, frames[2].1);
        assert!(
            frames[0]
                .0
                .iter()
                .zip(&frames[1].0)
                .filter(|(a, b)| a != b)
                .count()
                > 300
        );
    }
}

#[cfg(feature = "desktop")]
#[test]
fn r129_linear_text_bridge_matches_binary_raw_rgb_and_depth_words() {
    use base64::{engine::general_purpose::STANDARD, Engine};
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
    let run = |command: &str, action: &str, input: &Path, output: &Path, profile| {
        let mut args = vec![command, action, input.to_str().unwrap()];
        if profile {
            args.push(import::PRESERVE_LINEAR_BASE_COLOR);
        }
        args.extend(["--out", output.to_str().unwrap()]);
        let words: Vec<_> = args.iter().map(|&s| s.to_owned()).collect();
        let opts = crate::Options::parse(&words).unwrap();
        serde_json::from_str::<Value>(&crate::execute(&opts).unwrap()).unwrap()
    };
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let scratch =
        Scratch(std::env::temp_dir().join(format!("rz-r129-gltf-{}-{nonce}", std::process::id())));
    let assets = scratch.0.join("source-assets");
    let isolated = scratch.0.join("only-text");
    fs::create_dir_all(&assets).unwrap();
    fs::create_dir(&isolated).unwrap();
    // Same independently authored chart as the real CLI proof script, not
    // a texture or GLB authored by the engine being tested.
    let encoded = include_str!("../tests/fixtures/r129-linear-text-swatches.glb.b64");
    let raw = STANDARD
        .decode(encoded.lines().collect::<String>())
        .unwrap();
    assert_eq!(&raw[0..4], b"glTF");
    let glb_path = assets.join("independent.glb");
    let glb_project = assets.join("binary-source.json");
    fs::write(&glb_path, raw).unwrap();
    assert_eq!(
        run("import", "--asset", &glb_path, &glb_project, true)["linear_objects"],
        9
    );

    let glb_exchange = assets.join("binary-roundtrip.glb");
    run("export", "--scene", &glb_project, &glb_exchange, false);
    let binary = assets.join("binary-roundtrip.json");
    run("import", "--asset", &glb_exchange, &binary, true);

    let text_path = isolated.join("only.GlTF");
    let report = run("export", "--scene", &glb_project, &text_path, false);
    assert_eq!(report["scope"], "static_self_contained");
    assert_eq!(fs::read_dir(&isolated).unwrap().count(), 1);
    let text = isolated.join("text-roundtrip.json");
    run("import", "--asset", &text_path, &text, true);
    assert_eq!(fs::read_dir(&isolated).unwrap().count(), 2);
    assert_eq!(fs::read(&binary).unwrap(), fs::read(&text).unwrap());

    let scene = |path| {
        Scene::parse(&fs::read_to_string(path).unwrap())
            .unwrap()
            .generate()
            .unwrap()
    };
    let [binary, text] = [binary.as_path(), text.as_path()].map(scene);
    assert_eq!(binary.meshes, text.meshes);
    let mut straight = binary.camera;
    straight.eye = Vec3::new(0.0, 0.0, 5.0);
    straight.target = Vec3::ZERO;
    straight.fov_y_deg = 32.0;
    let mut oblique = straight;
    oblique.eye = Vec3::new(-1.125, 0.5, 5.5);
    let render = |world: &crate::scene::Generated, camera: &crate::scene::Camera| {
        let mut frame = crate::render::Renderer::new();
        frame.enable_replay_phases();
        let rgb = frame.render(world, camera, 225, 99).unwrap().to_vec();
        let depth: Vec<_> = frame.replay_frame().1.iter().map(|z| z.to_bits()).collect();
        assert_eq!(depth.len(), 225 * 99);
        assert!(depth.iter().any(|&v| v != 0));
        (rgb, depth)
    };
    for camera in [straight, oblique] {
        assert_eq!(render(&binary, &camera), render(&text, &camera));
    }
}
