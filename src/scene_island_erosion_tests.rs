use super::*;
use crate::scene::{Geometry, Scene};
use serde_json::json;

#[test]
fn one_ridge_uses_simultaneous_conservative_transfers_and_never_touches_locks() {
    let mut values = [8.; 25];
    for z in 1..4 {
        for x in 1..4 {
            values[z * 5 + x] = 2.;
        }
    }
    values[12] = 10.;
    values[13] = 0.;
    values[18] = -0.5;
    let old = values;
    let limits = [[1.; 4]; 2];
    relax(&mut values, [&limits[0], &limits[1]], 1, 0., "test").unwrap();
    let mut hand = old;
    hand[12] = 7.375;
    for i in [7, 11, 17] {
        hand[i] = 2.875;
    }
    assert_eq!(values, hand);
    relax(&mut values, [&limits[0], &limits[1]], 1, 0., "test").unwrap();
    hand[12] = 6.0625;
    for i in [7, 11, 17] {
        hand[i] = 3.3125;
    }
    assert_eq!(values, hand);
    assert_eq!(old.iter().sum::<f64>(), values.iter().sum::<f64>());
}

#[test]
fn pauses_below_talus_or_with_no_valid_neighbours() {
    let mut h = [2.; 25];
    h[12] = 2.5;
    h[13] = -0.25;
    h[14] = 5000.;
    h[0] = -0.;
    let original = h;
    for limit in [1., 4.] {
        relax(&mut h, [&[limit; 4], &[limit; 4]], 16, 0., "test").unwrap();
        assert_eq!(h.map(f64::to_bits), original.map(f64::to_bits));
    }
}

#[test]
fn rejects_sub_word_world_transport_instead_of_claiming_a_change() {
    let mut h = [2.; 25];
    h[12] += 0.00004;
    let err = relax(&mut h, [&[0.00001; 4], &[0.00001; 4]], 2, 8192., "test")
        .expect_err("every intended transfer falls into the same world f32 word");
    assert_eq!(err.code, "insufficient_precision");
}

#[test]
fn emitted_sample_ordinal_matches_legacy_axis_across_the_selected_cap() {
    for n in 8..=MAX_RESOLUTION {
        for i in 0..=n {
            assert_eq!(sample_index(grid_axis(i, n), n), i as usize);
        }
    }
    assert_eq!(
        2 * (MAX_RESOLUTION as usize + 1).pow(2) * size_of::<f64>(),
        414_736
    );
}

#[test]
fn thermal_erosion_is_an_explicit_named_version_one_island_option() {
    let mut original = serde_json::to_value(Scene::demo()).unwrap();
    let branch = &mut original["objects"][0]["geometry"];
    assert!(branch.get("thermal_erosion").is_none());
    *branch = json!({"kind":"island","seed":48291,"size":12,"height":2.65,"resolution":132,"palms":2,
                 "thermal_erosion":{"iterations":8,"talus_degrees":32}});
    let enabled = Scene::parse(&original.to_string()).unwrap();
    assert!(matches!(
        enabled.objects[0].geometry,
        Geometry::Island {
            thermal_erosion: Some(_),
            ..
        }
    ));
    let saved = serde_json::to_value(enabled).unwrap();
    let option = &saved["objects"][0]["geometry"]["thermal_erosion"];
    assert_eq!(option["iterations"].as_u64(), Some(8));
    assert_eq!(option["talus_degrees"].as_f64(), Some(32.));
    for bad in [
        json!(null),
        json!([8, 32]),
        json!({"iterations":8,"talus_degrees":32,"water":true}),
    ] {
        let mut scene = original.clone();
        scene["objects"][0]["geometry"]["thermal_erosion"] = bad;
        assert_eq!(
            Scene::parse(&scene.to_string()).unwrap_err().code,
            "invalid_json"
        );
    }
    let mut unsupported = original.clone();
    unsupported["objects"][1]["geometry"]["thermal_erosion"] =
        json!({"iterations":1,"talus_degrees":32});
    assert_eq!(
        Scene::parse(&unsupported.to_string()).unwrap_err().code,
        "invalid_json"
    );
    for (field, invalid) in [
        ("iterations", 0),
        ("iterations", 17),
        ("talus_degrees", 14),
        ("talus_degrees", 49),
    ] {
        let mut scene = original.clone();
        scene["objects"][0]["geometry"]["thermal_erosion"][field] = json!(invalid);
        let err = Scene::parse(&scene.to_string()).unwrap_err();
        assert_eq!(err.code, "invalid_range");
        assert!(err.path.ends_with(field));
    }
    original["objects"][0]["geometry"]["resolution"] = json!(161);
    assert_eq!(
        Scene::parse(&original.to_string()).unwrap_err().code,
        "budget_exceeded"
    );
    original["objects"][0]["geometry"]
        .as_object_mut()
        .unwrap()
        .remove("thermal_erosion");
    assert!(Scene::parse(&original.to_string()).is_ok());
}

#[cfg(all(feature = "desktop", target_os = "linux", target_arch = "x86_64"))]
#[test]
#[ignore = "external actual CLI plus frozen renderer raw f32 witness"]
fn r134_island_native_raw() {
    use crate::render::Renderer;
    use std::{
        fs,
        io::{BufWriter, Write},
        path::PathBuf,
    };

    let dir = PathBuf::from(
        std::env::var_os("ROZZ_R134_ISLAND_RAW_STAGED").expect("staged terrain proof folder"),
    );
    let new_writer = |file_path| {
        BufWriter::new(
            fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(file_path)
                .unwrap(),
        )
    };
    for seed in [48291, 73129] {
        for variant in ["base", "on"] {
            let tag = format!("{seed}.{variant}");
            let source = fs::read_to_string(dir.join(format!("{tag}.scene.json"))).unwrap();
            let scene = Scene::parse(&source).unwrap();
            let world = scene.generate().unwrap();
            let mut r = Renderer::new();
            r.render(&world, &world.camera, 640, 360).unwrap();
            let (rgb, depth) = r.into_atlas_planes();
            let mut color = new_writer(dir.join(format!("{tag}.native.rgb")));
            let mut z = new_writer(dir.join(format!("{tag}.native.depth")));
            for px in rgb {
                color
                    .write_all(&[(px >> 16) as u8, (px >> 8) as u8, px as u8])
                    .unwrap();
            }
            for px in depth {
                z.write_all(&px.to_le_bytes()).unwrap();
            }
            color.flush().unwrap();
            z.flush().unwrap();
        }
    }
}
