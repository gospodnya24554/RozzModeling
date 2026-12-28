//! R105: shared generic decoder counters, unchanged R104 fixture helpers.
use super::{
    binding, make_scene, measure, padded_png, panel, rgb, table_kept, Arc, Binding, Decodes,
    Geometry, Image, MetallicRoughnessBinding, NormalBinding, Scene, StockTopTexture, Vec4,
    MAX_BYTES, MAX_IMAGES, MAX_SCENE_BYTES, ONE,
};

fn map(image: usize) -> Option<MetallicRoughnessBinding> {
    Some(MetallicRoughnessBinding { image })
}

fn normal(image: usize) -> Option<Box<NormalBinding>> {
    Some(Box::new(NormalBinding {
        image,
        scale: 1.,
        tangents: Arc::from(vec![Vec4::new(1., 0., 0., 1.); 3]),
    }))
}

fn rgba() -> Vec<u8> {
    let mut bytes = Vec::new();
    {
        let mut png = png::Encoder::new(&mut bytes, 3, 2);
        png.set_color(png::ColorType::Rgba);
        png.set_depth(png::BitDepth::Eight);
        let mut writer = png.write_header().unwrap();
        writer
            .write_image_data(&[201, 61, 83, 0].repeat(6))
            .unwrap();
        writer.finish().unwrap();
    }
    bytes
}

fn refuse_without_decode(scene: &mut Scene, candidate: Vec<u8>, code: &str) {
    let original = serde_json::to_vec(scene).unwrap();
    let handles = scene.images.clone(); // pin only old Arcs, not their data
    let (result, stats) = measure(|| scene.bind_metallic_roughness_png("selected", candidate));
    assert_eq!(result.expect_err("must refuse").code, code);
    assert_eq!(stats, Decodes::default());
    table_kept(scene, &handles);
    assert_eq!(serde_json::to_vec(scene).unwrap(), original);
}

#[test]
fn r105_mr_adds_one_cache_shared_with_preview_and_exact_reopened_bytes() {
    let png = rgba();
    let len = png.len();
    let mut scene = make_scene(Vec::new());
    // The target is independent of a declared MASK elsewhere in the scene.
    let mut foreign_mask = panel("foreign-mask");
    foreign_mask.base_color_texture = Some(Binding {
        filter: crate::texture::BaseColorFilter::Nearest,
        image: 0,
        alpha_factor: 0.4,
        alpha_cutoff: Some(0.),
    });
    let other = Image::new(rgb(2, 1, 25)).unwrap();
    scene.images.push(other.clone());
    scene.objects.push(foreign_mask);
    scene.validate_persistable().unwrap();
    let material = scene.objects[0].material;
    let (receipt, stats) = measure(|| {
        let receipt = scene
            .bind_metallic_roughness_png("selected", png.clone())
            .unwrap();
        scene.validate_persistable().unwrap();
        let world = scene.generate().unwrap();
        let data = world.meshes[0].metallic_roughness.as_ref().unwrap();
        assert!(data.same_storage(&scene.images[1]));
        assert_eq!(data.bytes(), png);
        assert_eq!(data.retained_bytes(), len + 3 * 2 * 4);
        assert_eq!(data.pixels().unwrap().raw_rgb8(0), [201, 61, 83]);
        assert_eq!(data.pixels().unwrap().alpha(0), 0);
        assert!(world.meshes[0].paint.is_none());
        assert!(world.meshes[1]
            .paint
            .as_ref()
            .unwrap()
            .image
            .same_storage(&other));
        receipt
    });
    assert_eq!(
        (receipt.disposition.as_str(), receipt.image),
        ("appended", 1)
    );
    assert_eq!(
        (receipt.width, receipt.height, receipt.embedded_bytes),
        (3, 2, len)
    );
    assert_eq!(stats, ONE);
    assert_eq!(scene.objects[0].material, material);
    let native = serde_json::to_string(&scene).unwrap();
    assert_eq!(receipt.compact_save_bytes, native.len());

    let (fresh, stats) = measure(|| {
        let fresh = Scene::parse(&native).unwrap();
        let world = fresh.generate().unwrap();
        assert!(world.meshes[0]
            .metallic_roughness
            .as_ref()
            .unwrap()
            .same_storage(&fresh.images[1]));
        fresh
    });
    // Expected one decoder per table row on an independent native reload;
    // subsequent generation is still a cache hit, not a file read/decoder.
    assert_eq!(
        stats,
        Decodes {
            calls: 2,
            constructors: 2,
            next_frame: 2
        }
    );
    assert!(!fresh.images[1].same_storage(&scene.images[1]));
    assert_eq!(fresh.images[1].bytes(), png);
}

#[test]
fn r105_mr_holds_current_identity_then_reuses_lowest_referenced_bytes() {
    let a = rgb(3, 2, 20);
    let b = rgb(3, 2, 22);
    let mut scene = make_scene(vec![
        Image::new(a.clone()).unwrap(),
        Image::new(a.clone()).unwrap(),
        Image::new(b.clone()).unwrap(),
    ]);
    scene.objects[0].base_color_texture = binding(0);
    scene.objects[0].normal_texture = normal(0);
    scene.objects[0].metallic_roughness_texture = map(1);
    scene.objects[0].material.roughness = 0.02;
    scene.validate_persistable().unwrap();
    let original = scene.images.clone();
    let (choices, stats) = measure(|| {
        let current = scene
            .bind_metallic_roughness_png("selected", a.clone())
            .unwrap();
        let reused = scene.bind_metallic_roughness_png("selected", b).unwrap();
        let lowest = scene.bind_metallic_roughness_png("selected", a).unwrap();
        let world = scene.generate().unwrap();
        let m = &world.meshes[0];
        assert!(m.paint.as_ref().unwrap().image.same_storage(&original[0]));
        assert!(m
            .normal_paint
            .as_ref()
            .unwrap()
            .image
            .same_storage(&original[0]));
        assert!(m
            .metallic_roughness
            .as_ref()
            .unwrap()
            .same_storage(&original[0]));
        (current, reused, lowest)
    });
    assert_eq!(
        (choices.0.disposition.as_str(), choices.0.image),
        ("unchanged", 1)
    );
    assert_eq!(
        (choices.1.disposition.as_str(), choices.1.image),
        ("reused", 2)
    );
    assert_eq!(
        (choices.2.disposition.as_str(), choices.2.image),
        ("reused", 0)
    );
    assert_eq!(stats, Decodes::default());
    assert_eq!(
        scene.objects[0].material.roughness.to_bits(),
        0.02_f32.to_bits()
    );
    table_kept(&scene, &original);
}

#[test]
fn r105_every_other_role_edge_protects_the_old_encoded_slot() {
    // Separate one-edge controls catch ignoring one role even when the other
    // role would happen to keep a maximally shared slot alive.
    for witness in [
        "own-base",
        "own-normal",
        "foreign-base",
        "foreign-normal",
        "foreign-mr",
    ] {
        let a = rgb(2, 2, 33);
        let b = rgb(2, 2, 34); // distinct encoded file, same raw G/B
        let mut scene = make_scene(vec![Image::new(a.clone()).unwrap()]);
        let mut foreign = panel("foreign");
        scene.objects[0].metallic_roughness_texture = map(0);
        scene.objects[0].material.roughness = 0.;
        match witness {
            "own-base" => scene.objects[0].base_color_texture = binding(0),
            "own-normal" => scene.objects[0].normal_texture = normal(0),
            "foreign-base" => foreign.base_color_texture = binding(0),
            "foreign-normal" => foreign.normal_texture = normal(0),
            "foreign-mr" => foreign.metallic_roughness_texture = map(0),
            _ => unreachable!(),
        }
        scene.objects.push(foreign.clone());
        scene.validate_persistable().unwrap();
        let old = scene.images[0].clone();
        let mut expected = scene.objects[0].clone();
        expected.metallic_roughness_texture = map(1);
        let (receipt, stats) = measure(|| {
            let receipt = scene
                .bind_metallic_roughness_png("selected", b.clone())
                .unwrap();
            scene.validate_persistable().unwrap();
            receipt
        });
        assert_eq!(
            (receipt.disposition.as_str(), receipt.image),
            ("appended", 1),
            "{witness}"
        );
        assert_eq!(stats, ONE, "{witness}");
        assert_eq!(scene.objects, vec![expected, foreign]);
        assert_eq!(scene.images[0].bytes(), a);
        assert!(scene.images[0].same_storage(&old));
        assert_eq!(scene.images[1].bytes(), b);
    }
}

#[test]
fn r105_mr_exclusive_slot_removes_only_its_own_final_budget_charge() {
    let mut scene = make_scene(
        (0..MAX_IMAGES)
            .map(|i| Image::new(rgb(2, 1, i as u8)).unwrap())
            .collect(),
    );
    scene.objects[0].base_color_texture = binding(0);
    scene.objects[0].metallic_roughness_texture = map(0);
    scene.objects[0].material.roughness = -0.;
    scene.validate_persistable().unwrap();
    let other_arcs = scene.images.clone();
    let replacement = rgb(2, 2, 33);
    refuse_without_decode(&mut scene, replacement.clone(), "texture_budget");
    scene.objects[0].base_color_texture = None;
    scene.validate_persistable().unwrap();
    let (receipt, stats) = measure(|| {
        scene
            .bind_metallic_roughness_png("selected", replacement.clone())
            .unwrap()
    });
    assert_eq!(
        (receipt.disposition.as_str(), receipt.image),
        ("replaced", 0)
    );
    assert_eq!(stats, ONE);
    assert_eq!(scene.images.len(), MAX_IMAGES);
    assert!(!scene.images[0].same_storage(&other_arcs[0]));
    assert_eq!(scene.images[0].bytes(), replacement);
    assert_eq!(
        scene.objects[0].material.roughness.to_bits(),
        (-0.0_f32).to_bits()
    );
    assert!(scene.images[1..]
        .iter()
        .zip(&other_arcs[1..])
        .all(|(actual, old)| actual.same_storage(old)));

    // MAX_BYTES (64 MiB) exceeds MAX_SCENE_BYTES (48 MiB) when base64-encoded
    // inline, so verify the exact encoded-byte cap directly on Budget and the
    // exclusive replacement exchange via MAX_TEXELS.
    let large = padded_png(&rgb(2, 2, 12), MAX_BYTES);
    let replacement = rgb(2, 2, 32);
    let mut byte_budget = crate::texture::Budget::default();
    byte_budget.charge(&large).unwrap();
    assert_eq!(
        byte_budget.charge(&replacement).unwrap_err().0,
        "texture_budget"
    );

    let solid = |w: u32, h: u32| {
        let mut bytes = Vec::new();
        let mut enc = png::Encoder::new(&mut bytes, w, h);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        enc.set_compression(png::Compression::Fast);
        let mut out = enc.write_header().unwrap();
        out.write_image_data(&vec![128; w as usize * h as usize * 3])
            .unwrap();
        out.finish().unwrap();
        Image::new(bytes).unwrap()
    };
    let big = solid(8192, 4096);
    let mut scene = make_scene(vec![big.clone(), big.clone(), big.clone(), big]);
    refuse_without_decode(&mut scene, replacement.clone(), "texture_budget");
    scene.objects[0].metallic_roughness_texture = map(0);
    scene.validate_persistable().unwrap();
    let (receipt, stats) = measure(|| {
        scene
            .bind_metallic_roughness_png("selected", replacement)
            .unwrap()
    });
    assert_eq!(receipt.disposition.as_str(), "replaced");
    assert_eq!(stats, ONE);
}

#[test]
fn r105_mr_stock_counts_encoded_bytes_and_texels_in_the_same_caps() {
    let png = include_bytes!("../examples/stock-top-detail-256.png");
    let stock = StockTopTexture::from_png(png.to_vec()).unwrap();
    let by_count = || {
        (0..MAX_IMAGES - 1)
            .map(|n| Image::new(rgb(2, 1, n as u8)).unwrap())
            .collect()
    };
    // MAX_BYTES (64 MiB) exceeds MAX_SCENE_BYTES (48 MiB) when base64-encoded
    // inline, so check the joint encoded-byte cap directly on Budget.
    let mut byte_budget = crate::texture::Budget::default();
    let near_cap = padded_png(&rgb(2, 2, 31), MAX_BYTES - png.len());
    byte_budget.charge(&near_cap).unwrap();
    byte_budget.charge(png).unwrap();
    assert_eq!(
        byte_budget.charge(&rgb(2, 2, 73)).unwrap_err().0,
        "texture_budget"
    );
    let by_texels = || {
        // 3×(8192×4096) + 8192×4088 = 134,152,192 = MAX_TEXELS - 256²
        [(8192, 4096), (8192, 4096), (8192, 4096), (8192, 4088)]
            .into_iter()
            .map(|(w, h)| {
                let mut bytes = Vec::new();
                let mut enc = png::Encoder::new(&mut bytes, w, h);
                enc.set_color(png::ColorType::Rgb);
                enc.set_depth(png::BitDepth::Eight);
                enc.set_compression(png::Compression::Fast);
                let mut writer = enc.write_header().unwrap();
                writer
                    .write_image_data(&vec![128; w as usize * h as usize * 3])
                    .unwrap();
                writer.finish().unwrap();
                Image::new(bytes).unwrap()
            })
            .collect()
    };
    // Build one scoped receipt at a time: 63+1 images; exact encoded cap;
    // 3×(8192×4096) + 8192×4088 generic texels + 256² stock = MAX_TEXELS.
    stock_cap(by_count(), &stock);
    stock_cap(by_texels(), &stock);
}

fn stock_cap(images: Vec<Image>, stock: &StockTopTexture) {
    let mut scene = Scene::parse(include_str!("../examples/human-stock-top.scene.json")).unwrap();
    scene.objects.push(panel("selected"));
    scene.images = images;
    scene.attach_stock_top_texture(stock.clone()).unwrap();
    assert_eq!(stock.decode_entries(), 1);
    refuse_without_decode(&mut scene, rgb(2, 2, 73), "texture_budget");
    let retained = scene
        .stock_athletic_top
        .as_ref()
        .unwrap()
        .texture
        .as_ref()
        .unwrap();
    assert_eq!(retained.decode_entries(), 1);
    assert!(retained
        .image()
        .unwrap()
        .same_storage(stock.image().unwrap()));
}

#[test]
fn r105_mr_target_shape_and_compact_native_cap_precede_decode() {
    let a = rgb(2, 2, 33);
    let mut masked = make_scene(vec![Image::new(a.clone()).unwrap()]);
    masked.objects[0].base_color_texture = Some(Binding {
        filter: crate::texture::BaseColorFilter::Nearest,
        image: 0,
        alpha_factor: 1.,
        alpha_cutoff: Some(0.), // even this valid declared MASK is refused
    });
    masked.validate_persistable().unwrap();
    refuse_without_decode(&mut masked, a, "metallic_roughness_texture_mask");

    let mut no_uv = make_scene(Vec::new());
    let Geometry::Mesh { uv, .. } = &mut no_uv.objects[0].geometry else {
        unreachable!()
    };
    uv.clear();
    no_uv.validate_persistable().unwrap();
    refuse_without_decode(
        &mut no_uv,
        rgb(2, 2, 33),
        "metallic_roughness_texture_target",
    );

    let mut scene = make_scene(vec![Image::new(padded_png(
        &rgb(2, 2, 33),
        35 * 1024 * 1024,
    ))
    .unwrap()]);
    scene.objects.push(panel("large-native-descriptor"));
    let margin = MAX_SCENE_BYTES - scene.compact_save_size().unwrap();
    let Geometry::Mesh { indices, .. } = &mut scene.objects[1].geometry else {
        unreachable!()
    };
    indices.extend((0..(margin - 32) / 6).flat_map(|_| [0, 1, 2]));
    scene.validate_persistable().unwrap();
    assert!((32..38).contains(&(MAX_SCENE_BYTES - scene.compact_save_size().unwrap())));
    refuse_without_decode(&mut scene, rgb(3, 2, 90), "budget_exceeded");
}

#[test]
fn r105_mr_bad_checksum_is_one_attempt_and_preserves_a_shared_role_graph() {
    let mut scene = make_scene(vec![Image::new(rgb(2, 2, 33)).unwrap()]);
    scene.objects[0].base_color_texture = binding(0);
    scene.objects[0].metallic_roughness_texture = map(0);
    scene.validate_persistable().unwrap();
    let table = scene.images.clone();
    let native = serde_json::to_vec(&scene).unwrap();
    let mut candidate = rgb(3, 2, 34);
    let at = candidate.windows(4).position(|x| x == b"IDAT").unwrap();
    let n = u32::from_be_bytes(candidate[at - 4..at].try_into().unwrap()) as usize;
    candidate[at + 4 + n] ^= 1;
    let (result, stats) = measure(|| scene.bind_metallic_roughness_png("selected", candidate));
    assert_eq!(
        result.expect_err("corrupt candidate must fail").code,
        "invalid_texture"
    );
    assert_eq!((stats.calls, stats.constructors), (1, 1));
    assert!(stats.next_frame <= 1);
    table_kept(&scene, &table);
    assert_eq!(serde_json::to_vec(&scene).unwrap(), native);
}
