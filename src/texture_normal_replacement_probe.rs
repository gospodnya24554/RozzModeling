//! R106: count actual forward-role scans separately from generic PNG decode.
use super::{
    binding, make_scene, measure, padded_png, panel, rgb, table_kept, Arc, Binding, Cell, Decodes,
    Geometry, Image, MetallicRoughnessBinding, NormalBinding, Scene, StockTopTexture, Vec2, Vec3,
    Vec4, MAX_BYTES, MAX_IMAGES, MAX_SCENE_BYTES, ONE,
};
use crate::texture::MAX_TANGENT_VERTICES;

thread_local! {
    static SCANS: Cell<Option<usize>> = const { Cell::new(None) };
}

pub(super) fn scanned() {
    SCANS.with(|slot| {
        if let Some(n) = slot.get() {
            slot.set(Some(n + 1));
        }
    });
}

fn observed<T>(operation: impl FnOnce() -> T) -> (T, Decodes, usize) {
    struct Reset<'a>(&'a Cell<Option<usize>>);
    impl Drop for Reset<'_> {
        fn drop(&mut self) {
            self.0.set(None);
        }
    }
    SCANS.with(|slot| {
        assert!(slot.replace(Some(0)).is_none());
        let _reset = Reset(slot);
        let (result, decodes) = measure(operation);
        (
            result,
            decodes,
            slot.take().expect("active normal scan measurement"),
        )
    })
}

fn data(blue: u8, alpha: u8) -> Vec<u8> {
    let mut bytes = Vec::new();
    {
        let mut png = png::Encoder::new(&mut bytes, 3, 2);
        png.set_color(png::ColorType::Rgba);
        png.set_depth(png::BitDepth::Eight);
        let mut writer = png.write_header().unwrap();
        writer
            .write_image_data(&[163, 91, blue, alpha].repeat(6))
            .unwrap();
        writer.finish().unwrap();
    }
    bytes
}

fn install_frames(object: &mut crate::scene::Object, image: usize, scale: f32, n: usize) {
    object.normal_texture = Some(Box::new(NormalBinding {
        image,
        scale,
        // A non-axis-default authored basis, retaining signed-zero bits and
        // negative handedness. The binding is not permitted to regenerate it.
        tangents: Arc::from(vec![Vec4::new(-0., 1., 0., -1.); n]),
    }));
}

fn normal(object: &crate::scene::Object) -> &NormalBinding {
    object.normal_texture.as_deref().unwrap()
}

struct HeldFrame {
    binding_address: *const NormalBinding,
    tangents: Arc<[Vec4]>,
    scale_bits: u32,
}

impl HeldFrame {
    fn new(object: &crate::scene::Object) -> Self {
        let b = normal(object);
        Self {
            binding_address: b,
            tangents: Arc::clone(&b.tangents),
            scale_bits: b.scale.to_bits(),
        }
    }

    fn verify(&self, object: &crate::scene::Object, image: usize) {
        let b = normal(object);
        assert!(std::ptr::eq(b, self.binding_address));
        assert!(Arc::ptr_eq(&self.tangents, &b.tangents));
        assert_eq!(b.scale.to_bits(), self.scale_bits);
        assert_eq!(b.image, image);
    }
}

fn source(images: Vec<Image>, scale: f32) -> Scene {
    let mut scene = make_scene(images);
    install_frames(&mut scene.objects[0], 0, scale, 3);
    scene.validate_persistable().unwrap();
    scene
}

fn before_inflate_refusal(scene: &mut Scene, candidate: Vec<u8>, code: &str) {
    let native = serde_json::to_vec(scene).unwrap();
    let table = scene.images.clone();
    let target = scene
        .objects
        .iter()
        .position(|o| o.id == "selected")
        .unwrap();
    let normal = scene.objects[target]
        .normal_texture
        .as_ref()
        .map(|b| (HeldFrame::new(&scene.objects[target]), b.image));
    let (result, decodes, scans) = observed(|| scene.replace_normal_png("selected", candidate));
    assert_eq!(result.expect_err("must refuse").code, code);
    assert_eq!((decodes, scans), (Decodes::default(), 0));
    if let Some((held, image)) = normal {
        held.verify(&scene.objects[target], image);
    }
    table_kept(scene, &table);
    assert_eq!(serde_json::to_vec(scene).unwrap(), native);
}

#[test]
fn r106_reused_albedo_requires_a_forward_scan_even_with_zero_alpha_and_scale() {
    let candidate = data(127, 0);
    let mut scene = source(
        vec![
            Image::new(rgb(2, 1, 21)).unwrap(),
            Image::new(candidate.clone()).unwrap(),
        ],
        -0.,
    );
    scene.objects[0].base_color_texture = binding(1);
    scene.validate_persistable().unwrap();
    let old = scene.images.clone();
    let frame = HeldFrame::new(&scene.objects[0]);
    let before = serde_json::to_vec(&scene).unwrap();
    let warm_albedo = old[1].pixels().unwrap();
    assert_eq!(warm_albedo.forward_normals.get(), None);
    assert_eq!(warm_albedo.raw_rgb8(0)[2], 127);
    assert_eq!(warm_albedo.alpha(0), 0);
    for expected_scans in [1, 0] {
        let (result, decodes, scans) =
            observed(|| scene.replace_normal_png("selected", candidate.clone()));
        let error = result.expect_err("a cached albedo can still fail the normal data profile");
        assert_eq!(
            (error.code, error.path.as_str()),
            ("unsupported_texture", "--png")
        );
        assert_eq!((decodes, scans), (Decodes::default(), expected_scans));
        // Failed role check may cache the boolean on that same image but must
        // not touch persistent bytes, the binding/index or frame allocation.
        assert_eq!(warm_albedo.forward_normals.get(), Some(&false));
        frame.verify(&scene.objects[0], 0);
        table_kept(&scene, &old);
        assert_eq!(serde_json::to_vec(&scene).unwrap(), before);
    }
}

#[test]
fn r106_valid_albedo_reuse_scans_once_without_decode_and_uses_current_slot_again() {
    let candidate = data(128, 0);
    let mut scene = source(
        vec![
            Image::new(rgb(2, 1, 22)).unwrap(),
            Image::new(candidate.clone()).unwrap(),
            Image::new(candidate.clone()).unwrap(),
        ],
        1.375,
    );
    scene.objects[0].base_color_texture = binding(2);
    scene.validate_persistable().unwrap();
    let old = scene.images.clone();
    let frame = HeldFrame::new(&scene.objects[0]);
    assert!(!old[1].same_storage(&old[2]));
    assert_eq!(old[1].pixels().unwrap().forward_normals.get(), None);
    let (receipt, decodes, scans) = observed(|| {
        let receipt = scene
            .replace_normal_png("selected", candidate.clone())
            .unwrap();
        scene.validate_persistable().unwrap();
        let world = scene.generate().unwrap();
        let object = &world.meshes[0];
        assert!(object
            .normal_paint
            .as_ref()
            .unwrap()
            .image
            .same_storage(&old[1]));
        assert!(object.paint.as_ref().unwrap().image.same_storage(&old[2]));
        receipt
    });
    assert_eq!((receipt.disposition.as_str(), receipt.image), ("reused", 1));
    assert_eq!((decodes, scans), (Decodes::default(), 1));
    let (receipt, decodes, scans) =
        observed(|| scene.replace_normal_png("selected", candidate).unwrap());
    assert_eq!(
        (receipt.disposition.as_str(), receipt.image),
        ("unchanged", 1)
    );
    assert_eq!((decodes, scans), (Decodes::default(), 0));
    assert_eq!(old[1].pixels().unwrap().forward_normals.get(), Some(&true));
    assert_eq!(old[2].pixels().unwrap().forward_normals.get(), None);
    frame.verify(&scene.objects[0], 1);
    table_kept(&scene, &old);
}

#[test]
fn r106_each_other_image_edge_protects_the_old_slot() {
    for witness in [
        "own-base",
        "own-mr",
        "foreign-base",
        "foreign-normal",
        "foreign-mr",
    ] {
        let original = rgb(2, 2, 33);
        let mut scene = source(vec![Image::new(original.clone()).unwrap()], 1.375);
        let mut foreign = panel("foreign");
        match witness {
            "own-base" => scene.objects[0].base_color_texture = binding(0),
            "own-mr" => {
                scene.objects[0].metallic_roughness_texture =
                    Some(MetallicRoughnessBinding { image: 0 })
            }
            "foreign-base" => foreign.base_color_texture = binding(0),
            "foreign-normal" => install_frames(&mut foreign, 0, 0.75, 3),
            "foreign-mr" => {
                foreign.metallic_roughness_texture = Some(MetallicRoughnessBinding { image: 0 })
            }
            _ => unreachable!(),
        }
        scene.objects.push(foreign.clone());
        scene.validate_persistable().unwrap();
        let frame = HeldFrame::new(&scene.objects[0]);
        let (base, mr) = (
            scene.objects[0].base_color_texture,
            scene.objects[0].metallic_roughness_texture,
        );
        let old = scene.images[0].clone();
        let candidate = data(129, 0);
        let (receipt, decodes, scans) = observed(|| {
            let receipt = scene
                .replace_normal_png("selected", candidate.clone())
                .unwrap();
            let meshes = scene.generate().unwrap();
            let map = meshes.meshes[0].normal_paint.as_ref().unwrap();
            assert!(map.image.same_storage(&scene.images[1]));
            assert!(Arc::ptr_eq(&map.tangents, &frame.tangents));
            assert_eq!(map.scale.value().to_bits(), frame.scale_bits);
            receipt
        });
        assert_eq!(
            (receipt.disposition.as_str(), receipt.image),
            ("appended", 1),
            "{witness}"
        );
        assert_eq!((decodes, scans), (ONE, 1), "{witness}");
        assert!(scene.images[0].same_storage(&old));
        assert_eq!(scene.images[0].bytes(), original);
        assert_eq!(scene.images[1].bytes(), candidate);
        assert_eq!(scene.objects[0].base_color_texture, base);
        assert_eq!(scene.objects[0].metallic_roughness_texture, mr);
        assert_eq!(scene.objects[1], foreign);
        frame.verify(&scene.objects[0], 1);
    }
}

fn indexed_panel(id: &str, n: usize, image: usize) -> crate::scene::Object {
    let mut object = panel(id);
    let positions = (0..n)
        .map(|i| [Vec3::ZERO, Vec3::X, Vec3::Y][i % 3])
        .collect();
    let uv = (0..n)
        .map(|i| [Vec2::ZERO, Vec2::X, Vec2::Y][i % 3])
        .collect();
    // Short, local indices and small exact coordinates keep this complete
    // maximum-aggregate tangent case inside the real 2 MiB native budget.
    let mut indices: Vec<_> = (0..n as u32).collect();
    match n % 3 {
        1 => indices.extend([1, 2]),
        2 => indices.push(2),
        _ => {}
    }
    object.geometry = Geometry::Mesh {
        positions,
        indices,
        normals: vec![Vec3::Z; n],
        uv,
    };
    install_frames(&mut object, image, 1.375, n);
    object
}

#[test]
fn r106_exclusive_at_tangent_and_image_count_caps_keeps_the_original_array() {
    let mut scene = make_scene(
        (0..MAX_IMAGES)
            .map(|n| Image::new(rgb(2, 1, n as u8)).unwrap())
            .collect(),
    );
    scene.objects.clear();
    scene.objects.push(indexed_panel("selected", 8192, 0));
    let other_count = (MAX_TANGENT_VERTICES - 8192) / 1024;
    for i in 0..other_count {
        scene
            .objects
            .push(indexed_panel(&format!("other-{i}"), 1024, 1));
    }
    assert_eq!(
        scene
            .objects
            .iter()
            .map(|o| normal(o).tangents.len())
            .sum::<usize>(),
        MAX_TANGENT_VERTICES
    );
    scene.validate_persistable().unwrap();
    let frame = HeldFrame::new(&scene.objects[0]);
    let old = scene.images.clone();
    let candidate = data(130, 0);
    let (receipt, decodes, scans) = observed(|| {
        scene
            .replace_normal_png("selected", candidate.clone())
            .unwrap()
    });
    assert_eq!(
        (receipt.disposition.as_str(), receipt.image),
        ("replaced", 0)
    );
    assert_eq!((decodes, scans), (ONE, 1));
    frame.verify(&scene.objects[0], 0);
    assert_eq!(scene.images.len(), MAX_IMAGES);
    assert_eq!(
        receipt.compact_save_bytes,
        scene.compact_save_size().unwrap()
    );
    assert_eq!(scene.images[0].bytes(), candidate);
    assert!(!scene.images[0].same_storage(&old[0]));
    assert!(scene.images[1..]
        .iter()
        .zip(&old[1..])
        .all(|(now, then)| now.same_storage(then)));
}

fn stock_cap(images: Vec<Image>, stock: &StockTopTexture) {
    let mut scene = Scene::parse(include_str!("../examples/human-stock-top.scene.json")).unwrap();
    let mut target = panel("selected");
    install_frames(&mut target, 0, 1.375, 3);
    target.base_color_texture = binding(0); // replacement must append
    scene.objects.push(target);
    scene.images = images;
    scene.attach_stock_top_texture(stock.clone()).unwrap();
    before_inflate_refusal(&mut scene, data(129, 0), "texture_budget");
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
fn r106_preview_never_inflates_or_scans_candidate_past_joint_caps() {
    let png = include_bytes!("../examples/stock-top-detail-256.png");
    let stock = StockTopTexture::from_png(png.to_vec()).unwrap();
    stock_cap(
        (0..MAX_IMAGES - 1)
            .map(|n| Image::new(rgb(2, 1, n as u8)).unwrap())
            .collect(),
        &stock,
    );
    // MAX_BYTES (64 MiB) exceeds MAX_SCENE_BYTES (48 MiB) when base64-encoded
    // inline, so check the joint encoded-byte cap directly on Budget.
    let mut byte_budget = crate::texture::Budget::default();
    let near_cap = padded_png(&rgb(2, 2, 31), MAX_BYTES - png.len());
    byte_budget.charge(&near_cap).unwrap();
    byte_budget.charge(png).unwrap();
    assert_eq!(
        byte_budget.charge(&data(129, 0)).unwrap_err().0,
        "texture_budget"
    );
    let by_texels = [(8192, 4096), (8192, 4096), (8192, 4096), (8192, 4088)]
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
        .collect();
    stock_cap(by_texels, &stock);

    let mut scene = source(
        vec![Image::new(padded_png(&rgb(2, 1, 21), 35 * 1024 * 1024)).unwrap()],
        1.375,
    );
    scene.objects[0].base_color_texture = binding(0);
    scene.objects.push(panel("large-native-descriptor"));
    let rest = MAX_SCENE_BYTES - scene.compact_save_size().unwrap();
    let Geometry::Mesh { indices, .. } = &mut scene.objects[1].geometry else {
        unreachable!()
    };
    indices.extend((0..(rest - 32) / 6).flat_map(|_| [0, 1, 2]));
    scene.validate_persistable().unwrap();
    assert!((32..38).contains(&(MAX_SCENE_BYTES - scene.compact_save_size().unwrap())));
    before_inflate_refusal(&mut scene, data(129, 0), "budget_exceeded");
}

#[test]
fn r106_missing_frame_and_declared_mask_are_refused_before_any_new_work() {
    let mut bare = make_scene(Vec::new());
    before_inflate_refusal(&mut bare, data(129, 0), "normal_texture_target");
    let original = data(129, 0);
    let mut scene = source(vec![Image::new(original.clone()).unwrap()], 1.375);
    scene.objects[0].base_color_texture = Some(Binding {
        filter: crate::texture::BaseColorFilter::Nearest,
        image: 0,
        alpha_factor: 0.7,
        alpha_cutoff: Some(0.),
    });
    scene.validate_persistable().unwrap();
    before_inflate_refusal(&mut scene, original, "normal_texture_mask");
}

#[test]
fn r106_novel_nonforward_png_rolls_back_exact_original_normal_slot() {
    let mut scene = source(vec![Image::new(rgb(2, 2, 33)).unwrap()], 1.375);
    let before = serde_json::to_vec(&scene).unwrap();
    let frame = HeldFrame::new(&scene.objects[0]);
    let old = scene.images.clone();
    let (result, decodes, scans) = observed(|| scene.replace_normal_png("selected", data(127, 0)));
    let error = result.expect_err("B127 not forward");
    assert_eq!(
        (error.code, error.path.as_str()),
        ("unsupported_texture", "--png")
    );
    assert_eq!((decodes, scans), (ONE, 1));
    frame.verify(&scene.objects[0], 0);
    table_kept(&scene, &old);
    assert_eq!(serde_json::to_vec(&scene).unwrap(), before);
}
