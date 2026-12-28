//! R104 diagnostic: actual generic PNG decoder work, not cache call counts.
use super::{Binding, Image, MetallicRoughnessBinding, NormalBinding, MAX_BYTES, MAX_IMAGES};
use crate::scene::{Geometry, Material, Object, Scene, StockTopTexture, MAX_SCENE_BYTES};
use glam::{Vec2, Vec3, Vec4};
use std::{cell::Cell, sync::Arc};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Decodes {
    calls: usize,
    constructors: usize,
    next_frame: usize,
}

const ONE: Decodes = Decodes {
    calls: 1,
    constructors: 1,
    next_frame: 1,
};

thread_local! {
    static ACTIVE: Cell<Option<Decodes>> = const { Cell::new(None) };
}

fn note(f: impl FnOnce(&mut Decodes)) {
    ACTIVE.with(|slot| {
        if let Some(mut stats) = slot.get() {
            f(&mut stats);
            slot.set(Some(stats));
        }
    });
}

pub(super) fn entered_decode() {
    note(|stats| stats.calls += 1);
}

pub(super) fn constructed_decoder() {
    note(|stats| stats.constructors += 1);
}

pub(super) fn requested_pixels() {
    note(|stats| stats.next_frame += 1);
}

fn measure<T>(operation: impl FnOnce() -> T) -> (T, Decodes) {
    struct Reset<'a>(&'a Cell<Option<Decodes>>);
    impl Drop for Reset<'_> {
        fn drop(&mut self) {
            self.0.set(None);
        }
    }
    ACTIVE.with(|slot| {
        assert!(slot.replace(Some(Decodes::default())).is_none());
        let _reset = Reset(slot);
        (operation(), slot.take().expect("active PNG measurement"))
    })
}

#[cfg(feature = "desktop")]
pub(crate) fn measured_generic_inflate<T>(op: impl FnOnce() -> T) -> (T, [usize; 3]) {
    let (result, visits) = measure(op);
    (
        result,
        [visits.calls, visits.constructors, visits.next_frame],
    )
}

fn panel(id: &str) -> Object {
    Object {
        double_sided: false,
        id: id.into(),
        position: Vec3::ZERO,
        material: Material {
            base_color: Vec3::splat(0.65),
            roughness: 0.6,
            metallic: 0.1,
        },
        geometry: Geometry::Mesh {
            positions: vec![Vec3::ZERO, Vec3::X, Vec3::Y],
            indices: vec![0, 1, 2],
            normals: vec![Vec3::Z; 3],
            uv: vec![Vec2::ZERO, Vec2::X, Vec2::Y],
        },
        base_color_texture: None,
        normal_texture: None,
        metallic_roughness_texture: None,
    }
}

fn rgb(width: u32, height: u32, tone: u8) -> Vec<u8> {
    let mut bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut bytes, width, height);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().unwrap();
        writer
            .write_image_data(&[tone, 128, 255].repeat(width as usize * height as usize))
            .unwrap();
        writer.finish().unwrap();
    }
    bytes
}

fn padded_png(bytes: &[u8], exact: usize) -> Vec<u8> {
    // Valid ignored text metadata exercises the *encoded byte* budget while
    // keeping pixel dimensions tiny. No corruption or inflater error involved.
    let insertion = bytes.len() - 12;
    assert_eq!(&bytes[insertion + 4..insertion + 8], b"IEND");
    let chunk_bytes = exact - bytes.len() - 12;
    let mut marked = Vec::with_capacity(exact);
    marked.extend_from_slice(&bytes[..insertion]);
    marked.extend_from_slice(&(chunk_bytes as u32).to_be_bytes());
    let crc_at = marked.len();
    marked.extend_from_slice(b"tEXtComment\0");
    marked.resize(crc_at + 4 + chunk_bytes, b'x');
    let crc = crc32fast::hash(&marked[crc_at..]);
    marked.extend_from_slice(&crc.to_be_bytes());
    marked.extend_from_slice(&bytes[insertion..]);
    assert_eq!(marked.len(), exact);
    marked
}

fn make_scene(images: Vec<Image>) -> Scene {
    let mut scene = Scene::demo();
    scene.objects = vec![panel("selected")];
    scene.images = images;
    scene.validate_persistable().unwrap();
    scene
}

fn binding(image: usize) -> Option<Binding> {
    Some(Binding {
        filter: crate::texture::BaseColorFilter::Nearest,
        image,
        alpha_factor: 1.,
        alpha_cutoff: None,
    })
}

fn table_kept(scene: &Scene, previous: &[Image]) {
    assert_eq!(scene.images.len(), previous.len());
    assert!(scene
        .images
        .iter()
        .zip(previous)
        .all(|(current, old)| current.same_storage(old)));
}

fn refuse_without_decode(scene: &mut Scene, bytes: Vec<u8>, code: &str) {
    let table = scene.images.clone(); // pin only descriptors, not another payload
    let before = serde_json::to_vec(scene).unwrap();
    let (result, stats) = measure(|| scene.bind_base_color_png("selected", bytes));
    assert_eq!(result.expect_err("must refuse").code, code);
    assert_eq!(stats, Decodes::default());
    table_kept(scene, &table);
    assert_eq!(serde_json::to_vec(scene).unwrap(), before);
}

#[test]
fn r104_distinct_append_inflates_once_and_shares_with_generated_mesh() {
    let png = rgb(3, 2, 20);
    let size = png.len();
    let mut scene = make_scene(Vec::new());
    let (report, stats) = measure(|| {
        let report = scene.bind_base_color_png("selected", png.clone()).unwrap();
        assert_eq!(
            (report.width, report.height, report.embedded_bytes),
            (3, 2, size)
        );
        assert_eq!(report.image, 0);
        scene.validate_persistable().unwrap();
        let world = scene.generate().unwrap();
        let stored = &scene.images[0];
        let rendered = &world.meshes[0].paint.as_ref().unwrap().image;
        assert!(stored.same_storage(rendered));
        assert_eq!(stored.bytes(), png);
        assert_eq!(stored.retained_bytes(), size + 3 * 2 * 3);
        assert!(std::ptr::eq(
            stored.pixels().unwrap(),
            rendered.pixels().unwrap()
        ));
        report
    });
    assert_eq!(report.disposition.as_str(), "appended");
    assert_eq!(stats, ONE);

    // A genuinely new native load is allowed one new decode rather than
    // assuming the old live Arc still exists. Its derived mesh shares it.
    let compact = serde_json::to_string(&scene).unwrap();
    let (fresh, stats) = measure(|| {
        let fresh = Scene::parse(&compact).unwrap();
        let world = fresh.generate().unwrap();
        assert!(world.meshes[0]
            .paint
            .as_ref()
            .unwrap()
            .image
            .same_storage(&fresh.images[0]));
        fresh
    });
    assert_eq!(stats, ONE);
    assert!(!fresh.images[0].same_storage(&scene.images[0]));
    assert_eq!(fresh.images[0].bytes(), scene.images[0].bytes());
}

#[test]
fn r104_unchanged_prefers_current_and_reuse_uses_lowest_without_inflating() {
    let a = rgb(3, 2, 20);
    let b = rgb(3, 2, 21);
    let mut scene = make_scene(vec![
        Image::new(a.clone()).unwrap(),
        Image::new(a.clone()).unwrap(),
        Image::new(b.clone()).unwrap(),
    ]);
    let previous = scene.images.clone();
    assert!(!previous[0].same_storage(&previous[1]));
    scene.objects[0].base_color_texture = binding(1);
    scene.validate_persistable().unwrap();
    let (reports, stats) = measure(|| {
        let unchanged = scene.bind_base_color_png("selected", a.clone()).unwrap();
        let b = scene.bind_base_color_png("selected", b).unwrap();
        let a = scene.bind_base_color_png("selected", a).unwrap();
        scene.validate_persistable().unwrap();
        (unchanged, b, a)
    });
    let (unchanged, b, a) = reports;
    assert_eq!(
        (unchanged.disposition.as_str(), unchanged.image),
        ("unchanged", 1)
    );
    assert_eq!((b.disposition.as_str(), b.image), ("reused", 2));
    assert_eq!((a.disposition.as_str(), a.image), ("reused", 0));
    assert_eq!(stats, Decodes::default());
    table_kept(&scene, &previous); // old private/orphan slots were not renumbered
}

#[test]
fn r104_same_object_data_roles_alone_keep_old_storage_shared() {
    let a = rgb(2, 2, 30);
    let b = rgb(2, 2, 31);
    let mut scene = make_scene(vec![Image::new(a.clone()).unwrap()]);
    scene.objects[0].base_color_texture = Some(Binding {
        filter: crate::texture::BaseColorFilter::Nearest,
        image: 0,
        alpha_factor: 0.375,
        alpha_cutoff: None,
    });
    scene.objects[0].normal_texture = Some(Box::new(NormalBinding {
        image: 0,
        scale: 1.,
        tangents: Arc::from(vec![Vec4::new(1., 0., 0., 1.); 3]),
    }));
    scene.objects[0].metallic_roughness_texture = Some(MetallicRoughnessBinding { image: 0 });
    scene.validate_persistable().unwrap();
    let old = scene.images[0].clone();
    let normal = scene.objects[0].normal_texture.clone();
    let data = scene.objects[0].metallic_roughness_texture;
    let (report, stats) = measure(|| {
        let report = scene.bind_base_color_png("selected", b.clone()).unwrap();
        scene.validate_persistable().unwrap();
        let world = scene.generate().unwrap();
        let m = &world.meshes[0];
        assert!(m.normal_paint.as_ref().unwrap().image.same_storage(&old));
        assert!(m.metallic_roughness.as_ref().unwrap().same_storage(&old));
        assert!(m
            .paint
            .as_ref()
            .unwrap()
            .image
            .same_storage(&scene.images[1]));
        report
    });
    assert_eq!((report.disposition.as_str(), report.image), ("appended", 1));
    assert_eq!(stats, ONE);
    assert!(old.same_storage(&scene.images[0]));
    assert_eq!(scene.images[0].bytes(), a);
    assert_eq!(scene.images[1].bytes(), b);
    assert_eq!(scene.objects[0].normal_texture, normal);
    assert_eq!(scene.objects[0].metallic_roughness_texture, data);
    let bind = scene.objects[0].base_color_texture.unwrap();
    assert_eq!((bind.alpha_factor, bind.alpha_cutoff), (0.375, None));
}

#[test]
fn r104_count_limit_refuses_append_but_allows_one_exclusive_replacement() {
    let mut scene = make_scene(
        (0..MAX_IMAGES)
            .map(|n| Image::new(rgb(2, 2, n as u8)).unwrap())
            .collect(),
    );
    let candidate = rgb(2, 2, 91);
    refuse_without_decode(&mut scene, candidate.clone(), "texture_budget");
    let previous = scene.images.clone();
    scene.objects[0].base_color_texture = binding(0);
    scene.validate_persistable().unwrap();
    let (report, stats) = measure(|| {
        scene
            .bind_base_color_png("selected", candidate.clone())
            .unwrap()
    });
    assert_eq!((report.disposition.as_str(), report.image), ("replaced", 0));
    assert_eq!(stats, ONE);
    assert_eq!(scene.images.len(), MAX_IMAGES);
    assert_eq!(scene.images[0].bytes(), candidate);
    assert!(!scene.images[0].same_storage(&previous[0]));
    assert!(scene.images[1..]
        .iter()
        .zip(&previous[1..])
        .all(|(actual, old)| actual.same_storage(old)));
}

#[test]
fn r104_exclusive_replacement_exchanges_budget_and_full_append_fails_before_decode() {
    // MAX_BYTES (64 MiB) exceeds MAX_SCENE_BYTES (48 MiB) when base64-encoded
    // inline, so verify the exact encoded-byte cap directly on Budget and
    // verify exclusive replacement budget exchange using MAX_TEXELS.
    let full_bytes = padded_png(&rgb(2, 2, 33), MAX_BYTES);
    let c = rgb(3, 2, 90);
    let mut byte_budget = crate::texture::Budget::default();
    byte_budget.charge(&full_bytes).unwrap();
    assert_eq!(byte_budget.charge(&c).unwrap_err().0, "texture_budget");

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
    refuse_without_decode(&mut scene, c.clone(), "texture_budget");
    scene.objects[0].base_color_texture = binding(0);
    scene.validate_persistable().unwrap();
    let (report, stats) = measure(|| scene.bind_base_color_png("selected", c.clone()).unwrap());
    assert_eq!((report.disposition.as_str(), report.image), ("replaced", 0));
    assert_eq!(scene.images[0].bytes(), c);
    assert_eq!(stats, ONE);
}

#[test]
fn r104_texel_side_and_single_png_byte_caps_precede_decoder() {
    let c = rgb(3, 2, 90);
    // Use solid-color PNGs at MAX_TEXELS (4 * 8192 * 4096 = 134,217,728) so
    // the test finishes quickly without allocating huge random pixel streams.
    let mut full = make_scene(
        (1..=4)
            .map(|_| {
                let mut bytes = Vec::new();
                let mut enc = png::Encoder::new(&mut bytes, 8192, 4096);
                enc.set_color(png::ColorType::Rgb);
                enc.set_depth(png::BitDepth::Eight);
                enc.set_compression(png::Compression::Fast);
                let mut w = enc.write_header().unwrap();
                w.write_image_data(&vec![128; 8192 * 4096 * 3]).unwrap();
                w.finish().unwrap();
                Image::new(bytes).unwrap()
            })
            .collect(),
    );
    refuse_without_decode(&mut full, c, "texture_budget");
    let mut empty = make_scene(Vec::new());
    for rejected in [
        rgb(8193, 1, 20),
        rgb(8192, 8193, 21),
        padded_png(&rgb(2, 2, 22), MAX_BYTES + 1),
    ] {
        refuse_without_decode(&mut empty, rejected, "texture_budget");
    }
}

#[test]
fn r104_inline_stock_uses_a_separate_image_but_the_same_aggregate_budget() {
    let mut scene = Scene::parse(include_str!("../examples/human-stock-top.scene.json")).unwrap();
    scene.objects.push(panel("selected"));
    scene.images = (0..MAX_IMAGES - 1)
        .map(|n| Image::new(rgb(2, 2, n as u8)).unwrap())
        .collect();
    let stock =
        StockTopTexture::from_png(include_bytes!("../examples/stock-top-detail-256.png").to_vec())
            .unwrap();
    scene.attach_stock_top_texture(stock.clone()).unwrap();
    assert_eq!(stock.decode_entries(), 1);
    let b = rgb(2, 2, 91);
    refuse_without_decode(&mut scene, b.clone(), "texture_budget");
    let selected = scene.objects.last_mut().unwrap();
    selected.base_color_texture = binding(0);
    scene.validate_persistable().unwrap();
    let (report, stats) = measure(|| scene.bind_base_color_png("selected", b).unwrap());
    assert_eq!((report.disposition.as_str(), report.image), ("replaced", 0));
    assert_eq!(stats, ONE);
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
fn r104_compact_project_cap_precedes_decode() {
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
fn r104_bad_checksum_reaches_one_decoder_and_rolls_back_replacement() {
    let a = rgb(2, 2, 33);
    let mut scene = make_scene(vec![Image::new(a).unwrap()]);
    scene.objects[0].base_color_texture = binding(0);
    scene.validate_persistable().unwrap();
    let previous = scene.images.clone();
    let before = serde_json::to_vec(&scene).unwrap();
    let mut candidate = rgb(3, 2, 34);
    let idat = candidate.windows(4).position(|x| x == b"IDAT").unwrap();
    let length = u32::from_be_bytes(candidate[idat - 4..idat].try_into().unwrap()) as usize;
    candidate[idat + 4 + length] ^= 1; // corrupt IDAT checksum, not dimension/shape
    let (result, stats) = measure(|| scene.bind_base_color_png("selected", candidate));
    assert_eq!(
        result.expect_err("bad checksum rejected").code,
        "invalid_texture"
    );
    assert_eq!((stats.calls, stats.constructors), (1, 1));
    assert!(stats.next_frame <= 1);
    table_kept(&scene, &previous);
    assert_eq!(serde_json::to_vec(&scene).unwrap(), before);
}

#[path = "texture_metallic_roughness_probe.rs"]
mod metallic_roughness;

#[path = "texture_normal_replacement_probe.rs"]
mod normal_replacement;

pub(super) fn scanned_forward_normals() {
    normal_replacement::scanned();
}
