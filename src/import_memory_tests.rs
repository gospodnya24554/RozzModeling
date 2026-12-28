//! Independent actual-GLB import working-set witness. Typed payload bytes,
//! not allocator overhead, RSS or elapsed time.
use super::{into_scene, ImportKind};
use crate::{
    glb,
    scene::{Geometry, Material, Object, Scene},
    texture::{Binding, Image, MetallicRoughnessBinding},
};
use glam::{Vec2, Vec3};

const CELLS: usize = 181;

fn image(texels: &[u8; 12]) -> Image {
    let mut bytes = Vec::new();
    {
        let mut png = png::Encoder::new(&mut bytes, 2, 2);
        png.set_color(png::ColorType::Rgb);
        png.set_depth(png::BitDepth::Eight);
        let mut out = png.write_header().unwrap();
        out.write_image_data(texels).unwrap();
        out.finish().unwrap();
    }
    Image::new(bytes).unwrap()
}

fn projected_surface(cells: usize, placement: Vec3) -> Scene {
    let n = cells + 1;
    let mut positions = Vec::with_capacity(n * n);
    let mut normals = Vec::with_capacity(n * n);
    let mut uv = Vec::with_capacity(n * n);
    let mut indices = Vec::with_capacity(6 * cells * cells);
    for row in 0..n {
        let v = row as f32 / cells as f32;
        for col in 0..n {
            let u = col as f32 / cells as f32;
            let (x, z) = (u * 8.0 - 4.0, v * 8.0 - 4.0);
            let (sx, cx) = (u * 8.738).sin_cos();
            let (sz, cz) = (v * 8.114).sin_cos();
            positions.push(Vec3::new(x, 0.415 * sx * cz, z));
            normals.push(Vec3::new(-0.453 * cx * cz, 1.0, 0.421 * sx * sz).normalize());
            uv.push(Vec2::new(
                u * 0.91357 + v * 0.03723 + 0.05361 * sx,
                v * 0.84613 + u * 0.05137 + 0.06237 * cz,
            ));
            if row < cells && col < cells {
                let i = (row * n + col) as u32;
                let down = i + n as u32;
                indices.extend([i, down, i + 1, i + 1, down, down + 1]);
            }
        }
    }
    let mut scene = Scene::empty();
    scene.images = vec![
        image(&[182, 91, 47, 21, 148, 88, 52, 137, 178, 229, 192, 106]),
        image(&[12, 144, 44, 219, 52, 140, 80, 196, 60, 53, 102, 171]),
    ];
    scene.objects.push(Object {
        double_sided: false,
        id: "import-staging-slope".into(),
        position: placement,
        geometry: Geometry::Mesh {
            positions,
            normals,
            uv,
            indices,
        },
        material: Material {
            base_color: Vec3::new(0.73, 0.85, 0.92),
            roughness: 0.72,
            metallic: 0.31,
        },
        base_color_texture: Some(Binding {
            filter: crate::texture::BaseColorFilter::Nearest,
            image: 0,
            alpha_factor: 0.875,
            alpha_cutoff: None,
        }),
        normal_texture: None,
        metallic_roughness_texture: Some(MetallicRoughnessBinding { image: 1 }),
    });
    scene
}

fn asset(scene: &Scene) -> Vec<u8> {
    let mut out = Vec::new();
    glb::write_glb(&scene.generate().unwrap(), &mut out).unwrap();
    out
}

fn prefix_payload(scene: &Scene) -> ([usize; 4], usize) {
    let Geometry::MeshCompactUv {
        positions,
        normals,
        uv,
        indices,
    } = &scene.objects[0].geometry
    else {
        panic!("dense GLB must genuinely exercise the R112 packed UV fallback");
    };
    (
        [
            positions.as_ptr() as usize,
            normals.as_ptr() as usize,
            uv.as_ptr() as usize,
            indices.as_ptr() as usize,
        ],
        positions.len() * size_of::<Vec3>()
            + normals.len() * size_of::<Vec3>()
            + uv.len() * size_of::<Vec2>()
            + indices.len() * size_of::<u32>(),
    )
}

fn pad_png_image(exact: usize) -> Image {
    let seed = image(&[182, 91, 47, 21, 148, 88, 52, 137, 178, 229, 192, 106]);
    let raw = seed.bytes();
    let ins = raw.len() - 12;
    let chunk_bytes = exact - raw.len() - 12;
    let mut out = Vec::with_capacity(exact);
    out.extend_from_slice(&raw[..ins]);
    out.extend_from_slice(&(chunk_bytes as u32).to_be_bytes());
    let crc_at = out.len();
    out.extend_from_slice(b"tEXtComment\0");
    out.resize(crc_at + 4 + chunk_bytes, b'x');
    let crc = crc32fast::hash(&out[crc_at..]);
    out.extend_from_slice(&crc.to_be_bytes());
    out.extend_from_slice(&raw[ins..]);
    Image::new(out).unwrap()
}

// Fill ~48.32 MiB of the 48 MiB (50,331,648 B) inline JSON budget so a 4.2 MiB
// plain dense GLB exceeds budget even as MeshCompact (~2.1 MiB) and genuinely
// exercises the R112 MeshCompactUv fallback (~1.93 MiB).
const COMPACT_PAD_BYTES: usize = 36_240_000;

#[test]
fn actual_dense_textured_import_append_does_not_copy_the_live_prefix_payload() {
    let source = asset(&projected_surface(CELLS, Vec3::ZERO));
    let addition = asset(&projected_surface(1, Vec3::new(0.25, 1.75, -0.5)));
    let mut scene = Scene::empty();
    scene.images.push(pad_png_image(COMPACT_PAD_BYTES));
    let receipt = into_scene(&source, ImportKind::Glb, &mut scene).unwrap();
    assert_eq!(
        (receipt.vertices, receipt.triangles),
        ((CELLS + 1).pow(2), 2 * CELLS.pow(2))
    );
    let saved = serde_json::to_string(&scene).unwrap();
    assert!(
        (49_500_000..=crate::scene::MAX_SCENE_BYTES).contains(&saved.len()),
        "{}",
        saved.len()
    );

    // Native reopen first, so this is not a cache from the creating import.
    let mut live = Scene::parse(&saved).unwrap();
    let (before, live_bytes) = prefix_payload(&live);
    assert_eq!(live_bytes, 1_846_232);
    let images = live.images.clone(); // Arc handles only.
    let camera = live.camera;
    let light = live.light;
    let receipt = into_scene(&addition, ImportKind::Glb, &mut live).unwrap();
    assert_eq!(
        (receipt.objects, receipt.vertices, receipt.triangles),
        (1, 4, 2)
    );
    assert_eq!((live.camera, live.light), (camera, light));
    assert_eq!(live.images.len(), 5);
    assert!(live
        .images
        .iter()
        .zip(&images)
        .all(|(a, b)| a.same_storage(b)));
    let (after, after_bytes) = prefix_payload(&live);
    assert_eq!(after_bytes, live_bytes);
    assert_eq!(
        after, before,
        "an ordinary successful append must not deep-copy the {live_bytes} live P/N/UV/I bytes"
    );
}

#[test]
#[cfg(feature = "desktop")]
fn late_compact_refusal_rolls_back_and_reopened_append_keeps_exact_rgb_and_f32_depth() {
    use crate::{render::Renderer, scene::Generated};

    let dense = asset(&projected_surface(CELLS, Vec3::ZERO));
    let mut scene = Scene::empty();
    scene.images.push(pad_png_image(COMPACT_PAD_BYTES));
    into_scene(&dense, ImportKind::Glb, &mut scene).unwrap();
    let before = serde_json::to_string(&scene).unwrap();
    let mut live = Scene::parse(&before).unwrap();
    let (ptr, payload) = prefix_payload(&live);
    let images = live.images.clone();
    let image_table = live.images.as_ptr();
    let camera = live.camera;
    let light = live.light;

    // Twice this surface is still within native mesh/texture caps, but
    // genuinely too large to save even after every old packing fallback.
    let rejected = into_scene(&dense, ImportKind::Glb, &mut live).unwrap_err();
    assert_eq!(
        (rejected.code, rejected.path.as_str()),
        ("budget_exceeded", "$")
    );
    assert_eq!(serde_json::to_string(&live).unwrap(), before);
    assert_eq!(prefix_payload(&live), (ptr, payload));
    assert_eq!(live.images.as_ptr(), image_table);
    assert!(live
        .images
        .iter()
        .zip(&images)
        .all(|(a, b)| a.same_storage(b)));
    assert_eq!((live.camera, live.light), (camera, light));

    let mut trim = projected_surface(1, Vec3::new(0.25, 1.75, -0.5));
    let addition = asset(&trim);
    into_scene(&addition, ImportKind::Glb, &mut live).unwrap();
    let reopened = Scene::parse(&serde_json::to_string(&live).unwrap()).unwrap();
    let actual = reopened.generate().unwrap();

    // Oracle never appends through the importer. Keep the separately reopened
    // full prefix and combine it with the original authored raised piece and
    // independently adjusted image refs. Only world-space geometry is compared.
    let mut reference = Scene::parse(&before).unwrap();
    let original = reference.generate().unwrap();
    let offset = reference.images.len();
    let mut overlay = trim.objects.pop().unwrap();
    overlay.id = format!("{}-2", reference.objects[0].id);
    overlay.base_color_texture.as_mut().unwrap().image += offset;
    overlay.metallic_roughness_texture.as_mut().unwrap().image += offset;
    reference.images.append(&mut trim.images);
    reference.objects.push(overlay);
    let expected = reference.generate().unwrap();
    assert_eq!(actual.meshes.len(), 2);
    let packed_words = |v: &crate::scene::Vertex| {
        let exact = |u: [f32; 3]| u.map(|x| if x == 0.0 { 0 } else { x.to_bits() });
        (exact(v.position.to_array()), exact(v.normal.to_array()))
    };
    for (got, want) in actual.meshes.iter().zip(&expected.meshes) {
        assert_eq!(got.indices, want.indices);
        assert!(got
            .vertices
            .iter()
            .map(packed_words)
            .eq(want.vertices.iter().map(packed_words)));
        assert!(got
            .uv
            .iter()
            .map(|v| v.to_array().map(f32::to_bits))
            .eq(want.uv.iter().map(|v| v.to_array().map(f32::to_bits))));
        assert_eq!(got.material, want.material);
        assert_eq!(
            got.paint.as_ref().unwrap().image.bytes(),
            want.paint.as_ref().unwrap().image.bytes()
        );
        assert_eq!(
            got.metallic_roughness.as_ref().unwrap().bytes(),
            want.metallic_roughness.as_ref().unwrap().bytes()
        );
    }

    let mut renderer = Renderer::new();
    renderer.enable_replay_phases();
    let mut draw = |world: &Generated, eye: Vec3| {
        let cam = crate::scene::Camera {
            eye,
            target: Vec3::new(0.25, 0.6, -0.25),
            fov_y_deg: 43.0,
        };
        let rgb = renderer.render(world, &cam, 173, 131).unwrap().to_vec();
        let depth: Vec<_> = renderer
            .replay_frame()
            .1
            .iter()
            .map(|d| d.to_bits())
            .collect();
        assert_eq!(rgb.len(), depth.len());
        assert!(depth
            .iter()
            .any(|&v| f32::from_bits(v).is_finite() && f32::from_bits(v) > 0.));
        (rgb, depth)
    };
    for eye in [Vec3::new(6.5, 6.9, 10.1), Vec3::new(-7.3, 5.2, 8.9)] {
        let observed = draw(&actual, eye);
        assert_eq!(observed, draw(&expected, eye));
        let unappended = draw(&original, eye);
        assert_ne!(observed.0, unappended.0);
        assert_ne!(observed.1, unappended.1);
    }
}

#[test]
fn owned_text_entry_matches_borrowed_and_keeps_scope_refusal_order() {
    use base64::{engine::general_purpose::STANDARD, Engine};
    let source = asset(&projected_surface(4, Vec3::new(0.25, 1.75, -0.5)));
    let length = u32::from_le_bytes(source[12..16].try_into().unwrap()) as usize;
    let mut doc: serde_json::Value = serde_json::from_slice(&source[20..20 + length]).unwrap();
    let body = &source[28 + length..];
    assert_eq!(doc["buffers"][0]["byteLength"], body.len());
    doc["buffers"][0]["uri"] = serde_json::Value::String(format!(
        "{}{}",
        glb::TEXT_BUFFER_PREFIX,
        STANDARD.encode(body)
    ));
    let text = serde_json::to_string(&doc)
        .unwrap()
        .replace("application/", "application\\/")
        .into_bytes();
    let (mut reference, mut owned) = (Scene::empty(), Scene::empty());
    let a = into_scene(&text, ImportKind::Gltf, &mut reference).unwrap();
    let b = super::into_scene_owned_gltf(text, ImportKind::Gltf, &mut owned).unwrap();
    assert_eq!(
        serde_json::to_vec(&a).unwrap(),
        serde_json::to_vec(&b).unwrap()
    );
    let before = serde_json::to_vec(&reference).unwrap();
    assert_eq!(before, serde_json::to_vec(&owned).unwrap());

    #[cfg(feature = "desktop")]
    {
        let staged_baseline = std::env::var_os("ROZZ_R132_IMPORT_ISSUED_FIXTURES");
        let staged_candidate = std::env::var_os("ROZZ_R132_IMPORT_CANDIDATE_FIXTURES");
        let mut camera = owned.camera;
        camera.eye = Vec3::new(8.0, 7.0, 10.0);
        camera.target = Vec3::new(0.25, 1.65, -0.5);
        let expected = text_cpu_frame(&reference, &camera);
        let got = text_cpu_frame(&owned, &camera);
        assert_eq!(expected, got);
        match (staged_baseline, staged_candidate) {
            (None, None) => {}
            (Some(old), Some(new)) => {
                // Optional release proof: reopen both actual CLI outputs
                // (frozen issued binary vs integrated candidate). The public
                // render CLI reports the PNG, not raw reciprocal depth.
                let (old, new) = (std::path::PathBuf::from(old), std::path::PathBuf::from(new));
                for (issued, candidate) in [
                    ("frozen-dense-native.json", "dense.gltf.json"),
                    ("frozen-small-native.json", "small-mixed.gltf.json"),
                ] {
                    let parse =
                        |path| Scene::parse(&std::fs::read_to_string(path).unwrap()).unwrap();
                    let a = parse(old.join(issued));
                    let b = parse(new.join(candidate));
                    let a = text_cpu_frame(&a, &a.camera);
                    let b = text_cpu_frame(&b, &b.camera);
                    assert_eq!(a, b, "{candidate} RGB and reciprocal f32 depth");
                    println!(
                        "{candidate}: {} identical RGB pixels and exact f32 depth words",
                        a.1.len()
                    );
                }
            }
            _ => panic!("supply both R132 independent CLI fixture directories"),
        }
    }

    // An external URI must still fail before a later malformed accessor.
    doc["buffers"][0]["uri"] = serde_json::Value::String("would-be-sidecar.bin".into());
    doc["accessors"][0]["count"] = serde_json::Value::from(0);
    let rejected = serde_json::to_vec(&doc).unwrap();
    let a = into_scene(&rejected, ImportKind::Gltf, &mut reference).unwrap_err();
    let b = super::into_scene_owned_gltf(rejected, ImportKind::Gltf, &mut owned).unwrap_err();
    assert_eq!(
        (a.code, a.path.as_str()),
        ("unsupported_gltf", "buffers[0].uri")
    );
    assert_eq!((a.code, a.path, a.message), (b.code, b.path, b.message));
    assert_eq!(before, serde_json::to_vec(&reference).unwrap());
    assert_eq!(before, serde_json::to_vec(&owned).unwrap());
}

#[cfg(feature = "desktop")]
fn text_cpu_frame(scene: &Scene, camera: &crate::scene::Camera) -> (Vec<u32>, Vec<u32>) {
    let mut renderer = crate::render::Renderer::new();
    renderer.enable_replay_phases();
    let world = scene.generate().unwrap();
    let rgb = renderer.render(&world, camera, 193, 149).unwrap().to_vec();
    let depth: Vec<_> = renderer
        .replay_frame()
        .1
        .iter()
        .map(|z| z.to_bits())
        .collect();
    assert_eq!(rgb.len(), depth.len());
    assert!(depth.iter().any(|&v| {
        let z = f32::from_bits(v);
        z.is_finite() && z > 0.0
    }));
    (rgb, depth)
}
