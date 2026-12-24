//! Actual imported/reopened sided MASK, with raw camera and sun-depth checks.
use super::{Renderer, View, SHADOW_SIZE};
use crate::{
    import::{into_scene, ImportKind},
    scene::{Camera, Generated, Light, Material, Mesh, Scene, Vertex},
    texture::{make_test_image, Image, Paint},
};
use glam::{Vec2, Vec3};
use serde_json::json;

const WIDTH: u32 = 161;
const BASE: Vec3 = Vec3::new(0.8125, 0.125, 0.0625);
const CENTERS: [(f32, f32); 4] = [(-0.5, 0.5), (0.5, 0.5), (-0.5, -0.5), (0.5, -0.5)];
const P: [[f32; 3]; 4] = [
    [-1.0, -1.0, 0.0],
    [1.0, -1.0, 0.0],
    [1.0, 1.0, 0.0],
    [-1.0, 1.0, 0.0],
];
const N: [[f32; 3]; 4] = [[-0.0, 0.0, 1.0]; 4];
const UV: [[f32; 2]; 4] = [[-0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
const I: [u16; 6] = [2, 0, 1, 3, 0, 2];

fn authored_glb(image: &Image) -> Vec<u8> {
    let mut blob = Vec::new();
    let mut views = Vec::new();
    let mut store = |bytes: Vec<u8>, target: Option<u32>| {
        blob.resize(blob.len().next_multiple_of(4), 0);
        let mut v = json!({"buffer":0, "byteOffset":blob.len(), "byteLength":bytes.len()});
        if let Some(target) = target {
            v["target"] = json!(target);
        }
        views.push(v);
        blob.extend(bytes);
    };
    store(
        P.into_iter().flatten().flat_map(f32::to_le_bytes).collect(),
        Some(34962),
    );
    store(
        N.into_iter().flatten().flat_map(f32::to_le_bytes).collect(),
        Some(34962),
    );
    store(
        UV.into_iter()
            .flatten()
            .flat_map(f32::to_le_bytes)
            .collect(),
        Some(34962),
    );
    store(
        I.into_iter().flat_map(u16::to_le_bytes).collect(),
        Some(34963),
    );
    store(image.bytes().to_vec(), None);
    let doc = json!({
        "asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],
        "nodes":[{"mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2},
                                                        "indices":3,"material":0}]}],
        "accessors":[{"bufferView":0,"componentType":5126,"type":"VEC3","count":4,
                      "min":[-1.,-1.,0.], "max":[1.,1.,0.]},
                     {"bufferView":1,"componentType":5126,"type":"VEC3","count":4},
                     {"bufferView":2,"componentType":5126,"type":"VEC2","count":4},
                     {"bufferView":3,"componentType":5123,"type":"SCALAR","count":6}],
        "buffers":[{"byteLength":blob.len()}],"bufferViews":views,
        "materials":[{"doubleSided":true,"alphaMode":"MASK","alphaCutoff":0.5,
                      "pbrMetallicRoughness":{"baseColorTexture":{"index":0},"baseColorFactor":[0.8125,0.125,0.0625,0.5],
                                             "roughnessFactor":0.5625,"metallicFactor":0.125}}],
        "textures":[{"source":0,"sampler":0}],"samplers":[{"minFilter":9728,"magFilter":9728}],
        "images":[{"bufferView":4,"mimeType":"image/png"}],
    });
    let mut json = serde_json::to_vec(&doc).unwrap();
    json.resize(json.len().next_multiple_of(4), b' ');
    blob.resize(blob.len().next_multiple_of(4), 0);
    let mut out = b"glTF".to_vec();
    out.extend_from_slice(&2_u32.to_le_bytes());
    out.extend_from_slice(
        &u32::try_from(28 + json.len() + blob.len())
            .unwrap()
            .to_le_bytes(),
    );
    for (tag, chunk) in [(b"JSON", json), (b"BIN\0", blob)] {
        out.extend_from_slice(&u32::try_from(chunk.len()).unwrap().to_le_bytes());
        out.extend_from_slice(tag);
        out.extend_from_slice(&chunk);
    }
    out
}

fn rectangle([x0, y0, x1, y1]: [f32; 4], z: f32, face: f32, material: Material) -> Mesh {
    Mesh {
        double_sided: false,
        vertex_rgb: None,
        paint: None,
        normal_paint: None,
        metallic_roughness: None,
        uv: Vec::new(),
        vertices: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
            .map(|[x, y]| Vertex {
                position: Vec3::new(x, y, z),
                normal: Vec3::Z * face,
            })
            .into(),
        indices: I.map(u32::from).into(),
        material,
    }
}

fn material() -> Material {
    Material {
        base_color: BASE,
        roughness: 0.5625,
        metallic: 0.125,
    }
}

fn compare_depth(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    assert!(a
        .iter()
        .map(|z| z.to_bits())
        .eq(b.iter().map(|z| z.to_bits())));
}

fn draw(r: &mut Renderer, world: &Generated) -> Vec<u32> {
    r.render(world, &world.camera, WIDTH, WIDTH)
        .unwrap()
        .to_vec()
}

fn projected_pixel(camera: &Camera, p: Vec3) -> usize {
    let view = View::new(camera, [WIDTH as usize; 2]).unwrap();
    let s = view.screen(view.project(p).point);
    s.y.round() as usize * WIDTH as usize + s.x.round() as usize
}

fn atlas_pixel(r: &Renderer, p: Vec3) -> usize {
    let s = r.shadow.project(p - r.shadow.anchor);
    s.y.round() as usize * SHADOW_SIZE + s.x.round() as usize
}

#[test]
fn actual_sided_mask_same_camera_and_shadow_f32_depth_on_both_faces() {
    // At exactly 0.5 × alpha, code 255 compares equal to the cutoff and
    // stays; code 254, zero and 128 must cut both camera and sunlight.
    let alpha = [255, 254, 0, 128];
    let img = make_test_image(2, 2, 4, &alpha.map(|a| [255, 255, 255, a]).concat());
    let mut scene = Scene::empty();
    let report = into_scene(
        &authored_glb(&img),
        ImportKind::GlbDoubleSided { vertex_rgb: false },
        &mut scene,
    )
    .unwrap();
    assert_eq!(
        (report.objects, report.vertices, report.triangles),
        (1, 4, 2)
    );
    let state = Scene::parse(&serde_json::to_string(&scene).unwrap())
        .unwrap()
        .generate()
        .unwrap();
    let plate = &state.meshes[0];
    assert!(plate.double_sided);
    assert_eq!(plate.indices, I.map(u32::from));
    let paint = plate.paint.as_ref().unwrap();
    assert_eq!(paint.image.bytes(), img.bytes());
    assert_eq!((paint.alpha_factor, paint.alpha_cutoff), (0.5, Some(0.5)));
    assert!(plate
        .vertices
        .iter()
        .zip(P.into_iter().zip(N))
        .all(
            |(v, (p, n))| v.position.to_array().map(f32::to_bits) == p.map(f32::to_bits)
                && v.normal.to_array().map(f32::to_bits) == n.map(f32::to_bits)
        ));
    assert!(plate
        .uv
        .iter()
        .map(|v| v.to_array().map(f32::to_bits))
        .eq(UV.map(|v| v.map(f32::to_bits))));

    for sign in [1.0_f32, -1.0] {
        let camera = Camera {
            eye: Vec3::Z * (6.0 * sign),
            target: Vec3::ZERO,
            fov_y_deg: 48.0,
        };
        let light = Light {
            direction: Vec3::new(2.5, 0.0, sign),
            color: Vec3::ONE,
            intensity: 4.0,
        };
        let receiver = rectangle(
            [-4.0, -2.5, 4.0, 2.5],
            -0.8 * sign,
            sign,
            Material {
                base_color: Vec3::new(0.23, 0.24, 0.26),
                roughness: 0.8,
                metallic: 0.0,
            },
        );
        let actual = Generated {
            meshes: vec![receiver.clone(), plate.clone()],
            camera,
            light,
        };

        // Independent legacy MASK mesh: expected normal is selected by
        // physical view side, not from candidate pixels or draw order.
        let mut manual = rectangle([-1.0, -1.0, 1.0, 1.0], 0.0, sign, material());
        manual.uv = UV.map(Vec2::from_array).into();
        manual.paint = Some(Paint {
            filter: crate::texture::BaseColorFilter::Nearest,
            image: img.clone(),
            alpha_factor: 0.5,
            alpha_cutoff: Some(0.5),
        });
        let reference = Generated {
            meshes: vec![receiver.clone(), manual],
            camera,
            light,
        };
        let (mut draw_actual, mut draw_ref, mut draw_physical, mut draw_open) = (
            Renderer::new(),
            Renderer::new(),
            Renderer::new(),
            Renderer::new(),
        );
        let candidate = draw(&mut draw_actual, &actual);
        assert_eq!(candidate, draw(&mut draw_ref, &reference));
        compare_depth(&draw_actual.depth, &draw_ref.depth);
        compare_depth(&draw_actual.shadow.depth, &draw_ref.shadow.depth);

        // Physical oracle: scalar rectangle only for the surviving cell,
        // and a real back plane for both revealed holes and offset shadows.
        let (x, y) = CENTERS[0];
        let cut = Generated {
            meshes: vec![
                receiver.clone(),
                rectangle([x - 0.5, y - 0.5, x + 0.5, y + 0.5], 0.0, sign, material()),
            ],
            camera,
            light,
        };
        let open = Generated {
            meshes: vec![receiver],
            camera,
            light,
        };
        let exact_cut = draw(&mut draw_physical, &cut);
        let all_open = draw(&mut draw_open, &open);
        for (i, (x, y)) in CENTERS.into_iter().enumerate() {
            let at = projected_pixel(&camera, Vec3::new(x, y, 0.0));
            let sun_at = projected_pixel(&camera, Vec3::new(x - 2.0, y, -0.8 * sign));
            assert_eq!(candidate[at], exact_cut[at], "camera cell {i}, side {sign}");
            assert_eq!(
                candidate[sun_at], exact_cut[sun_at],
                "offset shadow cell {i}, side {sign}"
            );
            assert!((draw_actual.depth[at] - draw_physical.depth[at]).abs() < 1e-6);
            let p = Vec3::new(x, y, 0.0);
            let a = draw_actual.shadow.depth[atlas_pixel(&draw_actual, p)];
            let c = draw_physical.shadow.depth[atlas_pixel(&draw_physical, p)];
            let o = draw_open.shadow.depth[atlas_pixel(&draw_open, p)];
            assert!(
                (a - c).abs() < 2e-6,
                "sun depth differs from real cut geometry: {a} vs {c}"
            );
            if i == 0 {
                assert_ne!(candidate[at], all_open[at]);
                assert_ne!(candidate[sun_at], all_open[sun_at]);
                assert!(draw_actual.depth[at] > draw_open.depth[at]);
                assert!(
                    a > o + 0.6,
                    "fully visible stencil must really occlude the light"
                );
            } else {
                assert_eq!(candidate[at], all_open[at]);
                assert_eq!(candidate[sun_at], all_open[sun_at]);
                assert_eq!(
                    draw_actual.depth[at].to_bits(),
                    draw_open.depth[at].to_bits()
                );
                assert_eq!(
                    a.to_bits(),
                    o.to_bits(),
                    "cut cells must not update the shadow texel"
                );
            }
        }

        // Reusing the renderer does not reuse stale coverage. One ULP higher
        // than the authored cutoff hides the equality texel too.
        let mut above = actual.clone();
        above.meshes[1].paint.as_mut().unwrap().alpha_cutoff =
            Some(f32::from_bits(0.5_f32.to_bits() + 1));
        assert_eq!(draw(&mut draw_actual, &above), all_open);
        compare_depth(&draw_actual.depth, &draw_open.depth);
        compare_depth(&draw_actual.shadow.depth, &draw_open.shadow.depth);
        assert_eq!(draw(&mut draw_actual, &actual), candidate);
        let mut wrong = reference;
        for v in &mut wrong.meshes[1].vertices {
            v.normal = -v.normal;
        }
        let wrong_normal = draw(&mut draw_ref, &wrong);
        assert_ne!(
            wrong_normal, candidate,
            "faces must not merely draw with legacy back lighting"
        );
        compare_depth(&draw_actual.depth, &draw_ref.depth);
        compare_depth(&draw_actual.shadow.depth, &draw_ref.shadow.depth);
    }
}
