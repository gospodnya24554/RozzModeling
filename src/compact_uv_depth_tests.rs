//! CPU f32 depth and real signed tangent/UV witness across native encodings.
use crate::{
    render::Renderer,
    scene::{Generated, Scene},
};
use base64::{engine::general_purpose::STANDARD, Engine};
use glam::Vec3;
use serde_json::{json, Value};

fn f32le<const N: usize>(rows: &[[f32; N]]) -> String {
    STANDARD.encode(
        rows.iter()
            .flatten()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    )
}

fn png(channels: png::ColorType, texels: &[u8]) -> Vec<u8> {
    let mut buffer = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut buffer, 2, 2);
        encoder.set_color(channels);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
        let mut pixels = encoder.write_header().unwrap();
        pixels.write_image_data(texels).unwrap();
        pixels.finish().unwrap();
    }
    buffer
}

fn native(geometry: Value, images: &[Vec<u8>; 3], tangents: &[[f32; 4]; 4]) -> Value {
    json!({
        "version": 1,
        "camera": {"eye": [0.0, 0.25, 4.0], "target": [0.0,0.0,0.0], "fov_y_deg": 37.5},
        "light": {"direction": [0.15,0.43,1.0], "color": [0.96,1.0,0.85], "intensity": 2.75},
        "objects": [{
            "id": "signed-uv-relief", "position": [0.125, -0.25, 0.3125],
            "geometry": geometry,
            "material": {"base_color": [0.6875,0.5,0.875], "roughness": 0.55, "metallic": 0.15625},
            "base_color_texture": {"image":0,"alpha_factor":0.625},
            "normal_texture": {"image":1,"scale":0.5,"tangents_f32le":f32le(tangents)},
            "metallic_roughness_texture": {"image":2},
        }],
        "images": images.each_ref().map(|bytes| STANDARD.encode(bytes)),
    })
}

fn load(v: &Value) -> Generated {
    Scene::parse(&v.to_string()).unwrap().generate().unwrap()
}

fn frame(renderer: &mut Renderer, world: &Generated, eye: Vec3) -> (Vec<u32>, Vec<u32>) {
    let mut cam = world.camera;
    cam.eye = eye;
    let rgb = renderer.render(world, &cam, 173, 131).unwrap().to_vec();
    let depth = renderer
        .replay_frame()
        .1
        .iter()
        .map(|&z| z.to_bits())
        .collect::<Vec<_>>();
    assert_eq!(rgb.len(), depth.len());
    assert!(depth
        .iter()
        .any(|&v| f32::from_bits(v).is_finite() && f32::from_bits(v) > 0.0));
    (rgb, depth)
}

#[test]
fn compact_uv_signed_words_hold_exact_cpu_rgba_and_depth_with_all_material_roles() {
    // All four vertices form one sloped, asymmetric opaque patch. No normal
    // reconstruction is needed; the authored basis is orthogonal and stable.
    let positions = [
        [-0.875, -0.75, -0.21875],
        [0.875, -0.6875, 0.21875],
        [0.8125, 0.875, 0.203125],
        [-0.8125, 0.8125, -0.203125],
    ];
    let n = Vec3::new(-0.25, 0.0, 1.0).normalize();
    let t = Vec3::new(1.0, -0.0, 0.25).normalize();
    let normals = [n.to_array(); 4];
    let tangents = [t.extend(-1.0).to_array(); 4];
    let uv = [
        [-0.0, f32::from_bits(1)],
        [1.25, 1.375],
        [1.125, -0.25],
        [-0.25, -0.375],
    ];
    let indices = [2_u16, 0, 1, 3, 0, 2];
    let packed_indices = format!(
        "u16le:{}",
        STANDARD.encode(
            indices
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect::<Vec<_>>()
        )
    );
    let images = [
        png(
            png::ColorType::Rgba,
            &[
                202, 73, 21, 0, 22, 185, 71, 255, 40, 50, 210, 4, 223, 199, 18, 83,
            ],
        ),
        png(
            png::ColorType::Rgb,
            &[179, 104, 223, 61, 110, 231, 128, 189, 221, 100, 91, 233],
        ),
        png(
            png::ColorType::Rgb,
            &[0, 123, 21, 223, 200, 195, 33, 151, 148, 29, 171, 53],
        ),
    ];
    let plain = native(
        json!({"kind":"mesh","positions":positions,"normals":normals,"indices":indices,"uv":uv}),
        &images,
        &tangents,
    );
    let previous = native(
        json!({"kind":"mesh_compact","positions":f32le(&positions),"normals":f32le(&normals),
               "indices":packed_indices,"uv":uv}),
        &images,
        &tangents,
    );
    let compact = native(
        json!({"kind":"mesh_compact_uv","positions":f32le(&positions),"normals":f32le(&normals),
               "indices":packed_indices,"uv_f32le":f32le(&uv)}),
        &images,
        &tangents,
    );

    let [a, b, c] = [&plain, &previous, &compact].map(load);
    let primary = &c.meshes[0];
    let words = |v: &crate::scene::Vertex| {
        (
            v.position.to_array().map(f32::to_bits),
            v.normal.to_array().map(f32::to_bits),
        )
    };
    for prior in [&a, &b] {
        assert!(prior.meshes[0]
            .vertices
            .iter()
            .map(words)
            .eq(primary.vertices.iter().map(words)));
    }
    assert_eq!(primary.indices, indices.map(u32::from));
    let sampled_uv = primary
        .uv
        .iter()
        .map(|uv| uv.to_array().map(f32::to_bits))
        .collect::<Vec<_>>();
    assert_eq!(sampled_uv, uv.map(|uv| uv.map(f32::to_bits)));
    assert_eq!(sampled_uv[0], [0x8000_0000, 1]);
    let bumped = primary.normal_paint.as_ref().unwrap();
    assert_eq!(bumped.tangents[0].y.to_bits(), 0x8000_0000);
    assert_eq!(bumped.tangents[0].w.to_bits(), (-1.0_f32).to_bits());
    assert_eq!(bumped.scale.value().to_bits(), 0.5_f32.to_bits());
    assert_eq!(bumped.image.bytes(), images[1]);
    assert_eq!(
        primary.metallic_roughness.as_ref().unwrap().bytes(),
        images[2]
    );
    assert_eq!(primary.paint.as_ref().unwrap().image.bytes(), images[0]);
    assert_eq!(
        primary.paint.as_ref().unwrap().alpha_factor.to_bits(),
        0.625_f32.to_bits()
    );

    let mut no_normal = compact;
    no_normal["objects"][0]
        .as_object_mut()
        .unwrap()
        .remove("normal_texture");
    let no_normal = load(&no_normal);
    let mut renderer = Renderer::new();
    renderer.enable_replay_phases();
    for eye in [c.camera.eye, c.camera.eye + Vec3::new(-0.41, 0.15, -0.38)] {
        let newest = frame(&mut renderer, &c, eye);
        assert_eq!(frame(&mut renderer, &a, eye), newest);
        assert_eq!(frame(&mut renderer, &b, eye), newest);
        let without_normal = frame(&mut renderer, &no_normal, eye);
        assert_ne!(
            without_normal.0, newest.0,
            "the normal PNG must affect actual pixels"
        );
        assert_eq!(without_normal.1, newest.1);
    }
}

#[test]
fn actual_glb_base_color_transform_reopen_matches_independent_rgb_and_raw_depth() {
    use crate::import::{into_scene, ImportKind};

    let authored = [
        [-0.375, 0.1875],
        [0.875, -0.3125],
        [1.3125, 0.9375],
        [0.125, 1.1875],
    ];
    // Independent T*R*S golden rows, including values on both sides of
    // [0,1]. These are the once-rounded f32 words, not engine UV math.
    let golden = [
        [0x3ea4_152e, 0x3e02_8482],
        [0x3db6_9b5e, 0xbf63_1e9c],
        [0xbf91_b133, 0x3eb1_7eab],
        [0xbf3c_ca38, 0x3f87_a3ec],
    ];
    let texels = png(
        png::ColorType::Rgba,
        &[
            202, 73, 21, 0, 22, 185, 71, 255, 40, 50, 210, 4, 223, 199, 18, 83,
        ],
    );
    let project = |uv: [[f32; 2]; 4]| {
        let doc = json!({
            "version":1,"camera":{"eye":[1.25,1.31,4.55],"target":[-0.65,0.,0.2],"fov_y_deg":31.},
            "light":{"direction":[0.23,0.38,1.],"color":[0.92,1.,0.88],"intensity":3.15},
            "images":[STANDARD.encode(&texels)],
            "objects":[{"id":"painted-panel","position":[0.,0.,0.],
                "geometry":{"kind":"mesh",
                    "positions":[[-1.375,-0.75,0.125],[-0.125,-0.625,0.1875],[-0.1875,0.8125,0.25],[-1.3125,0.6875,0.1875]],
                    "normals":[[0.,0.,1.],[0.,0.,1.],[0.,0.,1.],[0.,0.,1.]],"indices":[2,0,1,3,0,2],"uv":uv},
                "material":{"base_color":[0.6875,0.5,0.875],"roughness":0.55,"metallic":0.15625},
                "base_color_texture":{"image":0,"alpha_factor":0.625}}],
        });
        Scene::parse(&doc.to_string()).unwrap()
    };
    let original = project(authored);
    let unchanged = original.generate().unwrap();
    let mut buffer = Vec::new();
    crate::glb::write_glb(&unchanged, &mut buffer).unwrap();
    let json_len = u32::from_le_bytes(buffer[12..16].try_into().unwrap()) as usize;
    let chunk_at = 20 + json_len;
    let mut meta: Value = serde_json::from_slice(&buffer[20..chunk_at]).unwrap();
    let khr = "KHR_texture_transform";
    meta["extensionsUsed"] = json!([khr]);
    meta["extensionsRequired"] = json!([khr]);
    let pbr = &mut meta["materials"][0]["pbrMetallicRoughness"];
    pbr["baseColorFactor"][3] = json!(0.625);
    pbr["baseColorTexture"]["extensions"] = json!({
        "KHR_texture_transform":{"offset":[0.28125,-0.21875],"scale":[-0.625,1.375],"rotation":0.625,"texCoord":0},
    });
    let mut encoded = serde_json::to_vec(&meta).unwrap();
    encoded.resize(encoded.len().next_multiple_of(4), b' ');
    let bin_chunk = &buffer[chunk_at..];
    let mut asset = b"glTF".to_vec();
    asset.extend(2_u32.to_le_bytes());
    asset.extend(((20 + encoded.len() + bin_chunk.len()) as u32).to_le_bytes());
    asset.extend((encoded.len() as u32).to_le_bytes());
    asset.extend(b"JSON");
    asset.extend(&encoded);
    asset.extend(bin_chunk);

    let mut actual = Scene::empty();
    actual.camera = original.camera;
    actual.light = original.light;
    let report = into_scene(&asset, ImportKind::GlbBakeBaseColorUvTransform, &mut actual).unwrap();
    assert_eq!(
        (report.objects, report.vertices, report.triangles),
        (1, 4, 2)
    );
    assert_eq!(report.warnings.len(), 1);
    let native = serde_json::to_string(&actual).unwrap();
    assert!(!native.contains(khr));
    let reopened = Scene::parse(&native).unwrap().generate().unwrap();
    let reference = project(golden.map(|p| p.map(f32::from_bits)))
        .generate()
        .unwrap();
    let baked = &reopened.meshes[0];
    assert!(baked
        .uv
        .iter()
        .map(|pair| pair.to_array().map(f32::to_bits))
        .eq(golden));
    assert_eq!(baked.paint.as_ref().unwrap().image.bytes(), texels);
    assert_eq!(
        baked.paint.as_ref().unwrap().alpha_factor.to_bits(),
        0.625_f32.to_bits()
    );

    let mut renderer = Renderer::new();
    renderer.enable_replay_phases();
    for eye in [original.camera.eye, Vec3::new(-1.9, 0.75, 4.1)] {
        let observed = frame(&mut renderer, &reopened, eye);
        assert_eq!(observed, frame(&mut renderer, &reference, eye));
        let without_bake = frame(&mut renderer, &unchanged, eye);
        assert_ne!(
            observed.0, without_bake.0,
            "UV transform must affect actual RGB"
        );
        assert_eq!(
            observed.1, without_bake.1,
            "UV transform must not affect camera depth"
        );
    }
}

#[test]
#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
fn actual_usda_face_corner_seam_keeps_textured_rgb_and_raw_depth_after_native_reopen() {
    use crate::import::{into_scene, ImportKind};

    let source = br#"#usda 1.0
(
    defaultPrim = "RozzModeling"
    upAxis = "Y"
    metersPerUnit = 1
)
def Xform "RozzModeling"
{
    def Mesh "Mesh_0"
    {
        uniform token subdivisionScheme = "none"
        uniform token orientation = "rightHanded"
        point3f[] points = [(-0.125,0.125,0.25),(-1.125,-0.875,0.125),(1.25,-0.75,0.1875),(1.125,1,0.3125),(-1,0.8125,0.375)]
        normal3f[] normals = [(0,0.6,0.8),(0.6,0,0.8),(0,-0.6,0.8),(-0.6,0,0.8),(0.6,0.8,0)] (interpolation = "vertex")
        texCoord2f[] primvars:st = [(0.8125,1.1875),(-0.375,0.1),(-0.0,0.75),(0.75,-0.125),(0.59375,0.8125),(0.8125,1.1875),
            (1.125,0.0),(0.59375,0.8125),(0.0625,0.65625),(0.0,0.75),(-0.375,0.1),(1.125,2.98023223876953125e-8)]
            (interpolation = "faceVarying")
        int[] faceVertexCounts = [3,3,3,3]
        int[] faceVertexIndices = [2,0,1,3,0,2,4,0,3,1,0,4]
    }
}
"#;
    let texels = png(
        png::ColorType::Rgba,
        &[
            202, 73, 21, 0, 22, 185, 71, 255, 40, 50, 210, 4, 223, 199, 18, 83,
        ],
    );
    let mut actual = Scene::empty();
    actual.camera = crate::scene::Camera {
        eye: Vec3::new(0.48, 1.22, 4.6),
        target: Vec3::new(0.0, 0.0, 0.22),
        fov_y_deg: 35.0,
    };
    actual.light = crate::scene::Light {
        direction: Vec3::new(0.27, 0.38, 1.0),
        color: Vec3::new(0.92, 1.0, 0.88),
        intensity: 3.05,
    };
    let report = into_scene(source, ImportKind::Usda, &mut actual).unwrap();
    assert_eq!(
        (report.objects, report.vertices, report.triangles),
        (1, 9, 4)
    );
    actual
        .bind_base_color_png("import-Mesh_0", texels.clone())
        .unwrap();
    let reopened = Scene::parse(&serde_json::to_string(&actual).unwrap())
        .unwrap()
        .generate()
        .unwrap();

    // Independent hand-authored vertex mesh. Three later uses introduce
    // different input UVs; the last T rounds to the same V as its original
    // row but intentionally stays a separate alias of that source point.
    let p = [
        [-0.125, 0.125, 0.25],
        [-1.125, -0.875, 0.125],
        [1.25, -0.75, 0.1875],
        [1.125, 1.0, 0.3125],
        [-1.0, 0.8125, 0.375],
    ];
    let n = [
        [0.0, 0.6, 0.8],
        [0.6, 0.0, 0.8],
        [0.0, -0.6, 0.8],
        [-0.6, 0.0, 0.8],
        [0.6, 0.8, 0.0],
    ];
    let order = [0, 1, 2, 3, 4, 0, 3, 1, 4];
    let indices = [2, 0, 1, 3, 5, 2, 4, 5, 6, 7, 0, 8];
    let uv: [[f32; 2]; 9] = [
        [-0.375, 0.9],
        [-0.0, 0.25],
        [0.8125, -0.1875],
        [0.75, 1.125],
        [1.125, 1.0],
        [0.59375, 0.1875],
        [0.0625, 0.34375],
        [0.0, 0.25],
        [1.125, 1.0],
    ];
    let manual = |uv: [[f32; 2]; 9]| {
        let doc = json!({
            "version":1,"camera":actual.camera,"light":actual.light,
            "images":[STANDARD.encode(&texels)],
            "objects":[{"id":"hand-built-vertex-seam","position":[0.,0.,0.],
                "geometry":{"kind":"mesh","positions":order.map(|i| p[i]),"normals":order.map(|i| n[i]),
                            "indices":indices,"uv":uv},
                "material":{"base_color":[0.8,0.8,0.8],"roughness":0.8,"metallic":0.0},
                "base_color_texture":{"image":0,"alpha_factor":1.0}}],
        });
        load(&doc)
    };
    let exact = manual(uv);
    let collapsed = manual(order.map(|i| uv[i]));
    let wrong_v = manual(uv.map(|[u, v]| [u, 1.0 - v]));
    let mesh = &reopened.meshes[0];
    assert_eq!(mesh.indices, indices);
    assert!(mesh
        .uv
        .iter()
        .map(|pair| pair.to_array().map(f32::to_bits))
        .eq(uv.map(|pair| pair.map(f32::to_bits))));
    assert_eq!(mesh.paint.as_ref().unwrap().image.bytes(), texels);

    let mut renderer = Renderer::new();
    renderer.enable_replay_phases();
    for eye in [actual.camera.eye, Vec3::new(-1.7, 0.82, 4.25)] {
        let observed = frame(&mut renderer, &reopened, eye);
        assert_eq!(observed, frame(&mut renderer, &exact, eye));
        for wrong in [&collapsed, &wrong_v] {
            let comparison = frame(&mut renderer, wrong, eye);
            assert_ne!(observed.0, comparison.0, "the texture seam must be visible");
            assert_eq!(
                observed.1, comparison.1,
                "no UV edit may change camera depth"
            );
        }
    }
}

#[test]
#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
fn indexed_usda_uv_identity_and_seam_match_textured_rgb_and_raw_depth() {
    use crate::import::{into_scene, ImportKind};

    let source = br#"#usda 1.0
(
    defaultPrim = "RozzModeling"
    upAxis = "Y"
    metersPerUnit = 1
)
def Xform "RozzModeling"
{
    def Mesh "Mesh_0"
    {
        uniform token subdivisionScheme = "none"
        uniform token orientation = "rightHanded"
        point3f[] points = [(-0.875,-0.75,0.125),(0.75,-0.625,0.1875),(0.875,0.625,0.375),(-0.625,0.75,0.625)]
        normal3f[] normals = [(0.6,0,0.8),(0,0.6,0.8),(0,0,1),(-0.6,0,0.8)] (interpolation = "vertex")
        texCoord2f[] primvars:st = [(0.8125,1.1875),(-0.375,0.1),(-0.0,0.75),(-0.375,0.1),(0.0625,0.65625),(1.125,0.0)]
            (interpolation = "faceVarying")
        int[] primvars:st:indices = [0,1,2,5,3,4]
        int[] faceVertexCounts = [3,3]
        int[] faceVertexIndices = [2,0,1,3,0,2]
    }
}
"#;
    let texels = png(
        png::ColorType::Rgba,
        &[
            202, 73, 21, 0, 22, 185, 71, 255, 40, 50, 210, 4, 223, 199, 18, 83,
        ],
    );
    let mut scene = Scene::empty();
    scene.camera = crate::scene::Camera {
        eye: Vec3::new(0.39, 1.24, 4.51),
        target: Vec3::new(0.0, 0.0, 0.3),
        fov_y_deg: 34.0,
    };
    scene.light = crate::scene::Light {
        direction: Vec3::new(0.28, 0.39, 1.0),
        color: Vec3::new(0.91, 1.0, 0.89),
        intensity: 3.12,
    };
    let receipt = into_scene(source, ImportKind::Usda, &mut scene).unwrap();
    // Same-value table rows 1 and 3 still get separate native vertices.
    assert_eq!(
        (receipt.objects, receipt.vertices, receipt.triangles),
        (1, 6, 2)
    );
    scene
        .bind_base_color_png("import-Mesh_0", texels.clone())
        .unwrap();
    let reopened = Scene::parse(&serde_json::to_string(&scene).unwrap())
        .unwrap()
        .generate()
        .unwrap();

    let p = [
        [-0.875, -0.75, 0.125],
        [0.75, -0.625, 0.1875],
        [0.875, 0.625, 0.375],
        [-0.625, 0.75, 0.625],
    ];
    let n = [
        [0.6, 0.0, 0.8],
        [0.0, 0.6, 0.8],
        [0.0, 0.0, 1.0],
        [-0.6, 0.0, 0.8],
    ];
    let order = [0, 1, 2, 3, 0, 2];
    let indices = [2, 0, 1, 3, 4, 5];
    let uv: [[f32; 2]; 6] = [
        [-0.375, 0.9],
        [-0.0, 0.25],
        [0.8125, -0.1875],
        [1.125, 1.0],
        [-0.375, 0.9],
        [0.0625, 0.34375],
    ];
    let separately_baked = |uv: [[f32; 2]; 6]| {
        let doc = json!({
            "version":1,"camera":scene.camera,"light":scene.light,
            "images":[STANDARD.encode(&texels)],
            "objects":[{"id":"manual-expanded-indexed-seam","position":[0.,0.,0.],
                "geometry":{"kind":"mesh","positions":order.map(|i| p[i]),"normals":order.map(|i| n[i]),
                            "indices":indices,"uv":uv},
                "material":{"base_color":[0.8,0.8,0.8],"roughness":0.8,"metallic":0.0},
                "base_color_texture":{"image":0,"alpha_factor":1.0}}],
        });
        load(&doc)
    };
    let expected = separately_baked(uv);
    let collapsed = separately_baked(order.map(|i| uv[i]));
    let wrong_v = separately_baked(uv.map(|[u, v]| [u, 1.0 - v]));
    let actual = &reopened.meshes[0];
    assert_eq!(actual.indices, indices);
    assert_eq!(actual.vertices[0], actual.vertices[4]);
    assert!(actual
        .uv
        .iter()
        .map(|pair| pair.to_array().map(f32::to_bits))
        .eq(uv.map(|pair| pair.map(f32::to_bits))));
    assert_eq!(actual.paint.as_ref().unwrap().image.bytes(), texels);

    let mut renderer = Renderer::new();
    renderer.enable_replay_phases();
    for eye in [scene.camera.eye, Vec3::new(-1.6, 0.83, 4.14)] {
        let observed = frame(&mut renderer, &reopened, eye);
        assert_eq!(observed, frame(&mut renderer, &expected, eye));
        for alternative in [&collapsed, &wrong_v] {
            let comparison = frame(&mut renderer, alternative, eye);
            assert_ne!(
                observed.0, comparison.0,
                "wrong corner mapping must affect RGB"
            );
            assert_eq!(observed.1, comparison.1, "UVs must not change camera depth");
        }
    }
}

#[test]
#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
fn usda_corner_normal_and_uv_aliases_preserve_hard_edge_cpu_rgb_and_raw_depth() {
    use crate::import::{into_scene, ImportKind};

    let source = br#"#usda 1.0
(
    defaultPrim = "RozzModeling"
    upAxis = "Y"
    metersPerUnit = 1
)
def Xform "RozzModeling"
{
    def Mesh "Mesh_0"
    {
        uniform token subdivisionScheme = "none"
        uniform token orientation = "rightHanded"
        point3f[] points = [(0.125,0,0.25),(-1,-0.9375,0.25),(1.125,0,0.25),(0.875,1,-0.5),(-1,0,0.25)]
        normal3f[] normals = [(0,0,1),(0,0,1),(0,0,1),(-0.0,0.6,0.8),(-0.0,0.6,0.8),(-0.0,0.6,0.8),
            (-0.0,0.6,0.8),(-0.0,0.6,0.8),(-0.0,0.6,0.8),(-0.0,0,1),(-0.0,0.6,0.8),(0,0,1)]
            (interpolation = "faceVarying")
        texCoord2f[] primvars:st = [(0.0625,0.65625),(0.59375,0.8125),(-0.0,0.75),(-0.375,0.1),(0.8125,1.1875),
            (0.75,-0.125),(1.125,0),(0,0.75),(0.59375,0.8125),(1.125,0.0000000298023223876953125)]
            (interpolation = "faceVarying")
        int[] primvars:st:indices = [4,3,2,4,1,4,6,8,0,2,1,9]
        int[] faceVertexCounts = [3,3,3,3]
        int[] faceVertexIndices = [2,0,1,3,0,2,4,0,3,1,0,4]
    }
}
"#;
    let texels = png(
        png::ColorType::Rgba,
        &[
            202, 73, 21, 0, 22, 185, 71, 255, 40, 50, 210, 4, 223, 199, 18, 83,
        ],
    );
    let mut scene = Scene::empty();
    scene.camera = crate::scene::Camera {
        eye: Vec3::new(0.48, 1.22, 4.6),
        target: Vec3::new(0.0, 0.0, 0.22),
        fov_y_deg: 35.0,
    };
    scene.light = crate::scene::Light {
        direction: Vec3::new(0.27, 0.38, 1.0),
        color: Vec3::new(0.92, 1.0, 0.88),
        intensity: 3.05,
    };
    let receipt = into_scene(source, ImportKind::Usda, &mut scene).unwrap();
    assert_eq!(
        (receipt.objects, receipt.vertices, receipt.triangles),
        (1, 11, 4)
    );
    scene
        .bind_base_color_png("import-Mesh_0", texels.clone())
        .unwrap();
    let reopened = Scene::parse(&serde_json::to_string(&scene).unwrap())
        .unwrap()
        .generate()
        .unwrap();

    let p: [[f32; 3]; 5] = [
        [0.125, 0.0, 0.25],
        [-1.0, -0.9375, 0.25],
        [1.125, 0.0, 0.25],
        [0.875, 1.0, -0.5],
        [-1.0, 0.0, 0.25],
    ];
    let order = [0, 1, 2, 3, 4, 0, 2, 0, 3, 1, 4];
    let indices = [2, 0, 1, 3, 5, 6, 4, 7, 8, 9, 5, 10];
    let a = [0.0, 0.0, 1.0];
    let b = [-0.0, 0.6, 0.8];
    let n: [[f32; 3]; 11] = [a, a, a, b, b, b, b, b, b, [-0.0, 0.0, 1.0], a];
    let uv: [[f32; 2]; 11] = [
        [-0.375, 0.9],
        [-0.0, 0.25],
        [0.8125, -0.1875],
        [0.8125, -0.1875],
        [1.125, 1.0],
        [0.59375, 0.1875],
        [0.8125, -0.1875],
        [0.59375, 0.1875],
        [0.0625, 0.34375],
        [-0.0, 0.25],
        [1.125, 1.0],
    ];
    let expected_p = order.map(|i| p[i]);
    let manual = |normal_rows: [[f32; 3]; 11], uv_rows: [[f32; 2]; 11]| {
        let doc = json!({
            "version":1,"camera":scene.camera,"light":scene.light,
            "images":[STANDARD.encode(&texels)],
            "objects":[{"id":"independent-baked-fold","position":[0.,0.,0.],
                "geometry":{"kind":"mesh","positions":expected_p,"normals":normal_rows,
                            "indices":indices,"uv":uv_rows},
                "material":{"base_color":[0.8,0.8,0.8],"roughness":0.8,"metallic":0.0},
                "base_color_texture":{"image":0,"alpha_factor":1.0}}],
        });
        load(&doc)
    };
    let expected = manual(n, uv);
    let collapsed_n = manual(order.map(|i| [a, a, a, b, b][i]), uv);
    let collapsed_uv = manual(n, order.map(|i| uv[i]));
    let actual = &reopened.meshes[0];
    assert_eq!(actual.indices, indices);
    assert!(actual
        .vertices
        .iter()
        .zip(expected_p.into_iter().zip(n))
        .all(
            |(vertex, (p, n))| vertex.position.to_array().map(f32::to_bits) == p.map(f32::to_bits)
                && vertex.normal.to_array().map(f32::to_bits) == n.map(f32::to_bits)
        ));
    assert!(actual
        .uv
        .iter()
        .map(|pair| pair.to_array().map(f32::to_bits))
        .eq(uv.map(|pair| pair.map(f32::to_bits))));
    assert_eq!(actual.paint.as_ref().unwrap().image.bytes(), texels);

    let mut renderer = Renderer::new();
    renderer.enable_replay_phases();
    for eye in [scene.camera.eye, Vec3::new(-1.51, 0.92, 4.18)] {
        let observed = frame(&mut renderer, &reopened, eye);
        assert_eq!(observed, frame(&mut renderer, &expected, eye));
        for alternative in [&collapsed_n, &collapsed_uv] {
            let comparison = frame(&mut renderer, alternative, eye);
            assert_ne!(observed.0, comparison.0, "both visible seams must matter");
            assert_eq!(observed.1, comparison.1, "shading must not alter depth");
        }
    }
}

#[test]
#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
fn big_endian_ply_matches_independent_authored_rgb_and_raw_depth() {
    use crate::import::{into_scene, ImportKind};

    // Both sides of the diagonal deliberately keep separate point rows,
    // UVs and authored normals. The source property order is not XYZ/N/ST.
    let p: [[f32; 3]; 6] = [
        [-1.125, -0.875, 0.125],
        [0.875, -0.6875, 0.25],
        [0.75, 0.8125, 0.375],
        [-1.125, -0.875, 0.125],
        [0.75, 0.8125, 0.375],
        [-0.875, 0.75, 0.5625],
    ];
    let n: [[f32; 3]; 6] = [
        [-0.0, 0.6, 0.8],
        [0.6, -0.0, 0.8],
        [-0.6, 0.0, 0.8],
        [0.0, 0.0, 1.0],
        [0.0, -0.6, 0.8],
        [f32::from_bits(1), 0.0, 1.0],
    ];
    let st: [[f32; 2]; 6] = [
        [-0.0, 0.75],
        [0.875, -0.25],
        [1.125, 0.6875],
        [0.59375, 1.0],
        [-1.5, 1.0 / 67_108_864.0],
        [f32::from_bits(1), 0.8125],
    ];
    let expected_uv: [[f32; 2]; 6] = [
        [-0.0, 0.25],
        [0.875, 1.25],
        [1.125, 0.3125],
        [0.59375, 0.0],
        [-1.5, 1.0],
        [f32::from_bits(1), 0.1875],
    ];
    let indices = [2_u32, 0, 1, 3, 4, 5];
    let encoded = |big: bool| {
        let encoding = if big {
            "binary_big_endian"
        } else {
            "binary_little_endian"
        };
        let word = |n: u32| {
            if big {
                n.to_be_bytes()
            } else {
                n.to_le_bytes()
            }
        };
        let mut bytes = format!(
            "ply\nformat {encoding} 1.0\nelement vertex 6\n\
             property float s\nproperty float x\nproperty float ny\nproperty float z\n\
             property float t\nproperty float nx\nproperty float y\nproperty float nz\n\
             element face 2\nproperty list uchar int vertex_indices\nend_header\n"
        )
        .into_bytes();
        for (([x, y, z], [nx, ny, nz]), [s, t]) in p.into_iter().zip(n).zip(st) {
            for v in [s, x, ny, z, t, nx, y, nz] {
                bytes.extend(word(v.to_bits()));
            }
        }
        for tri in indices.as_chunks::<3>().0 {
            bytes.push(3);
            for &i in tri {
                bytes.extend(word(i));
            }
        }
        bytes
    };

    let texels = png(
        png::ColorType::Rgba,
        &[
            202, 73, 21, 0, 22, 185, 71, 255, 40, 50, 210, 4, 223, 199, 18, 83,
        ],
    );
    let mut scene = Scene::empty();
    scene.camera = crate::scene::Camera {
        eye: Vec3::new(0.48, 1.22, 4.6),
        target: Vec3::new(0.0, 0.0, 0.22),
        fov_y_deg: 35.0,
    };
    scene.light = crate::scene::Light {
        direction: Vec3::new(0.27, 0.38, 1.0),
        color: Vec3::new(0.92, 1.0, 0.88),
        intensity: 3.05,
    };
    let reopened = |big| {
        let mut project = scene.clone();
        let receipt = into_scene(&encoded(big), ImportKind::Ply, &mut project).unwrap();
        assert_eq!(
            (receipt.objects, receipt.vertices, receipt.triangles),
            (1, 6, 2)
        );
        project
            .bind_base_color_png("import-ply", texels.clone())
            .unwrap();
        let stored = serde_json::to_string(&project).unwrap();
        (Scene::parse(&stored).unwrap().generate().unwrap(), stored)
    };
    let (observed, big_native) = reopened(true);
    let (legacy, little_native) = reopened(false);
    assert_eq!(big_native, little_native);
    let actual = &observed.meshes[0];
    assert_eq!(actual.indices, indices);
    assert!(actual
        .vertices
        .iter()
        .zip(p.into_iter().zip(n))
        .all(
            |(vertex, (p, n))| vertex.position.to_array().map(f32::to_bits) == p.map(f32::to_bits)
                && vertex.normal.to_array().map(f32::to_bits) == n.map(f32::to_bits)
        ));
    assert!(actual
        .uv
        .iter()
        .map(|pair| pair.to_array().map(f32::to_bits))
        .eq(expected_uv.map(|pair| pair.map(f32::to_bits))));
    assert_eq!(actual.paint.as_ref().unwrap().image.bytes(), texels);

    let manual = |uv: [[f32; 2]; 6]| {
        let doc = json!({
            "version":1,"camera":scene.camera,"light":scene.light,
            "images":[STANDARD.encode(&texels)],
            "objects":[{"id":"manual-endian-independent-mesh","position":[0.,0.,0.],
                "geometry":{"kind":"mesh","positions":p,"normals":n,"indices":indices,"uv":uv},
                "material":{"base_color":[0.8,0.8,0.8],"roughness":0.8,"metallic":0.0},
                "base_color_texture":{"image":0,"alpha_factor":1.0}}],
        });
        load(&doc)
    };
    let expected = manual(expected_uv);
    let wrong_v = manual(st);
    let mut renderer = Renderer::new();
    renderer.enable_replay_phases();
    for eye in [scene.camera.eye, Vec3::new(-1.51, 0.92, 4.18)] {
        let actual = frame(&mut renderer, &observed, eye);
        assert_eq!(actual, frame(&mut renderer, &legacy, eye));
        assert_eq!(actual, frame(&mut renderer, &expected, eye));
        let alternative = frame(&mut renderer, &wrong_v, eye);
        assert_ne!(
            actual.0, alternative.0,
            "wrong origin must affect texture RGB"
        );
        assert_eq!(actual.1, alternative.1, "UV convention cannot change depth");
    }
}

#[test]
fn usda_preview_material_matches_native_factor_rgb_and_raw_depth() {
    use crate::import::{into_scene, ImportKind};

    let source = br#"#usda 1.0
(
    defaultPrim = "RozzModeling"
    upAxis = "Y"
    metersPerUnit = 1
)
def Xform "RozzModeling"
{
    def Scope "Looks"
    {
        def Material "Atlantic"
        {
            token outputs:surface.connect = </RozzModeling/Looks/Atlantic/Finish.outputs:surface>
            def Shader "Finish"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.15625,0.6875,0.9375)
                float inputs:metallic = 0.125
                float inputs:roughness = 0.71875
                token outputs:surface
            }
        }
        def Material "Copper"
        {
            token outputs:surface.connect = </RozzModeling/Looks/Copper/Pbr.outputs:surface>
            def Shader "Pbr"
            {
                uniform token info:id = "UsdPreviewSurface"
                float inputs:opacity = 1
                float inputs:opacityThreshold = 0
                int inputs:useSpecularWorkflow = 0
                color3f inputs:diffuseColor = (0.875,0.1875,0.3125)
                float inputs:metallic = 0.625
                float inputs:roughness = 0.21875
                token outputs:surface
            }
        }
    }
    def Mesh "Mesh_0" (prepend apiSchemas = ["MaterialBindingAPI"])
    {
        uniform token subdivisionScheme = "none"
        uniform token orientation = "rightHanded"
        point3f[] points = [(-1.35,-0.65,0.20),(-0.15,-0.62,0.28),(-0.71,0.66,0.42)]
        normal3f[] normals = [(-0.0,0.6,0.8),(0.6,0.0,0.8),(0.0,-0.6,0.8)] (interpolation = "vertex")
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [2,0,1]
        rel material:binding = </RozzModeling/Looks/Copper>
    }
    def Mesh "Mesh_1" (prepend apiSchemas = ["MaterialBindingAPI"])
    {
        uniform token subdivisionScheme = "none"
        uniform token orientation = "rightHanded"
        point3f[] points = [(0.02,-0.64,0.22),(1.4,-0.78,0.19),(0.70,0.65,0.36)]
        normal3f[] normals = [(-0.0,0.6,0.8),(0.6,0.0,0.8),(0.0,-0.6,0.8)] (interpolation = "vertex")
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [2,0,1]
        rel material:binding = </RozzModeling/Looks/Atlantic>
    }
}
"#;
    let mut scene = Scene::empty();
    scene.camera = crate::scene::Camera {
        eye: Vec3::new(0.48, 1.07, 5.3),
        target: Vec3::new(0.0, 0.1, 0.2),
        fov_y_deg: 39.0,
    };
    scene.light = crate::scene::Light {
        direction: Vec3::new(0.32, 0.39, 1.0),
        color: Vec3::new(0.93, 1.0, 0.88),
        intensity: 3.4,
    };
    let receipt = into_scene(source, ImportKind::Usda, &mut scene).unwrap();
    assert_eq!(
        (receipt.objects, receipt.vertices, receipt.triangles),
        (2, 6, 2)
    );
    let observed = Scene::parse(&serde_json::to_string(&scene).unwrap())
        .unwrap()
        .generate()
        .unwrap();
    let w = json!({"base_color":[0.875,0.1875,0.3125],"roughness":0.21875,"metallic":0.625});
    let c = json!({"base_color":[0.15625,0.6875,0.9375],"roughness":0.71875,"metallic":0.125});
    let default = json!({"base_color":[0.8,0.8,0.8],"roughness":0.8,"metallic":0.0});
    let mesh_a = json!([
        [-1.35, -0.65, 0.20],
        [-0.15, -0.62, 0.28],
        [-0.71, 0.66, 0.42]
    ]);
    let mesh_b = json!([[0.02, -0.64, 0.22], [1.4, -0.78, 0.19], [0.70, 0.65, 0.36]]);
    let normals = json!([[-0.0, 0.6, 0.8], [0.6, 0.0, 0.8], [0.0, -0.6, 0.8]]);
    let manual_scene = |m0: &Value, m1: &Value| {
        load(&json!({
            "version":1,"camera":scene.camera,"light":scene.light,
            "objects":[
                {"id":"hand-built-warm","position":[0.,0.,0.],
                 "geometry":{"kind":"mesh","positions":mesh_a,"normals":normals,"indices":[2,0,1]},
                 "material":m0},
                {"id":"hand-built-cool","position":[0.,0.,0.],
                 "geometry":{"kind":"mesh","positions":mesh_b,"normals":normals,"indices":[2,0,1]},
                 "material":m1}]
        }))
    };
    let expected = manual_scene(&w, &c);
    let swapped = manual_scene(&c, &w);
    let unpainted = manual_scene(&default, &default);
    for (got, want) in observed.meshes.iter().zip(&expected.meshes) {
        assert_eq!(got.material, want.material);
        assert_eq!(got.indices, want.indices);
        assert!(got.vertices.iter().zip(&want.vertices).all(|(a, b)| {
            a.position.to_array().map(f32::to_bits) == b.position.to_array().map(f32::to_bits)
                && a.normal.to_array().map(f32::to_bits) == b.normal.to_array().map(f32::to_bits)
        }));
        assert!(got.paint.is_none() && got.metallic_roughness.is_none());
    }
    let mut renderer = Renderer::new();
    renderer.enable_replay_phases();
    for eye in [scene.camera.eye, Vec3::new(-1.2, 0.9, 5.65)] {
        let actual = frame(&mut renderer, &observed, eye);
        assert_eq!(actual, frame(&mut renderer, &expected, eye));
        for alternative in [&swapped, &unpainted] {
            let alternative = frame(&mut renderer, alternative, eye);
            assert_ne!(actual.0, alternative.0, "matte lookup must affect CPU RGB");
            assert_eq!(
                actual.1, alternative.1,
                "OPAQUE scalars cannot affect depth"
            );
        }
    }
}

#[test]
fn ascii_stl_matches_old_binary_winding_cpu_rgb_and_raw_depth() {
    use crate::import::{into_scene, ImportKind};

    let ascii = b"solid fold
facet normal -0 0 -1
 outer loop
  vertex -1 -.75 .125
  vertex -1 1 .125
  vertex .875 -.75 .125
 endloop
endfacet
facet normal 0 -9 -0
 outer loop
  vertex -1 -.75 .125
  vertex .875 -.75 .125
  vertex -1 -.75 1.375
 endloop
endfacet
facet normal 0 0 0
 outer loop
  vertex -1 -.75 .125
  vertex -1 -.75 1.375
  vertex -1 1 .125
 endloop
endfacet
facet normal 0 0 -1
 outer loop
  vertex .875 -.75 .125
  vertex -1 1 .125
  vertex -1 -.75 1.375
 endloop
endfacet
endsolid fold
";
    let p: [[f32; 3]; 4] = [
        [-1.0, -0.75, 0.125],
        [0.875, -0.75, 0.125],
        [-1.0, 1.0, 0.125],
        [-1.0, -0.75, 1.375],
    ];
    let i = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3];
    let input_n: [[f32; 3]; 4] = [
        [-0.0, 0.0, -1.0],
        [0.0, -9.0, -0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
    ];
    let mut binary = vec![0; 80];
    binary[..14].copy_from_slice(b"solid but wire");
    binary.extend(4_u32.to_le_bytes());
    for (tri, raw) in i.as_chunks::<3>().0.iter().zip(input_n) {
        for xyz in std::iter::once(raw).chain(tri.iter().map(|&v| p[v])) {
            binary.extend(xyz.into_iter().flat_map(f32::to_le_bytes));
        }
        binary.extend(0_u16.to_le_bytes());
    }

    let mut scene = Scene::empty();
    scene.camera = crate::scene::Camera {
        eye: Vec3::new(2.0, -3.1, 4.4),
        target: Vec3::new(-0.33, -0.1, 0.52),
        fov_y_deg: 35.0,
    };
    scene.light = crate::scene::Light {
        direction: Vec3::new(0.31, -0.42, 1.0),
        color: Vec3::new(0.91, 1.0, 0.88),
        intensity: 3.35,
    };
    let load_stl = |source| {
        let mut project = scene.clone();
        let receipt = into_scene(source, ImportKind::Stl, &mut project).unwrap();
        assert_eq!(
            (receipt.objects, receipt.vertices, receipt.triangles),
            (1, 12, 4)
        );
        let saved = serde_json::to_string(&project).unwrap();
        (Scene::parse(&saved).unwrap().generate().unwrap(), saved)
    };
    let (observed, got) = load_stl(ascii.as_slice());
    let (old, want) = load_stl(binary.as_slice());
    assert_eq!(got, want);

    let positions = i.map(|v| p[v]);
    let indices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    let dihedral = [0x3ef4_249f, 0x3f02_ca7a, 0x3f37_1b77].map(f32::from_bits);
    let per_face = [
        [-0.0, 0.0, -1.0],
        [0.0, -1.0, -0.0],
        [-1.0, 0.0, 0.0],
        dihedral,
    ];
    let normals: [[f32; 3]; 12] = std::array::from_fn(|j| per_face[j / 3]);
    let mesh = &observed.meshes[0];
    assert_eq!(mesh.vertices.len(), 12);
    assert_eq!(mesh.indices, indices);
    assert!(mesh
        .vertices
        .iter()
        .zip(positions.into_iter().zip(normals))
        .all(
            |(vertex, (p, n))| vertex.position.to_array().map(f32::to_bits) == p.map(f32::to_bits)
                && vertex.normal.to_array().map(f32::to_bits) == n.map(f32::to_bits)
        ));
    let manually_authored = |n: [[f32; 3]; 12]| {
        let doc = json!({
            "version":1,"camera":scene.camera,"light":scene.light,
            "objects":[{"id":"manual-tetra","position":[0.,0.,0.],
                        "geometry":{"kind":"mesh","positions":positions,"normals":n,"indices":indices},
                        "material":{"base_color":[0.67,0.69,0.71],"roughness":0.8,"metallic":0.0}}],
        });
        load(&doc)
    };
    let expected = manually_authored(normals);
    let wrong = manually_authored([[0., 0., 1.]; 12]);
    let mut renderer = Renderer::new();
    renderer.enable_replay_phases();
    for eye in [scene.camera.eye, Vec3::new(-3.2, 0.46, 4.3)] {
        let actual = frame(&mut renderer, &observed, eye);
        assert_eq!(actual, frame(&mut renderer, &old, eye));
        assert_eq!(actual, frame(&mut renderer, &expected, eye));
        let alternative = frame(&mut renderer, &wrong, eye);
        assert_ne!(
            actual.0, alternative.0,
            "facet normal repair must affect RGB"
        );
        assert_eq!(
            actual.1, alternative.1,
            "facet normals cannot move geometry"
        );
    }
}

#[test]
fn usda_display_color_inherits_source_rgb_at_hard_edges_and_matches_cpu_depth() {
    use crate::import::{into_scene, ImportKind};

    let source = br#"#usda 1.0
(
    defaultPrim = "RozzModeling"
    upAxis = "Y"
    metersPerUnit = 1
)
def Xform "RozzModeling"
{
    def Mesh "Mesh_0"
    {
        uniform token subdivisionScheme = "none"
        uniform token orientation = "rightHanded"
        point3f[] points = [(0.125,0,0.25),(-1,-0.9375,0.25),(1.125,0,0.25),(0.875,1,-0.5),(-1,0,0.25)]
        normal3f[] normals = [(0,0,1),(0,0,1),(0,0,1),(-0.0,0.6,0.8),(-0.0,0.6,0.8),(-0.0,0.6,0.8),
            (-0.0,0.6,0.8),(-0.0,0.6,0.8),(-0.0,0.6,0.8),(-0.0,0,1),(-0.0,0.6,0.8),(0,0,1)]
            (interpolation = "faceVarying")
        color3f[] primvars:displayColor = [(-0.0,0.1796875,0.9130859375),(0.8720703125,1.40129846e-45,0.1767578125),
            (0.1953125,0.8828125,0.099609375),(1.0,0.4501953125,0.6708984375),(0.3212890625,0.775390625,0.2255859375)]
            (interpolation = "vertex")
        int[] faceVertexCounts = [3,3,3,3]
        int[] faceVertexIndices = [2,0,1,3,0,2,4,0,3,1,0,4]
    }
}
"#;
    let mut scene = Scene::empty();
    scene.camera = crate::scene::Camera {
        eye: Vec3::new(0.48, 1.22, 4.6),
        target: Vec3::new(0.0, 0.0, 0.22),
        fov_y_deg: 35.0,
    };
    scene.light = crate::scene::Light {
        direction: Vec3::new(0.27, 0.38, 1.0),
        color: Vec3::new(0.92, 1.0, 0.88),
        intensity: 3.05,
    };
    let receipt = into_scene(source, ImportKind::Usda, &mut scene).unwrap();
    assert_eq!(
        (receipt.objects, receipt.vertices, receipt.triangles),
        (1, 9, 4)
    );
    let reopened = Scene::parse(&serde_json::to_string(&scene).unwrap())
        .unwrap()
        .generate()
        .unwrap();

    let p: [[f32; 3]; 5] = [
        [0.125, 0.0, 0.25],
        [-1.0, -0.9375, 0.25],
        [1.125, 0.0, 0.25],
        [0.875, 1.0, -0.5],
        [-1.0, 0.0, 0.25],
    ];
    let order = [0, 1, 2, 3, 4, 0, 2, 1, 4];
    let indices = [2_u16, 0, 1, 3, 5, 6, 4, 5, 3, 7, 5, 8];
    let a = [0.0, 0.0, 1.0];
    let b = [-0.0, 0.6, 0.8];
    let normals: [[f32; 3]; 9] = [a, a, a, b, b, b, b, [-0.0, 0.0, 1.0], a];
    let colors: [[f32; 3]; 5] = [
        [-0.0, 184.0 / 1024.0, 935.0 / 1024.0],
        [893.0 / 1024.0, f32::from_bits(1), 181.0 / 1024.0],
        [200.0 / 1024.0, 904.0 / 1024.0, 102.0 / 1024.0],
        [1.0, 461.0 / 1024.0, 687.0 / 1024.0],
        [329.0 / 1024.0, 794.0 / 1024.0, 231.0 / 1024.0],
    ];
    let positions = order.map(|idx| p[idx]);
    let expected_rgb = order.map(|idx| colors[idx]);
    let mesh = &reopened.meshes[0];
    assert_eq!(mesh.vertices.len(), positions.len());
    assert_eq!(mesh.indices, indices.map(u32::from));
    assert_ne!(mesh.vertices[0].normal, mesh.vertices[5].normal);
    assert!(mesh
        .vertices
        .iter()
        .zip(positions.into_iter().zip(normals))
        .all(
            |(vertex, (p, n))| vertex.position.to_array().map(f32::to_bits) == p.map(f32::to_bits)
                && vertex.normal.to_array().map(f32::to_bits) == n.map(f32::to_bits)
        ));
    assert!(mesh
        .vertex_rgb
        .as_ref()
        .unwrap()
        .iter()
        .map(|rgb| rgb.to_array().map(f32::to_bits))
        .eq(expected_rgb.map(|rgb| rgb.map(f32::to_bits))));
    assert_eq!(mesh.material.base_color, Vec3::ONE);
    assert!(mesh.paint.is_none() && mesh.uv.is_empty());

    let packed_indices = format!(
        "u16le:{}",
        STANDARD.encode(
            indices
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect::<Vec<_>>(),
        )
    );
    let manual = |rgb: [[f32; 3]; 9], base: [f32; 3]| {
        let doc = json!({
            "version":1,"camera":scene.camera,"light":scene.light,
            "objects":[{"id":"manual-color-hard-edges","position":[0.,0.,0.],
                        "geometry":{"kind":"mesh_compact_rgb","positions":f32le(&positions),
                                    "normals":f32le(&normals),"indices":packed_indices,
                                    "rgb_f32le":f32le(&rgb)},
                        "material":{"base_color":base,"roughness":0.8,"metallic":0.0}}],
        });
        load(&doc)
    };
    let expected = manual(expected_rgb, [1.0; 3]);
    let misordered = manual(order.map(|idx| colors[(idx + 1) % colors.len()]), [1.0; 3]);
    let unwanted_tint = manual(expected_rgb, [0.8; 3]);
    let mut renderer = Renderer::new();
    renderer.enable_replay_phases();
    for eye in [scene.camera.eye, Vec3::new(-1.51, 0.92, 4.18)] {
        let actual = frame(&mut renderer, &reopened, eye);
        assert_eq!(actual, frame(&mut renderer, &expected, eye));
        for alternative in [&misordered, &unwanted_tint] {
            let alternative = frame(&mut renderer, alternative, eye);
            assert_ne!(actual.0, alternative.0, "source RGB must remain visible");
            assert_eq!(actual.1, alternative.1, "authored RGB cannot affect depth");
        }
    }
}

#[test]
fn actual_opaque_sided_base_png_reopens_with_exact_front_and_back_rgb_and_depth() {
    use crate::import::{into_scene, ImportKind};
    use crate::scene::{Camera, Light};

    let positions: [[f32; 3]; 4] = [
        [-0.8125, -0.6875, 0.15625],
        [0.875, -0.5625, 0.21875],
        [0.75, 0.8125, 0.3125],
        [-0.71875, 0.65625, 0.1875],
    ];
    let normals: [[f32; 3]; 4] = [
        [-0.0, 0.6, 0.8],
        [-0.6, 0.0, 0.8],
        [0.48, -0.36, 0.8],
        [0.6, -0.0, 0.8],
    ];
    let uv: [[f32; 2]; 4] = [
        [-0.0, f32::from_bits(1)],
        [1.3125, -0.1875],
        [1.1875, 1.3125],
        [-0.375, 0.875],
    ];
    let indices = [2_u16, 0, 1, 3, 0, 2];
    let texels = [
        221, 88, 14, 0, 39, 195, 32, 255, 91, 48, 241, 161, 206, 164, 40, 4,
    ];
    let image = png(png::ColorType::Rgba, &texels);
    let alpha_only = png(
        png::ColorType::Rgba,
        &std::array::from_fn::<_, 16, _>(|i| if i % 4 == 3 { 255 } else { texels[i] }),
    );
    let words = |v: &[[f32; 3]]| {
        v.iter()
            .flatten()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>()
    };
    let mut bytes = Vec::new();
    let mut views = Vec::new();
    let mut store = |data: &[u8], target| {
        bytes.resize(bytes.len().next_multiple_of(4), 0);
        let mut v = json!({"buffer":0, "byteOffset":bytes.len(),"byteLength":data.len()});
        if let Some(target) = target {
            v["target"] = json!(target);
        }
        views.push(v);
        bytes.extend_from_slice(data);
        views.len() - 1
    };
    let p = store(&words(&positions), Some(34962));
    let n = store(&words(&normals), Some(34962));
    let u = store(
        &uv.into_iter()
            .flatten()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>(),
        Some(34962),
    );
    let i = store(
        &indices
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>(),
        Some(34963),
    );
    let t = store(&image, None);
    bytes.resize(bytes.len().next_multiple_of(4), 0);
    let doc = json!({
        "asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],
        "nodes":[{"mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2},
                                                        "indices":3,"material":0}]}],
        "accessors":[{"bufferView":p,"componentType":5126,"type":"VEC3","count":4,
                      "min":[-0.8125,-0.6875,0.15625], "max":[0.875,0.8125,0.3125]},
                     {"bufferView":n,"componentType":5126,"type":"VEC3","count":4},
                     {"bufferView":u,"componentType":5126,"type":"VEC2","count":4},
                     {"bufferView":i,"componentType":5123,"type":"SCALAR","count":6}],
        "buffers":[{"byteLength":bytes.len()}],"bufferViews":views,
        "materials":[{"doubleSided":true,"alphaMode":"OPAQUE","pbrMetallicRoughness":{
                       "baseColorTexture":{"index":0},"baseColorFactor":[0.6875,0.8125,0.4375,0.625],
                       "roughnessFactor":0.53125,"metallicFactor":0.15625}}],
        "textures":[{"source":0,"sampler":0}],"samplers":[{"minFilter":9728,"magFilter":9728}],
        "images":[{"bufferView":t,"mimeType":"image/png"}],
    });
    let mut json = serde_json::to_vec(&doc).unwrap();
    json.resize(json.len().next_multiple_of(4), b' ');
    let mut asset = b"glTF".to_vec();
    asset.extend_from_slice(&2_u32.to_le_bytes());
    asset.extend_from_slice(
        &u32::try_from(28 + json.len() + bytes.len())
            .unwrap()
            .to_le_bytes(),
    );
    for (tag, chunk) in [(b"JSON", json), (b"BIN\0", bytes)] {
        asset.extend_from_slice(&u32::try_from(chunk.len()).unwrap().to_le_bytes());
        asset.extend_from_slice(tag);
        asset.extend_from_slice(&chunk);
    }

    let camera = Camera {
        eye: Vec3::new(0.375, 0.21875, 4.0),
        target: Vec3::new(0.0625, 0.0625, 0.21875),
        fov_y_deg: 37.5,
    };
    let light = Light {
        direction: Vec3::new(0.25, 0.375, 1.0),
        color: Vec3::new(0.875, 1.0, 0.9375),
        intensity: 2.75,
    };
    let mut scene = Scene::empty();
    scene.camera = camera;
    scene.light = light;
    let report = into_scene(
        &asset,
        ImportKind::GlbDoubleSided { vertex_rgb: false },
        &mut scene,
    )
    .unwrap();
    assert_eq!(
        (report.objects, report.vertices, report.triangles),
        (1, 4, 2)
    );
    let reopened = Scene::parse(&serde_json::to_string(&scene).unwrap())
        .unwrap()
        .generate()
        .unwrap();
    let mesh = &reopened.meshes[0];
    assert!(mesh.double_sided && mesh.vertex_rgb.is_none());
    assert_eq!(mesh.indices, indices.map(u32::from));
    assert!(mesh
        .vertices
        .iter()
        .zip(positions.into_iter().zip(normals))
        .all(
            |(v, (p, n))| v.position.to_array().map(f32::to_bits) == p.map(f32::to_bits)
                && v.normal.to_array().map(f32::to_bits) == n.map(f32::to_bits)
        ));
    assert!(mesh
        .uv
        .iter()
        .map(|v| v.to_array().map(f32::to_bits))
        .eq(uv.map(|v| v.map(f32::to_bits))));
    let binding = mesh.paint.as_ref().unwrap();
    assert_eq!(binding.image.bytes(), image);
    assert_eq!(binding.alpha_factor.to_bits(), 0.625_f32.to_bits());
    assert!(binding.alpha_cutoff.is_none());

    // Generate independent native one-sided controls; geometry and coverage
    // are identical. Only the authored normal for the rear light and PNG vary.
    let manual = |flip: bool, vflip: bool, image: Option<&[u8]>| {
        let n = if flip {
            normals.map(|n| n.map(|x| -x))
        } else {
            normals
        };
        let mut obj = json!({"id":"native-control","position":[0.,0.,0.],
            "geometry":{"kind":"mesh","positions":positions,"normals":n,"indices":indices},
            "material":{"base_color":[0.6875,0.8125,0.4375],"roughness":0.53125,"metallic":0.15625}});
        let mut doc = json!({"version":1,"camera":camera,"light":light});
        if let Some(image) = image {
            obj["geometry"]["uv"] = json!(if vflip {
                uv.map(|[u, v]| [u, 1.0 - v])
            } else {
                uv
            });
            obj["base_color_texture"] = json!({"image":0,"alpha_factor":0.625});
            doc["images"] = json!([STANDARD.encode(image)]);
        }
        doc["objects"] = json!([obj]);
        load(&doc)
    };
    let mut renderer = Renderer::new();
    renderer.enable_replay_phases();
    for (eye, back) in [
        (camera.eye, false),
        (Vec3::new(-0.1875, 0.3125, -3.25), true),
    ] {
        let exact = frame(&mut renderer, &reopened, eye);
        assert!(exact.1.iter().filter(|&&d| d != 0).count() > 900);
        for image in [&image, &alpha_only] {
            assert_eq!(
                exact,
                frame(&mut renderer, &manual(back, false, Some(image)), eye)
            );
        }
        for compare in [
            manual(!back, false, Some(&image)),
            manual(back, true, Some(&image)),
            manual(back, false, None),
        ] {
            let alternative = frame(&mut renderer, &compare, eye);
            assert_ne!(
                exact.0, alternative.0,
                "back light or sampled base color was not discriminated"
            );
            assert_eq!(
                exact.1, alternative.1,
                "surface roles cannot affect OPAQUE depth"
            );
        }
        let mut invalid = reopened.clone();
        invalid.meshes[0].paint.as_mut().unwrap().alpha_cutoff = Some(-0.25);
        assert!(matches!(
            renderer.render(&invalid, &Camera { eye, ..camera }, 173, 131),
            Err(crate::render::RenderError::Geometry)
        ));
        let mut prior = b"unchanged output witness".to_vec();
        assert!(crate::glb::write_glb(&invalid, &mut prior).is_err());
        assert_eq!(prior, b"unchanged output witness");
    }
}
