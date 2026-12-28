use super::*;
use crate::scene::{Mesh, Vertex};
use crate::texture::Image;
use glam::Vec2;

const RGB: [[u8; 3]; 6] = [
    [9, 18, 45],
    [240, 31, 57],
    [49, 218, 107],
    [178, 95, 220],
    [96, 194, 14],
    [214, 161, 76],
];

fn image(palette: [[u8; 3]; 6]) -> Image {
    let mut bytes = Vec::new();
    let samples = palette
        .into_iter()
        .flat_map(|p| [p[0], p[1], p[2], 0])
        .collect::<Vec<_>>();
    {
        let mut encoder = png::Encoder::new(&mut bytes, 3, 2);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_color(png::ColorType::Rgba);
        encoder
            .write_header()
            .unwrap()
            .write_image_data(&samples)
            .unwrap();
    }
    Image::new(bytes).unwrap()
}

fn mesh(xs: &[f32], phase: usize, image: Option<Image>) -> Mesh {
    let mut vertices = Vec::new();
    let mut uv = Vec::new();
    for (i, &x) in xs.iter().enumerate() {
        let tile = (i + phase) % 6;
        let u = ((tile % 3) as f32 + 0.5) / 3. + (i as f32 - 4.0);
        let v = ((tile / 3) as f32 + 0.5) / 2. - (i as f32 - 3.0);
        vertices.extend(
            [(-0.5, -0.5), (0.5, -0.5), (-0.5, 0.5)]
                .into_iter()
                .map(|(dx, y)| Vertex {
                    position: Vec3::new(x + dx, y, 0.0),
                    normal: Vec3::Z,
                }),
        );
        uv.extend([
            Vec2::new(u - 0.04, v - 0.03),
            Vec2::new(u + 0.20, v - 0.05),
            Vec2::new(u - 0.12, v + 0.16),
        ]);
    }
    Mesh {
        indices: (0..vertices.len() as u32).collect(),
        vertices,
        uv,
        material: Material {
            base_color: Vec3::new(0.75, 0.42, 0.91),
            metallic: if phase.is_multiple_of(2) { 0.63 } else { 0.0 },
            roughness: 0.31,
        },
        paint: image.map(|image| texture::Paint {
            filter: crate::texture::BaseColorFilter::Nearest,
            image,
            alpha_factor: 0.0,
            alpha_cutoff: None,
        }),
        double_sided: false,
        vertex_rgb: None,
        normal_paint: None,
        metallic_roughness: None,
    }
}

fn world(meshes: Vec<Mesh>) -> Generated {
    Generated {
        meshes,
        camera: Camera {
            eye: Vec3::new(0., 0., 3.),
            target: Vec3::ZERO,
            fov_y_deg: 43.,
        },
        light: Light {
            direction: Vec3::Z,
            color: Vec3::ONE,
            intensity: 1.,
        },
    }
}

fn independent_linear(raw: u8) -> f32 {
    let x = f64::from(raw) / 255.;
    if x <= 0.04045 {
        (x / 12.92) as f32
    } else {
        ((x + 0.055) / 1.055).powf(2.4) as f32
    }
}

#[test]
fn actual_bvh_reorders_primitives_but_texels_follow_vertex_ids_and_mesh() {
    let advertised = image(RGB);
    let encoded = advertised.retained_bytes();
    let one = [32., -32., 35., -35., 38., -38., 41., -41., 44.];
    let two = [-28., 28., -25., 25., -22., 22., -19., 19., -16.];
    let mut generated = world(vec![
        mesh(&[65.], 0, None),
        mesh(&one, 0, Some(advertised.clone())),
        mesh(&[-65.], 0, None),
        mesh(&two, 1, Some(advertised.clone())),
    ]);
    let mapped = Tracer::new(&generated).unwrap();
    let paint = mapped.paint.as_ref().unwrap();
    assert_eq!(paint.images.len(), 1);
    assert_eq!(paint.uv.len(), 54);
    assert_eq!(advertised.retained_bytes() - encoded, 24);
    let mut reorders = 0;
    for (faces, phase, owner, original_first) in [(&one, 0, 1, 1), (&two, 1, 3, 11)] {
        let mut mesh_reorders = 0;
        for (i, &x) in faces.iter().enumerate() {
            let ray = Ray::new(
                Vec3A::from(Vec3::new(x - 0.15, -0.25, 3.) - mapped.anchor),
                -Vec3A::Z,
            );
            let hit = mapped.accel.nearest(&ray).unwrap();
            let tri = mapped.accel.triangle(hit.triangle);
            assert_eq!(tri.material as usize, owner);
            assert!((hit.u - 0.35).abs() < 1e-4 && (hit.v - 0.25).abs() < 1e-4);
            mesh_reorders += usize::from(hit.triangle != original_first + i);
            let actual = paint.surface(tri, &hit).unwrap();
            let expected = Vec3::from_array(RGB[(i + phase) % 6].map(independent_linear))
                * generated.meshes[owner].material.base_color;
            let base = Vec3A::from(expected);
            let m = generated.meshes[owner].material.metallic;
            assert!((actual.diffuse - base * (1. - m)).abs().max_element() < 1e-6);
            assert!(
                (actual.f0 - (Vec3A::splat(0.04) * (1. - m) + base * m))
                    .abs()
                    .max_element()
                    < 1e-6
            );
        }
        assert!(
            mesh_reorders > 0,
            "fixture must actually reorder both painted meshes"
        );
        reorders += mesh_reorders;
    }
    assert!(reorders >= 2);
    for mesh in &mut generated.meshes {
        mesh.paint = None;
    }
    let unpainted = Tracer::new(&generated).unwrap();
    assert!(unpainted.paint.is_none());
    assert_eq!(
        mapped.memory_bytes() - unpainted.memory_bytes(),
        paint.memory_bytes()
    );
}

fn declaration(w: u32, h: u32, n: usize) -> Image {
    // Deliberately no real IDAT. The preflight must reject the aggregate
    // budget before trying to decode any of these independently owned inputs.
    let mut header = vec![0; n];
    header[..16].copy_from_slice(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR");
    header[16..20].copy_from_slice(&w.to_be_bytes());
    header[20..24].copy_from_slice(&h.to_be_bytes());
    header[24] = 8;
    header[25] = 6;
    Image::new(header).unwrap()
}

#[test]
fn unique_image_caps_are_charged_before_any_decoder() {
    use crate::texture::{MAX_BYTES, MAX_IMAGES};
    for (count, w, h, size) in [
        (MAX_IMAGES + 1, 1, 1, 33),
        (5, 8192, 4096, 33),
        (2, 1, 1, MAX_BYTES / 2 + 1),
    ] {
        let images: Vec<_> = (0..count).map(|_| declaration(w, h, size)).collect();
        let world = world(
            images
                .iter()
                .enumerate()
                .map(|(i, image)| mesh(&[2. * i as f32], 0, Some(image.clone())))
                .collect(),
        );
        assert_eq!(Tracer::new(&world).err(), Some(TraceError::TextureBudget));
        for image in &images {
            assert_eq!(image.retained_bytes(), size);
        }
    }
}

#[test]
fn generated_uv_is_validated_and_supported_role_has_one_material_before_frame() {
    let mut generated = world(vec![mesh(&[0.], 0, Some(image(RGB)))]);
    let tracer = Tracer::new(&generated).unwrap();
    let tri = tracer.accel.triangle(0);
    let x = tracer
        .paint
        .as_ref()
        .unwrap()
        .surface(
            tri,
            &Hit {
                t: 3.,
                u: 0.35,
                v: 0.25,
                triangle: 0,
            },
        )
        .unwrap();
    // Independent mixture reference at n·v=.8 for the dark marker. A
    // factor-only or radiance-postmultiply approach gives ~.731324, not .924185.
    let tinted = Frame::new(Vec3A::Z, Vec3A::new(0.6, 0., 0.8), x);
    assert!((tinted.p_spec - 0.924185).abs() < 1e-5);
    generated.meshes[0].uv[0].x = f32::NAN;
    assert_eq!(
        Tracer::new(&generated).err(),
        Some(TraceError::TextureInvalid)
    );
    generated.meshes[0].uv.clear();
    assert_eq!(
        Tracer::new(&generated).err(),
        Some(TraceError::TextureInvalid)
    );
}

#[test]
fn data_role_uses_raw_channels_in_one_pdf_and_lobe_and_can_share_base_storage() {
    let mut palette = RGB;
    palette[0] = [245, 20, 232];
    palette[1] = [21, 202, 37];
    let image = image(palette);
    let encoded = image.retained_bytes();
    let mut data = mesh(&[0., 3.], 0, None);
    let mut dual = mesh(&[6., 9.], 0, Some(image.clone()));
    for m in [&mut data, &mut dual] {
        m.material.roughness = 0.62;
        m.material.metallic = 0.73;
        m.metallic_roughness = Some(image.clone());
    }
    let generated = world(vec![data, dual]);
    let tracer = Tracer::new(&generated).unwrap();
    let plan = tracer.paint.as_ref().unwrap();
    assert_eq!(
        plan.images.len(),
        1,
        "same PNG allocation across both roles"
    );
    assert_eq!(
        plan.uv.len(),
        12,
        "one UV copy per mapped vertex, not per role"
    );
    assert_eq!(image.retained_bytes() - encoded, 24);
    let wo = Vec3A::new(0.6, 0., 0.8);
    let wi = Vec3A::new(-0.59, 0.05, 0.8).normalize();
    for (i, x) in [0., 3., 6., 9.].into_iter().enumerate() {
        let ray = Ray::new(
            Vec3A::from(Vec3::new(x - 0.15, -0.25, 3.) - tracer.anchor),
            -Vec3A::Z,
        );
        let hit = tracer.accel.nearest(&ray).unwrap();
        let actual = plan
            .surface(tracer.accel.triangle(hit.triangle), &hit)
            .unwrap();
        let [r, g, b] = palette[i % 2];
        let mut scalar = generated.meshes[i / 2].material;
        scalar.roughness = (f64::from(scalar.roughness) * f64::from(g) / 255.) as f32;
        scalar.metallic = (f64::from(scalar.metallic) * f64::from(b) / 255.) as f32;
        if i >= 2 {
            scalar.base_color *= Vec3::from_array([r, g, b].map(independent_linear));
        }
        let expect = Surface::from(scalar);
        if i % 2 == 0 {
            assert_eq!(actual.alpha, MIN_ROUGHNESS * MIN_ROUGHNESS);
        } else {
            assert!((actual.alpha - scalar.roughness * scalar.roughness).abs() < 1e-6);
        }
        let got = Frame::new(Vec3A::Z, wo, actual);
        let reference = Frame::new(Vec3A::Z, wo, expect);
        assert!((got.p_spec - reference.p_spec).abs() < 1e-6);
        assert!(
            (got.sample([0.14, 0.28], 0.04) - reference.sample([0.14, 0.28], 0.04))
                .abs()
                .max_element()
                < 1e-5
        );
        let (rgb, pdf) = got.eval(wi, wi.z);
        let (rgb_ref, pdf_ref) = reference.eval(wi, wi.z);
        assert!((rgb - rgb_ref).abs().max_element() < 1e-5 * rgb_ref.max_element().max(1.));
        assert!((pdf - pdf_ref).abs() < 1e-5 * pdf_ref.max(1.));
        let plain = Frame::new(
            Vec3A::Z,
            wo,
            Surface::from(generated.meshes[i / 2].material),
        );
        assert!(
            (pdf - plain.eval(wi, wi.z).1).abs() > 1e-4,
            "constant-factor control"
        );
    }
}

#[test]
fn shared_scene_budget_covers_both_input_roles_before_decode() {
    use crate::texture::MAX_IMAGES;
    let total = MAX_IMAGES + 1;
    let split = total / 2 + 1;
    let images: Vec<_> = (0..total).map(|_| declaration(1, 1, 33)).collect();
    let mut meshes: Vec<_> = (0..split)
        .map(|i| mesh(&[2. * i as f32], 0, Some(images[i].clone())))
        .collect();
    for (tri, image) in meshes.iter_mut().zip(&images[split..]) {
        tri.metallic_roughness = Some(image.clone());
    }
    assert_eq!(
        Tracer::new(&world(meshes)).err(),
        Some(TraceError::TextureBudget)
    );
    assert!(images.iter().all(|image| image.retained_bytes() == 33));
}

#[test]
fn mr_only_does_not_bypass_geometry_uv_validation_or_optical_guard() {
    let mut leaf = mesh(&[0.], 0, None);
    leaf.metallic_roughness = Some(image(RGB));
    let mut generated = world(vec![leaf, mesh(&[3.], 0, None)]);
    assert_eq!(
        Tracer::new_with_water_optics(&generated, 1).err(),
        Some(TraceError::WaterCamera)
    );
    generated.camera.eye.y = 1.;
    assert_eq!(
        Tracer::new_with_water_optics(&generated, 1).err(),
        Some(TraceError::Texture)
    );
    let tracer = Tracer::new(&generated).unwrap();
    let o = TraceOptions {
        denoise: true,
        lens_radius: 0.04,
        ..TraceOptions::default()
    };
    assert_eq!(
        tracer.render_with(&generated.camera, o).err(),
        Some(TraceError::DenoiseProfile)
    );
    generated.meshes[0].uv[0].y = f32::INFINITY;
    assert_eq!(
        Tracer::new(&generated).err(),
        Some(TraceError::TextureInvalid)
    );
}

#[test]
fn a_budget_error_inside_a_mask_leaf_does_not_return_a_sky_or_partial_frame() {
    let mut leaf = mesh(&[0.], 0, Some(image(RGB)));
    let p = leaf.paint.as_mut().unwrap();
    p.alpha_factor = 0.5;
    p.alpha_cutoff = Some(0.5);
    let generated = world(vec![leaf]);
    let tracer = Tracer::new(&generated).unwrap();
    let camera = Camera {
        fov_y_deg: 5.0,
        ..generated.camera
    };
    let o = TraceOptions {
        width: 1,
        height: 1,
        samples: 1,
        ..TraceOptions::default()
    };
    let good = tracer.render_hdr(&camera, o).unwrap();
    assert_eq!(good.traced_samples, 1);
    let visits = good.mask_bvh_visits.unwrap();
    assert!(visits > 1 && visits <= masked::MAX_VISITS);
    // The ray can charge the root bounds, but a leaf primitive attempt
    // cannot turn into a sky miss when no more work credit is left.
    assert_eq!(
        tracer
            .render_frame_with_limit::<1, _>(&camera, &o, 1, |rgb| rgb)
            .err(),
        Some(TraceError::MaskWork),
    );
}

#[test]
fn linear_profile_matches_exact_rational_repeat_taps_at_real_bvh_hits() {
    // 0/255 RGB decode exactly to 0/1, while alpha 0 must never remove
    // this OPAQUE hit. Dyadic UVs give exact f32 testing of all four taps.
    let chart = [
        [0, 0, 0],
        [255, 0, 255],
        [0, 255, 255],
        [255, 255, 0],
        [0, 255, 0],
        [255, 0, 0],
    ];
    let pixels = image(chart);
    let binding = |x, filter| {
        let mut panel = mesh(&[x], 0, Some(pixels.clone()));
        panel.uv = [[-0.625, -0.875], [1.625, -0.625], [-0.375, 0.875]]
            .map(Vec2::from_array)
            .into();
        panel.material = Material {
            base_color: Vec3::new(1., 0.5, 0.25),
            roughness: 0.375,
            metallic: 0.5,
        };
        panel.paint.as_mut().unwrap().filter = filter;
        panel
    };
    let generated = world(vec![
        binding(0.0, texture::BaseColorFilter::Linear),
        binding(2.0, texture::BaseColorFilter::Nearest),
    ]);
    let canonical = Tracer::new(&generated).unwrap();
    let tracer = Tracer::new(&generated).unwrap();
    let paint = tracer.paint.as_ref().unwrap();
    assert_eq!(paint.images.len(), 1, "two filters own one decoded image");
    assert!(!paint.has_masks());

    const N: i32 = 128;
    let raw_color = |x: i32, y: i32, ch| {
        u32::from(chart[(3 * y.rem_euclid(2) + x.rem_euclid(3)) as usize][ch] == 255)
    };
    let exact = |u: i32, v: i32, ch: usize, linear: bool| {
        if !linear {
            return raw_color((3 * u).div_euclid(N), (2 * v).div_euclid(N), ch) as f32;
        }
        let x = 3 * u - N / 2;
        let y = 2 * v - N / 2;
        let xs = [N - x.rem_euclid(N), x.rem_euclid(N)];
        let ys = [N - y.rem_euclid(N), y.rem_euclid(N)];
        let x0 = x.div_euclid(N);
        let y0 = y.div_euclid(N);
        let mut value = 0;
        for (dy, wy) in ys.into_iter().enumerate() {
            for (dx, wx) in xs.into_iter().enumerate() {
                value += wx * wy * raw_color(x0 + dx as i32, y0 + dy as i32, ch) as i32;
            }
        }
        value as f32 / (N * N) as f32
    };
    let probes = [
        (1, 2),
        (4, 5),
        (6, 4),
        (9, 2),
        (2, 10),
        (4, 9),
        (3, 12),
        (12, 1),
        (3, 3),
        (7, 6),
        (10, 4),
        (1, 12),
    ];
    let mut surface_differences = 0;
    for (bu, bv) in probes {
        let u = -5 * 16 + 18 * bu + 2 * bv;
        let v = -7 * 16 + 2 * bu + 14 * bv;
        let results = [0, 1].map(|owner| {
            let x = 2. * owner as f32 - 0.5 + bu as f32 / 16.;
            let y = -0.5 + bv as f32 / 16.;
            let ray = Ray::new(Vec3A::from(Vec3::new(x, y, 3.0) - tracer.anchor), -Vec3A::Z);
            let hit = tracer.accel.nearest(&ray).unwrap();
            let tri = tracer.accel.triangle(hit.triangle);
            assert_eq!(tri.material as usize, owner);
            assert_eq!((hit.u, hit.v), (bu as f32 / 16., bv as f32 / 16.));
            let actual = paint.surface(tri, &hit).unwrap();
            let base = Vec3A::from_array([0, 1, 2].map(|ch| exact(u, v, ch, owner == 0)))
                * Vec3A::new(1., 0.5, 0.25);
            assert_eq!(
                actual.diffuse.to_array().map(f32::to_bits),
                (base * 0.5).to_array().map(f32::to_bits)
            );
            assert!(
                (actual.f0 - (Vec3A::splat(0.02) + base * 0.5))
                    .abs()
                    .max_element()
                    < 1e-7
            );
            if owner == 0 {
                assert!(paint.cell_at(tri, &hit).is_none());
            }
            actual.diffuse
        });
        surface_differences += usize::from(results[0] != results[1]);
    }
    assert!(surface_differences >= 8);
    let denoise = TraceOptions {
        width: 61,
        height: 43,
        samples: 1,
        denoise: true,
        ..TraceOptions::default()
    };
    assert_eq!(
        tracer
            .render_hdr(&generated.camera, denoise)
            .unwrap()
            .pixels,
        canonical
            .render_hdr(&generated.camera, denoise)
            .unwrap()
            .pixels
    );
}

#[test]
fn linear_uses_joint_transport_but_binary_alpha_remains_nearest() {
    let shared = image(RGB);
    let mut g = world(vec![
        mesh(&[0.], 0, Some(shared.clone())),
        mesh(&[2.], 1, Some(shared.clone())),
    ]);
    let try_it = |world: &Generated| Tracer::new(world).err();
    assert_eq!(try_it(&g), None);
    g.meshes[0].paint.as_mut().unwrap().filter = texture::BaseColorFilter::Linear;
    assert_eq!(try_it(&g), None);
    g.meshes[1].paint.as_mut().unwrap().alpha_cutoff = Some(0.0);
    assert_eq!(try_it(&g), None);
    g.meshes[0].paint.as_mut().unwrap().alpha_cutoff = Some(0.0);
    assert_eq!(try_it(&g), Some(TraceError::LinearBaseColor));
    g.meshes[0].paint.as_mut().unwrap().alpha_cutoff = None;
    g.meshes[1].paint.as_mut().unwrap().alpha_cutoff = None;
    g.meshes[1].metallic_roughness = Some(shared);
    assert_eq!(try_it(&g), None);
    g.meshes[1].metallic_roughness = None;
    g.meshes[1].double_sided = true;
    assert_eq!(try_it(&g), Some(TraceError::DoubleSided));
}
