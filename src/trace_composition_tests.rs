use super::{
    bvh::{CandidateFilter, Ray},
    masked,
    paint::MaskTraversal,
    TraceOptions, Tracer,
};
use crate::{
    scene::{Camera, Generated, Light, Material, Mesh, Vertex},
    tangent_normal::Scale,
    texture::{BaseColorFilter, Image, NormalPaint, Paint},
};
use glam::{Vec2, Vec3, Vec3A, Vec4};

fn image(width: u32, stride: u32, bytes: &[u8]) -> Image {
    let mut png = Vec::new();
    let mut enc = png::Encoder::new(&mut png, width, bytes.len() as u32 / (width * stride));
    enc.set_color(if stride == 3 {
        png::ColorType::Rgb
    } else {
        png::ColorType::Rgba
    });
    let mut writer = enc.write_header().unwrap();
    writer.write_image_data(bytes).unwrap();
    writer.finish().unwrap();
    Image::new(png).unwrap()
}

fn panel(x: [f32; 2], y: [f32; 2], z: f32, material: Material) -> Mesh {
    Mesh {
        vertices: [(x[0], y[0]), (x[1], y[0]), (x[1], y[1]), (x[0], y[1])]
            .map(|(x, y)| Vertex {
                position: Vec3::new(x, y, z),
                normal: Vec3::Z,
            })
            .to_vec(),
        indices: vec![0, 1, 2, 0, 2, 3],
        uv: vec![Vec2::Y, Vec2::ONE, Vec2::X, Vec2::ZERO],
        material,
        paint: None,
        normal_paint: None,
        metallic_roughness: None,
        double_sided: false,
        vertex_rgb: None,
    }
}

fn world() -> Generated {
    let mut front = panel(
        [-1.0, 1.0],
        [-0.8, 0.8],
        0.5,
        Material {
            base_color: Vec3::new(0.78, 0.8, 0.82),
            roughness: 0.72,
            metallic: 0.6,
        },
    );
    front.paint = Some(Paint {
        image: image(2, 4, &[55, 100, 170, 0, 235, 140, 93, 255]),
        filter: BaseColorFilter::Nearest,
        alpha_factor: 1.0,
        alpha_cutoff: Some(0.5),
    });
    front.metallic_roughness = Some(image(3, 3, &[1, 76, 15, 2, 173, 140, 3, 226, 250]));
    front.normal_paint = Some(Box::new(NormalPaint {
        image: image(2, 3, &[115, 161, 246, 194, 163, 232]),
        scale: Scale::new(0.8).unwrap(),
        tangents: vec![Vec4::new(1.0, 0.0, 0.0, -1.0); 4].into(),
    }));
    Generated {
        meshes: vec![
            panel(
                [-2.2, 2.2],
                [-1.4, 1.4],
                0.0,
                Material {
                    base_color: Vec3::new(0.18, 0.59, 0.32),
                    roughness: 0.71,
                    metallic: 0.0,
                },
            ),
            front,
        ],
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, 4.0),
            target: Vec3::ZERO,
            fov_y_deg: 40.0,
        },
        light: Light {
            direction: Vec3::new(0.45, 0.30, 1.0),
            color: Vec3::ONE,
            intensity: 2.1,
        },
    }
}

#[test]
fn same_triangle_nearest_color_mr_normal_and_real_cutout() {
    let scene = world();
    let tracer = Tracer::new(&scene).unwrap();
    let paint = tracer.paint.as_ref().unwrap();
    let budget = masked::WorkBudget::new(masked::MAX_VISITS);
    let mut filter = MaskTraversal {
        paint,
        loan: budget.loan(),
    };
    for (x, expected) in [(-0.48, 0), (0.59, 1)] {
        let ray = Ray::new(
            Vec3A::from(Vec3::new(x, 0.11, 4.0) - tracer.anchor),
            -Vec3A::Z,
        );
        let hit = tracer
            .accel
            .walk::<false, _>(&ray, &mut filter)
            .unwrap()
            .unwrap();
        let tri = tracer.accel.triangle(hit.triangle);
        assert_eq!(tri.material, expected);
        assert!(filter.keeps(tri, &hit));
        if expected == 1 {
            let s = paint.surface(tri, &hit).unwrap();
            let expected_alpha = (0.72_f32 * (226.0 / 255.0)).powi(2);
            assert!((s.alpha - expected_alpha).abs() < 2e-6);
            let (g, n) = tracer.normals_at(tri, &hit, -ray.d);
            let mapped = tracer
                .authored_normals
                .as_ref()
                .unwrap()
                .at_hit(tri, &hit, -ray.d, g, n);
            assert!(mapped.dot(n) < 0.99);
        }
    }
    drop(filter);
    assert!(budget.visits() > 0);
}

#[test]
fn normal_strength_zero_preserves_composite_raw_and_denoise_is_active_interior_only() {
    let scene = world();
    let options = TraceOptions {
        width: 73,
        height: 47,
        samples: 12,
        seed: 412,
        ..TraceOptions::default()
    };
    let render = |s: &Generated, denoise| {
        Tracer::new(s)
            .unwrap()
            .render_hdr(&s.camera, TraceOptions { denoise, ..options })
            .unwrap()
    };
    let raw = render(&scene, false);
    let filtered = render(&scene, true);
    assert_eq!(filtered.traced_samples, raw.traced_samples);
    assert!(raw.mask_bvh_visits.unwrap() > 0);
    assert!(filtered.mask_bvh_visits.unwrap() > raw.mask_bvh_visits.unwrap());
    let changes = raw
        .pixels
        .iter()
        .zip(&filtered.pixels)
        .filter(|(a, b)| a != b)
        .count();
    assert!(changes > 10, "only {changes} certified pixels changed");
    let mut without = world();
    let mut zero = world();
    without.meshes[1].normal_paint = None;
    zero.meshes[1].normal_paint.as_mut().unwrap().scale = Scale::new(0.).unwrap();
    assert_eq!(render(&zero, false).pixels, render(&without, false).pixels);
    assert_ne!(raw.pixels, render(&without, false).pixels);
    without.meshes[1].metallic_roughness = None;
    assert_ne!(render(&zero, false).pixels, render(&without, false).pixels);
}

#[test]
fn shared_image_linear_color_and_nearest_data_have_independent_lookups() {
    let mut scene = world();
    let front = &mut scene.meshes[1];
    let paint = front.paint.as_mut().unwrap();
    paint.alpha_cutoff = None;
    paint.filter = BaseColorFilter::Linear;
    front.metallic_roughness = Some(paint.image.clone());
    let tracer = Tracer::new(&scene).unwrap();
    let frame = tracer
        .render_hdr(
            &scene.camera,
            TraceOptions {
                width: 23,
                height: 15,
                samples: 2,
                ..TraceOptions::default()
            },
        )
        .unwrap();
    assert!(frame.pixels.iter().all(|v| v.is_finite()));
    assert!(frame.pixels.windows(2).any(|p| p[0] != p[1]));
}
