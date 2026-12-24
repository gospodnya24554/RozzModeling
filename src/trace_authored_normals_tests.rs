use super::{check_settings, NormalMap};
use crate::{
    scene::{Camera, Generated, Light, Material, Mesh, Vertex},
    tangent_normal::Scale,
    texture::{Image, NormalPaint},
    trace::{bvh::Ray, offset_surface, TraceError, TraceOptions, Tracer},
};
use glam::{Vec2, Vec3, Vec3A, Vec4};
use std::io::Cursor;

fn map(rgb: &[[u8; 3]], width: u32) -> Image {
    let mut bytes = Vec::new();
    let mut e = png::Encoder::new(Cursor::new(&mut bytes), width, rgb.len() as u32 / width);
    e.set_color(png::ColorType::Rgb);
    let mut writer = e.write_header().unwrap();
    writer.write_image_data(rgb.as_flattened()).unwrap();
    writer.finish().unwrap();
    Image::new(bytes).unwrap()
}

fn plane(z: f32, radii: [f32; 2]) -> Mesh {
    let [x, y] = radii;
    Mesh {
        vertices: [(-x, -y), (x, -y), (x, y), (-x, y)]
            .map(|(x, y)| Vertex {
                position: Vec3::new(x, y, z),
                normal: Vec3::Z,
            })
            .to_vec(),
        indices: vec![0, 1, 2, 0, 2, 3],
        material: Material {
            base_color: Vec3::new(0.52, 0.62, 0.43),
            roughness: 0.78,
            metallic: 0.0,
        },
        uv: vec![],
        normal_paint: None,
        paint: None,
        metallic_roughness: None,
        double_sided: false,
        vertex_rgb: None,
    }
}

fn base(scale: f32) -> Generated {
    let mut mesh = plane(0.0, [1.0, 1.0]);
    mesh.uv = [[-0.8, 1.1], [1.2, 1.1], [1.2, -0.3], [-0.8, -0.3]]
        .map(Vec2::from_array)
        .to_vec();
    mesh.normal_paint = Some(Box::new(NormalPaint {
        image: map(&[[183, 166, 242], [81, 137, 245]], 2),
        scale: Scale::new(scale).unwrap(),
        tangents: vec![Vec4::new(1.0, 0.0, 0.0, 1.0); 4].into(),
    }));
    Generated {
        meshes: vec![mesh, plane(0.8, [0.07, 0.15])],
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, 3.0),
            target: Vec3::ZERO,
            fov_y_deg: 40.0,
        },
        light: Light {
            direction: Vec3::new(0.6, 0.4, 1.0),
            color: Vec3::ONE,
            intensity: 1.6,
        },
    }
}

fn words(v: Vec3A) -> [u32; 3] {
    v.to_array().map(f32::to_bits)
}

fn field(n: Vec3A, want: Vec3A) {
    assert!((n - want).length() < 3e-6, "got {n:?}, want {want:?}");
}

#[test]
fn authored_normal_ray_deferred_shading_never_changes_bvh_hits_depth_or_shadow_origin() {
    let actual = base(1.0);
    let zeros = base(0.0);
    let mut plain = actual.clone();
    plain.meshes[0].normal_paint = None;
    let a = Tracer::new(&actual).unwrap();
    let z = Tracer::new(&zeros).unwrap();
    let p = Tracer::new(&plain).unwrap();
    let mut shadows = [0; 2];
    let mut count_by_material = [0; 2];
    for i in -12..=12 {
        for j in -9..=9 {
            for sign in [1.0, -1.0] {
                let origin = Vec3::new(i as f32 * 0.081, j as f32 * 0.11, 3.0 * sign);
                let world_to = Vec3A::from(origin - a.anchor);
                let ray = Ray::new(world_to, Vec3A::Z * -sign);
                let observed = |tracer: &Tracer| {
                    let h = tracer.accel.nearest(&ray).unwrap();
                    let t = tracer.accel.triangle(h.triangle);
                    let (geometry, base) = tracer.normals_at(t, &h, -ray.d);
                    let o = offset_surface(ray.o + ray.d * h.t, geometry);
                    let blocking = tracer
                        .accel
                        .blocked(&Ray::new(o, Vec3A::new(0.08, 0.0, 1.).normalize()));
                    (
                        h.triangle,
                        [h.t.to_bits(), h.u.to_bits(), h.v.to_bits()],
                        t.material,
                        words(geometry),
                        words(base),
                        words(o),
                        blocking,
                    )
                };
                let original = observed(&p);
                assert_eq!(observed(&a), original);
                assert_eq!(observed(&z), original);
                count_by_material[original.2 as usize] += 1;
                shadows[usize::from(original.6)] += 1;
            }
        }
    }
    assert!(shadows.into_iter().all(|n| n >= 3), "{shadows:?}");
    assert!(
        count_by_material.into_iter().all(|n| n >= 3),
        "{count_by_material:?}"
    );
}

#[test]
fn authored_normal_barycentric_repeat_uses_raw_rgb_and_handedness_at_the_real_hit() {
    let mes = base(0.75);
    let anchor = mes.meshes[0].vertices[0].position;
    for sign in [-1.0, 1.0] {
        let mut world = mes.clone();
        world.meshes[0].normal_paint.as_mut().unwrap().tangents =
            vec![Vec4::new(1.0, 0.0, 0.0, sign); 4].into();
        let tracer = Tracer::new(&world).unwrap();
        let direct = NormalMap::prepare(&world, anchor).unwrap();
        for (x, y, rgb) in [
            (-0.74, 0.36, [183u8, 166, 242]),
            (-0.44, 0.36, [81, 137, 245]),
            (0.18, 0.30, [183, 166, 242]),
            (0.51, 0.30, [81, 137, 245]),
        ] {
            let ray = Ray::new(Vec3A::new(x + 1.0, y + 1.0, 2.0), -Vec3A::Z);
            let hit = tracer.accel.nearest(&ray).unwrap();
            let tri = tracer.accel.triangle(hit.triangle);
            let (g, b) = tracer.normals_at(tri, &hit, -ray.d);
            let [r, v, b8] = rgb.map(|p| f32::from(p) / 127.5 - 1.0);
            let want = Vec3A::new(0.75 * r, 0.75 * sign * v, b8).normalize();
            field(direct.at_hit(tri, &hit, -ray.d, g, b), want);
        }
    }
}

#[test]
fn authored_normal_horizon_fallback_and_invalid_frame_are_different() {
    let world = base(1.0);
    let t = Tracer::new(&world).unwrap();
    let map = t.authored_normals.as_ref().unwrap();
    let r = Ray::new(Vec3A::new(0.26, 1.36, 2.0), -Vec3A::Z);
    let h = t.accel.nearest(&r).unwrap();
    let tri = t.accel.triangle(h.triangle);
    let (g, n) = t.normals_at(tri, &h, -r.d);
    assert_ne!(words(map.at_hit(tri, &h, -r.d, g, n)), words(n));
    let grazing = Vec3A::new(-1.0, 0.0, 0.001).normalize();
    assert_eq!(words(map.at_hit(tri, &h, grazing, g, n)), words(n));
    assert_eq!(words(map.at_hit(tri, &h, -Vec3A::Z, -g, -n)), words(-n));

    let mut invalid = world.clone();
    for v in &mut invalid.meshes[0].vertices {
        v.normal = -Vec3::Z;
    }
    assert_eq!(
        Tracer::new(&invalid).err(),
        Some(TraceError::AuthoredNormalFrame)
    );
    let mut invalid = world.clone();
    invalid.meshes[0].uv[0] = Vec2::new(129.0, 0.0);
    assert_eq!(
        Tracer::new(&invalid).err(),
        Some(TraceError::AuthoredNormalFrame)
    );
    let mut invalid = world.clone();
    invalid.meshes[0].normal_paint.as_mut().unwrap().image = map_image_behind();
    assert_eq!(
        Tracer::new(&invalid).err(),
        Some(TraceError::AuthoredNormalFrame)
    );
    let direct = Tracer::new(&world).unwrap();
    let options = TraceOptions {
        width: 21,
        height: 15,
        samples: 3,
        ..TraceOptions::default()
    };
    assert_eq!(
        direct.render_hdr(&world.camera, options).unwrap().pixels,
        t.render_hdr(&world.camera, options).unwrap().pixels
    );
}

fn map_image_behind() -> Image {
    map(&[[128, 128, 127]], 1)
}

#[test]
fn authored_normal_capacity_guards_are_independent_of_compatible_render_settings() {
    let bound = TraceOptions {
        width: 512,
        height: 256,
        samples: 128,
        ..TraceOptions::default()
    };
    assert_eq!(check_settings(&bound), Ok(()));
    assert_eq!(
        check_settings(&TraceOptions {
            width: 513,
            ..bound
        }),
        Err(TraceError::AuthoredNormalLimit)
    );
    assert_eq!(
        check_settings(&TraceOptions {
            samples: 129,
            ..bound
        }),
        Err(TraceError::AuthoredNormalLimit)
    );
    assert_eq!(
        check_settings(&TraceOptions {
            denoise: true,
            ..bound
        }),
        Ok(())
    );
    assert_eq!(
        check_settings(&TraceOptions {
            focus_distance: Some(2.0),
            ..bound
        }),
        Ok(())
    );
    let mut exceeds_mesh_cap = base(1.0);
    exceeds_mesh_cap
        .meshes
        .extend((0..31).map(|_| plane(0.8, [0.07, 0.15])));
    assert_eq!(
        Tracer::new(&exceeds_mesh_cap).err(),
        Some(TraceError::AuthoredNormalLimit)
    );
}

#[test]
fn zero_strength_does_not_change_which_denoise_guide_is_used() {
    let zero = base(0.0);
    let mut plain = zero.clone();
    plain.meshes[0].normal_paint = None;
    let o = TraceOptions {
        width: 39,
        height: 29,
        samples: 8,
        seed: 891,
        denoise: true,
        ..TraceOptions::default()
    };
    let image = |world: &Generated| {
        Tracer::new(world)
            .unwrap()
            .render_hdr(&world.camera, o)
            .unwrap()
            .pixels
    };
    assert_eq!(image(&zero), image(&plain));
}

#[test]
fn retained_frame_report_excludes_the_same_png_and_tangents_counted_on_generated() {
    let source = base(1.);
    let traced = Tracer::new(&source).unwrap();
    let map = traced.authored_normals.as_ref().unwrap();
    let layer = map.layers[0].as_ref().unwrap();
    let retained = source.meshes[0].normal_paint.as_ref().unwrap();
    assert!(layer.paint.image.same_storage(&retained.image));
    assert!(std::sync::Arc::ptr_eq(
        &layer.paint.tangents,
        &retained.tangents
    ));
    assert_eq!(
        map.memory_bytes(),
        map.layers.capacity() * std::mem::size_of::<Option<super::Layer>>()
            + layer.frames.capacity() * std::mem::size_of::<super::VertexFrame>()
    );
    let mut plain_source = source.clone();
    plain_source.meshes[0].normal_paint = None;
    let plain = Tracer::new(&plain_source).unwrap();
    assert_eq!(
        traced.memory_bytes() - plain.memory_bytes(),
        map.memory_bytes() + traced.paint.as_ref().unwrap().memory_bytes()
    );
}
