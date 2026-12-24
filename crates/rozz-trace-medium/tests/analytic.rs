use glam::Vec3A;
use rozz_trace_medium::{Bounds, Fog, Interior, Medium, Span, Subsurface};

fn close(actual: f32, exact: f64) {
    assert!(
        (f64::from(actual) - exact).abs() <= 2e-6,
        "{actual} != {exact}"
    );
}

#[test]
fn finite_fog_clips_before_geometry_and_ignores_outside_parallel_rays() {
    let fog = Fog {
        bounds: Bounds {
            min: Vec3A::ZERO,
            max: Vec3A::splat(2.),
        },
        medium: Medium {
            extinction: 0.75,
            albedo: Vec3A::ONE,
        },
    };
    let p = Vec3A::new(-1., 1., 1.);
    assert!(fog.segment(p, Vec3A::X, 1.).is_none());
    assert!(fog
        .segment(Vec3A::new(-1., 2.1, 1.), Vec3A::X, 10.)
        .is_none());
    assert_eq!(fog.transmittance(p, -Vec3A::X, 10.), 1.);
    let segment = fog.segment(p, Vec3A::X, 2.5).unwrap();
    assert_eq!((segment.start, segment.end), (1., 2.5));
    close(fog.transmittance(p, Vec3A::X, 2.5), (-0.75_f64 * 1.5).exp());
    close(
        fog.transmittance(p, Vec3A::X, f32::INFINITY),
        (-0.75_f64 * 2.).exp(),
    );
    let inside = fog.segment(Vec3A::ONE, Vec3A::X, 10.).unwrap();
    assert_eq!((inside.start, inside.end), (0., 1.));
}

#[test]
fn truncated_free_flight_is_normalized_and_robust_at_small_depth() {
    let span = Span::new(1.0, 3.0).unwrap();
    let first = span.sample(0.75, 0.0);
    let q = span.sample(0.75, 0.625);
    let t = (-1.5_f64).exp();
    assert_eq!(first.distance, span.start);
    close(q.transmittance, t);
    close(q.mass, 1.0 - t);
    close(q.distance, 1.0 - (1.0 - 0.625 * (1.0 - t)).ln() / 0.75);
    assert!(q.distance > first.distance && q.distance < span.end);
    assert!((q.mass + q.transmittance - 1.).abs() <= f32::EPSILON);
    let nearly_clear = Span::new(0.0, 1e-5).unwrap().sample(0.001, 0.5);
    assert!(nearly_clear.mass > 0.0 && nearly_clear.distance > 0.0);
    close(nearly_clear.distance, 5e-6);
    assert!(Span::new(1., 1.).is_none());
    assert!(Span::new(1., f32::INFINITY).is_none());
}

#[test]
fn closed_sphere_and_box_have_thickness_not_wrapped_surface_lighting() {
    let medium = Medium {
        extinction: 2.,
        albedo: Vec3A::new(0.8, 0.35, 0.1),
    };
    let sss = Subsurface {
        interior: Interior::Sphere {
            center: Vec3A::ZERO,
            radius: 1.,
        },
        medium,
        strength: 0.5,
    };
    close(sss.exit_distance(Vec3A::NEG_X, Vec3A::X).unwrap(), 2.);
    close(sss.exit_distance(Vec3A::ZERO, Vec3A::X).unwrap(), 1.);
    close(
        sss.exit_distance(Vec3A::new(0., 0.8, 0.), Vec3A::X)
            .unwrap(),
        0.6,
    );
    assert!(sss.exit_distance(Vec3A::X, Vec3A::X).is_none());
    assert!(sss
        .exit_distance(Vec3A::new(-1.1, 0., 0.), Vec3A::X)
        .is_none());
    let sss = Subsurface {
        interior: Interior::Box(Bounds {
            min: Vec3A::splat(-0.2),
            max: Vec3A::splat(0.2),
        }),
        ..sss
    };
    let thin = sss
        .exit_distance(Vec3A::new(-0.2, 0., 0.), Vec3A::X)
        .unwrap();
    close(thin, 0.4);
    assert!(medium.transmittance(thin) > medium.transmittance(2.));
}
