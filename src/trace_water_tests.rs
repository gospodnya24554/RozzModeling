use super::*;

fn close(x: f32, y: f32, tolerance: f32) {
    assert!((x - y).abs() <= tolerance, "{x} != {y} ± {tolerance}");
}

#[test]
fn parallel_interface_reverses_direction_and_preserves_radiance_throughput() {
    let d = Vec3A::new(1.0, -1.0, 0.0).normalize();
    let enter = Interface::new(d, Vec3A::Y, false).unwrap().scatter(1.0);
    assert!(enter.in_water);
    close(enter.direction.x, 0.5304627, 2e-6); // sin(32.036723°)
    assert!(enter.direction.y < 0.0);
    close(enter.weight, 0.56278135, 2e-6);
    let leave = Interface::new(-enter.direction, Vec3A::Y, true)
        .unwrap()
        .scatter(1.0);
    assert!(!leave.in_water);
    assert!((leave.direction + d).length() < 3e-6);
    close(enter.weight * leave.weight, 1.0, 2e-6);
    assert!(Interface::new(d, Vec3A::Y, true).is_none()); // wrong side of this open sheet
    assert!(Interface::new(-d, Vec3A::Y, false).is_none());
}

#[test]
fn internal_critical_angle_and_ray_origin_never_cross_for_total_reflection() {
    let make = |degrees: f32| {
        let a = degrees.to_radians();
        Interface::new(Vec3A::new(a.sin(), a.cos(), 0.0), Vec3A::Y, true).unwrap()
    };
    let exiting = make(40.0);
    let exit = exiting.scatter(0.99);
    assert!(!exit.in_water);
    assert!(exit.direction.y > 0.0);
    assert!(exiting.origin(Vec3A::ZERO, 0.001, exit).y > 0.0);
    for degrees in [48.61, 55.0, 89.9] {
        let interface = make(degrees);
        let tir = interface.scatter(0.99999);
        assert!(tir.in_water && tir.direction.y < 0.0 && tir.weight == 1.0);
        assert!(interface.origin(Vec3A::ZERO, 0.001, tir).y < 0.0);
        close(tir.direction.length(), 1.0, 2e-6);
    }
    let incoming = Interface::new(Vec3A::NEG_Y, Vec3A::Y, false).unwrap();
    assert!(incoming.origin(Vec3A::ZERO, 0.001, incoming.scatter(0.0)).y > 0.0);
    assert!(
        incoming
            .origin(Vec3A::ZERO, 0.001, incoming.scatter(0.99))
            .y
            < 0.0
    );
}

#[test]
fn sampled_power_matches_fresnel_flux_in_both_media() {
    // Independent unpolarized Fresnel checkpoints, from double-precision
    // trigonometric calculations in the exact modeled n=1.333 profile.
    for (degrees, in_water, want_f, inverse_eta_square) in [
        (0.0f32, false, 0.02037319, 1.776889),
        (45., false, 0.027898365, 1.776889),
        (75., false, 0.21237758, 1.776889),
        (0., true, 0.02037319, 0.56278135),
        (40., true, 0.05558159, 0.56278135),
        (55., true, 1.0, 0.56278135),
    ] {
        let a = degrees.to_radians();
        let d = Vec3A::new(a.sin(), if in_water { a.cos() } else { -a.cos() }, 0.);
        let interface = Interface::new(d, Vec3A::Y, in_water).unwrap();
        let mut reflection = 0;
        let mut flux = 0.0f64;
        let points = 16_384;
        for i in 0..points {
            let e = interface.scatter((i as f32 + 0.5) / points as f32);
            let reflected = e.in_water == in_water;
            reflection += i32::from(reflected);
            flux += f64::from(e.weight * if reflected { 1.0 } else { inverse_eta_square });
        }
        close(reflection as f32 / points as f32, want_f, 0.000065);
        close((flux / f64::from(points)) as f32, 1.0, 3e-6);
    }
}
