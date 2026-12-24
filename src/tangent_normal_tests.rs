use super::*;
use glam::{DVec3, Quat};

fn close(actual: Vec3, expected: Vec3) {
    assert!(
        actual.abs_diff_eq(expected, 2e-6),
        "found {actual:?}, expected {expected:?}"
    );
}

fn card(w: f32) -> Frame {
    Frame::authored(Vec3::Z, Vec3::X.extend(w)).unwrap()
}
fn rotate(degrees: f32, w: f32) -> Frame {
    let q = Quat::from_rotation_y(degrees.to_radians());
    Frame::authored(q * Vec3::Z, (q * Vec3::X).extend(w)).unwrap()
}

#[test]
fn authored_data_retains_unit_vectors_and_exact_handedness() {
    let f = Frame::authored(Vec3::Y, Vec3::X.extend(-1.0)).unwrap();
    assert_eq!(f.normal(), Vec3::Y);
    assert_eq!(f.tangent(), Vec3::X.extend(-1.0));
}

#[test]
fn source_rejects_invalid_vectors_before_projection() {
    for bad in [
        Vec3::ZERO,
        Vec3::X * 2.0,
        Vec3::splat(f32::INFINITY),
        Vec3::NAN,
    ] {
        assert_eq!(
            Frame::authored(Vec3::Z, bad.extend(1.0)).unwrap_err(),
            Error::InvalidTangent
        );
        assert_eq!(
            Frame::authored(bad, Vec3::X.extend(1.0)).unwrap_err(),
            Error::InvalidNormal
        );
    }
}

#[test]
fn gltf_basis_rejects_non_orthogonal_directions_and_non_sign_w() {
    let slanted = Vec3::new(1.0, 0.0, 0.02).normalize();
    assert_eq!(
        Frame::authored(Vec3::Z, slanted.extend(1.0)).unwrap_err(),
        Error::NonOrthogonal
    );
    for w in [-0.999, 0.0, 2.0, f32::NAN] {
        assert_eq!(
            Frame::authored(Vec3::Z, Vec3::X.extend(w)).unwrap_err(),
            Error::InvalidHandedness
        );
    }
}

#[test]
fn identity_transform_does_not_change_authored_bits() {
    let f = rotate(17.0, -1.0);
    assert_eq!(
        Transform::from_linear(DMat3::IDENTITY)
            .unwrap()
            .apply(f)
            .unwrap(),
        f
    );
    for s in [1e-240, 1e240] {
        let uniform = Transform::from_linear(DMat3::from_diagonal(DVec3::splat(s))).unwrap();
        assert_eq!(uniform.apply(f).unwrap(), f);
    }
}

#[test]
fn reflection_transforms_tangent_as_vector_normal_as_covector_and_flips_w_once() {
    let a = std::f32::consts::FRAC_1_SQRT_2;
    let input = Frame::authored(Vec3::new(a, 0., a), Vec4::new(a, 0., -a, 1.)).unwrap();
    let tr = Transform::from_linear(DMat3::from_diagonal(DVec3::new(-2., 0.75, 1.5))).unwrap();
    let f = tr.apply(input).unwrap();
    close(f.normal(), Vec3::new(-0.6, 0., 0.8));
    close(f.tangent().truncate(), Vec3::new(-0.8, 0., -0.6));
    assert_eq!(f.tangent().w, -1.);
    let result = Triangle::prepare([f; 3])
        .unwrap()
        .shade(
            f.normal(),
            f.tangent().truncate(),
            [128, 255, 224],
            Scale::new(1.).unwrap(),
        )
        .unwrap();
    // Source B=+Y and the reflected world transform still maps it to +Y.
    assert!(result.y > 0.795);
}

#[test]
fn positive_nonuniform_transform_keeps_handedness_and_tracks_rotated_basis() {
    let input = rotate(45., -1.);
    let transform =
        Transform::from_linear(DMat3::from_diagonal(DVec3::new(2., 0.75, 1.5))).unwrap();
    let f = transform.apply(input).unwrap();
    close(f.normal(), Vec3::new(0.6, 0., 0.8));
    close(f.tangent().truncate(), Vec3::new(0.8, 0., -0.6));
    assert_eq!(f.tangent().w, -1.);
}

#[test]
fn singular_ill_conditioned_and_nonfinite_transforms_refuse() {
    for d in [
        DVec3::new(1., 0., 1.),
        DVec3::new(1., 1e-15, 1.),
        DVec3::new(1., f64::INFINITY, 1.),
    ] {
        assert_eq!(
            Transform::from_linear(DMat3::from_diagonal(d)).unwrap_err(),
            Error::InvalidTransform
        );
    }
}

#[test]
fn mixed_signs_and_incoherent_triangle_axes_refuse() {
    assert_eq!(
        Triangle::prepare([card(1.), card(-1.), card(1.)]).unwrap_err(),
        Error::MixedHandedness
    );
    assert_eq!(
        Triangle::prepare([card(1.), rotate(35., 1.), card(1.)]).unwrap_err(),
        Error::IncoherentFrame
    );
    assert!(Triangle::prepare([card(1.), rotate(29., 1.), rotate(-29., 1.)]).is_ok());
}

#[test]
fn linear_png_marker_is_not_srgb_and_handedness_only_flips_y() {
    let expected = Vec3::new(0.003128, 0.797359, 0.603497);
    let marker = [128, 255, 224];
    let scale = Scale::new(1.).unwrap();
    let pos = Triangle::prepare([card(1.); 3])
        .unwrap()
        .shade(Vec3::Z, Vec3::X, marker, scale)
        .unwrap();
    let neg = Triangle::prepare([card(-1.); 3])
        .unwrap()
        .shade(Vec3::Z, Vec3::X, marker, scale)
        .unwrap();
    assert!(pos.abs_diff_eq(expected, 3e-5), "{pos:?}");
    close(neg, Vec3::new(pos.x, -pos.y, pos.z));
    // Independent oracle's erroneous sRGB decode tilts the vector along -X.
    assert!(pos.x > 0.0 && pos.x < 0.01);
    assert!((pos.length() - 1.).abs() < 2e-6);
}

#[test]
fn scale_zero_matches_base_normal_and_xy_scaling_precedes_normalization() {
    let triangle = Triangle::prepare([card(1.); 3]).unwrap();
    let marker = [255, 128, 224];
    let flat = triangle
        .shade(Vec3::Z * 2., Vec3::X * 3., marker, Scale::new(0.).unwrap())
        .unwrap();
    assert_eq!(flat, Vec3::Z);
    let s1 = triangle
        .shade(Vec3::Z, Vec3::X, marker, Scale::new(1.).unwrap())
        .unwrap();
    let s2 = triangle
        .shade(Vec3::Z, Vec3::X, marker, Scale::new(2.).unwrap())
        .unwrap();
    assert!(s2.x > s1.x && s2.z < s1.z);
    assert!((s2.length() - 1.).abs() < 2e-6);
}

#[test]
fn all_outputs_fail_closed_on_bad_scale_texel_or_frame() {
    for x in [-0.001, 2.01, f32::NAN, f32::INFINITY] {
        assert_eq!(Scale::new(x).unwrap_err(), Error::InvalidScale);
    }
    let p = Triangle::prepare([card(1.); 3]).unwrap();
    let scale = Scale::new(1.).unwrap();
    assert_eq!(
        p.shade(Vec3::Z, Vec3::X, [255, 128, 127], scale)
            .unwrap_err(),
        Error::UnsupportedTexel
    );
    assert_eq!(
        p.shade(Vec3::ZERO, Vec3::X, [255, 128, 224], scale)
            .unwrap_err(),
        Error::DegenerateFrame
    );
    assert_eq!(
        p.shade(Vec3::Z, Vec3::Z, [255, 128, 224], scale)
            .unwrap_err(),
        Error::DegenerateFrame
    );
}

#[test]
fn positive_reciprocal_depth_weights_and_orthogonal_projection_preserve_expected_frame() {
    let [a, b, c] = [card(1.), rotate(19., 1.), rotate(-22., 1.)];
    let tri = Triangle::prepare([a, b, c]).unwrap();
    // barycentrics [0.25,0.5,0.25], inverse eye depths [1, 1/2,1/8].
    let n = a.normal() * 0.25 + b.normal() * 0.25 + c.normal() * 0.03125;
    let t = a.tangent().truncate() * 0.25
        + b.tangent().truncate() * 0.25
        + c.tangent().truncate() * 0.03125;
    let marker = [255, 128, 224];
    let scale = Scale::new(1.).unwrap();
    let sample = tri.shade(n, t + n * 0.2, marker, scale).unwrap();
    // Reference is a rotation of the raw tangent-space result around +Y.
    let theta = (0.25f32 * 19f32.to_radians().sin() - 0.03125 * 22f32.to_radians().sin())
        .atan2(0.25 + 0.25 * 19f32.to_radians().cos() + 0.03125 * 22f32.to_radians().cos());
    let expected = Quat::from_rotation_y(theta) * Vec3::new(1., 1. / 255., 193. / 255.).normalize();
    close(sample, expected);
    close(tri.shade(n * 17., t * 17., marker, scale).unwrap(), sample);
}
