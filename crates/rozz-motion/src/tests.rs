use super::*;

#[test]
fn signed_reach_and_plane_preserve_both_segment_lengths() {
    for v in [
        Vec3::ZERO,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::new(0.9, -0.5, 0.3),
        Vec3::new(0., -0.44, 0.13),
    ] {
        for p in [Vec3::X, Vec3::Y, Vec3::Z] {
            let b = bend(v, p, 0.39, 0.34);
            assert!((b.hinge.length() - 0.39).abs() < 2e-6);
            assert!(((b.end - b.hinge).length() - 0.34).abs() < 2e-6);
            if v.length() > 0.05 + 0.001 && v.length() < 0.73 - 0.001 {
                assert!(b.end.distance(v) < 2e-6);
            }
            assert!(b.hinge.is_finite() && b.end.is_finite());
        }
    }
    for (a, b) in [
        (Vec3::Y, Vec3::NEG_Y),
        (Vec3::Y, Vec3::new(0.0002, 1., 0.)),
        (Vec3::X, Vec3::Z),
    ] {
        assert!((direction_arc(a, b) * a.normalize()).distance(b.normalize()) < 2e-6);
    }
}
#[test]
fn cyclic_keys_interpolate_sort_replace_and_hold() {
    let mut l = Layer::new(Base::Walk);
    l.put(
        Limb::ArmL,
        Key {
            tick: 800,
            target: Vec3::Y,
        },
    )
    .unwrap();
    l.put(
        Limb::ArmL,
        Key {
            tick: 200,
            target: Vec3::NEG_Y,
        },
    )
    .unwrap();
    assert_eq!(l.tracks[0].keys[0].tick, 200);
    assert_eq!(l.tracks[0].sample(500.), Vec3::ZERO);
    assert_eq!(l.tracks[0].sample(0.), Vec3::ZERO);
    l.put(
        Limb::ArmL,
        Key {
            tick: 200,
            target: Vec3::X,
        },
    )
    .unwrap();
    assert_eq!(l.tracks[0].keys.len(), 2);
    assert_eq!(l.tracks[0].sample(200.), Vec3::X);
    assert!(l.remove(Limb::ArmL, 800));
    assert_eq!(l.tracks[0].sample(969.), Vec3::X);
    assert!(l.remove(Limb::ArmL, 200) && l.empty());
}
#[test]
fn timeline_limits_and_follower_bound() {
    let mut l = Layer::new(Base::Walk);
    for tick in 0..MAX_KEYS as u16 {
        l.put(
            Limb::ArmR,
            Key {
                tick,
                target: Vec3::ZERO,
            },
        )
        .unwrap();
    }
    assert!(l
        .put(
            Limb::ArmR,
            Key {
                tick: 999,
                target: Vec3::ZERO
            }
        )
        .is_err());
    assert!(l
        .put(
            Limb::ArmR,
            Key {
                tick: 1000,
                target: Vec3::ZERO
            }
        )
        .is_err());
    assert!(l
        .put(
            Limb::ArmR,
            Key {
                tick: 1,
                target: Vec3::splat(f32::NAN)
            }
        )
        .is_err());
    assert_eq!(l.tracks[0].keys.len(), MAX_KEYS);
    let at = Vec3::new(0.2, 0.8, -0.1);
    assert_eq!(lag(Kind::Hair, at, [at; 3], 1.), Vec3::ZERO);
    for k in Kind::ALL {
        let v = lag(k, at, [Vec3::splat(1e4); 3], 1.);
        assert!(v.length() <= 0.220_001);
        assert!(v.is_finite());
    }
}
