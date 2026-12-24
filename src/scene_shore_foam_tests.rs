use super::*;

fn sheet(height: impl Fn(f32, f32) -> f32) -> Grid {
    let x = vec![-1., 0., 1.];
    let z = x.clone();
    let mut y = Vec::new();
    for &z in &z {
        for &x in &x {
            y.push(height(x, z));
        }
    }
    Grid { x, z, y }
}

#[test]
fn lattice_matches_rendered_diagonal_and_does_not_clamp_to_fake_land() {
    let grid = Grid {
        x: vec![-1., 1.],
        z: vec![-1., 1.],
        y: vec![0., 0., 0., 1.],
    };
    assert_eq!(grid.height(Vec2::ZERO), Some(0.0)); // not bilinear .25
    assert_eq!(grid.height(Vec2::splat(0.5)), Some(0.5));
    assert_eq!(grid.height(Vec2::splat(1.0)), Some(1.0));
    assert_eq!(grid.height(Vec2::new(1.001, 0.0)), None);
    assert_eq!(grid.height(Vec2::splat(f32::NAN)), None);
}

#[test]
fn shallow_water_is_not_a_shore_without_a_real_dry_neighbor() {
    let coastal = ShoreFoam {
        island: sheet(|x, _| 0.32 * x),
        water: sheet(|_, _| 0.0),
    };
    let p = Vec3::new(-0.18, 0.0, 0.20);
    let inferred = coastal.coverage(p);
    assert!((0.58..0.64).contains(&inferred), "{inferred}");
    assert_eq!(coastal.coverage(Vec3::new(-0.75, 0., 0.20)), 0.);
    assert_eq!(coastal.coverage(Vec3::new(0.3, 0., 0.20)), 0.);
    assert_eq!(coastal.coverage(Vec3::new(-0.18, 0., 1.01)), 0.);
    let shallows = ShoreFoam {
        island: sheet(|x, _| -0.05 + 0.03 * x),
        water: sheet(|_, _| 0.0),
    };
    assert_eq!(shallows.coverage(p), 0.);
    let rising_water = ShoreFoam {
        // At the shaded point, water is still y=0. Ignoring water at
        // the nearby probe would misclassify this patch as shoreline.
        island: sheet(|x, _| 0.32 * x),
        water: sheet(|x, _| 0.30 * (x + 0.18)),
    };
    assert_eq!(rising_water.coverage(p), 0.);
}
