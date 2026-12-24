use super::*;

#[test]
fn rain_carries_sediment_downhill_conserves_solid_and_preserves_coast() {
    // All four interior connected rows have a slope terminating at a flat basin.
    let side = 9;
    let original: Vec<f64> = (0..side * side)
        .map(|p| {
            let (x, z) = (p % side, p / side);
            if x == 0 || z == 0 || x == side - 1 || z == side - 1 {
                -0.5
            } else {
                0.1 + ((7 - x) as f64).max(0.) * 0.35
            }
        })
        .collect();
    let mut heights = original.clone();
    hydraulic(&mut heights, side, 1., 12, 0.65).unwrap();
    assert!(heights
        .iter()
        .zip(&original)
        .any(|(a, b)| a < &(b - 0.0001)));
    assert!(heights
        .iter()
        .zip(&original)
        .any(|(a, b)| a > &(b + 0.0001)));
    let old_mass: f64 = original.iter().sum();
    let new_mass: f64 = heights.iter().sum();
    assert!((old_mass - new_mass).abs() < 1e-10);
    for (i, &old) in original.iter().enumerate() {
        if old <= 0. {
            assert_eq!(old.to_bits(), heights[i].to_bits());
        } else {
            assert!(heights[i] > 0. && heights[i].is_finite());
        }
    }
    let mut duplicate = original.clone();
    hydraulic(&mut duplicate, side, 1., 12, 0.65).unwrap();
    assert_eq!(heights, duplicate);
    let mut lighter = original;
    hydraulic(&mut lighter, side, 1., 12, 0.03).unwrap();
    assert_ne!(heights, lighter);
}

#[test]
fn flat_hydraulic_field_is_fixed_and_bad_shapes_fail_before_editing() {
    let source = vec![0.4; 81];
    let mut flat = source.clone();
    hydraulic(&mut flat, 9, 0.25, 32, 1.).unwrap();
    assert_eq!(source, flat);
    for (n, cell, iterations, rain) in [
        (0, 1., 1, 1.),
        (10, 1., 1, 1.),
        (9, 0., 1, 1.),
        (9, 1., 33, 0.4),
        (9, 1., 1, f64::NAN),
    ] {
        assert!(hydraulic(&mut flat, n, cell, iterations, rain).is_err());
        assert_eq!(source, flat);
    }
}

#[test]
fn local_climate_changes_partition_as_well_as_reflectance() {
    let sites = [
        (0.01, 0.9, 0.2),
        (0.15, 0.95, 0.7),
        (0.4, 0.91, 0.6),
        (0.74, 0.89, 0.3),
        (0.55, 0.48, 0.6),
    ];
    let classifications =
        |c, m| sites.map(|(height, up, variation)| biome_zone(c, m, height, up, variation));
    assert_ne!(
        classifications(Climate::Arid, 0.1),
        classifications(Climate::Temperate, 0.9)
    );
    assert_ne!(
        classifications(Climate::Alpine, 0.6),
        classifications(Climate::Temperate, 0.6)
    );
    assert_ne!(
        biome_palette(Climate::Arid),
        biome_palette(Climate::Temperate)
    );
}

#[test]
fn disjoint_triangular_charts_are_positive_padded_and_shape_preserving() {
    let a = [[0., 0., 0.], [2., 0., 0.], [0.25, 1., 0.]];
    let b = [[0., 0., 3.], [0., 0., 0.], [0., 2., 0.]];
    for (i, xyz) in [a, b].into_iter().enumerate() {
        let uv = triangle_chart(xyz, i, 2).unwrap();
        let uv = uv.map(|p| p.map(f64::from));
        let signed = (uv[1][0] - uv[0][0]) * (uv[2][1] - uv[0][1])
            - (uv[1][1] - uv[0][1]) * (uv[2][0] - uv[0][0]);
        assert!(signed > 0.);
        for [u, v] in uv {
            assert!(u > i as f64 / 2. && u < (i + 1) as f64 / 2. && v > 0. && v < 0.5);
        }
        let sq = |p: usize, q: usize| (0..3).map(|k| (xyz[p][k] - xyz[q][k]).powi(2)).sum::<f64>();
        let du = |p: usize, q: usize| (0..2).map(|k| (uv[p][k] - uv[q][k]).powi(2)).sum::<f64>();
        assert!((sq(0, 1) / sq(1, 2) - du(0, 1) / du(1, 2)).abs() < 1e-5);
    }
    assert!(triangle_chart([[0.; 3]; 3], 0, 1).is_err());
}

#[test]
fn two_cell_runoff_has_an_independently_computable_first_step() {
    let mut bed = vec![-0.1; 25];
    bed[12] = 2.;
    bed[13] = 1.;
    hydraulic(&mut bed, 5, 1., 1, 1.).unwrap();
    // Rain 0.04 m, flux 75%=0.03; slope 1, hence capacity 0.03, pickup=45%.
    // Three quarters of that load reaches the lower cell, and all sediment settles.
    let transfer = 0.03 * 0.45 * 0.75;
    assert!((bed[12] - (2. - transfer)).abs() < 1e-14);
    assert!((bed[13] - (1. + transfer)).abs() < 1e-14);
}

#[test]
fn chart_refuses_unrepresentably_thin_triangle_and_keeps_last_slot_inside_atlas() {
    let slender = [[0., 0., 0.], [1., 0., 0.], [0.2, 1e-11, 0.]];
    assert!(triangle_chart(slender, 16_383, 16_384).is_err());
    let last =
        triangle_chart([[0., 0., 0.], [1., 0., 0.], [0.25, 1., 0.]], 16_383, 16_384).unwrap();
    assert!(last.iter().flatten().all(|v| *v > 127. / 128. && *v < 1.));
}
