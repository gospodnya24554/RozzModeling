use super::*;
use glam::{Vec2, Vec3};

fn grid(n: usize) -> (Vec<Vec3>, Vec<u32>) {
    let p = (0..n * n)
        .map(|i| Vec3::new((i % n) as f32, (i / n) as f32, 0.))
        .collect();
    let mut ix = Vec::new();
    for y in 0..n - 1 {
        for x in 0..n - 1 {
            let a = (y * n + x) as u32;
            let n = n as u32;
            ix.extend_from_slice(&[a, a + 1, a + n + 1, a, a + n + 1, a + n]);
        }
    }
    (p, ix)
}
#[test]
fn three_strokes_have_independent_profiles_and_falloff() {
    let (mut p, i) = grid(7);
    let c = 24;
    p[c].z = 0.5;
    let q = sculpt(&p, &i, p[c], 1., Brush::Smooth { strength: 0.6 }).unwrap();
    assert!((q[c].z - 0.2).abs() < 1e-6);
    let q = sculpt(&p, &i, p[c], 1., Brush::Inflate { amount: -0.2 }).unwrap();
    assert!((q[c].z - 0.3).abs() < 1e-6);
    let q = sculpt(
        &p,
        &i,
        p[c],
        2.,
        Brush::Grab {
            offset: Vec3::Z * 0.1,
        },
    )
    .unwrap();
    let w = (1.0_f32 - 1.25 / 4.).powi(2);
    assert!((q[c + 1].z - w * 0.1).abs() < 1e-6);
    assert_eq!(q[c + 2], p[c + 2]);
}
#[test]
fn invalid_topology_and_numeric_input_refuse_without_panicking() {
    let (p, i) = grid(3);
    let brush = Brush::Grab { offset: Vec3::Y };
    for (p, i) in [
        (p.clone(), vec![0, 1, 99]),
        (p.clone(), vec![0, 1]),
        (vec![Vec3::NAN; 3], vec![0, 1, 2]),
        (p.clone(), vec![0, 1, 2, 2, 1, 0]),
        (p.clone(), vec![0, 1, 4, 0, 3, 7]),
    ] {
        assert!(sculpt(&p, &i, Vec3::ZERO, 1., brush).is_err());
        assert!(simplify(&p, &i, 1).is_err());
    }
    assert!(sculpt(&p, &i, Vec3::ZERO, f32::NAN, brush).is_err());
    assert!(sculpt(
        &p,
        &i,
        Vec3::ZERO,
        2.,
        Brush::Smooth {
            strength: f32::INFINITY
        }
    )
    .is_err());
    assert!(sculpt(
        &p,
        &i,
        Vec3::ZERO,
        0.4,
        Brush::Grab {
            offset: Vec3::new(0.5, 0., 0.)
        }
    )
    .is_err());
    assert!(atlas(&p, &[0, 1, 9999]).is_err());
    assert!(project(&p, &[0, 1, 9999]).is_err());
}
#[test]
fn lod_keeps_boundary_planes_and_refuses_unreachable_closed_tetrahedron() {
    let (p, i) = grid(9);
    let l = simplify(&p, &i, 87).unwrap();
    assert_eq!(l.indices.len() / 3, 86);
    assert!(l.positions.iter().all(|v| v.z == 0.));
    for v in p
        .iter()
        .filter(|v| v.x == 0. || v.y == 0. || v.x == 8. || v.y == 8.)
    {
        assert!(l.positions.contains(v));
    }
    let t = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z];
    let f = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3];
    assert!(matches!(simplify(&t,&f,2),Err(e) if e.code=="lod_unreachable"));
}
#[test]
fn welded_sheet_shares_an_island_and_unwelded_edges_remain_seams() {
    let (p, i) = grid(8);
    let a = atlas(&p, &i).unwrap();
    assert_eq!(a.charts, 1);
    assert_eq!(a.indices, i);
    assert_eq!(a.source.len(), p.len());
    let mut p = vec![
        Vec3::ZERO,
        Vec3::X,
        Vec3::Y,
        Vec3::X,
        Vec3::X + Vec3::Y,
        Vec3::Y,
    ];
    let a = atlas(&p, &[0, 1, 2, 3, 4, 5]).unwrap();
    assert_eq!(a.charts, 2);
    p[3].z = 1.;
    assert_eq!(atlas(&p, &[0, 1, 2, 3, 4, 5]).unwrap().charts, 2);
}
#[test]
fn deterministic_packing_uses_common_texel_density_and_gutters() {
    let p = vec![
        Vec3::ZERO,
        2. * Vec3::X,
        2. * Vec3::X + Vec3::Y,
        Vec3::Y,
        Vec3::Z,
        Vec3::Z + Vec3::X,
        Vec3::ONE,
        Vec3::Y + Vec3::Z,
    ];
    let i = [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
    let a = atlas(&p, &i).unwrap();
    assert_eq!(a.charts, 2);
    assert_eq!(a.uv, atlas(&p, &i).unwrap().uv);
    assert!(((a.uv[1] - a.uv[0]).length() / (a.uv[5] - a.uv[4]).length() - 2.).abs() < 1e-6);
    for uv in a.uv {
        assert!(uv.cmpgt(Vec2::ZERO).all() && uv.cmplt(Vec2::ONE).all());
    }
}

#[test]
fn overlaid_wrap_refuses_self_overlapping_connected_chart() {
    // Spiral sector strip winds 1.5 times. Its leading/trailing disconnected
    // radial edges cannot disambiguate overlapping UV interiors inside that one chart.
    let mut p = Vec::new();
    let mut ix = Vec::new();
    for i in 0..=12_u32 {
        let a = i as f64 * std::f64::consts::FRAC_PI_4;
        for r in [1., 2.] {
            p.push(Vec3::new(
                (r * a.cos()) as f32,
                (r * a.sin()) as f32,
                i as f32 * 0.01,
            ));
        }
        if i > 0 {
            let a = (i - 1) * 2;
            ix.extend_from_slice(&[a, a + 1, a + 3, a, a + 3, a + 2]);
        }
    }
    assert!(matches!(atlas(&p,&ix),Err(e) if e.code=="auto_uv_overlap"));
}
#[test]
fn brush_guards_do_not_silently_fold_geometry_or_weld_split_rows() {
    // x displacement of the top vertex projects it across the opposing edge.
    let p = [Vec3::ZERO, Vec3::X, Vec3::new(0.5, 0.05, 0.)];
    assert!(
        matches!(sculpt(&p,&[0,1,2],p[2],0.2,Brush::Grab{offset:Vec3::new(0.,-0.1,0.)}),Err(e) if e.code=="sculpt_fold")
    );
    let p = [
        Vec3::ZERO,
        Vec3::X,
        Vec3::Y,
        Vec3::X,
        Vec3::new(1., 1., 0.),
        Vec3::Y,
    ];
    let i = [0, 1, 2, 3, 4, 5];
    assert!(
        matches!(sculpt(&p,&i,p[1],1.,Brush::Inflate{amount:0.1}),Err(e) if e.code=="modeling_topology")
    );
    assert!(matches!(simplify(&p,&i,1),Err(e) if e.code=="modeling_topology"));
}

#[test]
fn an_alternate_smooth_path_does_not_close_a_hard_uv_cut() {
    // Fan with one sharp radial crease. All faces have +Z box projection.
    let mut p = vec![Vec3::ZERO];
    let mut ix = Vec::new();
    for j in 0..12 {
        let a = f64::from(j) * std::f64::consts::TAU / 12.;
        let (y, x) = a.sin_cos();
        p.push(Vec3::new(
            x as f32,
            y as f32,
            (0.94 * y.abs() * (1. + x) / 2.) as f32,
        ));
        ix.extend_from_slice(&[0, 1 + j, 1 + (j + 1) % 12]);
    }
    let a = atlas(&p, &ix).unwrap();
    assert!(a.charts > 1 && a.charts < 12);
    assert_ne!(a.indices[0], a.indices[33]);
    assert_ne!(a.indices[1], a.indices[35]);
}
