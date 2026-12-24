use super::*;

fn front(mesh: &Sculpt, x: f32, y: f32) -> Hit {
    mesh.pick(Vec3::new(x, y, 3.0), -Vec3::Z).unwrap()
}

#[test]
fn rejects_bad_inputs_and_preserves_history_on_empty_dabs() {
    assert!(sphere_mesh(7).is_err());
    assert!(sphere_mesh(2049).is_err());
    let triangle = vec![Vec3::ZERO, Vec3::X, Vec3::Y];
    for ix in [vec![], vec![0, 1], vec![0, 1, 1], vec![0, 1, 3]] {
        assert!(Sculpt::new(triangle.clone(), ix).is_err());
    }
    for p in [Vec3::splat(f32::NAN), Vec3::splat(9000.0), -Vec3::X] {
        assert!(Sculpt::new(vec![Vec3::ZERO, Vec3::X, p], vec![0, 1, 2]).is_err());
    }
    let mut m = Sculpt::sphere(32).unwrap();
    let hit = front(&m, 0., 0.);
    assert!(m.pick(Vec3::Z * 3.0, Vec3::ZERO).is_none());
    assert!(m.pick(Vec3::Z * 3.0, Vec3::splat(f32::NAN)).is_none());
    assert!(m.pick(Vec3::Z * 3.0, Vec3::Z).is_none());
    assert!(m.dab(hit, 0.2, 0.2, Brush::Raise) > 0);
    assert!(m.undo());
    m.take_dirty();
    for bad in [0., -1., f32::INFINITY, f32::NAN] {
        assert_eq!(m.dab(hit, bad, 0.2, Brush::Raise), 0);
        assert_eq!(m.dab(hit, 0.2, bad, Brush::Raise), 0);
    }
    assert_eq!(
        m.dab(
            Hit {
                normal: Vec3::ZERO,
                ..hit
            },
            0.2,
            0.2,
            Brush::Raise
        ),
        0
    );
    assert_eq!(m.dab(hit, 0.2, 2.0, Brush::Raise), 0);
    assert!(m.take_dirty().is_empty());
    assert!(m.redo());
}

#[test]
fn welded_sphere_and_bvh_track_local_updates() {
    let n = 65;
    let mut m = Sculpt::sphere(n).unwrap();
    assert_eq!(m.positions().len(), n * (n - 1) + 2);
    assert_eq!(m.indices().len(), 6 * n * (n - 1));
    for (&p, &normal) in m.positions().iter().zip(m.normals()) {
        assert!(p.dot(normal) > 0.99);
    }
    let before = m.positions().to_vec();
    let normals = m.normals().to_vec();
    let hit = front(&m, 0., 0.);
    let r = 0.21;
    let moved = m.dab(hit, r, 0.5, Brush::Raise);
    assert!(moved > 0 && moved < 100);
    let raised = front(&m, 0., 0.);
    assert!(raised.point.z > hit.point.z + 0.01);
    let dirty = m.take_dirty();
    assert!(dirty.windows(2).all(|a| a[0] < a[1]));
    assert!(dirty.len() > moved && dirty.len() < 200);
    assert!(m.take_dirty().is_empty());
    for (i, &p) in before.iter().enumerate() {
        let w = 1.0 - p.distance_squared(hit.point) / (r * r);
        let target = if w > 0.0 {
            p + hit.normal * (r * 0.1 * w * w)
        } else {
            p
        };
        assert!(m.positions()[i].distance(target) < 1e-6);
        if p != m.positions()[i] || normals[i] != m.normals()[i] {
            assert!(dirty.binary_search(&(i as u32)).is_ok());
        }
    }
    assert!(m.dab(raised, r, 0.4, Brush::Raise) > 0);
    m.end_stroke();
    let after = m.positions().to_vec();
    let after_normals = m.normals().to_vec();
    let top = front(&m, 0., 0.);
    assert!(top.point.z > raised.point.z);
    assert!(m.undo());
    assert!(!m.undo());
    assert_eq!(m.positions(), before);
    assert_eq!(m.normals(), normals);
    assert_eq!(front(&m, 0., 0.).point, hit.point);
    assert!(m.redo());
    assert_eq!(m.positions(), after);
    assert_eq!(m.normals(), after_normals);
    assert_eq!(front(&m, 0., 0.).point, top.point);
    assert!(m.undo());
    assert!(m.dab(hit, r, 0.25, Brush::Lower) > 0);
    assert!(!m.redo());
    assert!(front(&m, 0., 0.).point.z < hit.point.z);
}

#[test]
fn picks_nearest_surface_and_preserves_reverse_facing_sheet() {
    let mut m = Sculpt::new(
        vec![
            Vec3::ZERO,
            Vec3::X,
            Vec3::Y,
            Vec3::Z * 0.01,
            Vec3::X + Vec3::Z * 0.01,
            Vec3::Y + Vec3::Z * 0.01,
        ],
        vec![0, 2, 1, 3, 4, 5],
    )
    .unwrap();
    let hit = front(&m, 0.01, 0.01);
    assert!((hit.point.z - 0.01).abs() < 1e-6 && hit.normal == Vec3::Z);
    assert_eq!(m.dab(hit, 0.1, 0.5, Brush::Raise), 1);
    assert_eq!(m.positions()[0], Vec3::ZERO);
    assert!(m.positions()[3].z > 0.01);
    assert_eq!(m.take_dirty(), vec![3, 4, 5]);
}

#[test]
fn flatten_smooth_and_atomic_fold_guard() {
    let mut m = Sculpt::new(
        vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::new(0.25, 0.25, 0.1)],
        vec![0, 1, 3, 1, 2, 3, 2, 0, 3],
    )
    .unwrap();
    let hit = Hit {
        point: Vec3::new(0.25, 0.25, 0.0),
        normal: Vec3::Z,
    };
    assert_eq!(m.dab(hit, 0.2, 1.0, Brush::Flatten), 1);
    let height = m.positions()[3].z;
    assert!((0.0..0.1).contains(&height));
    assert_eq!(m.dab(hit, 0.2, 0.5, Brush::Smooth), 1);
    assert!(m.positions()[3].z < height && m.positions()[3].x > 0.25);
    assert!(m.undo());
    assert_eq!(m.positions()[3], Vec3::new(0.25, 0.25, 0.1));
    // Flatten a single triangle directly onto a line. Full pressure
    // collapses it, so the guard should retry at a lower pressure.
    let mut flat = Sculpt::new(vec![Vec3::ZERO, Vec3::X, Vec3::Y], vec![0, 1, 2]).unwrap();
    flat.pending[1] = 0;
    assert!(!flat.safe(&[Edit {
        vertex: 1,
        point: Vec3::ZERO
    }]));
    assert!(!flat.safe(&[Edit {
        vertex: 1,
        point: -Vec3::X
    }]));
    assert!(flat.safe(&[Edit {
        vertex: 1,
        point: Vec3::X * 0.5
    }]));
}

#[test]
fn stroke_history_has_a_bound() {
    let mut m = Sculpt::sphere(16).unwrap();
    for i in 0..MAX_STROKES + 3 {
        let hit = front(&m, 0., 0.);
        let brush = if i % 2 == 0 {
            Brush::Raise
        } else {
            Brush::Lower
        };
        assert!(m.dab(hit, 0.15, 0.2, brush) > 0);
        m.end_stroke();
    }
    assert_eq!(m.undo.len(), MAX_STROKES);
    for _ in 0..MAX_STROKES {
        assert!(m.undo());
    }
    assert!(!m.undo());
    for _ in 0..MAX_STROKES {
        assert!(m.redo());
    }
    assert!(!m.redo());
}

#[test]
fn many_refits_match_fresh_surface_queries() {
    let mut m = Sculpt::sphere(83).unwrap();
    for i in 0..32 {
        let x = 0.25 * (i as f32 * 0.4).cos();
        let y = 0.15 * (i as f32 * 0.4).sin();
        let hit = front(&m, x, y);
        let brush = [Brush::Raise, Brush::Smooth, Brush::Lower, Brush::Flatten][i % 4];
        assert!(m.dab(hit, 0.18, 0.25, brush) > 0);
        if i % 4 == 3 {
            m.end_stroke();
        }
    }
    let rebuilt = Sculpt::new(m.positions().to_vec(), m.indices().to_vec()).unwrap();
    for i in -10..=10 {
        for j in -8..=8 {
            let (x, y) = (i as f32 * 0.04, j as f32 * 0.05);
            let a = front(&m, x, y);
            let b = front(&rebuilt, x, y);
            assert!(a.point.distance(b.point) < 1e-5);
            assert!(a.normal.distance(b.normal) < 1e-5);
        }
    }
}

#[test]
#[ignore = "CPU benchmark, run optimized with --ignored --nocapture"]
fn million_vertex_dabs() {
    use std::time::Instant;
    let start = Instant::now();
    let mut mesh = Sculpt::sphere(1024).unwrap();
    let build = start.elapsed();
    assert!(mesh.positions().len() > 1_000_000);
    let mut times = Vec::new();
    let mut total_moved = 0;
    let mut total_dirty = 0;
    for i in 0..128 {
        let a = i as f32 * std::f32::consts::TAU / 128.0;
        let x = 0.45 * a.cos();
        let y = 0.22 * a.sin();
        let brush = [Brush::Raise, Brush::Lower, Brush::Smooth, Brush::Flatten][i / 32];
        let time = Instant::now();
        let hit = front(&mesh, x, y);
        let moved = mesh.dab(hit, 0.08, 0.2, brush);
        let dirty = mesh.take_dirty().len();
        if i % 16 == 15 {
            mesh.end_stroke();
        }
        times.push(time.elapsed().as_micros());
        assert!(moved > 0 && dirty >= moved);
        total_moved += moved;
        total_dirty += dirty;
    }
    times.sort_unstable();
    println!("vertices={} triangles={} init_ms={} 128 picks+dabs+dirty p50_us={} p95_us={} max_us={} moved={} dirty={}",
        mesh.positions().len(),mesh.indices().len()/3,build.as_millis(),
        times[63], times[121], times[127], total_moved, total_dirty);
    for _ in 0..8 {
        assert!(mesh.undo());
    }
    for _ in 0..8 {
        assert!(mesh.redo());
    }
}
