use rozz_world::drainage;
#[test]
fn basin_fills_to_lowest_connected_saddle_then_drains_to_perimeter() {
    let n = 9;
    let mut bed = vec![0.; n * n];
    for z in 2..7 {
        for x in 2..7 {
            bed[z * n + x] = if x == 2 || x == 6 || z == 2 || z == 6 {
                5.
            } else {
                1.
            };
        }
    }
    bed[2 * n + 4] = 3.;
    let flow = drainage(n, &bed).unwrap();
    assert_eq!(flow.spill[4 * n + 4], 3.);
    assert_eq!(flow.spill[2 * n + 4], 3.);
    let root_mass: u32 = flow
        .receiver
        .iter()
        .enumerate()
        .filter(|(_, r)| r.is_none())
        .map(|(i, _)| flow.area[i])
        .sum();
    assert_eq!(root_mass, (n * n) as u32);
    for start in 0..bed.len() {
        let mut i = start;
        let mut steps = 0;
        while let Some(next) = flow.receiver[i] {
            assert!(flow.spill[next] <= flow.spill[i]);
            assert!(flow.area[next] > flow.area[i]);
            i = next;
            steps += 1;
            assert!(steps < bed.len());
        }
    }
    bed[2 * n + 4] = 1.;
    assert_eq!(drainage(n, &bed).unwrap().spill[4 * n + 4], 1.);
}
#[test]
fn downslope_prefers_steepest_neighbor_and_invalid_input_refuses() {
    let n = 9;
    let bed: Vec<_> = (0..n * n)
        .map(|p| (n - 1 - p / n) as f32 + 0.1 * ((p % n) as f32 - 4.).abs())
        .collect();
    let f = drainage(n, &bed).unwrap();
    assert_eq!(f.receiver[4 * n + 4], Some(5 * n + 4));
    assert!(f.area[6 * n + 4] > 1);
    assert_eq!(f.spill, bed);
    assert!(drainage(163, &[]).is_err());
    let mut b = bed;
    b[1] = f32::NAN;
    assert!(drainage(n, &b).is_err());
}

#[test]
fn receivers_follow_the_real_terrain_diagonal_not_an_unconnected_saddle() {
    let n = 7;
    let mut bed = vec![5.; n * n];
    bed[..n].fill(0.);
    // (3,3) to (2,2) cuts across opposite halves of a native cell;
    // its actual triangulation connects (3,2) to (2,3) instead.
    for (x, z) in [(3, 3), (2, 2), (2, 1)] {
        bed[z * n + x] = 1.;
    }
    let h = drainage(n, &bed).unwrap();
    assert_eq!(h.spill[3 * n + 3], 5.);
    bed[2 * n + 3] = 1.;
    assert_eq!(drainage(n, &bed).unwrap().spill[3 * n + 3], 1.);
}
