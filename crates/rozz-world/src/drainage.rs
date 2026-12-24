//! Finite drainage on the six edges incident to a triangulated grid vertex. The open perimeter is the outlet; priority flood gives
//! each sample the lowest saddle connecting it to that outlet, in metres.
use std::{cmp::Reverse, collections::BinaryHeap};
pub struct Drainage {
    pub spill: Vec<f32>,
    pub receiver: Vec<Option<usize>>,
    /// Number of contributing upstream samples, including the current sample.
    pub area: Vec<u32>,
}
fn neighbors(i: usize, n: usize) -> impl Iterator<Item = (usize, bool)> {
    let (x, z) = (i % n, i / n);
    (-1isize..=1).flat_map(move |dz| {
        (-1isize..=1).filter_map(move |dx| {
            // The native grid diagonal connects (+1,-1) and (-1,+1).
            // Do not leak through the unconnected diagonal of a saddle.
            if dx == dz {
                return None;
            }
            let (a, b) = (x.checked_add_signed(dx)?, z.checked_add_signed(dz)?);
            (a < n && b < n).then(|| (b * n + a, dx != 0 && dz != 0))
        })
    })
}
// Ordered finite f32 bits; normalise signed zero for equal-level routing.
fn key(v: f32) -> u32 {
    let b = (if v == 0. { 0. } else { v }).to_bits();
    if b >> 31 != 0 {
        !b
    } else {
        b ^ 0x80000000
    }
}
pub fn drainage(n: usize, bed: &[f32]) -> Result<Drainage, &'static str> {
    if !(3..=161).contains(&n)
        || bed.len() != n * n
        || bed.iter().any(|h| !h.is_finite() || h.abs() > 8192.)
    {
        return Err("invalid drainage lattice");
    }
    let len = bed.len();
    let mut spill = bed.to_vec();
    let mut visited = vec![false; len];
    let mut receiver = vec![None; len];
    let mut heap = BinaryHeap::new();
    for z in 0..n {
        for x in 0..n {
            if z == 0 || x == 0 || z == n - 1 || x == n - 1 {
                let i = z * n + x;
                visited[i] = true;
                heap.push(Reverse((key(bed[i]), i)));
            }
        }
    }
    let mut order = Vec::with_capacity(len);
    while let Some(Reverse((_, i))) = heap.pop() {
        order.push(i);
        for (j, _) in neighbors(i, n) {
            if !visited[j] {
                visited[j] = true;
                spill[j] = bed[j].max(spill[i]);
                receiver[j] = Some(i);
                heap.push(Reverse((key(spill[j]), j)));
            }
        }
    }
    // A strict drop beats a flat path; flats retain their already-visited flood
    // parent. Thus every edge points to an earlier pop without epsilon slopes.
    let mut area = vec![1u32; len];
    for &i in order.iter().rev() {
        if receiver[i].is_none() {
            continue;
        }
        let mut best = 0.;
        for (j, diagonal) in neighbors(i, n) {
            let mut drop = f64::from(spill[i]) - f64::from(spill[j]);
            if diagonal {
                drop *= std::f64::consts::FRAC_1_SQRT_2;
            }
            if drop > best {
                best = drop;
                receiver[i] = Some(j);
            }
        }
        let j = receiver[i].expect("interior has flood parent");
        area[j] += area[i];
    }
    Ok(Drainage {
        spill,
        receiver,
        area,
    })
}
