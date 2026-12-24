//! A bounded rainfall/transport/deposition model on a finite heightfield.
//! Positions and depths are metres. Cells have constant area, so summing material
//! depth is equivalent to summing solid volume up to the common cell area factor.

#[derive(Clone, Copy, Default)]
struct Load {
    water: f64,
    sediment: f64,
}

/// Routes water to the steepest of four lower hydraulic heads. A synchronous
/// update moves suspended sediment, and erodes/deposits against a flow- and
/// slope-dependent carrying capacity. Perimeter and original sea are closed
/// boundaries. At the end the remaining load settles into the final bed.
pub fn hydraulic(
    bed: &mut [f64],
    side: usize,
    cell_m: f64,
    iterations: u32,
    rainfall: f64,
) -> Result<(), &'static str> {
    if !(3..=161).contains(&side)
        || bed.len() != side * side
        || !(1.0 / 240.0..=1024.0).contains(&cell_m)
        || !(1..=32).contains(&iterations)
        || !(0.01..=1.0).contains(&rainfall)
        || bed.iter().any(|h| !h.is_finite() || h.abs() > 8192.)
    {
        return Err("invalid hydraulic lattice, rain or pass budget");
    }
    let count = bed.len();
    let mut current = vec![Load::default(); count];
    let mut next = vec![Load::default(); count];
    let mut delta = vec![0.; count];
    let rain_m = rainfall * 0.04 * cell_m;
    for _ in 0..iterations {
        next.fill(Load::default());
        delta.fill(0.);
        for z in 1..side - 1 {
            for x in 1..side - 1 {
                let i = z * side + x;
                if bed[i] <= 0. {
                    continue;
                }
                let water = current[i].water + rain_m;
                let mut sediment = current[i].sediment;
                let mut dest = i;
                let mut drop = 0.;
                for (j, interior) in [
                    (i - 1, x > 1),
                    (i + 1, x + 2 < side),
                    (i - side, z > 1),
                    (i + side, z + 2 < side),
                ] {
                    if !interior || bed[j] <= 0. {
                        continue;
                    }
                    // Uniform rain falls on each candidate; it cancels in the head difference.
                    let dh = (bed[i] - bed[j]) + (current[i].water - current[j].water);
                    if dh > drop {
                        drop = dh;
                        dest = j;
                    }
                }
                let flux = (0.5 * drop).min(0.75 * water);
                let downhill = ((bed[i] - bed[dest]) / cell_m).clamp(0., 2.);
                let capacity = flux * downhill;
                if sediment < capacity {
                    let eroded = ((capacity - sediment) * 0.45).min(bed[i] * 0.1);
                    sediment += eroded;
                    delta[i] -= eroded;
                } else {
                    let deposited = (sediment - capacity) * 0.65;
                    sediment -= deposited;
                    delta[i] += deposited;
                }
                let carry = sediment * (flux / water);
                next[i].water += water - flux;
                next[i].sediment += sediment - carry;
                next[dest].water += flux;
                next[dest].sediment += carry;
            }
        }
        for i in 0..count {
            // Do not change the sign bit of untouched -0 seabed heights.
            if delta[i] != 0. {
                bed[i] += delta[i];
            }
            next[i].water *= 0.80; // evaporation never removes suspended solid.
        }
        std::mem::swap(&mut current, &mut next);
    }
    for (h, load) in bed.iter_mut().zip(current) {
        if load.sediment != 0. {
            *h += load.sediment;
        }
    }
    Ok(())
}
