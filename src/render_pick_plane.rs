//! Exact coplanarity of finite authored f32 world coordinates. Used only
//! on a painted single-pixel query, never on a render or on legacy picks.
use glam::Vec3;

pub(super) fn contains([a, b, c]: [Vec3; 3], d: Vec3) -> bool {
    if [a, b, c].contains(&d) {
        return true;
    }
    if (0..3).any(|i| a[i] == b[i] && a[i] == c[i] && a[i] == d[i]) {
        return true;
    }
    // Scale-aware orientation filter. Uncertain cases get an exact zero
    // test; no delta in depth units or tolerance can combine distinct planes.
    let av = a.as_dvec3() - d.as_dvec3();
    let bv = b.as_dvec3() - d.as_dvec3();
    let cv = c.as_dvec3() - d.as_dvec3();
    let det = av.dot(bv.cross(cv));
    let bound = (bv.y.abs() * cv.z.abs() + bv.z.abs() * cv.y.abs()) * av.x.abs()
        + (bv.z.abs() * cv.x.abs() + bv.x.abs() * cv.z.abs()) * av.y.abs()
        + (bv.x.abs() * cv.y.abs() + bv.y.abs() * cv.x.abs()) * av.z.abs();
    if det.abs() > bound * (16. * f64::EPSILON) {
        return false;
    }
    exact_zero(a, b, c, d)
}

fn integer(v: f32) -> (usize, u128, usize) {
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 255) as usize;
    let fraction = bits & 0x7f_ffff;
    // Units of 2^-149. Normal f32 exponent 1 yields the same unit.
    (
        (bits >> 31) as usize,
        u128::from(if exp == 0 {
            fraction
        } else {
            fraction | 0x80_0000
        }),
        exp.saturating_sub(1),
    )
}

fn exact_zero(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> bool {
    // det(a-d,b-d,c-d) = det(a,b,c) - det(d,b,c) - det(a,d,c) - det(a,b,d).
    // 24 terms, each < 2^(3*277) in units of 2^-447. 27 x 32 bits
    // comfortably fit each unsigned sum, even for the full finite f32 range.
    let mut totals = [[0u32; 27]; 2];
    for (p, q, r, sign) in [(a, b, c, 0), (d, b, c, 1), (a, d, c, 1), (a, b, d, 1)] {
        for i in 0..3 {
            for (j, k, odd) in [((i + 1) % 3, (i + 2) % 3, 0), ((i + 2) % 3, (i + 1) % 3, 1)] {
                let (sa, ma, ea) = integer(p[i]);
                let (sb, mb, eb) = integer(q[j]);
                let (sc, mc, ec) = integer(r[k]);
                let exponent = ea + eb + ec;
                let mut carry = (ma * mb * mc) << (exponent % 32);
                for limb in &mut totals[sign ^ odd ^ sa ^ sb ^ sc][exponent / 32..] {
                    if carry == 0 {
                        break;
                    }
                    carry += u128::from(*limb);
                    *limb = carry as u32;
                    carry >>= 32;
                }
                debug_assert_eq!(carry, 0);
            }
        }
    }
    totals[0] == totals[1]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dyadic_zero_handles_extreme_exponents_signed_zero_and_actual_one_ulp() {
        // B and C span an exact slanted plane x+y=z (not an axis shortcut).
        let triangle = [Vec3::ZERO, Vec3::new(1., 0., 1.), Vec3::new(0., 2., 2.)];
        let tiny = f32::from_bits(1);
        for p in [
            Vec3::new(0.25, 0.5, 0.75),
            Vec3::new(-0., tiny, tiny),
            Vec3::new(f32::MAX, -f32::MAX, 0.),
        ] {
            assert!(contains(triangle, p));
            assert!(exact_zero(triangle[0], triangle[1], triangle[2], p));
        }
        for p in [
            Vec3::new(0.25, 0.5, 0.75f32.next_up()),
            Vec3::new(0., tiny, 0.),
            Vec3::new(f32::MAX, -f32::MAX, tiny),
        ] {
            assert!(!contains(triangle, p));
            assert!(!exact_zero(triangle[0], triangle[1], triangle[2], p));
        }
    }
}
