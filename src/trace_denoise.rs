//! Optional guided à-trous filter. Filtering works on linear radiance,
//! using a camera-centered normal, distance and material at each pixel.
//! It never mixes different material IDs or geometry with the environment.
use super::{paint_guide::MAPPED, schedule};
use glam::{Vec3, Vec3A};
use std::{
    mem::size_of,
    sync::atomic::{AtomicBool, Ordering},
};

pub(super) const SKY: u32 = u32::MAX;
pub(super) const GLOSSY: u32 = 1 << 31;

#[derive(Default, Clone, Copy)]
pub(super) struct Guide {
    pub normal: Vec3,
    pub depth: f32,
    pub material: u32,
}

#[derive(Default, Clone, Copy)]
pub(super) struct Sample {
    pub mean: Vec3,
    /// Estimated variance of the mean luminance.
    pub variance: f32,
}

const _: () = assert!(size_of::<Guide>() == 20 && size_of::<Sample>() == 16);

/// Exactly the same luminance statistic at a progressive checkpoint and at
/// the end of one-shot tracing. Never filter the accumulating samples.
pub(super) fn estimate_sample(light: Vec3A, squares: f32, samples: u32, variance: bool) -> Sample {
    let mean = light / samples as f32;
    let variance = if variance && samples > 1 {
        let sum = super::luma(light);
        (squares - sum * sum / samples as f32).max(0.0) / (samples * (samples - 1)) as f32
    } else if variance {
        0.0625 * super::luma(mean).powi(2) + 0.002
    } else {
        0.0
    };
    Sample {
        mean: Vec3::from(mean),
        variance,
    }
}

/// Canonical resolve: a textured result keeps uncertain pixels exact,
/// rather than interpreting “no certified taps” as a failed frame.
pub(super) fn resolve_system(
    first: &mut Vec<Sample>,
    second: &mut Vec<Sample>,
    guides: &[Guide],
    shape: [usize; 2],
    workers: usize,
    mapped: bool,
) {
    if mapped {
        filter_mapped(first, second, guides, shape, workers);
        std::mem::swap(first, second);
    } else {
        for step in [1, 2, 4] {
            filter(first, second, guides, shape, step, workers);
            std::mem::swap(first, second);
        }
    }
}

fn luma(c: Vec3) -> f32 {
    c.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

pub(super) fn filter(
    src: &[Sample],
    dst: &mut [Sample],
    guides: &[Guide],
    [w, h]: [usize; 2],
    step: usize,
    workers: usize,
) {
    filter_impl::<false>(src, dst, guides, [w, h], step, workers);
}

pub(super) fn filter_mapped(
    src: &[Sample],
    dst: &mut [Sample],
    guides: &[Guide],
    shape: [usize; 2],
    workers: usize,
) -> bool {
    // One local pass: no widening mapped detail across increasingly
    // separated islands, and both raw and filtered samples stay available.
    filter_impl::<true>(src, dst, guides, shape, 1, workers)
}

fn filter_impl<const MAPPED_MODE: bool>(
    src: &[Sample],
    dst: &mut [Sample],
    guides: &[Guide],
    [w, h]: [usize; 2],
    step: usize,
    workers: usize,
) -> bool {
    let k = [1.0, 4.0, 6.0, 4.0, 1.0];
    let any_neighbor = AtomicBool::new(false);
    schedule(dst.chunks_mut(w * 4).enumerate(), workers, |band, out| {
        let mut band_neighbor = false;
        for (i, p) in (band * w * 4..).zip(out) {
            let g = guides[i];
            let s = src[i];
            let x = i % w;
            let y = i / w;
            if g.material == SKY
                || MAPPED_MODE && g.material & MAPPED == 0
                || (g.material & GLOSSY) != 0 && step > 2
            {
                *p = s;
                continue;
            }
            let center = luma(s.mean);
            let depth_scale = (0.0005 + 4.0 * g.depth / h as f32) * step as f32;
            let color_scale = if g.material & GLOSSY != 0 { 2.2 } else { 3.6 };
            let mut total = 0.0;
            let mut has_different_neighbor = false;
            let mut mean = Vec3::ZERO;
            let mut variance = 0.0;
            for (dy, ky) in (-2..=2).zip(k) {
                let yy = y as isize + dy * step as isize;
                if yy < 0 || yy >= h as isize {
                    continue;
                }
                for (dx, kx) in (-2..=2).zip(k) {
                    let xx = x as isize + dx * step as isize;
                    if xx < 0 || xx >= w as isize {
                        continue;
                    }
                    let index = yy as usize * w + xx as usize;
                    let tap = guides[index];
                    if tap.material != g.material {
                        continue;
                    }
                    let n = tap.normal.dot(g.normal).clamp(0.0, 1.0);
                    if n <= 0.65 {
                        continue;
                    }
                    let n4 = (n * n) * (n * n);
                    let n8 = n4 * n4;
                    let z = (tap.depth - g.depth).abs() / depth_scale;
                    if z > 3.0 {
                        continue;
                    }
                    let q = src[index];
                    let sigma =
                        (s.variance + q.variance + 0.0004 + 0.0008 * center * center).sqrt();
                    let color =
                        (1.0 - (luma(q.mean) - center).abs() / (sigma * color_scale)).max(0.0);
                    let weight = kx * ky * (n8 * n8) * color / (1.0 + z * z);
                    if MAPPED_MODE && weight > 0.0 && q.mean != s.mean {
                        has_different_neighbor = true;
                    }
                    total += weight;
                    mean += q.mean * weight;
                    variance += q.variance * (weight * weight);
                }
            }
            if MAPPED_MODE && (!has_different_neighbor || !total.is_finite()) {
                *p = s;
                continue;
            }
            let candidate = if total > 0.0 {
                let inv = total.recip();
                // Neighbor dependence grows after the first pass. Keeping
                // a fraction of the center variance guards against collapsed
                // color weights without pretending the taps are independent.
                Sample {
                    mean: mean * inv,
                    variance: (variance * inv * inv).max(s.variance * 0.20),
                }
            } else {
                s
            };
            if MAPPED_MODE && candidate.mean != s.mean {
                band_neighbor = true;
            }
            *p = candidate;
        }
        if MAPPED_MODE && band_neighbor {
            any_neighbor.store(true, Ordering::Relaxed);
        }
    });
    MAPPED_MODE && any_neighbor.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_reduces_noise_without_cross_material_bleed() {
        let w = 64;
        let h = 30;
        let mut g = vec![
            Guide {
                normal: Vec3::Y,
                depth: 4.0,
                material: 0
            };
            w * h
        ];
        let mut a = vec![Sample::default(); w * h];
        let mut b = a.clone();
        for i in 0..a.len() {
            let noise = if (i + i / w) % 2 == 0 { 0.16 } else { -0.16 };
            if i % w < w / 2 {
                a[i] = Sample {
                    mean: Vec3::new(0.5 + noise, 0.0, 0.0),
                    variance: 0.028,
                };
            } else {
                g[i].material = 1;
                a[i] = Sample {
                    mean: Vec3::new(0.0, 0.5 + noise, 0.0),
                    variance: 0.028,
                };
            }
        }
        for step in [1, 2, 4] {
            filter(&a, &mut b, &g, [w, h], step, 1);
            std::mem::swap(&mut a, &mut b);
        }
        let residual: f32 = a
            .iter()
            .enumerate()
            .map(|(i, a)| {
                if i % w < w / 2 {
                    assert_eq!(a.mean.y, 0.0);
                } else {
                    assert_eq!(a.mean.x, 0.0);
                }
                (a.mean.max_element() - 0.5).abs()
            })
            .sum::<f32>()
            / a.len() as f32;
        assert!(residual < 0.016, "{residual}");
    }
}
