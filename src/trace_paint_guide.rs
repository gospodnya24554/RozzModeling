//! Per-pixel evidence for the opt-in opaque mapped denoiser.
//! The raw renderer and the unpainted denoiser do not collect this state.
use super::{Hit, Surface};
use crate::{scene, texture};
use glam::DVec2;

const CELL_BITS: u32 = 18;
const BARY_MARGIN: f32 = 2e-4;
const MIN_CELL_MARGIN: f64 = 0.002;
// Stay well below an imprecise or saturating float-to-integer conversion.
const MAX_ABS_CELL: f64 = (1 << 20) as f64;

pub(super) const MAPPED: u32 = 1 << 29;
const PLAIN_COMPANION: u32 = 1 << 30;
const _: () = assert!(scene::MAX_MESHES <= 1 << (29 - CELL_BITS));
// Textures > 512x512 fold upper texel bits into the 18-bit denoiser guide key so
// Guide stays 20 bytes while GPU/scene budgets support full 2K (2048x2048) maps.
const CELL_MASK: u32 = (1 << CELL_BITS) - 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Cell {
    abs: [i32; 2],
    logical: u32,
}

impl Cell {
    pub(super) fn refined(
        hit: &Hit,
        uv: DVec2,
        chart: [DVec2; 3],
        samples: [Option<(&texture::Pixels, usize)>; 3],
    ) -> Option<Self> {
        let mut common = [1_usize, 1];
        let mut first = None;
        let mut coincident = true;
        for (pixels, texel) in samples.into_iter().flatten() {
            let extent = pixels.extent();
            let cell = Self::checked(hit, uv, chart, pixels, texel)?;
            if let Some((_, initial)) = first {
                coincident &= initial == extent;
            } else {
                first = Some((cell, extent));
            }
            for (size, width) in common.iter_mut().zip(extent) {
                let (mut a, mut b) = (*size, width);
                while b != 0 {
                    (a, b) = (b, a % b);
                }
                *size = (*size / a).checked_mul(width)?;
            }
        }
        let (cell, _) = first?;
        if coincident {
            // Same grid: keep the exact historical key for nearest bindings.
            return Some(cell);
        }
        // An LCM refinement includes every nearest boundary. An oversized
        // or poorly conditioned chart is deliberately left unfiltered.
        if common[0].checked_mul(common[1])? > texture::MAX_ONE {
            return None;
        }
        Self::grid(hit, uv, chart, common)
    }

    /// Require a stable interior in both the actual repeat lookup and the
    /// unwrapped chart. This rejects seams, very large coordinates, and
    /// poorly conditioned charts instead of folding a doubtful index.
    pub(super) fn checked(
        hit: &Hit,
        uv: DVec2,
        chart: [DVec2; 3],
        pixels: &texture::Pixels,
        offset: usize,
    ) -> Option<Self> {
        let cell = Self::grid(hit, uv, chart, pixels.extent())?;
        (cell.logical as usize == pixels.logical_texel(offset)).then_some(cell)
    }

    fn grid(hit: &Hit, uv: DVec2, chart: [DVec2; 3], extent: [usize; 2]) -> Option<Self> {
        if !(hit.t.is_finite()
            && hit.t > 1e-5
            && hit.u > BARY_MARGIN
            && hit.v > BARY_MARGIN
            && 1. - hit.u - hit.v > BARY_MARGIN)
        {
            return None;
        }
        let [w, h] = extent.map(|n| n as i32);
        let size = DVec2::new(f64::from(w), f64::from(h));
        let scaled = uv * size;
        if !scaled.is_finite() || scaled.abs().max_element() > MAX_ABS_CELL {
            return None;
        }
        let [a, b, c] = chart;
        let span = ((a.max(b).max(c) - a.min(b).min(c)) * size).max_element();
        let margin = MIN_CELL_MARGIN + 64. * f64::from(f32::EPSILON) * span;
        let floor = scaled.floor();
        let f = scaled - floor;
        if f.min_element() <= margin || f.max_element() >= 1. - margin {
            return None;
        }
        let [x, y] = [floor.x as i32, floor.y as i32];
        let logical = (y.rem_euclid(h) * w + x.rem_euclid(w)) as u32;
        Some(Self {
            abs: [x, y],
            logical,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Primary {
    triangle: usize,
    material: u32,
    cell: Cell,
}
impl Primary {
    pub(super) fn new(triangle: usize, material: u32, cell: Cell) -> Self {
        Self {
            triangle,
            material,
            cell,
        }
    }
    pub(super) fn plain(triangle: usize, material: u32) -> Self {
        Self {
            triangle,
            material: material | PLAIN_COMPANION,
            cell: Cell {
                abs: [0; 2],
                logical: 0,
            },
        }
    }
    pub(super) fn label(self) -> u32 {
        let folded = (self.cell.logical ^ (self.cell.logical >> CELL_BITS)) & CELL_MASK;
        MAPPED
            | (self.material & PLAIN_COMPANION)
            | ((self.material & !PLAIN_COMPANION) << CELL_BITS)
            | folded
    }
}

pub(super) const GLOSS_LIMIT: f32 = 0.10;

pub(super) trait Observe {
    const ENABLED: bool;

    fn wants_primary(&self) -> bool {
        false
    }
    fn primary(&mut self, _: Option<Primary>) {}
    fn secondary_paint(&mut self) {}
}
impl Observe for () {
    const ENABLED: bool = false;
}

#[derive(Clone, Copy, Default)]
pub(super) struct Coverage {
    primary: Option<Primary>,
    frozen: bool,
}

impl Coverage {
    pub(super) fn approved(self) -> Option<Primary> {
        if self.frozen {
            None
        } else {
            self.primary
        }
    }
}
impl Observe for Coverage {
    const ENABLED: bool = true;

    fn wants_primary(&self) -> bool {
        !self.frozen
    }
    fn primary(&mut self, primary: Option<Primary>) {
        if primary.is_none() || self.primary.is_some_and(|p| Some(p) != primary) {
            self.frozen = true;
        }
        self.primary = primary;
    }
    fn secondary_paint(&mut self) {
        self.frozen = true;
    }
}

/// High gloss is based on the actually mapped roughness, not its authored
/// scalar before sampling. A doubtful primary is never a neighbor.
pub(super) fn primary_at(
    triangle: usize,
    material: u32,
    shaded: Surface,
    cell: Option<Cell>,
) -> Option<Primary> {
    if shaded.alpha >= GLOSS_LIMIT {
        cell.map(|cell| Primary::new(triangle, material, cell))
    } else {
        None
    }
}
