//! Private RZU1 descriptor for the single native stock_athletic_top_uv_v1 view.
//! Bind vertices/skin are exclusively the existing RZV1. This view map is
//! not a texture importer, attachment, serialized scene mode or mesh mutator.
use super::{crc32, triangle, u16_at, u32_at, Garment, PAYLOAD_CRC, TRIANGLES, VERTICES};
#[cfg(any(feature = "desktop", test))]
use crate::scene::Vertex;
#[cfg(any(feature = "desktop", test))]
use glam::Vec3;

const N: usize = 64;
pub(super) const ALIASES: usize = 40;
pub(super) const VIEW_VERTICES: usize = VERTICES + ALIASES;
const HEADER: usize = 24;
const ALIAS_START: usize = HEADER + VIEW_VERTICES * 8;
const INDEX_START: usize = ALIAS_START + ALIASES * 2;
const LENGTH: usize = INDEX_START + TRIANGLES * 6;
static BYTES: &[u8; LENGTH] = include_bytes!("../assets/stock-athletic-top.rzu");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AtlasFault {
    Length,
    Header,
    Canonical,
    Checksum,
    Uv,
    Alias,
    Topology,
    #[cfg(any(feature = "desktop", test))]
    Pose,
}

#[derive(Clone, Copy)]
pub(super) struct Atlas<'a> {
    uv_words: &'a [u8],
    alias_words: &'a [u8],
    corners: &'a [u8],
}

pub(super) fn stock_atlas(asset: Garment<'static>) -> Result<Atlas<'static>, AtlasFault> {
    Atlas::decode(asset, BYTES)
}

impl<'a> Atlas<'a> {
    fn decode(asset: Garment<'_>, bytes: &'a [u8]) -> Result<Self, AtlasFault> {
        if bytes.len() != LENGTH {
            return Err(AtlasFault::Length);
        }
        if &bytes[..4] != b"RZU1"
            || [N, VERTICES, TRIANGLES, VIEW_VERTICES, ALIASES, CHARTS.len()]
                .into_iter()
                .enumerate()
                .any(|(i, n)| usize::from(u16_at(bytes, 4 + 2 * i)) != n)
        {
            return Err(AtlasFault::Header);
        }
        if u32_at(bytes, 16) != PAYLOAD_CRC {
            return Err(AtlasFault::Canonical);
        }
        if u32_at(bytes, 20) != crc32(&bytes[HEADER..]) {
            return Err(AtlasFault::Checksum);
        }
        let atlas = Self {
            uv_words: &bytes[HEADER..ALIAS_START],
            alias_words: &bytes[ALIAS_START..INDEX_START],
            corners: &bytes[INDEX_START..],
        };
        atlas.validate_exact(asset)?;
        Ok(atlas)
    }

    pub(super) fn uv(&self, view: u16) -> Option<[f32; 2]> {
        let at = usize::from(view) * 8;
        let row = self.uv_words.get(at..at + 8)?;
        Some([
            f32::from_bits(u32_at(row, 0)),
            f32::from_bits(u32_at(row, 4)),
        ])
    }

    pub(super) fn canonical_source(&self, view: u16) -> Option<u16> {
        let i = usize::from(view);
        if i < VERTICES {
            return Some(view);
        }
        let at = (i - VERTICES) * 2;
        self.alias_words.get(at..at + 2).map(|b| u16_at(b, 0))
    }

    pub(super) fn view_triangles(&self) -> impl ExactSizeIterator<Item = [u16; 3]> + '_ {
        self.corners.as_chunks::<6>().0.iter().map(triangle)
    }

    pub(super) fn uv_bytes(&self) -> &'a [u8] {
        self.uv_words
    }

    pub(super) fn triangle_bytes(&self) -> &'a [u8] {
        self.corners
    }

    fn validate_exact(&self, asset: Garment<'_>) -> Result<(), AtlasFault> {
        let mut view = self.view_triangles();
        let mut canon = asset.triangles();
        // CRC detects transit corruption, not authorization. Independently
        // compare every UV word, alias and ordered corner against a simple
        // const panel/port model and the actual frozen canonical RZV.
        for chart in CHARTS {
            for row in 0..chart.rows {
                for col in 0..chart.cols {
                    let (i, src) = chart.ids(row, col);
                    if self.canonical_source(i) != Some(src) {
                        return Err(AtlasFault::Alias);
                    }
                    if self.uv(i).map(|p| p.map(f32::to_bits)) != Some(chart.uv_words(row, col)) {
                        return Err(AtlasFault::Uv);
                    }
                }
            }
            for row in 0..(chart.rows - 1) {
                for col in 0..(chart.cols - 1) {
                    let a = chart.ids(row, col);
                    let b = chart.ids(row, col + 1);
                    let c = chart.ids(row + 1, col);
                    let d = chart.ids(row + 1, col + 1);
                    for mut triple in [[a, b, d], [a, d, c]] {
                        if chart.rear {
                            triple.reverse();
                        }
                        if canon.next() != Some(triple.map(|(_, src)| src)) {
                            return Err(AtlasFault::Canonical);
                        }
                        if view.next() != Some(triple.map(|(i, _)| i)) {
                            return Err(AtlasFault::Topology);
                        }
                    }
                }
            }
        }
        if canon.next().is_some() || view.next().is_some() {
            return Err(AtlasFault::Topology);
        }
        Ok(())
    }

    /// Stage exactly 40 display copies from one already-checked canonical
    /// posed body of cloth. Preserve original P/N bits, do not skin/recompute,
    /// and never take a mutable live world/mesh or canonical vertex buffer.
    #[cfg(any(feature = "desktop", test))]
    pub(super) fn stage_alias_vertices(
        &self,
        canonical: &[Vertex],
    ) -> Result<[Vertex; ALIASES], AtlasFault> {
        if canonical.len() != VERTICES {
            return Err(AtlasFault::Pose);
        }
        let mut staged = [Vertex {
            position: Vec3::ZERO,
            normal: Vec3::Y,
        }; ALIASES];
        for (i, out) in staged.iter_mut().enumerate() {
            let j = self
                .canonical_source((VERTICES + i) as u16)
                .ok_or(AtlasFault::Alias)?;
            let p = canonical.get(usize::from(j)).ok_or(AtlasFault::Alias)?;
            if !p.position.is_finite() || !p.normal.is_finite() {
                return Err(AtlasFault::Pose);
            }
            *out = *p;
        }
        Ok(staged)
    }
}

#[derive(Clone, Copy)]
enum Source {
    Panel {
        base: u16,
    },
    Bridge {
        front: [u16; 6],
        inner: u16,
        alias: u16,
    },
}

#[derive(Clone, Copy)]
struct Chart {
    source: Source,
    rect: [u16; 4],
    rows: u16,
    cols: u16,
    rear: bool,
}

impl Chart {
    const fn panel(base: u16, rect: [u16; 4], rear: bool) -> Self {
        Self {
            source: Source::Panel { base },
            rect,
            rows: 21,
            cols: 25,
            rear,
        }
    }

    const fn bridge(
        front: [u16; 6],
        inner: u16,
        alias: u16,
        rows: u16,
        cols: u16,
        rect: [u16; 4],
    ) -> Self {
        Self {
            source: Source::Bridge {
                front,
                inner,
                alias,
            },
            rect,
            rows,
            cols,
            rear: false,
        }
    }

    fn ids(self, row: u16, col: u16) -> (u16, u16) {
        match self.source {
            Source::Panel { base } => {
                let id = base + row * self.cols + col;
                (id, id)
            }
            Source::Bridge {
                front,
                inner,
                alias,
            } => {
                if row == 0 {
                    (alias + col, front[usize::from(col)])
                } else if row + 1 == self.rows {
                    (alias + self.cols + col, front[usize::from(col)] + 525)
                } else {
                    let id = inner + (row - 1) * self.cols + col;
                    (id, id)
                }
            }
        }
    }

    fn uv_words(self, row: u16, col: u16) -> [u32; 2] {
        let [x0, x1, y0, y1] = self.rect;
        let c = if self.rear { self.cols - 1 - col } else { col };
        [
            texel_word(x0, x1, c, self.cols - 1),
            texel_word(y0, y1, self.rows - 1 - row, self.rows - 1),
        ]
    }
}

fn texel_word(a: u16, b: u16, i: u16, steps: u16) -> u32 {
    // Exact integer rational numerator, then one f64 division and one f32
    // rounding, to a texel center-bounded chart. No float grid drift.
    let numerator = u32::from(2 * a + 1) * u32::from(steps) + 2 * u32::from(b - a) * u32::from(i);
    let denominator = (2 * N) as u32 * u32::from(steps);
    ((f64::from(numerator) / f64::from(denominator)) as f32).to_bits()
}

const CHARTS: [Chart; 6] = [
    Chart::panel(0, [3, 28, 3, 40], false),
    Chart::panel(525, [35, 60, 3, 40], true),
    Chart::bridge([0, 25, 50, 75, 100, 125], 1050, 1118, 5, 6, [3, 13, 47, 60]),
    Chart::bridge(
        [149, 124, 99, 74, 49, 24],
        1068,
        1130,
        5,
        6,
        [18, 28, 47, 60],
    ),
    Chart::bridge(
        [501, 502, 503, 504, 0, 0],
        1086,
        1142,
        6,
        4,
        [34, 44, 47, 60],
    ),
    Chart::bridge(
        [520, 521, 522, 523, 0, 0],
        1102,
        1150,
        6,
        4,
        [49, 59, 47, 60],
    ),
];

#[cfg(test)]
#[path = "stock_garment_uv_tests.rs"]
mod tests;
