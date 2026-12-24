//! One immutable packet of checked complete wire records, not an atlas cache.
use crate::{error, scene::Terrain, Result};

use super::super::{read_grid, HeightWindow, Source, BLOCK_BYTES, HEADER_BYTES, SAMPLES_PER_BLOCK};

const MAX_ROWS: usize = 2 * 16 + 3;
const MAX_COLS: usize = 2;
const MAX_RECORDS: usize = MAX_ROWS * MAX_COLS;

#[derive(Clone, Copy)]
struct Rect {
    col: usize,
    row: usize,
    cols: usize,
    rows: usize,
}

pub(super) struct CheckedRecords {
    rect: Rect,
    blocks: Box<[[u8; BLOCK_BYTES]]>,
}

impl CheckedRecords {
    fn get(&self, row: usize, col: usize) -> Option<&[u8; BLOCK_BYTES]> {
        let iz = row.checked_sub(self.rect.row)?;
        let ix = col.checked_sub(self.rect.col)?;
        if iz >= self.rect.rows || ix >= self.rect.cols {
            return None;
        }
        self.blocks.get(iz * self.rect.cols + ix)
    }

    pub(super) fn payload_bytes(&self) -> usize {
        size_of_val(self.blocks.as_ref())
    }

    pub(super) fn metadata_bytes(&self) -> usize {
        // Exact Rust storage for the rectangular addressing metadata and slice
        // descriptor; not allocator, vertex, renderer or process overhead.
        size_of_val(self)
    }

    #[cfg(all(test, feature = "desktop"))]
    pub(super) fn snapshot(&self) -> ([usize; 4], Vec<[u8; BLOCK_BYTES]>) {
        let Rect {
            row,
            col,
            rows,
            cols,
        } = self.rect;
        ([row, col, rows, cols], self.blocks.to_vec())
    }

    pub(super) fn load(
        source: &mut Source<'_>,
        terrain: &Terrain,
        origin_y: f32,
        acknowledged: Option<&Self>,
    ) -> Result<(HeightWindow, Self, usize)> {
        let grid = read_grid(source, terrain)?;
        let [x, z] = grid.relative;
        let [w, h] = grid.window;
        let first = x / SAMPLES_PER_BLOCK;
        let last = (x + w - 1) / SAMPLES_PER_BLOCK;
        let cols = last - first + 1;
        let count = h * cols;
        let budget = |why| error("atlas_view_budget", "--height-atlas", why);
        if h > MAX_ROWS || cols > MAX_COLS || count > MAX_RECORDS {
            return Err(budget("demand exceeds 70 viewport records"));
        }

        let mut blocks = Vec::new();
        blocks
            .try_reserve_exact(count)
            .map_err(|_| budget("could not reserve the bounded viewport records"))?;
        blocks.resize(count, [0; BLOCK_BYTES]);
        let mut candidate = Self {
            rect: Rect {
                col: first,
                row: z,
                cols,
                rows: h,
            },
            blocks: blocks.into_boxed_slice(),
        };
        let mut reused = 0;
        let mut samples = Vec::with_capacity(w * h);
        for (i, block) in candidate.blocks.iter_mut().enumerate() {
            let row = z + i / cols;
            let col = first + i % cols;
            if let Some(checked) = acknowledged.and_then(|last| last.get(row, col)) {
                *block = *checked;
                reused += 1;
            } else {
                let slot = (row as u64) * grid.blocks as u64 + col as u64;
                source.read(HEADER_BYTES as u64 + slot * BLOCK_BYTES as u64, block)?;
            }
            // Retest the full record from RAM on a hit as well. This shares the
            // same CRC, finite sample and padding discipline as old direct load.
            grid.append_samples(col, block, origin_y, &mut samples)?;
        }
        source.check()?;
        Ok((grid.height_window(terrain, samples), candidate, reused))
    }
}
