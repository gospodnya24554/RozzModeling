//! Exact authored timestamp metadata for the two frozen stock-top loops.
//! A caller can select a key, not send time or a generic clip into skinning.
use super::{animation_times, Clip, HeldStockTopError};
use crate::stock_garment;
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum StockTopLoop {
    Walk,
    Run,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct StockTopKey {
    loop_kind: StockTopLoop,
    index: u8,
}

impl StockTopKey {
    pub(crate) fn loop_kind(self) -> StockTopLoop {
        self.loop_kind
    }

    pub(crate) fn index(self) -> usize {
        usize::from(self.index)
    }

    #[cfg(test)]
    pub(super) fn invalid_for_test(self) -> Self {
        Self {
            index: u8::MAX,
            ..self
        }
    }
}

pub(crate) struct StockTopGrid {
    loop_kind: StockTopLoop,
    times: Box<[f32]>,
    duration: f32,
}

impl StockTopLoop {
    pub(super) fn clip(self) -> Clip {
        match self {
            Self::Walk => Clip::Walk,
            Self::Run => Clip::Run,
        }
    }

    pub(crate) fn grid(self) -> Result<&'static StockTopGrid, HeldStockTopError> {
        // One fixed metadata allocation per clip, not per document/frame.
        // Retain only the timestamp list plus a separate cycle endpoint.
        static LOOPS: OnceLock<Result<[StockTopGrid; 2], HeldStockTopError>> = OnceLock::new();
        let grids = LOOPS
            .get_or_init(|| {
                let load = |kind: Self| {
                    let raw = animation_times(kind.clip(), stock_garment::FPS)
                        .map_err(|_| HeldStockTopError::Profile)?;
                    StockTopGrid::validate(kind, raw)
                };
                Ok([load(Self::Walk)?, load(Self::Run)?])
            })
            .as_ref()
            .map_err(|&e| e)?;
        Ok(match self {
            Self::Walk => &grids[0],
            Self::Run => &grids[1],
        })
    }
}

impl StockTopGrid {
    fn validate(loop_kind: StockTopLoop, mut raw: Vec<f32>) -> Result<Self, HeldStockTopError> {
        let playable = match loop_kind {
            StockTopLoop::Walk => 69,
            StockTopLoop::Run => 46,
        };
        if raw.len() != playable + 1
            || raw[0].to_bits() != 0
            || raw.last().map(|t| t.to_bits()) != Some(loop_kind.clip().duration().to_bits())
            || raw.iter().any(|t| !t.is_finite())
            || raw.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(HeldStockTopError::Profile);
        }
        let duration = raw.pop().ok_or(HeldStockTopError::Profile)?;
        Ok(Self {
            loop_kind,
            times: raw.into_boxed_slice(),
            duration,
        })
    }

    pub(crate) fn times(&self) -> &[f32] {
        &self.times
    }

    pub(crate) fn duration(&self) -> f32 {
        self.duration
    }

    pub(crate) fn key(&self, index: usize) -> Option<StockTopKey> {
        self.times().get(index)?;
        Some(StockTopKey {
            loop_kind: self.loop_kind,
            index: u8::try_from(index).ok()?,
        })
    }

    /// Chooses the preceding authored key from a phase already in this
    /// cycle. Rejects raw out-of-cycle values; the editor owns wrap and clock.
    pub(crate) fn key_at_phase(&self, phase: f64) -> Option<StockTopKey> {
        if !(0.0..f64::from(self.duration())).contains(&phase) {
            return None;
        }
        self.key(
            self.times()
                .partition_point(|&t| f64::from(t) <= phase)
                .checked_sub(1)?,
        )
    }

    pub(super) fn seconds_for(&self, key: StockTopKey) -> Result<f32, HeldStockTopError> {
        if key.loop_kind() != self.loop_kind {
            return Err(HeldStockTopError::Key);
        }
        self.times()
            .get(key.index())
            .copied()
            .ok_or(HeldStockTopError::Key)
    }
}

#[cfg(test)]
#[path = "rig_stock_top_grid_tests.rs"]
mod tests;
