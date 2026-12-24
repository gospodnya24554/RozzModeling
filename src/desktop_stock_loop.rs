//! Clock for the stock owner's discrete, explicitly started Walk/Run samples.
//! No renderer, elapsed-time motion solve, platform timer or authored state.
use crate::rig::{HeldStockTopError, StockTopGrid, StockTopKey, StockTopLoop};
use std::time::{Duration, Instant};

const MIN_SAMPLE_INTERVAL: Duration = Duration::from_nanos(33_333_334);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum StockTransportAction {
    Play(StockTopLoop),
    Pause,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct StockTransportMode {
    epoch: u64,
    pub(super) clip: Option<StockTopLoop>,
}

struct Running {
    kind: StockTopLoop,
    start: Instant,
    last_evaluation: Option<Instant>,
}

#[derive(Default)]
pub(super) struct StockClock {
    running: Option<Running>,
    epoch: u64,
}

impl StockClock {
    pub(super) fn mode(&self) -> StockTransportMode {
        StockTransportMode {
            epoch: self.epoch,
            clip: self.running.as_ref().map(|r| r.kind),
        }
    }

    pub(super) fn start(
        &mut self,
        kind: StockTopLoop,
        now: Instant,
    ) -> Result<bool, HeldStockTopError> {
        if self.mode().clip == Some(kind) {
            return Ok(false);
        }
        kind.grid()?;
        self.epoch = self.epoch.wrapping_add(1);
        self.running = Some(Running {
            kind,
            start: now,
            last_evaluation: None,
        });
        Ok(true)
    }

    pub(super) fn pause(&mut self) -> bool {
        if self.running.take().is_none() {
            return false;
        }
        self.epoch = self.epoch.wrapping_add(1);
        true
    }

    pub(super) fn request(
        &mut self,
        now: Instant,
        displayed_key: Option<StockTopKey>,
    ) -> Result<Option<StockTopKey>, HeldStockTopError> {
        let Some(run) = self.running.as_mut() else {
            return Ok(None);
        };
        let elapsed = now
            .checked_duration_since(run.start)
            .ok_or(HeldStockTopError::Pose)?;
        if let Some(last) = run.last_evaluation {
            if now
                .checked_duration_since(last)
                .ok_or(HeldStockTopError::Pose)?
                < MIN_SAMPLE_INTERVAL
            {
                return Ok(None);
            }
        }
        let grid: &StockTopGrid = run.kind.grid()?;
        // This selects an opaque exact key only. Never forward elapsed time
        // into the pose evaluator or expose the duplicate closing index.
        let phase = elapsed.as_secs_f64().rem_euclid(f64::from(grid.duration()));
        let chosen = grid.key_at_phase(phase).ok_or(HeldStockTopError::Pose)?;
        if Some(chosen) == displayed_key {
            return Ok(None);
        }
        run.last_evaluation = Some(now);
        Ok(Some(chosen))
    }
}
