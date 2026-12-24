//! A foreground dwell on completely submitted indexed views. No worker clock.
use crate::{
    indexed_tiles::view::{Demand, IndexedViewer},
    Result,
};
use std::time::{Duration, Instant};

const DWELL: Duration = Duration::from_secs(1);

#[derive(Clone, Copy)]
enum Phase {
    Dwell { shown: Demand, until: Instant },
    Loading,
}

pub(super) struct Playback {
    enabled: bool,
    phase: Option<Phase>,
}

impl Playback {
    pub(super) fn new(enabled: bool) -> Self {
        Self {
            enabled,
            phase: None,
        }
    }

    pub(super) fn enabled(&self) -> bool {
        self.enabled
    }

    pub(super) fn playing(&self) -> bool {
        self.phase.is_some()
    }

    pub(super) fn deadline(&self) -> Option<Instant> {
        match self.phase {
            Some(Phase::Dwell { until, .. }) => Some(until),
            _ => None,
        }
    }

    pub(super) fn pause(&mut self) -> bool {
        // Do not manipulate the viewer's selected job. A dispatched visit can
        // finish once; making it unpresentable would also orphan its one
        // retained backing world needed by ordinary navigation and orbit.
        self.phase.take().is_some()
    }

    pub(super) fn has_next(viewer: &IndexedViewer, shown: Demand) -> bool {
        viewer
            .visit_count()
            .is_some_and(|count| shown.visit + 1 < count)
    }

    fn presented_next(viewer: &IndexedViewer) -> Option<Demand> {
        if viewer.pending() || !viewer.is_open() || viewer.error().is_some() {
            return None;
        }
        let current = viewer.current()?.demand;
        Self::has_next(viewer, current).then_some(current)
    }

    fn arm(&mut self, shown: Demand, now: Instant) {
        self.phase = now
            .checked_add(DWELL)
            .map(|until| Phase::Dwell { shown, until });
    }

    pub(super) fn toggle(
        &mut self,
        viewer: &IndexedViewer,
        stable_pump: Option<Demand>,
        now: Instant,
    ) -> bool {
        if !self.enabled {
            return false;
        }
        if self.pause() {
            return true;
        }
        let Some(shown) = Self::presented_next(viewer).filter(|s| Some(*s) == stable_pump) else {
            // No queued auto-start on opening, a stale pump or a pending visit.
            return false;
        };
        self.arm(shown, now);
        self.playing()
    }

    pub(super) fn tick(
        &mut self,
        viewer: &mut IndexedViewer,
        focused: bool,
        now: Instant,
    ) -> Result<bool> {
        if !focused || !viewer.is_open() || viewer.error().is_some() {
            return Ok(self.pause());
        }
        let Some(Phase::Dwell { shown, until }) = self.phase else {
            return Ok(false);
        };
        // Losing the displayed generation/demand exhausts this timer; don't
        // start a visit belonging to a newer or manually selected frame.
        if Self::presented_next(viewer) != Some(shown) {
            return Ok(self.pause());
        }
        if now < until {
            return Ok(false);
        }
        if viewer.request(shown.visit + 1)? {
            self.phase = Some(Phase::Loading);
            return Ok(true);
        }
        Ok(self.pause())
    }

    /// Return whether the prospective candidate HUD needs a refresh after
    /// the pump (for example it lost focus while being submitted).
    pub(super) fn presented(
        &mut self,
        viewer: &IndexedViewer,
        focused: bool,
        now: Instant,
    ) -> bool {
        let had_playing_hud = self.playing()
            && viewer
                .current()
                .is_some_and(|frame| Self::has_next(viewer, frame.demand));
        if !focused {
            self.pause();
        } else if matches!(self.phase, Some(Phase::Loading)) {
            if let Some(shown) = Self::presented_next(viewer) {
                // Start from display success, not dispatch, worker completion,
                // or an old deadline. Never accumulate a catch-up backlog.
                self.arm(shown, now);
            } else {
                self.pause(); // last visit or terminal
            }
        }
        had_playing_hud != self.playing()
    }
}
