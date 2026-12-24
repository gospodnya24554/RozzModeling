//! Wall-clock playhead. Playback never advances during an idle/modal gap.
use std::time::Instant;

#[derive(Clone, Copy, Default)]
pub(super) struct Playback {
    clip: usize,
    seconds: f32,
    playing: bool,
    last_tick: Option<Instant>,
}
impl Playback {
    pub(super) fn clip_index(&self) -> usize {
        self.clip
    }
    pub(super) fn seconds(&self) -> f32 {
        self.seconds
    }
    pub(super) fn playing(&self) -> bool {
        self.playing
    }
    pub(super) fn toggle(&mut self, now: Instant) {
        self.playing = !self.playing;
        self.last_tick = self.playing.then_some(now);
    }
    pub(super) fn suspend(&mut self) {
        self.last_tick = None;
    }
    pub(super) fn pause(&mut self) {
        self.playing = false;
        self.suspend();
    }
    pub(super) fn seek(&mut self, position: f32, duration: f32) -> bool {
        if !duration.is_finite() || duration <= 0. || !position.is_finite() {
            return false;
        }
        let value = duration * position.clamp(0., 1.);
        let changed = self.seconds != value || self.playing;
        self.playing = false;
        self.last_tick = None;
        self.seconds = value;
        changed
    }
    pub(super) fn select_next(&mut self, direction: i32, count: usize) {
        self.clip = (self.clip as i32 + direction).rem_euclid(count as i32) as usize;
        self.seconds = 0.;
    }
    pub(super) fn advance(&mut self, now: Instant, duration: f32, enabled: bool) -> bool {
        if !enabled || !self.playing {
            self.last_tick = None;
            return false;
        }
        if !duration.is_finite() || duration <= 0. {
            return false;
        }
        let Some(previous) = self.last_tick else {
            self.last_tick = Some(now);
            return false;
        };
        let Some(delta) = now
            .checked_duration_since(previous)
            .filter(|dt| !dt.is_zero())
        else {
            return false;
        };
        self.last_tick = Some(now);
        let elapsed = delta.as_secs_f32();
        self.seconds = (self.seconds + elapsed).rem_euclid(duration);
        true
    }

    pub(super) fn advance_once(&mut self, now: Instant, duration: f32, enabled: bool) -> bool {
        if !enabled || !self.playing {
            self.suspend();
            return false;
        }
        if !duration.is_finite() || duration <= 0. {
            return false;
        }
        let Some(previous) = self.last_tick else {
            self.last_tick = Some(now);
            return false;
        };
        let Some(delta) = now
            .checked_duration_since(previous)
            .filter(|dt| !dt.is_zero())
        else {
            return false;
        };
        self.last_tick = Some(now);
        let elapsed = delta.as_secs_f32();
        let next = (self.seconds + elapsed).min(duration);
        let changed = self.seconds != next;
        self.seconds = next;
        if next == duration {
            self.pause();
        }
        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reversed_ticks_and_bad_duration_cannot_double_count_or_corrupt_a_pose() {
        for once in [false, true] {
            let t = Instant::now();
            let mut p = Playback::default();
            p.toggle(t);
            let f = if once {
                Playback::advance_once
            } else {
                Playback::advance
            };
            let tm = |ms| t + std::time::Duration::from_millis(ms);
            assert!(f(&mut p, tm(500), 3., true));
            assert!(!f(&mut p, tm(220), 3., true));
            assert!(!f(&mut p, tm(900), f32::NAN, true));
            assert!(!p.seek(f32::NAN, 3.));
            assert!(f(&mut p, tm(750), 3., true));
            assert_eq!(p.seconds(), 0.75);
        }
    }

    #[test]
    fn playback_advances_in_real_time_and_wraps() {
        let t = Instant::now();
        let mut p = Playback::default();
        p.seek(0.75, 2.0);
        p.toggle(t);
        assert!(p.advance(t + std::time::Duration::from_secs(1), 2.0, true));
        assert!((p.seconds() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn pausing_keeps_pose_unchanged_and_resumes_without_idle_time() {
        let t = Instant::now();
        let mut p = Playback::default();
        p.toggle(t);
        let sample = t + std::time::Duration::from_secs(1);
        assert!(p.advance(sample, 4., true));
        p.toggle(sample);
        let later = sample + std::time::Duration::from_secs(20);
        assert!(!p.advance(later, 4., true));
        assert_eq!(p.seconds(), 1.);
        p.toggle(later);
        assert!(p.advance(later + std::time::Duration::from_millis(250), 4., true));
        assert_eq!(p.seconds(), 1.25);
    }

    #[test]
    fn scrubbing_pauses_and_clamps_to_the_clip() {
        let mut p = Playback::default();
        p.toggle(Instant::now());
        assert!(p.seek(2., 3.));
        assert_eq!(p.seconds(), 3.);
        assert!(!p.playing());
        p.seek(-1., 3.);
        assert_eq!(p.seconds(), 0.);
    }

    #[test]
    fn clip_selection_wraps_and_resets_time() {
        let mut p = Playback::default();
        p.seek(0.5, 2.);
        p.select_next(-1, 4);
        assert_eq!(p.clip_index(), 3);
        assert_eq!(p.seconds(), 0.);
        p.select_next(1, 4);
        assert_eq!(p.clip_index(), 0);
    }
}
