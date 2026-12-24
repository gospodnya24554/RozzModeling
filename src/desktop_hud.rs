//! Ordinary CPU editor telemetry. Only a distinct successfully submitted
//! scene raster gets a timestamp; the UI and memory sample timer get none.
use std::{
    collections::VecDeque,
    time::{Duration, Instant},
};

const MAX_TIMES: usize = 128;
const WINDOW: Duration = Duration::from_secs(2);
const IDLE: Duration = Duration::from_secs(1);
const RAM_PERIOD: Duration = Duration::from_secs(1);
const TEXT_PERIOD: Duration = Duration::from_millis(500);

#[derive(Default, Debug, PartialEq, Eq)]
pub(super) struct Readout {
    pub(super) memory: String,
    pub(super) pace: String,
    pub(super) detail: String,
}

#[derive(Default)]
pub(super) struct SceneMonitor {
    last_raster: Option<u64>,
    times: VecDeque<Instant>,
    idle_since: Option<Instant>,
    total: u64,
    pub(super) open: bool,
    memory_checked: Option<Instant>,
    pub(super) memory: Option<u64>,
    cpu_sample: Option<(Instant, Duration)>,
    pub(super) cpu_percent: Option<f64>,
    next_text: Option<Instant>,
    pub(super) readout: Readout,
}

impl SceneMonitor {
    /// Choose a real scene-work boundary before rendering or waiting. A long
    /// successful raster is not an idle interval, even on a very slow device.
    pub(super) fn activity(&mut self, now: Instant, rendering: bool) {
        if rendering {
            if self.settled(now) {
                self.times.clear();
            }
            self.idle_since = None;
        } else {
            self.idle_since.get_or_insert(now);
        }
    }

    fn settled(&self, now: Instant) -> bool {
        self.idle_since
            .is_some_and(|t| now.saturating_duration_since(t) >= IDLE)
    }

    pub(super) fn submitted(&mut self, now: Instant, raster: Option<u64>) {
        let Some(raster) = raster else { return };
        if self.last_raster == Some(raster) {
            return;
        }
        self.last_raster = Some(raster);
        self.total = self.total.saturating_add(1);
        // Intervals are attributed to their completion. Keep only the last
        // 2 s of completions and the one predecessor needed for their first
        // interval (even if it took longer than the whole window).
        while self.times.len() >= MAX_TIMES
            || self
                .times
                .get(1)
                .is_some_and(|t| now.saturating_duration_since(*t) > WINDOW)
        {
            self.times.pop_front();
        }
        self.times.push_back(now);
    }

    fn cadence(&self, now: Instant) -> Option<(f64, Duration)> {
        let last = *self.times.back()?;
        if self.settled(now) {
            return None;
        }
        // Sample at the latest completed submission, not the next render's
        // speculative completion time as the compositor presents this text.
        let mut times = self.times.iter().copied();
        let first = times.next()?;
        let mut prev = first;
        let mut worst = Duration::ZERO;
        let mut n = 0;
        for t in times {
            worst = worst.max(t.saturating_duration_since(prev));
            prev = t;
            n += 1;
        }
        let span = last.saturating_duration_since(first).as_secs_f64();
        (n > 0 && span > 0.).then(|| (f64::from(n) / span, worst))
    }

    /// The ordinary status line can reuse this snapshot even when the card is closed.
    pub(super) fn sample_memory(&mut self, now: Instant, read: impl FnOnce() -> Option<u64>) {
        if self
            .memory_checked
            .is_none_or(|t| now.saturating_duration_since(t) >= RAM_PERIOD)
        {
            self.memory = read();
            self.memory_checked = Some(now);
            self.sample_cpu(now);
        }
    }

    fn sample_cpu(&mut self, now: Instant) {
        let Some(cpu_time) = process_cpu_time() else {
            self.cpu_percent = None;
            return;
        };
        if let Some((prev_at, prev_cpu)) = self.cpu_sample {
            let wall = now.saturating_duration_since(prev_at).as_secs_f64();
            let used = cpu_time.saturating_sub(prev_cpu).as_secs_f64();
            let cores = std::thread::available_parallelism()
                .map(|n| n.get() as f64)
                .unwrap_or(1.0);
            if wall > 0.0 {
                self.cpu_percent = Some((100.0 * used / (wall * cores)).clamp(0.0, 100.0));
            }
        }
        self.cpu_sample = Some((now, cpu_time));
    }

    pub(super) fn due(&self, now: Instant) -> bool {
        self.open && self.next_text.is_none_or(|t| now >= t)
    }
    pub(super) fn deadline(&self) -> Option<Instant> {
        self.next_text.filter(|_| self.open)
    }
    pub(super) fn dismiss(&mut self) {
        self.open = false;
        self.next_text = None;
    }
    pub(super) fn toggle(&mut self) {
        if self.open {
            self.dismiss()
        } else {
            self.open = true
        }
    }
    /// Called only on F4 or a slow text deadline, never one allocation per scene frame.
    pub(super) fn refresh(&mut self, now: Instant) -> bool {
        if !self.due(now) {
            return false;
        }
        self.next_text = Some(now + TEXT_PERIOD);
        let memory = self.memory.map_or_else(
            || "unavailable".into(),
            |bytes| format!("{:.1} MiB", bytes as f64 / 1048576.),
        );
        let current = if cfg!(windows) {
            "Process working set"
        } else {
            "Process RSS"
        };
        let (pace, gap, load) = match self.cadence(now) {
            Some((rate, worst)) => {
                let pct = (worst.as_secs_f64() * 1000.0 / 16.6667 * 100.0).min(999.0);
                (
                    format!("{rate:.1}/s"),
                    format!("{:.1} ms", worst.as_secs_f64() * 1000.),
                    format!("{pct:.0}%"),
                )
            }
            None if !self.settled(now) && !self.times.is_empty() => {
                ("sampling".into(), "-".into(), "-".into())
            }
            None => ("idle".into(), "-".into(), "0%".into()),
        };
        let cpu = self
            .cpu_percent
            .map_or_else(|| "sampling".to_owned(), |pct| format!("{pct:.1}%"));
        let backend = if cfg!(feature = "gpu") { "wgpu" } else { "CPU" };
        let next = Readout {
            memory: format!("{current}: {memory}   CPU: {cpu}"),
            pace: format!("Scene submissions: {pace}   Backend: {backend}"),
            detail: format!("Worst gap: {gap}   Frame: {load}   Total: {}", self.total),
        };
        if next == self.readout {
            return false;
        }
        self.readout = next;
        true
    }
}

#[cfg(windows)]
fn process_cpu_time() -> Option<Duration> {
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct FileTime {
        low: u32,
        high: u32,
    }
    impl FileTime {
        fn ticks(self) -> u64 {
            (u64::from(self.high) << 32) | u64::from(self.low)
        }
    }
    extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn GetProcessTimes(
            process: *mut core::ffi::c_void,
            creation: *mut FileTime,
            exit: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
    }
    let (mut creation, mut exit, mut kernel, mut user) = (
        FileTime::default(),
        FileTime::default(),
        FileTime::default(),
        FileTime::default(),
    );
    // SAFETY: `GetCurrentProcess` returns a pseudo-handle; all out-pointers are valid locals.
    let ok = unsafe {
        GetProcessTimes(
            GetCurrentProcess(),
            &mut creation,
            &mut exit,
            &mut kernel,
            &mut user,
        )
    };
    if ok == 0 {
        return None;
    }
    // FILETIME ticks are 100-nanosecond intervals.
    let total_100ns = kernel.ticks().saturating_add(user.ticks());
    Some(Duration::from_nanos(total_100ns.saturating_mul(100)))
}

#[cfg(target_os = "linux")]
fn process_cpu_time() -> Option<Duration> {
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    let after_comm = stat.rsplit_once(')')?.1;
    let fields: Vec<&str> = after_comm.split_whitespace().collect();
    let utime: u64 = fields.get(11)?.parse().ok()?;
    let stime: u64 = fields.get(12)?.parse().ok()?;
    // Standard Linux USER_HZ is 100 ticks/sec.
    Some(Duration::from_millis(
        (utime.saturating_add(stime)).saturating_mul(10),
    ))
}

#[cfg(not(any(windows, target_os = "linux")))]
fn process_cpu_time() -> Option<Duration> {
    None
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_distinct_successful_scene_submissions_contribute() {
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let mut h = SceneMonitor::default();
        for (ms, raster) in [
            (0, Some(7)),
            (5, None),
            (16, Some(8)),
            (25, Some(8)),
            (32, Some(9)),
            (80, None),
            (132, Some(10)),
        ] {
            h.submitted(at(ms), raster);
        }
        let (rate, worst) = h.cadence(at(200)).unwrap();
        assert!((rate - 3. / 0.132).abs() < 1e-8);
        assert_eq!(worst, Duration::from_millis(100));
        assert_eq!(h.total, 4);
        h.activity(at(132), false);
        assert_eq!(h.cadence(at(1132)), None);
        h.activity(at(1400), true);
        h.submitted(at(1400), Some(11));
        assert_eq!(h.cadence(at(1400)), None);
        assert_eq!(h.total, 5);
    }

    #[test]
    fn a_long_render_is_not_idle_but_a_parked_editor_does_not_inflate_frame_gaps() {
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        let mut h = SceneMonitor::default();
        h.activity(at(0), true);
        h.submitted(at(0), Some(1));
        h.submitted(at(16), Some(2));
        // Another raster is continuously in flight, not an idle native wait.
        h.activity(at(17), true);
        h.submitted(at(1216), Some(3));
        let (rate, worst) = h.cadence(at(1220)).unwrap();
        assert!((rate - 2. / 1.216).abs() < 1e-8);
        assert_eq!(worst, Duration::from_millis(1200));
        h.submitted(at(4250), Some(4));
        let (rate, worst) = h.cadence(at(4250)).unwrap();
        assert!((rate - 1. / 3.034).abs() < 1e-8);
        assert_eq!(worst, Duration::from_millis(3034));
        // HUD refreshes while parked must not restart the idle timer.
        h.activity(at(4251), false);
        h.activity(at(5000), false);
        assert_eq!(h.cadence(at(5451)), None);
        h.activity(at(5451), true);
        h.submitted(at(5470), Some(5));
        assert_eq!(h.cadence(at(5470)), None);
        h.submitted(at(5490), Some(6));
        assert_eq!(h.cadence(at(5490)), Some((50., Duration::from_millis(20))));
        assert_eq!(h.total, 6);
    }

    #[test]
    fn memory_read_is_limited_and_failed_read_is_not_zero_or_a_stale_sample() {
        let mut h = SceneMonitor::default();
        let start = Instant::now();
        let mut calls = 0;
        h.sample_memory(start, || {
            calls += 1;
            Some(10 << 20)
        });
        for i in 0..1000 {
            h.sample_memory(start + Duration::from_millis(i), || {
                calls += 1;
                None
            });
        }
        assert_eq!((calls, h.memory), (1, Some(10 << 20)));
        h.sample_memory(start + Duration::from_secs(1), || {
            calls += 1;
            None
        });
        assert_eq!((calls, h.memory), (2, None));
        assert_eq!(h.deadline(), None);
        h.open = true;
        h.refresh(start + Duration::from_secs(1));
        assert_eq!(h.deadline(), Some(start + Duration::from_millis(1500)));
        assert!(h.readout.memory.contains("unavailable"));
        h.dismiss();
        assert_eq!(h.deadline(), None);
    }

    #[test]
    fn burst_storage_stays_bounded() {
        let start = Instant::now();
        let mut h = SceneMonitor::default();
        for i in 0..10000 {
            h.submitted(start + Duration::from_micros(i), Some(i));
        }
        assert!(h.times.len() <= MAX_TIMES);
        assert!(h.times.capacity() <= MAX_TIMES);
        let (rate, _) = h.cadence(start + Duration::from_millis(10)).unwrap();
        assert!((rate - 1e6).abs() < 0.001);
    }
}
