//! Separate native viewer command: never turn offscreen timing into native FPS.
use crate::Result;

#[cfg(all(
    feature = "gpu",
    feature = "desktop",
    any(windows, target_os = "linux")
))]
pub(crate) use active::valid_size;

#[cfg(all(
    feature = "gpu",
    feature = "desktop",
    any(windows, target_os = "linux")
))]
pub(crate) fn run(args: &[String]) -> Result<String> {
    active::run(args)
}

#[cfg(not(all(
    feature = "gpu",
    feature = "desktop",
    any(windows, target_os = "linux")
)))]
pub(crate) fn run(_: &[String]) -> Result<String> {
    Err(crate::error(
        "gpu_surface_disabled",
        "window-gpu",
        "requires desktop and gpu features on Windows or Linux X11",
    ))
}

#[cfg(all(
    feature = "gpu",
    feature = "desktop",
    any(windows, target_os = "linux")
))]
mod active {
    use crate::{
        error, geometry,
        gpu::{
            surface::{Frame, Native},
            Prepared,
        },
        ms, output, read_json,
        scene::{Scene, MAX_SCENE_BYTES},
        Result,
    };
    use serde_json::{json, Value};
    use std::{
        collections::BTreeSet,
        path::Path,
        thread,
        time::{Duration, Instant},
    };

    pub(crate) fn valid_size([w, h]: [u32; 2]) -> bool {
        (1..=4096).contains(&w)
            && (1..=4096).contains(&h)
            && u64::from(w) * u64::from(h) <= 1920 * 1080
    }

    struct Args<'a> {
        scene: &'a Path,
        extent: [u32; 2],
        frames: Option<usize>,
        warmup: usize,
    }

    impl<'a> Args<'a> {
        fn parse(args: &'a [String]) -> Result<Self> {
            let mut rows = args.iter().map(String::as_str);
            let mut seen = BTreeSet::new();
            let mut scene = None;
            let mut extent = [1280, 720];
            let mut frames = None;
            let mut warmup = None;
            while let Some(flag) = rows.next() {
                if !matches!(
                    flag,
                    "--scene" | "--width" | "--height" | "--frames" | "--warmup"
                ) || !seen.insert(flag)
                {
                    return Err(error(
                        "usage",
                        flag,
                        "unknown or duplicate native GPU viewer option",
                    ));
                }
                let value = rows
                    .next()
                    .filter(|v| !v.is_empty() && !v.starts_with("--"))
                    .ok_or_else(|| error("usage", flag, "expected option value"))?;
                let count = |lo, hi| {
                    value
                        .parse::<usize>()
                        .ok()
                        .filter(|n| (lo..=hi).contains(n))
                        .ok_or_else(|| {
                            error("usage", flag, format!("expected an integer in {lo}..={hi}"))
                        })
                };
                match flag {
                    "--scene" => scene = Some(Path::new(value)),
                    "--width" => extent[0] = count(1, 4096)? as u32,
                    "--height" => extent[1] = count(1, 4096)? as u32,
                    "--frames" => frames = Some(count(2, 600)?),
                    "--warmup" => warmup = Some(count(0, 240)?),
                    _ => unreachable!(),
                }
            }
            if !valid_size(extent) {
                return Err(error(
                    "usage",
                    "frame",
                    "native GPU viewer accepts at most 2073600 pixels",
                ));
            }
            if warmup.is_some() && frames.is_none() {
                return Err(error(
                    "usage",
                    "--warmup",
                    "warmup requires a bounded --frames run",
                ));
            }
            Ok(Self {
                scene: scene
                    .ok_or_else(|| error("usage", "--scene", "provide a native scene file"))?,
                extent,
                frames,
                warmup: if frames.is_some() {
                    warmup.unwrap_or(30)
                } else {
                    0
                },
            })
        }
    }

    #[derive(Default)]
    struct Metrics {
        first: Option<Instant>,
        previous: Option<Instant>,
        gaps: Vec<Duration>,
        acquire: Vec<Duration>,
        submit_and_present: Vec<Duration>,
    }

    impl Metrics {
        fn new(frames: usize) -> Self {
            Self {
                gaps: Vec::with_capacity(frames.saturating_sub(1)),
                acquire: Vec::with_capacity(frames),
                submit_and_present: Vec::with_capacity(frames),
                ..Self::default()
            }
        }

        fn push(&mut self, time: Instant, acquire: Duration, submit_and_present: Duration) {
            self.first.get_or_insert(time);
            if let Some(previous) = self.previous.replace(time) {
                self.gaps.push(time - previous);
            }
            self.acquire.push(acquire);
            self.submit_and_present.push(submit_and_present);
        }

        fn summary(mut self) -> Option<Value> {
            let elapsed = (self.previous? - self.first?).as_secs_f64();
            if elapsed <= 0.0 || self.gaps.len() + 1 != self.acquire.len() || self.gaps.is_empty() {
                return None;
            }
            let stats = |samples: &mut [Duration]| {
                samples.sort_unstable();
                let pct = |p: usize| ms(samples[(samples.len() * p).div_ceil(100) - 1]);
                json!({"p50":pct(50), "p95":pct(95), "p99":pct(99), "max":pct(100)})
            };
            Some(json!({
                "measurement": "native FIFO queue-present return intervals; not compositor scanout",
                "measured_presents": self.acquire.len(),
                "sample_intervals": self.gaps.len(),
                "elapsed_seconds": elapsed,
                "present_queue_fps": self.gaps.len() as f64 / elapsed,
                "frame_gap_ms": stats(&mut self.gaps),
                "acquire_ms": stats(&mut self.acquire),
                "submit_and_present_call_ms": stats(&mut self.submit_and_present),
            }))
        }
    }

    fn incomplete(why: &str) -> crate::SceneError {
        error("gpu_surface_incomplete", "frame", why)
    }

    pub(super) fn run(args: &[String]) -> Result<String> {
        let options = Args::parse(args)?;
        let starting_rss = output::rss_bytes();
        let startup = Instant::now();
        let scene = Scene::parse(&read_json(options.scene, MAX_SCENE_BYTES)?)?;
        scene.require_no_stock_top()?;
        scene.require_no_authored_rig_pose()?;
        let geometry_start = Instant::now();
        let (world, rows) = if scene.trace_media.is_some() {
            let (w, r) = scene.generate_for_system_trace()?;
            (w, Some(r))
        } else {
            (scene.generate()?, None)
        };
        let generation_ms = ms(geometry_start.elapsed());
        let prepared = match rows {
            Some(r) => Prepared::authored(&world, &scene, |row| r.iter().position(|&i| i == row)),
            None => Prepared::new(&world),
        }
        .map_err(|why| error("gpu_surface_upload", "scene", why))?;
        drop(scene);
        let geometry = geometry(&world);
        let (home, light) = (world.camera, world.light);
        let mut camera = home;
        let mut native = Native::new(options.extent, options.frames.is_some())?;
        let upload = Instant::now();
        native.upload(prepared)?;
        let upload_ms = ms(upload.elapsed());
        drop(world);
        let uploaded_rss = output::rss_bytes();
        let startup_ms = ms(startup.elapsed());
        let mut warm_rss = None;
        let mut warmup_ms = None;
        let mut successes = 0u64;
        let metrics = if let Some(count) = options.frames {
            let warmup = Instant::now();
            let mut skipped = 0;
            while successes < options.warmup as u64 {
                match native.frame(&mut camera, &home, &light)? {
                    Frame::Closed => return Err(incomplete("closed before warmup completed")),
                    Frame::Presented { .. } => successes += 1,
                    Frame::Skipped => {
                        skipped += 1;
                        if skipped >= 60 || warmup.elapsed() > Duration::from_secs(8) {
                            return Err(incomplete("native surface did not complete warmup"));
                        }
                        thread::sleep(Duration::from_millis(8));
                    }
                }
            }
            native.wait()?;
            warmup_ms = Some(ms(warmup.elapsed()));
            warm_rss = output::rss_bytes();
            let reconfig_before = native.usage().2;
            let mut metrics = Metrics::new(count);
            for _ in 0..count {
                match native.frame(&mut camera, &home, &light)? {
                    Frame::Presented {
                        at,
                        acquire,
                        submit_and_present,
                    } => {
                        metrics.push(at, acquire, submit_and_present);
                        successes += 1;
                    }
                    Frame::Skipped => {
                        return Err(incomplete(
                            "native measurement was interrupted by a missed acquisition",
                        ))
                    }
                    Frame::Closed => {
                        return Err(incomplete("closed before all requested presents"))
                    }
                }
            }
            native.wait()?;
            if native.usage().2 != reconfig_before {
                return Err(incomplete(
                    "native surface was reconfigured during measurement",
                ));
            }
            metrics
                .summary()
                .ok_or_else(|| incomplete("no measurable steady present interval"))?
        } else {
            loop {
                match native.frame(&mut camera, &home, &light)? {
                    Frame::Closed => break,
                    Frame::Presented { .. } => successes = successes.saturating_add(1),
                    Frame::Skipped => thread::sleep(Duration::from_millis(8)),
                }
            }
            native.wait()?;
            Value::Null
        };
        let [w, h] = native.dimensions();
        let (adapter, software, format, latency) = native.profile();
        let (gpu_bytes, skipped, reconfigures) = native.usage();
        Ok(json!({
            "ok": true, "command": "window-gpu", "backend": "wgpu_surface",
            "os":std::env::consts::OS, "arch":std::env::consts::ARCH, "window_backend": native.label(),
            "width":w, "height":h, "geometry":geometry, "surface_format":format!("{format:?}"),
            "present_mode":"Fifo", "surface_desired_maximum_frame_latency":latency,
            "surface_color_space":"sRGB", "shadow_filter":"fixed_pcf", "samples_per_pixel":1,
            "monitor_refresh_hz":null, "physical_scanout_measured":false, "capture_readback":false,
            "adapter":adapter, "adapter_is_software":software,
            "startup_ms":startup_ms, "generation_ms":generation_ms, "upload_ms":upload_ms,
            "warmup_presents":options.warmup, "warmup_ms":warmup_ms, "successful_presents":successes,
            "skipped_attempts":skipped, "surface_reconfigurations":reconfigures,
            "logical_renderer_gpu_bytes":gpu_bytes, "swapchain_and_driver_memory_included":false,
            "process_rss_bytes":{"startup":starting_rss,"uploaded":uploaded_rss,
                                 "after_warmup":warm_rss,"after_run":output::rss_bytes()},
            "metrics":metrics
        }).to_string())
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn make(vals: &[&str]) -> Vec<String> {
            vals.iter().map(|s| (*s).into()).collect()
        }

        #[test]
        fn surface_viewer_arguments_have_explicit_scene_and_bounded_fixed_work() {
            let args = make(&[
                "--scene", "s.json", "--frames", "600", "--warmup", "0", "--width", "1920",
                "--height", "1080",
            ]);
            let parsed = Args::parse(&args).unwrap();
            assert_eq!(parsed.frames, Some(600));
            assert_eq!(parsed.warmup, 0);
            assert_eq!(parsed.extent, [1920, 1080]);
            for args in [
                &["--frames", "7"][..],
                &["--scene", "s.json", "--frames", "601"],
                &["--scene", "s.json", "--frames", "1"],
                &["--scene", "s.json", "--warmup", "3"],
                &["--scene", "s.json", "--width", "1921", "--height", "1080"],
                &["--scene", "s.json", "--script", "nope"],
                &["--scene", "s.json", "--scene", "bad.json"],
            ] {
                assert_eq!(
                    Args::parse(&make(args)).err().unwrap().code,
                    "usage",
                    "{args:?}"
                );
            }
        }

        #[test]
        fn surface_queue_rate_uses_only_complete_inter_present_intervals() {
            assert!(Metrics::new(0).summary().is_none());
            let start = Instant::now();
            let mut m = Metrics::new(4);
            for t in [10, 26, 44, 80] {
                m.push(
                    start + Duration::from_millis(t),
                    Duration::from_millis(7),
                    Duration::from_millis(2),
                );
            }
            let r = m.summary().unwrap();
            assert_eq!(r["sample_intervals"], 3);
            assert_eq!(r["measured_presents"], 4);
            assert_eq!(r["frame_gap_ms"]["p50"], 18.0);
            assert_eq!(r["frame_gap_ms"]["p95"], 36.0);
            assert_eq!(r["acquire_ms"]["p95"], 7.0);
            assert!((r["present_queue_fps"].as_f64().unwrap() - 3.0 / 0.07).abs() < 1e-10);
        }
    }
}
