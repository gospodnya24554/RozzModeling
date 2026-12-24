//! Real indexed worker and presenter; separate owned RGB capacities from native canvas and RSS.
use super::*;
use crate::{
    indexed_tiles::view::{FrameTransfer, Probe},
    indexed_window_tests::{all_native, mesh_words, rgba_crc, Archive},
    render::Renderer,
    scene::{Generated, Scene},
};
use std::{
    collections::BTreeSet,
    fs,
    path::PathBuf,
    sync::mpsc::{channel, sync_channel, Receiver, SyncSender},
    time::Duration,
};

const WAIT: Duration = Duration::from_secs(8);
const RGB_BYTES: usize = 921_600;
const NAV: [usize; 15] = [0, 1, 2, 3, 4, 5, 6, 7, 6, 5, 4, 3, 2, 1, 0];
const SMALL_PAIRS: [[usize; 2]; 4] = [[0, 1], [2, 3], [3, 7], [7, 11]];
const SMALL_CRC: [u32; 4] = [2170682669, 291727805, 2274199014, 3366363733];

struct Measure {
    current_ptr: usize,
    old_capacity: usize,
    canvas_capacity: usize,
    request_to_ready_ns: u128,
    idle_rgb_capacity: usize,
    transfer: FrameTransfer,
}

struct ObservedFrame {
    demand: Demand,
    depth: Vec<u32>,
    camera: crate::scene::Camera,
}

type BeforeReadyGate = (usize, SyncSender<Demand>, Receiver<()>);

fn open_worker(
    atlas: &Path,
    route: &Path,
    orbit: bool,
    native: Vec<Generated>,
    gate: Option<BeforeReadyGate>,
) -> (IndexedViewer, Receiver<ObservedFrame>) {
    let (rendered, observe) = channel();
    let hook = move |event: Probe<'_>| {
        match (&event, &gate) {
            (Probe::BeforeReady { demand }, Some((visit, block, release)))
                if demand.visit == *visit =>
            {
                block.send(*demand).unwrap();
                release.recv_timeout(WAIT).unwrap();
            }
            _ => {}
        }
        if let Probe::Rendered {
            demand,
            world,
            depth,
        } = event
        {
            assert_eq!(native[demand.visit].meshes.len(), world.meshes.len());
            for (expected, actual) in native[demand.visit].meshes.iter().zip(&world.meshes) {
                mesh_words(expected, actual);
            }
            rendered
                .send(ObservedFrame {
                    demand,
                    depth: depth.iter().map(|d| d.to_bits()).collect(),
                    camera: world.camera,
                })
                .unwrap();
        }
    };
    let viewer = if orbit {
        IndexedViewer::with_orbit_hook(atlas, route, hook)
    } else {
        IndexedViewer::with_hook(atlas, route, hook)
    }
    .unwrap();
    (viewer, observe)
}

fn make_oracle() -> Renderer {
    let mut native = Renderer::new();
    native.enable_replay_phases();
    native
}

// Run the actual offscreen composition + checked submit handoff. No X11 is
// synthesized. Depth copies only in the observer/oracle, outside renderer timings.
struct Replay {
    viewer: IndexedViewer,
    observed: Receiver<ObservedFrame>,
    oracle: Renderer,
    canvas: Vec<u32>,
    shown: Option<Demand>,
    playback: Playback,
}

impl Replay {
    fn open(atlas: &Path, route: &Path, orbit: bool, play: bool, native: &[Generated]) -> Self {
        let (viewer, observed) = open_worker(atlas, route, orbit, native.to_vec(), None);
        Self::with_worker(viewer, observed, play)
    }

    fn with_worker(viewer: IndexedViewer, observed: Receiver<ObservedFrame>, play: bool) -> Self {
        Self {
            viewer,
            observed,
            oracle: make_oracle(),
            canvas: vec![0; W * CANVAS_HEIGHT],
            shown: None,
            playback: Playback::new(play),
        }
    }

    fn show(&mut self, start: Instant, expected: &Generated, crc: Option<u32>) -> Measure {
        let old_capacity = self
            .viewer
            .current()
            .map_or(0, |f| f.pixels.capacity() * size_of::<u32>());
        let visible = self
            .viewer
            .current()
            .map(|f| (f.demand, f.pixels.as_ptr() as usize));
        for _ in 0..4 {
            if self.viewer.ready().is_some() {
                break;
            }
            assert!(
                self.viewer.wait_ready_for_test(WAIT),
                "indexed worker: {:?}",
                self.viewer.error()
            );
        }
        let request_to_ready_ns = start.elapsed().as_nanos();
        let ready = self.viewer.ready().expect("actual guarded worker stage");
        assert_eq!(
            self.viewer.parked_color_bytes(),
            0,
            "no third idle RGB plane while staged"
        );
        let observed = self.observed.recv_timeout(WAIT).unwrap();
        assert_eq!(observed.demand, ready.demand);
        let camera_bits = |c: crate::scene::Camera| {
            (
                c.eye.to_array().map(f32::to_bits),
                c.target.to_array().map(f32::to_bits),
                c.fov_y_deg.to_bits(),
            )
        };
        assert_eq!(camera_bits(observed.camera), camera_bits(expected.camera));
        let rgb = self
            .oracle
            .render(expected, &expected.camera, WIDTH, HEIGHT)
            .unwrap();
        assert_eq!(ready.pixels.as_slice(), rgb);
        assert!(observed.depth.iter().copied().eq(self
            .oracle
            .replay_frame()
            .1
            .iter()
            .map(|d| d.to_bits())));
        assert!(observed.depth.iter().any(|d| f32::from_bits(*d) > 0.0));
        if let Some(crc) = crc {
            assert_eq!(rgba_crc(&ready.pixels), crc);
        }
        let transfer = ready.frame_transfer;
        let current_ptr = ready.pixels.as_ptr() as usize;
        assert_eq!(transfer.ready_ptr, current_ptr);
        assert_eq!(transfer.raster_capacity, RGB_BYTES);
        assert_eq!(transfer.payload_capacity, RGB_BYTES);
        let demand = ready.demand;
        assert_eq!(
            self.viewer
                .current()
                .map(|f| (f.demand, f.pixels.as_ptr() as usize)),
            visible
        );
        assert!(visible.is_none_or(|(_, ptr)| ptr != current_ptr));
        compose_frame(
            &self.viewer,
            &mut self.canvas,
            &mut self.shown,
            Some(ready),
            &Capture::Disabled,
            &self.playback,
        );
        assert_eq!(self.shown, Some(demand));
        assert!(self
            .viewer
            .submit_ready(demand, |view, candidate| {
                assert_eq!(
                    view.current()
                        .map(|f| (f.demand, f.pixels.as_ptr() as usize)),
                    visible
                );
                assert_eq!(&self.canvas[..VIEW_PIXELS], candidate.pixels.as_slice());
                Ok::<_, std::convert::Infallible>(())
            })
            .unwrap());
        let current = self.viewer.current().unwrap();
        assert_eq!(current.demand, demand);
        assert_eq!(current.pixels.as_ptr() as usize, current_ptr);
        assert_eq!(self.viewer.parked_color_bytes(), old_capacity);
        let idle_rgb_capacity = transfer.payload_capacity + self.viewer.parked_color_bytes();
        assert!(idle_rgb_capacity <= 2 * RGB_BYTES);
        Measure {
            current_ptr,
            old_capacity,
            canvas_capacity: self.canvas.capacity() * size_of::<u32>(),
            request_to_ready_ns,
            idle_rgb_capacity,
            transfer,
        }
    }
}

#[test]
fn indexed_presentation_owns_the_exact_drawn_rgb_without_a_worker_frame_copy() {
    let source = Archive::new();
    let worlds = SMALL_PAIRS
        .into_iter()
        .enumerate()
        .map(|(i, ids)| all_native(i, ids).generate().unwrap())
        .collect::<Vec<_>>();
    let mut replay = Replay::open(&source.atlas, &source.route, false, false, &worlds);
    let mut work = Vec::new();
    for (visit, world) in worlds.iter().enumerate() {
        let start = Instant::now();
        if visit != 0 {
            assert!(replay.viewer.request(visit).unwrap());
        }
        work.push(replay.show(start, world, Some(SMALL_CRC[visit])));
    }
    let copied: usize = work.iter().map(|r| r.transfer.copied_bytes).sum();
    let allocated: usize = work
        .iter()
        .map(|r| r.transfer.raster_allocated + r.transfer.payload_allocated)
        .sum();
    assert_eq!(copied, 0, "worker handoff copied {copied} bytes after four real full-frame/depth presentations; duplicate allocation bytes {allocated}");
    assert!(work.iter().all(|r| r.transfer.raster_ptr == r.current_ptr));
    assert_eq!(
        allocated,
        2 * RGB_BYTES,
        "reuse two owned buffers after warm-up"
    );
    assert!(work.iter().all(|r| r.old_capacity
        + r.transfer.payload_capacity
        + r.transfer.renderer_kept_color
        <= 2 * RGB_BYTES));
}

fn fixed_rays(source: &Archive) -> Vec<Generated> {
    let mut route: serde_json::Value =
        serde_json::from_slice(&fs::read(&source.route).unwrap()).unwrap();
    let first_camera = route["visits"][0]["camera"].clone();
    for visit in route["visits"].as_array_mut().unwrap() {
        visit["camera"] = first_camera.clone();
    }
    fs::write(&source.route, serde_json::to_vec(&route).unwrap()).unwrap();
    let camera = all_native(0, SMALL_PAIRS[0]).camera;
    SMALL_PAIRS
        .into_iter()
        .enumerate()
        .map(|(i, ids)| {
            let mut scene = all_native(i, ids);
            scene.camera = camera;
            scene.generate().unwrap()
        })
        .collect()
}

fn is_serial() -> bool {
    std::thread::available_parallelism().map_or(1, |n| n.get()) == 1
}

#[test]
fn rejected_stage_and_running_stale_frame_are_storage_not_presentations() {
    for blocked_worker in [false, true] {
        let source = Archive::new();
        let native = fixed_rays(&source);
        let (entry, entered) = sync_channel(0);
        let (release, proceed) = sync_channel(0);
        let gate = blocked_worker.then_some((1, entry, proceed));
        let (viewer, observed) =
            open_worker(&source.atlas, &source.route, true, native.clone(), gate);
        let mut replay = Replay::with_worker(viewer, observed, false);
        let old = replay.show(Instant::now(), &native[0], Some(SMALL_CRC[0]));
        let old_stamp = replay.shown.unwrap();
        assert!(replay.viewer.request(1).unwrap());
        let stale_ptr = if blocked_worker {
            let stale = entered.recv_timeout(WAIT).unwrap();
            assert_eq!(stale.visit, 1);
            let observation = replay.observed.recv_timeout(WAIT).unwrap();
            assert_eq!(observation.demand, stale);
            assert!(replay.viewer.ready().is_none());
            None
        } else {
            assert!(replay.viewer.wait_ready_for_test(WAIT));
            let staged = replay.viewer.ready().unwrap();
            let bad_present = staged.demand;
            let ptr = staged.pixels.as_ptr() as usize;
            let obs = replay.observed.recv_timeout(WAIT).unwrap();
            assert_eq!(obs.demand, bad_present);
            assert_eq!(
                replay
                    .viewer
                    .submit_ready(bad_present, |_, _| Err("presenter declined")),
                Err("presenter declined")
            );
            assert_eq!(replay.viewer.ready().unwrap().pixels.as_ptr() as usize, ptr);
            Some(ptr)
        };
        let current = replay.viewer.current().unwrap();
        assert_eq!(current.demand, old_stamp);
        assert_eq!(current.pixels.as_ptr() as usize, old.current_ptr);
        assert_eq!(rgba_crc(&current.pixels), SMALL_CRC[0]);
        assert_eq!(replay.viewer.parked_color_bytes(), 0);
        let start = Instant::now();
        assert!(replay.viewer.request(2).unwrap());
        if blocked_worker {
            release.send(()).unwrap();
        }
        let next = replay.show(start, &native[2], None);
        assert_eq!(replay.shown.unwrap().visit, 2);
        assert_eq!(
            next.transfer.raster_allocated, 0,
            "superseded writable backing was recycled"
        );
        assert!(stale_ptr.is_none_or(|ptr| ptr == next.current_ptr));
        assert_eq!(
            next.transfer.borrowed_sky_bytes, 0,
            "last superseded raster is the exact in-place sky source"
        );
        assert_eq!(next.transfer.used_previous_sky, is_serial());
        // Next consecutive same-ray job has a different retired backing.
        // It must use only previous sky words of the still-current frame.
        let start = Instant::now();
        assert!(replay.viewer.request(3).unwrap());
        let following = replay.show(start, &native[3], None);
        assert_eq!(following.current_ptr, old.current_ptr);
        assert_eq!(following.transfer.used_previous_sky, is_serial());
        assert_eq!(following.transfer.borrowed_sky_bytes > 0, is_serial());
        assert!(following.transfer.borrowed_sky_bytes < RGB_BYTES);
    }
}

#[test]
fn crc_failure_keeps_presented_rgb_and_one_spare_for_another_valid_visit() {
    let source = Archive::new();
    source.corrupt_before_open(2);
    let native = fixed_rays(&source);
    let mut replay = Replay::open(&source.atlas, &source.route, true, false, &native);
    let first = replay.show(Instant::now(), &native[0], Some(SMALL_CRC[0]));
    let start = Instant::now();
    assert!(replay.viewer.request(3).unwrap());
    let second = replay.show(start, &native[3], None);
    let current_stamp = replay.shown.unwrap();
    let current_crc = rgba_crc(&replay.viewer.current().unwrap().pixels);
    assert!(replay.viewer.request(1).unwrap());
    assert!(replay.viewer.wait_ready_for_test(WAIT));
    assert_eq!(replay.viewer.error().unwrap().code, "indexed_checksum");
    assert!(replay.viewer.ready().is_none());
    let current = replay.viewer.current().unwrap();
    assert_eq!(current.demand, current_stamp);
    assert_eq!(current.pixels.as_ptr() as usize, second.current_ptr);
    assert_eq!(rgba_crc(&current.pixels), current_crc);
    assert_eq!(replay.viewer.parked_color_bytes(), 0);
    let start = Instant::now();
    assert!(replay.viewer.request(2).unwrap());
    let next = replay.show(start, &native[2], None);
    assert_eq!(next.current_ptr, first.current_ptr);
    assert_eq!(next.transfer.raster_allocated, 0);
    assert_eq!(next.transfer.used_previous_sky, is_serial());
}

fn summary(workload: &str, work: &[Measure]) {
    fn quantiles(values: impl Iterator<Item = u128>) -> [u128; 2] {
        let mut v = values.collect::<Vec<_>>();
        v.sort_unstable();
        [
            v[v.len().div_ceil(2) - 1],
            v[(v.len() * 95).div_ceil(100) - 1],
        ]
    }
    let sum = |metric: fn(&FrameTransfer) -> usize| {
        work.iter().map(|r| metric(&r.transfer)).sum::<usize>()
    };
    let peak = work
        .iter()
        .map(|r| r.old_capacity + r.transfer.payload_capacity + r.transfer.renderer_kept_color)
        .max()
        .unwrap();
    let micros = |row: [u128; 2]| row.map(|n| n / 1000);
    eprintln!(
        "R124_RGB_OWNERSHIP {}",
        json!({
            "workload":workload, "frames":work.len(), "rgb_plane_bytes":RGB_BYTES,
            "allocations_count":work.iter().map(|r| usize::from(r.transfer.raster_allocated!=0) + usize::from(r.transfer.payload_allocated!=0)).sum::<usize>(),
            "raster_allocated_bytes":sum(|r|r.raster_allocated), "handoff_allocated_bytes":sum(|r|r.payload_allocated),
            "handoff_copied_bytes":sum(|r|r.copied_bytes), "peak_live_rgb_before_submit":peak,
        "borrowed_prior_sky_bytes":sum(|r|r.borrowed_sky_bytes),
        "max_idle_rgb_capacity_bytes":work.iter().map(|r| r.idle_rgb_capacity).max(),
            "canvas_capacity_bytes_separate":work.iter().map(|r|r.canvas_capacity).max(),
            "different_presented_backings_in_this_process":work.iter().map(|r| r.current_ptr).collect::<BTreeSet<_>>().len(),
            "serial_sky_hits":work.iter().filter(|r|r.transfer.used_previous_sky).count(),
            "raster_p50_p95_us":micros(quantiles(work.iter().map(|r|r.transfer.raster_ns))),
            "handoff_p50_p95_us":micros(quantiles(work.iter().map(|r|r.transfer.handoff_ns))),
            "observed_request_to_ready_p50_p95_us":micros(quantiles(work.iter().map(|r|r.request_to_ready_ns))),
        })
    );
}

fn native_route(dir: &Path) -> Vec<Generated> {
    (0..8)
        .map(|i| {
            Scene::parse(&fs::read_to_string(dir.join(format!("native-{i}.scene.json"))).unwrap())
                .unwrap()
                .generate()
                .unwrap()
        })
        .collect()
}

#[test]
#[ignore = "R124 actual issued terrain; set ROZZ_R124_TILE_ORACLE to the independent R119 route corpus"]
fn laboratory_real_indexed_browse_orbit_play_frame_work() {
    let data = PathBuf::from(
        std::env::var_os("ROZZ_R124_TILE_ORACLE")
            .expect("prepared actual 1024-tile terrain oracle"),
    );
    for workload in ["terrain-mixed", "terrain-miss-only", "terrain-same-rays"] {
        let dir = data.join(workload);
        if workload == "terrain-same-rays" && !dir.exists() {
            continue;
        }
        let native = native_route(&dir);
        let mut replay = Replay::open(
            &dir.join("pressure.rzim"),
            &dir.join("visits.json"),
            true,
            false,
            &native,
        );
        let mut work = Vec::new();
        for &visit in &NAV {
            let start = Instant::now();
            if !work.is_empty() {
                assert!(replay.viewer.request(visit).unwrap());
            }
            work.push(replay.show(
                start,
                &native[visit],
                if visit == 0 { Some(1625555206) } else { None },
            ));
        }
        if workload == "terrain-same-rays" {
            let expected_hits = if is_serial() { NAV.len() - 1 } else { 0 };
            assert_eq!(
                work.iter().filter(|r| r.transfer.used_previous_sky).count(),
                expected_hits
            );
            assert_eq!(
                work.iter().any(|r| r.transfer.borrowed_sky_bytes > 0),
                is_serial()
            );
        }
        summary(workload, &work);
    }
    let dir = data.join("terrain-mixed");
    let native = native_route(&dir);
    let mock_now = Instant::now();
    let mut replay = Replay::open(
        &dir.join("pressure.rzim"),
        &dir.join("visits.json"),
        true,
        true,
        &native,
    );
    let mut work = vec![replay.show(Instant::now(), &native[0], Some(1625555206))];
    assert!(replay
        .playback
        .toggle(&replay.viewer, replay.shown, mock_now));
    for next in native.iter().skip(1) {
        let start = Instant::now();
        let until = replay.playback.deadline().unwrap();
        assert!(!replay
            .playback
            .tick(&mut replay.viewer, true, until - Duration::from_millis(1))
            .unwrap());
        assert!(replay
            .playback
            .tick(&mut replay.viewer, true, until)
            .unwrap());
        work.push(replay.show(start, next, None));
        replay.playback.presented(&replay.viewer, true, until);
    }
    assert!(!replay.playback.playing());
    summary("terrain-real-playback", &work);

    let mut replay = Replay::open(
        &dir.join("pressure.rzim"),
        &dir.join("visits.json"),
        true,
        false,
        &native,
    );
    let mut work = vec![replay.show(Instant::now(), &native[0], Some(1625555206))];
    for (input, degrees) in [
        (OrbitInput::Left, -15),
        (OrbitInput::Left, -30),
        (OrbitInput::Left, -45),
        (OrbitInput::Left, -60),
        (OrbitInput::Reset, 0),
        (OrbitInput::Right, 15),
        (OrbitInput::Right, 30),
        (OrbitInput::Right, 45),
        (OrbitInput::Right, 60),
        (OrbitInput::Reset, 0),
    ] {
        let mut expected = native[0].clone();
        if degrees != 0 {
            let (sin, cos) = f64::from(degrees).to_radians().sin_cos();
            let [x, _, z] = expected.camera.target.to_array().map(f64::from);
            let [ex, _, ez] = expected.camera.eye.to_array().map(f64::from);
            expected.camera.eye.x = (x + ((ex - x) * cos + (ez - z) * sin)) as f32;
            expected.camera.eye.z = (z + ((ez - z) * cos - (ex - x) * sin)) as f32;
        }
        let start = Instant::now();
        assert!(replay.viewer.request_orbit(input).unwrap());
        work.push(replay.show(
            start,
            &expected,
            if degrees == 0 { Some(1625555206) } else { None },
        ));
        let frame = replay.viewer.current().unwrap();
        assert_eq!(i32::from(frame.orbit_degrees), degrees);
        assert!(frame.read_ranges.is_empty());
        assert_eq!(frame.geometry_work.pni_allocations, 0);
    }
    summary("terrain-real-orbit", &work);
}
