//! Real packed disk fixtures and offscreen native indexed-visit oracle.
use crate::{
    indexed_tiles::{
        self,
        view::{Demand, IndexedFrame, IndexedViewer, Probe},
    },
    render::Renderer,
    scene::{Camera, Generated, Geometry, Light, Material, Mesh, Object, Scene},
};
use glam::Vec3;
use serde_json::json;
use std::{
    fs,
    path::PathBuf,
    sync::{
        mpsc::{sync_channel, Receiver, SyncSender},
        Arc, Mutex,
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

const TILES: usize = 22;
const SCHEDULE: [[usize; 2]; 8] = [
    [0, 1],
    [2, 3],
    [3, 7],
    [7, 11],
    [12, 17],
    [18, 19],
    [1, 19],
    [0, 1],
];
const SIZE: (u32, u32) = (640, 360);
// tools/verify_indexed_window.py emits this exact pinned-R110 receipt from
// pack-indexed + render-indexed on an independent implementation of cuboid.
const FROZEN_RGBA_CRC: [u32; 8] = [
    2170682669, 291727805, 2274199014, 3366363733, 873710278, 3463491202, 172998824, 2170682669,
];

fn camera(visit: usize) -> Camera {
    match if visit == 7 { 0 } else { visit % 3 } {
        0 => Camera {
            eye: Vec3::new(3.85, 2.43, 6.1),
            target: Vec3::new(0.0, 0.82, 0.0),
            fov_y_deg: 36.0,
        },
        1 => Camera {
            eye: Vec3::new(-3.85, 3.08, 6.2),
            target: Vec3::new(0.0, 0.77, 0.03),
            fov_y_deg: 37.0,
        },
        _ => Camera {
            eye: Vec3::new(3.08, 2.05, 6.4),
            target: Vec3::new(0.0, 0.78, 0.04),
            fov_y_deg: 34.0,
        },
    }
}

fn light() -> Light {
    Light {
        direction: Vec3::new(-0.65, 0.85, 0.48),
        color: Vec3::new(1.0, 0.95, 0.87),
        intensity: 3.45,
    }
}

fn tile(id: usize) -> Object {
    let center = Vec3::new(
        ((id % 5) as f32 - 2.) * 0.4375 + 0.15625,
        0.5 + (id % 3) as f32 * 0.125,
        (id / 5) as f32 * 0.3125 - 0.71875,
    );
    let half = 0.5
        * Vec3::new(
            0.75 + (id % 3) as f32 * 0.125,
            0.625 + (id % 2) as f32 * 0.25,
            0.8125,
        );
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut indices = Vec::new();
    let (x, y, z) = (Vec3::X, Vec3::Y, Vec3::Z);
    for (n, u, v) in [
        (x, y, z),
        (-x, z, y),
        (y, z, x),
        (-y, x, z),
        (z, x, y),
        (-z, y, x),
    ] {
        let start = positions.len() as u32;
        for (du, dv) in [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)] {
            positions.push(center + (n + (du * u + dv * v)) * half);
            normals.push(n);
        }
        indices.extend([start, start + 1, start + 2, start, start + 2, start + 3]);
    }
    Object {
        double_sided: false,
        id: format!("t{id:04}"),
        position: Vec3::ZERO,
        geometry: Geometry::Mesh {
            positions,
            indices,
            normals,
            uv: vec![],
        },
        material: Material {
            base_color: Vec3::new(
                (id + 1) as f32 / 32.,
                (25 - id) as f32 / 32.,
                (3 + id % 7) as f32 / 16.,
            ),
            roughness: 0.375 + (id % 4) as f32 / 16.,
            metallic: (id % 3) as f32 / 8.,
        },
        base_color_texture: None,
        normal_texture: None,
        metallic_roughness_texture: None,
    }
}

pub(crate) fn all_native(visit: usize, ids: impl IntoIterator<Item = usize>) -> Scene {
    Scene {
        version: 1,
        stock_athletic_top: None,
        trace_media: None,
        camera: camera(visit),
        light: light(),
        point_lights: vec![],
        glass: vec![],
        instances: vec![],
        objects: ids.into_iter().map(tile).collect(),
        images: vec![],
    }
}

pub(crate) struct Archive {
    root: PathBuf,
    pub(crate) atlas: PathBuf,
    pub(crate) route: PathBuf,
    bytes: Vec<u8>,
}
impl Drop for Archive {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}
impl Archive {
    pub(crate) fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "rozz-indexed-window-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir(&root).unwrap();
        let seed = root.join("native catalog.scene.json");
        let atlas = root.join("actually packed.rzim");
        let route = root.join("visits.json");
        fs::write(&seed, serde_json::to_vec(&all_native(0, 0..TILES)).unwrap()).unwrap();
        let args = [
            "--scene",
            seed.to_str().unwrap(),
            "--out",
            atlas.to_str().unwrap(),
        ]
        .map(str::to_owned);
        let packed: serde_json::Value =
            serde_json::from_str(&indexed_tiles::pack(&args).unwrap()).unwrap();
        assert_eq!(packed["tiles"], TILES);
        assert_eq!(packed["vertices"], 24 * TILES);
        assert_eq!(packed["triangles"], 12 * TILES);
        let bytes = fs::read(&atlas).unwrap();
        assert_eq!(bytes.len(), 17_312);
        assert_eq!(&bytes[..8], b"RZIMT1\0\0");
        let visits = SCHEDULE
            .iter()
            .enumerate()
            .map(|(i, ids)| json!({"camera": camera(i), "tiles": ids}))
            .collect::<Vec<_>>();
        fs::write(
            &route,
            serde_json::to_vec(&json!({"version": 1, "light": light(), "visits": visits})).unwrap(),
        )
        .unwrap();
        Self {
            root,
            atlas,
            route,
            bytes,
        }
    }

    fn extent(&self, id: usize) -> [u64; 2] {
        assert!(id < TILES);
        // RZIMT1 independent little-endian extent view; no link to loader state.
        let row = 64 + 64 * id;
        let offset = u64::from_le_bytes(self.bytes[row + 16..row + 24].try_into().unwrap());
        let length = u32::from_le_bytes(self.bytes[row + 24..row + 28].try_into().unwrap()) as u64;
        assert_eq!(
            [offset, length],
            [(64 * (TILES + 1) + 720 * id) as u64, 720]
        );
        [offset, length]
    }

    pub(crate) fn corrupt_before_open(&self, id: usize) {
        let offset = self.extent(id)[0] as usize;
        let mut bytes = self.bytes.clone();
        bytes[offset + 8] ^= 0x40;
        fs::write(&self.atlas, &bytes).unwrap();
    }
}

pub(crate) fn mesh_words(expected: &Mesh, current: &Mesh) {
    let bits = |v: &crate::scene::Vertex| {
        (
            v.position.to_array().map(f32::to_bits),
            v.normal.to_array().map(f32::to_bits),
        )
    };
    let mat = |m: &Mesh| {
        let [r, g, b] = m.material.base_color.to_array();
        [r, g, b, m.material.roughness, m.material.metallic].map(f32::to_bits)
    };
    assert!(expected
        .vertices
        .iter()
        .map(bits)
        .eq(current.vertices.iter().map(bits)));
    assert_eq!(expected.indices, current.indices);
    assert_eq!(mat(expected), mat(current));
    assert!(
        current.uv.is_empty()
            && current.paint.is_none()
            && current.normal_paint.is_none()
            && current.metallic_roughness.is_none()
    );
}

#[derive(Debug, PartialEq, Eq)]
struct Pixels {
    rgb: Vec<u32>,
    depth: Vec<u32>,
}
fn draw(renderer: &mut Renderer, world: &Generated) -> Pixels {
    let rgb = renderer
        .render(world, &world.camera, SIZE.0, SIZE.1)
        .unwrap()
        .to_vec();
    let depth = renderer
        .replay_frame()
        .1
        .iter()
        .map(|d| d.to_bits())
        .collect::<Vec<_>>();
    assert_eq!(rgb.len(), depth.len());
    assert!(depth
        .iter()
        .any(|&v| f32::from_bits(v).is_finite() && f32::from_bits(v) > 0.0));
    Pixels { rgb, depth }
}
pub(crate) fn rgba_crc(rgb: &[u32]) -> u32 {
    let mut crc = crc32fast::Hasher::new();
    for &pixel in rgb {
        let [_, r, g, b] = pixel.to_be_bytes();
        crc.update(&[r, g, b, 255]);
    }
    crc.finalize()
}

fn same_geometry(visit: usize, world: &Generated) -> Generated {
    let exact = all_native(visit, SCHEDULE[visit]).generate().unwrap();
    assert_eq!(world.meshes.len(), SCHEDULE[visit].len());
    for (expected, current) in exact.meshes.iter().zip(&world.meshes) {
        mesh_words(expected, current);
    }
    let camera_words = |c: Camera| {
        (
            c.eye.to_array().map(f32::to_bits),
            c.target.to_array().map(f32::to_bits),
            c.fov_y_deg.to_bits(),
        )
    };
    let light_words = |l: Light| {
        (
            l.direction.to_array().map(f32::to_bits),
            l.color.to_array().map(f32::to_bits),
            l.intensity.to_bits(),
        )
    };
    assert_eq!(camera_words(exact.camera), camera_words(world.camera));
    assert_eq!(light_words(exact.light), light_words(world.light));
    exact
}

const TIMEOUT: Duration = Duration::from_secs(8);

fn wait_visit(viewer: &mut IndexedViewer, visit: usize, previous: Option<u64>) -> &IndexedFrame {
    for _ in 0..8 {
        if viewer.current().is_some_and(|frame| {
            frame.demand.visit == visit && previous != Some(frame.demand.generation)
        }) {
            assert!(!viewer.pending());
            return viewer.current().unwrap();
        }
        assert!(
            viewer.wait_event(TIMEOUT),
            "no event for {visit}; {:?}",
            viewer.error()
        );
    }
    panic!("visit {visit} not accepted: {:?}", viewer.error());
}

#[derive(Default)]
struct Evidence {
    // This trace is deliberately collected in a test-only hook, not the
    // interactive controller's per-demand receipt.
    reads: Vec<(Demand, usize, [u64; 2])>,
    last_rgb: Option<(Demand, Vec<u32>)>,
}

#[test]
fn actual_packed_indexed_viewer_keeps_exact_rgb_depth_and_order_after_eighteen_reads() {
    let source = Archive::new();
    source.corrupt_before_open(21);
    let unchanged = fs::read(&source.atlas).unwrap();
    let trace = Arc::new(Mutex::new(Evidence::default()));
    let log = Arc::clone(&trace);
    let mut viewer =
        IndexedViewer::with_hook(&source.atlas, &source.route, move |probe| match probe {
            Probe::BeforeRead {
                demand,
                tile,
                range,
            } => log.lock().unwrap().reads.push((demand, tile, range)),
            Probe::Rendered {
                demand,
                world,
                depth,
            } => {
                let native = same_geometry(demand.visit, world);
                let mut independent = Renderer::new();
                independent.enable_replay_phases();
                let expected = draw(&mut independent, &native);
                assert!(
                    depth.iter().map(|d| d.to_bits()).eq(expected.depth),
                    "visit {} depth",
                    demand.visit
                );
                log.lock().unwrap().last_rgb = Some((demand, expected.rgb));
            }
            _ => {}
        })
        .unwrap();
    assert!(viewer.current().is_none());
    let mut previous = None;
    let mut read_start = 0;
    for (count, visit) in (0..SCHEDULE.len()).cycle().take(28).enumerate() {
        if count != 0 {
            assert!(
                viewer.request(visit).unwrap(),
                "visit {visit} failed to become the latest demand"
            );
        }
        let current = wait_visit(&mut viewer, visit, previous);
        if let Some(old) = previous {
            assert!(
                current.demand.generation > old,
                "generation repeated for {visit}"
            );
        }
        previous = Some(current.demand.generation);
        assert_eq!(current.tiles, SCHEDULE[visit]);
        assert_eq!((current.vertices, current.triangles), (48, 24));
        assert_eq!(
            rgba_crc(&current.pixels),
            FROZEN_RGBA_CRC[visit],
            "frozen R110 visit {visit}"
        );
        let mut evidence = trace.lock().unwrap();
        let (rendered, rgb) = evidence.last_rgb.take().expect("real renderer ran");
        assert_eq!(
            (rendered.generation, rendered.visit),
            (current.demand.generation, visit)
        );
        assert_eq!(current.pixels, rgb, "ordinary native RGB visit {visit}");
        let misses: &[usize] = match (count, visit) {
            (1.., 0) => &[], // Same presented ordered set as visit 7.
            (_, 2) => &[7],
            (_, 3) => &[11],
            (_, 6) => &[1],
            (_, 7) => &[0],
            _ => &SCHEDULE[visit],
        };
        let expected: Vec<_> = misses.iter().map(|&tile| source.extent(tile)).collect();
        assert_eq!(current.raw_staging_capacity_bytes, 720);
        assert_eq!(
            current.read_ranges, expected,
            "bounded per-visit extent receipt"
        );
        assert_eq!(evidence.reads.len(), read_start + expected.len());
        for ((request, tile, range), (wanted, span)) in evidence.reads[read_start..]
            .iter()
            .zip(misses.iter().copied().zip(expected))
        {
            assert_eq!(
                (request.generation, request.visit, *tile, *range),
                (current.demand.generation, visit, wanted, span)
            );
        }
        read_start = evidence.reads.len();
    }
    assert_eq!(viewer.visit_count(), Some(SCHEDULE.len()));
    assert_eq!(
        trace.lock().unwrap().reads.len(),
        36,
        "three whole-world hits remove another three reads; still past the old 18-read cap"
    );
    assert!(viewer.error().is_none());
    viewer.close();
    assert!(!viewer.request(2).unwrap());
    assert_eq!(fs::read(&source.atlas).unwrap(), unchanged);
    assert_eq!(fs::read_dir(&source.root).unwrap().count(), 3); // Never publishes a file.
}

#[derive(Clone, Copy)]
enum HoldAt {
    SecondRead,
    BeforeValidation,
    AfterValidation,
}

#[derive(Default)]
struct HeldTrace {
    reads: Vec<(usize, usize)>,
    rendered: Vec<(usize, Vec<u32>)>,
    failed: Vec<(usize, Vec<u32>)>,
}

struct HeldViewer {
    viewer: IndexedViewer,
    entered: Receiver<Demand>,
    release: SyncSender<()>,
    evidence: Arc<Mutex<HeldTrace>>,
}
impl HeldViewer {
    fn new(source: &Archive, hold: HoldAt) -> Self {
        let (entered, observe) = sync_channel(0);
        let (release, proceed) = sync_channel(0);
        let evidence = Arc::new(Mutex::new(HeldTrace::default()));
        let log = Arc::clone(&evidence);
        let mut held_once = false;
        let viewer = IndexedViewer::with_hook(&source.atlas, &source.route, move |probe| {
            let when = match probe {
                Probe::BeforeRead { demand, tile, .. } => {
                    log.lock().unwrap().reads.push((demand.visit, tile));
                    matches!(hold, HoldAt::SecondRead)
                        .then_some(demand)
                        .filter(|_| tile == 3)
                }
                Probe::BeforeReuse { .. } | Probe::BeforeWorldReuse { .. } => None,
                Probe::BeforeReady { demand } => {
                    matches!(hold, HoldAt::BeforeValidation).then_some(demand)
                }
                Probe::AfterReady { demand } => {
                    matches!(hold, HoldAt::AfterValidation).then_some(demand)
                }
                Probe::Rendered { demand, depth, .. } => {
                    log.lock()
                        .unwrap()
                        .rendered
                        .push((demand.visit, depth.iter().map(|d| d.to_bits()).collect()));
                    None
                }
                Probe::Failed { demand, depth } => {
                    log.lock()
                        .unwrap()
                        .failed
                        .push((demand.visit, depth.iter().map(|d| d.to_bits()).collect()));
                    None
                }
            };
            if let Some(demand) = when.filter(|d| d.visit == 1 && !held_once) {
                held_once = true;
                entered.send(demand).unwrap();
                proceed
                    .recv_timeout(TIMEOUT)
                    .expect("deterministic test barrier released");
            }
        })
        .unwrap();
        Self {
            viewer,
            entered: observe,
            release,
            evidence,
        }
    }

    fn begin_held(&mut self, old: &Visible) -> Demand {
        assert!(self.viewer.request(1).unwrap());
        let queued = self.entered.recv_timeout(TIMEOUT).unwrap();
        assert_eq!(queued.visit, 1);
        assert!(queued.generation > old.generation);
        assert_eq!(self.viewer.target(), Some(1));
        assert!(self.viewer.pending());
        old.still_visible(&self.viewer);
        queued
    }
}

struct Visible {
    visit: usize,
    generation: u64,
    pixels: Vec<u32>,
}
impl Visible {
    fn snapshot(frame: &IndexedFrame) -> Self {
        Self {
            visit: frame.demand.visit,
            generation: frame.demand.generation,
            pixels: frame.pixels.clone(),
        }
    }

    fn still_visible(&self, view: &IndexedViewer) {
        let now = view.current().expect("old complete front lost");
        assert_eq!(
            (now.demand.visit, now.demand.generation),
            (self.visit, self.generation)
        );
        assert_eq!(now.pixels, self.pixels, "retained CPU frame changed");
    }
}

fn exact_initial(held: &mut HeldViewer) -> Visible {
    let a = Visible::snapshot(wait_visit(&mut held.viewer, 0, None));
    assert_eq!(rgba_crc(&a.pixels), FROZEN_RGBA_CRC[0]);
    assert!(held.viewer.error().is_none());
    a
}

#[test]
fn failed_second_selected_tile_leaves_old_cpu_rgb_and_live_renderer_depth_unchanged() {
    use crate::desktop::{compose_indexed_view_for_test, INDEXED_TEST_CANVAS_LEN};

    let source = Archive::new();
    source.corrupt_before_open(3);
    let mut held = HeldViewer::new(&source, HoldAt::SecondRead);
    let old = exact_initial(&mut held);
    let mut shown = None;
    let mut canvas = vec![0; INDEXED_TEST_CANVAS_LEN];
    let pixels = old.pixels.len();
    assert_eq!(
        compose_indexed_view_for_test(&held.viewer, &mut canvas, &mut shown),
        "Showing 1/8"
    );
    assert_eq!(&canvas[..pixels], old.pixels);
    let initial_hud = canvas[pixels..].to_vec();

    held.begin_held(&old);
    assert_eq!(
        compose_indexed_view_for_test(&held.viewer, &mut canvas, &mut shown),
        "Showing 1/8 | Loading 2/8"
    );
    assert_eq!(&canvas[..pixels], old.pixels);
    assert_ne!(&canvas[pixels..], initial_hud);
    let loading_hud = canvas[pixels..].to_vec();
    held.release.send(()).unwrap();
    assert!(held.viewer.wait_event(TIMEOUT));
    assert_eq!(held.viewer.error().unwrap().code, "indexed_checksum");
    assert_eq!(held.viewer.failure_visit(), Some(1));
    old.still_visible(&held.viewer);
    assert!(!held.viewer.pending());
    assert_eq!(
        compose_indexed_view_for_test(&held.viewer, &mut canvas, &mut shown),
        "Showing 1/8 | Failed 2: indexed_checksum"
    );
    assert_eq!(&canvas[..pixels], old.pixels);
    assert_ne!(&canvas[pixels..], loading_hud);
    {
        let evidence = held.evidence.lock().unwrap();
        assert_eq!(evidence.reads, [(0, 0), (0, 1), (1, 2), (1, 3)]);
        assert_eq!(evidence.rendered.len(), 1);
        assert_eq!(evidence.failed.len(), 1);
        assert_eq!(evidence.rendered[0].0, 0);
        assert_eq!(evidence.failed[0].0, 1);
        assert!(!evidence.rendered[0].1.is_empty());
        assert_eq!(
            evidence.failed[0].1, evidence.rendered[0].1,
            "failed visit touched actual f32 depth"
        );
    }
    assert!(held.viewer.request(3).unwrap());
    assert_eq!(
        rgba_crc(&wait_visit(&mut held.viewer, 3, Some(old.generation)).pixels),
        FROZEN_RGBA_CRC[3]
    );
    assert!(held.viewer.error().is_none());
}

#[test]
fn latest_visit_coalesces_reversal_and_drops_stale_success_or_ordinary_error() {
    for stale_crc_failure in [false, true] {
        let source = Archive::new();
        if stale_crc_failure {
            source.corrupt_before_open(3);
        }
        let mut held = HeldViewer::new(
            &source,
            if stale_crc_failure {
                HoldAt::SecondRead
            } else {
                HoldAt::BeforeValidation
            },
        );
        let old = exact_initial(&mut held);
        held.begin_held(&old);
        // Dispatch is held in an actual selected range or after real
        // rendering. Overwrite two pending desires and reverse to a third.
        for visit in [5, 6, 3] {
            assert!(held.viewer.request(visit).unwrap());
            assert_eq!(held.viewer.target(), Some(visit));
            old.still_visible(&held.viewer);
        }
        held.release.send(()).unwrap();
        assert!(
            held.viewer.wait_event(TIMEOUT),
            "stale real worker result was not delivered to reducer"
        );
        old.still_visible(&held.viewer);
        assert!(
            held.viewer.error().is_none(),
            "stale losing visit exposed an ordinary error"
        );
        assert_eq!(held.viewer.target(), Some(3));
        assert!(held.viewer.pending());
        assert_eq!(
            rgba_crc(&wait_visit(&mut held.viewer, 3, Some(old.generation)).pixels),
            FROZEN_RGBA_CRC[3]
        );
        let evidence = held.evidence.lock().unwrap();
        assert_eq!(
            evidence.reads,
            [(0, 0), (0, 1), (1, 2), (1, 3), (3, 7), (3, 11)]
        );
        if stale_crc_failure {
            assert_eq!(evidence.failed.len(), 1);
            assert_eq!(evidence.failed[0].1, evidence.rendered[0].1);
        } else {
            assert!(evidence.failed.is_empty());
            assert_eq!(evidence.rendered[1].0, 1); // The stale success really rendered.
        }
    }
}

#[test]
fn stale_input_change_is_terminal_even_when_a_newer_visit_is_pending() {
    let source = Archive::new();
    let mut held = HeldViewer::new(&source, HoldAt::BeforeValidation);
    let old = exact_initial(&mut held);
    held.begin_held(&old);
    assert!(held.viewer.request(3).unwrap());
    assert_eq!(held.viewer.target(), Some(3));
    fs::OpenOptions::new()
        .write(true)
        .open(&source.atlas)
        .unwrap()
        .set_len((source.bytes.len() - 1) as u64)
        .unwrap();
    held.release.send(()).unwrap();
    assert!(held.viewer.wait_event(TIMEOUT));
    assert_eq!(held.viewer.error().unwrap().code, "indexed_changed");
    old.still_visible(&held.viewer);
    assert!(
        !held.viewer.pending()
            && !held.viewer.request(3).unwrap()
            && !held.viewer.request(0).unwrap()
    );
    assert_eq!(
        held.evidence.lock().unwrap().reads,
        [(0, 0), (0, 1), (1, 2), (1, 3)]
    );
}

#[test]
fn promotion_rechecks_both_named_inputs_after_worker_has_verified_ready() {
    for replace_atlas in [true, false] {
        let source = Archive::new();
        let mut held = HeldViewer::new(&source, HoldAt::AfterValidation);
        let old = exact_initial(&mut held);
        held.begin_held(&old);
        // The worker has validated both descriptors and rendered B, but
        // its true ready result has not entered the UI reducer. A new
        // inode with identical bytes is still a different pinned source.
        let changed = if replace_atlas {
            &source.atlas
        } else {
            &source.route
        };
        let original = fs::read(changed).unwrap();
        let replacement = source.root.join("valid replacement");
        fs::write(&replacement, &original).unwrap();
        fs::rename(&replacement, changed).unwrap();
        assert_eq!(fs::read(changed).unwrap(), original);
        held.release.send(()).unwrap();
        assert!(held.viewer.wait_event(TIMEOUT));
        assert_eq!(held.viewer.error().unwrap().code, "indexed_changed");
        old.still_visible(&held.viewer);
        assert!(!held.viewer.pending() && !held.viewer.request(3).unwrap());
        let evidence = held.evidence.lock().unwrap();
        assert_eq!(evidence.rendered[1].0, 1);
        assert!(
            evidence.failed.is_empty(),
            "the worker had already verified success; reducer must reject"
        );
    }
}

#[test]
fn closing_the_view_cancels_the_held_worker_without_waiting_for_its_read() {
    let source = Archive::new();
    let mut held = HeldViewer::new(&source, HoldAt::BeforeValidation);
    let old = exact_initial(&mut held);
    held.begin_held(&old);
    // The test releases the real worker only after close returns. A
    // synchronous join here would wait for the barrier and fail the test.
    held.viewer.close();
    held.release.send(()).unwrap();
    assert!(!held.viewer.request(3).unwrap());
    assert!(!held.viewer.pending());
    old.still_visible(&held.viewer);
}

#[test]
fn same_visit_after_rapid_aba_cannot_publish_the_old_generations_pixels() {
    let source = Archive::new();
    let mut held = HeldViewer::new(&source, HoldAt::BeforeValidation);
    let old = exact_initial(&mut held);
    let stale = held.begin_held(&old);
    assert!(
        !held.viewer.request(1).unwrap(),
        "duplicate active demand should not add work"
    );
    assert!(held.viewer.request(3).unwrap());
    assert!(
        held.viewer.request(1).unwrap(),
        "the same visit now belongs to a newer request"
    );
    assert_eq!(held.viewer.target(), Some(stale.visit));
    held.release.send(()).unwrap();
    assert!(held.viewer.wait_event(TIMEOUT), "stale B rendered");
    old.still_visible(&held.viewer);
    assert!(held.viewer.pending());
    let accepted = wait_visit(&mut held.viewer, stale.visit, Some(old.generation));
    assert!(accepted.demand.generation > stale.generation);
    assert_eq!(rgba_crc(&accepted.pixels), FROZEN_RGBA_CRC[stale.visit]);
    let reads = &held.evidence.lock().unwrap().reads;
    // The superseded B rendered and left tile 3 in scratch. The new
    // generation B must still read both tiles because that B never presented.
    assert_eq!(reads, &[(0, 0), (0, 1), (1, 2), (1, 3), (1, 2), (1, 3)]);
}

fn staged_after_worker_validation(held: &mut HeldViewer) -> (Visible, Demand) {
    let a = exact_initial(held);
    let b = held.begin_held(&a);
    held.release.send(()).unwrap();
    // This uses the real mailbox reducer and leaves B staged, not current.
    assert!(
        held.viewer.wait_ready_for_test(TIMEOUT),
        "validated B did not stage"
    );
    let ready = held
        .viewer
        .ready()
        .expect("B must remain staged until native submit");
    assert_eq!(ready.demand, b);
    assert_eq!(rgba_crc(&ready.pixels), FROZEN_RGBA_CRC[b.visit]);
    a.still_visible(&held.viewer);
    (a, b)
}

#[test]
fn staged_frame_must_recheck_each_named_input_right_before_native_submit() {
    for replace_atlas in [true, false] {
        let source = Archive::new();
        let mut held = HeldViewer::new(&source, HoldAt::AfterValidation);
        let (a, b) = staged_after_worker_validation(&mut held);
        let changed = if replace_atlas {
            &source.atlas
        } else {
            &source.route
        };
        let original = fs::read(changed).unwrap();
        let replacement = source.root.join("same bytes different inode");
        fs::write(&replacement, &original).unwrap();
        fs::rename(replacement, changed).unwrap();
        assert_eq!(fs::read(changed).unwrap(), original);

        let mut attempted = false;
        let submitted = held
            .viewer
            .submit_ready(b, |_, _| {
                attempted = true;
                Ok::<(), ()>(())
            })
            .unwrap();
        assert!(
            !submitted && !attempted,
            "a stale staged frame reached native submit"
        );
        a.still_visible(&held.viewer);
        let err = held
            .viewer
            .error()
            .expect("named source replacement is terminal");
        assert_eq!(err.code, "indexed_changed");
        assert_eq!(err.path, changed.to_str().unwrap());
        assert!(!held.viewer.pending());
        assert!(!held.viewer.request(3).unwrap());
        let evidence = held.evidence.lock().unwrap();
        assert_eq!(evidence.rendered[1].0, b.visit);
        assert!(
            evidence.failed.is_empty(),
            "the worker had already validated B"
        );
    }
}

#[test]
fn native_submit_error_never_promotes_a_staged_frame() {
    let source = Archive::new();
    let mut held = HeldViewer::new(&source, HoldAt::AfterValidation);
    let (a, b) = staged_after_worker_validation(&mut held);
    let mut attempted = false;
    let failed = held.viewer.submit_ready(b, |viewer, candidate| {
        attempted = true;
        a.still_visible(viewer);
        assert_eq!(candidate.demand, b);
        assert_eq!(rgba_crc(&candidate.pixels), FROZEN_RGBA_CRC[b.visit]);
        Err("simulated native buffer submission error")
    });
    assert!(attempted, "valid stage was not given to the presenter");
    assert_eq!(failed, Err("simulated native buffer submission error"));
    a.still_visible(&held.viewer);
}

#[test]
fn newer_desire_obsoletes_a_staged_frame_before_any_native_submission() {
    let source = Archive::new();
    let mut held = HeldViewer::new(&source, HoldAt::AfterValidation);
    let (a, b) = staged_after_worker_validation(&mut held);
    assert!(held.viewer.request(3).unwrap());
    assert_eq!(held.viewer.target(), Some(3));
    let mut attempted = false;
    assert!(!held
        .viewer
        .submit_ready(b, |_, _| {
            attempted = true;
            Ok::<(), ()>(())
        })
        .unwrap());
    assert!(!attempted);
    a.still_visible(&held.viewer);
    assert!(held.viewer.error().is_none());

    assert!(
        held.viewer.wait_ready_for_test(TIMEOUT),
        "genuinely wanted C did not stage"
    );
    let expected = held.viewer.ready().unwrap().demand;
    assert_eq!(expected.visit, 3);
    assert!(expected.generation > b.generation);
    assert!(held
        .viewer
        .submit_ready(expected, |viewer, candidate| {
            a.still_visible(viewer);
            assert_eq!(candidate.demand, expected);
            assert_eq!(rgba_crc(&candidate.pixels), FROZEN_RGBA_CRC[3]);
            Ok::<(), ()>(())
        })
        .unwrap());
    assert_eq!(held.viewer.current().unwrap().demand, expected);
    assert_eq!(
        rgba_crc(&held.viewer.current().unwrap().pixels),
        FROZEN_RGBA_CRC[3]
    );
}

#[test]
fn shared_indexed_tile_avoids_selected_payload_reads_on_forward_and_reverse_visits() {
    // One forward pass, then reverse two positions via the actual controller.
    // Expected intervals are literal, not a second implementation of residency.
    let navigation: [(usize, &[usize]); 10] = [
        (0, &[0, 1]),
        (1, &[2, 3]),
        (2, &[7]),
        (3, &[11]),
        (4, &[12, 17]),
        (5, &[18, 19]),
        (6, &[1]),
        (7, &[0]),
        (6, &[1, 19]),
        (5, &[18]),
    ];
    let source = Archive::new();
    let mut viewer = IndexedViewer::open(&source.atlas, &source.route).unwrap();
    let mut previous = None;
    let mut reads = Vec::new();
    for (ordinal, (visit, _)) in navigation.iter().copied().enumerate() {
        if ordinal != 0 {
            assert!(viewer.request(visit).unwrap());
        }
        let current = wait_visit(&mut viewer, visit, previous);
        assert_eq!(current.tiles, SCHEDULE[visit]);
        assert_eq!(rgba_crc(&current.pixels), FROZEN_RGBA_CRC[visit]);
        previous = Some(current.demand.generation);
        assert_eq!(current.raw_staging_capacity_bytes, 720);
        reads.extend_from_slice(&current.read_ranges);
    }
    let expected = navigation
        .iter()
        .flat_map(|(_, ids)| ids.iter().map(|&id| source.extent(id)))
        .collect::<Vec<_>>();
    assert_eq!(
        reads.len(),
        15,
        "selected payload ranges; the frozen viewer issues 20"
    );
    assert_eq!(reads.iter().map(|r| r[1]).sum::<u64>(), 10_800);
    assert_eq!(reads, expected, "only the exact demanded misses may read");
}

#[test]
fn warmed_tile_rechecks_both_named_inputs_before_touching_geometry_or_depth() {
    use std::os::unix::fs::FileExt;

    for change_atlas in [true, false] {
        let source = Archive::new();
        let (entered, observed) = sync_channel(0);
        let (release, proceed) = sync_channel(0);
        let trace = Arc::new(Mutex::new(HeldTrace::default()));
        let log = Arc::clone(&trace);
        let mut viewer =
            IndexedViewer::with_hook(&source.atlas, &source.route, move |probe| match probe {
                Probe::BeforeReuse { demand, tile } => {
                    assert_eq!((demand.visit, tile), (2, 3));
                    entered.send(demand).unwrap();
                    proceed.recv_timeout(TIMEOUT).expect("warmed hit released");
                }
                Probe::BeforeRead { demand, tile, .. } => {
                    log.lock().unwrap().reads.push((demand.visit, tile));
                }
                Probe::Rendered { demand, depth, .. } => {
                    log.lock()
                        .unwrap()
                        .rendered
                        .push((demand.visit, depth.iter().map(|d| d.to_bits()).collect()));
                }
                Probe::Failed { demand, depth } => {
                    log.lock()
                        .unwrap()
                        .failed
                        .push((demand.visit, depth.iter().map(|d| d.to_bits()).collect()));
                }
                _ => {}
            })
            .unwrap();
        let first = wait_visit(&mut viewer, 0, None).demand.generation;
        assert!(viewer.request(1).unwrap());
        let old = Visible::snapshot(wait_visit(&mut viewer, 1, Some(first)));
        assert!(viewer.request(2).unwrap());
        let waiting = observed.recv_timeout(TIMEOUT).unwrap();
        old.still_visible(&viewer);
        assert!(waiting.generation > old.generation);
        let changed = if change_atlas {
            // Change the already-validated tile in place without moving the
            // inode or extent. Set a distinct stamp deterministically even
            // on filesystems with coarse timestamps.
            let at = source.extent(3)[0] + 8;
            let atlas = fs::OpenOptions::new()
                .write(true)
                .open(&source.atlas)
                .unwrap();
            let old = atlas.metadata().unwrap().modified().unwrap();
            atlas
                .write_all_at(&[source.bytes[at as usize] ^ 0x40], at)
                .unwrap();
            atlas
                .set_modified(old.checked_sub(Duration::from_secs(3600)).unwrap())
                .unwrap();
            assert_eq!(atlas.metadata().unwrap().len(), source.bytes.len() as u64);
            &source.atlas
        } else {
            // Even equal route bytes on a replacement inode terminate the
            // session, before the retained tile can be used or a miss read.
            let replacement = source.root.join("equal route replacement");
            fs::write(&replacement, fs::read(&source.route).unwrap()).unwrap();
            fs::rename(replacement, &source.route).unwrap();
            &source.route
        };
        release.send(()).unwrap();
        assert!(viewer.wait_event(TIMEOUT));
        old.still_visible(&viewer);
        let err = viewer.error().unwrap();
        assert_eq!(err.code, "indexed_changed");
        assert_eq!(err.path, changed.to_str().unwrap());
        assert!(!viewer.is_open());
        assert!(!viewer.request(3).unwrap());
        let log = trace.lock().unwrap();
        assert_eq!(log.reads, [(0, 0), (0, 1), (1, 2), (1, 3)]);
        assert_eq!(log.rendered.len(), 2);
        assert_eq!(log.failed.len(), 1);
        assert_eq!(log.failed[0].0, 2);
        assert_eq!(log.failed[0].1, log.rendered[1].1);
    }
}

#[path = "indexed_window_reuse_tests.rs"]
mod world_reuse;

#[path = "indexed_window_context_tests.rs"]
mod static_context;
