//! Deterministic transfer and geometry comparison against the full-window
//! request/poll control. This is not a timing or RSS test.
use super::*;
use crate::scene::Scene;
use glam::Vec3;

struct Driver {
    streamer: TerrainStreamer,
    worker: Worker,
    displayed: Vec<Mesh>,
}

impl Driver {
    fn new(source: &Object, base: &Generated, terrain: &Terrain) -> Self {
        let mut streamer = TerrainStreamer::new(source, base).unwrap();
        // Same state machine and worker, but control the delivery order
        // without timer sleeps, threshold forcing or worker contention.
        streamer.shared.state.lock().unwrap().closed = true;
        streamer.shared.wake.notify_one();
        streamer.worker.take().unwrap().join().unwrap();
        streamer.shared = Arc::new(Mailbox::default());
        let worker = Worker::new(terrain.clone(), streamer.window);
        Self {
            streamer,
            worker,
            displayed: Vec::new(),
        }
    }

    fn take_pending(&self) -> Demand {
        self.streamer
            .shared
            .state
            .lock()
            .unwrap()
            .pending
            .take()
            .expect("queued camera")
    }

    fn complete_latest(&mut self) {
        let demand = self.take_pending();
        let ready = self
            .worker
            .build(&self.streamer.shared, demand)
            .expect("latest camera");
        self.streamer.shared.publish(ready);
    }

    fn reject_retired(&mut self, retired: Demand) {
        assert!(self.worker.build(&self.streamer.shared, retired).is_none());
    }
}

fn vertices_bytes(mesh: &Mesh) -> usize {
    std::mem::size_of_val(mesh.vertices.as_slice())
}

fn indices_bytes(mesh: &Mesh) -> usize {
    std::mem::size_of_val(mesh.indices.as_slice())
}

fn allocations(mesh: &Mesh) -> (*const Vertex, *const u32) {
    (mesh.vertices.as_ptr(), mesh.indices.as_ptr())
}

fn exact_geometry(a: &[Mesh], b: &[Mesh]) {
    assert!(a == b, "mesh order, material, indices or geometry changed");
    for (first, second) in a.iter().zip(b) {
        assert!(
            first.vertices.iter().zip(&second.vertices).all(|(a, b)| a
                .position
                .to_array()
                .map(f32::to_bits)
                == b.position.to_array().map(f32::to_bits)
                && a.normal.to_array().map(f32::to_bits) == b.normal.to_array().map(f32::to_bits)),
            "vertex position or normal bits changed"
        );
    }
}

#[derive(Default)]
struct Phase {
    points: usize,
    accepted_requests: usize,
    accepted_windows: usize,
    legacy_vertex_bytes: usize,
    legacy_index_bytes: usize,
    reused: usize,
    transferred: usize,
    transferred_vertex_bytes: usize,
    transferred_index_bytes: usize,
    peak_resident: usize,
    peak_cache: usize,
}

impl Phase {
    fn ask(&mut self, legacy: &mut Driver, resident: &mut Driver, camera: &Camera) -> bool {
        self.points += 1;
        let full = legacy.streamer.request(camera, 720);
        let selective = resident.streamer.request_visible(camera, 720);
        assert_eq!(selective, full, "normal request decision changed");
        self.accepted_requests += usize::from(full);
        full
    }

    fn settle(&mut self, legacy: &mut Driver, resident: &mut Driver) {
        let before: Vec<_> = resident.displayed.iter().map(allocations).collect();
        // The worker allocates its transferred rows before poll_into can
        // release old display allocations, so live pointer pairs prove
        // which existing two-buffer payloads actually moved.
        legacy.complete_latest();
        resident.complete_latest();
        let full = legacy.streamer.poll().expect("full control update");
        assert!(resident.streamer.poll_into(&mut resident.displayed, 0));
        let stats = resident.streamer.stats();
        assert_eq!(full.stats.center, stats.center);
        assert_eq!(full.stats.generation, stats.generation);
        assert_eq!(full.stats.dimensions, stats.dimensions);
        assert_eq!(full.stats.chunks, stats.chunks);
        assert_eq!(full.stats.vertices, stats.vertices);
        assert_eq!(full.stats.triangles, stats.triangles);
        assert_eq!(resident.displayed.len(), 25);
        exact_geometry(&full.meshes, &resident.displayed);
        legacy.displayed = full.meshes;
        let (reused, transferred, bytes) = resident.streamer.transfer_counts();
        let (mut allocated_vertices, mut allocated_indices, mut kept) = (0, 0, 0);
        for mesh in &resident.displayed {
            if before.contains(&allocations(mesh)) {
                kept += 1;
            } else {
                allocated_vertices += vertices_bytes(mesh);
                allocated_indices += indices_bytes(mesh);
            }
        }
        assert_eq!(reused, kept);
        assert_eq!(reused + transferred, 25);
        assert_eq!(bytes, allocated_vertices + allocated_indices);
        self.accepted_windows += 1;
        self.reused += reused;
        self.transferred += transferred;
        self.transferred_vertex_bytes += allocated_vertices;
        self.transferred_index_bytes += allocated_indices;
        self.legacy_vertex_bytes += legacy.displayed.iter().map(vertices_bytes).sum::<usize>();
        self.legacy_index_bytes += legacy.displayed.iter().map(indices_bytes).sum::<usize>();
        self.peak_resident = self.peak_resident.max(
            resident.displayed.capacity() * size_of::<Mesh>()
                + resident.displayed.iter().map(mesh_bytes).sum::<usize>(),
        );
        self.peak_cache = self.peak_cache.max(stats.cache_bytes);
    }

    fn report(&self, n: u32, name: &str, windows: usize, legacy_bytes: usize) {
        assert_eq!(self.accepted_windows, windows);
        assert_eq!(
            self.legacy_vertex_bytes + self.legacy_index_bytes,
            legacy_bytes
        );
        assert_eq!(self.reused + self.transferred, 25 * windows);
        println!(
            "{}",
            serde_json::json!({
                "n": n, "phase": name, "positions": self.points,
                "accepted_requests": self.accepted_requests, "accepted_windows": self.accepted_windows,
                "legacy_vertex_bytes": self.legacy_vertex_bytes,
                "legacy_index_bytes": self.legacy_index_bytes,
                "reused_tiles": self.reused, "transferred_tiles": self.transferred,
                "transferred_vertex_bytes": self.transferred_vertex_bytes,
                "transferred_index_bytes": self.transferred_index_bytes,
                "transferred_vertex_index_buffers": 2 * self.transferred,
                "peak_display_vector_capacity_bytes": self.peak_resident,
                "peak_worker_cache_bytes": self.peak_cache,
            })
        );
    }
}

#[test]
#[ignore = "R97 exact comparison for the ordinary 601-frame terrain flight"]
fn r97_ordinary_flight_transfer_delta() {
    for n in [32, 64] {
        let mut scene = Scene::parse(include_str!("../examples/terrain.scene.json")).unwrap();
        let source = &mut scene.objects[0];
        let Geometry::Terrain(terrain) = &mut source.geometry else {
            unreachable!();
        };
        terrain.resolution = n;
        let terrain = terrain.clone();
        let base = Generated {
            meshes: Vec::new(),
            camera: scene.camera,
            light: scene.light,
        };
        let mut legacy = Driver::new(source, &base, &terrain);
        let mut resident = Driver::new(source, &base, &terrain);
        let path: Vec<Camera> = (0..=600)
            .map(|frame| {
                let t = frame as f32 / 60.;
                let delta = Vec3::new(20. * t, (t * 0.38).sin() * 4., -30. * t);
                Camera {
                    eye: scene.camera.eye + delta,
                    target: scene.camera.target + delta,
                    ..scene.camera
                }
            })
            .collect();
        // These reference byte totals (lengths, not capacities) are from the
        // independently instrumented frozen R96 benchmark.
        let expected = if n == 32 {
            [
                (1, 1_267_800),
                (31, 39_301_800),
                (31, 39_301_800),
                (12, 15_213_600),
            ]
        } else {
            [
                (1, 4_992_600),
                (34, 168_779_376),
                (35, 174_048_840),
                (12, 59_911_200),
            ]
        };
        for ((name, range), (windows, bytes)) in [
            ("cold", vec![0]),
            ("steady", (1..=600).collect()),
            ("revisit", (0..600).rev().collect()),
        ]
        .into_iter()
        .zip(expected)
        {
            let mut phase = Phase::default();
            for frame in range {
                if phase.ask(&mut legacy, &mut resident, &path[frame]) {
                    phase.settle(&mut legacy, &mut resident);
                }
            }
            phase.report(n, name, windows, bytes);
        }

        let mut phase = Phase::default();
        let mut prior = 0;
        for round in 0..12 {
            // Same submitted views and last accepted receipt as the R96
            // gated churn. Here the retired worker is held before work,
            // not after its first clone: compare only published transfers.
            let start = if prior < 300 { 360 } else { 40 } + (round * 7) % 45;
            assert!(phase.ask(&mut legacy, &mut resident, &path[start]));
            let old_full = legacy.take_pending();
            let old_resident = resident.take_pending();
            for offset in [26, 52, 78, 104] {
                prior = start + offset;
                assert!(phase.ask(&mut legacy, &mut resident, &path[prior]));
            }
            legacy.reject_retired(old_full);
            resident.reject_retired(old_resident);
            assert!(legacy.streamer.poll().is_none());
            assert!(!resident.streamer.poll_into(&mut resident.displayed, 0));
            phase.settle(&mut legacy, &mut resident);
        }
        assert_eq!(phase.accepted_requests, 60);
        let (windows, bytes) = expected[3];
        phase.report(n, "churn_published_only", windows, bytes);
    }
}
