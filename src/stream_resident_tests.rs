//! Deterministic requests and exact present/retain checks; no timing assumptions.
use super::*;
use std::collections::BTreeMap;

// Expected R96 radius-two order: first squared radius, then z, then x.
// This fixed list is not generated with the production sorter.
const WINDOW_5X5: [[i32; 2]; 25] = [
    [0, 0],
    [0, -1],
    [-1, 0],
    [1, 0],
    [0, 1],
    [-1, -1],
    [1, -1],
    [-1, 1],
    [1, 1],
    [0, -2],
    [-2, 0],
    [2, 0],
    [0, 2],
    [-1, -2],
    [1, -2],
    [-2, -1],
    [2, -1],
    [-2, 1],
    [2, 1],
    [-1, 2],
    [1, 2],
    [-2, -2],
    [2, -2],
    [-2, 2],
    [2, 2],
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TileBuffers {
    vertices: *const Vertex,
    indices: *const u32,
}

fn tile_buffers(meshes: &[Mesh], center: [i32; 2]) -> BTreeMap<[i32; 2], TileBuffers> {
    assert_eq!(meshes.len(), 25);
    meshes
        .iter()
        .zip(WINDOW_5X5)
        .map(|(m, [dx, dz])| {
            (
                [center[0] + dx, center[1] + dz],
                TileBuffers {
                    vertices: m.vertices.as_ptr(),
                    indices: m.indices.as_ptr(),
                },
            )
        })
        .collect()
}

// For a single fixed LOD, every intersecting coordinate must move its two
// existing allocations. The values above are used only for equality; no
// old address is dereferenced after a window moves or retires.
fn assert_fixed_lod_overlap(
    old: &BTreeMap<[i32; 2], TileBuffers>,
    new: &BTreeMap<[i32; 2], TileBuffers>,
    reused: usize,
) {
    let mut matched = 0;
    for (coord, after) in new {
        if let Some(before) = old.get(coord) {
            assert_eq!(after, before, "tile allocation changed at {coord:?}");
            matched += 1;
        }
    }
    assert_eq!(matched, reused);
}

fn assert_5x5_order(meshes: &[Mesh], center: [i32; 2], placement: &Placement, step: f32) {
    assert_eq!(meshes.len(), 25);
    for (mesh, [dx, dz]) in meshes.iter().zip(WINDOW_5X5) {
        let origin = [placement.position.x, placement.position.z];
        let key = [center[0] + dx, center[1] + dz];
        let want = |i: usize| {
            [
                (origin[i] + key[i] as f32 * step).to_bits(),
                (origin[i] + (key[i] + 1) as f32 * step).to_bits(),
            ]
        };
        let span = |axis: usize| {
            let coord = |v: &Vertex| {
                if axis == 0 {
                    v.position.x
                } else {
                    v.position.z
                }
            };
            let lo = mesh
                .vertices
                .iter()
                .map(coord)
                .min_by(f32::total_cmp)
                .unwrap();
            let hi = mesh
                .vertices
                .iter()
                .map(coord)
                .max_by(f32::total_cmp)
                .unwrap();
            [lo.to_bits(), hi.to_bits()]
        };
        assert_eq!(span(0), want(0), "x extent at tile {key:?}");
        assert_eq!(span(1), want(1), "z extent at tile {key:?}");
    }
}

fn seam_rows(mesh: &Mesh, axis: usize, plane: f32, lattice: usize) -> Vec<[u32; 6]> {
    let (fixed, along) = if axis == 0 { (0, 2) } else { (2, 0) };
    let p = |v: &Vertex, axis| v.position.to_array()[axis];
    let mut edge: Vec<_> = mesh
        .vertices
        .iter()
        .enumerate()
        .filter(|(_, v)| p(v, fixed) == plane)
        .collect();
    edge.sort_unstable_by(|(_, a), (_, b)| p(a, along).total_cmp(&p(b, along)));
    assert_eq!(edge.len(), lattice + 1);
    assert!(edge
        .windows(2)
        .all(|pair| p(pair[0].1, along) < p(pair[1].1, along)));
    let mut rank = vec![None; mesh.vertices.len()];
    for (i, (vertex_index, _)) in edge.iter().enumerate() {
        rank[*vertex_index] = Some(i);
    }
    let mut spans = Vec::new();
    for &[a, b, c] in mesh.indices.as_chunks::<3>().0 {
        for (x, y) in [(a, b), (b, c), (c, a)] {
            if let (Some(x), Some(y)) = (rank[x as usize], rank[y as usize]) {
                spans.push((x.min(y), x.max(y)));
            }
        }
    }
    spans.sort_unstable();
    assert!(spans.into_iter().eq((0..lattice).map(|i| (i, i + 1))));
    edge.into_iter()
        .map(|(_, v)| {
            let [x, y, z] = v.position.to_array();
            let [nx, ny, nz] = v.normal.to_array();
            [x, y, z, nx, ny, nz].map(f32::to_bits)
        })
        .collect()
}

#[cfg(feature = "desktop")]
fn exact_frame(world: &crate::scene::Generated, size: [u32; 2]) -> (Vec<u32>, Vec<u32>) {
    use crate::render::Renderer;
    let mut renderer = Renderer::new();
    renderer.enable_replay_phases();
    renderer
        .render(world, &world.camera, size[0], size[1])
        .unwrap();
    (
        renderer.pixels().to_vec(),
        renderer
            .replay_frame()
            .1
            .iter()
            .map(|z| z.to_bits())
            .collect(),
    )
}

fn valley(resolution: u32, fixed_lod: bool) -> (Generated, Object, Terrain) {
    let mut scene =
        crate::scene::Scene::parse(include_str!("../examples/terrain.scene.json")).unwrap();
    let mut source = scene.objects.remove(0);
    let Geometry::Terrain(terrain) = &mut source.geometry else {
        unreachable!();
    };
    terrain.resolution = resolution;
    if fixed_lod {
        terrain.lod_pixels = 0.;
    }
    let terrain = terrain.clone();
    // Real permanent meshes coexist with the streamed suffix. Compare and
    // track the prefix too, so accidental truncate/replace is observable.
    let mut base = crate::scene::Scene::parse(include_str!("../examples/human.scene.json"))
        .unwrap()
        .generate()
        .unwrap();
    base.camera = scene.camera;
    base.light = scene.light;
    (base, source, terrain)
}

fn controlled_stream(
    source: &Object,
    base: &Generated,
    terrain: &Terrain,
) -> (TerrainStreamer, Worker) {
    let mut stream = TerrainStreamer::new(source, base).unwrap();
    // Stop the idle runtime thread before the first request. The test drives
    // its actual Mailbox and Worker synchronously to choose delivery order.
    // No sleeping, races, extra test scheduler, or mock geometry.
    stream.shared.state.lock().unwrap().closed = true;
    stream.shared.wake.notify_one();
    stream.worker.take().unwrap().join().unwrap();
    stream.shared = Arc::new(Mailbox::default());
    let worker = Worker::new(terrain.clone(), stream.window);
    (stream, worker)
}

fn take_demand(stream: &TerrainStreamer) -> Demand {
    stream
        .shared
        .state
        .lock()
        .unwrap()
        .pending
        .take()
        .expect("queued camera")
}

fn build_and_publish(stream: &TerrainStreamer, worker: &mut Worker) {
    let demand = take_demand(stream);
    let ready = worker.build(&stream.shared, demand).expect("latest camera");
    stream.shared.publish(ready);
}

fn exact_meshes(a: &[Mesh], b: &[Mesh]) {
    assert_eq!(a, b); // includes mesh order, exact ordered indices and materials
    let words = |v: &Vertex| {
        let [x, y, z] = v.position.to_array();
        let [nx, ny, nz] = v.normal.to_array();
        [x, y, z, nx, ny, nz].map(f32::to_bits)
    };
    for (a, b) in a.iter().zip(b) {
        assert!(a
            .vertices
            .iter()
            .map(words)
            .eq(b.vertices.iter().map(words)));
    }
}

fn movement(c: Camera, offset: Vec3) -> Camera {
    Camera {
        eye: c.eye + offset,
        target: c.target + offset,
        ..c
    }
}

fn payload_bytes(mesh: &Mesh) -> usize {
    mesh.vertices.len() * size_of::<Vertex>() + mesh.indices.len() * size_of::<u32>()
}

#[test]
fn resident_axis_shift_and_reverse_move_twenty_exact_tiles_and_transfer_five() {
    let (base, source, terrain) = valley(32, true);
    let first = base.meshes.len();
    let placement = Placement::from(&source);
    let (mut reference, mut reference_worker) = controlled_stream(&source, &base, &terrain);
    let (mut resident, mut worker) = controlled_stream(&source, &base, &terrain);
    let mut displayed = base.clone();
    let mut full = base.clone();
    let permanent: Vec<_> = displayed
        .meshes
        .iter()
        .map(|m| (m.vertices.as_ptr(), m.indices.as_ptr()))
        .collect();
    let b = movement(base.camera, Vec3::X * terrain.chunk_size);
    let mut previous = BTreeMap::new();
    let mut origin = None;
    for (turn, camera) in [base.camera, b, base.camera].into_iter().enumerate() {
        assert!(reference.request(&camera, 720));
        assert!(resident.request_visible(&camera, 720));
        build_and_publish(&reference, &mut reference_worker);
        build_and_publish(&resident, &mut worker);
        let mut complete = reference.poll().unwrap();
        full.meshes.truncate(first);
        full.meshes.append(&mut complete.meshes);
        assert!(resident.poll_into(&mut displayed.meshes, first));
        assert!(!resident.poll_into(&mut displayed.meshes, first));
        let center = resident.stats().center;
        let start = *origin.get_or_insert(center);
        assert_eq!(center, [start[0] + i32::from(turn == 1), start[1]]);
        assert_eq!(center, complete.stats.center);
        assert_5x5_order(
            &displayed.meshes[first..],
            center,
            &placement,
            terrain.chunk_size,
        );
        let center_tile = &displayed.meshes[first];
        for (axis, offset, origin) in [(0, 3, placement.position.x), (1, 4, placement.position.z)] {
            let plane = origin + (center[axis] + 1) as f32 * terrain.chunk_size;
            assert_eq!(
                seam_rows(center_tile, axis, plane, terrain.resolution as usize),
                seam_rows(
                    &displayed.meshes[first + offset],
                    axis,
                    plane,
                    terrain.resolution as usize
                )
            );
        }
        exact_meshes(&full.meshes, &displayed.meshes);
        assert!(displayed.meshes[..first]
            .iter()
            .map(|m| (m.vertices.as_ptr(), m.indices.as_ptr()))
            .eq(permanent.iter().copied()));
        let receipts = tile_buffers(&displayed.meshes[first..], center);
        let (reused, transferred, bytes) = resident.transfer_counts();
        let keep = if turn == 0 { 0 } else { 20 };
        assert_eq!((reused, transferred), (keep, 25 - keep));
        assert_fixed_lod_overlap(&previous, &receipts, keep);
        let expected_bytes = displayed.meshes[first..]
            .iter()
            .zip(WINDOW_5X5)
            .filter(|(_, [dx, dz])| !previous.contains_key(&[center[0] + dx, center[1] + dz]))
            .map(|(m, _)| payload_bytes(m))
            .sum::<usize>();
        assert_eq!(bytes, expected_bytes);
        previous = receipts;
        #[cfg(feature = "desktop")]
        {
            displayed.camera = camera;
            full.camera = camera;
            assert_eq!(
                exact_frame(&displayed, [113, 67]),
                exact_frame(&full, [113, 67])
            );
        }
        assert!(
            !resident.request_visible(&camera, 720),
            "identical view must not dispatch"
        );
    }
}

#[test]
fn unaccepted_overlapping_result_never_claims_tiles_from_a_visible_generation() {
    let (base, source, terrain) = valley(32, true);
    let first = base.meshes.len();
    let (mut resident, mut worker) = controlled_stream(&source, &base, &terrain);
    let (mut full, mut full_worker) = controlled_stream(&source, &base, &terrain);
    let mut displayed = base.clone();
    let a = base.camera;
    let step = Vec3::X * terrain.chunk_size;
    let b = movement(a, step);
    let c = movement(a, 2. * step);
    assert!(resident.request_visible(&a, 720));
    build_and_publish(&resident, &mut worker);
    assert!(resident.poll_into(&mut displayed.meshes, first));
    let old_center = resident.stats().center;
    let old_generation = resident.stats().generation;
    let old_buffers = tile_buffers(&displayed.meshes[first..], old_center);
    let snapshot = displayed.meshes.clone();
    displayed.camera = c;
    #[cfg(feature = "desktop")]
    let fallback_frame = exact_frame(&displayed, [113, 67]);

    assert!(resident.request_visible(&b, 720));
    let b_demand = take_demand(&resident);
    assert_eq!(b_demand.view.center, [old_center[0] + 1, old_center[1]]);
    // Build B to warm the real cache, but deliberately hold delivery.
    let late = worker.build(&resident.shared, b_demand).unwrap();
    assert!(resident.request_visible(&c, 720));
    resident.shared.publish(late);
    assert!(!resident.poll_into(&mut displayed.meshes, first));
    assert_eq!(resident.stats().generation, old_generation);
    assert_eq!(
        tile_buffers(&displayed.meshes[first..], old_center),
        old_buffers
    );
    exact_meshes(&displayed.meshes, &snapshot);
    #[cfg(feature = "desktop")]
    assert_eq!(exact_frame(&displayed, [113, 67]), fallback_frame);

    build_and_publish(&resident, &mut worker);
    assert!(resident.poll_into(&mut displayed.meshes, first));
    let center = resident.stats().center;
    assert_eq!(center, [old_center[0] + 2, old_center[1]]);
    assert!(resident.stats().generation > old_generation);
    let (reused, transferred, bytes) = resident.transfer_counts();
    assert_eq!((reused, transferred), (15, 10));
    let new_buffers = tile_buffers(&displayed.meshes[first..], center);
    assert_fixed_lod_overlap(&old_buffers, &new_buffers, 15);
    let expected_bytes = displayed.meshes[first..]
        .iter()
        .zip(WINDOW_5X5)
        .filter(|(_, [dx, dz])| !old_buffers.contains_key(&[center[0] + dx, center[1] + dz]))
        .map(|(m, _)| payload_bytes(m))
        .sum::<usize>();
    assert_eq!(bytes, expected_bytes);
    assert_5x5_order(
        &displayed.meshes[first..],
        center,
        &Placement::from(&source),
        terrain.chunk_size,
    );
    assert!(full.request(&c, 720));
    build_and_publish(&full, &mut full_worker);
    let mut expected = base;
    expected.meshes.append(&mut full.poll().unwrap().meshes);
    expected.camera = c;
    exact_meshes(&displayed.meshes, &expected.meshes);
    #[cfg(feature = "desktop")]
    assert_eq!(
        exact_frame(&displayed, [113, 67]),
        exact_frame(&expected, [113, 67])
    );
}

#[test]
fn resident_lod_replaces_changed_tiles_and_preserves_mixed_seams() {
    let (base, mut source, _) = valley(32, false);
    let terrain = Terrain {
        seed: 17,
        min_chunk: [0, 0],
        chunks: [1, 1],
        chunk_size: 12.,
        height: 7.,
        resolution: 32,
        lod_pixels: 3.,
    };
    source.geometry = Geometry::Terrain(terrain.clone());
    let first = base.meshes.len();
    let (mut reference, mut reference_worker) = controlled_stream(&source, &base, &terrain);
    let (mut resident, mut worker) = controlled_stream(&source, &base, &terrain);
    let mut displayed = base.clone();
    let camera = |x, y| Camera {
        eye: Vec3::new(x, y, 1.),
        target: Vec3::new(x, 0., 0.5),
        fov_y_deg: 48.,
    };
    let mut prev = None::<([usize; 25], BTreeMap<[i32; 2], TileBuffers>)>;
    let mut mixed = 0;
    for c in [
        camera(7., 7.),
        camera(4., 7.),
        camera(4., 900.),
        camera(7., 7.),
    ] {
        assert!(reference.request(&c, 720));
        assert!(resident.request_visible(&c, 720));
        build_and_publish(&reference, &mut reference_worker);
        build_and_publish(&resident, &mut worker);
        let complete = reference.poll().unwrap();
        assert!(resident.poll_into(&mut displayed.meshes, first));
        assert_eq!(resident.stats().center, [0, 0]);
        let meshes = &displayed.meshes[first..];
        exact_meshes(meshes, &complete.meshes);
        let n = std::array::from_fn(|i| meshes[i].indices.len());
        let buffers = tile_buffers(meshes, [0, 0]);
        if let Some((old_n, old)) = prev {
            let mut keep = 0;
            let mut expected_bytes = 0;
            for (i, key) in WINDOW_5X5.iter().enumerate() {
                if n[i] == old_n[i] {
                    assert_eq!(buffers[key], old[key], "unchanged tile {key:?}");
                    keep += 1;
                } else {
                    assert_ne!(
                        buffers[key], old[key],
                        "same coordinate but a new LOD {key:?}"
                    );
                    expected_bytes += payload_bytes(&meshes[i]);
                }
            }
            assert!(keep < 25, "exercise an actual LOD transition");
            assert_eq!(
                resident.transfer_counts(),
                (keep, 25 - keep, expected_bytes)
            );
        }
        prev = Some((n, buffers));
        for (i, key) in WINDOW_5X5.iter().enumerate() {
            for axis in 0..2 {
                let mut next = *key;
                next[axis] += 1;
                if let Some(j) = WINDOW_5X5.iter().position(|k| *k == next) {
                    if n[i] != n[j] {
                        let plane = next[axis] as f32 * terrain.chunk_size;
                        assert_eq!(
                            seam_rows(&meshes[i], axis, plane, 32),
                            seam_rows(&meshes[j], axis, plane, 32)
                        );
                        mixed += 1;
                    }
                }
            }
        }
    }
    assert!(
        mixed > 0,
        "at least one adjacent coarse/fine pair must be exercised"
    );
}

#[test]
fn malformed_visible_base_leaves_frame_intact_and_retries_full_at_the_same_camera() {
    let (base, source, terrain) = valley(32, true);
    let first = base.meshes.len();
    let (mut resident, mut worker) = controlled_stream(&source, &base, &terrain);
    let (mut reference, mut reference_worker) = controlled_stream(&source, &base, &terrain);
    let mut displayed = base.clone();
    let a = base.camera;
    let b = movement(a, Vec3::X * terrain.chunk_size);
    assert!(resident.request_visible(&a, 720));
    build_and_publish(&resident, &mut worker);
    assert!(resident.poll_into(&mut displayed.meshes, first));
    let visible = resident.stats();
    assert!(resident.request_visible(&b, 720));
    build_and_publish(&resident, &mut worker);

    // A's center is requested in B, but exactly identical geometry with new
    // storage is not the certified resident. Keep the old allocation alive
    // through the check so its address cannot be recycled by the allocator.
    let sampled = displayed.meshes[first].clone();
    let original_center = std::mem::replace(&mut displayed.meshes[first], sampled);
    assert_ne!(
        original_center.vertices.as_ptr(),
        displayed.meshes[first].vertices.as_ptr()
    );
    let invalid_base = tile_buffers(&displayed.meshes[first..], visible.center);
    let prior = displayed.meshes.clone();
    displayed.camera = b;
    #[cfg(feature = "desktop")]
    let fallback = exact_frame(&displayed, [113, 67]);
    assert!(!resident.poll_into(&mut displayed.meshes, first));
    assert_eq!(resident.stats().generation, visible.generation);
    assert_eq!(
        tile_buffers(&displayed.meshes[first..], visible.center),
        invalid_base
    );
    exact_meshes(&displayed.meshes, &prior);
    #[cfg(feature = "desktop")]
    assert_eq!(exact_frame(&displayed, [113, 67]), fallback);

    assert!(
        resident.request_visible(&b, 720),
        "the same camera must allow one full repair"
    );
    assert!(
        !resident.request_visible(&b, 720),
        "no duplicate repair while queued"
    );
    build_and_publish(&resident, &mut worker);
    assert!(resident.poll_into(&mut displayed.meshes, first));
    let count = displayed.meshes[first..].iter().map(payload_bytes).sum();
    assert_eq!(resident.transfer_counts(), (0, 25, count));
    assert_eq!(
        resident.stats().center,
        [visible.center[0] + 1, visible.center[1]]
    );
    assert!(!resident.request_visible(&b, 720), "repair flag consumed");
    assert!(!resident.poll_into(&mut displayed.meshes, first));
    drop(original_center);

    assert!(reference.request(&b, 720));
    build_and_publish(&reference, &mut reference_worker);
    let mut full = base;
    full.camera = b;
    full.meshes.append(&mut reference.poll().unwrap().meshes);
    exact_meshes(&displayed.meshes, &full.meshes);
    #[cfg(feature = "desktop")]
    assert_eq!(
        exact_frame(&displayed, [113, 67]),
        exact_frame(&full, [113, 67])
    );
}
