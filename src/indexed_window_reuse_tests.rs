//! Measure the actual worker's geometry Vec capacities, not process RSS.
use super::*;
use crate::indexed_tiles::view::GeometryWork;
use std::path::Path;

const NAV: [usize; 15] = [0, 1, 2, 3, 4, 5, 6, 7, 6, 5, 4, 3, 2, 1, 0];

fn words(c: Camera) -> ([u32; 3], [u32; 3], u32) {
    (
        c.eye.to_array().map(f32::to_bits),
        c.target.to_array().map(f32::to_bits),
        c.fov_y_deg.to_bits(),
    )
}

fn light_words(l: Light) -> ([u32; 3], [u32; 3], u32) {
    (
        l.direction.to_array().map(f32::to_bits),
        l.color.to_array().map(f32::to_bits),
        l.intensity.to_bits(),
    )
}

#[derive(Default)]
struct Totals {
    work: [usize; 6],
    wire: [usize; 2],
    raw_capacity: usize,
    world_capacity: usize,
    idle_world_capacity: usize,
    renderer_capacity: usize,
}

struct Iterations<'a> {
    visits: &'a [usize],
    ranges: &'a [Vec<[u64; 2]>],
    geometry_bytes: &'a [usize],
    crc: &'a [u32],
    raw_capacity: usize,
    retain: &'a [bool],
}

fn replay(
    atlas: &Path,
    route: &Path,
    reference: Vec<Generated>,
    iterations: Iterations<'_>,
) -> Totals {
    let Iterations {
        visits: navigation,
        ranges: expected_ranges,
        geometry_bytes: expected_geometry_bytes,
        crc: expected_crc,
        raw_capacity,
        retain,
    } = iterations;
    // All geometry and visual expectations are independently generated. Keep
    // this renderer on the test thread, never the active viewer's worker.
    let mut oracle = Renderer::new();
    oracle.enable_replay_phases();
    let mut expected = Vec::new();
    let mut renderer_peak = 0;
    for &visit in navigation {
        let frame = draw(&mut oracle, &reference[visit]);
        renderer_peak = renderer_peak.max(oracle.memory_bytes());
        assert_eq!(rgba_crc(&frame.rgb), expected_crc[visit]);
        expected.push(frame);
    }
    let mut expect = expected.into_iter();
    let (observed, next) = sync_channel(1);
    let mut viewer = IndexedViewer::with_hook(atlas, route, move |probe| {
        if let Probe::Rendered {
            demand,
            world,
            depth,
        } = probe
        {
            let exact = &reference[demand.visit];
            assert_eq!(words(world.camera), words(exact.camera));
            assert_eq!(light_words(world.light), light_words(exact.light));
            assert_eq!(world.meshes.len(), exact.meshes.len());
            for (native, imported) in exact.meshes.iter().zip(&world.meshes) {
                mesh_words(native, imported);
            }
            observed
                .send((
                    demand,
                    depth.iter().map(|d| d.to_bits()).collect::<Vec<_>>(),
                ))
                .unwrap();
        }
    })
    .unwrap();
    let mut totals = Totals::default();
    let mut actual_geometry = Vec::new();
    let mut actual_ranges = Vec::new();
    let mut previous = None;
    for (step, &visit) in navigation.iter().enumerate() {
        if step > 0 {
            assert!(viewer.request(visit).unwrap());
        }
        let current = wait_visit(&mut viewer, visit, previous);
        let (rendered, depth) = next.recv_timeout(TIMEOUT).expect("actual worker render");
        assert_eq!(rendered, current.demand);
        assert_eq!(current.raw_staging_capacity_bytes, raw_capacity);
        assert!(current.renderer_capacity_bytes <= renderer_peak);
        let independent = expect.next().unwrap();
        assert_eq!(current.pixels, independent.rgb, "RGB visit {visit}");
        assert_eq!(depth, independent.depth, "f32 depth visit {visit}");
        let GeometryWork {
            decoded_tiles,
            built_meshes,
            pni_allocations,
            pni_capacity_bytes,
            pni_filled_bytes,
            native_index_copy_bytes,
        } = current.geometry_work;
        let source_size = 24 * current.vertices + 12 * current.triangles;
        assert!(decoded_tiles == 0 || decoded_tiles == current.tiles.len());
        assert_eq!(built_meshes, decoded_tiles * 2);
        assert_eq!(pni_allocations, decoded_tiles * 7);
        assert_eq!(pni_filled_bytes, pni_capacity_bytes);
        assert_eq!(
            pni_capacity_bytes,
            if decoded_tiles == 0 {
                0
            } else {
                3 * source_size
            }
        );
        assert_eq!(
            native_index_copy_bytes,
            if decoded_tiles == 0 {
                0
            } else {
                24 * current.triangles
            }
        );
        for (total, value) in totals.work.iter_mut().zip([
            decoded_tiles,
            built_meshes,
            pni_allocations,
            pni_capacity_bytes,
            pni_filled_bytes,
            native_index_copy_bytes,
        ]) {
            *total += value;
        }
        totals.wire[0] += current.read_ranges.len();
        totals.wire[1] += current
            .read_ranges
            .iter()
            .map(|r| r[1] as usize)
            .sum::<usize>();
        totals.raw_capacity = totals.raw_capacity.max(current.raw_staging_capacity_bytes);
        totals.world_capacity = totals
            .world_capacity
            .max(current.world_geometry_capacity_bytes);
        assert_eq!(
            current.retained_world_capacity_bytes,
            if retain[visit] {
                current.world_geometry_capacity_bytes
            } else {
                0
            }
        );
        totals.idle_world_capacity = totals
            .idle_world_capacity
            .max(current.retained_world_capacity_bytes);
        totals.renderer_capacity = totals
            .renderer_capacity
            .max(current.renderer_capacity_bytes);
        assert_eq!(
            current.world_geometry_capacity_bytes,
            source_size + current.tiles.len() * size_of::<Mesh>()
        );
        actual_geometry.push(pni_capacity_bytes);
        actual_ranges.push(current.read_ranges.clone());
        previous = Some(current.demand.generation);
    }
    viewer.close();
    println!("r119 actual: world(decoded_tiles,built_meshes,pni_allocations,pni_capacity_alloc_bytes,pni_filled_logical_bytes,native_index_copy_bytes)={:?}, selected_read(calls,bytes)={:?}, raw_capacity={}, world_capacity={}, idle_world_capacity={}, renderer_capacity={}, per_step={:?}", totals.work, totals.wire, totals.raw_capacity, totals.world_capacity, totals.idle_world_capacity, totals.renderer_capacity, actual_geometry);
    assert_eq!(actual_geometry, expected_geometry_bytes, "selected geometry backing allocations per presented camera (before change every camera decoded and generated again)");
    assert_eq!(
        actual_ranges, expected_ranges,
        "exact demanded selected pread ranges per presented camera"
    );
    totals
}

#[test]
fn new_camera_on_identical_presented_tiles_keeps_exact_color_depth_and_does_not_rebuild() {
    let source = Archive::new();
    // Same exact ordered set, all different authored views; independent scene
    // precomputes real changed pixels and does not rely on candidate world.
    let sets = [[0, 1], [0, 1], [1, 2], [1, 2]];
    let mut route_visits = Vec::new();
    let mut reference = Vec::new();
    let mut crc = Vec::new();
    for (visit, ids) in sets.into_iter().enumerate() {
        let mut scene = all_native(visit, ids);
        scene.camera.eye.x += visit as f32 * 0.13;
        route_visits.push(json!({"tiles": ids, "camera": scene.camera}));
        let world = scene.generate().unwrap();
        let mut renderer = Renderer::new();
        renderer.enable_replay_phases();
        crc.push(rgba_crc(&draw(&mut renderer, &world).rgb));
        reference.push(world);
    }
    assert_eq!(
        crc.iter().collect::<std::collections::BTreeSet<_>>().len(),
        4
    );
    fs::write(
        &source.route,
        serde_json::to_vec(&json!({"version":1,"light": light(),"visits":route_visits})).unwrap(),
    )
    .unwrap();
    let ext = |i| source.extent(i);
    let want_ranges = [
        vec![ext(0), ext(1)],
        vec![],
        vec![ext(2)],
        vec![],
        vec![],
        vec![ext(0), ext(1)],
        vec![],
    ];
    let want_bytes = [4320, 0, 4320, 0, 0, 4320, 0];
    replay(
        &source.atlas,
        &source.route,
        reference,
        Iterations {
            visits: &[0, 1, 2, 3, 2, 1, 0],
            ranges: &want_ranges,
            geometry_bytes: &want_bytes,
            crc: &crc,
            raw_capacity: 720,
            retain: &[true; 4],
        },
    );
}

#[test]
#[ignore = "requires issued 1024-tile terrain and max-tile external oracles"]
fn issued_terrain_and_max_payload_camera_sweeps_measure_exact_geometry_work() {
    let root = PathBuf::from(
        std::env::var_os("ROZZ_R119_WORLD_ORACLE").expect("prepared actual CLI fixture directory"),
    );
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(root.join("oracle.json")).unwrap()).unwrap();
    let baseline = std::env::var_os("ROZZ_R119_BASELINE").is_some();
    for name in ["terrain-mixed", "terrain-miss-only", "full-tile-orbit"] {
        let dir = root.join(name);
        let cases = &manifest["cases"][name];
        let key = if baseline { "old" } else { "candidate" };
        let ranges = serde_json::from_value::<Vec<Vec<[u64; 2]>>>(
            cases[format!("{key}_selected_ranges")].clone(),
        )
        .unwrap();
        let bytes = serde_json::from_value::<Vec<usize>>(
            cases[format!("{key}_pni_backings_by_step")].clone(),
        )
        .unwrap();
        let crc = serde_json::from_value::<Vec<u32>>(cases["camera_crc32"].clone()).unwrap();
        let selected =
            serde_json::from_value::<Vec<Vec<usize>>>(cases["selected_sets"].clone()).unwrap();
        let retain = selected
            .iter()
            .enumerate()
            .map(|(i, a)| !baseline && selected.iter().enumerate().any(|(j, b)| j != i && a == b))
            .collect::<Vec<_>>();
        let expected = (0..8)
            .map(|i| {
                Scene::parse(
                    &fs::read_to_string(dir.join(format!("native-{i}.scene.json"))).unwrap(),
                )
                .unwrap()
                .generate()
                .unwrap()
            })
            .collect();
        println!("r119 {name} mode={key}");
        replay(
            &dir.join("pressure.rzim"),
            &dir.join("visits.json"),
            expected,
            Iterations {
                visits: &NAV,
                ranges: &ranges,
                geometry_bytes: &bytes,
                crc: &crc,
                raw_capacity: cases["raw_stage_bytes"].as_u64().unwrap() as usize,
                retain: &retain,
            },
        );
    }
}

fn orbit(source: &Archive, sets: &[[usize; 2]]) -> Vec<Pixels> {
    let mut renderer = Renderer::new();
    renderer.enable_replay_phases();
    let mut authored = Vec::new();
    let mut exact = Vec::new();
    for (visit, ids) in sets.iter().copied().enumerate() {
        let mut scene = all_native(visit, ids);
        scene.camera.eye.x += visit as f32 * 0.13;
        authored.push(json!({"tiles": ids, "camera": scene.camera}));
        exact.push(draw(&mut renderer, &scene.generate().unwrap()));
    }
    fs::write(
        &source.route,
        serde_json::to_vec(&json!({"version":1,"light": light(),"visits":authored})).unwrap(),
    )
    .unwrap();
    exact
}

#[test]
fn cached_world_rechecks_the_atlas_and_route_before_touching_pixels_or_depth() {
    use std::os::unix::fs::FileExt;
    for change_atlas in [true, false] {
        let source = Archive::new();
        let exact = orbit(&source, &[[0, 1]; 2]);
        let (entered, observed) = sync_channel(0);
        let (release, proceed) = sync_channel(0);
        let trace = Arc::new(Mutex::new(HeldTrace::default()));
        let log = Arc::clone(&trace);
        let mut viewer =
            IndexedViewer::with_hook(&source.atlas, &source.route, move |event| match event {
                Probe::BeforeWorldReuse { demand } => {
                    assert_eq!(demand.visit, 1);
                    entered.send(demand).unwrap();
                    proceed
                        .recv_timeout(TIMEOUT)
                        .expect("warmed world released");
                }
                Probe::BeforeRead { demand, tile, .. } => {
                    log.lock().unwrap().reads.push((demand.visit, tile));
                }
                Probe::Rendered { demand, depth, .. } => {
                    log.lock()
                        .unwrap()
                        .rendered
                        .push((demand.visit, depth.iter().map(|x| x.to_bits()).collect()));
                }
                Probe::Failed { demand, depth } => {
                    log.lock()
                        .unwrap()
                        .failed
                        .push((demand.visit, depth.iter().map(|x| x.to_bits()).collect()));
                }
                _ => {}
            })
            .unwrap();
        let before = wait_visit(&mut viewer, 0, None);
        assert_eq!(before.pixels, exact[0].rgb);
        assert_eq!(before.retained_world_capacity_bytes, 1728);
        let old = Visible::snapshot(before);
        assert!(viewer.request(1).unwrap());
        let demand = observed
            .recv_timeout(TIMEOUT)
            .expect("hit must be witnessed before source mutation");
        assert!(demand.generation > old.generation);
        old.still_visible(&viewer);
        let path = if change_atlas {
            // Same file & size; change a payload byte with a deterministic
            // distinguishable mtime while the hot operation is held.
            let at = source.extent(0)[0] + 8;
            let atlas = fs::OpenOptions::new()
                .write(true)
                .open(&source.atlas)
                .unwrap();
            let prior_mtime = atlas.metadata().unwrap().modified().unwrap();
            atlas
                .write_all_at(&[source.bytes[at as usize] ^ 0x40], at)
                .unwrap();
            atlas
                .set_modified(prior_mtime.checked_sub(Duration::from_secs(3600)).unwrap())
                .unwrap();
            &source.atlas
        } else {
            let stage = source.root.join("equal route on a new inode");
            fs::write(&stage, fs::read(&source.route).unwrap()).unwrap();
            fs::rename(stage, &source.route).unwrap();
            &source.route
        };
        release.send(()).unwrap();
        assert!(viewer.wait_event(TIMEOUT));
        old.still_visible(&viewer);
        let error = viewer.error().unwrap();
        assert_eq!(error.code, "indexed_changed");
        assert_eq!(error.path, path.to_str().unwrap());
        assert!(!viewer.is_open());
        assert!(!viewer.request(1).unwrap());
        let checked = trace.lock().unwrap();
        assert_eq!(checked.reads, [(0, 0), (0, 1)]);
        assert_eq!(checked.rendered, [(0, exact[0].depth.clone())]);
        assert_eq!(checked.failed, [(1, exact[0].depth.clone())]);
    }
}

#[test]
fn discarded_equal_set_world_never_seeds_a_new_generation_even_on_a_b_a() {
    for selected in [0, 2] {
        let source = Archive::new();
        let exact = orbit(&source, &[[0, 1]; 3]);
        let trace = Arc::new(Mutex::new(HeldTrace::default()));
        let log = Arc::clone(&trace);
        let mut viewer =
            IndexedViewer::with_hook(&source.atlas, &source.route, move |probe| match probe {
                Probe::BeforeRead { demand, tile, .. } => {
                    log.lock().unwrap().reads.push((demand.visit, tile));
                }
                Probe::Rendered { demand, depth, .. } => {
                    log.lock()
                        .unwrap()
                        .rendered
                        .push((demand.visit, depth.iter().map(|x| x.to_bits()).collect()));
                }
                _ => {}
            })
            .unwrap();
        let old = Visible::snapshot(wait_visit(&mut viewer, 0, None));
        assert!(viewer.request(1).unwrap());
        assert!(
            viewer.wait_ready_for_test(TIMEOUT),
            "B stages with no native presentation"
        );
        let staged = viewer.ready().unwrap();
        assert_eq!(staged.demand.visit, 1);
        assert!(staged.read_ranges.is_empty());
        assert_eq!(staged.geometry_work.pni_allocations, 0);
        assert_eq!(staged.pixels, exact[1].rgb);
        let lost = staged.demand;
        assert_eq!(
            viewer.submit_ready(lost, |_, _| Err("unavailable")),
            Err("unavailable")
        );
        old.still_visible(&viewer);
        assert!(viewer.request(selected).unwrap());
        assert_eq!(
            viewer.submit_ready::<()>(lost, |_, _| panic!("lost generation reached native submit")),
            Ok(false)
        );
        old.still_visible(&viewer);
        let frame = wait_visit(&mut viewer, selected, Some(old.generation));
        assert!(frame.demand.generation > lost.generation);
        assert_eq!(frame.geometry_work.pni_allocations, 14);
        assert_eq!(frame.geometry_work.pni_capacity_bytes, 4320);
        assert_eq!(frame.read_ranges, [source.extent(0), source.extent(1)]);
        assert_eq!(frame.pixels, exact[selected].rgb);
        let measured = trace.lock().unwrap();
        assert_eq!(
            measured.reads,
            [(0, 0), (0, 1), (selected, 0), (selected, 1)]
        );
        assert_eq!(
            measured.rendered,
            [
                (0, exact[0].depth.clone()),
                (1, exact[1].depth.clone()),
                (selected, exact[selected].depth.clone())
            ]
        );
    }
}

#[test]
fn failed_selected_miss_discards_old_world_and_preserves_last_good() {
    let source = Archive::new();
    let exact = orbit(&source, &[[0, 1], [1, 2], [0, 1]]);
    source.corrupt_before_open(2);
    let trace = Arc::new(Mutex::new(HeldTrace::default()));
    let log = Arc::clone(&trace);
    let mut viewer =
        IndexedViewer::with_hook(&source.atlas, &source.route, move |probe| match probe {
            Probe::BeforeRead { demand, tile, .. } => {
                log.lock().unwrap().reads.push((demand.visit, tile))
            }
            Probe::Failed { demand, depth } => log
                .lock()
                .unwrap()
                .failed
                .push((demand.visit, depth.iter().map(|x| x.to_bits()).collect())),
            _ => {}
        })
        .unwrap();
    let old = Visible::snapshot(wait_visit(&mut viewer, 0, None));
    assert!(viewer.request(1).unwrap());
    assert!(viewer.wait_event(TIMEOUT));
    assert_eq!(viewer.error().unwrap().code, "indexed_checksum");
    old.still_visible(&viewer);
    assert!(viewer.request(2).unwrap());
    let current = wait_visit(&mut viewer, 2, Some(old.generation));
    assert_eq!(current.geometry_work.pni_allocations, 14);
    assert_eq!(current.pixels, exact[2].rgb);
    let checked = trace.lock().unwrap();
    assert_eq!(checked.reads, [(0, 0), (0, 1), (1, 2), (2, 0), (2, 1)]);
    assert_eq!(checked.failed, [(1, exact[0].depth.clone())]);
}

#[test]
fn closing_while_a_world_hit_is_held_never_renders_or_publishes_it() {
    let source = Archive::new();
    let exact = orbit(&source, &[[0, 1]; 2]);
    let (entered, held) = sync_channel(0);
    let (release, proceed) = sync_channel(0);
    let trace = Arc::new(Mutex::new(HeldTrace::default()));
    let log = Arc::clone(&trace);
    let mut viewer =
        IndexedViewer::with_hook(&source.atlas, &source.route, move |probe| match probe {
            Probe::BeforeWorldReuse { demand } => {
                entered.send(demand).unwrap();
                proceed
                    .recv_timeout(TIMEOUT)
                    .expect("release cancelled worker");
            }
            Probe::BeforeRead { demand, tile, .. } => {
                log.lock().unwrap().reads.push((demand.visit, tile))
            }
            Probe::Rendered { demand, depth, .. } => log
                .lock()
                .unwrap()
                .rendered
                .push((demand.visit, depth.iter().map(|x| x.to_bits()).collect())),
            _ => {}
        })
        .unwrap();
    let old = Visible::snapshot(wait_visit(&mut viewer, 0, None));
    assert!(viewer.request(1).unwrap());
    assert_eq!(held.recv_timeout(TIMEOUT).unwrap().visit, 1);
    viewer.close();
    old.still_visible(&viewer);
    release.send(()).unwrap();
    assert!(matches!(
        held.recv_timeout(TIMEOUT),
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected)
    ));
    assert!(!viewer.request(1).unwrap());
    let checked = trace.lock().unwrap();
    assert_eq!(checked.reads, [(0, 0), (0, 1)]);
    assert_eq!(checked.rendered, [(0, exact[0].depth.clone())]);
}
