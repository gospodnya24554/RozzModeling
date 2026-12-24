//! Exercise the real pinned context, worker, presenter and raw CPU depth.
use super::*;
use std::path::Path;

fn small_structure() -> Scene {
    Scene::parse(
        r#"{
          "version":1,
          "camera":{"eye":[48,60,55],"target":[49,59,58],"fov_y_deg":80},
          "light":{"direction":[0.2,0.4,-0.6],"color":[0.4,0.12,0.18],"intensity":0.4},
          "objects":[
            {"id":"survey-hut","position":[0.05,0.86,0.05],
             "geometry":{"kind":"box","size":[0.65,1.3,0.75]},
             "material":{"base_color":[0.04,0.31,0.75],"roughness":0.39,"metallic":0.22}},
            {"id":"painted-sign","position":[0.04,1.07,0.46],
             "geometry":{"kind":"mesh","positions":[[-0.22,-0.1,-0.0],[0.2,-0.1,0],[0.18,0.08,0],[-0.17,0.09,0]],
              "normals":[[0,-0.0,1],[0,0,1],[0,0,1],[0,0,1]],"indices":[2,0,1,3,0,2]},
             "material":{"base_color":[1,0.52,0.08],"roughness":0.4,"metallic":0.05}}
          ]
        }"#,
    )
    .unwrap()
}

fn pose_bits(c: Camera) -> ([u32; 3], [u32; 3], u32) {
    (
        c.eye.to_array().map(f32::to_bits),
        c.target.to_array().map(f32::to_bits),
        c.fov_y_deg.to_bits(),
    )
}
fn light_bits(l: Light) -> ([u32; 3], [u32; 3], u32) {
    (
        l.direction.to_array().map(f32::to_bits),
        l.color.to_array().map(f32::to_bits),
        l.intensity.to_bits(),
    )
}
fn depth_bits(depth: &[f32]) -> Vec<u32> {
    depth.iter().map(|d| d.to_bits()).collect()
}

fn native_draw(scene: &Scene) -> Pixels {
    let mut renderer = Renderer::new();
    renderer.enable_replay_phases();
    draw(&mut renderer, &scene.generate().unwrap())
}

fn in_front_word(combined: u32, terrain: u32) -> bool {
    let (a, b) = (f32::from_bits(combined), f32::from_bits(terrain));
    // Raster depth is positive reciprocal eye depth; a greater value wins.
    b.is_finite() && b > 0. && a.is_finite() && a > b + 1e-5
}

struct ContextDraw {
    stamp: Demand,
    depth: Vec<u32>,
    // Opaque pointer IDs are only compared while one context remains alive.
    context_pni: Vec<(usize, usize, usize, usize)>,
}

fn draw_observer(
    plain_worlds: Vec<Generated>,
    terrain_meshes: usize,
    tx: SyncSender<ContextDraw>,
) -> impl for<'a> FnMut(Probe<'a>) + Send + 'static {
    move |event| {
        if let Probe::Rendered {
            demand,
            world,
            depth,
        } = event
        {
            let expected = &plain_worlds[demand.visit];
            assert_eq!(light_bits(world.light), light_bits(expected.light));
            assert_eq!(world.meshes.len(), expected.meshes.len());
            for (native, imported) in expected.meshes.iter().zip(&world.meshes) {
                mesh_words(native, imported);
                assert_eq!(native.double_sided, imported.double_sided);
                assert!(imported.vertex_rgb.is_none());
            }
            tx.send(ContextDraw {
                stamp: demand,
                depth: depth_bits(depth),
                context_pni: world.meshes[terrain_meshes..]
                    .iter()
                    .map(|mesh| {
                        (
                            mesh.vertices.as_ptr() as usize,
                            mesh.indices.as_ptr() as usize,
                            mesh.vertices.capacity(),
                            mesh.indices.capacity(),
                        )
                    })
                    .collect(),
            })
            .unwrap();
        }
    }
}

#[test]
fn actual_indexed_context_reuses_static_pni_across_visit_orbit_and_reset() {
    use crate::indexed_tiles::view::OrbitInput;
    let archive = Archive::new();
    let context = archive.root.join("context.scene.json");
    let source = small_structure();
    fs::write(&context, serde_json::to_vec(&source).unwrap()).unwrap();
    let terrain: Vec<_> = (0..8).map(|i| all_native(i, SCHEDULE[i])).collect();
    let combined: Vec<_> = terrain
        .iter()
        .cloned()
        .map(|mut scene| {
            scene.objects.extend(source.objects.iter().cloned());
            scene
        })
        .collect();
    let (send, received) = sync_channel(1);
    let mut viewer = IndexedViewer::with_context_hook(
        &archive.atlas,
        &archive.route,
        &context,
        true,
        draw_observer(
            combined.iter().map(|s| s.generate().unwrap()).collect(),
            2,
            send,
        ),
    )
    .unwrap();
    let first = wait_visit(&mut viewer, 0, None);
    let first_stamped = first.demand;
    assert_eq!(
        pose_bits(first.for_context_test_camera()),
        pose_bits(terrain[0].camera)
    );
    let first_draw = received.recv_timeout(TIMEOUT).unwrap();
    assert_eq!(first_draw.stamp, first_stamped);
    let expected = native_draw(&combined[0]);
    assert_eq!(first.pixels, expected.rgb);
    assert_eq!(first_draw.depth, expected.depth);
    let old = native_draw(&terrain[0]);
    assert!(old.rgb != expected.rgb);
    assert!(
        first_draw
            .depth
            .iter()
            .zip(old.depth)
            .filter(|(a, b)| in_front_word(**a, *b))
            .count()
            > 200
    );
    assert_eq!(first.read_ranges, [archive.extent(0), archive.extent(1)]);
    assert!(
        !viewer.can_capture(Some(first_stamped)),
        "v1 capture would silently omit the structures"
    );

    assert!(viewer.request_orbit(OrbitInput::Left).unwrap());
    let orbit = wait_visit(&mut viewer, 0, Some(first_stamped.generation));
    let orbit_stamp = orbit.demand;
    let orbit_draw = received.recv_timeout(TIMEOUT).unwrap();
    assert_eq!(orbit_draw.stamp, orbit_stamp);
    assert_eq!(orbit.orbit_degrees, -15);
    assert!(orbit.read_ranges.is_empty());
    assert_eq!(orbit.geometry_work.built_meshes, 0);
    // Closed-form independent 15-degree identity. No viewer orbit helper.
    let mut moved = combined[0].clone();
    let [tx, _, tz] = moved.camera.target.to_array().map(f64::from);
    let [x, _, z] = moved.camera.eye.to_array().map(f64::from);
    let cos = (6.0_f64.sqrt() + 2.0_f64.sqrt()) / 4.0;
    let sin = (2.0_f64.sqrt() - 6.0_f64.sqrt()) / 4.0;
    moved.camera.eye.x = (tx + (x - tx) * cos + (z - tz) * sin) as f32;
    moved.camera.eye.z = (tz + (z - tz) * cos - (x - tx) * sin) as f32;
    assert_eq!(
        pose_bits(orbit.for_context_test_camera()),
        pose_bits(moved.camera)
    );
    let expected = native_draw(&moved);
    assert_eq!(orbit.pixels, expected.rgb);
    assert_eq!(orbit_draw.depth, expected.depth);
    assert_eq!(first_draw.context_pni, orbit_draw.context_pni);

    assert!(viewer.request_orbit(OrbitInput::Reset).unwrap());
    let reset = wait_visit(&mut viewer, 0, Some(orbit_stamp.generation));
    let reset_stamp = reset.demand;
    let reset_draw = received.recv_timeout(TIMEOUT).unwrap();
    let expected = native_draw(&combined[0]);
    assert_eq!(reset.pixels, expected.rgb);
    assert_eq!(reset_draw.depth, expected.depth);
    assert!(reset.read_ranges.is_empty());
    assert_eq!(first_draw.context_pni, reset_draw.context_pni);

    assert!(viewer.request(1).unwrap());
    let other = wait_visit(&mut viewer, 1, Some(reset_stamp.generation));
    let other_draw = received.recv_timeout(TIMEOUT).unwrap();
    assert_eq!(other.read_ranges, [archive.extent(2), archive.extent(3)]);
    assert_eq!(other_draw.stamp, other.demand);
    let expected = native_draw(&combined[1]);
    assert_eq!(other.pixels, expected.rgb);
    assert_eq!(other_draw.depth, expected.depth);
    assert_eq!(first_draw.context_pni, other_draw.context_pni);
}

#[test]
fn replaced_indexed_context_cannot_submit_or_evict_the_last_shown_frame() {
    let archive = Archive::new();
    let context = archive.root.join("context.scene.json");
    let replacement = archive.root.join("context-other-inode.json");
    let input = serde_json::to_vec(&small_structure()).unwrap();
    fs::write(&context, &input).unwrap();
    let mut viewer =
        IndexedViewer::open_context(&archive.atlas, &archive.route, &context, true).unwrap();
    let prior = wait_visit(&mut viewer, 0, None);
    let (first, rgb) = (prior.demand, prior.pixels.clone());
    assert!(viewer.request(1).unwrap());
    while viewer.ready().is_none() {
        assert!(viewer.wait_ready_for_test(TIMEOUT));
        assert!(viewer.is_open(), "{:?}", viewer.error());
    }
    let candidate = viewer.ready().unwrap().demand;
    assert_eq!(candidate.visit, 1);
    fs::write(&replacement, &input).unwrap();
    fs::rename(&replacement, &context).unwrap();
    let mut called = false;
    assert!(!viewer
        .submit_ready(candidate, |_, _| {
            called = true;
            Ok::<(), ()>(())
        })
        .unwrap());
    assert!(!called);
    assert_eq!(viewer.current().unwrap().demand, first);
    assert_eq!(viewer.current().unwrap().pixels, rgb);
    assert_eq!(viewer.error().unwrap().code, "indexed_changed");
    assert!(!viewer.is_open() && viewer.ready().is_none());
    assert!(!viewer.request(2).unwrap());
}

fn issued_native(folder: &Path, name: &str) -> Scene {
    Scene::parse(&fs::read_to_string(folder.join(name)).unwrap()).unwrap()
}

#[test]
#[ignore = "requires pinned R124 CPU composition oracles for the issued 1024 tiles"]
fn issued_indexed_context_matches_eight_real_terrain_rgb_and_f32_depth_frames() {
    let folder = PathBuf::from(std::env::var_os("ROZZ_R125_CONTEXT_ORACLE").unwrap());
    let corpus = PathBuf::from(std::env::var_os("ROZZ_R125_TERRAIN_CORPUS").unwrap());
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(folder.join("report.json")).unwrap()).unwrap();
    let context = std::env::var_os("ROZZ_R125_CONTEXT_SOURCE").map_or_else(
        || folder.join("authored mountain structures.scene.json"),
        PathBuf::from,
    );
    let combined: Vec<_> = (0..8)
        .map(|i| issued_native(&folder, &format!("{i:02}-manual-composition.scene.json")))
        .collect();
    let expected_worlds = combined.iter().map(|s| s.generate().unwrap()).collect();
    let (send, received) = sync_channel(1);
    let mut viewer = IndexedViewer::with_context_hook(
        &corpus.join("pressure.rzim"),
        &corpus.join("visits.json"),
        &context,
        false,
        draw_observer(expected_worlds, 2, send),
    )
    .unwrap();
    let ranges: [&[[u64; 2]]; 8] = [
        &[[65600, 13080], [78680, 13080]],
        &[],
        &[[91760, 13080]],
        &[],
        &[[104840, 13080]],
        &[],
        &[],
        &[[65600, 13080], [78680, 13080]],
    ];
    let mut last = None;
    let mut context_buffers = None;
    for (visit, source) in combined.iter().enumerate() {
        if visit > 0 {
            assert!(viewer.request(visit).unwrap());
        }
        let current = wait_visit(&mut viewer, visit, last);
        let drawn = received.recv_timeout(TIMEOUT).unwrap();
        assert_eq!(drawn.stamp, current.demand);
        let expected = native_draw(source); // Separate ordinary Scene + CPU renderer.
        let terrain = issued_native(&folder, &format!("{visit:02}-terrain.scene.json"));
        let terrain_frame = native_draw(&terrain);
        assert_eq!(
            pose_bits(current.for_context_test_camera()),
            pose_bits(terrain.camera)
        );
        assert_eq!(
            light_bits(current.for_context_test_light()),
            light_bits(terrain.light)
        );
        assert_eq!(current.pixels, expected.rgb);
        assert_eq!(drawn.depth, expected.depth);
        assert_eq!(
            rgba_crc(&current.pixels),
            manifest["frames"][visit]["combined_crc"].as_u64().unwrap() as u32
        );
        assert_eq!(
            rgba_crc(&terrain_frame.rgb),
            manifest["frames"][visit]["terrain_crc"].as_u64().unwrap() as u32
        );
        assert_eq!((current.vertices, current.triangles), (630, 1050));
        assert_eq!(current.read_ranges.as_slice(), ranges[visit]);
        assert_eq!(current.raw_staging_capacity_bytes, 13_080);
        if matches!(visit, 1 | 3 | 5 | 6) {
            assert_eq!(current.geometry_work.built_meshes, 0);
        }
        if let Some(first) = &context_buffers {
            assert_eq!(first, &drawn.context_pni);
        } else {
            context_buffers = Some(drawn.context_pni);
        }
        let overlap = expected
            .depth
            .iter()
            .zip(terrain_frame.depth)
            .filter(|(a, b)| in_front_word(**a, *b))
            .count();
        assert!(
            overlap > 200,
            "expected real foreground overlap in visit {visit}: {overlap}"
        );
        println!(
            "context visit {visit} overlap {overlap}, CRC {}",
            rgba_crc(&current.pixels)
        );
        last = Some(current.demand.generation);
    }
}
