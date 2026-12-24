//! Measure the actual private APNG pose heap, not global process memory.
use super::*;
use crate::render::Renderer;
use std::{
    cell::RefCell,
    fs::{self, File},
    io::{BufWriter, Write},
    mem::size_of,
    path::{Path, PathBuf},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

#[derive(Default, Debug, Clone)]
struct Allocation {
    outer: usize,
    vertex_allocations: usize,
    vertex_bytes: usize,
    index_allocations: usize,
    index_bytes: usize,
    index_copied: usize,
}

#[derive(Default, Debug)]
struct Frame {
    allocation: Allocation,
    // Capacity bytes: Mesh rows, posed Vertex rows, posed index rows.
    geometry: [usize; 3],
    // Capacity bytes: PreparedClip I rows, local transforms, palette, scratch P/N.
    retained_pose: [usize; 4],
    pose_peak: usize,
    raster_peak: usize,
    renderer_bytes: usize,
    rgb_stage: usize,
    vertex_filled: usize,
    pose_elapsed: Duration,
    raster_elapsed: Duration,
    checksums: [u32; 5],
    nonempty_depth: bool,
}

struct Probe {
    pending: Allocation,
    frames: Vec<Frame>,
    dump: Option<BufWriter<File>>,
}

thread_local! {
    static PROBE: RefCell<Option<Probe>> = const { RefCell::new(None) };
}

fn with_probe(f: impl FnOnce(&mut Probe)) {
    PROBE.with_borrow_mut(|probe| {
        if let Some(p) = probe {
            f(p);
        }
    });
}

pub(in super::super::super) fn enabled() -> bool {
    PROBE.with_borrow(Option::is_some)
}

pub(in super::super::super) fn clock() -> Option<Instant> {
    enabled().then(Instant::now)
}

pub(super) fn new_mesh_rows(meshes: &Vec<Mesh>) {
    with_probe(|p| {
        p.pending.outer += meshes.capacity() * size_of::<Mesh>();
    });
}

pub(super) fn new_mesh(mesh: &Mesh) {
    with_probe(|p| {
        p.pending.vertex_allocations += 1;
        p.pending.vertex_bytes += mesh.vertices.capacity() * size_of::<Vertex>();
        p.pending.index_allocations += 1;
        p.pending.index_bytes += mesh.indices.capacity() * size_of::<u32>();
        p.pending.index_copied += mesh.indices.len() * size_of::<u32>();
    });
}

pub(in super::super::super) fn pose_done<const N: usize>(
    clip: &PreparedClip<'_, N>,
    scratch: &PoseScratch,
    meshes: &Vec<Mesh>,
    overlapping: [usize; 3],
    started: Option<Instant>,
) {
    let Some(started) = started else { return };
    let elapsed = started.elapsed();
    with_probe(|p| {
        let source_indices = clip
            .meshes
            .iter()
            .map(|m| m.indices.capacity() * size_of::<u32>())
            .sum();
        let retained_pose = [
            source_indices,
            scratch.locals.capacity() * size_of::<Tr>(),
            scratch.palette.capacity() * size_of::<(DMat4, DMat3)>(),
            (scratch.positions.capacity() + scratch.normals.capacity()) * size_of::<Vec3>(),
        ];
        let geometry = [
            meshes.capacity() * size_of::<Mesh>(),
            meshes
                .iter()
                .map(|m| m.vertices.capacity() * size_of::<Vertex>())
                .sum(),
            meshes
                .iter()
                .map(|m| m.indices.capacity() * size_of::<u32>())
                .sum(),
        ];
        p.frames.push(Frame {
            allocation: std::mem::take(&mut p.pending),
            geometry,
            retained_pose,
            pose_peak: retained_pose
                .iter()
                .chain(&geometry)
                .chain(&overlapping)
                .sum(),
            pose_elapsed: elapsed,
            vertex_filled: meshes
                .iter()
                .map(|m| m.vertices.len() * size_of::<Vertex>())
                .sum(),
            ..Frame::default()
        });
    });
}

pub(in super::super::super) fn raster_done(
    meshes: &[Mesh],
    renderer: &Renderer,
    rgb: &Vec<u8>,
    elapsed: Option<Duration>,
) {
    let Some(elapsed) = elapsed else { return };
    with_probe(|p| {
        let report = p.frames.last_mut().unwrap();
        report.raster_elapsed = elapsed;
        report.renderer_bytes = renderer.memory_bytes();
        report.rgb_stage = rgb.capacity();
        report.raster_peak = report
            .geometry
            .iter()
            .chain(&report.retained_pose)
            .sum::<usize>()
            + report.renderer_bytes
            + report.rgb_stage;
        let depth = renderer.replay_frame().1;
        report.nonempty_depth = depth.iter().any(|d| d.is_finite() && *d > 0.);
        let mut crc = std::array::from_fn::<_, 5, _>(|_| crc32fast::Hasher::new());
        let mut write = |word: u32, kind: usize| {
            let bytes = word.to_le_bytes();
            crc[kind].update(&bytes);
            if let Some(sink) = &mut p.dump {
                sink.write_all(&bytes).unwrap();
            }
        };
        write(meshes.len() as u32, 2);
        for m in meshes {
            write(m.vertices.len() as u32, 2);
            write(m.indices.len() as u32, 2);
            write(u32::from(m.double_sided), 2);
            for v in m.material.base_color.to_array() {
                write(v.to_bits(), 2);
            }
            write(m.material.roughness.to_bits(), 2);
            write(m.material.metallic.to_bits(), 2);
            if let Some(ref rgb) = m.vertex_rgb {
                write(rgb.len() as u32, 2);
                for color in rgb.iter() {
                    for v in color.to_array() {
                        write(v.to_bits(), 2);
                    }
                }
            } else {
                write(0, 2);
            }
            for v in &m.vertices {
                for value in v.position.to_array() {
                    write(value.to_bits(), 0);
                }
                for value in v.normal.to_array() {
                    write(value.to_bits(), 1);
                }
            }
            for &i in &m.indices {
                write(i, 2);
            }
        }
        for &d in depth {
            write(d.to_bits(), 4);
        }
        crc[3].update(rgb);
        if let Some(sink) = &mut p.dump {
            sink.write_all(rgb).unwrap();
        }
        report.checksums = crc.map(crc32fast::Hasher::finalize);
    });
}

fn measure<T>(dump: Option<BufWriter<File>>, f: impl FnOnce() -> T) -> (T, Vec<Frame>) {
    PROBE.with_borrow_mut(|p| {
        assert!(p.is_none());
        *p = Some(Probe {
            pending: Allocation::default(),
            frames: Vec::with_capacity(64),
            dump,
        });
    });
    let result = f();
    let mut observed = PROBE.with_borrow_mut(|p| p.take().unwrap());
    if let Some(ref mut out) = observed.dump {
        out.flush().unwrap();
    }
    (result, observed.frames)
}

// Own a completely separate local output directory; cleanup cannot touch an input.
struct LabDir(PathBuf);
impl LabDir {
    fn new() -> Self {
        let n = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("rozz-r127-apng-{}-{n}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for LabDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run(source: &Path, out: &Path, clip: &str, fps: &str, size: [&str; 2]) -> serde_json::Value {
    let args = [
        "--asset",
        source.to_str().unwrap(),
        "--clip",
        clip,
        "--fps",
        fps,
        "--width",
        size[0],
        "--height",
        size[1],
        "--out",
        out.to_str().unwrap(),
    ]
    .map(str::to_owned);
    let result =
        crate::stock_top_texture_command::run_external_rig("play-external-rig", &args).unwrap();
    serde_json::from_str(&result).unwrap()
}

#[test]
fn direct_apng_allocates_pose_arrays_only_for_its_first_frame() {
    use base64::{engine::general_purpose::STANDARD, Engine};
    let room = LabDir::new();
    let source = room.0.join("source.glb");
    let png = room.0.join("actual.png");
    let content = STANDARD
        .decode(
            include_str!("../../../tests/fixtures/external-rig-r124-three-root.glb.b64")
                .split_whitespace()
                .collect::<String>(),
        )
        .unwrap();
    fs::write(&source, &content).unwrap();
    let (receipt, rows) = measure(None, || {
        run(&source, &png, "Courier shift", "4", ["195", "153"])
    });
    assert_eq!(fs::read(&source).unwrap(), content);
    assert_eq!(&fs::read(&png).unwrap()[..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(receipt["frames"].as_u64().unwrap() as usize, rows.len());
    assert!(rows.len() >= 3 && rows.iter().all(|p| p.nonempty_depth));
    assert!(rows
        .windows(2)
        .any(|p| p[0].checksums[4] != p[1].checksums[4]));
    assert_eq!(rows[0].allocation.index_copied, 36);
    assert_eq!(rows[0].allocation.vertex_allocations, 3);
    let copied = rows
        .iter()
        .map(|p| p.allocation.index_copied)
        .sum::<usize>();
    println!(
        "direct APNG allocated/copy witness: {} frames, {copied} I bytes, first {:?}",
        rows.len(),
        rows[0].allocation
    );
    assert_eq!(
        copied, 36,
        "direct APNG must not copy immutable topology on later frames"
    );
    assert!(rows[1..]
        .iter()
        .all(|p| p.allocation.vertex_allocations == 0 && p.allocation.outer == 0));
}

#[test]
#[ignore = "manual sealed original/R1 native APNG memory and float-depth laboratory"]
fn laboratory_real_direct_apng_pose_buffer_pressure() {
    let inputs = PathBuf::from(std::env::var_os("ROZZ_R127_POSE_INPUTS").unwrap());
    let dumps = std::env::var_os("ROZZ_R127_POSE_DUMPS").map(PathBuf::from);
    let only = std::env::var("ROZZ_R127_POSE_PICK").unwrap_or_default();
    if let Some(folder) = &dumps {
        fs::create_dir(folder).unwrap();
    }
    let room = LabDir::new();
    let mut count = 0;
    for (who, v, t) in [
        ("bo-aster", 25_381, 48_789),
        ("rina-oslo", 32_534, 62_767),
        ("ivo-fen", 32_457, 62_436),
    ] {
        for mode in ["original", "in-place", "travel"] {
            let source = inputs.join(format!("{who}-{mode}.glb"));
            for clip in ["Walk", "Run"] {
                let case = format!("{who}-{mode}-{clip}");
                if !only.is_empty() && !only.split(',').any(|x| case == x) {
                    continue;
                }
                count += 1;
                let dump = dumps.as_ref().map(|folder| {
                    BufWriter::new(File::create_new(folder.join(format!("{case}.pose"))).unwrap())
                });
                let out = room.0.join(format!("{case}.png"));
                let (receipt, rows) =
                    measure(dump, || run(&source, &out, clip, "24", ["320", "240"]));
                assert_eq!(receipt["vertices"], v);
                assert_eq!(receipt["triangles"], t);
                assert_eq!(receipt["frames"].as_u64().unwrap() as usize, rows.len());
                assert!(rows.iter().all(|row| row.nonempty_depth));
                let total = |f: fn(&Frame) -> usize| rows.iter().map(f).sum::<usize>();
                let max = |f: fn(&Frame) -> usize| rows.iter().map(f).max().unwrap();
                let durations = |f: fn(&Frame) -> Duration| {
                    let mut a = rows.iter().map(f).collect::<Vec<_>>();
                    a.sort_unstable();
                    [
                        a[a.len() / 2].as_secs_f64() * 1000.,
                        a[(95 * a.len()).div_ceil(100) - 1].as_secs_f64() * 1000.,
                    ]
                };
                println!("r127 pose {case} frames={} outer_new={} v_arrays={} v_capacity={} i_arrays={} i_capacity={} i_copy={} v_filled={} geometry={:?} retained_pose={:?} pose_peak={} raster_peak={} renderer={} rgb={} pose_p50_p95={:?} raster_p50_p95={:?}",
                    rows.len(), total(|x| x.allocation.outer), total(|x| x.allocation.vertex_allocations), total(|x| x.allocation.vertex_bytes),
                    total(|x| x.allocation.index_allocations), total(|x| x.allocation.index_bytes), total(|x| x.allocation.index_copied),
                    total(|x| x.vertex_filled), rows[0].geometry, rows[0].retained_pose, max(|x| x.pose_peak), max(|x| x.raster_peak),
                    max(|x| x.renderer_bytes), max(|x| x.rgb_stage), durations(|x| x.pose_elapsed), durations(|x| x.raster_elapsed));
                println!(
                    "r127 exact {case} {:?}",
                    rows.iter().map(|x| x.checksums).collect::<Vec<_>>()
                );
            }
        }
    }
    assert!(count > 0);
}

fn test_view<const N: usize>(clip: &PreparedClip<'_, N>, pose: &Pose) -> (Camera, Light) {
    let mut scene = crate::scene::Scene::demo();
    crate::frame_import(
        &mut scene,
        &crate::import::ImportReport {
            objects: pose.meshes.len(),
            vertices: clip.vertices(),
            triangles: clip.triangles(),
            min: pose.min.to_array(),
            max: pose.max.to_array(),
            warnings: Vec::new(),
        },
    );
    (scene.camera, scene.light)
}

#[test]
fn direct_apng_arena_never_lends_a_partially_invalid_late_pose() {
    use base64::{engine::general_purpose::STANDARD, Engine};
    let raw = STANDARD
        .decode(
            include_str!("../../../tests/fixtures/external-rig-r125-late-degenerate.glb.b64")
                .split_whitespace()
                .collect::<String>(),
        )
        .unwrap();
    let (clip, _) = PreparedClip::from_glb(&raw, "Authored turn").unwrap();
    // Two full valid draws, then an invalid late deformed triangle, then a
    // formerly valid time. The failed arena no longer yields any borrowed view.
    let times = [0., 0.25, 0.5, 0.25];
    let mut seq = ApngPoseSequence::new(&clip, &times, |pose| test_view(&clip, pose)).unwrap();
    let (first, _) = seq.next_frame([0; 2]).unwrap().unwrap();
    let first_pos = first.meshes[0].vertices.as_ptr();
    let first_idx = first.meshes[0].indices.as_ptr();
    let (second, _) = seq.next_frame([0; 2]).unwrap().unwrap();
    assert_eq!(second.meshes[0].vertices.as_ptr(), first_pos);
    assert_eq!(second.meshes[0].indices.as_ptr(), first_idx);
    let error = seq.next_frame([0; 2]).unwrap_err();
    assert_eq!(
        (error.code, error.path.as_str()),
        ("invalid_mesh", "objects[0].geometry.indices[0]")
    );
    assert!(seq.next_frame([0; 2]).unwrap().is_none());
    assert!(clip.pose(0.25, &mut clip.scratch()).is_ok());
}

fn exact_mesh(a: &Mesh, b: &Mesh) {
    let bits = |v: Vec3| v.to_array().map(f32::to_bits);
    assert_eq!(a.double_sided, b.double_sided);
    assert_eq!(a.indices, b.indices);
    assert_eq!(bits(a.material.base_color), bits(b.material.base_color));
    assert_eq!(
        a.material.roughness.to_bits(),
        b.material.roughness.to_bits()
    );
    assert_eq!(a.material.metallic.to_bits(), b.material.metallic.to_bits());
    assert!(a.uv.is_empty() && b.uv.is_empty());
    assert!(a.paint.is_none() && b.paint.is_none());
    assert!(a.normal_paint.is_none() && b.normal_paint.is_none());
    assert!(a.metallic_roughness.is_none() && b.metallic_roughness.is_none());
    let words = |v: &Vertex| (bits(v.position), bits(v.normal));
    assert!(a
        .vertices
        .iter()
        .map(words)
        .eq(b.vertices.iter().map(words)));
    match (&a.vertex_rgb, &b.vertex_rgb) {
        (None, None) => {}
        (Some(a), Some(b)) => assert!(Arc::ptr_eq(a, b)),
        _ => panic!("lost a proven vertex color owner"),
    }
}

#[test]
#[ignore = "manual sealed original/R1 exact fresh-vs-reused raw world and raster laboratory"]
fn laboratory_real_direct_arena_matches_every_fresh_pni_rgb_and_f32_depth() {
    let inputs = PathBuf::from(std::env::var_os("ROZZ_R127_POSE_INPUTS").unwrap());
    let pick = std::env::var("ROZZ_R127_POSE_PICK").unwrap_or_default();
    let mut frame_count = 0;
    for who in ["bo-aster", "rina-oslo", "ivo-fen"] {
        for mode in ["original", "in-place", "travel"] {
            let raw = fs::read(inputs.join(format!("{who}-{mode}.glb"))).unwrap();
            for clip_name in ["Walk", "Run"] {
                let case = format!("{who}-{mode}-{clip_name}");
                if !pick.is_empty() && !pick.split(',').any(|p| p == case) {
                    continue;
                }
                let (clip, _) = PreparedClip::from_glb(&raw, clip_name).unwrap();
                let (lo, hi) = clip.extent();
                let times: Vec<_> = (0..64)
                    .map(|i| lo + f64::from(i) / 24.)
                    .take_while(|t| *t <= hi)
                    .collect();
                let mut scratch = clip.scratch();
                let (camera, light) = test_view(&clip, &clip.pose(times[0], &mut scratch).unwrap());
                let mut stream =
                    ApngPoseSequence::new(&clip, &times, |pose| test_view(&clip, pose)).unwrap();
                let mut actual = Renderer::new();
                let mut fresh = Renderer::new();
                actual.enable_replay_phases();
                fresh.enable_replay_phases();
                let mut backing = None;
                for &t in &times {
                    let (world, interval) = stream.next_frame([0; 2]).unwrap().unwrap();
                    let pose = clip.pose(t, &mut scratch).unwrap();
                    assert_eq!(
                        (world.camera, world.light, interval),
                        (camera, light, pose.interval)
                    );
                    assert_eq!(world.meshes.len(), pose.meshes.len());
                    let ids = (
                        world.meshes.as_ptr(),
                        world
                            .meshes
                            .iter()
                            .map(|m| {
                                (
                                    m.vertices.as_ptr(),
                                    m.vertices.capacity(),
                                    m.indices.as_ptr(),
                                    m.indices.capacity(),
                                )
                            })
                            .collect::<Vec<_>>(),
                    );
                    if let Some(ref previous) = backing {
                        assert_eq!(previous, &ids);
                    } else {
                        backing = Some(ids);
                    }
                    for (a, b) in world.meshes.iter().zip(&pose.meshes) {
                        exact_mesh(a, b);
                    }
                    let expected = Generated {
                        meshes: pose.meshes,
                        camera,
                        light,
                    };
                    let a = actual.render(world, &camera, 320, 240).unwrap();
                    let b = fresh.render(&expected, &camera, 320, 240).unwrap();
                    assert_eq!(a, b, "{case}/{t} RGB");
                    assert!(
                        actual.replay_frame().1.iter().map(|x| x.to_bits()).eq(fresh
                            .replay_frame()
                            .1
                            .iter()
                            .map(|x| x.to_bits())),
                        "{case}/{t} raw f32 depth"
                    );
                    frame_count += 1;
                }
                assert!(stream.next_frame([0; 2]).unwrap().is_none());
                println!("r127 full independent fresh exact {case} {} frames, retained Mesh/V/I pointers", times.len());
            }
        }
    }
    assert!(frame_count > 0);
    println!("r127 full exact {frame_count} frames");
}
