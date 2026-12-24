use super::*;
use crate::{height_atlas::linux::read_probe, scene::Generated};

const TARGETS: [[f32; 2]; 3] = [[-1.45, -0.75], [-1.20, -0.75], [-0.95, -0.25]];
const OWNER: [[i32; 2]; 3] = [[-2, -1], [-2, -1], [-1, 0]];
const REFERENCE: [(u32, usize, usize); 2] = [(8, 19, 11), (16, 70, 38)];

fn slots(trace: &[read_probe::Read]) -> (usize, Vec<u64>) {
    let mut header_bytes = 0;
    let mut records = Vec::new();
    for &read_probe::Read { at, bytes } in trace {
        match (at, bytes) {
            (0, 64) => header_bytes += 64,
            (offset, 260) if offset >= 64 && (offset - 64).is_multiple_of(260) => {
                records.push((offset - 64) / 260);
            }
            _ => panic!("unexpected atlas read ({at}, {bytes})"),
        }
    }
    (header_bytes, records)
}

/// Independent record demand: atlas min (-4,-3), native tiles and one sample
/// halo, row-major records. This does not read the viewport's Grid or counters.
fn wanted(n: u32, at: [i32; 2]) -> Vec<u64> {
    let n = u64::from(n);
    let stride = (12 * n + 3).div_ceil(64);
    let x = u64::try_from(at[0] + 4).unwrap() * n;
    let z = u64::try_from(at[1] + 3).unwrap() * n;
    let y_past = z + 2 * n + 3;
    (z..y_past)
        .flat_map(|row| (x / 64..=(x + 2 * n + 2) / 64).map(move |col| row * stride + col))
        .collect()
}

fn cropped(scene: &Scene, camera: Camera, min: [i32; 2]) -> Scene {
    let mut scene = scene.clone();
    scene.camera = camera;
    let Geometry::Terrain(terrain) = &mut scene.objects[0].geometry else {
        unreachable!("finite terrain fixture")
    };
    terrain.min_chunk = min;
    terrain.chunks = [2, 2];
    scene
}

fn raw_pair(frame: &Frame) -> (Vec<u8>, Vec<u8>) {
    let rgb = frame
        .rgb
        .iter()
        .flat_map(|c| [(c >> 16) as u8, (c >> 8) as u8, *c as u8])
        .collect::<Vec<_>>();
    let depth = frame.depth.iter().flat_map(|d| d.to_le_bytes()).collect();
    (rgb, depth)
}

fn geometry_counts(w: &Generated) -> [usize; 3] {
    [
        w.meshes.len(),
        w.meshes.iter().map(|m| m.vertices.len()).sum(),
        w.meshes.iter().map(|m| m.indices.len() / 3).sum(),
    ]
}

/// Capture actual optimized demand and renderer output for the six bounded
/// comparisons against the frozen issued R128 copy/actual CLI.
#[test]
#[ignore = "explicit R129 witness; writes to a new R129_HEIGHT_VIEW_OUT"]
fn write_checked_view_overlap_witness() {
    let root = PathBuf::from(std::env::var_os("R129_HEIGHT_VIEW_OUT").expect("new proof dir"));
    fs::create_dir(&root).unwrap();
    let mut report = vec![];
    for (n, initial, overlap) in REFERENCE {
        let f = Fixture::new(n);
        let (sp, ap) = f.paths();
        let out = root.join(format!("n{n}"));
        fs::create_dir(&out).unwrap();
        fs::copy(&ap, out.join("atlas.rzhf")).unwrap();
        fs::copy(&sp, out.join("terrain.json")).unwrap();
        let (view, opening) = read_probe::capture(&ap, || Viewport::open(&sp, &ap));
        let mut view = view.unwrap();
        assert_eq!(slots(&opening.reads), (64, vec![]));
        let scene = view.scene.clone();
        let mut visits = vec![];
        let mut previous = Vec::<u64>::new();
        for (i, ([x, z], min)) in TARGETS.into_iter().zip(OWNER).enumerate() {
            let camera = translated(view.home, x, z);
            let (stage, observation) = read_probe::capture(&ap, || view.stage(camera));
            stage.unwrap();
            let staged = view
                .staged
                .as_ref()
                .expect("completed render not yet submitted");
            let previous_payload = view
                .current
                .as_ref()
                .map_or(0, |f| f.records.payload_bytes());
            let previous_metadata = view
                .current
                .as_ref()
                .map_or(0, |f| f.records.metadata_bytes());
            assert!(previous_payload <= 70 * 260);
            assert!(staged.records.payload_bytes() <= 70 * 260);
            assert!(previous_payload + staged.records.payload_bytes() <= 2 * 70 * 260);
            let (submit, after) = read_probe::capture(&ap, || view.present(|_| Ok(())));
            submit.unwrap();
            assert!(after.reads.is_empty());
            let frame = view.current.as_ref().unwrap();
            assert_eq!(frame.packet.min, min);
            assert_eq!(frame.packet.chunks, [2, 2]);
            assert_eq!(frame.camera, camera);
            let (header_bytes, records) = slots(&observation.reads);
            assert_eq!(header_bytes, 64);
            let required = wanted(n, min);
            let genuinely_new: Vec<_> = required
                .iter()
                .copied()
                .filter(|slot| !previous.contains(slot))
                .collect();
            let reused = required.len() - genuinely_new.len();
            assert_eq!(records, genuinely_new);
            assert_eq!(required.len(), initial);
            assert_eq!(reused, [0, initial, overlap][i]);
            assert_eq!(frame.stats.read_requests, records.len() + 1);
            assert_eq!(frame.stats.logical_bytes, 64 + 260 * records.len());
            let demand = frame.demand_stats();
            assert_eq!(demand.header_bytes, header_bytes);
            assert_eq!(demand.height_reads, records.len());
            assert_eq!(demand.logical_height_bytes, records.len() * 260);
            assert_eq!(demand.reused_records, reused);
            assert_eq!(demand.packet_payload_bytes, required.len() * 260);
            assert_eq!(demand.packet_metadata_bytes, size_of::<CheckedRecords>());
            previous = required;
            let pni = observation.pni.expect("actual renderer geometry");
            let cut = cropped(&scene, camera, min);
            let (world, _) =
                crate::height_atlas::render_world(&cut, &ap, &f.0.join("not-written.png")).unwrap();
            assert_eq!(pni, read_probe::world_words(&world));
            let (rgb, depth) = raw_pair(frame);
            let mut reference = Renderer::new();
            reference.enable_replay_phases();
            reference.render(&world, &camera, WIDTH, HEIGHT).unwrap();
            assert!(reference.pixels() == frame.rgb);
            assert!(reference
                .replay_frame()
                .1
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .eq(depth.iter().copied()));
            assert!(frame.depth.iter().any(|d| *d > 0.));
            fs::write(
                out.join(format!("{i}.json")),
                serde_json::to_vec(&cut).unwrap(),
            )
            .unwrap();
            fs::write(out.join(format!("{i}.pni")), pni).unwrap();
            fs::write(out.join(format!("{i}.rgb")), rgb).unwrap();
            fs::write(out.join(format!("{i}.depth")), depth).unwrap();
            visits.push(json!({
                "target": [x,z], "camera":camera, "packet":min, "dimensions":[2,2],
                "geometry":geometry_counts(&world),
                "stats":frame.stats, "header_bytes":header_bytes,
                "positioned_reads": observation.reads, "height_slots":records,
                "height_records":records.len(), "height_bytes":records.len()*260,
                "co_live_packet_payload_bytes":previous_payload+demand.packet_payload_bytes,
                "co_live_packet_metadata_bytes":previous_metadata+demand.packet_metadata_bytes, "demand":demand,
                "checked_reused_slots":reused,
            }));
        }
        report.push(json!({"n":n,"initial_header_bytes":64,"visits":visits}));
    }
    fs::write(
        root.join("r129-positioned-reads.json"),
        serde_json::to_vec_pretty(&report).unwrap(),
    )
    .unwrap();
}

#[test]
fn successive_demands_only_read_new_records() {
    let mut measured = Vec::new();
    let mut expect = Vec::new();
    for (n, _, _) in REFERENCE {
        let f = Fixture::new(n);
        let (sp, ap) = f.paths();
        let mut view = Viewport::open(&sp, &ap).unwrap();
        let mut acknowledged = Vec::new();
        for ([x, z], min) in TARGETS.into_iter().zip(OWNER) {
            let (draw, trace) =
                read_probe::capture(&ap, || view.stage(translated(view.home, x, z)));
            draw.unwrap();
            view.present(|_| Ok(())).unwrap();
            assert_eq!(view.current.as_ref().unwrap().packet.min, min);
            let (_, actual) = slots(&trace.reads);
            let needed = wanted(n, min);
            measured.push(actual);
            expect.push(
                needed
                    .iter()
                    .copied()
                    .filter(|r| !acknowledged.contains(r))
                    .collect::<Vec<_>>(),
            );
            acknowledged = needed;
        }
    }
    let counts = |rows: &[Vec<u64>]| rows.iter().map(Vec::len).collect::<Vec<_>>();
    assert_eq!(
        counts(&measured),
        counts(&expect),
        "N8 A/B/C, N16 A/B/C: actual atlas block reads vs cold/new checks only"
    );
    assert_eq!(
        measured, expect,
        "only new slots, in native traversal order"
    );
}
fn missing(n: u32, at: [i32; 2], previous: [i32; 2]) -> Vec<u64> {
    let old = wanted(n, previous);
    wanted(n, at)
        .into_iter()
        .filter(|s| !old.contains(s))
        .collect()
}

fn observed_stage(view: &mut Viewport<'_>, ap: &Path, camera: Camera) -> (Result<()>, Vec<u64>) {
    let (result, trace) = read_probe::capture(ap, || view.stage(camera));
    (result, slots(&trace.reads).1)
}

#[test]
fn rejected_and_superseded_frames_do_not_seed_the_next_packet() {
    for n in [8, 16] {
        let f = Fixture::new(n);
        let (sp, ap) = f.paths();
        let mut v = Viewport::open(&sp, &ap).unwrap();
        let a = v.home;
        let b = translated(a, -1.20, -0.75);
        let c = translated(a, -0.95, -0.25);
        let out = translated(a, 8191., 8191.);
        let from_a = missing(n, OWNER[2], OWNER[0]);
        let from_c = missing(n, OWNER[0], OWNER[2]);
        v.stage(a).unwrap();
        v.present(|_| Ok(())).unwrap();
        let keep = signature(&v);
        let keep_records = v.current.as_ref().unwrap().records.snapshot();
        let stage_c = |v: &mut Viewport<'_>| {
            let (ret, read) = observed_stage(v, &ap, c);
            ret.unwrap();
            assert_eq!(read, from_a);
            assert_eq!(signature(v), keep);
            assert_eq!(v.current.as_ref().unwrap().records.snapshot(), keep_records);
        };
        stage_c(&mut v);
        let err = v.present(|_| Err(error("desktop", "window", "not acknowledged")));
        assert_eq!(err.unwrap_err().code, "desktop");
        stage_c(&mut v);
        // Bad bounds must recycle any staged C and transact no record.
        let (ret, read) = observed_stage(&mut v, &ap, out);
        assert!(read.is_empty());
        assert_eq!(ret.unwrap_err().code, "atlas_view_bounds");
        assert_eq!(
            v.present(|_| panic!("superseded C reached the submitter"))
                .unwrap_err()
                .code,
            "atlas_view_no_frame"
        );
        stage_c(&mut v);
        // B can only reuse A's published resident cache, not unacknowledged C.
        let (ret, read) = observed_stage(&mut v, &ap, b);
        ret.unwrap();
        assert!(read.is_empty());
        assert_eq!(signature(&v), keep);
        v.present(|_| Ok(())).unwrap();
        assert_eq!(v.current.as_ref().unwrap().camera, b);
        let (ret, read) = observed_stage(&mut v, &ap, c);
        ret.unwrap();
        assert_eq!(read, from_a);
        v.present(|_| Ok(())).unwrap();
        // Published C replaces A/B, rather than forming an ever-growing union.
        let (ret, read) = observed_stage(&mut v, &ap, a);
        ret.unwrap();
        assert_eq!(read, from_c);
        v.present(|_| Ok(())).unwrap();
        assert_eq!(signature(&v), keep);
        assert_eq!(v.current.as_ref().unwrap().records.snapshot(), keep_records);
    }
}

#[test]
fn newly_demanded_bad_crc_keeps_the_acknowledged_packet_and_forgets_good_scratch() {
    for n in [8, 16] {
        let f = Fixture::new(n);
        let (sp, ap) = f.paths();
        let mut bytes = fs::read(&ap).unwrap();
        let new = missing(n, OWNER[2], OWNER[0]);
        let corrupt_slot = new[1] as usize;
        bytes[64 + corrupt_slot * 260 + 5] ^= 1;
        fs::write(&ap, bytes).unwrap(); // Corrupt before pinning, not atlas_changed.
        let mut v = Viewport::open(&sp, &ap).unwrap();
        let a = v.home;
        let c = translated(a, -0.95, -0.25);
        v.stage(a).unwrap();
        v.present(|_| Ok(())).unwrap();
        let keep = signature(&v);
        let keep_records = v.current.as_ref().unwrap().records.snapshot();
        for _ in 0..2 {
            let (ret, reads) = observed_stage(&mut v, &ap, c);
            assert_eq!(ret.unwrap_err().code, "atlas_checksum");
            assert_eq!(reads, new[..2]); // First checked miss was not promoted either.
            assert_eq!(signature(&v), keep);
            assert_eq!(v.current.as_ref().unwrap().records.snapshot(), keep_records);
            assert!(v
                .present(|_| panic!("damaged demand must not reach submission"))
                .is_err());
        }
        let (ret, reads) = observed_stage(&mut v, &ap, a);
        ret.unwrap();
        assert!(reads.is_empty());
        v.present(|_| Ok(())).unwrap();
        assert_eq!(signature(&v), keep);
        assert_eq!(v.current.as_ref().unwrap().records.snapshot(), keep_records);
    }
}

#[test]
fn same_packet_cache_hit_checks_both_source_identities_before_and_after_submit() {
    for (victim, code) in [("scene", "atlas_view_changed"), ("atlas", "atlas_changed")] {
        for when in ["before-stage", "before-submit", "during-submit"] {
            let f = Fixture::new(16);
            let (sp, ap) = f.paths();
            let mut view = Viewport::open(&sp, &ap).unwrap();
            let a = view.home;
            let b = translated(a, -1.20, -0.75);
            view.stage(a).unwrap();
            view.present(|_| Ok(())).unwrap();
            let keep = signature(&view);
            let keep_records = view.current.as_ref().unwrap().records.snapshot();
            let src = if victim == "scene" { &sp } else { &ap };
            let replacement = f.0.join("replacement.bin");
            fs::copy(src, &replacement).unwrap();
            let replace = || fs::rename(&replacement, src).unwrap();
            if when == "before-stage" {
                replace();
                let (ret, reads) = observed_stage(&mut view, &ap, b);
                assert_eq!(ret.unwrap_err().code, code);
                assert!(reads.is_empty());
            } else {
                let (ret, reads) = observed_stage(&mut view, &ap, b);
                ret.unwrap();
                assert!(reads.is_empty());
                if when == "before-submit" {
                    replace();
                    assert_eq!(
                        view.present(|_| panic!("stale cache hit reached callback"))
                            .unwrap_err()
                            .code,
                        code
                    );
                } else {
                    assert_eq!(
                        view.present(|_| {
                            replace();
                            Ok(())
                        })
                        .unwrap_err()
                        .code,
                        code
                    );
                }
            }
            assert_eq!(signature(&view), keep);
            assert_eq!(
                view.current.as_ref().unwrap().records.snapshot(),
                keep_records
            );
            assert!(view
                .present(|_| panic!("stale candidate survived"))
                .is_err());
        }
    }
}

#[test]
fn crossing_to_one_record_column_does_not_keep_the_other_column_as_history() {
    let f = Fixture::new(16);
    let (sp, ap) = f.paths();
    let mut v = Viewport::open(&sp, &ap).unwrap();
    let c = translated(v.home, -0.95, -0.25);
    let d = translated(v.home, 0.1, 0.1);
    v.stage(c).unwrap();
    v.present(|_| Ok(())).unwrap();
    let (ret, reads) = observed_stage(&mut v, &ap, d);
    ret.unwrap();
    assert!(reads.is_empty());
    v.present(|_| Ok(())).unwrap();
    assert_eq!(v.current.as_ref().unwrap().packet.min, [0, 0]);
    let (ret, reads) = observed_stage(&mut v, &ap, c);
    ret.unwrap();
    let from_d = missing(16, OWNER[2], [0, 0]);
    assert_eq!(from_d.len(), 35);
    assert_eq!(reads, from_d);
}
