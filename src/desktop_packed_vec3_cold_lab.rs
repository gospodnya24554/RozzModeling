//! Measure the actual native desktop input and explicit checkpoint reopen, no X11.
use super::*;
use crate::scene::{measure_packed_vec3_decode, PackedVec3DecodeProbe, MAX_SCENE_BYTES};

fn measured_open(path: &Path) -> (Editor, PackedVec3DecodeProbe, usize) {
    let args = [
        "window".to_owned(),
        "--scene".to_owned(),
        path.to_str().unwrap().to_owned(),
    ];
    let opts = Options::parse(&args).unwrap();
    let ((window, native), packed) = measure_packed_vec3_decode(|| {
        native_open_counts::measure(|| crate::window_input(&opts).unwrap())
    });
    let crate::desktop::WindowInput::Loaded(loaded) = &window else {
        panic!("the packed scene must use the true native edit route");
    };
    let source_capacity = loaded.baseline.capacity();
    assert_eq!(loaded.baseline.len(), MAX_SCENE_BYTES);
    assert_eq!(native.files, 1);
    assert_eq!(native.bytes, MAX_SCENE_BYTES);
    assert_eq!(native.parses, 1);
    assert_eq!(packed.fields, 2);
    let editor = Editor::new(Document::from_window_input(window).unwrap());
    (editor, packed, source_capacity)
}

fn describe(probe: PackedVec3DecodeProbe, input_capacity: usize) -> serde_json::Value {
    let mut previous_typed = 0;
    let mut peak = 0;
    let fields = &probe.observed[..probe.fields];
    // This one-mesh fixture holds its accepted positions while parsing
    // its normals. Other scene/Serde/Image/UV capacity is not attributed.
    for field in fields {
        assert_eq!(field.final_typed_heap, 26_244 * 12);
        peak = peak.max(
            input_capacity
                + previous_typed
                + field.base64_phase_live_heap.max(field.rows_phase_live_heap),
        );
        previous_typed += field.final_typed_heap;
    }
    json!({
        "source_vec_capacity": input_capacity,
        "packed_fields": fields,
        "typed_positions_and_normals_retained": previous_typed,
        "peak_counted_file_and_vec3_codec_heap": peak,
    })
}

#[test]
#[ignore = "requires R112's authored mapped terrain at the true native 2 MiB limit"]
fn laboratory_real_native_cold_load_and_checkpoint_reopen_vec3_storage() {
    let fixture = PathBuf::from(
        std::env::var_os("ROZZ_R125_PACKED_COLD_ORACLE")
            .expect("pinned actual dense textured scene"),
    );
    let scratch = Scratch::new();
    let path = scratch.0.join("source.scene.json");
    assert_eq!(fs::copy(&fixture, &path).unwrap(), MAX_SCENE_BYTES as u64);
    let (mut editor, open, initial_capacity) = measured_open(&path);
    let Geometry::MeshCompactUv {
        positions,
        normals,
        indices,
        uv,
    } = &editor.doc.scene.objects[0].geometry
    else {
        panic!("expected dense authored compact UV terrain");
    };
    assert_eq!(
        (positions.len(), normals.len(), indices.len() / 3, uv.len()),
        (26_244, 26_244, 51_842, 26_244)
    );
    assert_eq!(editor.doc.scene.images.len(), 3);
    let original = fs::read(&fixture).unwrap();
    assert_eq!(serde_json::to_vec(&editor.doc.scene).unwrap(), original);
    let actual = draw(&mut renderer(), &editor.doc.world);
    let world_capacity = editor.doc.world.memory_bytes();
    // Real accepted and dirty edits; the second restores original visible
    // color and bytes without clearing the authored recovery stamp.
    assert!(editor.doc.edit(0, Field::Red, 0.5).unwrap());
    assert!(editor.doc.edit(0, Field::Red, 0.81).unwrap());
    let stamp = editor
        .doc
        .recovery_stamp()
        .expect("dirty original native document");
    let snapshot = editor.doc.recovery_snapshot(stamp).unwrap().unwrap();
    assert_eq!(snapshot.bytes, original);
    let mut store = crate::desktop::recovery_store::RecoveryStore::new(&scratch.0).unwrap();
    let checkpoint = store.publish(&snapshot.bytes).unwrap();
    assert_eq!(fs::read(&checkpoint).unwrap(), original);
    assert_eq!(fs::read(&path).unwrap(), original);
    // Reopen need not coexist with the original editor or checkpoint Vec.
    drop(snapshot);
    drop(editor);
    let (editor, reopened, recovery_capacity) = measured_open(&checkpoint);
    assert_eq!(serde_json::to_vec(&editor.doc.scene).unwrap(), original);
    assert_eq!(world_capacity, editor.doc.world.memory_bytes());
    assert_eq!(
        draw(&mut renderer(), &editor.doc.world),
        actual,
        "entire packed CPU RGB and f32 depth"
    );
    assert_eq!(open, reopened);
    let baseline = describe(open, initial_capacity);
    let recovery = describe(reopened, recovery_capacity);
    println!(
        "R125_PACKED_DECODE {}",
        json!({
            "first_native_open": baseline,
            "actual_dirty_recovery_reopen": recovery,
            "vertex_count": 26_244, "triangles":51_842, "generated_world_capacity_separate":world_capacity,
            "rgb_crc32":crate::indexed_window_tests::rgba_crc(&actual.0),
        })
    );
}
