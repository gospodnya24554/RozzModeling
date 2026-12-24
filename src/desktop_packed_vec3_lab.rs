//! Bounded packing measurement on a real native dense textured save chain.
use super::*;
use crate::scene::{
    measure_packed_vec3 as measure, PackedVec3Scratch as ScratchCounts, MAX_SCENE_BYTES,
};

fn expected_stage(before: bool, fields: usize) -> ScratchCounts {
    let raw = 26_244 * 12;
    ScratchCounts {
        fields,
        raw_heap_allocations: if before { fields } else { 0 },
        raw_heap_total_bytes: if before { fields * raw } else { 0 },
        peak_raw_heap_bytes: if before { raw } else { 0 },
        peak_raw_stack_bytes: if before { 0 } else { 768 },
        encoder_stack_bytes: 1024,
    }
}

#[test]
#[ignore = "requires the actual R112 textured terrain at the native 2 MiB limit"]
fn real_dense_native_compact_count_save_recovery_and_overflow_packing() {
    let path = PathBuf::from(
        std::env::var_os("ROZZ_R121_PACKED_VEC3_ORACLE")
            .expect("pinned actual dense textured scene"),
    );
    let bytes = fs::read(&path).unwrap();
    assert_eq!(bytes.len(), MAX_SCENE_BYTES);
    let scratch = Scratch::new();
    let source = scratch.write(&bytes);
    let mut editor = read_native(&source);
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
    let owned = editor.doc.world.memory_bytes();
    let (size, count_stage) = measure(|| editor.doc.scene.compact_save_size());
    assert_eq!(size.unwrap(), MAX_SCENE_BYTES);
    let (encoded, output_stage) = measure(|| serde_json::to_vec(&editor.doc.scene));
    let output = encoded.unwrap();
    let output_capacity = output.capacity();
    assert_eq!(output, bytes);
    drop(output);
    // Two accepted edits retain a dirty native revision with exact original
    // near-cap bytes. No test-only bypass of the recovery stamp or file guard.
    assert!(editor.doc.edit(0, Field::Red, 0.5).unwrap());
    assert!(editor.doc.edit(0, Field::Red, 0.81).unwrap());
    let stamp = editor
        .doc
        .recovery_stamp()
        .expect("dirty original native document");
    let (snapshot, recovery_stage) = measure(|| editor.doc.recovery_snapshot(stamp));
    let snapshot = snapshot.unwrap().unwrap();
    let recovery_capacity = snapshot.bytes.capacity();
    assert_eq!(snapshot.bytes, bytes);
    let mut store = crate::desktop::recovery_store::RecoveryStore::new(&scratch.0).unwrap();
    let (checkpoint, recovery_publish_stage) = measure(|| store.publish(&snapshot.bytes));
    assert_eq!(fs::read(checkpoint.unwrap()).unwrap(), bytes);
    assert_eq!(fs::read(&source).unwrap(), bytes);
    drop(snapshot);
    let (saved, save_stage) = measure(|| editor.doc.save());
    assert_eq!(saved.unwrap(), source);
    assert_eq!(fs::read(&source).unwrap(), bytes);
    assert!(!editor.doc.dirty());
    // Use real Save's compact bound on a valid prospective numeric material
    // whose JSON grows past MAX. No bytes may replace the original native leaf.
    editor.doc.scene.objects[0].material.base_color.x = 0.8125;
    let (failed, refused_stage) = measure(|| editor.doc.save());
    let failed = failed.unwrap_err();
    let why = failed.downcast_ref::<crate::SceneError>().unwrap();
    assert_eq!((why.code, why.path.as_str()), ("budget_exceeded", "$"));
    assert_eq!(fs::read(&source).unwrap(), bytes);
    assert_eq!(editor.doc.world.memory_bytes(), owned);
    println!("r121 actual native codec: count={count_stage:?}; output={output_stage:?}; save={save_stage:?}; recovery={recovery_stage:?}; checkpoint_file={recovery_publish_stage:?}; refusals={refused_stage:?}; output_capacity={output_capacity}; recovery_capacity={recovery_capacity}; generated_owned={owned}; file_bytes={}", bytes.len());
    let before = std::env::var_os("ROZZ_R121_PACKED_VEC3_BASELINE").is_some();
    for stage in [count_stage, output_stage, recovery_stage, refused_stage] {
        assert_eq!(stage, expected_stage(before, 2));
    }
    assert_eq!(save_stage, expected_stage(before, 4));
    assert_eq!(recovery_publish_stage, ScratchCounts::default());
}
