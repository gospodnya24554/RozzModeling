//! Measure the actual Number/Enter preview path, not a standalone mesh loop.
use super::*;

fn measured_xyz(
    editor: &mut Editor,
    field: Field,
    decimal: &str,
) -> ([u64; 3], GeometryWork, usize, [usize; 2]) {
    assert!(matches!(field, Field::X | Field::Y | Field::Z));
    assert!(PHASES.replace(Some([0; 4])).is_none());
    assert!(XYZ_SCRATCH.replace(Some([0, 0])).is_none());
    let scratch = GeometryProbe::start();
    let time = Instant::now();
    let (ok, native) = native_open_counts::measure(|| action(editor, field, decimal));
    let elapsed = time.elapsed().as_nanos() as u64;
    let times = PHASES.take().unwrap();
    assert!(ok, "{}", editor.state.status.text);
    (
        [elapsed, times[0], times[1]],
        scratch.finish(),
        native.descriptors,
        XYZ_SCRATCH.take().unwrap(),
    )
}

#[test]
fn static_xyz_number_preserves_owned_arrays_and_exact_world_rounding() {
    let scene = small();
    let mut editor = Editor::new(Document::new(scene.clone(), None).unwrap());
    let old_translation = editor.doc.scene.objects[1].position;
    let storage = owner_allocations(&editor.doc.world);
    dispatch(&mut editor, Action::Select(1));
    let mut old = renderer();
    let old_frame = draw(&mut old, &editor.doc.world);
    let old_vertex = editor.doc.world.meshes[1].vertices[1].position;
    let mut expected = scene;
    expected.objects[1].position.x = 0.125;
    let exact = expected.generate().unwrap();
    // Adding a delta to the already rounded world point is wrong by one ULP.
    let shifted = old_vertex + (expected.objects[1].position - old_translation);
    assert_ne!(
        shifted.x.to_bits(),
        exact.meshes[1].vertices[1].position.x.to_bits()
    );
    let (timing, work, descriptors, workspace) = measured_xyz(&mut editor, Field::X, "0.125");
    assert_eq!(editor.doc.scene, expected);
    exact_world(&editor.doc.world, &exact);
    let new_frame = draw(&mut old, &editor.doc.world);
    assert_ne!(new_frame.0, old_frame.0);
    assert_ne!(new_frame.1, old_frame.1);
    assert_eq!(new_frame, draw(&mut renderer(), &exact));
    println!("r122 exact XYZ action after CPU/rounding checks: {work:?}, descriptors={descriptors}, phases_ns={timing:?}");
    assert_eq!(
        work.built_meshes, 0,
        "an owned authored static XYZ edit must not rebuild any preview mesh"
    );
    assert_eq!(owner_allocations(&editor.doc.world), storage);
    assert_eq!(workspace, [1, 3 * size_of::<Vec3>()]);
}

#[test]
#[ignore = "requires actual R121 XYZ oracle scenes for the issued dense terrain and static Bo"]
fn laboratory_xyz_dense_and_bo_cpu_phases_and_allocations() {
    let root = PathBuf::from(
        std::env::var_os("ROZZ_R122_XYZ_ORACLE").expect("prepared actual frozen R121 controls"),
    );
    let axes = [
        (Field::X, "0.375"),
        (Field::Y, "-0.25"),
        (Field::Z, "0.125"),
        (Field::X, "-0.125"),
        (Field::Y, "0.0"),
        (Field::Z, "0.0"),
        (Field::X, "0.0"),
    ];
    for name in ["dense", "bo"] {
        let folder = root.join(name);
        let mut editor = read_native(&folder.join("base.scene.json"));
        let initial_geometry = owner_allocations(&editor.doc.world);
        let base_memory = editor.doc.world.memory_bytes();
        let mut actual = renderer();
        let mut control = renderer();
        let original = draw(&mut actual, &editor.doc.world);
        assert_eq!(original, draw(&mut control, &editor.doc.world));
        let mut retained_all_pni_pointers = true;
        let mut table = Vec::new();
        let mut phases = Vec::new();
        let mut workspace = Vec::new();
        for (i, (field, decimal)) in axes.into_iter().enumerate() {
            let old = Scene::parse(
                &fs::read_to_string(folder.join(format!("pose-{}.scene.json", i + 1))).unwrap(),
            )
            .unwrap();
            let wanted = old.generate().unwrap();
            let (elapsed, capacity, descriptors, accum) = measured_xyz(&mut editor, field, decimal);
            let render_start = Instant::now();
            let rgb = actual
                .render(&editor.doc.world, &editor.doc.world.camera, VIEW.0, VIEW.1)
                .unwrap();
            let renderer_ns = render_start.elapsed().as_nanos() as u64;
            let control_frame = draw(&mut control, &wanted);
            assert_eq!(rgb, control_frame.0);
            let (raster_phases, depth) = actual.replay_frame();
            assert!(depth.iter().map(|d| d.to_bits()).eq(control_frame.1));
            assert_eq!(editor.doc.scene, old);
            exact_world(&editor.doc.world, &wanted);
            assert_eq!(editor.doc.world.memory_bytes(), base_memory);
            retained_all_pni_pointers &= initial_geometry == owner_allocations(&editor.doc.world);
            assert_eq!(descriptors, 0);
            assert_eq!(
                (
                    capacity.built_meshes,
                    capacity.pni_allocations,
                    capacity.native_index_copy_bytes
                ),
                (0, 0, 0)
            );
            assert_eq!(
                accum,
                [
                    1,
                    editor.doc.world.meshes[0].vertices.len() * size_of::<Vec3>()
                ]
            );
            workspace.push(accum);
            table.push([
                descriptors,
                capacity.built_meshes,
                capacity.pni_allocations,
                capacity.pni_capacity_bytes,
                capacity.native_index_copy_bytes,
            ]);
            phases.push([
                elapsed[0],
                elapsed[1],
                elapsed[2],
                renderer_ns,
                raster_phases[0].as_nanos() as u64,
                raster_phases[1].as_nanos() as u64,
            ]);
        }
        assert!(retained_all_pni_pointers);
        assert_eq!(actual.pixels(), original.0);
        assert!(actual
            .replay_frame()
            .1
            .iter()
            .map(|d| d.to_bits())
            .eq(original.1));
        println!(
            "ROZZ_R122_XYZ {}",
            json!({
                "case": name, "geometry_counts":table, "translation_workspace_calls_peak_by_edit":workspace,
                "geometry_columns":["descriptor_calls","static_mesh_builds","pni_backing_allocations","pni_allocated_capacity_bytes","native_index_copy_bytes"],
                "debug_phase_samples_ns":phases,
                "timing_columns":["whole_number_action","validate_persist","prepare_preview","whole_cpu_raster","shadow","camera"],
                "world_owned_bytes":base_memory,"renderer_owned_bytes":actual.memory_bytes(),
                "retained_all_pni_pointers":retained_all_pni_pointers
            })
        );
    }
}

#[test]
fn static_xyz_signed_zero_no_drift_save_recovery_and_f8_epoch_remain_exact() {
    let scratch = Scratch::new();
    let (mut original, candidate) = painted(false, false);
    original.objects[1].position.x = -0.0;
    let original_bytes = serde_json::to_vec(&original).unwrap();
    let path = scratch.write(&original_bytes);
    let mut editor = read_native(&path);
    dispatch(&mut editor, Action::Select(1));
    let owner = owner_allocations(&editor.doc.world);
    let preview = editor.doc.preview.base_color_generation();
    let start = editor.doc.view_revision();
    let image = editor.doc.scene.images[0].clone();
    let (old_lease, worker) = editor.doc.begin_base_color_reload(1).unwrap();
    let ready = worker.decode(candidate).unwrap();
    assert!(!action(&mut editor, Field::X, "0.0"));
    assert_eq!(editor.doc.view_revision(), start);
    assert_eq!(
        editor.doc.scene.objects[1].position.x.to_bits(),
        (-0.0_f32).to_bits()
    );
    let mut exact = original;
    let before = draw(&mut renderer(), &editor.doc.world);
    for (field, decimal, axis) in [
        (Field::X, "0.1875", 0),
        (Field::Y, "-0.125", 1),
        (Field::Z, "0.375", 2),
    ] {
        let (_, work, descriptors, scratch) = measured_xyz(&mut editor, field, decimal);
        assert_eq!((work.built_meshes, descriptors, scratch), (0, 0, [1, 36]));
        exact.objects[1].position[axis] = decimal.parse().unwrap();
        assert_eq!(editor.doc.scene, exact);
        assert_eq!(owner_allocations(&editor.doc.world), owner);
        assert_eq!(editor.doc.preview.base_color_generation(), preview);
        assert_eq!(
            editor.doc.known_compact_size,
            Some(serde_json::to_vec(&exact).unwrap().len())
        );
        assert!(editor.doc.world.meshes[1]
            .paint
            .as_ref()
            .unwrap()
            .image
            .same_storage(&image));
        let want = exact.generate().unwrap();
        exact_world(&editor.doc.world, &want);
        assert_eq!(
            draw(&mut renderer(), &editor.doc.world),
            draw(&mut renderer(), &want)
        );
    }
    let first_stamp = editor.doc.recovery_stamp().unwrap();
    for _ in 0..3 {
        assert!(dispatch(&mut editor, Action::Undo).world);
    }
    assert_eq!(
        serde_json::to_vec(&editor.doc.scene).unwrap(),
        original_bytes
    );
    assert_eq!(draw(&mut renderer(), &editor.doc.world), before);
    assert_eq!(editor.doc.view_revision(), start);
    assert_eq!(editor.doc.preview.base_color_generation(), preview);
    assert!(!editor.doc.base_color_reload_current(1, &old_lease));
    let blocked = editor
        .doc
        .finish_base_color_reload(1, old_lease, ready)
        .unwrap_err();
    assert_eq!(
        blocked.downcast_ref::<crate::SceneError>().unwrap().code,
        "base_color_reload_stale"
    );
    for _ in 0..3 {
        assert!(dispatch(&mut editor, Action::Redo).world);
    }
    assert_eq!(owner_allocations(&editor.doc.world), owner);
    assert!(editor.doc.scene.images[0].same_storage(&image));
    let stamp = editor.doc.recovery_stamp().unwrap();
    assert_eq!(stamp.revision, first_stamp.revision);
    assert!(stamp.authored_epoch > first_stamp.authored_epoch);
    assert!(editor.doc.recovery_snapshot(first_stamp).unwrap().is_none());
    let bytes = serde_json::to_vec(&exact).unwrap();
    let snap = editor.doc.recovery_snapshot(stamp).unwrap().unwrap();
    assert_eq!(snap.bytes, bytes);
    let mut store = crate::desktop::recovery_store::RecoveryStore::new(&scratch.0).unwrap();
    let checkpoint = store.publish(&snap.bytes).unwrap();
    assert_eq!(fs::read(checkpoint).unwrap(), bytes);
    assert_eq!(fs::read(&path).unwrap(), original_bytes);
    let mut external = original_bytes.clone();
    external.push(b'\n');
    fs::write(&path, &external).unwrap();
    assert!(editor.doc.save().is_err());
    assert_eq!(fs::read(&path).unwrap(), external);
    assert_eq!(editor.doc.recovery_stamp(), Some(stamp));
    fs::write(&path, original_bytes).unwrap();
    assert_eq!(editor.doc.save().unwrap(), path);
    assert_eq!(read_native(&path).doc.scene, exact);
    assert_eq!(owner_allocations(&editor.doc.world), owner);
}

fn risky_surface(cancelling: bool) -> Scene {
    let mut scene = small();
    scene.objects.truncate(1);
    let mut positions = vec![Vec3::ZERO];
    let mut indices = vec![0, 1, 2];
    let small = f32::from_bits(0x3900_0000); // 2^-13
    if cancelling {
        positions.extend([0.5 * Vec3::X, Vec3::Y, (0.5 + small) * Vec3::X, -Vec3::Y]);
        indices.extend([0, 3, 4]);
    } else {
        positions.extend([small * Vec3::X, 0.5 * Vec3::Y]);
    }
    let o = &mut scene.objects[0];
    o.position = Vec3::ZERO;
    o.geometry = Geometry::Mesh {
        normals: vec![Vec3::Z; positions.len()],
        positions,
        indices,
        uv: vec![],
    };
    scene
}

fn raster_all_words(renderer: &mut Renderer, world: &Generated) -> (Vec<u32>, Vec<u32>) {
    let color = renderer
        .render(world, &world.camera, VIEW.0, VIEW.1)
        .unwrap()
        .to_vec();
    let depth = renderer
        .replay_frame()
        .1
        .iter()
        .map(|d| d.to_bits())
        .collect();
    (color, depth)
}

#[test]
fn rounded_xyz_rejects_an_adjacent_collapse_and_exact_cancellation_without_any_commit() {
    for (cancelling, value, suffix) in [
        (false, 2048.0, "indices[0]"),
        (true, 4096.0, "positions[0]"),
    ] {
        let scene = risky_surface(cancelling);
        let mut editor = Editor::new(Document::new(scene.clone(), None).unwrap());
        let buffer = owner_allocations(&editor.doc.world);
        let mut visible = renderer();
        let original = raster_all_words(&mut visible, &editor.doc.world);
        let before = editor.doc.view_revision();
        let mut old = scene.clone();
        old.objects[0].position.x = value;
        let old_failure = old.generate().unwrap_err();
        assert_eq!(
            (old_failure.code, old_failure.path.as_str()),
            (
                "invalid_mesh",
                format!("objects[0].geometry.{suffix}").as_str()
            )
        );
        let problem = editor.doc.edit(0, Field::X, value).unwrap_err();
        let problem = problem.downcast_ref::<crate::SceneError>().unwrap();
        assert_eq!(
            (&problem.code, &problem.path, &problem.message),
            (&old_failure.code, &old_failure.path, &old_failure.message)
        );
        assert_eq!(editor.doc.scene, scene);
        assert_eq!(editor.doc.view_revision(), before);
        assert!(!editor.doc.dirty() && !editor.doc.can_undo());
        assert_eq!(owner_allocations(&editor.doc.world), buffer);
        assert_eq!(raster_all_words(&mut visible, &editor.doc.world), original);
        if !cancelling {
            let adjacent = f32::from_bits(value.to_bits() - 1);
            assert_eq!(adjacent, 2047.9999);
            let (_, work, _, scratch) = measured_xyz(&mut editor, Field::X, "2047.9998779296875");
            assert_eq!((work.built_meshes, scratch), (0, [1, 36]));
            old.objects[0].position.x = adjacent;
            exact_world(&editor.doc.world, &old.generate().unwrap());
            assert_eq!(owner_allocations(&editor.doc.world), buffer);
            assert!(dispatch(&mut editor, Action::Undo).world);
            assert_eq!(raster_all_words(&mut visible, &editor.doc.world), original);
        }
    }
}

#[test]
fn xyz_without_authored_normals_with_shared_images_or_stale_preview_keeps_legacy_route() {
    let mut no_normals = small();
    let Geometry::Mesh { normals, .. } = &mut no_normals.objects[1].geometry else {
        unreachable!()
    };
    normals.clear();
    let (shared, _) = painted(true, false);
    let (mask, _) = painted(false, true);
    for (scene, label) in [
        (no_normals, "computed normals"),
        (shared, "shared image"),
        (mask, "mask"),
        (small(), "stale preview"),
    ] {
        let mut editor = Editor::new(Document::new(scene, None).unwrap());
        dispatch(&mut editor, Action::Select(1));
        if label == "stale preview" {
            editor.doc.world.meshes[1].vertices[0].position.x += 1.0;
        }
        let (_, work, descriptors, scratch) = measured_xyz(&mut editor, Field::Z, "0.125");
        assert_eq!(
            (descriptors, work.built_meshes, scratch),
            (2, 6, [0, 0]),
            "{label}"
        );
        let want = editor.doc.scene.generate().unwrap();
        exact_world(&editor.doc.world, &want);
        assert_eq!(
            draw(&mut renderer(), &editor.doc.world),
            draw(&mut renderer(), &want)
        );
    }
}

#[test]
#[ignore = "requires frozen exact-cap native R112 terrain and its R121 material-preserving move"]
fn dense_xyz_exact_native_compact_and_recovery_boundaries() {
    let folder = PathBuf::from(
        std::env::var_os("ROZZ_R122_XYZ_ORACLE").expect("prepared actual R121 XYZ oracle scenes"),
    )
    .join("edge");
    let base = fs::read(folder.join("base.scene.json")).unwrap();
    let moved = fs::read(folder.join("pose-1.scene.json")).unwrap();
    assert_eq!(
        (base.len(), moved.len()),
        (crate::scene::MAX_SCENE_BYTES, crate::scene::MAX_SCENE_BYTES)
    );
    assert_ne!(base, moved);
    let scratch = Scratch::new();
    let path = scratch.write(&base);
    let mut editor = read_native(&path);
    let original = editor.doc.view_revision();
    let geometry = owner_allocations(&editor.doc.world);
    let refuse = |doc: &mut Document| {
        let error = doc.edit(0, Field::X, 0.25).unwrap_err();
        let why = error.downcast_ref::<crate::SceneError>().unwrap();
        assert_eq!((why.code, why.path.as_str()), ("budget_exceeded", "$"));
    };
    refuse(&mut editor.doc);
    assert_eq!(editor.doc.view_revision(), original);
    assert!(!editor.doc.can_undo());
    assert_eq!(serde_json::to_vec(&editor.doc.scene).unwrap(), base);
    let (_, work, d, workspace) = measured_xyz(&mut editor, Field::X, "0.5");
    assert_eq!((work.built_meshes, d, workspace), (0, 0, [1, 314_928]));
    assert_eq!(editor.doc.known_compact_size, Some(moved.len()));
    let stamp = editor.doc.recovery_stamp().unwrap();
    refuse(&mut editor.doc);
    assert_eq!(editor.doc.recovery_stamp(), Some(stamp));
    assert_eq!(
        editor.doc.recovery_snapshot(stamp).unwrap().unwrap().bytes,
        moved
    );
    assert_eq!(fs::read(&path).unwrap(), base);
    assert!(dispatch(&mut editor, Action::Undo).world);
    assert_eq!(serde_json::to_vec(&editor.doc.scene).unwrap(), base);
    assert!(dispatch(&mut editor, Action::Redo).world);
    assert_eq!(editor.doc.save().unwrap(), path);
    assert_eq!(fs::read(&path).unwrap(), moved);
    assert_eq!(owner_allocations(&editor.doc.world), geometry);
    let reopened = read_native(&path);
    exact_world(&editor.doc.world, &reopened.doc.world);
    assert_eq!(
        draw(&mut renderer(), &editor.doc.world),
        draw(&mut renderer(), &reopened.doc.world)
    );
}
