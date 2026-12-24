//! Offscreen reproduction in the exact editor action/Document/Preview path.
use super::{Document, Field, Geometry, Object, Scene, Vec3};
use crate::{
    desktop::{
        editor::{Editor, Effects},
        ui::Action,
    },
    indexed_tiles::view::{GeometryProbe, GeometryWork},
    native_open_counts,
    render::Renderer,
    scene::{Camera, Generated, Light, Material, Mesh},
    Options,
};
use serde_json::json;
use std::{
    cell::Cell,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

const VIEW: (u32, u32) = (640, 360);
const LAYOUT: (u32, u32) = (900, 620);

thread_local! {
    static PHASES: Cell<Option<[u64; 4]>> = const { Cell::new(None) };
    static XYZ_SCRATCH: Cell<Option<[usize; 2]>> = const { Cell::new(None) };
}

pub(super) fn observe_xyz_scratch(capacity: usize) {
    if let Some([calls, peak]) = XYZ_SCRATCH.get() {
        XYZ_SCRATCH.set(Some([calls + 1, peak.max(capacity)]));
    }
}

pub(super) struct Span(usize, Option<Instant>);

pub(super) fn span(phase: usize) -> Span {
    Span(phase, PHASES.get().map(|_| Instant::now()))
}

impl Drop for Span {
    fn drop(&mut self) {
        if let Some(start) = self.1 {
            let mut phases = PHASES.get().expect("active material probe");
            phases[self.0] += start.elapsed().as_nanos() as u64;
            PHASES.set(Some(phases));
        }
    }
}

fn action(editor: &mut Editor, field: Field, decimal: &str) -> bool {
    let mut effects = Effects::default();
    editor.action(
        Action::Number(field),
        false,
        &editor.layout(LAYOUT),
        &mut effects,
    );
    editor
        .state
        .number
        .as_mut()
        .expect("native number field")
        .text = decimal.into();
    editor.commit(&mut effects) && effects.world
}

fn read_native(path: &Path) -> Editor {
    let args = [
        "window".to_owned(),
        "--scene".to_owned(),
        path.to_str().unwrap().to_owned(),
    ];
    let opts = Options::parse(&args).unwrap();
    Editor::new(Document::from_window_input(crate::window_input(&opts).unwrap()).unwrap())
}

fn exact_mesh(a: &Mesh, b: &Mesh) {
    let pn = |v: &crate::scene::Vertex| {
        (
            v.position.to_array().map(f32::to_bits),
            v.normal.to_array().map(f32::to_bits),
        )
    };
    let uv = |v: &glam::Vec2| v.to_array().map(f32::to_bits);
    assert!(a.vertices.iter().map(pn).eq(b.vertices.iter().map(pn)));
    assert_eq!(a.indices, b.indices);
    assert!(a.uv.iter().map(uv).eq(b.uv.iter().map(uv)));
    let material = |m: &Mesh| {
        let [r, g, b] = m.material.base_color.to_array();
        [r, g, b, m.material.roughness, m.material.metallic].map(f32::to_bits)
    };
    assert_eq!(material(a), material(b));
    assert_eq!(a.double_sided, b.double_sided);
    assert_eq!(a.vertex_rgb.as_deref(), b.vertex_rgb.as_deref());
}

fn exact_world(a: &Generated, b: &Generated) {
    assert_eq!(a.meshes.len(), b.meshes.len());
    for (a, b) in a.meshes.iter().zip(&b.meshes) {
        exact_mesh(a, b);
    }
    assert_eq!(
        a.camera.eye.to_array().map(f32::to_bits),
        b.camera.eye.to_array().map(f32::to_bits)
    );
    assert_eq!(
        a.camera.target.to_array().map(f32::to_bits),
        b.camera.target.to_array().map(f32::to_bits)
    );
    assert_eq!(a.camera.fov_y_deg.to_bits(), b.camera.fov_y_deg.to_bits());
    assert_eq!(
        a.light.direction.to_array().map(f32::to_bits),
        b.light.direction.to_array().map(f32::to_bits)
    );
    assert_eq!(
        a.light.color.to_array().map(f32::to_bits),
        b.light.color.to_array().map(f32::to_bits)
    );
    assert_eq!(a.light.intensity.to_bits(), b.light.intensity.to_bits());
}

fn draw(renderer: &mut Renderer, world: &Generated) -> (Vec<u32>, Vec<u32>) {
    let color = renderer
        .render(world, &world.camera, VIEW.0, VIEW.1)
        .unwrap()
        .to_vec();
    let depth = renderer
        .replay_frame()
        .1
        .iter()
        .map(|f| f.to_bits())
        .collect::<Vec<_>>();
    assert!(depth.iter().any(|&v| f32::from_bits(v) > 0.));
    (color, depth)
}

fn renderer() -> Renderer {
    let mut renderer = Renderer::new();
    renderer.enable_replay_phases();
    renderer
}

fn measurement(editor: &mut Editor, value: &str) -> ([u64; 5], GeometryWork, usize) {
    assert!(PHASES.replace(Some([0; 4])).is_none());
    let geometry = GeometryProbe::start();
    let start = Instant::now();
    let (ok, native) = native_open_counts::measure(|| action(editor, Field::Red, value));
    let whole = start.elapsed().as_nanos() as u64;
    let phases = PHASES.take().unwrap();
    assert!(ok, "{}", editor.state.status.text);
    (
        [whole, phases[0], phases[1], phases[2], phases[3]],
        geometry.finish(),
        native.descriptors,
    )
}

pub(super) fn small() -> Scene {
    let tile = |id: &str, x: f32, red: f32| Object {
        id: id.into(),
        position: Vec3::new(x, 0., 0.),
        double_sided: false,
        geometry: Geometry::Mesh {
            positions: vec![
                Vec3::new(-0.88, 0.08, -0.0),
                Vec3::new(0.88, 0.08, 0.),
                Vec3::new(0., 1.62, 0.),
            ],
            normals: vec![Vec3::new(-0.0, 0., 1.); 3],
            indices: vec![0, 1, 2],
            uv: vec![],
        },
        material: Material {
            base_color: Vec3::new(red, 0.38, 0.61),
            roughness: 0.44,
            metallic: 0.25,
        },
        base_color_texture: None,
        normal_texture: None,
        metallic_roughness_texture: None,
    };
    Scene {
        version: 1,
        stock_athletic_top: None,
        trace_media: None,
        images: vec![],
        camera: Camera {
            eye: Vec3::new(0.2, 1.08, 4.2),
            target: Vec3::new(0., 0.75, 0.),
            fov_y_deg: 42.,
        },
        light: Light {
            direction: Vec3::new(0.2, 0.6, 1.),
            color: Vec3::ONE,
            intensity: 3.,
        },
        point_lights: vec![],
        glass: vec![],
        instances: vec![],
        objects: vec![tile("control", -0.8, 0.6), tile("selected", 0.8, 0.25)],
    }
}

#[test]
fn static_material_number_action_preserves_geometry_and_exact_rebuild_pixels() {
    let base = small();
    let mut expected = base.clone();
    expected.objects[1].material.base_color.x = 0.6875;
    let mut editor = Editor::new(Document::new(base, None).unwrap());
    editor.action(
        Action::Select(1),
        false,
        &editor.layout(LAYOUT),
        &mut Effects::default(),
    );
    let mut actual_draw = renderer();
    let before = draw(&mut actual_draw, &editor.doc.world);
    let storage = editor.doc.world.meshes[1].vertices.as_ptr();
    let (elapsed, work, descriptors) = measurement(&mut editor, "0.6875");
    assert_eq!(editor.doc.scene, expected);
    let exact = expected.generate().unwrap();
    exact_world(&editor.doc.world, &exact);
    let pixels = draw(&mut actual_draw, &editor.doc.world);
    let independent = draw(&mut renderer(), &exact);
    assert_eq!(pixels, independent);
    assert_eq!(before.1, pixels.1, "static geometry depth remains exact");
    assert_ne!(before.0, pixels.0, "visible material actually changes");
    println!("r120 exact user action geometry: {work:?}, descriptors={descriptors}, phase_ns={elapsed:?}");
    assert_eq!(
        work.built_meshes, 0,
        "a scalar material number must not regenerate static geometry"
    );
    assert_eq!(editor.doc.world.meshes[1].vertices.as_ptr(), storage);
}

#[test]
#[ignore = "requires the private issued dense UV/normal and real Bo RGB oracles"]
fn laboratory_material_edits_cpu_phases_on_issued_native_scenes() {
    let root = PathBuf::from(
        std::env::var_os("ROZZ_R120_MATERIAL_ORACLE").expect("prepared frozen CLI controls"),
    );
    for case in ["dense", "bo"] {
        let folder = root.join(case);
        let mut editor = read_native(&folder.join("base.scene.json"));
        let compare = |label: &str| {
            Scene::parse(&fs::read_to_string(folder.join(format!("{label}.scene.json"))).unwrap())
                .unwrap()
        };
        let base_reference = compare("base").generate().unwrap();
        let cold_scene = compare("cold");
        let cold_reference = cold_scene.generate().unwrap();
        let warm_scene = compare("warm");
        let warm_reference = warm_scene.generate().unwrap();
        let mut branch = renderer();
        let mut control = renderer();
        let source_depth = draw(&mut branch, &editor.doc.world).1;
        let frozen_base = draw(&mut control, &base_reference);
        let frozen_cold = draw(&mut control, &cold_reference);
        let frozen_warm = draw(&mut control, &warm_reference);
        assert_eq!(source_depth, frozen_base.1);
        assert_eq!(source_depth, frozen_cold.1);
        assert_eq!(source_depth, frozen_warm.1);
        assert_ne!(frozen_cold.0, frozen_warm.0);
        let mut samples = Vec::new();
        let mut counted = Vec::new();
        let shutter =
            std::env::var("ROZZ_R120_MATERIAL_SAMPLES").map_or(16, |n| n.parse::<usize>().unwrap());
        assert!((4..=64).contains(&shutter));
        for step in 0..=shutter {
            let (value, wanted, reference, expect) = if step % 2 == 0 {
                ("0.3125", &cold_scene, &cold_reference, &frozen_cold)
            } else {
                ("0.6875", &warm_scene, &warm_reference, &frozen_warm)
            };
            let (timing, work, descriptors) = measurement(&mut editor, value);
            let raster_start = Instant::now();
            let current = branch
                .render(&editor.doc.world, &editor.doc.world.camera, VIEW.0, VIEW.1)
                .unwrap();
            let raster_total = raster_start.elapsed().as_nanos() as u64;
            assert_eq!(current, expect.0);
            let (raster_phases, depth) = branch.replay_frame();
            // Collect the serial counting-only compact size separately, not as
            // if it were an extra simultaneous portion of the action.
            let compact_start = Instant::now();
            let compact = editor.doc.scene.compact_save_size().unwrap();
            let compact_time = compact_start.elapsed().as_nanos() as u64;
            assert_eq!(compact, serde_json::to_vec(wanted).unwrap().len());
            assert_eq!(editor.doc.scene, *wanted);
            exact_world(&editor.doc.world, reference);
            assert!(depth
                .iter()
                .map(|d| d.to_bits())
                .eq(expect.1.iter().copied()));
            samples.push([
                timing[0],
                timing[1],
                timing[2],
                timing[3],
                timing[4],
                compact_time,
                raster_total,
                raster_phases[0].as_nanos() as u64,
                raster_phases[1].as_nanos() as u64,
            ]);
            counted.push([
                descriptors,
                work.built_meshes,
                work.pni_allocations,
                work.pni_capacity_bytes,
                work.native_index_copy_bytes,
            ]);
        }
        println!(
            "ROZZ_R120_MATERIAL {}",
            json!({
                "case":case,"cold":samples[0],"repeated":&samples[1..],"counts":counted,
                "timing_columns":["action_ns","action_persist_ns","action_preview_ns","action_compact_delta_ns","action_lazy_full_compact_ns","separate_full_compact_sizing_ns","renderer_whole_ns","renderer_shadow_ns","renderer_camera_ns"],
                "count_columns":["actual_descriptors","actual_static_mesh_builds","pni_vec_allocations","pni_allocated_capacity_bytes","native_index_copy_bytes"],
                "renderer_owned_capacity_bytes":branch.memory_bytes(),
                "generated_owned_bytes":editor.doc.world.memory_bytes(),
                "uv_capacity_bytes_in_current_world":editor.doc.world.meshes.iter().map(|m| m.uv.capacity()*size_of::<glam::Vec2>()).sum::<usize>()
            })
        );
    }
}

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        let n = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p = std::env::temp_dir().join(format!("rozz-material-edit-{}-{n}", std::process::id()));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn write(&self, bytes: &[u8]) -> PathBuf {
        let p = self.0.join("native source.scene.json");
        fs::write(&p, bytes).unwrap();
        p
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn owner_allocations(world: &Generated) -> Vec<[usize; 3]> {
    world
        .meshes
        .iter()
        .map(|mesh| {
            [
                mesh.vertices.as_ptr() as usize,
                mesh.indices.as_ptr() as usize,
                mesh.uv.as_ptr() as usize,
            ]
        })
        .collect()
}

fn dispatch(editor: &mut Editor, event: Action) -> Effects {
    let mut effects = Effects::default();
    let layout = editor.layout(LAYOUT);
    editor.action(event, false, &layout, &mut effects);
    effects
}

#[test]
fn static_material_history_recovery_save_and_signed_zero_keep_exact_owned_buffers() {
    let scratch = Scratch::new();
    let mut scene = small();
    scene.objects[1].material.base_color.x = -0.0;
    let source_bytes = serde_json::to_vec(&scene).unwrap();
    let path = scratch.write(&source_bytes);
    let mut editor = read_native(&path);
    dispatch(&mut editor, Action::Select(1));
    let generation = editor.doc.preview.base_color_generation();
    let revision = editor.doc.view_revision();
    let pointer = owner_allocations(&editor.doc.world);
    assert!(!action(&mut editor, Field::Red, "0.0"));
    assert_eq!(editor.doc.view_revision(), revision);
    assert_eq!(
        editor.doc.scene.objects[1].material.base_color.x.to_bits(),
        (-0.0_f32).to_bits()
    );
    assert!(!editor.doc.dirty() && editor.doc.recovery_stamp().is_none());
    let (_, counted, _) = measurement(&mut editor, "0.6875");
    assert_eq!(counted.pni_capacity_bytes, 0);
    let first = editor.doc.recovery_stamp().unwrap();
    let authored = serde_json::to_vec(&editor.doc.scene).unwrap();
    let initial_snapshot = editor.doc.recovery_snapshot(first).unwrap().unwrap();
    assert_eq!(initial_snapshot.source, path);
    assert_eq!(initial_snapshot.bytes, authored);
    assert_eq!(editor.doc.known_compact_size, Some(authored.len()));
    let confirmed_context = editor.doc.view_revision();
    let error = editor.doc.edit(1, Field::Roughness, 0.0).unwrap_err();
    let why = error.downcast_ref::<crate::SceneError>().unwrap();
    assert_eq!(
        (why.code, why.path.as_str()),
        ("invalid_range", "objects[1].material.roughness")
    );
    assert_eq!(editor.doc.view_revision(), confirmed_context);
    assert_eq!(editor.doc.recovery_stamp(), Some(first));
    assert!(dispatch(&mut editor, Action::Undo).world);
    assert!(!editor.doc.dirty());
    assert_eq!(
        editor.doc.scene.objects[1].material.base_color.x.to_bits(),
        (-0.0_f32).to_bits()
    );
    assert_eq!(serde_json::to_vec(&editor.doc.scene).unwrap(), source_bytes);
    assert_eq!(editor.doc.known_compact_size, Some(source_bytes.len()));
    assert!(dispatch(&mut editor, Action::Redo).world);
    let new_stamp = editor.doc.recovery_stamp().unwrap();
    assert_eq!(new_stamp.revision, first.revision);
    assert!(new_stamp.authored_epoch > first.authored_epoch);
    assert!(editor.doc.recovery_snapshot(first).unwrap().is_none());
    assert_eq!(owner_allocations(&editor.doc.world), pointer);
    assert_eq!(editor.doc.preview.base_color_generation(), generation);
    let snap = editor.doc.recovery_snapshot(new_stamp).unwrap().unwrap();
    assert_eq!(snap.bytes, authored);
    let mut recovery = crate::desktop::recovery_store::RecoveryStore::new(&scratch.0).unwrap();
    let output = recovery.publish(&snap.bytes).unwrap();
    assert_eq!(fs::read(output).unwrap(), authored);
    assert_eq!(fs::read(&path).unwrap(), source_bytes);
    let mut external = source_bytes.clone();
    external.push(b'\n');
    fs::write(&path, &external).unwrap();
    assert!(editor.doc.save().is_err());
    assert_eq!(fs::read(&path).unwrap(), external);
    assert_eq!(editor.doc.recovery_stamp(), Some(new_stamp));
    assert_eq!(owner_allocations(&editor.doc.world), pointer);
    fs::write(&path, &source_bytes).unwrap();
    assert_eq!(editor.doc.save().unwrap(), path);
    assert!(!editor.doc.dirty());
    assert!(editor.doc.recovery_stamp().is_none());
    let reopened = read_native(&path);
    assert_eq!(serde_json::to_vec(&reopened.doc.scene).unwrap(), authored);
    let actual = draw(&mut renderer(), &editor.doc.world);
    assert_eq!(actual, draw(&mut renderer(), &reopened.doc.world));
}

fn painted(shared: bool, mask: bool) -> (Scene, crate::texture::Image) {
    use crate::texture::{Binding, Image};
    let image = Image::new(include_bytes!("../examples/stock-top-detail-64.png").to_vec()).unwrap();
    let next = Image::new(include_bytes!("../examples/stock-top-detail-256.png").to_vec()).unwrap();
    let mut s = small();
    s.images.push(image);
    for i in if shared { &[0, 1][..] } else { &[1][..] } {
        let o = &mut s.objects[*i];
        let Geometry::Mesh { uv, .. } = &mut o.geometry else {
            panic!("expected direct proof source");
        };
        *uv = vec![glam::Vec2::ZERO, glam::Vec2::X, glam::Vec2::Y];
        o.base_color_texture = Some(Binding {
            filter: crate::texture::BaseColorFilter::Nearest,
            image: 0,
            alpha_factor: 1.0,
            alpha_cutoff: mask.then_some(0.5),
        });
    }
    (s, next)
}

#[test]
fn retained_static_material_invalidates_the_selected_f8_lease_even_across_undo_aba() {
    let scratch = Scratch::new();
    let (source, candidate) = painted(false, false);
    let path = scratch.write(&serde_json::to_vec(&source).unwrap());
    let mut editor = read_native(&path);
    dispatch(&mut editor, Action::Select(1));
    let prior = editor.doc.view_revision();
    let generation = editor.doc.preview.base_color_generation();
    let old = editor.doc.scene.images[0].clone();
    let geometry = owner_allocations(&editor.doc.world);
    let (lease, worker) = editor.doc.begin_base_color_reload(1).unwrap();
    let ready = worker.decode(candidate.clone()).unwrap();
    assert!(editor.doc.base_color_reload_current(1, &lease));
    let (_, work, _) = measurement(&mut editor, "0.6875");
    assert_eq!(work.built_meshes, 0);
    assert!(editor.doc.scene.images[0].same_storage(&old));
    assert!(editor.doc.world.meshes[1]
        .paint
        .as_ref()
        .unwrap()
        .image
        .same_storage(&old));
    assert!(dispatch(&mut editor, Action::Undo).world);
    assert_eq!(editor.doc.view_revision(), prior);
    assert_eq!(editor.doc.preview.base_color_generation(), generation);
    assert!(!editor.doc.base_color_reload_current(1, &lease));
    let error = editor
        .doc
        .finish_base_color_reload(1, lease, ready)
        .unwrap_err();
    assert_eq!(
        error.downcast_ref::<crate::SceneError>().unwrap().code,
        "base_color_reload_stale"
    );
    assert_eq!(owner_allocations(&editor.doc.world), geometry);
    assert!(editor.doc.scene.images[0].same_storage(&old));
    assert!(dispatch(&mut editor, Action::Redo).world);
    let (fresh, worker) = editor.doc.begin_base_color_reload(1).unwrap();
    let ready = worker.decode(candidate.clone()).unwrap();
    assert!(editor
        .doc
        .finish_base_color_reload(1, fresh, ready)
        .unwrap());
    assert!(editor.doc.scene.images[0].same_storage(&candidate));
    assert_eq!(
        editor.doc.known_compact_size,
        Some(editor.doc.scene.compact_save_size().unwrap())
    );
    assert!(dispatch(&mut editor, Action::Undo).paint);
    assert!(editor.doc.scene.images[0].same_storage(&old));
    assert_eq!(
        editor.doc.known_compact_size,
        Some(editor.doc.scene.compact_save_size().unwrap())
    );
    assert_eq!(owner_allocations(&editor.doc.world), geometry);
    let exact = editor.doc.scene.generate().unwrap();
    assert_eq!(
        draw(&mut renderer(), &editor.doc.world),
        draw(&mut renderer(), &exact)
    );
}

#[test]
fn live_mask_shared_modifier_or_stale_preview_take_the_existing_validated_rebuild() {
    let (shared, _) = painted(true, false);
    let (mask, _) = painted(false, true);
    let mut modified = small();
    let object = &mut modified.objects[0];
    object.geometry = Geometry::Modified {
        source: Box::new(object.geometry.clone()),
        modifiers: vec![crate::scene::Modifier::Rotate {
            degrees: Vec3::new(0.0, 5.0, 0.0),
        }],
    };
    let mut live = small();
    let mut terrain = Scene::parse(include_str!("../examples/terrain.scene.json")).unwrap();
    live.objects.insert(0, terrain.objects.remove(0));
    let actor_scene = Scene::parse(include_str!("../examples/human.scene.json")).unwrap();
    let mut posed = small();
    posed.objects.insert(0, actor_scene.objects[0].clone());
    for (scene, row, condition) in [
        (shared, 1, "shared"),
        (mask, 1, "mask"),
        (modified, 1, "modified"),
        (small(), 1, "stale"),
        (live, 2, "live"),
        (posed, 2, "actor"),
    ] {
        let mut editor = Editor::new(Document::new(scene, None).unwrap());
        if condition == "live" {
            assert!(editor.doc.preview.terrain_available);
            editor.doc.toggle_streaming().unwrap();
        }
        if condition == "stale" {
            editor.doc.world.meshes[1].material.base_color.x = 0.0;
        }
        if condition == "actor" {
            assert!(editor.doc.preview.has_character());
        }
        let prior = editor.doc.preview.base_color_generation();
        dispatch(&mut editor, Action::Select(row));
        let (_, work, descriptors) = measurement(&mut editor, "0.6875");
        assert_eq!(descriptors, 2, "old path for {condition}");
        assert!(work.built_meshes >= 3, "old builds for {condition}");
        assert_ne!(
            editor.doc.preview.base_color_generation(),
            prior,
            "old preview for {condition}"
        );
        assert!(editor.doc.known_compact_size.is_none());
        assert_eq!(editor.doc.preview.is_live(), condition == "live");
        if condition != "live" && condition != "actor" {
            let expected = editor.doc.scene.generate().unwrap();
            assert_eq!(
                draw(&mut renderer(), &editor.doc.world),
                draw(&mut renderer(), &expected)
            );
        }
    }
}

#[test]
#[ignore = "requires the actual dense authored scene whose compact representation is exactly 2 MiB"]
fn dense_first_and_repeated_material_edits_prove_the_real_compact_boundary() {
    let folder = PathBuf::from(
        std::env::var_os("ROZZ_R120_MATERIAL_ORACLE").expect("prepared actual R119 dense source"),
    );
    let baseline = fs::read(folder.join("exact-edge.scene.json")).unwrap();
    let narrow = fs::read(folder.join("edges/shrink.scene.json")).unwrap();
    let scratch = Scratch::new();
    let path = scratch.write(&baseline);
    let mut editor = read_native(&path);
    let cap = crate::scene::MAX_SCENE_BYTES;
    assert_eq!((baseline.len(), narrow.len()), (cap, cap - 1));
    let prior = editor.doc.view_revision();
    let geometry = owner_allocations(&editor.doc.world);
    assert!(editor.doc.known_compact_size.is_none());
    let bound = |edit: &mut Editor| {
        let error = edit.doc.edit(0, Field::Red, 0.8125).unwrap_err();
        let why = error.downcast_ref::<crate::SceneError>().unwrap();
        assert_eq!((why.code, why.path.as_str()), ("budget_exceeded", "$"));
    };
    bound(&mut editor);
    assert_eq!(editor.doc.view_revision(), prior);
    assert!(!editor.doc.dirty() && !editor.doc.can_undo());
    assert_eq!(serde_json::to_vec(&editor.doc.scene).unwrap(), baseline);
    let (times, work, _) = measurement(&mut editor, "0.5");
    assert!(times[4] > 0);
    assert_eq!(work.pni_allocations, 0);
    assert_eq!(editor.doc.known_compact_size, Some(cap - 1));
    let stamp = editor.doc.recovery_stamp().unwrap();
    assert_eq!(
        editor.doc.recovery_snapshot(stamp).unwrap().unwrap().bytes,
        narrow
    );
    bound(&mut editor);
    assert_eq!(editor.doc.recovery_stamp(), Some(stamp));
    assert_eq!(serde_json::to_vec(&editor.doc.scene).unwrap(), narrow);
    assert_eq!(fs::read(&path).unwrap(), baseline);
    // Undo returns to exact maximum; actual warmed param edit across the
    // last byte and undo/redo share the identical previously owned array.
    let (timing, work, _) = measurement(&mut editor, "0.81");
    assert_eq!(timing[4], 0);
    assert_eq!(work.pni_allocations, 0);
    assert_eq!(editor.doc.known_compact_size, Some(cap));
    assert_eq!(serde_json::to_vec(&editor.doc.scene).unwrap(), baseline);
    assert!(dispatch(&mut editor, Action::Undo).world);
    assert_eq!(editor.doc.known_compact_size, Some(cap - 1));
    assert!(dispatch(&mut editor, Action::Redo).world);
    assert_eq!(editor.doc.known_compact_size, Some(cap));
    assert_eq!(owner_allocations(&editor.doc.world), geometry);
    assert_eq!(editor.doc.save().unwrap(), path);
    assert_eq!(fs::read(&path).unwrap(), baseline);
    let reopened = read_native(&path);
    exact_world(&editor.doc.world, &reopened.doc.world);
    assert_eq!(
        draw(&mut renderer(), &editor.doc.world),
        draw(&mut renderer(), &reopened.doc.world)
    );
}

#[path = "desktop_packed_vec3_lab.rs"]
mod packed_vec3_lab;

#[path = "desktop_static_translation_lab.rs"]
mod static_translation_lab;

#[path = "desktop_packed_vec3_cold_lab.rs"]
mod packed_vec3_cold_lab;
