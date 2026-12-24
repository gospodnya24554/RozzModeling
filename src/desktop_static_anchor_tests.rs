//! Real native inspector and CPU-raster behavior, without a display server.
use super::super::{
    anchor::{AnchorPicker, PickInput, PresentedViewport, RasterStamp},
    ui::{self, Action, AnchorOverlay, Screen},
};
use super::*;
use crate::{
    render::Renderer,
    rig::Clip,
    scene::{Camera, Mesh, PointBend, Scene},
};
use glam::Vec3;
use serde_json::{json, Value};

const CANVAS: (u32, u32) = (1280, 760);
const PANEL: usize = 2;
const PANEL_ID: &str = "plate";
const PICK: (usize, usize) = (30, 533);

fn panel_scene(prefix: Value, authored: bool) -> Scene {
    let mut scene = Scene::parse(include_str!("../examples/human.scene.json")).unwrap();
    scene.objects[1].position = Vec3::new(-8., -1., -5.);
    let anchor = if prefix["kind"] == "scale" {
        [0.64, 0.085, 0.15]
    } else {
        [0.5, 0.16, -0.1]
    };
    // Keep the first Human (appended by actual Preview generation) and its
    // other object. The inspector row of this panel is not its mesh index.
    let raw = json!({"version":1,"commands":[{
        "op":"create_object","object":{
        "id":PANEL_ID,"position":[2.18,-0.46,0.71],
        "material":{"base_color":[0.31,0.49,0.62],"roughness":0.7,"metallic":0},
        "geometry":{"kind":"modified","source":{
            "kind":"mesh","positions":[[0.21,0.17,0.12],[0.43,0.17,0.147],
              [0.21,0.39,0.099],[0.43,0.39,0.126],[0.65,0.17,0.174],[0.65,0.39,0.153]],
            "normals":[[0,0,1],[0,0,1],[0,0,1],[0,0,1],[0,0,1],[0,0,1]],
            "uv":[[0,0],[0.4,0],[0,0.7],[0.4,0.7],[0.9,0],[0.9,0.7]],
            "indices":[0,1,2,1,3,2,1,4,3,4,5,3]
        },"modifiers":[prefix]}}}]});
    scene.apply_json(&raw.to_string()).unwrap();
    if authored {
        scene
            .apply_json(
                &json!({"version":1,"commands":[{
                    "op":"set_point_bend","id":PANEL_ID,"controller":{
                        "id":"hinge","space":"object_local_m","anchor_m":anchor,
                        "axis":[0,1,0],"radius_m":0.28,"angle_deg":-41,
                        "falloff":"quartic_sphere"}}]})
                .to_string(),
            )
            .unwrap();
    }
    scene
}

fn selected_editor(scene: Scene, path: Option<std::path::PathBuf>) -> Editor {
    let mut editor = Editor::new(Document::new(scene, path).unwrap());
    let layout = editor.layout(CANVAS);
    let row = layout.hit((35, 213), &editor.state, &editor.doc.scene.objects);
    assert_eq!(row, Some(Action::Select(PANEL)));
    let mut effects = Effects::default();
    editor.action(row.unwrap(), false, &layout, &mut effects);
    assert_eq!(editor.state.selected, PANEL);
    assert!(!effects.pose_target && !effects.world);
    editor
}

fn bend(editor: &Editor) -> &PointBend {
    editor.doc.scene.objects[PANEL]
        .geometry
        .static_point_bend()
        .unwrap()
}

#[test]
fn existing_static_bend_has_an_actual_inspector_anchor_action() {
    let prefix = json!({"kind":"rotate","degrees":[19,41,-13]});
    let editor = selected_editor(panel_scene(prefix.clone(), true), None);
    assert_eq!(bend(&editor).id, "hinge");
    assert_eq!(
        editor
            .layout(CANVAS)
            .hit(PICK, &editor.state, &editor.doc.scene.objects),
        Some(Action::PickBendAnchor),
        "accepted authored static mesh lacks the real inspector anchor action",
    );
    assert!(!editor.doc.dirty() && !editor.doc.can_undo());

    let mut editor = selected_editor(panel_scene(prefix, false), None);
    let layout = editor.layout(CANVAS);
    assert_ne!(
        layout.hit(PICK, &editor.state, &editor.doc.scene.objects),
        Some(Action::PickBendAnchor),
        "a bare prefix cannot arm an existing-controller move",
    );
    let frame = presented(
        &editor,
        &layout,
        panel_camera(&editor.doc.world.meshes[PANEL_MESH]),
    );
    let mut picker = AnchorPicker::default();
    let e = dispatch(
        &mut picker,
        &mut editor,
        &Renderer::new(),
        PickInput {
            hit: Some(Action::PickBendAnchor),
            ..input(frame)
        },
    );
    assert!(e.chrome && !e.world && !picker.active());
    assert!(!editor.doc.dirty() && !editor.doc.can_undo());
}

const RASTER: (u32, u32) = (101, 81);
const PANEL_MESH: usize = 1;
const HUMAN_MESH: usize = 2;
const FACE: [usize; 3] = [1, 3, 2];

fn panel_camera(mesh: &Mesh) -> Camera {
    assert_eq!(mesh.indices[3..6], FACE.map(|i| i as u32));
    let [a, b, c] = FACE.map(|i| mesh.vertices[i].position);
    let normal = (b - a).cross(c - a).normalize();
    let target = a * 0.24 + b * 0.39 + c * 0.37;
    Camera {
        eye: target + normal * 1.55,
        target,
        fov_y_deg: 30.,
    }
}

fn presented(editor: &Editor, layout: &Layout, camera: Camera) -> PresentedViewport {
    PresentedViewport {
        frame: RasterStamp {
            number: 1,
            revision: editor.doc.view_revision(),
            camera,
            viewport: layout.viewport,
            canvas: CANVAS,
            raster: RASTER,
        },
        clean: true,
    }
}

fn input(frame: PresentedViewport) -> PickInput {
    PickInput {
        hit: None,
        click: None,
        recorded_down: false, // Existing Move uses its original pointer path.
        escape: false,
        enter: false,
        playing: false,
        dragging: false,
        presented: Some(frame),
        stable_pointer: true,
    }
}

fn screen_click(frame: PresentedViewport) -> (usize, usize) {
    let vp = frame.frame.viewport;
    let xy = (vp.x + vp.w / 2, vp.y + vp.h / 2);
    assert_eq!(
        ui::viewport_pixel(vp, frame.frame.raster, xy),
        Some((50, 40))
    );
    xy
}

fn dispatch(
    picker: &mut AnchorPicker,
    editor: &mut Editor,
    renderer: &Renderer,
    event: PickInput,
) -> Effects {
    let mut effects = Effects::default();
    assert!(picker.handle(editor, renderer, event, &mut effects));
    effects
}

struct SavedCase(std::path::PathBuf);
impl SavedCase {
    fn new(scene: &Scene) -> Self {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "rozz-static-anchor-{}-{nonce}.json",
            std::process::id()
        ));
        std::fs::write(&path, serde_json::to_vec(scene).unwrap()).unwrap();
        Self(path)
    }
}
impl Drop for SavedCase {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn actual_static_preview_picks_post_affine_before_bend_and_saves_only_one_edit() {
    // Independently evaluated as extrinsic X/Y/Z in f64 or independent XYZ
    // scale, then the .24/.39/.37 point of original triangle [1,3,2].
    // The same point on the bent displayed triangle minus translation is
    // >7.67 mm away for Rotate, >14.72 mm for Scale.
    for (prefix, want) in [
        (
            json!({"kind":"rotate","degrees":[19,41,-13]}),
            Vec3::new(0.462_546_26, 0.179_981_48, -0.059_468_664),
        ),
        (
            json!({"kind":"scale","factors":[1.6,0.65,1.35]}),
            Vec3::new(0.557_76, 0.219_18, 0.163_417_5),
        ),
    ] {
        let original = panel_scene(prefix, true);
        let saved = SavedCase::new(&original);
        let old_disk = std::fs::read(&saved.0).unwrap();
        let mut editor = selected_editor(original.clone(), Some(saved.0.clone()));
        let player = editor.doc.preview.active_actor().unwrap().to_owned();
        // Match the native dispatch's same selected clip and paused sample
        // after a successful model rebuild. This is not a real OS window.
        let pose = |editor: &mut Editor| {
            editor
                .doc
                .preview
                .pose(&mut editor.doc.world, Clip::Wave, 0.79);
        };
        pose(&mut editor);
        let human_before = editor.doc.world.meshes[HUMAN_MESH].clone();
        let ground_before = editor.doc.world.meshes[0].clone();
        let panel_before = editor.doc.world.meshes[PANEL_MESH].clone();
        let camera = panel_camera(&panel_before);
        assert!((camera.target - original.objects[PANEL].position).distance(want) > 0.007);
        assert!(Vec3::new(0.348_6, 0.337_2, 0.121_05).distance(want) > 0.1);
        let mut renderer = Renderer::new();
        renderer
            .render(&editor.doc.world, &camera, RASTER.0, RASTER.1)
            .unwrap();
        let layout = editor.layout(CANVAS);
        let frame = presented(&editor, &layout, camera);
        let click = screen_click(frame);
        let arm = layout.hit(PICK, &editor.state, &editor.doc.scene.objects);
        assert_eq!(arm, Some(Action::PickBendAnchor));
        let mut picker = AnchorPicker::default();
        let e = dispatch(
            &mut picker,
            &mut editor,
            &renderer,
            PickInput {
                hit: arm,
                ..input(frame)
            },
        );
        assert!(e.chrome && !e.world && !e.pose_target);
        assert!(matches!(picker.overlay(), Some(AnchorOverlay::Armed)));
        assert!(!editor.doc.dirty() && !editor.doc.can_undo());

        for (clean, stable_pointer) in [(false, true), (true, false)] {
            let e = dispatch(
                &mut picker,
                &mut editor,
                &renderer,
                PickInput {
                    click: Some(click),
                    stable_pointer,
                    ..input(PresentedViewport { clean, ..frame })
                },
            );
            assert!(e.chrome && !e.world);
            assert!(matches!(picker.overlay(), Some(AnchorOverlay::Armed)));
        }
        let e = dispatch(
            &mut picker,
            &mut editor,
            &renderer,
            PickInput {
                click: Some(click),
                ..input(frame)
            },
        );
        assert!(e.chrome && !e.world && !e.pose_target);
        assert!(matches!(picker.overlay(), Some(AnchorOverlay::Candidate(x)) if x == click));
        assert_eq!(editor.doc.scene, original);
        assert_eq!(editor.doc.world.meshes[PANEL_MESH], panel_before);
        assert!(!editor.doc.dirty() && !editor.doc.can_undo());
        let mut canvas = vec![0; (CANVAS.0 * CANVAS.1) as usize];
        let mut screen = Screen {
            layout: &layout,
            state: &editor.state,
            doc: &editor.doc,
            camera: &camera,
            viewport: renderer.pixels(),
            viewport_size: RASTER,
            stats: "",
            animation: None,
            terrain_live: false,
            terrain_text: None,
            anchor_overlay: None,
        };
        let marker = click.1 * CANVAS.0 as usize + click.0;
        ui::paint(&mut canvas, &screen);
        let original_pixel = canvas[marker];
        screen.anchor_overlay = picker.overlay();
        ui::paint(&mut canvas, &screen);
        assert_ne!(
            canvas[marker], original_pixel,
            "actual compositor displays an uncommitted candidate"
        );
        let before_revision = editor.doc.view_revision();
        let e = dispatch(
            &mut picker,
            &mut editor,
            &renderer,
            PickInput {
                enter: true,
                ..input(frame)
            },
        );
        assert!(e.chrome && e.world && !e.pose_target && !picker.active());
        assert_eq!(editor.doc.view_revision().1, before_revision.1 + 1);
        assert!(editor.doc.dirty() && editor.doc.can_undo());
        let got = bend(&editor).anchor_m;
        assert!(got.distance(want) < 7e-6, "got {got:?}, want {want:?}");
        let mut expected = serde_json::to_value(&original).unwrap();
        expected["objects"][PANEL]["geometry"]["modifiers"][1]["controller"]["anchor_m"] =
            json!(got.to_array());
        assert_eq!(serde_json::to_value(&editor.doc.scene).unwrap(), expected);
        assert_eq!(editor.doc.preview.active_actor(), Some(player.as_str()));
        assert_eq!(editor.state.selected, PANEL);
        pose(&mut editor);
        assert_eq!(editor.doc.world.meshes[0], ground_before);
        assert_eq!(editor.doc.world.meshes[HUMAN_MESH], human_before);
        let panel_after = editor.doc.world.meshes[PANEL_MESH].clone();
        assert_ne!(panel_after.vertices, panel_before.vertices);
        assert_eq!(panel_after.indices, panel_before.indices);
        assert_eq!(panel_after.uv, panel_before.uv);
        // The independent affine fixture places corner 4 outside BOTH
        // support spheres, with >14 mm clearance in Rotate and >129 mm in
        // Scale. A re-normalization alone would violate this bit guarantee.
        let bits = |v: Vec3| v.to_array().map(f32::to_bits);
        assert_eq!(
            bits(panel_after.vertices[4].position),
            bits(panel_before.vertices[4].position),
        );
        assert_eq!(
            bits(panel_after.vertices[4].normal),
            bits(panel_before.vertices[4].normal),
        );
        assert_eq!(std::fs::read(&saved.0).unwrap(), old_disk);

        let mut undo = Effects::default();
        editor.action(Action::Undo, false, &layout, &mut undo);
        assert!(undo.world && !editor.doc.dirty() && !editor.doc.can_undo());
        assert_eq!(editor.doc.view_revision(), before_revision);
        assert_eq!(editor.doc.scene, original);
        assert_eq!(editor.doc.world.meshes[PANEL_MESH], panel_before);
        let mut redo = Effects::default();
        editor.action(Action::Redo, false, &layout, &mut redo);
        assert!(redo.world && editor.doc.dirty() && !editor.doc.can_redo());
        assert_eq!(editor.doc.world.meshes[PANEL_MESH], panel_after);
        editor.action(Action::Save, false, &layout, &mut Effects::default());
        assert!(!editor.doc.dirty());
        let reopened = Scene::parse(&std::fs::read_to_string(&saved.0).unwrap()).unwrap();
        assert_eq!(serde_json::to_value(reopened).unwrap(), expected);
    }
}

#[test]
fn static_anchor_rejects_identical_topology_other_owner_and_changed_document() {
    let stock = panel_scene(json!({"kind":"rotate","degrees":[19,41,-13]}), true);
    let world = Document::new(stock.clone(), None).unwrap().world;
    let camera = panel_camera(&world.meshes[PANEL_MESH]);
    let mut scene = stock;
    let mut near = scene.objects[PANEL].clone();
    near.id = "near_plate".to_owned();
    near.position += (camera.eye - camera.target).normalize() * 0.35;
    scene.objects.push(near);
    let mut editor = selected_editor(scene.clone(), None);
    let layout = editor.layout(CANVAS);
    let frame = presented(&editor, &layout, camera);
    let arm = layout.hit(
        (PICK.0, PICK.1 + 32),
        &editor.state,
        &editor.doc.scene.objects,
    );
    assert_eq!(arm, Some(Action::PickBendAnchor));
    let mut renderer = Renderer::new();
    renderer
        .render(&editor.doc.world, &camera, RASTER.0, RASTER.1)
        .unwrap();
    let winner = renderer
        .probe_triangle(&editor.doc.world, &camera, RASTER, (50, 40))
        .unwrap()
        .unwrap();
    assert_eq!(
        winner.mesh_index, 2,
        "the identically indexed near object wins"
    );
    assert_eq!(
        editor.doc.world.meshes[winner.mesh_index].indices,
        world.meshes[PANEL_MESH].indices
    );
    let mut picker = AnchorPicker::default();
    dispatch(
        &mut picker,
        &mut editor,
        &renderer,
        PickInput {
            hit: arm,
            ..input(frame)
        },
    );
    let e = dispatch(
        &mut picker,
        &mut editor,
        &renderer,
        PickInput {
            click: Some(screen_click(frame)),
            ..input(frame)
        },
    );
    assert!(!e.world && editor.state.status.error);
    assert!(matches!(picker.overlay(), Some(AnchorOverlay::Armed)));
    assert_eq!(editor.doc.scene, scene);

    // A replacement native document can have the same revision, owners, and
    // triangles. Its instance stamp still invalidates the pending click.
    editor.doc = Document::new(scene.clone(), None).unwrap();
    assert_eq!(editor.doc.view_revision().1, frame.frame.revision.1);
    assert_ne!(editor.doc.view_revision().0, frame.frame.revision.0);
    let e = dispatch(
        &mut picker,
        &mut editor,
        &renderer,
        PickInput {
            enter: true,
            ..input(frame)
        },
    );
    assert!(!picker.active() && !e.world && !editor.doc.can_undo());
    assert_eq!(editor.doc.scene, scene);
}

#[test]
fn static_anchor_rebuild_refusal_restores_exact_world_and_unmodified_history() {
    let mut raw = serde_json::to_value(panel_scene(
        json!({"kind":"scale","factors":[1,1.25,0.75]}),
        true,
    ))
    .unwrap();
    raw["objects"][PANEL]["position"] = json!([7000, 7000, 0]);
    raw["objects"][PANEL]["geometry"]["source"] = json!({
        "kind":"mesh","positions":[[0.00028,0,0],[0.0002,0,0],[0,0,0.01]],
        "indices":[0,1,2]
    });
    raw["objects"][PANEL]["geometry"]["modifiers"][1]["controller"] = json!({
        "id":"hinge","space":"object_local_m","anchor_m":[1,0,0],"axis":[0,0,1],
        "radius_m":0.1,"angle_deg":45,"falloff":"quartic_sphere"
    });
    let original = Scene::parse(&raw.to_string()).unwrap();
    let mut editor = selected_editor(original.clone(), None);
    let expected = bend(&editor).clone();
    let before = editor.doc.world.meshes.clone();
    let revision = editor.doc.view_revision();
    let error = editor
        .doc
        .edit_static_bend_anchor(PANEL, PANEL_ID, &expected, Vec3::ZERO)
        .unwrap_err();
    assert!(
        error.to_string().contains("collapses a triangle"),
        "{error}"
    );
    assert_eq!(editor.doc.scene, original);
    assert_eq!(editor.doc.world.meshes, before);
    assert_eq!(editor.doc.view_revision(), revision);
    assert!(!editor.doc.can_undo() && !editor.doc.dirty());
}

#[test]
fn live_static_preview_cannot_arm_against_the_fallback_world() {
    let mut original = panel_scene(json!({"kind":"rotate","degrees":[19,41,-13]}), true);
    let terrain = Scene::parse(include_str!("../examples/terrain.scene.json")).unwrap();
    original.objects.extend(
        terrain
            .objects
            .into_iter()
            .filter(|o| matches!(o.geometry, Geometry::Terrain(_))),
    );
    let mut editor = selected_editor(original.clone(), None);
    let finite_world_camera = panel_camera(&editor.doc.world.meshes[PANEL_MESH]);
    let mut renderer = Renderer::new();
    renderer
        .render(&editor.doc.world, &finite_world_camera, RASTER.0, RASTER.1)
        .unwrap();
    editor.doc.toggle_streaming().unwrap();
    assert!(editor.doc.preview.is_live() && editor.doc.preview.actor_waits_for_terrain());
    let layout = editor.layout(CANVAS);
    let shell = presented(&editor, &layout, finite_world_camera);
    let mut picker = AnchorPicker::default();
    let arm = layout.hit(
        (PICK.0, PICK.1 + 32),
        &editor.state,
        &editor.doc.scene.objects,
    );
    assert_eq!(arm, Some(Action::PickBendAnchor));
    let e = dispatch(
        &mut picker,
        &mut editor,
        &renderer,
        PickInput {
            hit: arm,
            ..input(shell)
        },
    );
    assert!(!picker.active() && !e.world && editor.state.status.error);
    assert!(editor.state.status.text.contains("finite preview"));
    assert_eq!(editor.doc.scene, original);
    assert!(!editor.doc.can_undo() && !editor.doc.dirty());
}
