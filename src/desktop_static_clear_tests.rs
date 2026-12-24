//! Real inspector hit test for a confirmed terminal static bend removal.
use super::super::{
    model::Document,
    ui::{self, Screen},
    Keyboard,
};
use super::*;
use crate::{
    render::Renderer,
    rig::Clip,
    scene::{Camera, Scene},
};
use glam::Vec3;
use minifb::InputCallback;
use serde_json::{json, Value};

const CANVAS: (u32, u32) = (900, 680);
const PANEL: usize = 2;
const PANEL_ID: &str = "plate";
// Next full button underneath the existing Pick bend anchor in this layout.
const CLEAR: (usize, usize) = (38, 565);

fn fixture(prefix: Value, authored: bool) -> Scene {
    let mut scene = Scene::parse(include_str!("../examples/human.scene.json")).unwrap();
    scene
        .apply_json(include_str!("../examples/human-nose.commands.json"))
        .unwrap();
    let object = json!({"op":"create_object","object":{
        "id":PANEL_ID,"position":[1.12,0.79,-0.34],
        "material":{"base_color":[0.31,0.49,0.62],"roughness":0.7,"metallic":0},
        "geometry":{"kind":"modified","source":{
            "kind":"mesh","positions":[[0,0,0],[0.21,0.01,0.06],[0.01,0.23,0.03],
              [0.23,0.22,0.08],[0.51,0,0.15],[0.51,0.23,0.17]],
            "normals":[[0,0,1],[0,0,1],[0,0,1],[0,0,1],[0,0,1],[0,0,1]],
            "uv":[[0,0],[0.4,0],[0,0.7],[0.4,0.7],[0.9,0],[0.9,0.7]],
            "indices":[0,1,2,1,3,2,1,4,3,4,5,3]
        },"modifiers":[prefix]}}});
    let mut commands = vec![object];
    if authored {
        commands.push(json!({"op":"set_point_bend","id":PANEL_ID,"controller":{
            "id":"hinge","space":"object_local_m","anchor_m":[0.025,0.105,0.045],
            "axis":[0,1,0],"radius_m":0.28,"angle_deg":-37,"falloff":"quartic_sphere"
        }}));
    }
    scene
        .apply_json(&json!({"version":1,"commands":commands}).to_string())
        .unwrap();
    scene
}

fn editor_for(scene: Scene, path: Option<std::path::PathBuf>) -> Editor {
    let mut editor = Editor::new(Document::new(scene, path).unwrap());
    let layout = editor.layout(CANVAS);
    let selected = layout.hit((35, 213), &editor.state, &editor.doc.scene.objects);
    assert_eq!(selected, Some(Action::Select(PANEL)));
    editor.action(selected.unwrap(), false, &layout, &mut Effects::default());
    assert_eq!(editor.state.selected, PANEL);
    editor
}

#[test]
fn authored_static_bend_has_an_actual_inspector_clear_hit() {
    let prefix = json!({"kind":"rotate","degrees":[17,22,-8]});
    let editor = editor_for(fixture(prefix.clone(), true), None);
    let object = &editor.doc.scene.objects[PANEL];
    assert_eq!(object.geometry.static_point_bend().unwrap().id, "hinge");
    assert_eq!(
        editor
            .layout(CANVAS)
            .hit(CLEAR, &editor.state, &editor.doc.scene.objects),
        Some(Action::BeginBendClear),
        "accepted static bend lacks the explicit inspector Clear action",
    );
    assert!(!editor.doc.dirty() && !editor.doc.can_undo());

    let editor = editor_for(fixture(prefix, false), None);
    assert_ne!(
        editor
            .layout(CANVAS)
            .hit(CLEAR, &editor.state, &editor.doc.scene.objects),
        Some(Action::BeginBendClear),
        "a plain affine prefix cannot arm static clear",
    );
}

fn event(
    clear: &mut ClearBend,
    editor: &mut Editor,
    keys: Keys,
    click: Option<(usize, usize)>,
) -> (bool, Effects) {
    let layout = editor.layout(CANVAS);
    let hit = click.and_then(|p| layout.hit(p, &editor.state, &editor.doc.scene.objects));
    let mut effects = Effects::default();
    let handled = clear.handle(
        editor,
        &layout,
        Input {
            keys,
            hit,
            active: true,
            anchor_active: false,
            canvas: CANVAS,
            native: (CANVAS.0 as usize, CANVAS.1 as usize),
        },
        &mut effects,
    );
    (handled, effects)
}

fn present(clear: &mut ClearBend, editor: &Editor) {
    let layout = editor.layout(CANVAS);
    let frame = ClearBend::frame(editor, &layout, CANVAS, (900, 680)).unwrap();
    clear.submitted(Some(frame));
}

fn button(editor: &Editor, action: Action) -> (usize, usize) {
    let (r, _, _) = editor
        .layout(CANVAS)
        .clear_bend_buttons()
        .unwrap()
        .into_iter()
        .find(|(_, a, _)| *a == action)
        .unwrap();
    (r.x + r.w / 2, r.y + r.h / 2)
}

fn compose(editor: &Editor, camera: &Camera, pixels: &[u32], size: (u32, u32)) -> Vec<u32> {
    let layout = editor.layout(CANVAS);
    let mut out = vec![0; (CANVAS.0 * CANVAS.1) as usize];
    ui::paint(
        &mut out,
        &Screen {
            layout: &layout,
            state: &editor.state,
            doc: &editor.doc,
            camera,
            viewport: pixels,
            viewport_size: size,
            stats: "",
            animation: None,
            terrain_live: false,
            terrain_text: None,
            anchor_overlay: None,
        },
    );
    out
}

fn typed_clear(scene: &mut Scene, name: &str) -> Result<(), crate::scene::SceneError> {
    scene.apply_json(
        &json!({"version":1,"commands":[{
            "op":"clear_point_bend","id":PANEL_ID,"controller_id":name
        }]})
        .to_string(),
    )
}

struct Scratch(std::path::PathBuf);
impl Scratch {
    fn save_original(scene: &Scene) -> Self {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "rozz-static-clear-{}-{nonce}.json",
            std::process::id()
        ));
        std::fs::write(&path, serde_json::to_vec(scene).unwrap()).unwrap();
        Self(path)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn confirmed_static_clear_is_one_exact_pop_and_matches_typed_cpu_undo_save() {
    let camera = Camera {
        eye: Vec3::new(1.34, 0.95, 1.33),
        target: Vec3::new(1.34, 0.95, -0.36),
        fov_y_deg: 28.,
    };
    let size = (171, 131);
    let pose = |editor: &mut Editor| {
        editor
            .doc
            .preview
            .pose(&mut editor.doc.world, Clip::Wave, 0.79);
    };
    for prefix in [
        json!({"kind":"rotate","degrees":[17,22,-8]}),
        json!({"kind":"scale","factors":[1.6,0.65,1.35]}),
    ] {
        let original = fixture(prefix, true);
        let file = Scratch::save_original(&original);
        let saved = std::fs::read(&file.0).unwrap();
        let initial = Scene::parse(std::str::from_utf8(&saved).unwrap()).unwrap();
        let mut typed = initial.clone();
        assert_eq!(
            typed_clear(&mut typed, "wrong-hinge").unwrap_err().code,
            "unknown_point_bend"
        );
        assert_eq!(typed, initial);
        typed_clear(&mut typed, "hinge").unwrap();
        let mut editor = editor_for(initial.clone(), Some(file.0.clone()));
        pose(&mut editor);
        let prior = editor.doc.world.meshes.clone();
        let saved_rev = editor.doc.view_revision();
        let active = editor.doc.preview.active_actor().unwrap().to_owned();
        let mut expected = editor_for(typed.clone(), None);
        pose(&mut expected);
        let mut renderer = Renderer::new();
        let before = renderer
            .render(&editor.doc.world, &camera, size.0, size.1)
            .unwrap()
            .to_vec();
        let unconfirmed = compose(&editor, &camera, &before, size);

        let mut clear = ClearBend::default();
        let (handled, pending) = event(&mut clear, &mut editor, Keys::default(), Some(CLEAR));
        assert!(handled && pending.chrome && !pending.world);
        assert!(!editor.state.preview_enabled());
        assert_eq!(editor.doc.scene, initial);
        assert!(!editor.doc.can_undo() && !editor.doc.dirty());
        let confirm = button(&editor, Action::ConfirmBendClear);
        let popup = compose(&editor, &camera, &before, size);
        assert_ne!(
            unconfirmed[confirm.1 * CANVAS.0 as usize + confirm.0],
            popup[confirm.1 * CANVAS.0 as usize + confirm.0],
        );

        // A valid hit on the modal's coordinates is still insufficient until
        // two submissions of that actual popup establish input ownership.
        for first_submission in [false, true] {
            if first_submission {
                present(&mut clear, &editor);
            }
            let (_, pending) = event(&mut clear, &mut editor, Keys::default(), Some(confirm));
            assert!(!pending.world);
            assert_eq!(editor.doc.scene, initial);
            assert!(!editor.doc.can_undo());
        }
        present(&mut clear, &editor);
        let (_, applied) = event(&mut clear, &mut editor, Keys::default(), Some(confirm));
        assert!(applied.world && applied.chrome && !applied.pose_target);
        assert!(editor.state.clear_bend.is_none() && editor.doc.can_undo());
        assert_eq!(editor.doc.view_revision().1, saved_rev.1 + 1);
        assert_eq!(editor.state.selected, PANEL);
        assert_eq!(editor.doc.preview.active_actor(), Some(active.as_str()));
        assert_eq!(editor.doc.scene, typed);
        assert!(editor.doc.scene.objects[PANEL]
            .geometry
            .static_point_bend()
            .is_none());
        assert_eq!(editor.doc.scene.objects[0], initial.objects[0]);
        assert_eq!(editor.doc.scene.objects[1], initial.objects[1]);
        assert_ne!(
            editor
                .layout(CANVAS)
                .hit(CLEAR, &editor.state, &editor.doc.scene.objects),
            Some(Action::BeginBendClear),
        );

        pose(&mut editor);
        assert_eq!(editor.doc.world.meshes, expected.doc.world.meshes);
        assert_eq!(editor.doc.world.meshes[0], prior[0]);
        assert_eq!(editor.doc.world.meshes[2], prior[2]);
        assert_ne!(editor.doc.world.meshes[1].vertices, prior[1].vertices);
        assert_eq!(editor.doc.world.meshes[1].indices, prior[1].indices);
        assert_eq!(editor.doc.world.meshes[1].uv, prior[1].uv);
        let after = renderer
            .render(&editor.doc.world, &camera, size.0, size.1)
            .unwrap()
            .to_vec();
        assert_ne!(after, before);
        assert_eq!(
            after,
            renderer
                .render(&expected.doc.world, &camera, size.0, size.1)
                .unwrap(),
        );
        assert_eq!(std::fs::read(&file.0).unwrap(), saved);

        let layout = editor.layout(CANVAS);
        let mut undo = Effects::default();
        editor.action(Action::Undo, false, &layout, &mut undo);
        pose(&mut editor);
        assert!(undo.world && !editor.doc.can_undo() && !editor.doc.dirty());
        assert_eq!(editor.doc.view_revision(), saved_rev);
        assert_eq!(editor.doc.scene, initial);
        assert_eq!(editor.doc.world.meshes, prior);
        let mut redo = Effects::default();
        editor.action(Action::Redo, false, &layout, &mut redo);
        assert!(redo.world && !editor.doc.can_redo());
        assert_eq!(editor.doc.scene, typed);
        editor.action(Action::Save, false, &layout, &mut Effects::default());
        assert!(!editor.doc.dirty());
        assert_eq!(
            Scene::parse(&std::fs::read_to_string(&file.0).unwrap()).unwrap(),
            typed
        );
    }
}

#[test]
fn human_chord_cannot_arm_static_clear_and_held_enter_or_reopen_cannot_confirm() {
    let source = fixture(json!({"kind":"rotate","degrees":[17,22,-8]}), true);
    let scratch = Scratch::save_original(&source);
    let disk = std::fs::read(&scratch.0).unwrap();
    let mut editor = editor_for(source.clone(), Some(scratch.0.clone()));
    let mut clear = ClearBend::default();
    let mut keyboard = Keyboard::default();
    keyboard.set_key_state(Key::LeftShift, true);
    keyboard.set_key_state(Key::F9, true);
    let (handled, e) = event(&mut clear, &mut editor, keyboard.read(), None);
    assert!(handled && !e.world && editor.state.clear_bend.is_none());
    keyboard.set_key_state(Key::F9, false);
    keyboard.set_key_state(Key::LeftShift, false);
    keyboard.set_key_state(Key::Enter, true);
    let (_, pending) = event(&mut clear, &mut editor, keyboard.read(), Some(CLEAR));
    assert!(!pending.world && editor.state.clear_bend.is_some());
    present(&mut clear, &editor);
    present(&mut clear, &editor);
    let (_, pending) = event(&mut clear, &mut editor, keyboard.read(), None);
    assert!(!pending.world && editor.state.clear_bend.is_some());
    let keep = button(&editor, Action::KeepBend);
    let (_, keep) = event(&mut clear, &mut editor, Keys::default(), Some(keep));
    assert!(keep.chrome && !keep.world && !editor.doc.can_undo());
    assert!(editor.state.clear_bend.is_none());

    let (_, pending) = event(&mut clear, &mut editor, Keys::default(), Some(CLEAR));
    assert!(!pending.world && editor.state.clear_bend.is_some());
    present(&mut clear, &editor);
    present(&mut clear, &editor);
    let original_revision = editor.doc.view_revision();
    // A real parse+reopen may have exactly the old revision, object ID and
    // controller, but the old confirmation must not apply in the new doc.
    let reopen = Scene::parse(&std::fs::read_to_string(&scratch.0).unwrap()).unwrap();
    editor.doc = Document::new(reopen, Some(scratch.0.clone())).unwrap();
    assert_eq!(editor.doc.view_revision().1, original_revision.1);
    assert_ne!(editor.doc.view_revision().0, original_revision.0);
    keyboard.set_key_state(Key::Enter, false);
    keyboard.set_key_state(Key::Enter, true);
    let (_, refused) = event(&mut clear, &mut editor, keyboard.read(), None);
    assert!(refused.chrome && !refused.world);
    assert!(editor.state.clear_bend.is_none() && !editor.doc.can_undo());
    assert_eq!(editor.doc.scene, source);
    assert_eq!(std::fs::read(&scratch.0).unwrap(), disk);
}

#[test]
fn static_clear_refuses_undoable_precision_loss_just_like_typed_clear() {
    let mut raw = serde_json::to_value(fixture(
        json!({"kind":"scale","factors":[1,1.25,0.75]}),
        true,
    ))
    .unwrap();
    raw["objects"][PANEL]["position"] = json!([7000, 7000, 0]);
    raw["objects"][PANEL]["geometry"]["source"] = json!({
        "kind":"mesh","positions":[[0.00023,0.000184,0],[0.0001,0.00008,0],[0,0,0.008]],
        "indices":[0,1,2]
    });
    raw["objects"][PANEL]["geometry"]["modifiers"][1]["controller"] = json!({
        "id":"hinge","space":"object_local_m","anchor_m":[0,0,0],"axis":[0,0,1],
        "radius_m":0.1,"angle_deg":45,"falloff":"quartic_sphere"
    });
    let initial = Scene::parse(&raw.to_string()).unwrap();
    let mut typed = initial.clone();
    let error = typed_clear(&mut typed, "hinge").unwrap_err();
    assert_eq!(error.code, "invalid_modifier", "{error}");
    assert!(error.message.contains("collapses a triangle"), "{error}");
    assert_eq!(typed, initial);

    let mut editor = editor_for(initial.clone(), None);
    let prior = editor.doc.world.meshes.clone();
    let revision = editor.doc.view_revision();
    let mut clear = ClearBend::default();
    let (_, pending) = event(&mut clear, &mut editor, Keys::default(), Some(CLEAR));
    assert!(!pending.world && editor.state.clear_bend.is_some());
    present(&mut clear, &editor);
    present(&mut clear, &editor);
    let confirm = button(&editor, Action::ConfirmBendClear);
    let (_, refused) = event(&mut clear, &mut editor, Keys::default(), Some(confirm));
    assert!(!refused.world && editor.state.status.error);
    assert!(editor.state.status.text.contains("collapses a triangle"));
    assert_eq!(editor.doc.scene, initial);
    assert_eq!(editor.doc.world.meshes, prior);
    assert_eq!(editor.doc.view_revision(), revision);
    assert!(!editor.doc.can_undo() && !editor.doc.dirty());
}

#[test]
fn static_confirmation_never_follows_a_different_owner_with_the_same_name() {
    let mut source = fixture(json!({"kind":"rotate","degrees":[17,22,-8]}), true);
    let mut peer = source.objects[PANEL].clone();
    peer.id = "second_plate".to_owned();
    peer.position += Vec3::X;
    assert_eq!(
        peer.geometry.static_point_bend(),
        source.objects[PANEL].geometry.static_point_bend(),
    );
    source.objects.push(peer);
    let mut editor = editor_for(source.clone(), None);
    let mut clear = ClearBend::default();
    let (_, pending) = event(
        &mut clear,
        &mut editor,
        Keys::default(),
        Some((CLEAR.0, CLEAR.1 + 32)),
    );
    assert!(!pending.world && editor.state.clear_bend.is_some());
    present(&mut clear, &editor);
    present(&mut clear, &editor);
    let button = button(&editor, Action::ConfirmBendClear);
    editor.state.selected = PANEL + 1;
    let (_, refused) = event(&mut clear, &mut editor, Keys::default(), Some(button));
    assert!(!refused.world && editor.state.status.error);
    assert!(editor.state.clear_bend.is_none());
    assert_eq!(editor.doc.scene, source);
    assert!(!editor.doc.dirty() && !editor.doc.can_undo());
}
