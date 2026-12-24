//! Actual native inspector layout for the initial static bend action.
use super::super::{
    anchor::{AddInput, AnchorPicker, PickInput, PresentedViewport, RasterStamp},
    ui::{self, Action, AnchorOverlay, Screen},
    Keyboard, Keys,
};
use super::*;
use crate::{
    render::Renderer,
    rig::Clip,
    scene::{Camera, Mesh, Scene},
};
use glam::Vec3;
use minifb::{InputCallback, Key};
use serde_json::{json, Value};

const CANVAS: (u32, u32) = (900, 680);
const PANEL: usize = 2;
const ARM: (usize, usize) = (38, 533);
const ID: &str = "panel";

fn fixture(prefix: Value) -> Scene {
    let mut scene = Scene::parse(include_str!("../examples/human.scene.json")).unwrap();
    scene
        .apply_json(
            &json!({"version":1,"commands":[{
                "op":"create_object","object":{
                  "id":ID, "position":[1.12,0.79,-0.34],
                  "material":{"base_color":[0.31,0.49,0.62],"roughness":0.7,"metallic":0},
                  "geometry":{"kind":"modified","source":{
                    "kind":"mesh","positions":[[0,0,0],[0.21,0.01,0.06],[0.01,0.23,0.03],
                        [0.23,0.22,0.08],[0.51,0,0.15],[0.51,0.23,0.17]],
                    "normals":[[0,0,1],[0,0,1],[0,0,1],[0,0,1],[0,0,1],[0,0,1]],
                    "uv":[[0,0],[0.4,0],[0,0.7],[0.4,0.7],[0.9,0],[0.9,0.7]],
                    "indices":[0,1,2,1,3,2,1,4,3,4,5,3]
                  },"modifiers":[prefix]}
                }
            }]})
            .to_string(),
        )
        .unwrap();
    scene
}

fn selected(scene: Scene) -> Editor {
    let mut e = Editor::new(Document::new(scene, None).unwrap());
    // Inject a positively identified source in this no-display UI test;
    // Editor defaults to disabled until the native window verifies Xlib.
    e.state.static_add_input = true;
    let layout = e.layout(CANVAS);
    let action = layout.hit((35, 213), &e.state, &e.doc.scene.objects);
    assert_eq!(action, Some(Action::Select(PANEL)));
    e.action(action.unwrap(), false, &layout, &mut Effects::default());
    assert_eq!(e.state.selected, PANEL);
    e
}

#[test]
fn eligible_prefix_exposes_distinct_first_bend_inspector_action() {
    for prefix in [
        json!({"kind":"rotate","degrees":[0,30,0]}),
        json!({"kind":"scale","factors":[1.6,0.65,1.35]}),
    ] {
        let editor = selected(fixture(prefix));
        let geometry = &editor.doc.scene.objects[PANEL].geometry;
        assert!(geometry.accepts_static_point_bend());
        assert!(geometry.static_point_bend().is_none());
        let layout = editor.layout(CANVAS);
        let hit = layout.hit(ARM, &editor.state, &editor.doc.scene.objects);
        assert_eq!(
            hit,
            Some(Action::BeginStaticBendAdd),
            "accepted unbent affine mesh lacks the explicit Add local bend inspector action",
        );
        assert!(!editor.doc.dirty() && !editor.doc.can_undo());
    }
    let uniform = fixture(json!({"kind":"scale","factors":[1.3,1.3,1.3]}));
    let mut raw = serde_json::to_value(&uniform).unwrap();
    let u = selected(uniform);
    assert_ne!(hit(&u, ARM), Some(Action::BeginStaticBendAdd));
    raw["objects"][PANEL]["geometry"]["modifiers"]
        .as_array_mut()
        .unwrap()
        .push(json!({"kind":"rotate","degrees":[0,30,0]}));
    let v = selected(Scene::parse(&raw.to_string()).unwrap());
    assert_ne!(hit(&v, ARM), Some(Action::BeginStaticBendAdd));
    raw["objects"][PANEL]["geometry"] = raw["objects"][PANEL]["geometry"]["source"].clone();
    let bare = selected(Scene::parse(&raw.to_string()).unwrap());
    assert_ne!(hit(&bare, ARM), Some(Action::BeginStaticBendAdd));
}

const NATIVE: (usize, usize) = (900, 680);
const SIZE: (u32, u32) = (101, 81);
const PANEL_SLOT: usize = 1;
const HUMAN_SLOT: usize = 2;
const FACE: [usize; 3] = [1, 3, 2];

fn camera(mesh: &Mesh) -> Camera {
    assert_eq!(mesh.indices[3..6], FACE.map(|i| i as u32));
    let [a, b, c] = FACE.map(|i| mesh.vertices[i].position);
    let target = a * 0.24 + b * 0.39 + c * 0.37;
    Camera {
        eye: target + (b - a).cross(c - a).normalize() * 1.45,
        target,
        fov_y_deg: 28.,
    }
}

fn prep(editor: &Editor, view: Camera) -> (Renderer, PresentedViewport) {
    let mut r = Renderer::new();
    r.render(&editor.doc.world, &view, SIZE.0, SIZE.1).unwrap();
    let layout = editor.layout(CANVAS);
    let presented = PresentedViewport {
        frame: RasterStamp {
            number: 1,
            revision: editor.doc.view_revision(),
            camera: view,
            canvas: CANVAS,
            viewport: layout.viewport,
            raster: SIZE,
        },
        clean: true,
    };
    (r, presented)
}

fn pointer(frame: PresentedViewport) -> (usize, usize) {
    let v = frame.frame.viewport;
    let p = (v.x + v.w / 2, v.y + v.h / 2);
    assert_eq!(ui::viewport_pixel(v, SIZE, p), Some((50, 40)));
    p
}

fn hit(editor: &Editor, p: (usize, usize)) -> Option<Action> {
    editor
        .layout(CANVAS)
        .hit(p, &editor.state, &editor.doc.scene.objects)
}

fn pick(
    picker: &mut AnchorPicker,
    editor: &mut Editor,
    renderer: &Renderer,
    frame: PresentedViewport,
    hit: Option<Action>,
    click: Option<(usize, usize)>,
) -> Effects {
    pick_from(picker, editor, renderer, frame, hit, click, true)
}

fn pick_from(
    picker: &mut AnchorPicker,
    editor: &mut Editor,
    renderer: &Renderer,
    frame: PresentedViewport,
    hit: Option<Action>,
    click: Option<(usize, usize)>,
    recorded_down: bool,
) -> Effects {
    let mut effects = Effects::default();
    assert!(picker.handle(
        editor,
        renderer,
        PickInput {
            hit,
            click,
            recorded_down,
            escape: false,
            enter: false,
            playing: false,
            dragging: false,
            presented: Some(frame),
            stable_pointer: true,
        },
        &mut effects,
    ));
    effects
}

fn paint(
    editor: &Editor,
    r: &Renderer,
    frame: PresentedViewport,
    picker: &AnchorPicker,
) -> Vec<u32> {
    let layout = editor.layout(CANVAS);
    let mut pixels = vec![0; NATIVE.0 * NATIVE.1];
    ui::paint(
        &mut pixels,
        &Screen {
            layout: &layout,
            state: &editor.state,
            doc: &editor.doc,
            camera: &frame.frame.camera,
            viewport: r.pixels(),
            viewport_size: SIZE,
            stats: "",
            animation: None,
            terrain_live: false,
            terrain_text: None,
            anchor_overlay: picker.overlay(),
        },
    );
    pixels
}

fn presented_form(picker: &mut AnchorPicker, editor: &Editor) {
    let layout = editor.layout(CANVAS);
    let receipt = picker.add_frame(editor, &layout, NATIVE).unwrap();
    picker.add_submitted(Some(receipt));
    picker.add_submitted(Some(receipt));
}

fn form(
    picker: &mut AnchorPicker,
    editor: &mut Editor,
    frame: PresentedViewport,
    click: Option<(usize, usize)>,
    keys: Keys,
    chars: &[u8],
) -> Effects {
    form_with_origin(picker, editor, frame, click, keys, chars, click.is_some())
}

fn form_with_origin(
    picker: &mut AnchorPicker,
    editor: &mut Editor,
    frame: PresentedViewport,
    click: Option<(usize, usize)>,
    keys: Keys,
    chars: &[u8],
    recorded_down: bool,
) -> Effects {
    let layout = editor.layout(CANVAS);
    let hit = click.and_then(|p| layout.hit(p, &editor.state, &editor.doc.scene.objects));
    let mut effects = Effects::default();
    assert!(picker.handle_add_draft(
        editor,
        &layout,
        AddInput {
            hit,
            recorded_down,
            pointer_intent: click.is_some(),
            keys,
            chars,
            playing: false,
            presented: Some(frame),
            native: NATIVE,
        },
        &mut effects,
    ));
    effects
}

fn complete(
    picker: &mut AnchorPicker,
    editor: &mut Editor,
    frame: PresentedViewport,
    radius: &[u8],
) -> (usize, usize) {
    let layout = editor.layout(CANVAS);
    let d = layout.add_bend_controls().unwrap().dialog;
    assert_eq!(hit(editor, (d.x + d.w - 40, d.y + d.h - 27)), None);
    for (x, y, chars) in [
        (180, 112, &b""[..]),
        (185, 155, radius),
        (185, 192, &b"-29"[..]),
    ] {
        presented_form(picker, editor);
        let e = form(
            picker,
            editor,
            frame,
            Some((d.x + x, d.y + y)),
            Keys::default(),
            chars,
        );
        assert!(e.chrome && !e.world);
    }
    assert!(editor.state.add_draft.as_ref().unwrap().complete());
    let commit = (d.x + d.w - 40, d.y + d.h - 27);
    assert_eq!(hit(editor, commit), Some(Action::CommitStaticBendAdd));
    commit
}

struct Scratch(std::path::PathBuf);
impl Scratch {
    fn original(scene: &Scene) -> Self {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "rozz-first-bend-{}-{nonce}.json",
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
fn real_static_click_and_fresh_button_make_exactly_one_edit_then_explicit_save() {
    // Independent double precision: original triangle [1,3,2] weighted
    // .24/.39/.37 is (.1438,.1733,.0567). Apply Y30 or XYZ factors in f64.
    for (prefix, expected_anchor) in [
        (
            json!({"kind":"rotate","degrees":[0,30,0]}),
            Vec3::new(0.152_884_45, 0.1733, -0.022_796_36),
        ),
        (
            json!({"kind":"scale","factors":[1.6,0.65,1.35]}),
            Vec3::new(0.23008, 0.112645, 0.076545),
        ),
    ] {
        let before = fixture(prefix);
        let file = Scratch::original(&before);
        let disk_before = std::fs::read(&file.0).unwrap();
        let mut editor = selected(before.clone());
        editor.doc = Document::new(before.clone(), Some(file.0.clone())).unwrap();
        let pose = |e: &mut Editor| e.doc.preview.pose(&mut e.doc.world, Clip::Wave, 0.79);
        pose(&mut editor);
        let previous = editor.doc.world.meshes.clone();
        let revision = editor.doc.view_revision();
        let target = editor.doc.preview.active_actor().unwrap().to_owned();
        let (renderer, frame) = prep(&editor, camera(&previous[PANEL_SLOT]));
        let mut picker = AnchorPicker::default();
        let arm = hit(&editor, ARM);
        assert_eq!(arm, Some(Action::BeginStaticBendAdd));
        assert!(pick(&mut picker, &mut editor, &renderer, frame, arm, None).chrome);
        let before_card = paint(&editor, &renderer, frame, &picker);
        let shown = pick(
            &mut picker,
            &mut editor,
            &renderer,
            frame,
            None,
            Some(pointer(frame)),
        );
        assert!(shown.chrome && !shown.world);
        assert!(matches!(
            picker.overlay(),
            Some(AnchorOverlay::Candidate(_))
        ));
        let draft = editor.state.add_draft.as_ref().unwrap();
        assert!(!draft.complete() && draft.axis.is_none());
        assert_eq!(draft.owner, ID);
        assert!(
            draft.anchor.distance(expected_anchor) < 6e-6,
            "{:?} vs {expected_anchor:?}",
            draft.anchor
        );
        assert_ne!(paint(&editor, &renderer, frame, &picker), before_card);
        assert_eq!(editor.doc.scene, before);
        assert_eq!(editor.doc.world.meshes, previous);
        assert!(!editor.doc.dirty() && !editor.doc.can_undo());

        let commit = complete(&mut picker, &mut editor, frame, b"0.28");
        assert!(
            !form(
                &mut picker,
                &mut editor,
                frame,
                Some(commit),
                Keys::default(),
                b""
            )
            .world,
            "a valid but unseen form cannot accept a queued click"
        );
        presented_form(&mut picker, &editor);
        let epoch = editor.state.add_draft.as_ref().unwrap().epoch;
        assert!(
            !form(
                &mut picker,
                &mut editor,
                frame,
                Some(commit),
                Keys::default(),
                b"."
            )
            .world,
            "a valid text change arriving with the click must not commit the old form"
        );
        assert_eq!(editor.state.add_draft.as_ref().unwrap().epoch, epoch);
        assert!(form(&mut picker, &mut editor, frame, None, Keys::default(), b".").chrome);
        assert!(editor.state.add_draft.as_ref().unwrap().complete());
        assert!(
            !form(
                &mut picker,
                &mut editor,
                frame,
                Some(commit),
                Keys::default(),
                b""
            )
            .world,
            "the newly edited epoch has not been presented"
        );
        presented_form(&mut picker, &editor);
        let mut keyboard = Keyboard::default();
        keyboard.track_add_form(true);
        keyboard.set_key_state(Key::Enter, true);
        assert!(!form(&mut picker, &mut editor, frame, None, keyboard.read(), b"").world);
        // The viewport center lies inside the form's Radius field at this
        // canvas size. Use a proven non-control instead of refocusing it.
        let blank = (1, 1);
        assert_eq!(hit(&editor, blank), None);
        let ready_epoch = editor.state.add_draft.as_ref().unwrap().epoch;
        assert!(
            !form(
                &mut picker,
                &mut editor,
                frame,
                Some(blank),
                Keys::default(),
                b""
            )
            .world,
            "clicking away from the form cannot blur-commit"
        );
        assert_eq!(editor.state.add_draft.as_ref().unwrap().epoch, ready_epoch);
        assert!(
            !form_with_origin(
                &mut picker,
                &mut editor,
                frame,
                Some(commit),
                Keys::default(),
                b"",
                false
            )
            .world,
            "cursor-at-Apply after a fallback held movement is not a recorded button-down",
        );
        keyboard.set_key_state(Key::Enter, false);
        let _ = keyboard.read();

        let epoch = editor.state.add_draft.as_ref().unwrap().epoch;
        keyboard.set_key_state(Key::Enter, true);
        keyboard.set_key_state(Key::F10, true);
        assert!(
            !form(&mut picker, &mut editor, frame, None, keyboard.read(), b"").world,
            "F10 with Enter in one callback batch must not confirm"
        );
        keyboard.set_key_state(Key::Enter, false);
        keyboard.set_key_state(Key::F10, false);
        let _ = keyboard.read();

        keyboard.set_key_state(Key::LeftCtrl, true);
        let _ = keyboard.read(); // Ctrl was already held at the previous presentation.
        keyboard.set_key_state(Key::F10, true);
        keyboard.set_key_state(Key::LeftCtrl, false);
        let ctrl_then_released = keyboard.read();
        assert!(
            !ctrl_then_released.ctrl(),
            "sampling would miss this modifier"
        );
        assert!(
            !form(
                &mut picker,
                &mut editor,
                frame,
                None,
                ctrl_then_released,
                b""
            )
            .world,
            "event-time held Ctrl must survive its release before dispatch"
        );
        keyboard.set_key_state(Key::F10, false);
        let _ = keyboard.read();

        let dialog = editor.layout(CANVAS).add_bend_controls().unwrap().dialog;
        let axis_x = (dialog.x + 120, dialog.y + 112);
        assert!(matches!(
            hit(&editor, axis_x),
            Some(Action::SetDraftAxis(_))
        ));
        for (click, recorded) in [(axis_x, true), (blank, false), (commit, true)] {
            keyboard.set_key_state(Key::F10, true);
            assert!(
                !form_with_origin(
                    &mut picker,
                    &mut editor,
                    frame,
                    Some(click),
                    keyboard.read(),
                    b"",
                    recorded,
                )
                .world,
                "F10 mixed with an actual or sampled pointer report must not apply",
            );
            assert_eq!(editor.state.add_draft.as_ref().unwrap().epoch, epoch);
            assert!(editor.state.status.text.contains("F10 alone"));
            keyboard.set_key_state(Key::F10, false);
            let _ = keyboard.read();
        }

        keyboard.set_key_state(Key::F10, true);
        keyboard.set_key_state(Key::F10, false);
        keyboard.set_key_state(Key::F10, true);
        assert!(!form(&mut picker, &mut editor, frame, None, keyboard.read(), b"").world);
        keyboard.set_key_state(Key::F10, false);
        let _ = keyboard.read();

        // Even a character that the numeric editor ignores came with this
        // real click. It must prevent both form and authored-scene changes.
        keyboard.add_char('λ' as u32);
        assert!(
            !form(
                &mut picker,
                &mut editor,
                frame,
                Some(commit),
                keyboard.read(),
                b""
            )
            .world,
            "a recorded button-down mixed with another reported character cannot apply"
        );
        assert_eq!(editor.state.add_draft.as_ref().unwrap().epoch, epoch);
        assert!(picker.active() && !editor.doc.can_undo());
        assert_eq!(editor.doc.view_revision(), revision);
        assert_eq!(std::fs::read(&file.0).unwrap(), disk_before);
        let expected_controller = editor
            .state
            .add_draft
            .as_ref()
            .unwrap()
            .controller()
            .unwrap();
        let mut expected = before.clone();
        expected
            .apply_json(
                &json!({"version":1,"commands":[{
                    "op":"set_point_bend","id":ID,"controller":expected_controller
                }]})
                .to_string(),
            )
            .unwrap();

        let effect = if expected_anchor.x < 0.2 {
            // A fresh, isolated callback edge is not Enter or sampled click.
            keyboard.set_key_state(Key::F10, true);
            form_with_origin(
                &mut picker,
                &mut editor,
                frame,
                None,
                keyboard.read(),
                b"",
                false,
            )
        } else {
            form(
                &mut picker,
                &mut editor,
                frame,
                Some(commit),
                Keys::default(),
                b"",
            )
        };
        assert!(
            effect.world && !effect.pose_target && !picker.active(),
            "explicit confirmation at {expected_anchor:?}: {}",
            editor.state.status.text
        );
        assert!(!editor.doc.can_redo() && editor.doc.can_undo() && editor.doc.dirty());
        assert_eq!(editor.doc.view_revision().1, revision.1 + 1);
        assert_eq!(editor.doc.scene, expected);
        assert_eq!(editor.doc.preview.active_actor(), Some(target.as_str()));
        assert_eq!(editor.state.selected, PANEL);
        assert_eq!(hit(&editor, ARM), Some(Action::PickBendAnchor));
        pose(&mut editor);
        let deformed = editor.doc.world.meshes[PANEL_SLOT].clone();
        assert!(deformed
            .vertices
            .iter()
            .zip(&previous[PANEL_SLOT].vertices)
            .any(|(a, b)| a.position != b.position));
        assert_eq!(deformed.indices, previous[PANEL_SLOT].indices);
        assert_eq!(deformed.uv, previous[PANEL_SLOT].uv);
        assert_eq!(editor.doc.world.meshes[HUMAN_SLOT], previous[HUMAN_SLOT]);
        assert_eq!(editor.doc.world.meshes[0], previous[0]);

        let layout = editor.layout(CANVAS);
        editor.action(Action::Undo, false, &layout, &mut Effects::default());
        pose(&mut editor);
        assert_eq!(editor.doc.scene, before);
        assert_eq!(editor.doc.world.meshes, previous);
        assert_eq!(editor.doc.view_revision(), revision);
        assert!(!editor.doc.can_undo() && !editor.doc.dirty());
        editor.action(Action::Redo, false, &layout, &mut Effects::default());
        assert_eq!(editor.doc.scene, expected);
        assert_eq!(editor.doc.world.meshes[PANEL_SLOT], deformed);
        assert_eq!(std::fs::read(&file.0).unwrap(), disk_before);
        editor.action(Action::Save, false, &layout, &mut Effects::default());
        assert_eq!(
            Scene::parse(&std::fs::read_to_string(&file.0).unwrap()).unwrap(),
            expected
        );
        assert!(!editor.doc.dirty());
    }
}

#[test]
fn missing_backend_or_sampled_press_cannot_arm_pick_or_apply_first_bend() {
    let scene = fixture(json!({"kind":"scale","factors":[1.6,0.65,1.35]}));
    let mut editor = selected(scene.clone());
    let before = editor.doc.world.meshes.clone();
    let (renderer, frame) = prep(&editor, camera(&before[PANEL_SLOT]));
    let mut picker = AnchorPicker::default();
    let supported = paint(&editor, &renderer, frame, &picker);
    let arm = hit(&editor, ARM);
    assert_eq!(arm, Some(Action::BeginStaticBendAdd));

    assert!(!super::super::ui::State::default().static_add_input);
    editor.state.static_add_input = false; // default without a verified native backend
    assert_ne!(hit(&editor, ARM), arm);
    assert_ne!(paint(&editor, &renderer, frame, &picker), supported);
    assert!(!pick(&mut picker, &mut editor, &renderer, frame, arm, None).world);
    assert!(!picker.active() && editor.state.add_draft.is_none());

    editor.state.static_add_input = true;
    assert!(!pick_from(&mut picker, &mut editor, &renderer, frame, arm, None, false).world,);
    assert!(
        !picker.active(),
        "unrecorded button-down cannot even arm Add"
    );
    pick(&mut picker, &mut editor, &renderer, frame, arm, None);
    pick_from(
        &mut picker,
        &mut editor,
        &renderer,
        frame,
        None,
        Some(pointer(frame)),
        false,
    );
    assert!(matches!(picker.overlay(), Some(AnchorOverlay::Armed)));
    assert!(editor.state.add_draft.is_none());
    pick(
        &mut picker,
        &mut editor,
        &renderer,
        frame,
        None,
        Some(pointer(frame)),
    );
    let commit = complete(&mut picker, &mut editor, frame, b"0.28");
    presented_form(&mut picker, &editor);

    editor.state.static_add_input = false;
    let e = form(
        &mut picker,
        &mut editor,
        frame,
        Some(commit),
        Keys::default(),
        b"",
    );
    assert!(!e.world && !picker.active() && editor.state.add_draft.is_none());
    assert_eq!(editor.doc.scene, scene);
    assert_eq!(editor.doc.world.meshes, before);
    assert!(!editor.doc.can_undo() && !editor.doc.dirty());
}

#[test]
fn effectless_or_stale_add_leaves_source_history_and_actual_preview_exact() {
    let scene = fixture(json!({"kind":"scale","factors":[1.6,0.65,1.35]}));
    let mut editor = selected(scene.clone());
    let unchanged = editor.doc.world.meshes.clone();
    let old = editor.doc.view_revision();
    let (renderer, frame) = prep(&editor, camera(&unchanged[PANEL_SLOT]));
    let mut picker = AnchorPicker::default();
    let arm = hit(&editor, ARM);
    pick(&mut picker, &mut editor, &renderer, frame, arm, None);
    pick(
        &mut picker,
        &mut editor,
        &renderer,
        frame,
        None,
        Some(pointer(frame)),
    );
    let commit = complete(&mut picker, &mut editor, frame, b"0.001");
    presented_form(&mut picker, &editor);
    let e = form(
        &mut picker,
        &mut editor,
        frame,
        Some(commit),
        Keys::default(),
        b"",
    );
    assert!(!e.world && e.chrome && editor.state.status.error);
    assert!(editor.state.status.text.contains("No vertex moves"));
    assert_eq!(editor.doc.scene, scene);
    assert_eq!(editor.doc.world.meshes, unchanged);
    assert_eq!(editor.doc.view_revision(), old);
    assert!(!editor.doc.can_undo() && !editor.doc.dirty());
    assert!(
        picker.active(),
        "valid draft can be fixed without mutating scene"
    );

    editor.doc = Document::new(scene.clone(), None).unwrap();
    assert_eq!(editor.doc.view_revision().1, old.1);
    assert_ne!(editor.doc.view_revision().0, old.0);
    let e = form(
        &mut picker,
        &mut editor,
        frame,
        Some(commit),
        Keys::default(),
        b"",
    );
    assert!(!e.world && !picker.active() && editor.state.status.error);
    assert!(editor.state.add_draft.is_none() && !editor.doc.dirty());
    assert_eq!(editor.doc.scene, scene);
}

#[test]
fn visible_identically_indexed_blocker_never_creates_a_first_bend_draft() {
    let mut scene = fixture(json!({"kind":"rotate","degrees":[0,30,0]}));
    let temp = selected(scene.clone());
    let view = camera(&temp.doc.world.meshes[PANEL_SLOT]);
    let mut near = scene.objects[PANEL].clone();
    near.id = "other_panel".to_owned();
    near.position += (view.eye - view.target).normalize() * 0.28;
    scene.objects.push(near);
    let mut editor = selected(scene.clone());
    let (renderer, frame) = prep(&editor, view);
    assert_eq!(
        renderer
            .probe_triangle(&editor.doc.world, &view, SIZE, (50, 40))
            .unwrap()
            .unwrap()
            .mesh_index,
        2
    );
    let mut picker = AnchorPicker::default();
    let arm = hit(&editor, (ARM.0, ARM.1 + 32));
    assert_eq!(arm, Some(Action::BeginStaticBendAdd));
    pick(&mut picker, &mut editor, &renderer, frame, arm, None);
    let e = pick(
        &mut picker,
        &mut editor,
        &renderer,
        frame,
        None,
        Some(pointer(frame)),
    );
    assert!(!e.world && editor.state.status.error && editor.state.add_draft.is_none());
    assert!(matches!(picker.overlay(), Some(AnchorOverlay::Armed)));
    assert_eq!(editor.doc.scene, scene);
    assert!(!editor.doc.dirty() && !editor.doc.can_undo());
}
