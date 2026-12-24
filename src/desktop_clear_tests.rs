//! Actual keyboard/router, software hit/layout and CPU mesh; no native display.
use super::super::{
    model::{Document, Field},
    ui::{self, Screen},
    Keyboard, MediaControls,
};
use super::*;
use crate::{rig::Clip, scene::Scene};
use glam::Vec3;
use minifb::InputCallback;
use std::{
    path::PathBuf,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

const CANVAS: (u32, u32) = (900, 680);
const NATIVE: (usize, usize) = (900, 680);

fn source() -> Scene {
    let mut scene = Scene::parse(include_str!("../examples/human.scene.json")).unwrap();
    scene
        .apply_json(include_str!("../examples/human-nose.commands.json"))
        .unwrap();
    let mut other = scene.objects[0].clone();
    other.id = "other_human".into();
    other.position = Vec3::new(1.85, 0.35, -0.4);
    scene.objects.push(other);
    scene
}

fn keys(key: Key) -> Keys {
    let mut k = Keyboard::default();
    k.set_key_state(key, true);
    k.read()
}

fn chord() -> Keys {
    let mut k = Keyboard::default();
    k.set_key_state(Key::LeftShift, true);
    k.set_key_state(Key::F9, true);
    k.read()
}

fn act(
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
            native: NATIVE,
        },
        &mut effects,
    );
    (handled, effects)
}

fn present(clear: &mut ClearBend, editor: &Editor) -> Frame {
    let layout = editor.layout(CANVAS);
    let stamp = ClearBend::frame(editor, &layout, CANVAS, NATIVE).unwrap();
    clear.submitted(Some(stamp));
    stamp
}

fn button(editor: &Editor, action: Action) -> (usize, usize) {
    let (button, _, _) = editor
        .layout(CANVAS)
        .clear_bend_buttons()
        .unwrap()
        .into_iter()
        .find(|entry| entry.1 == action)
        .unwrap();
    (button.x + button.w / 2, button.y + button.h / 2)
}

fn pixels(editor: &Editor) -> Vec<u32> {
    let layout = editor.layout(CANVAS);
    let mut frame = vec![0; CANVAS.0 as usize * CANVAS.1 as usize];
    ui::paint(
        &mut frame,
        &Screen {
            layout: &layout,
            state: &editor.state,
            doc: &editor.doc,
            camera: &editor.doc.scene.camera,
            viewport: &[0x123456],
            viewport_size: (1, 1),
            stats: "",
            animation: None,
            terrain_live: false,
            terrain_text: None,
            anchor_overlay: None,
        },
    );
    frame
}

struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn presented_click_clears_only_the_selected_controller_with_exact_undo_save_and_pose() {
    let original = source();
    let path = Scratch(std::env::temp_dir().join(format!(
            "rozz-clear-{}-{}.json",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        )));
    let file_before = serde_json::to_vec(&original).unwrap();
    std::fs::write(&path.0, &file_before).unwrap();
    let mut editor = Editor::new(Document::new(original.clone(), Some(path.0.clone())).unwrap());
    let layout = editor.layout(CANVAS);
    editor.action(Action::Select(2), false, &layout, &mut Effects::default());
    let active_before = editor.doc.preview.active_actor().unwrap().to_owned();
    assert_eq!(active_before, "other_human");
    let now = Instant::now();
    let mut media = MediaControls::default();
    media.playback.select_next(3, Clip::ALL.len());
    let clip = media.clip();
    assert_eq!(clip, Clip::Wave);
    media.playback.seek(0.79 / clip.duration(), clip.duration());
    media.playback.toggle(now);
    let playhead = media.playback.seconds();
    editor
        .doc
        .preview
        .pose(&mut editor.doc.world, clip, playhead);
    let original_meshes = editor.doc.world.meshes.clone();
    let target = editor
        .doc
        .preview
        .active_actor_mesh(&active_before, &editor.doc.world)
        .unwrap();
    let old = pixels(&editor);

    let mut clear = ClearBend::default();
    let (handled, effects) = act(&mut clear, &mut editor, chord(), None);
    assert!(handled && effects.chrome && !effects.world);
    assert!(!editor.state.preview_enabled());
    assert_eq!(editor.doc.scene, original);
    assert_eq!(editor.doc.world.meshes, original_meshes);
    assert!(!editor.doc.dirty() && !editor.doc.can_undo());
    let (x, y) = button(&editor, Action::ConfirmBendClear);
    let layout = editor.layout(CANVAS);
    assert_eq!(
        layout.hit((x, y), &editor.state, &editor.doc.scene.objects),
        Some(Action::ConfirmBendClear)
    );
    assert_eq!(
        layout.hit((30, 140), &editor.state, &editor.doc.scene.objects),
        None
    );
    let painted = pixels(&editor);
    assert_ne!(
        painted[y * CANVAS.0 as usize + x],
        old[y * CANVAS.0 as usize + x]
    );

    // A queued press before or at the first submission cannot confirm.
    for first_submit in [false, true] {
        if first_submit {
            present(&mut clear, &editor);
        }
        let (handled, effects) = act(&mut clear, &mut editor, Keys::default(), Some((x, y)));
        assert!(handled && !effects.world && !editor.doc.can_undo());
        assert_eq!(editor.doc.scene, original);
    }
    present(&mut clear, &editor);
    // While modal, the real wall-clock playhead suspends, losing no position.
    assert!(!media.playback.advance(
        now + Duration::from_secs(12),
        clip.duration(),
        editor.state.preview_enabled()
    ));
    assert_eq!(media.playback.seconds(), playhead);
    assert!(media.playback.playing());
    let (handled, effects) = act(&mut clear, &mut editor, Keys::default(), Some((x, y)));
    assert!(handled && effects.world && !effects.reset && !effects.pose_target);
    assert!(editor.state.clear_bend.is_none());
    assert_eq!(editor.state.selected, 2);
    assert_eq!(
        editor.doc.preview.active_actor(),
        Some(active_before.as_str())
    );
    assert_eq!(std::fs::read(&path.0).unwrap(), file_before);
    let mut no_bend = original.clone();
    let crate::scene::Geometry::Human { point_bend, .. } = &mut no_bend.objects[2].geometry else {
        unreachable!()
    };
    *point_bend = None;
    assert_eq!(editor.doc.scene, no_bend);
    assert!(editor.doc.dirty() && editor.doc.can_undo());

    assert_eq!(media.clip(), clip);
    assert_eq!(media.playback.seconds(), playhead);
    assert!(media.playback.playing());
    editor
        .doc
        .preview
        .pose(&mut editor.doc.world, clip, playhead);
    let cleared_mesh = &editor.doc.world.meshes[target];
    let want = crate::rig::Animator::new(&no_bend.objects[2])
        .unwrap()
        .mesh_at(clip, playhead);
    assert_eq!(cleared_mesh, &want);
    assert_ne!(cleared_mesh.vertices, original_meshes[target].vertices);
    assert_eq!(cleared_mesh.indices, original_meshes[target].indices);
    for (i, mesh) in editor
        .doc
        .world
        .meshes
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != target)
    {
        assert_eq!(mesh, &original_meshes[i]);
    }

    let mut e = Effects::default();
    editor.action(Action::Undo, false, &layout, &mut e);
    assert!(e.world && !e.pose_target);
    editor
        .doc
        .preview
        .pose(&mut editor.doc.world, clip, playhead);
    assert_eq!(editor.doc.scene, original);
    assert_eq!(editor.doc.world.meshes, original_meshes);
    assert!(!editor.doc.dirty() && !editor.doc.can_undo());
    editor.action(Action::Redo, false, &layout, &mut Effects::default());
    assert_eq!(editor.doc.scene, no_bend);
    assert_eq!(editor.doc.save().unwrap(), path.0);
    assert_eq!(
        Scene::parse(&std::fs::read_to_string(&path.0).unwrap()).unwrap(),
        no_bend
    );
}

#[test]
fn held_enter_early_popup_stale_token_and_escape_do_not_commit() {
    let mut editor = Editor::new(Document::new(source(), None).unwrap());
    let original = editor.doc.scene.clone();
    let mut clear = ClearBend::default();
    let mut keyboard = Keyboard::default();
    keyboard.set_key_state(Key::Enter, true); // Already down on the arm frame.
    keyboard.set_key_state(Key::LeftShift, true);
    keyboard.set_key_state(Key::F9, true);
    assert!(act(&mut clear, &mut editor, keyboard.read(), None).0);
    let stale = present(&mut clear, &editor);
    present(&mut clear, &editor);
    keyboard.set_key_state(Key::Enter, true);
    assert!(!act(&mut clear, &mut editor, keyboard.read(), None).1.world);
    let clear_button = button(&editor, Action::ConfirmBendClear);
    assert!(
        !act(
            &mut clear,
            &mut editor,
            keys(Key::Escape),
            Some(clear_button)
        )
        .1
        .world
    );
    assert!(editor.state.clear_bend.is_none());

    act(&mut clear, &mut editor, chord(), None);
    clear.submitted(Some(stale));
    clear.submitted(Some(stale));
    assert!(
        !act(&mut clear, &mut editor, Keys::default(), Some(clear_button))
            .1
            .world
    );
    assert_eq!(editor.doc.scene, original);
    assert!(!editor.doc.can_undo());
    present(&mut clear, &editor);
    present(&mut clear, &editor);
    let (handled, effects) = act(&mut clear, &mut editor, keys(Key::NumPadEnter), None);
    assert!(handled && effects.world);
    assert!(editor.doc.scene.objects[0].geometry.point_bend().is_none());
    assert_eq!(editor.doc.scene.objects[2], original.objects[2]);
}

#[test]
fn changed_selection_document_revision_and_conflicting_edit_never_clear() {
    let mut editor = Editor::new(Document::new(source(), None).unwrap());
    let mut clear = ClearBend::default();
    for change in 0..3 {
        if change == 2 {
            editor.doc = Document::new(editor.doc.scene.clone(), None).unwrap();
        }
        editor.state.selected = 0;
        act(&mut clear, &mut editor, chord(), None);
        present(&mut clear, &editor);
        present(&mut clear, &editor);
        match change {
            0 => editor.state.selected = 2, // Same controller name, different owner.
            1 => {
                assert!(editor.doc.edit(0, Field::X, 0.32).unwrap());
            }
            _ => {
                // Replace with another valid revision-zero project whose owners
                // and bend IDs are the same. This is a different document.
                let revision_zero = editor.doc.view_revision();
                editor.doc = Document::new(editor.doc.scene.clone(), None).unwrap();
                assert_eq!(editor.doc.view_revision().1, revision_zero.1);
                assert_ne!(editor.doc.view_revision().0, revision_zero.0);
            }
        }
        let intact = editor.doc.scene.clone();
        assert!(!act(&mut clear, &mut editor, keys(Key::Enter), None).1.world);
        assert_eq!(editor.doc.scene, intact);
        assert!(editor.state.clear_bend.is_none());
    }
    let layout = editor.layout(CANVAS);
    editor.action(
        Action::Number(Field::BendAngle),
        false,
        &layout,
        &mut Effects::default(),
    );
    assert!(editor.state.number.is_some());
    assert!(!act(&mut clear, &mut editor, chord(), None).1.world);
    assert!(editor.state.number.is_some() && editor.state.clear_bend.is_none());
    editor.action(Action::Cancel, false, &layout, &mut Effects::default());
    editor.state.help = true;
    assert!(!act(&mut clear, &mut editor, chord(), None).0);
    assert!(editor.state.help && editor.state.clear_bend.is_none());
    editor.state.help = false;
    assert!(!clear.handle(
        &mut editor,
        &layout,
        Input {
            keys: chord(),
            hit: None,
            active: true,
            anchor_active: true,
            canvas: CANVAS,
            native: NATIVE
        },
        &mut Effects::default()
    ));
    assert!(editor.state.clear_bend.is_none());

    // Tiny/scaled/unfocused contexts cannot confirm a stale visible popup.
    act(&mut clear, &mut editor, chord(), None);
    present(&mut clear, &editor);
    present(&mut clear, &editor);
    let tiny = editor.layout((160, 120));
    let mut e = Effects::default();
    assert!(clear.handle(
        &mut editor,
        &tiny,
        Input {
            keys: keys(Key::Enter),
            hit: None,
            active: true,
            anchor_active: false,
            canvas: (160, 120),
            native: (160, 120)
        },
        &mut e
    ));
    assert!(!e.world);
    assert!(clear.handle(
        &mut editor,
        &layout,
        Input {
            keys: keys(Key::Enter),
            hit: None,
            active: false,
            anchor_active: false,
            canvas: CANVAS,
            native: NATIVE
        },
        &mut e
    ));
    assert!(!e.world && editor.state.clear_bend.is_none());
    assert!(!editor.doc.can_undo());
}

#[test]
fn failed_rebuild_restores_complete_controller_and_previous_cpu_mesh() {
    let mut doc = Document::new(source(), None).unwrap();
    let original = doc.scene.objects[0].geometry.point_bend().unwrap().clone();
    let before = doc.world.meshes.clone();
    // Inject a late validation failure directly in the fixture, after the
    // valid previous preview. A failed clear must not publish anything.
    doc.scene.objects[1].material.roughness = -1.;
    assert!(doc
        .clear_bend_controller(0, "adult_manikin", &original)
        .is_err());
    assert_eq!(doc.scene.objects[0].geometry.point_bend(), Some(&original));
    assert_eq!(doc.world.meshes, before);
    assert!(!doc.can_undo() && !doc.dirty());
}
