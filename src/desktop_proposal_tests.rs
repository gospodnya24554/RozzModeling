use super::super::{key_action, Keyboard};
use super::*;
use crate::scene::{Geometry, Scene};
use glam::Vec3;
use minifb::{InputCallback, Key};

const EXTENT: (u32, u32) = (1280, 760);

fn editor_fixture() -> Editor {
    let mut scene = Scene::demo();
    scene.objects.truncate(2);
    scene.objects[0].geometry = Geometry::Box { size: Vec3::ONE };
    scene.objects[0].material.roughness = 0.25;
    scene.objects[1].geometry = Geometry::Sphere {
        radius: 1.,
        segments: 12,
    };
    Editor::new(Document::new(scene, None).unwrap())
}

fn action(editor: &mut Editor, a: Action) -> Effects {
    let layout = editor.layout(EXTENT);
    let mut effects = Effects::default();
    editor.action(a, false, &layout, &mut effects);
    effects
}

fn key(editor: &mut Editor, k: Key, ctrl: bool) -> Effects {
    let mut input = Keyboard::default();
    if ctrl {
        input.set_key_state(Key::LeftCtrl, true);
    }
    input.set_key_state(k, true);
    action(editor, key_action(input.read()).expect("mapped shortcut"))
}

#[test]
fn offline_proposal_accept_is_one_normal_undo_and_redo() {
    let mut editor = editor_fixture();
    let before = editor.doc.scene.clone();
    let slot = editor.doc.preview.proposal_primitive_mesh(0).unwrap();
    let mesh = editor.doc.world.meshes[slot].material;
    let proposed = key(&mut editor, Key::F3, false);
    assert!(proposed.chrome && !proposed.world && !proposed.paint);
    assert_eq!(editor.doc.scene, before);
    assert_eq!(editor.doc.world.meshes[slot].material, mesh);
    assert!(!editor.doc.dirty() && !editor.doc.can_undo());

    let accepted = key(&mut editor, Key::F6, false);
    assert!(accepted.chrome && accepted.world && !accepted.paint);
    let mut after = before.clone();
    after.objects[0].material.roughness = 0.75;
    assert_eq!(editor.doc.scene, after);
    assert_eq!(
        editor.doc.world.meshes[slot].material,
        after.objects[0].material
    );
    assert!(editor.doc.dirty() && editor.doc.can_undo());
    assert!(!key(&mut editor, Key::F6, false).world);

    assert!(key(&mut editor, Key::Z, true).world);
    assert_eq!(editor.doc.scene, before);
    assert_eq!(editor.doc.world.meshes[slot].material, mesh);
    assert!(!editor.doc.dirty() && !editor.doc.can_undo());
    assert!(key(&mut editor, Key::Y, true).world);
    assert_eq!(editor.doc.scene, after);
}

#[test]
fn offline_proposal_reject_does_not_consume_redo_or_touch_disk() {
    let mut editor = editor_fixture();
    action(&mut editor, Action::Step(Field::Roughness, 1));
    action(&mut editor, Action::Undo);
    let before = editor.doc.scene.clone();
    let dir = std::env::temp_dir().join(format!(
        "rozz-offline-proposal-{}-{}",
        std::process::id(),
        editor.doc.view_revision().0
    ));
    std::fs::create_dir(&dir).unwrap();
    let source = dir.join("scene.json");
    let bytes = serde_json::to_vec(&before).unwrap();
    std::fs::write(&source, &bytes).unwrap();
    editor.doc = Document::new(before.clone(), Some(source.clone())).unwrap();
    action(&mut editor, Action::Step(Field::Roughness, 1));
    action(&mut editor, Action::Undo);
    action(&mut editor, Action::ProposeMaterial);
    assert!(!action(&mut editor, Action::RejectMaterial).world);
    assert_eq!(editor.doc.scene, before);
    assert!(!editor.doc.can_undo() && editor.doc.can_redo());
    assert!(!action(&mut editor, Action::ApplyMaterial).world);
    assert_eq!(std::fs::read(&source).unwrap(), bytes);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn offline_proposal_stale_against_roundtrips_and_reopened_document() {
    let mut editor = editor_fixture();
    let before = editor.doc.scene.clone();
    action(&mut editor, Action::ProposeMaterial);
    action(&mut editor, Action::Select(1));
    action(&mut editor, Action::Select(0));
    assert!(!action(&mut editor, Action::ApplyMaterial).world);
    assert!(editor.state.status.error && editor.state.status.text.contains("stale"));
    assert_eq!(editor.doc.scene, before);
    assert!(!editor.doc.can_undo());

    action(&mut editor, Action::ProposeMaterial);
    action(&mut editor, Action::Step(Field::X, 1));
    action(&mut editor, Action::Undo);
    assert!(!action(&mut editor, Action::ApplyMaterial).world);
    assert_eq!(editor.doc.scene, before);
    assert!(!editor.doc.can_undo() && editor.doc.can_redo());

    action(&mut editor, Action::ProposeMaterial);
    editor.doc = Document::new(before.clone(), None).unwrap();
    assert!(!action(&mut editor, Action::ApplyMaterial).world);
    assert_eq!(editor.doc.scene, before);
    assert!(!editor.doc.can_undo());
}

#[test]
fn offline_proposal_rejects_unsupported_and_does_not_commit_numeric_draft() {
    let mut editor = editor_fixture();
    let before = editor.doc.scene.clone();
    action(&mut editor, Action::Number(Field::Roughness));
    assert!(editor.state.number.as_mut().unwrap().insert(b'1'));
    assert!(!action(&mut editor, Action::ProposeMaterial).world);
    assert!(editor.state.number.is_some());
    assert_eq!(editor.doc.scene, before);
    assert!(!editor.doc.can_undo());

    let unsupported = Scene::parse(include_str!("../examples/human.scene.json")).unwrap();
    editor = Editor::new(Document::new(unsupported.clone(), None).unwrap());
    assert!(!action(&mut editor, Action::ProposeMaterial).world);
    assert!(editor.state.status.error);
    assert!(!action(&mut editor, Action::ApplyMaterial).world);
    assert_eq!(editor.doc.scene, unsupported);
    assert!(!editor.doc.can_undo());
}

#[test]
fn offline_proposal_buttons_use_the_same_review_and_enter_does_not_shadow_numbers() {
    use super::super::proposal_enter_action;
    let mut editor = editor_fixture();
    let mut keys = Keyboard::default();
    keys.set_key_state(Key::Enter, true);
    let enter = keys.read();
    assert_eq!(proposal_enter_action(enter, false, false), None);
    assert_eq!(proposal_enter_action(enter, true, true), None);
    assert_eq!(
        proposal_enter_action(enter, false, true),
        Some(Action::ApplyMaterial)
    );

    let click = |editor: &mut Editor, pos| {
        let layout = editor.layout(EXTENT);
        let hit = layout
            .hit(pos, &editor.state, &editor.doc.scene.objects)
            .unwrap();
        action(editor, hit)
    };
    click(&mut editor, (715, 28));
    let before = editor.doc.scene.clone();
    assert!(editor.state.material_proposal.is_some());
    assert!(!click(&mut editor, (590, 695)).world);
    assert!(editor.state.material_proposal.is_none());
    assert_eq!(editor.doc.scene, before);
    click(&mut editor, (715, 28));
    assert!(click(&mut editor, (390, 695)).world);
    assert_eq!(editor.doc.scene.objects[0].material.roughness, 0.75);
}

#[test]
fn offline_proposal_blank_card_is_not_viewport_blur() {
    let mut editor = editor_fixture();
    let blank = (305, 644);
    let ordinary_viewport = (800, 500);
    let layout = editor.layout(EXTENT);
    assert!(layout.viewport_body_at(blank, &editor.state));
    action(&mut editor, Action::ProposeMaterial);
    assert!(editor.state.material_proposal.is_some());
    action(&mut editor, Action::Number(Field::Roughness));
    editor.state.number.as_mut().unwrap().text = "0.61".into();

    // A blank card press has no action and must not qualify as a generic
    // viewport press that would blur and commit the inspector draft.
    assert_eq!(
        layout.hit(blank, &editor.state, &editor.doc.scene.objects),
        None
    );
    assert!(!layout.viewport_body_at(blank, &editor.state));
    assert!(layout.viewport_body_at(ordinary_viewport, &editor.state));
    assert_eq!(editor.state.number.as_ref().unwrap().text, "0.61");
    assert_eq!(editor.doc.scene.objects[0].material.roughness, 0.25);
    assert!(!editor.doc.can_undo());
}
