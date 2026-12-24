//! Real desktop UI actions, transactions and CPU geometry, without a display.
use super::*;
use crate::{
    rig::Clip,
    scene::{Mesh, Scene, Vertex},
};
use std::{
    fs,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

fn authored_scene() -> Scene {
    let mut scene = Scene::parse(include_str!("../examples/human.scene.json")).unwrap();
    scene
        .apply_json(include_str!("../examples/human-nose.commands.json"))
        .unwrap();
    let mut sibling = scene.objects[0].clone();
    sibling.id = "second_actor".to_owned();
    sibling.position.x = 1.25;
    scene.objects.push(sibling);
    scene
}

fn angle(editor: &Editor, object: usize) -> f32 {
    editor.doc.scene.objects[object]
        .geometry
        .point_bend()
        .unwrap()
        .angle_deg
}

fn start_angle(editor: &mut Editor, text: &str) {
    let layout = editor.layout((1280, 760));
    // Fixture has three rows; the new field is directly below stock materials.
    let action = layout
        .hit((150, 502), &editor.state, &editor.doc.scene.objects)
        .expect("select the visible angle field");
    assert!(matches!(action, Action::Number(_)));
    editor.action(action, false, &layout, &mut Effects::default());
    let input = editor.state.number.as_mut().unwrap();
    assert!(text.bytes().all(|ch| input.insert(ch)));
}

fn bits(v: Vertex) -> [u32; 6] {
    let [x, y, z] = v.position.to_array();
    let [nx, ny, nz] = v.normal.to_array();
    [x, y, z, nx, ny, nz].map(f32::to_bits)
}

fn eyes() -> Vec<usize> {
    // Independent byte reading of the released RZG skin, not a geometric guess about eyes.
    let raw = include_bytes!("../assets/human-rig.rzg");
    assert_eq!(&raw[..4], b"RZG1");
    let bones = u16::from_le_bytes(raw[4..6].try_into().unwrap());
    let mut at = 10;
    let mut eye_joints = Vec::new();
    for joint in 0..bones {
        let length = raw[at] as usize;
        let name = &raw[at + 27..at + 27 + length];
        if name == b"eye.L" || name == b"eye.R" {
            eye_joints.push(joint as u8);
        }
        at += 27 + length;
    }
    assert_eq!(eye_joints.len(), 2);
    raw[at..]
        .as_chunks::<12>()
        .0
        .iter()
        .enumerate()
        .filter_map(|(i, row)| {
            (0..4)
                .any(|j| {
                    eye_joints.contains(&row[j])
                        && u16::from_le_bytes([row[4 + j * 2], row[5 + j * 2]]) != 0
                })
                .then_some(i)
        })
        .collect()
}

fn compare_bend_mesh(neutral: &Mesh, old: &Mesh, new: &Mesh, scene: &Scene) {
    let bend = scene.objects[0].geometry.point_bend().unwrap();
    let eye_ids = eyes();
    assert_eq!(eye_ids.len(), 80);
    assert_eq!(old.indices, new.indices);
    assert_eq!(old.vertices.len(), 13380);
    let mut moved_inside = 0;
    let mut exact_outside = 0;
    let mut max = 0.0_f32;
    for (k, ((p, a), b)) in neutral
        .vertices
        .iter()
        .zip(&old.vertices)
        .zip(&new.vertices)
        .enumerate()
    {
        if p.position.distance_squared(bend.anchor_m) < bend.radius_m * bend.radius_m {
            assert!(!eye_ids.contains(&k));
            moved_inside += usize::from(bits(*a) != bits(*b));
            max = max.max(a.position.distance(b.position));
        } else {
            exact_outside += 1;
            assert_eq!(bits(*a), bits(*b), "outside vertex {k}");
        }
    }
    assert_eq!(exact_outside, 13084);
    assert!(moved_inside >= 290 && max > 0.001);
}

struct SavedPath(PathBuf);
impl SavedPath {
    fn new(initial: &Scene) -> Self {
        let n = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("rozz-bend-editor-{}-{n}.json", std::process::id()));
        fs::write(&path, serde_json::to_vec(&initial).unwrap()).unwrap();
        Self(path)
    }
}
impl Drop for SavedPath {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[test]
fn bend_angle_history_saves_only_the_angle_and_updates_actual_cpu_bind_and_wave() {
    let before = authored_scene();
    let path = SavedPath::new(&before);
    let disk_before = fs::read(&path.0).unwrap();
    let neutral = Scene::parse(include_str!("../examples/human.scene.json"))
        .unwrap()
        .generate()
        .unwrap()
        .meshes
        .remove(0);
    let mut editor = Editor::new(Document::new(before.clone(), Some(path.0.clone())).unwrap());
    let old_bind = editor.doc.world.clone();
    let mut old_wave = old_bind.clone();
    editor.doc.preview.pose(&mut old_wave, Clip::Wave, 0.79);
    start_angle(&mut editor, "-17");
    assert_eq!(editor.doc.scene, before);
    assert!(!editor.doc.dirty());
    assert_eq!(fs::read(&path.0).unwrap(), disk_before);
    let mut effects = Effects::default();
    assert!(editor.commit(&mut effects) && effects.world);
    assert!(editor.doc.can_undo() && editor.doc.dirty());

    let actual = &editor.doc.scene;
    let mut expected = serde_json::to_value(&before).unwrap();
    expected["objects"][0]["geometry"]["point_bend"]["angle_deg"] = serde_json::json!(-17.);
    assert_eq!(serde_json::to_value(actual).unwrap(), expected);
    let new_bind = editor.doc.world.clone();
    let mut new_wave = new_bind.clone();
    editor.doc.preview.pose(&mut new_wave, Clip::Wave, 0.79);
    // The first direct actor is the existing animated tail of this fixed finite preview.
    // Ground and the second authored actor occupy the unchanged static prefix.
    assert_eq!(new_bind.meshes.len(), 3);
    for (a, b) in [(&old_bind, &new_bind), (&old_wave, &new_wave)] {
        assert_eq!(&a.meshes[..2], &b.meshes[..2]);
        compare_bend_mesh(&neutral, &a.meshes[2], &b.meshes[2], &before);
    }

    let layout = editor.layout((1280, 760));
    editor.action(Action::Undo, false, &layout, &mut Effects::default());
    assert!(!editor.doc.can_undo() && editor.doc.can_redo());
    assert!(!editor.doc.dirty());
    assert_eq!(editor.doc.scene, before);
    assert_eq!(editor.doc.world.meshes, old_bind.meshes);
    editor.action(Action::Redo, false, &layout, &mut Effects::default());
    assert!(!editor.doc.can_redo() && editor.doc.dirty());
    assert_eq!(editor.doc.world.meshes, new_bind.meshes);

    editor.action(Action::Save, false, &layout, &mut Effects::default());
    assert!(!editor.doc.dirty());
    let reopened = Scene::parse(&fs::read_to_string(&path.0).unwrap()).unwrap();
    assert_eq!(serde_json::to_value(reopened).unwrap(), expected);
    assert_eq!(angle(&editor, 0), -17.);

    start_angle(&mut editor, "0");
    assert!(editor.commit(&mut Effects::default()));
    assert_eq!(angle(&editor, 0), 0.);
    assert_eq!(
        editor.doc.scene.objects[0]
            .geometry
            .point_bend()
            .unwrap()
            .id,
        "nose"
    );
    assert_eq!(editor.doc.world.meshes[2], neutral);
    fs::write(&path.0, b"external change").unwrap();
    editor.action(Action::Save, false, &layout, &mut Effects::default());
    assert!(editor.state.status.error && editor.doc.dirty());
    assert_eq!(fs::read(&path.0).unwrap(), b"external change");
}

#[test]
fn angled_draft_or_invalid_or_stale_owner_never_edits_the_document() {
    let before = authored_scene();
    let mut editor = Editor::new(Document::new(before.clone(), None).unwrap());
    let layout = editor.layout((1280, 760));
    let mut effects = Effects::default();
    start_angle(&mut editor, "-17");
    editor.action(Action::Select(2), false, &layout, &mut effects);
    assert!(!effects.world && editor.doc.scene == before);
    assert_eq!(editor.state.selected, 0);
    assert!(editor.state.number.is_some());
    // Simulate stale focus without the normal selection route: an input started
    // for the first actor may not edit another even with the same controller name.
    editor.state.selected = 2;
    effects = Effects::default();
    assert!(!editor.commit(&mut effects));
    assert!(!effects.world && editor.doc.scene == before);
    editor.state.selected = 0;
    for text in ["181", "-181", "1e999", "1e"] {
        start_angle(&mut editor, text);
        assert!(!editor.commit(&mut effects), "{text}");
        assert!(!effects.world && editor.doc.scene == before);
        editor.action(Action::Cancel, false, &layout, &mut effects);
    }
    assert!(!editor.doc.can_undo() && !editor.doc.dirty());
}

#[test]
fn bend_angle_paint_hit_and_focus_share_owner_and_full_row_visibility() {
    let mut editor = Editor::new(Document::new(authored_scene(), None).unwrap());
    let full = editor.layout((1280, 760));
    let short = editor.layout((1280, 470));
    let selected = editor.doc.scene.objects.first().unwrap();
    assert!(full.shows_property(Some(selected), Field::BendAngle));
    assert_eq!(
        full.tab_field(Some(selected), Some(Field::Metal), false),
        Some(Field::BendAngle)
    );
    assert_eq!(
        full.tab_field(Some(selected), Some(Field::X), true),
        Some(Field::BendAngle)
    );
    assert!(!short.shows_property(Some(selected), Field::BendAngle));
    assert_eq!(
        short.tab_field(Some(selected), Some(Field::Metal), false),
        Some(Field::X)
    );
    // At 470 pixels the candidate control intersects the footer: no invisible hit.
    assert_eq!(
        short.hit((150, 434), &editor.state, &editor.doc.scene.objects),
        None
    );

    editor.state.selected = 1;
    let ground = editor.doc.scene.objects.get(1);
    assert!(!full.shows_property(ground, Field::BendAngle));
    assert_eq!(
        full.tab_field(ground, Some(Field::Metal), false),
        Some(Field::X)
    );
    assert_eq!(
        full.hit((150, 502), &editor.state, &editor.doc.scene.objects),
        None
    );
    let clean = Scene::parse(include_str!("../examples/human.scene.json")).unwrap();
    assert!(!full.shows_property(clean.objects.first(), Field::BendAngle));
    assert!(!full.shows_property(None, Field::BendAngle));
    assert!(editor.doc.edit(1, Field::BendAngle, 1.).is_err());

    editor.state.selected = 0;
    start_angle(&mut editor, "-10");
    editor.ensure_selected(&short);
    assert!(editor.state.number.is_none());
    assert_eq!(angle(&editor, 0), -35.);
    assert!(!editor.doc.dirty() && !editor.doc.can_undo());

    // The positive step is a single edit; fine steps use a tenth of a degree.
    let increment = full
        .hit((242, 502), &editor.state, &editor.doc.scene.objects)
        .unwrap();
    assert_eq!(increment, Action::Step(Field::BendAngle, 1));
    let mut effects = Effects::default();
    editor.action(increment, true, &full, &mut effects);
    assert!(effects.world);
    assert_eq!(angle(&editor, 0).to_bits(), (-34.9f32).to_bits());
    editor.action(Action::Undo, false, &full, &mut Effects::default());
    assert_eq!(angle(&editor, 0), -35.);
    assert!(!editor.doc.can_undo());
}
