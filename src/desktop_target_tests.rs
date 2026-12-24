//! Native editor inputs and actual CPU preview, without opening a display.
use super::super::{ui::PreviewAction, Keys, MediaControls, MediaInput};
use super::*;
use crate::{
    creature::{self, Motion},
    render::Renderer,
    rig::{Animator, Clip},
    scene::{Geometry, Mesh, Scene},
};
use glam::{Vec2, Vec3};
use serde_json::json;
use std::time::{Duration, Instant};

fn creature_timeline_scene() -> Scene {
    Scene::parse(
        &json!({
            "version":1,
            "camera":{"eye":[2.45,1.42,3.8],"target":[0,0.56,-0.1],"fov_y_deg":42},
            "light":{"direction":[-0.55,0.9,0.42],"color":[1.,0.93,0.84],"intensity":3.3},
            "objects":[
                {"id":"ground","position":[0.,-0.08,0.],"geometry":{"kind":"box","size":[12.,0.16,12.]},
                 "material":{"base_color":[0.24,0.26,0.30],"roughness":0.81,"metallic":0.}},
                {"id":"runner","position":[-0.45,0.,0.],"geometry":{
                    "kind":"creature","family":"dune_runner","seed":48291,"length":2.4,
                    "build":0.,"limb_span":1.,"tail_ratio":1.},
                 "material":{"base_color":[0.29,0.43,0.36],"roughness":0.69,"metallic":0.04}},
                {"id":"stalker","position":[1.25,0.,-0.24],"geometry":{
                    "kind":"creature","family":"ridge_stalker","seed":81537,"length":2.4,
                    "build":0.,"limb_span":1.,"tail_ratio":1.},
                 "material":{"base_color":[0.38,0.29,0.43],"roughness":0.69,"metallic":0.04}},
            ]
        }).to_string(),
    ).unwrap()
}

#[test]
fn selecting_a_direct_creature_opens_the_existing_timeline_without_an_authored_edit() {
    let scene = creature_timeline_scene();
    let mut editor = Editor::new(Document::new(scene.clone(), None).unwrap());
    let before = editor.layout((1280, 760));
    assert!(!editor.doc.preview.has_character());
    let mut effects = Effects::default();
    editor.action(Action::Select(1), false, &before, &mut effects);
    assert_eq!(editor.doc.preview.active_actor(), Some("runner"));
    assert!(editor.doc.preview.has_character());
    assert!(effects.pose_target && !effects.world);
    assert_eq!(
        before.viewport.h - editor.layout((1280, 760)).viewport.h,
        45
    );
    assert_eq!(editor.doc.scene, scene);
    assert!(!editor.doc.dirty() && !editor.doc.can_undo() && !editor.doc.can_redo());
}

fn press_timeline(
    editor: &mut Editor,
    media: &mut MediaControls,
    now: Instant,
    want: impl Fn(PreviewAction) -> bool,
) -> PreviewAction {
    let layout = editor.layout((1280, 760));
    let y = layout.viewport.y + layout.viewport.h + 14;
    let (x, action) = (layout.viewport.x..layout.viewport.x + layout.viewport.w)
        .find_map(|x| {
            layout
                .preview_hit((x, y))
                .filter(|&action| want(action))
                .map(|a| (x, a))
        })
        .expect("timeline control absent from actual viewport layout");
    let point = Vec2::new(x as f32, y as f32);
    let (consumed, pose) = media.apply(
        editor,
        &layout,
        MediaInput {
            press: Some(point),
            cursor: point,
            left: true,
            keys: Keys::default(),
            now,
            enabled: true,
        },
        &mut Effects::default(),
    );
    assert!(consumed);
    if pose {
        media.pose(editor).unwrap();
    }
    // Release the button through the same screen/media path.
    media.apply(
        editor,
        &layout,
        MediaInput {
            press: None,
            cursor: point,
            left: false,
            keys: Keys::default(),
            now,
            enabled: true,
        },
        &mut Effects::default(),
    );
    action
}

fn select_timeline_row(editor: &mut Editor, row: usize) -> Effects {
    let layout = editor.layout((1280, 760));
    let mut effects = Effects::default();
    editor.action(Action::Select(row), false, &layout, &mut effects);
    effects
}

#[test]
fn two_native_clocks_render_actual_skin_and_save_bind_only_without_walk_teleport() {
    let scene = creature_timeline_scene();
    let mut serial = serde_json::to_vec(&scene).unwrap();
    serial.push(b'\n');
    let path = std::env::temp_dir().join(format!(
        "rozz-creature-timeline-{}-{}.json",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    struct Remove(std::path::PathBuf);
    impl Drop for Remove {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let _remove = Remove(path.clone());
    std::fs::write(&path, &serial).unwrap();
    let mut editor = Editor::new(Document::new(scene.clone(), Some(path.clone())).unwrap());
    let bind = editor.doc.world.clone();
    let rev = editor.doc.view_revision();
    let mut media = MediaControls::default();
    let start = Instant::now();

    assert!(select_timeline_row(&mut editor, 1).pose_target);
    assert!(media.sync_target(&editor.doc));
    assert_eq!((media.clip(), media.duration()), (Clip::Idle, 2.5));
    press_timeline(&mut editor, &mut media, start, |a| a == PreviewAction::Play);
    assert!(media.advance(start + Duration::from_secs(3), true));
    assert_eq!(media.timeline().seconds, 0.5);
    media.pose(&mut editor).unwrap();
    let expected_idle = creature::pose(&scene.objects[1], Motion::Idle, 0.5).unwrap();
    assert!(same_mesh(&editor.doc.world.meshes[1], &expected_idle));
    assert!(!same_mesh(&editor.doc.world.meshes[1], &bind.meshes[1]));
    assert!(same_mesh(&editor.doc.world.meshes[2], &bind.meshes[2]));

    press_timeline(&mut editor, &mut media, start, |a| a == PreviewAction::Clip);
    assert_eq!((media.clip(), media.duration()), (Clip::Walk, 1.24));
    assert!(!media.timeline().playing);
    press_timeline(&mut editor, &mut media, start, |a| a == PreviewAction::Play);
    assert!(media.advance(start + Duration::from_secs(10), true));
    media.pose(&mut editor).unwrap();
    let end = media.timeline().seconds;
    assert_eq!(end.to_bits(), 1.24_f32.to_bits());
    assert!(!media.timeline().playing);
    assert!(!media.advance(start + Duration::from_secs(20), true));
    let expected_end = creature::pose(&scene.objects[1], Motion::Walk, 1.24).unwrap();
    assert!(same_mesh(&editor.doc.world.meshes[1], &expected_end));
    assert!(!same_mesh(
        &expected_end,
        &creature::pose(&scene.objects[1], Motion::Walk, 0.).unwrap()
    ));

    let mut renderer = Renderer::new();
    renderer.enable_replay_phases();
    let camera = scene.camera;
    let pixels = renderer
        .render(&editor.doc.world, &camera, 237, 151)
        .unwrap()
        .to_vec();
    let depth = renderer
        .replay_frame()
        .1
        .iter()
        .map(|v| v.to_bits())
        .collect::<Vec<_>>();
    let mut control = scene.generate().unwrap();
    control.meshes[1] = expected_end;
    assert_eq!(
        renderer.render(&control, &camera, 237, 151).unwrap(),
        pixels
    );
    assert_eq!(
        renderer
            .replay_frame()
            .1
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        depth
    );

    press_timeline(&mut editor, &mut media, start, |a| a == PreviewAction::Play);
    assert!(!media.timeline().playing && media.timeline().seconds == end);
    let PreviewAction::Seek(fraction) = press_timeline(
        &mut editor,
        &mut media,
        start,
        |a| matches!(a, PreviewAction::Seek(x) if (0.50..0.51).contains(&x)),
    ) else {
        panic!("track not found")
    };
    let t = fraction * 1.24;
    assert_eq!(media.timeline().seconds, t);
    assert!(!media.timeline().playing);
    assert!(same_mesh(
        &editor.doc.world.meshes[1],
        &creature::pose(&scene.objects[1], Motion::Walk, t).unwrap()
    ));
    assert_eq!(editor.doc.save().unwrap(), path);
    assert_eq!(std::fs::read(&path).unwrap(), serial);
    let reopened = Document::new(
        Scene::parse(std::str::from_utf8(&serial).unwrap()).unwrap(),
        Some(path),
    )
    .unwrap();
    assert!(same_mesh(&reopened.world.meshes[1], &bind.meshes[1]));

    assert!(!select_timeline_row(&mut editor, 0).pose_target);
    assert!(!media.sync_target(&editor.doc));
    assert_eq!(editor.doc.preview.active_actor(), Some("runner"));
    assert_eq!(media.timeline().seconds, t);
    assert!(select_timeline_row(&mut editor, 2).pose_target);
    assert!(media.sync_target(&editor.doc));
    assert_eq!(editor.doc.preview.active_actor(), Some("stalker"));
    assert_eq!(
        (media.clip(), media.duration(), media.timeline().seconds),
        (Clip::Idle, 3.0, 0.)
    );
    assert!(!media.timeline().playing);
    assert!(same_mesh(&editor.doc.world.meshes[1], &bind.meshes[1]));
    assert_eq!(editor.doc.view_revision(), rev);
    assert_eq!(editor.doc.scene, scene);
    assert!(!editor.doc.dirty() && !editor.doc.can_undo() && !editor.doc.can_redo());
}

#[test]
fn switching_from_creature_back_to_a_human_preserves_the_human_clock_and_anchor_scope() {
    let mut scene = scene_with_two_actors();
    scene
        .objects
        .push(creature_timeline_scene().objects.remove(1));
    let mut editor = Editor::new(Document::new(scene.clone(), None).unwrap());
    let t = Instant::now();
    let mut media = MediaControls::default();
    media.playback.select_next(3, Clip::ALL.len());
    media
        .playback
        .seek(0.79 / Clip::Wave.duration(), Clip::Wave.duration());
    media.playback.toggle(t);
    media.pose(&mut editor).unwrap();
    let human_pose = media.timeline();
    let faded = select_timeline_row(&mut editor, 4);
    assert!(faded.pose_target && !faded.world);
    assert!(media.sync_target(&editor.doc));
    assert!(editor
        .doc
        .preview
        .active_actor_mesh("runner", &editor.doc.world)
        .is_none());
    assert_eq!(media.clip(), Clip::Idle);
    let before = editor.doc.world.meshes.clone();
    assert_eq!(
        editor
            .doc
            .preview
            .pose_timeline(&mut editor.doc.world, Clip::Idle, 9.0)
            .unwrap_err()
            .code,
        "creature_time"
    );
    assert_eq!(editor.doc.world.meshes, before);
    assert!(select_timeline_row(&mut editor, 3).pose_target);
    assert!(media.sync_target(&editor.doc));
    assert_eq!(media.clip(), Clip::Wave);
    assert_eq!(media.timeline().seconds, human_pose.seconds);
    assert!(media.timeline().playing);
    let later = t + Duration::from_secs(10);
    assert!(!media.advance(later, true)); // no catch-up during creature focus
    assert!(media.advance(later + Duration::from_millis(125), true));
    media.pose(&mut editor).unwrap();
    let slot = editor
        .doc
        .preview
        .active_actor_mesh("second_character", &editor.doc.world)
        .unwrap();
    let expected = Animator::new(&scene.objects[3])
        .unwrap()
        .mesh_at(Clip::Wave, media.timeline().seconds);
    assert!(same_mesh(&editor.doc.world.meshes[slot], &expected));
    assert_eq!(editor.doc.scene, scene);
    assert!(!editor.doc.dirty() && !editor.doc.can_undo());
}

fn scene_with_two_actors() -> Scene {
    let mut scene = Scene::parse(include_str!("../examples/human.scene.json")).unwrap();
    let mut second = scene.objects[0].clone();
    second.id = "second_character".to_owned();
    second.position = Vec3::new(2.1, 0.12, -0.4);
    let Geometry::Human {
        height,
        build,
        shoulder_width,
        age,
        ..
    } = &mut second.geometry
    else {
        panic!("expected direct canonical actor");
    };
    (*height, *build, *shoulder_width, *age) = (2.05, 0.80, -0.55, 64.);
    scene.objects.push(second);
    // Emit a multi-mesh prefix so a document object index cannot locate this actor.
    let mut island = Scene::demo().objects.remove(0);
    let Geometry::Island {
        resolution, palms, ..
    } = &mut island.geometry
    else {
        panic!("expected multi-mesh island");
    };
    *resolution = 24;
    *palms = 1;
    island.position.x = -13.;
    scene.objects.insert(0, island);
    scene
        .apply_json(
            &json!({"version":1,"commands":[{
                "op":"set_point_bend","id":"second_character","controller":{
                    "id":"cheek_fixture","space":"object_local_m",
                    "anchor_m":[0.0592279024,1.85342729,0.0343302302],
                    "axis":[1,0,0],"radius_m":0.025625,"angle_deg":-23.0,
                    "falloff":"quartic_sphere"
                }
            }]})
            .to_string(),
        )
        .unwrap();
    scene
}

fn same_mesh(a: &Mesh, b: &Mesh) -> bool {
    a == b
        && a.vertices.iter().zip(&b.vertices).all(|(v, w)| {
            v.position.to_array().map(f32::to_bits) == w.position.to_array().map(f32::to_bits)
                && v.normal.to_array().map(f32::to_bits) == w.normal.to_array().map(f32::to_bits)
        })
}

#[test]
fn selecting_second_direct_human_routes_the_paused_pose_to_that_morphed_actor() {
    let base = scene_with_two_actors();
    let a = Animator::new(&base.objects[1]).unwrap();
    let b = Animator::new(&base.objects[3]).unwrap();
    let mut editor = Editor::new(Document::new(base.clone(), None).unwrap());
    let layout = editor.layout((1280, 760));
    let a_slot = editor.doc.world.meshes.len() - 1;
    let b_slot = a_slot - 1;
    assert_ne!(
        b_slot, 3,
        "this fixture must distinguish mesh slots and object indices"
    );
    let a_bind = editor.doc.world.meshes[a_slot].clone();
    let b_bind = editor.doc.world.meshes[b_slot].clone();
    assert!(same_mesh(&a_bind, &a.bind_mesh()));
    let static_prefix = editor.doc.world.meshes[..b_slot].to_vec();
    let t = 0.79;
    editor
        .doc
        .preview
        .pose(&mut editor.doc.world, Clip::Wave, t);
    assert!(same_mesh(
        &editor.doc.world.meshes[a_slot],
        &a.mesh_at(Clip::Wave, t)
    ));
    assert!(same_mesh(&editor.doc.world.meshes[b_slot], &b_bind));

    let click = layout.hit((30, 239), &editor.state, &editor.doc.scene.objects);
    assert_eq!(click, Some(Action::Select(3)));
    let mut effects = Effects::default();
    editor.action(click.unwrap(), false, &layout, &mut effects);
    assert_eq!(editor.state.selected, 3);
    assert!(effects.pose_target && !effects.world);
    assert_eq!(editor.doc.preview.active_actor(), Some("second_character"));
    editor
        .doc
        .preview
        .pose(&mut editor.doc.world, Clip::Wave, t);
    assert!(
        same_mesh(&editor.doc.world.meshes[b_slot], &b.mesh_at(Clip::Wave, t)),
        "selecting the second Human did not drive its Wave pose"
    );
    assert!(same_mesh(&editor.doc.world.meshes[a_slot], &a_bind));
    assert_eq!(editor.doc.scene, base);
    assert!(!editor.doc.dirty() && !editor.doc.can_undo() && !editor.doc.can_redo());
    assert!(static_prefix
        .iter()
        .zip(&editor.doc.world.meshes[..b_slot])
        .all(|(a, b)| same_mesh(a, b)));

    editor.action(Action::Select(1), false, &layout, &mut Effects::default());
    editor
        .doc
        .preview
        .pose(&mut editor.doc.world, Clip::Wave, t);
    assert!(same_mesh(&editor.doc.world.meshes[b_slot], &b_bind));
    assert!(same_mesh(
        &editor.doc.world.meshes[a_slot],
        &a.mesh_at(Clip::Wave, t)
    ));
}

#[test]
fn retarget_keeps_the_playhead_and_actor_independent_of_edit_history() {
    let base = scene_with_two_actors();
    let mut editor = Editor::new(Document::new(base.clone(), None).unwrap());
    let layout = editor.layout((1280, 760));
    let mut media = MediaControls::default();
    let tick = Instant::now();
    media.playback.select_next(3, Clip::ALL.len());
    assert_eq!(media.clip(), Clip::Wave);
    let duration = media.clip().duration();
    media.playback.seek(0.79 / duration, duration);
    media.playback.toggle(tick);
    assert!(media
        .playback
        .advance(tick + Duration::from_millis(100), duration, true));

    editor.action(Action::Select(1), false, &layout, &mut Effects::default());
    editor.action(
        Action::Step(Field::X, 1),
        false,
        &layout,
        &mut Effects::default(),
    );
    assert!(editor.doc.dirty());
    editor.action(Action::Undo, false, &layout, &mut Effects::default());
    assert_eq!(editor.doc.scene, base);
    assert!(editor.doc.can_redo() && !editor.doc.can_undo());
    let before_switch = media.timeline();

    let mut effects = Effects::default();
    editor.action(Action::Select(3), false, &layout, &mut effects);
    assert!(effects.pose_target && !effects.world);
    assert_eq!(editor.doc.preview.active_actor(), Some("second_character"));
    assert_eq!(editor.doc.scene, base);
    assert!(editor.doc.can_redo() && !editor.doc.dirty());
    let switched = media.timeline();
    assert_eq!(
        (
            switched.name,
            switched.playing,
            switched.seconds,
            switched.duration
        ),
        (
            before_switch.name,
            before_switch.playing,
            before_switch.seconds,
            before_switch.duration
        )
    );
    assert!(media
        .playback
        .advance(tick + Duration::from_millis(200), duration, true));
    assert!((media.timeline().seconds - (switched.seconds + 0.1)).abs() < 1e-6);

    let mut effects = Effects::default();
    editor.action(Action::Select(2), false, &layout, &mut effects); // ground
    assert!(!effects.pose_target && !effects.world);
    assert_eq!(editor.doc.preview.active_actor(), Some("second_character"));
    editor.action(Action::Redo, false, &layout, &mut Effects::default());
    assert_eq!(editor.doc.scene.objects[1].position.x, 0.25);
    assert_eq!(editor.doc.preview.active_actor(), Some("second_character"));
    editor.action(Action::Undo, false, &layout, &mut Effects::default());
    assert_eq!(editor.doc.scene, base);
    assert_eq!(editor.doc.preview.active_actor(), Some("second_character"));

    let t = media.timeline().seconds;
    editor
        .doc
        .preview
        .pose(&mut editor.doc.world, media.clip(), t);
    let p = Animator::new(&base.objects[3])
        .unwrap()
        .mesh_at(Clip::Wave, t);
    let posed_slot = editor.doc.world.meshes.len() - 2;
    assert!(same_mesh(&editor.doc.world.meshes[posed_slot], &p));
    let mut clean = base.objects[3].clone();
    if let Geometry::Human { point_bend, .. } = &mut clean.geometry {
        *point_bend = None;
    }
    let no_bend = Animator::new(&clean).unwrap().mesh_at(Clip::Wave, t);
    assert!(
        !same_mesh(&no_bend, &p),
        "the tagged actor really carries the authored cheek bend"
    );
    assert!(base.objects[1].geometry.point_bend().is_none());

    editor.action(Action::Select(3), false, &layout, &mut Effects::default());
    editor.action(Action::Delete, false, &layout, &mut Effects::default());
    assert_eq!(editor.doc.preview.active_actor(), Some("adult_manikin"));
    editor.action(Action::Undo, false, &layout, &mut Effects::default());
    assert_eq!(editor.doc.scene, base);
    assert_eq!(editor.doc.preview.active_actor(), Some("adult_manikin"));

    editor.action(Action::Select(3), false, &layout, &mut Effects::default());
    editor.action(Action::Delete, false, &layout, &mut Effects::default());
    editor.action(Action::Select(1), false, &layout, &mut Effects::default());
    editor.action(Action::Delete, false, &layout, &mut Effects::default());
    assert!(editor.doc.preview.active_actor().is_none());
    assert!(!editor.doc.preview.has_character());
}

#[test]
fn retarget_refuses_stale_id_and_mismatched_destination_without_touching_pose() {
    let mut scene = scene_with_two_actors();
    let mut editor = Editor::new(Document::new(scene.clone(), None).unwrap());
    editor
        .doc
        .preview
        .pose(&mut editor.doc.world, Clip::Wave, 0.79);
    let second_slot = editor.doc.world.meshes.len() - 2;
    let stock = editor.doc.world.meshes[second_slot].clone();
    editor.doc.world.meshes[second_slot].indices.swap(0, 1);
    let bad = editor.doc.world.meshes.clone();
    let e = editor
        .doc
        .preview
        .select_actor(&scene, &mut editor.doc.world, "second_character")
        .unwrap_err();
    assert_eq!(e.code, "invalid_preview_mesh");
    assert_eq!(editor.doc.preview.active_actor(), Some("adult_manikin"));
    assert!(editor
        .doc
        .world
        .meshes
        .iter()
        .zip(&bad)
        .all(|(a, b)| same_mesh(a, b)));
    editor.doc.world.meshes[second_slot] = stock;

    scene.objects[3].id = "replacement_id".to_owned();
    let before = editor.doc.world.meshes.clone();
    let e = editor
        .doc
        .preview
        .select_actor(&scene, &mut editor.doc.world, "replacement_id")
        .unwrap_err();
    assert_eq!(e.code, "invalid_preview_mesh");
    let e = editor
        .doc
        .preview
        .select_actor(&scene, &mut editor.doc.world, "second_character")
        .unwrap_err();
    assert_eq!(e.code, "not_human");
    assert_eq!(editor.doc.preview.active_actor(), Some("adult_manikin"));
    assert!(editor
        .doc
        .world
        .meshes
        .iter()
        .zip(&before)
        .all(|(a, b)| same_mesh(a, b)));
    assert!(!editor.doc.dirty() && !editor.doc.can_undo());
}
