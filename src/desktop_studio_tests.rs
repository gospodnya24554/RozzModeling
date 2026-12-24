//! Exercise the same panel dispatcher, pointer samples, and document as the native window.
use super::{
    editor::{Editor, Effects},
    model::Document,
    studio::*,
    ui::{Action, Layout},
};
use crate::scene::{Camera, Scene};
use glam::Vec3;
use minifb::Key;

fn editor() -> Editor {
    let mut scene = Scene::demo();
    scene.camera = Camera {
        eye: Vec3::new(0., 3., 5.),
        target: Vec3::ZERO,
        fov_y_deg: 55.,
    };
    scene.objects.truncate(1);
    Editor::new(Document::new(scene, None).unwrap())
}
fn send(e: &mut Editor, l: &Layout, s: Sample, ev: &[TextEvent]) -> (bool, Effects) {
    let mut fx = Effects::default();
    let cam = e.doc.scene.camera;
    (dispatch(e, l, &cam, s, ev, false, &mut fx), fx)
}
fn open(e: &mut Editor, l: &Layout) {
    assert!(
        send(
            e,
            l,
            Sample {
                toggle: true,
                ..Default::default()
            },
            &[]
        )
        .0
    );
}
fn click(e: &mut Editor, l: &Layout, p: (usize, usize)) {
    send(
        e,
        l,
        Sample {
            press: Some(p),
            cursor: Some(p),
            left: true,
            ..Default::default()
        },
        &[],
    );
    send(
        e,
        l,
        Sample {
            cursor: Some(p),
            ..Default::default()
        },
        &[],
    );
}
fn enter(e: &mut Editor, l: &Layout, command: &str) -> Effects {
    let events: Vec<_> = command
        .chars()
        .map(TextEvent::Insert)
        .chain([TextEvent::Submit])
        .collect();
    send(e, l, Sample::default(), &events).1
}
#[test]
fn command_is_atomic_and_undoable_focused_keys_do_not_leak() {
    let mut e = editor();
    let l = e.layout((1280, 760));
    let initial = e.doc.scene.clone();
    open(&mut e, &l);
    assert!(e.state.bridge_editable());
    let id = initial.objects[0].id.clone();
    let bad=serde_json::json!({"version":1,"commands":[{"op":"modify_object","id":id,"position":[5,1,3]},{"op":"delete_object","id":"zzz_missing"}]}).to_string();
    let x = enter(&mut e, &l, &bad);
    assert!(!x.world && !x.exit && e.state.status.error && !e.state.bridge_editable());
    assert_eq!(e.doc.scene, initial);
    assert!(!e.doc.can_undo());
    send(&mut e, &l, Sample::default(), &[TextEvent::Clear]);
    let good=serde_json::json!({"version":1,"commands":[{"op":"modify_object","id":id,"position":[5,1,3]},{"op":"set_camera","camera":{"eye":[2,4,8],"target":[0,0,0],"fov_y_deg":49}}]}).to_string();
    let x = enter(&mut e, &l, &good);
    assert!(x.world && x.reset && !x.capture);
    assert_eq!(e.doc.scene.objects[0].position, Vec3::new(5., 1., 3.));
    assert_eq!(e.doc.scene.camera.eye, Vec3::new(2., 4., 8.));
    assert!(e.state.bridge_editable());
    // Backspace, text, recall, Escape are for the panel, not scene/viewport shortcuts.
    assert!(send(&mut e, &l, Sample::default(), &[TextEvent::Recall]).0);
    assert_eq!(e.state.studio.as_ref().unwrap().command, good);
    assert!(
        send(
            &mut e,
            &l,
            Sample {
                escape: true,
                ..Default::default()
            },
            &[]
        )
        .0
    );
    assert!(e.state.studio.is_none() && !e.state.close);
    let mut fx = Effects::default();
    e.action(Action::Undo, false, &l, &mut fx);
    assert_eq!(e.doc.scene, initial);
    assert!(fx.reset && !e.doc.can_undo());
    e.action(Action::Redo, false, &l, &mut fx);
    assert_eq!(e.doc.scene.objects[0].position.x, 5.);
}
#[test]
fn invalid_pointer_cannot_materialize_an_asset_and_drop_is_one_edit() {
    let mut e = editor();
    let l = e.layout((1280, 760));
    let before = e.doc.scene.clone();
    open(&mut e, &l);
    let panel = l.studio_panel().unwrap();
    click(&mut e, &l, panel.tab(Tab::Library).center());
    let a = panel.asset(Asset::Cone).center();
    let press = Sample {
        press: Some(a),
        cursor: Some(a),
        left: true,
        ..Default::default()
    };
    send(&mut e, &l, press, &[]);
    send(
        &mut e,
        &l,
        Sample {
            cursor: Some((25, 250)),
            ..Default::default()
        },
        &[],
    );
    assert_eq!(e.doc.scene, before);
    assert!(!e.doc.can_undo());
    send(&mut e, &l, press, &[]);
    send(
        &mut e,
        &l,
        Sample {
            cancel_drag: true,
            ..Default::default()
        },
        &[],
    );
    assert_eq!(e.doc.scene, before);
    let pixel = (
        l.viewport.x + l.viewport.w * 3 / 4,
        l.viewport.y + l.viewport.h * 2 / 3,
    );
    send(&mut e, &l, press, &[]);
    let fx = send(
        &mut e,
        &l,
        Sample {
            cursor: Some(pixel),
            ..Default::default()
        },
        &[],
    )
    .1;
    assert!(fx.world);
    assert_eq!(e.doc.scene.objects.len(), before.objects.len() + 1);
    let new = e.doc.scene.objects.last().unwrap();
    assert!(matches!(new.geometry, crate::scene::Geometry::Cone { .. }));
    assert!(new.position.x > 0.5 && new.position.y == 0.75);
    let after = e.doc.scene.clone();
    assert!(e.doc.undo().unwrap());
    assert_eq!(e.doc.scene, before);
    assert!(e.doc.redo().unwrap());
    assert_eq!(e.doc.scene, after);
}
#[test]
fn material_drag_previews_but_commits_at_release_once() {
    let mut e = editor();
    let l = e.layout((1280, 760));
    let before = e.doc.scene.clone();
    open(&mut e, &l);
    let panel = l.studio_panel().unwrap();
    click(&mut e, &l, panel.tab(Tab::Material).center());
    let slider = panel.slider(4);
    let lo = (slider.x, slider.y + 5);
    let hi = (slider.x + slider.w - 1, slider.y + 5);
    send(
        &mut e,
        &l,
        Sample {
            press: Some(lo),
            cursor: Some(lo),
            left: true,
            ..Default::default()
        },
        &[],
    );
    send(
        &mut e,
        &l,
        Sample {
            cursor: Some(hi),
            left: true,
            ..Default::default()
        },
        &[],
    );
    assert_eq!(e.doc.scene, before);
    let fx = send(
        &mut e,
        &l,
        Sample {
            cursor: Some(hi),
            ..Default::default()
        },
        &[],
    )
    .1;
    assert!(fx.world);
    assert_eq!(e.doc.scene.objects[0].material.metallic, 1.);
    assert!(e.doc.undo().unwrap());
    assert_eq!(e.doc.scene, before);
    assert!(!e.doc.can_undo());
}
#[test]
fn bound_or_focus_loss_cannot_submit_a_truncated_command() {
    let mut e = editor();
    let l = e.layout((1280, 760));
    open(&mut e, &l);
    let before = e.doc.scene.clone();
    let mut keyboard = super::Keyboard::default();
    use minifb::InputCallback;
    keyboard.track_studio(true);
    for ch in ['{', 'a', 'Ж'] {
        keyboard.add_char(ch as u32);
    }
    keyboard.set_key_state(Key::Backspace, true);
    keyboard.set_key_state(Key::Backspace, false);
    send(
        &mut e,
        &l,
        Sample::default(),
        &keyboard.0.studio.borrow_mut().take().0,
    );
    assert_eq!(e.state.studio.as_ref().unwrap().command, "{a");
    let (_, fx) = send(
        &mut e,
        &l,
        Sample::default(),
        &vec![TextEvent::Insert('q'); MAX_COMMAND + 1],
    );
    assert!(fx.chrome && e.state.status.error);
    assert_eq!(e.doc.scene, before);
    let mut fx = Effects::default();
    let cam = before.camera;
    dispatch(
        &mut e,
        &l,
        &cam,
        Sample::default(),
        &[TextEvent::Submit],
        true,
        &mut fx,
    );
    assert!(!fx.world && e.state.status.error);
    assert!(!e.doc.can_undo());
}

#[test]
fn sculpt_click_drag_and_lod_use_the_real_document_and_one_undo_per_edit() {
    let source = Scene::parse(include_str!("../examples/r148-sculpt.scene.json")).unwrap();
    let mut e = Editor::new(Document::new(source.clone(), None).unwrap());
    let l = e.layout((1280, 760));
    let panel = l.studio_panel().unwrap();
    let center = panel.sculpt_pad().center();
    open(&mut e, &l);
    click(&mut e, &l, panel.tab(Tab::Sculpt).center());
    let mut count = 0;
    for brush in 0..3 {
        click(&mut e, &l, panel.sculpt_brush(brush).center());
        let before = e.doc.scene.clone();
        let press = Sample {
            press: Some(center),
            cursor: Some(center),
            left: true,
            ..Default::default()
        };
        send(&mut e, &l, press, &[]);
        assert_eq!(e.doc.scene, before);
        let release = if brush == 2 {
            (center.0 + 4, center.1)
        } else {
            center
        };
        if brush == 2 {
            send(
                &mut e,
                &l,
                Sample {
                    cursor: Some(release),
                    left: true,
                    ..Default::default()
                },
                &[],
            );
            assert_eq!(e.doc.scene, before);
        }
        let fx = send(
            &mut e,
            &l,
            Sample {
                cursor: Some(release),
                ..Default::default()
            },
            &[],
        )
        .1;
        assert!(fx.world, "{}", e.state.status.text);
        let after = e.doc.scene.clone();
        assert_ne!(after, before);
        assert!(e.doc.undo().unwrap());
        assert_eq!(e.doc.scene, before);
        assert!(e.doc.redo().unwrap());
        assert_eq!(e.doc.scene, after);
        count += 1;
    }
    let before = e.doc.scene.clone();
    click(&mut e, &l, panel.sculpt_action(2).center());
    assert_ne!(e.doc.scene, before);
    assert!(e.doc.undo().unwrap());
    assert_eq!(e.doc.scene, before);
    let unchanged = e.doc.scene.clone();
    // Cancel/leave the pad: no phantom stroke, revision, or Undo entry.
    send(
        &mut e,
        &l,
        Sample {
            press: Some(center),
            cursor: Some(center),
            left: true,
            ..Default::default()
        },
        &[],
    );
    send(
        &mut e,
        &l,
        Sample {
            cancel_drag: true,
            ..Default::default()
        },
        &[],
    );
    assert_eq!(e.doc.scene, unchanged);
    for _ in 0..count {
        assert!(e.doc.undo().unwrap());
    }
    assert_eq!(e.doc.scene, source);
    assert!(!e.doc.can_undo());
}

#[test]
fn sculpt_controls_do_not_hit_old_tabs_or_status_at_minimum_panel_width() {
    for size in [(310, 470), (1280, 760)] {
        let l = Layout::new(size, 1);
        let p = l.studio_panel().unwrap();
        let scoped = [
            p.tab(Tab::Sculpt),
            p.sculpt_brush(0),
            p.sculpt_brush(1),
            p.sculpt_brush(2),
            p.sculpt_pad(),
            p.sculpt_action(0),
            p.sculpt_action(1),
            p.sculpt_action(2),
            p.sculpt_action(3),
        ];
        for (i, r) in scoped.iter().enumerate() {
            assert!(p.body.has((r.x, r.y)) && p.body.has((r.x + r.w - 1, r.y + r.h - 1)));
            let separate = |q: super::ui::Rect| {
                r.x + r.w <= q.x || q.x + q.w <= r.x || r.y + r.h <= q.y || q.y + q.h <= r.y
            };
            for t in [Tab::Agent, Tab::Material, Tab::Library] {
                assert!(separate(p.tab(t)));
            }
            assert!(separate(p.close()));
            for &q in &scoped[i + 1..] {
                assert!(separate(q));
            }
        }
        if size.0 == 1280 {
            assert!(p.tab(Tab::Material).has((475, 150)));
            assert!(p.tab(Tab::Library).has((620, 150)));
        }
    }
    assert!(Layout::new((309, 470), 1).studio_panel().is_none());
}

#[test]
fn motion_panel_hit_keys_replace_retime_delete_undo_save_reopen_and_render() {
    use super::{ui::MotionAction as M, MediaControls};
    use crate::{render::Renderer, rig::Clip};
    use rozz_motion::{Kind, Limb};
    let temp = std::env::temp_dir().join(format!(
        "rozz-motion-editor-{}-{}.json",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let initial = include_str!("../examples/human.scene.json");
    std::fs::write(&temp, initial).unwrap();
    let mut e =
        Editor::new(Document::new(Scene::parse(initial).unwrap(), Some(temp.clone())).unwrap());
    let l = e.layout((1280, 760));
    let panel = l.studio_panel().unwrap();
    open(&mut e, &l);
    let mut media = MediaControls::default();
    let mut press = |e: &mut Editor, pt| {
        let (_, fx) = send(
            e,
            &l,
            Sample {
                press: Some(pt),
                cursor: Some(pt),
                left: true,
                ..Default::default()
            },
            &[],
        );
        if let Some((clip, tick)) = fx.motion_cursor {
            media.sync_target(&e.doc);
            media.seek_authored(clip, tick);
            media.pose(e).unwrap();
        }
        let _ = send(
            e,
            &l,
            Sample {
                cursor: Some(pt),
                ..Default::default()
            },
            &[],
        );
        fx
    };
    let choose = |wanted: &dyn Fn(M) -> bool| {
        let r = panel.body;
        for y in r.y..r.y + r.h {
            for x in r.x..r.x + r.w {
                if panel.motion_hit((x, y)).is_some_and(wanted) {
                    return (x, y);
                }
            }
        }
        panic!("no matching motion panel control");
    };
    let mut renderer = Renderer::new();
    let mut frame = |e: &Editor| {
        renderer
            .render(&e.doc.world, &e.doc.scene.camera, 144, 122)
            .unwrap()
            .to_vec()
    };
    let fx = press(&mut e, panel.tab(Tab::Motion).center());
    assert_eq!(fx.motion_cursor, Some((Clip::Walk, 0)));
    let before = frame(&e);
    press(&mut e, choose(&|a| matches!(a,M::Axis(1,v) if v>0.4)));
    assert!(
        !e.doc.can_undo(),
        "moving a draft slider must not author a key"
    );
    assert!(press(&mut e, choose(&|a| a == M::Key)).world);
    let keyed = frame(&e);
    assert!(before.iter().zip(&keyed).filter(|(p, q)| p != q).count() > 20);
    press(
        &mut e,
        choose(&|a| matches!(a,M::Time(t) if (350..420).contains(&t))),
    );
    let tick = e.state.studio.as_ref().unwrap().motion.tick;
    press(&mut e, choose(&|a| matches!(a,M::Axis(0,v) if v>0.65)));
    press(&mut e, choose(&|a| a == M::Key));
    let after = e.doc.scene.clone();
    press(
        &mut e,
        choose(&|a| matches!(a,M::Axis(0,v) if (0.25..0.38).contains(&v))),
    );
    press(&mut e, choose(&|a| a == M::Key));
    let replaced = e.doc.scene.clone();
    assert_ne!(after, replaced);
    assert_eq!(
        replaced.objects[0].geometry.motion_layer().unwrap().tracks[0]
            .keys
            .len(),
        2
    );
    press(&mut e, choose(&|a| a == M::Previous));
    assert_eq!(e.state.studio.as_ref().unwrap().motion.tick, 0);
    press(&mut e, choose(&|a| a == M::Next));
    assert_eq!(e.state.studio.as_ref().unwrap().motion.tick, tick);
    press(
        &mut e,
        choose(&|a| matches!(a,M::Time(t) if (600..710).contains(&t))),
    );
    let retimed = e.state.studio.as_ref().unwrap().motion.tick;
    assert!(press(&mut e, choose(&|a| a == M::Move)).world);
    let moved = e.doc.scene.clone();
    assert_eq!(
        moved.objects[0].geometry.motion_layer().unwrap().tracks[0].keys[1].tick,
        retimed
    );
    assert!(press(&mut e, choose(&|a| a == M::Delete)).world);
    assert!(e.doc.undo().unwrap());
    assert_eq!(e.doc.scene, moved);
    assert!(e.doc.undo().unwrap());
    assert_eq!(e.doc.scene, replaced);
    assert!(e.doc.undo().unwrap());
    assert_eq!(e.doc.scene, after);
    assert!(e.doc.redo().unwrap());
    assert!(e.doc.redo().unwrap());
    assert_eq!(e.doc.scene, moved);
    for kind in Kind::ALL {
        assert!(press(&mut e, choose(&|a| a == M::Toggle(kind))).world);
    }
    let visual = frame(&e);
    let saved = e.doc.save().unwrap();
    assert_eq!(saved, temp);
    let reopen = Scene::parse(&std::fs::read_to_string(&saved).unwrap()).unwrap();
    assert_eq!(e.doc.scene, reopen);
    let l0 = reopen.objects[0].geometry.motion_layer().unwrap();
    assert_eq!(l0.tracks[0].limb, Limb::ArmL);
    assert_eq!(l0.followers, Kind::ALL);
    let mut loaded = Editor::new(Document::new(reopen, Some(saved.clone())).unwrap());
    media.pose(&mut loaded).unwrap();
    assert_eq!(visual, frame(&loaded));
    std::fs::remove_file(saved).unwrap();
}
