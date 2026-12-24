//! Native inspector routing and actual CPU raster, without a display server.
use super::super::{
    anchor::{AnchorPicker, PickInput, PresentedViewport, RasterStamp},
    ui::{AnchorOverlay, Rect},
};
use super::*;
use crate::{
    render::Renderer,
    rig::{Animator, Clip},
    scene::{Camera, PointBend, Scene},
};
use glam::{DVec3, Vec3};

fn authored_nose_editor() -> Editor {
    let mut scene = Scene::parse(include_str!("../examples/human.scene.json")).unwrap();
    scene
        .apply_json(include_str!("../examples/human-nose.commands.json"))
        .unwrap();
    Editor::new(Document::new(scene, None).unwrap())
}

#[test]
fn existing_bend_has_an_explicit_viewport_anchor_arm_hit() {
    let editor = authored_nose_editor();
    let layout = editor.layout((1280, 760));
    // The arm control is below the documented Bend (deg) inspector number.
    assert_eq!(
        layout.hit((30, 501), &editor.state, &editor.doc.scene.objects),
        Some(Action::PickBendAnchor),
        "missing explicit viewport bend-anchor arm hit"
    );
    assert!(!editor.doc.dirty() && !editor.doc.can_undo());
}

const RASTER: (u32, u32) = (641, 479);
const FACE: [usize; 3] = [291, 201, 200];

fn portrait() -> Editor {
    let mut scene = authored_nose_editor().doc.scene;
    let h = &mut scene.objects[0];
    h.position = Vec3::new(2.1, 0.12, -0.4);
    let Geometry::Human {
        height,
        build,
        shoulder_width,
        age,
        point_bend: Some(c),
        ..
    } = &mut h.geometry
    else {
        unreachable!()
    };
    *height = 2.05;
    *build = 0.8;
    *shoulder_width = -0.55;
    *age = 64.;
    c.anchor_m = Vec3::new(0.059_227_9, 1.853_427_3, 0.034_330_23);
    c.radius_m = 0.018;
    let mut editor = Editor::new(Document::new(scene, None).unwrap());
    editor
        .doc
        .preview
        .pose(&mut editor.doc.world, Clip::Wave, 0.79);
    editor
}

fn bend(editor: &Editor) -> &PointBend {
    editor.doc.scene.objects[0].geometry.point_bend().unwrap()
}

fn portrait_camera(editor: &Editor) -> Camera {
    let human = &editor.doc.world.meshes[editor
        .doc
        .preview
        .active_actor_mesh("adult_manikin", &editor.doc.world)
        .unwrap()];
    assert_eq!(human.indices[346 * 3..346 * 3 + 3], FACE.map(|i| i as u32));
    let [a, b, c] = FACE.map(|i| human.vertices[i].position);
    let target = a * 0.19 + b * 0.32 + c * 0.49;
    let normal = (b - a).cross(c - a).normalize();
    Camera {
        eye: target + normal * 0.45,
        target,
        fov_y_deg: 28.,
    }
}

fn base_frame(editor: &Editor, camera: Camera) -> PresentedViewport {
    PresentedViewport {
        frame: RasterStamp {
            number: 1,
            revision: editor.doc.view_revision(),
            camera,
            canvas: (1280, 760),
            viewport: Rect {
                x: 354,
                y: 47,
                w: RASTER.0 as usize,
                h: RASTER.1 as usize,
            },
            raster: RASTER,
        },
        clean: true,
    }
}

fn action(frame: PresentedViewport) -> PickInput {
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

fn center(frame: PresentedViewport) -> (usize, usize) {
    let v = frame.frame.viewport;
    (v.x + v.w / 2, v.y + v.h / 2)
}

fn expected_anchor(editor: &Editor, camera: Camera) -> (Vec3, Vec3, crate::scene::Mesh) {
    // Independent geometric witness. The odd-by-odd raster's central sample
    // looks along camera forward. Intersect that f64 ray with the ORIGINAL
    // posed triangle via Möller–Trumbore, not the scan plane or pick helper.
    let human = &editor.doc.world.meshes[editor
        .doc
        .preview
        .active_actor_mesh("adult_manikin", &editor.doc.world)
        .unwrap()];
    let [a, b, c] = FACE.map(|i| human.vertices[i].position.as_dvec3());
    let eye = camera.eye.as_dvec3();
    let dir = (camera.target.as_dvec3() - eye).normalize();
    let p = dir.cross(c - a);
    let det = (b - a).dot(p);
    let q = (eye - a).cross(b - a);
    let v = (eye - a).dot(p) / det;
    let w = dir.dot(q) / det;
    let u = 1. - v - w;
    assert!([u, v, w].into_iter().all(|x| x > 0.1 && x < 0.9));
    let hit = (eye + dir * ((c - a).dot(q) / det)).as_vec3();
    let mut object = editor.doc.scene.objects[0].clone();
    object.position = Vec3::ZERO;
    let Geometry::Human { point_bend, .. } = &mut object.geometry else {
        unreachable!()
    };
    *point_bend = None;
    // Entire unbent morph mesh from a separate animator; use its source P,
    // not character::bind_triangle used by the picker.
    let neutral = Animator::new(&object).unwrap().bind_mesh();
    let [a, b, c] = FACE.map(|i| neutral.vertices[i].position.as_dvec3());
    let anchor: DVec3 = a * u + b * v + c * w;
    (
        anchor.as_vec3(),
        hit - editor.doc.scene.objects[0].position,
        neutral,
    )
}

#[test]
fn viewport_moves_existing_bend_once_to_unbent_local_surface_and_undoes_it() {
    let mut editor = portrait();
    let camera = portrait_camera(&editor);
    let (want, visible_local, neutral) = expected_anchor(&editor, camera);
    let original = editor.doc.scene.clone();
    let old_bend = bend(&editor).clone();
    let before = Animator::new(&original.objects[0]).unwrap().bind_mesh();
    let altered_slot = editor
        .doc
        .preview
        .active_actor_mesh("adult_manikin", &editor.doc.world)
        .unwrap();
    let siblings = editor.doc.world.meshes[..altered_slot].to_vec();
    assert_eq!(siblings.len(), 1);
    let original_mesh = editor.doc.world.meshes[altered_slot].clone();
    let mut renderer = Renderer::new();
    renderer
        .render(&editor.doc.world, &camera, RASTER.0, RASTER.1)
        .unwrap();
    let frame = base_frame(&editor, camera);
    let click = center(frame);
    let arm =
        editor
            .layout(frame.frame.canvas)
            .hit((30, 501), &editor.state, &editor.doc.scene.objects);
    let mut picker = AnchorPicker::default();
    let mut effects = Effects::default();

    assert!(picker.handle(
        &mut editor,
        &renderer,
        PickInput {
            hit: arm,
            ..action(frame)
        },
        &mut effects
    ));
    assert!(effects.chrome && !effects.world && !effects.pose_target);
    assert!(matches!(picker.overlay(), Some(AnchorOverlay::Armed)));

    // A pointer queued for an earlier presentation cannot select even a
    // valid visible point. Neither this nor a valid draft changes the mesh.
    for (stable_pointer, clean) in [(false, true), (true, false)] {
        let frame = PresentedViewport { clean, ..frame };
        effects = Effects::default();
        assert!(picker.handle(
            &mut editor,
            &renderer,
            PickInput {
                click: Some(click),
                stable_pointer,
                ..action(frame)
            },
            &mut effects
        ));
        assert!(matches!(picker.overlay(), Some(AnchorOverlay::Armed)));
        assert!(effects.chrome && !effects.world);
    }

    for cancel in [true, false] {
        effects = Effects::default();
        assert!(picker.handle(
            &mut editor,
            &renderer,
            PickInput {
                click: Some(click),
                ..action(frame)
            },
            &mut effects
        ));
        assert!(
            matches!(picker.overlay(), Some(AnchorOverlay::Candidate(xy)) if xy == click),
            "{}",
            editor.state.status.text
        );
        assert!(!effects.world && !editor.doc.dirty() && !editor.doc.can_undo());
        assert_eq!(editor.doc.scene, original);
        assert_eq!(editor.doc.world.meshes[altered_slot], original_mesh);

        if cancel {
            assert!(picker.handle(
                &mut editor,
                &renderer,
                PickInput {
                    escape: true,
                    ..action(frame)
                },
                &mut effects
            ));
            assert!(!picker.active() && !editor.doc.can_undo());
            assert!(picker.handle(
                &mut editor,
                &renderer,
                PickInput {
                    hit: arm,
                    ..action(frame)
                },
                &mut effects
            ));
        }
    }

    effects = Effects::default();
    assert!(picker.handle(
        &mut editor,
        &renderer,
        PickInput {
            enter: true,
            ..action(frame)
        },
        &mut effects
    ));
    assert!(effects.world && effects.chrome && !effects.pose_target);
    assert!(!picker.active());
    assert!(editor.doc.dirty() && editor.doc.can_undo());
    let got = bend(&editor).anchor_m;
    assert!(
        got.distance(want) < 1e-5,
        "local picked {got:?}, expected {want:?}"
    );
    assert!(
        got.distance(visible_local) > 1e-3,
        "incorrectly using the posed world point"
    );
    let mut want_scene = original.clone();
    let Geometry::Human {
        point_bend: Some(b),
        ..
    } = &mut want_scene.objects[0].geometry
    else {
        unreachable!()
    };
    b.anchor_m = got;
    assert_eq!(editor.doc.scene, want_scene, "only anchor_m changes");
    assert_eq!(editor.doc.world.meshes[..altered_slot], siblings);
    let after = Animator::new(&editor.doc.scene.objects[0])
        .unwrap()
        .bind_mesh();
    assert_eq!(before.indices, after.indices);
    let mut preserved = 0;
    let mut moved = 0;
    for ((prior, next), bare) in before
        .vertices
        .iter()
        .zip(&after.vertices)
        .zip(&neutral.vertices)
    {
        if bare.position.distance(old_bend.anchor_m) >= old_bend.radius_m
            && bare.position.distance(got) >= old_bend.radius_m
        {
            assert_eq!(
                prior, next,
                "outside-union positions and normals stay exact"
            );
            preserved += 1;
        } else if prior != next {
            moved += 1;
        }
    }
    assert!(
        preserved > 13_000 && moved > 10,
        "preserved {preserved}, moved {moved}"
    );
    assert!(editor.doc.undo().unwrap());
    assert_eq!(editor.doc.scene, original);
    assert!(!editor.doc.dirty() && !editor.doc.can_undo());
    assert!(editor.doc.redo().unwrap());
    assert_eq!(editor.doc.scene, want_scene);

    let path = std::env::temp_dir().join(format!(
        "rozz-bend-anchor-{}-{}.json",
        std::process::id(),
        editor.doc.view_revision().0
    ));
    std::fs::write(&path, serde_json::to_vec(&original).unwrap()).unwrap();
    editor.doc = Document::new(original, Some(path.clone())).unwrap();
    editor
        .doc
        .edit_bend_anchor(0, "adult_manikin", &old_bend, got)
        .unwrap();
    assert_eq!(editor.doc.save().unwrap(), path);
    let reopened = Scene::parse(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!(reopened, want_scene);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn playback_live_terrain_other_actor_and_stale_frames_cannot_edit() {
    let mut editor = portrait();
    let mut renderer = Renderer::new();
    let camera = portrait_camera(&editor);
    renderer
        .render(&editor.doc.world, &camera, RASTER.0, RASTER.1)
        .unwrap();
    let frame = base_frame(&editor, camera);
    let mut picker = AnchorPicker::default();
    let mut effects = Effects::default();
    let arm = Some(Action::PickBendAnchor);
    assert!(picker.handle(
        &mut editor,
        &renderer,
        PickInput {
            hit: arm,
            playing: true,
            ..action(frame)
        },
        &mut effects
    ));
    assert!(!picker.active() && editor.state.status.text.contains("Pause"));

    editor.state.selected = 1;
    assert!(picker.handle(
        &mut editor,
        &renderer,
        PickInput {
            hit: arm,
            ..action(frame)
        },
        &mut effects
    ));
    assert!(!picker.active() && editor.state.status.error);
    editor.state.selected = 0;

    for change_docs in [false, true] {
        let before = editor.doc.scene.clone();
        assert!(picker.handle(
            &mut editor,
            &renderer,
            PickInput {
                hit: arm,
                ..action(frame)
            },
            &mut effects
        ));
        assert!(picker.handle(
            &mut editor,
            &renderer,
            PickInput {
                click: Some(center(frame)),
                ..action(frame)
            },
            &mut effects
        ));
        assert!(
            matches!(picker.overlay(), Some(AnchorOverlay::Candidate(_))),
            "{}",
            editor.state.status.text
        );
        let submitted = if change_docs {
            // A native Open can replace a revision-zero project with another
            // revision-zero project whose actor and bend names are identical.
            editor.doc = Document::new(before.clone(), None).unwrap();
            assert_eq!(editor.doc.view_revision().1, frame.frame.revision.1);
            assert_ne!(editor.doc.view_revision().0, frame.frame.revision.0);
            frame
        } else {
            PresentedViewport {
                frame: RasterStamp {
                    number: 2,
                    ..frame.frame
                },
                ..frame
            }
        };
        assert!(picker.handle(
            &mut editor,
            &renderer,
            PickInput {
                enter: true,
                ..action(submitted)
            },
            &mut effects
        ));
        assert!(!picker.active() && editor.state.status.error && !effects.world);
        assert_eq!(editor.doc.scene, before);
        assert!(!editor.doc.dirty() && !editor.doc.can_undo());
    }

    let mut scene = editor.doc.scene.clone();
    let terrain = Scene::parse(include_str!("../examples/terrain.scene.json")).unwrap();
    let ground = terrain
        .objects
        .into_iter()
        .find(|o| matches!(o.geometry, Geometry::Terrain(_)))
        .unwrap();
    scene.objects[1] = ground;
    editor.doc = Document::new(scene, None).unwrap();
    editor.doc.toggle_streaming().unwrap();
    assert!(editor.doc.preview.is_live());
    let live_frame = base_frame(&editor, camera);
    assert!(picker.handle(
        &mut editor,
        &renderer,
        PickInput {
            hit: arm,
            ..action(live_frame)
        },
        &mut effects
    ));
    assert!(!picker.active() && editor.state.status.text.contains("finite preview"));
    assert!(!editor.doc.dirty() && !editor.doc.can_undo());
}
