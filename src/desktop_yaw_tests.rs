//! Real inspector input and CPU mesh witness, without opening a display.
use super::*;
use crate::scene::{Geometry, Modifier, Object, Scene};
use glam::{Vec2, Vec3};

fn bare_mesh() -> Geometry {
    let [a, b, c] = [Vec3::ZERO, Vec3::new(2., 0., 0.25), Vec3::new(0.1, 1., 0.7)];
    let normal = (b - a).cross(c - a).normalize();
    Geometry::Mesh {
        positions: vec![a, b, c],
        indices: vec![0, 1, 2],
        normals: vec![normal; 3],
        uv: vec![Vec2::ZERO, Vec2::X, Vec2::Y],
    }
}

fn yaw_scene(geometry: Geometry, position: Vec3) -> Scene {
    let mut scene = Scene::parse(include_str!("../examples/human.scene.json")).unwrap();
    scene.objects.insert(
        0,
        Object {
            double_sided: false,
            id: "yaw_witness".to_owned(),
            position,
            geometry,
            material: scene.objects[0].material,
            base_color_texture: None,
            normal_texture: None,
            metallic_roughness_texture: None,
        },
    );
    scene
}

#[test]
fn material_qualified_yaw_keeps_native_color_and_sidedness() {
    let origin = Vec3::new(0.3125, -0.125, 0.1875);
    for (with_rgb, with_sides) in [(true, false), (false, true), (true, true)] {
        let Geometry::Mesh {
            positions,
            indices,
            normals,
            ..
        } = bare_mesh()
        else {
            unreachable!();
        };
        let rgb = std::sync::Arc::new(vec![Vec3::new(-0.0, f32::from_bits(1), 0.625); 3]);
        let leaf = if with_rgb {
            Geometry::MeshCompactRgb {
                positions,
                indices,
                normals,
                rgb: rgb.clone(),
            }
        } else {
            Geometry::MeshCompact {
                positions,
                indices,
                normals,
                uv: Vec::new(),
            }
        };
        let authored = geometry_as_bytes(&leaf);
        let mut scene = yaw_scene(leaf, origin);
        scene.objects.truncate(1);
        scene.objects[0].double_sided = with_sides;
        let mut editor = Editor::new(Document::new(scene, None).unwrap());
        let before = editor.doc.world.meshes[0].clone();
        assert_eq!(Field::Yaw.get(&editor.doc.scene.objects[0]), Some(0.0));
        set_yaw_draft(&mut editor, "90");
        let mut effects = Effects::default();
        assert!(editor.commit(&mut effects) && effects.world);
        let after = editor.doc.world.meshes[0].clone();
        assert_eq!(after.indices, before.indices);
        assert_eq!(after.double_sided, with_sides);
        assert_eq!(
            geometry_as_bytes(embedded_mesh(&editor.doc.scene.objects[0].geometry)),
            authored
        );
        if with_rgb {
            assert!(std::sync::Arc::ptr_eq(
                after.vertex_rgb.as_ref().unwrap(),
                &rgb
            ));
        } else {
            assert!(after.vertex_rgb.is_none());
        }
        let y = |v: Vec3| Vec3::new(v.z, v.y, -v.x);
        for (old, new) in before.vertices.iter().zip(&after.vertices) {
            assert!(new.position.distance(origin + y(old.position - origin)) < 1e-6);
            assert!(new.normal.distance(y(old.normal)) < 1e-6);
        }
        assert!(editor.doc.undo().unwrap());
        assert_eq!(editor.doc.world.meshes[0], before);
        assert!(editor.doc.redo().unwrap());
        assert_eq!(editor.doc.world.meshes[0], after);
    }
}

#[test]
fn sidedness_yaw_does_not_author_tilt_scale_stack_or_mapped_mesh() {
    let Geometry::Mesh {
        positions,
        indices,
        normals,
        uv,
    } = bare_mesh()
    else {
        unreachable!();
    };
    let direct = Geometry::MeshCompact {
        positions: positions.clone(),
        indices: indices.clone(),
        normals: normals.clone(),
        uv: Vec::new(),
    };
    let y = Modifier::Rotate {
        degrees: Vec3::new(-0.0, 40., -0.0),
    };
    for modifiers in [
        vec![Modifier::Rotate {
            degrees: Vec3::new(15., 40., 0.),
        }],
        vec![Modifier::Rotate {
            degrees: Vec3::new(0., 40., 15.),
        }],
        vec![Modifier::Scale { factors: Vec3::ONE }],
        vec![y.clone(), y.clone()],
    ] {
        let mut scene = yaw_scene(
            Geometry::Modified {
                source: Box::new(direct.clone()),
                modifiers,
            },
            Vec3::ZERO,
        );
        scene.objects[0].double_sided = true;
        assert_eq!(Field::Yaw.get(&scene.objects[0]), None);
        assert_eq!(
            scene.validate_persistable().unwrap_err().code,
            "unsupported_double_sided"
        );
    }
    let mut scene = yaw_scene(
        Geometry::MeshCompact {
            positions,
            indices,
            normals,
            uv,
        },
        Vec3::ZERO,
    );
    scene.objects[0].double_sided = true;
    assert_eq!(Field::Yaw.get(&scene.objects[0]), None);
    assert_eq!(
        scene.validate_persistable().unwrap_err().code,
        "unsupported_double_sided"
    );
    let mut scene = yaw_scene(direct, Vec3::ZERO);
    scene.objects[0].double_sided = true;
    scene
        .images
        .push(crate::texture::make_test_image(1, 1, 3, &[80, 120, 160]));
    scene.objects[0].base_color_texture = Some(crate::texture::Binding {
        filter: crate::texture::BaseColorFilter::Nearest,
        image: 0,
        alpha_factor: 1.0,
        alpha_cutoff: None,
    });
    assert_eq!(Field::Yaw.get(&scene.objects[0]), None);
    assert_eq!(
        scene.validate_persistable().unwrap_err().code,
        "unsupported_double_sided"
    );
}

#[test]
fn native_yaw_hit_rotates_authored_mesh_about_its_position() {
    let source = bare_mesh();
    let origin = Vec3::new(3., 0.4, -2.);
    let mut editor = Editor::new(Document::new(yaw_scene(source.clone(), origin), None).unwrap());
    let layout = editor.layout((1280, 760));
    let action = layout
        .hit((150, 502), &editor.state, &editor.doc.scene.objects)
        .expect("missing Yaw hit for a direct untextured static mesh");
    assert!(matches!(action, Action::Number(_)));
    let mut effects = Effects::default();
    editor.action(action, false, &layout, &mut effects);
    let number = editor.state.number.as_mut().unwrap();
    for ch in b"90" {
        assert!(number.insert(*ch));
    }
    assert_eq!(editor.doc.scene.objects[0].geometry, source);
    assert!(!editor.doc.dirty());
    assert!(editor.commit(&mut effects) && effects.world);

    let actor = &editor.doc.scene.objects[0];
    assert_eq!(actor.position, origin);
    let Geometry::Modified {
        source: preserved,
        modifiers,
    } = &actor.geometry
    else {
        panic!("Yaw must remain non-destructive in the existing modifier schema");
    };
    assert_eq!(preserved.as_ref(), &source);
    assert_eq!(
        modifiers,
        &[Modifier::Rotate {
            degrees: Vec3::new(0., 90., 0.)
        }]
    );
    let Geometry::Mesh {
        positions,
        normals,
        indices,
        uv,
    } = &source
    else {
        unreachable!()
    };
    let observed = &editor.doc.world.meshes[0];
    assert_eq!(&observed.indices, indices);
    assert_eq!(&observed.uv, uv);
    let ninety_y = |p: Vec3| Vec3::new(p.z, p.y, -p.x);
    for ((v, position), normal) in observed.vertices.iter().zip(positions).zip(normals) {
        assert!(v.position.distance(origin + ninety_y(*position)) < 1e-6);
        assert!(v.normal.distance(ninety_y(*normal)) < 1e-6);
    }
}

fn set_yaw_draft(editor: &mut Editor, value: &str) {
    let n = editor.doc.scene.objects.len();
    let layout = editor.layout((1280, 760));
    // With fewer than seven rows, this is the optional inspector row.
    let action = layout
        .hit(
            (150, 406 + 32 * n),
            &editor.state,
            &editor.doc.scene.objects,
        )
        .unwrap();
    assert_eq!(action, Action::Number(Field::Yaw));
    editor.action(action, false, &layout, &mut Effects::default());
    let draft = editor.state.number.as_mut().unwrap();
    assert!(value.bytes().all(|ch| draft.insert(ch)));
}

fn embedded_mesh(geometry: &Geometry) -> &Geometry {
    if let Geometry::Modified { source, .. } = geometry {
        source
    } else {
        geometry
    }
}

fn geometry_as_bytes(geometry: &Geometry) -> Vec<u8> {
    serde_json::to_vec(geometry).unwrap()
}

fn positions(geometry: &Geometry) -> &[Vec3] {
    match embedded_mesh(geometry) {
        Geometry::Mesh { positions, .. }
        | Geometry::MeshPacked { positions, .. }
        | Geometry::MeshCompact { positions, .. } => positions,
        _ => panic!("expected original source vectors"),
    }
}

struct SavedPath(std::path::PathBuf);
impl SavedPath {
    fn new(scene: &Scene) -> Self {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("rozz-yaw-{}-{unique}.json", std::process::id()));
        std::fs::write(&path, serde_json::to_vec(scene).unwrap()).unwrap();
        Self(path)
    }
}
impl Drop for SavedPath {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn yaw_undo_and_save_preserve_bare_and_authored_wrapped_zero_with_no_source_copy() {
    for packed in [true, false] {
        let Geometry::Mesh {
            positions: p,
            indices,
            normals,
            uv,
        } = bare_mesh()
        else {
            unreachable!()
        };
        let (direct, wrapped_zero) = if packed {
            (
                Geometry::MeshPacked {
                    positions: p,
                    indices,
                    normals,
                    uv,
                },
                false,
            )
        } else {
            (
                Geometry::MeshCompact {
                    positions: p,
                    indices,
                    normals,
                    uv,
                },
                true,
            )
        };
        let source = geometry_as_bytes(&direct);
        let geometry = if wrapped_zero {
            Geometry::Modified {
                source: Box::new(direct),
                modifiers: vec![Modifier::Rotate {
                    degrees: Vec3::new(-0.0, -0.0, -0.0),
                }],
            }
        } else {
            direct
        };
        let old = geometry_as_bytes(&geometry);
        let scene = yaw_scene(geometry, Vec3::new(2., 0., -1.));
        let file = SavedPath::new(&scene);
        let mut document = Document::new(scene, Some(file.0.clone())).unwrap();
        let original = positions(&document.scene.objects[0].geometry).as_ptr();
        assert!(!document.edit(0, Field::Yaw, 0.).unwrap());
        assert_eq!(geometry_as_bytes(&document.scene.objects[0].geometry), old);
        assert!(!document.dirty() && !document.can_undo());
        assert!(document.edit(0, Field::Yaw, 37.).unwrap());
        let changed = geometry_as_bytes(&document.scene.objects[0].geometry);
        assert_eq!(
            geometry_as_bytes(embedded_mesh(&document.scene.objects[0].geometry)),
            source
        );
        assert_eq!(
            positions(&document.scene.objects[0].geometry).as_ptr(),
            original
        );
        assert!(document.undo().unwrap());
        assert_eq!(geometry_as_bytes(&document.scene.objects[0].geometry), old);
        assert_eq!(
            positions(&document.scene.objects[0].geometry).as_ptr(),
            original
        );
        assert!(document.redo().unwrap());
        document.save().unwrap();
        let reopened = Scene::parse(&std::fs::read_to_string(&file.0).unwrap()).unwrap();
        assert_eq!(geometry_as_bytes(&reopened.objects[0].geometry), changed);

        assert!(document.edit(0, Field::Yaw, 0.).unwrap());
        assert_eq!(
            geometry_as_bytes(&document.scene.objects[0].geometry),
            source
        );
        assert_eq!(
            positions(&document.scene.objects[0].geometry).as_ptr(),
            original
        );
        assert!(document.undo().unwrap());
        assert_eq!(
            geometry_as_bytes(&document.scene.objects[0].geometry),
            changed
        );
        assert!(document.redo().unwrap());
        document.save().unwrap();
        let reopened = Scene::parse(&std::fs::read_to_string(&file.0).unwrap()).unwrap();
        assert_eq!(geometry_as_bytes(&reopened.objects[0].geometry), source);
    }
}

#[test]
fn valid_degree_that_collapses_far_triangle_rolls_back_mesh_history_and_saved_file() {
    let small = Geometry::Mesh {
        positions: vec![Vec3::ZERO, Vec3::new(0.0001, 0., 0.), Vec3::Y],
        indices: vec![0, 1, 2],
        normals: Vec::new(),
        uv: Vec::new(),
    };
    let scene = yaw_scene(small, Vec3::new(0., 0., 8192.));
    let file = SavedPath::new(&scene);
    let original_disk = std::fs::read(&file.0).unwrap();
    let mut editor = Editor::new(Document::new(scene.clone(), Some(file.0.clone())).unwrap());
    let frame = editor.doc.world.meshes.clone();
    let source_ptr = positions(&editor.doc.scene.objects[0].geometry).as_ptr();

    let error = editor.doc.edit(0, Field::Yaw, 90.).unwrap_err();
    let error = error.downcast_ref::<crate::scene::SceneError>().unwrap();
    assert_eq!(error.code, "invalid_modifier");
    assert!(error.message.contains("collapses a triangle"));
    assert_eq!(editor.doc.scene, scene);
    assert_eq!(editor.doc.world.meshes, frame);

    set_yaw_draft(&mut editor, "90");
    let mut effects = Effects::default();
    assert!(!editor.commit(&mut effects));
    assert!(editor.state.status.error && !effects.world);
    assert_eq!(
        positions(&editor.doc.scene.objects[0].geometry).as_ptr(),
        source_ptr
    );
    assert!(!editor.doc.can_undo() && !editor.doc.can_redo() && !editor.doc.dirty());
    assert_eq!(std::fs::read(&file.0).unwrap(), original_disk);
    assert_eq!(editor.doc.world.meshes, frame);

    for val in [f32::INFINITY, f32::NAN, -361., 361.] {
        let error = editor.doc.edit(0, Field::Yaw, val).unwrap_err();
        assert_eq!(
            error
                .downcast_ref::<crate::scene::SceneError>()
                .unwrap()
                .code,
            "invalid_range"
        );
    }
    assert_eq!(editor.doc.scene, scene);
    assert!(editor.doc.edit(0, Field::Yaw, 45.).unwrap());
    assert!(editor.doc.undo().unwrap());
    assert_eq!(editor.doc.scene, scene);
    assert_eq!(editor.doc.world.meshes, frame);
}

#[test]
fn yaw_rejects_textures_other_stacks_and_stale_drafts_and_ignores_partial_row() {
    let mut textured = yaw_scene(bare_mesh(), Vec3::ZERO);
    textured
        .images
        .push(crate::texture::make_test_image(1, 1, 3, &[255, 100, 40]));
    textured.objects[0].base_color_texture = Some(crate::texture::Binding {
        filter: crate::texture::BaseColorFilter::Nearest,
        image: 0,
        alpha_factor: 1.,
        alpha_cutoff: None,
    });
    let mut normal = Scene::empty();
    crate::import::into_scene(
        include_bytes!("../tests/fixtures/normal-authored-uv0.glb"),
        crate::import::ImportKind::Glb,
        &mut normal,
    )
    .unwrap();
    let normal_index = normal
        .objects
        .iter()
        .position(|object| object.normal_texture.is_some())
        .unwrap();
    let oblique = yaw_scene(
        Geometry::Modified {
            source: Box::new(bare_mesh()),
            modifiers: vec![Modifier::Rotate {
                degrees: Vec3::new(20., 0., 0.),
            }],
        },
        Vec3::ZERO,
    );
    let multiple = yaw_scene(
        Geometry::Modified {
            source: Box::new(bare_mesh()),
            modifiers: vec![
                Modifier::Scale {
                    factors: Vec3::splat(1.1),
                },
                Modifier::Rotate { degrees: Vec3::Y },
            ],
        },
        Vec3::ZERO,
    );

    for (scene, n) in [
        (textured, 0),
        (normal, normal_index),
        (oblique, 0),
        (multiple, 0),
    ] {
        let mut editor = Editor::new(Document::new(scene.clone(), None).unwrap());
        let layout = editor.layout((1280, 760));
        let obj = editor.doc.scene.objects.get(n);
        assert!(!layout.shows_property(obj, Field::Yaw));
        assert_ne!(
            layout.tab_field(obj, Some(Field::Metal), false),
            Some(Field::Yaw)
        );
        let error = editor.doc.edit(n, Field::Yaw, 45.).unwrap_err();
        assert_eq!(
            error
                .downcast_ref::<crate::scene::SceneError>()
                .unwrap()
                .code,
            "unsupported_yaw"
        );
        assert_eq!(editor.doc.scene, scene);
        assert!(!editor.doc.dirty());
    }

    let mut scene = yaw_scene(bare_mesh(), Vec3::ZERO);
    let mut clone = scene.objects[0].clone();
    clone.id = "other_mesh".to_owned();
    scene.objects.push(clone);
    let mut editor = Editor::new(Document::new(scene.clone(), None).unwrap());
    let full = editor.layout((1280, 760));
    let short = editor.layout((1280, 470));
    assert!(full.shows_property(editor.doc.scene.objects.first(), Field::Yaw));
    assert!(!short.shows_property(editor.doc.scene.objects.first(), Field::Yaw));
    assert_eq!(
        short.hit((150, 434), &editor.state, &editor.doc.scene.objects),
        None
    );
    assert_eq!(
        full.tab_field(editor.doc.scene.objects.first(), Some(Field::Metal), false),
        Some(Field::Yaw)
    );

    set_yaw_draft(&mut editor, "90");
    let mut effects = Effects::default();
    editor.action(Action::Select(3), false, &full, &mut effects);
    assert!(!effects.world && editor.state.selected == 0 && editor.doc.scene == scene);
    editor.state.selected = 3; // Stale input targeting another valid mesh must not commit.
    assert!(!editor.commit(&mut effects));
    assert!(!effects.world && editor.doc.scene == scene);
    editor.state.selected = 0;
    set_yaw_draft(&mut editor, "90");
    assert!(editor.doc.edit(0, Field::Yaw, 27.).unwrap()); // Changed descriptor under an existing draft.
    let changed = editor.doc.scene.clone();
    assert!(!editor.commit(&mut Effects::default()));
    assert_eq!(editor.doc.scene, changed);
    assert!(editor.doc.undo().unwrap());
    assert_eq!(editor.doc.scene, scene);
    set_yaw_draft(&mut editor, "90");
    editor.ensure_selected(&short);
    assert!(editor.state.number.is_none());
    assert!(!editor.doc.dirty() && !editor.doc.can_undo());
    let increment = full
        .hit((242, 534), &editor.state, &editor.doc.scene.objects)
        .unwrap();
    assert_eq!(increment, Action::Step(Field::Yaw, 1));
    let mut effects = Effects::default();
    editor.action(increment, true, &full, &mut effects);
    assert!(effects.world);
    assert_eq!(Field::Yaw.get(&editor.doc.scene.objects[0]), Some(0.1));
    assert!(editor.doc.undo().unwrap());
    assert_eq!(editor.doc.scene, scene);
}

#[test]
fn yaw_preserves_a_different_active_character_and_its_authored_bend() {
    use crate::rig::{Animator, Clip};
    let mut scene = yaw_scene(bare_mesh(), Vec3::new(3., 0.2, -1.));
    scene
        .apply_json(include_str!("../examples/human-nose.commands.json"))
        .unwrap();
    let mut second = scene.objects[1].clone();
    second.id = "chosen_human".to_owned();
    second.position = Vec3::new(-1.2, 0.4, 0.2);
    scene.objects.push(second);
    let mut editor = Editor::new(Document::new(scene.clone(), None).unwrap());
    let layout = editor.layout((1280, 760));
    editor.action(Action::Select(3), false, &layout, &mut Effects::default());
    editor.action(Action::Select(0), false, &layout, &mut Effects::default());
    assert_eq!(editor.doc.preview.active_actor(), Some("chosen_human"));
    let t = 0.79;
    let expected = Animator::new(&scene.objects[3])
        .unwrap()
        .mesh_at(Clip::Wave, t);
    let n = editor.doc.world.meshes.len();
    editor
        .doc
        .preview
        .pose(&mut editor.doc.world, Clip::Wave, t);
    assert_eq!(editor.doc.world.meshes[n - 2], expected);

    set_yaw_draft(&mut editor, "90");
    assert!(editor.commit(&mut Effects::default()));
    assert_eq!(editor.doc.preview.active_actor(), Some("chosen_human"));
    assert_eq!(&editor.doc.scene.objects[1..], &scene.objects[1..]);
    editor
        .doc
        .preview
        .pose(&mut editor.doc.world, Clip::Wave, t);
    let current = &editor.doc.world.meshes[n - 2];
    assert_eq!(current, &expected);
    for (a, b) in current.vertices.iter().zip(&expected.vertices) {
        assert_eq!(
            a.position.to_array().map(f32::to_bits),
            b.position.to_array().map(f32::to_bits)
        );
        assert_eq!(
            a.normal.to_array().map(f32::to_bits),
            b.normal.to_array().map(f32::to_bits)
        );
    }
}

/// The witness is the exact Face.Skin object from the shipped R118 Release
/// Bo Walk13 scene (4,315v, 8,536t). Only the unrelated scene objects were
/// removed. Staged by the private sealed fixture tool, not by a mock.
#[test]
#[ignore = "set ROZZ_R119_BO_FACE to the exact staged R118 Face.Skin fixture"]
fn authored_bo_face_inspector_yaw_retains_vertex_rgb_and_double_sided() {
    fn open_from_path(path: &std::path::Path) -> Document {
        let args = vec![
            "window".to_owned(),
            "--scene".to_owned(),
            path.to_str().unwrap().to_owned(),
        ];
        let opts = crate::Options::parse(&args).unwrap();
        let input = crate::window_input(&opts).unwrap();
        assert!(matches!(&input, crate::desktop::WindowInput::Loaded(_)));
        Document::from_window_input(input).unwrap()
    }

    type ExactMeshRows<'a> = (
        &'a [Vec3],
        &'a [Vec3],
        &'a [u32],
        &'a std::sync::Arc<Vec<Vec3>>,
    );
    fn exact_mesh(rows: &Geometry) -> ExactMeshRows<'_> {
        let Geometry::MeshCompactRgb {
            positions,
            normals,
            indices,
            rgb,
        } = embedded_mesh(rows)
        else {
            panic!("expected untouched packed evaluated Bo Face.Skin attributes");
        };
        (positions, normals, indices, rgb)
    }

    struct Root(std::path::PathBuf);
    impl Drop for Root {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let pinned = std::env::var_os("ROZZ_R119_BO_FACE").expect("path to untouched exact Bo fixture");
    let original = std::fs::read(pinned).unwrap();
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root =
        Root(std::env::temp_dir().join(format!("rozz-bo-yaw-{}-{unique}", std::process::id())));
    std::fs::create_dir(&root.0).unwrap();
    let path = root.0.join("editable face.scene.json");
    std::fs::write(&path, &original).unwrap();
    let doc = open_from_path(&path);
    assert!(!doc.dirty());
    let row = &doc.scene.objects[0];
    assert_eq!(doc.scene.objects.len(), 1);
    assert_eq!(row.id, "import-Face.Skin");
    assert!(row.double_sided);
    let (p, n, i, rgb) = exact_mesh(&row.geometry);
    assert_eq!(
        (p.len(), n.len(), i.len(), rgb.len()),
        (4315, 4315, 3 * 8536, 4315)
    );
    let source_ptr = (p.as_ptr(), n.as_ptr(), i.as_ptr());
    let original_rgb = rgb.clone();
    let original_packed = geometry_as_bytes(&row.geometry);
    let original_material = row.material;
    let original_world = doc.world.clone();
    let mut editor = Editor::new(doc);
    let layout = editor.layout((1280, 760));
    let hit = layout.hit((150, 438), &editor.state, &editor.doc.scene.objects);
    assert_eq!(
        hit,
        Some(Action::Number(Field::Yaw)),
        "authored Bo Face.Skin has no usable native Yaw property"
    );
    let mut effects = Effects::default();
    editor.action(hit.unwrap(), false, &layout, &mut effects);
    let draft = editor.state.number.as_mut().unwrap();
    assert!(draft.insert(b'9') && draft.insert(b'0'));
    assert!(!editor.doc.dirty() && !editor.doc.can_undo());
    assert_eq!(editor.doc.world.meshes, original_world.meshes);
    assert!(editor.commit(&mut effects) && effects.world);
    assert!(editor.doc.dirty() && editor.doc.can_undo());
    let row = &editor.doc.scene.objects[0];
    assert!(row.double_sided);
    assert_eq!(row.material, original_material);
    assert_eq!(
        geometry_as_bytes(embedded_mesh(&row.geometry)),
        original_packed
    );
    let Geometry::Modified { modifiers, .. } = &row.geometry else {
        panic!("one existing non-destructive modifier is required");
    };
    assert_eq!(
        &modifiers[..],
        &[Modifier::Rotate {
            degrees: Vec3::new(0., 90., 0.)
        }]
    );
    let (p, n, ix, rgb) = exact_mesh(&row.geometry);
    assert_eq!((p.as_ptr(), n.as_ptr(), ix.as_ptr()), source_ptr);
    assert!(std::sync::Arc::ptr_eq(&original_rgb, rgb));
    let edited_world = editor.doc.world.clone();
    let transformed = &edited_world.meshes[0];
    assert!(transformed.double_sided);
    assert_eq!(&transformed.indices, ix);
    assert!(std::sync::Arc::ptr_eq(
        &original_rgb,
        transformed.vertex_rgb.as_ref().unwrap()
    ));
    let turn = |v: Vec3| Vec3::new(v.z, v.y, -v.x);
    for ((v, p), n) in transformed.vertices.iter().zip(p).zip(n) {
        assert!(v.position.distance(row.position + turn(*p)) < 2e-6);
        assert!(v.normal.distance(turn(*n)) < 2e-6);
    }
    assert_eq!(
        std::fs::read(&path).unwrap(),
        original,
        "viewport commit does not auto-save"
    );
    let mut h = Effects::default();
    editor.action(Action::Undo, false, &layout, &mut h);
    assert!(h.world && !editor.doc.dirty());
    assert_eq!(editor.doc.world.meshes, original_world.meshes);
    assert_eq!(
        exact_mesh(&editor.doc.scene.objects[0].geometry).0.as_ptr(),
        source_ptr.0
    );
    h = Effects::default();
    editor.action(Action::Redo, false, &layout, &mut h);
    assert!(h.world && editor.doc.dirty());
    assert_eq!(editor.doc.world.meshes, edited_world.meshes);
    assert_eq!(
        exact_mesh(&editor.doc.scene.objects[0].geometry).0.as_ptr(),
        source_ptr.0
    );
    editor.action(Action::Save, false, &layout, &mut Effects::default());
    assert!(!editor.doc.dirty());
    let moved = root.0.join("relocated with no source");
    std::fs::create_dir(&moved).unwrap();
    let moved = moved.join("face.scene.json");
    std::fs::rename(&path, &moved).unwrap();
    assert!(!path.exists());
    let reopened = open_from_path(&moved);
    assert_eq!(reopened.world.meshes, edited_world.meshes);
    assert_eq!(
        geometry_as_bytes(embedded_mesh(&reopened.scene.objects[0].geometry)),
        original_packed
    );
    assert!(reopened.scene.objects[0].double_sided);
    for side in [1., -1.] {
        let camera = crate::scene::Camera {
            eye: Vec3::new(0., 1.57, side * 0.8),
            target: Vec3::new(0., 1.57, 0.),
            fov_y_deg: 29.,
        };
        let draw = |world: &crate::scene::Generated| {
            let mut r = crate::render::Renderer::new();
            r.enable_replay_phases();
            let rgb = r.render(world, &camera, 192, 192).unwrap().to_vec();
            let depth: Vec<_> = r.replay_frame().1.iter().map(|z| z.to_bits()).collect();
            assert!(depth.iter().filter(|&&d| d != 0).count() > 200);
            (rgb, depth)
        };
        let original_view = draw(&original_world);
        let edited_view = draw(&edited_world);
        assert_ne!(
            original_view, edited_view,
            "real CPU RGB/depth changes on side {side}"
        );
        assert_eq!(
            draw(&reopened.world),
            edited_view,
            "cold relocate CPU RGB/depth parity"
        );
    }

    // Public static interchange after native reopen: exact world P/N/I and
    // raw COLOR_0; independently walk the accessor offsets and byte stride.
    let mut glb = Vec::new();
    crate::glb::write_glb(&reopened.world, &mut glb).unwrap();
    let word = |at| u32::from_le_bytes(glb[at..at + 4].try_into().unwrap()) as usize;
    let meta_bytes = word(12);
    let json: serde_json::Value = serde_json::from_slice(&glb[20..20 + meta_bytes]).unwrap();
    assert_eq!(json["materials"][0]["doubleSided"], true);
    let primitive = &json["meshes"][0]["primitives"][0];
    let payload = 28 + meta_bytes;
    let field = |id: &serde_json::Value, width| {
        let id = id.as_u64().unwrap() as usize;
        let acc = &json["accessors"][id];
        let view = &json["bufferViews"][acc["bufferView"].as_u64().unwrap() as usize];
        let at = payload
            + view["byteOffset"].as_u64().unwrap() as usize
            + acc["byteOffset"].as_u64().unwrap_or(0) as usize;
        let count = acc["count"].as_u64().unwrap() as usize;
        let stride = view["byteStride"].as_u64().unwrap_or(width as u64) as usize;
        (0..count)
            .flat_map(|i| {
                glb[at + i * stride..at + i * stride + width]
                    .iter()
                    .copied()
            })
            .collect::<Vec<_>>()
    };
    let vec3_bytes = |v: Vec3| v.to_array().into_iter().flat_map(f32::to_le_bytes);
    assert!(field(&primitive["attributes"]["COLOR_0"], 12)
        .into_iter()
        .eq(original_rgb.iter().copied().flat_map(vec3_bytes)));
    assert!(field(&primitive["attributes"]["POSITION"], 12)
        .into_iter()
        .eq(transformed
            .vertices
            .iter()
            .map(|v| v.position)
            .flat_map(vec3_bytes)));
    assert!(field(&primitive["attributes"]["NORMAL"], 12)
        .into_iter()
        .eq(transformed
            .vertices
            .iter()
            .map(|v| v.normal)
            .flat_map(vec3_bytes)));
    assert!(field(&primitive["indices"], 2).into_iter().eq(transformed
        .indices
        .iter()
        .flat_map(|&i| (i as u16).to_le_bytes())));
}
