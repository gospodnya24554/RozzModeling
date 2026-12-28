//! CPU render and rig witnesses using sparse words from the independent bake.
use crate::{
    rig::{Animator, Clip},
    scene::{Geometry, Scene},
};
use glam::Vec3;
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Deserialize)]
struct Witness {
    form: Value,
    changed_positions_f32le_words: Vec<[u32; 4]>,
    #[cfg(feature = "desktop")]
    cameras: [[[f32; 3]; 2]; 2],
    #[cfg(feature = "desktop")]
    background_reference_png_raster: [u32; 2],
}

fn original() -> Value {
    serde_json::from_str(include_str!("../examples/human.scene.json")).unwrap()
}

fn witness() -> Witness {
    serde_json::from_str(include_str!(
        "../tests/fixtures/facial-form-r135-witness.json"
    ))
    .unwrap()
}

fn shaped(input: &Value, form: Value) -> Value {
    let mut scene = input.clone();
    scene["objects"][0]["geometry"]["facial_form"] = form;
    scene
}

fn parse(scene: &Value) -> Scene {
    Scene::parse(&scene.to_string()).unwrap()
}

fn words(v: Vec3) -> [u32; 3] {
    v.to_array().map(f32::to_bits)
}

fn patch_reference(positions: &mut [Vec3], reference: &Witness) -> Vec<bool> {
    let mut changed = vec![false; positions.len()];
    for [at, x, y, z] in reference.changed_positions_f32le_words.iter().copied() {
        let at = at as usize;
        let next = Vec3::from_array([x, y, z].map(f32::from_bits));
        assert!(!changed[at] && words(positions[at]) != words(next));
        changed[at] = true;
        positions[at] = next;
    }
    changed
}

#[test]
fn exact_sparse_bind_and_no_change_outside_skin_normal_star_in_walk_or_run() {
    let reference = witness();
    let source = original();
    let [old, new] = [source.clone(), shaped(&source, reference.form.clone())].map(|s| parse(&s));
    let scene = new.generate().unwrap();
    let before = old.generate().unwrap();
    assert_eq!(scene.meshes[1], before.meshes[1]);
    assert_eq!(scene.meshes[0].indices, before.meshes[0].indices);
    assert_eq!(scene.meshes[0].material, before.meshes[0].material);
    assert_eq!(scene.camera, before.camera);
    assert_eq!(scene.light, before.light);
    let mut expected = before.meshes[0]
        .vertices
        .iter()
        .map(|v| v.position)
        .collect::<Vec<_>>();
    let changed = patch_reference(&mut expected, &reference);
    assert_eq!(changed.iter().filter(|&&b| b).count(), 762);
    let mut affected_normal = vec![false; changed.len()];
    for face in before.meshes[0].indices.as_chunks::<3>().0 {
        if face.iter().any(|&v| changed[v as usize]) {
            for &id in face {
                affected_normal[id as usize] = true;
            }
        }
    }
    for (i, v) in scene.meshes[0].vertices.iter().enumerate() {
        assert_eq!(words(v.position), words(expected[i]), "bind row {i}");
        assert!(v.position.is_finite() && v.normal.is_normalized());
        if !affected_normal[i] {
            assert_eq!(words(v.normal), words(before.meshes[0].vertices[i].normal));
        }
    }
    let [a, b] = [old, new].map(|scene| Animator::new(&scene.objects[0]).unwrap());
    for clip in [Clip::Walk, Clip::Run] {
        for frac in [0., 0.21, 0.5, 0.79, 1.] {
            let time = clip.duration() * frac;
            let [old, candidate] = [&a, &b].map(|anim| anim.mesh_at(clip, time));
            assert_eq!(old.indices, candidate.indices);
            let mut active = 0;
            for (i, (p, q)) in old.vertices.iter().zip(&candidate.vertices).enumerate() {
                assert!(q.position.is_finite() && q.normal.is_normalized());
                if !changed[i] {
                    assert_eq!(words(p.position), words(q.position));
                } else {
                    active += usize::from(words(p.position) != words(q.position));
                }
                if !affected_normal[i] {
                    assert_eq!(words(p.normal), words(q.normal));
                }
            }
            assert!(active > 740);
            for &face in candidate.indices.as_chunks::<3>().0 {
                let crossed = |m: &crate::scene::Mesh| {
                    let [a, b, c] = face.map(|id| m.vertices[id as usize].position);
                    (b - a).cross(c - a)
                };
                let x = crossed(&old);
                let y = crossed(&candidate);
                assert!(y.is_finite() && x.dot(y) > 0.45 * x.length_squared());
            }
        }
    }
}

#[cfg(feature = "desktop")]
#[test]
fn native_rgb_and_raw_depth_equal_independent_bake_in_both_cameras() {
    use crate::{
        render::Renderer,
        scene::{Camera, Generated},
    };
    let input = original();
    let witness = witness();
    let mut direct = parse(&input);
    let mut active = parse(&shaped(&input, witness.form.clone()));
    let mut coarse = direct.generate().unwrap();
    let mut p = coarse.meshes[0]
        .vertices
        .iter()
        .map(|v| v.position)
        .collect::<Vec<_>>();
    patch_reference(&mut p, &witness);
    direct.objects[0].geometry = Geometry::Mesh {
        positions: p,
        indices: coarse.meshes[0].indices.clone(),
        normals: Vec::new(),
        uv: Vec::new(),
    };
    let [width, height] = witness.background_reference_png_raster;
    let draw = |world: &Generated, camera: Camera| {
        let mut r = Renderer::new();
        r.enable_replay_phases();
        let rgb = r.render(world, &camera, width, height).unwrap().to_vec();
        let depth = r.replay_frame().1;
        assert!(depth.iter().any(|&v| v > 0. && v.is_finite()));
        (rgb, depth.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
    };
    for [eye, target] in witness.cameras {
        let camera = Camera {
            eye: Vec3::from_array(eye),
            target: Vec3::from_array(target),
            fov_y_deg: 27.,
        };
        coarse.camera = camera;
        active.camera = camera;
        direct.camera = camera;
        let mold = active.generate().unwrap();
        let independent = direct.generate().unwrap();
        let before = draw(&coarse, camera);
        let after = draw(&mold, camera);
        let oracle = draw(&independent, camera);
        assert_eq!(after.0, oracle.0);
        assert_eq!(after.1, oracle.1);
        assert_ne!(before.0, after.0);
        assert_ne!(before.1, after.1);
    }
}

#[test]
fn neutral_omits_descriptor_at_nonstock_shape_and_failed_batch_keeps_source() {
    let mut source = original();
    source["objects"][0]["geometry"]["height"] = json!(1.68);
    let neutral = parse(&shaped(&source, json!({"jaw_width":-0.,"cheek_depth":0.})));
    assert_eq!(neutral, parse(&source));
    assert!(!serde_json::to_string(&neutral)
        .unwrap()
        .contains("facial_form"));
    let mut active = parse(&shaped(&original(), witness().form));
    let before = active.clone();
    let late = shaped(&original(), json!({"jaw_width":-1.0,"cheek_depth":1.001}));
    let batch = json!({"version":1,"commands":[
        {"op":"modify_object","id":"adult_manikin","position":[0.25,0,0]},
        {"op":"modify_object","id":"adult_manikin","geometry":late["objects"][0]["geometry"]},
    ]});
    let error = active.apply_json(&batch.to_string()).unwrap_err();
    assert_eq!(error.code, "invalid_range");
    assert!(error.path.starts_with("commands[1]."));
    assert_eq!(before, active);
    #[cfg(feature = "desktop")]
    assert_eq!(
        active
            .require_no_facial_form_for_desktop()
            .unwrap_err()
            .code,
        "facial_form_scope"
    );
}

#[test]
fn r147_native_head_controls_are_independent_local_and_keep_existing_skin() {
    let source = original();
    let neutral = parse(&source).generate().unwrap().meshes.remove(0);
    for field in [
        "skull_width",
        "nose_length",
        "asymmetry",
        "smile",
        "brow_raise",
        "eye_size",
        "hair_volume",
    ] {
        let mut form = json!({"jaw_width":0,"cheek_depth":0});
        form[field] = json!(0.7);
        let desc = shaped(&source, form);
        let parsed = Scene::parse(&desc.to_string());
        assert!(parsed.is_ok(), "{field} must parse: {parsed:?}");
        let scene = parsed.unwrap();
        let generated = scene.generate().unwrap();
        let total_indices: usize = generated.meshes.iter().map(|m| m.indices.len()).sum();
        match field {
            "eye_size" => {
                assert_eq!(
                    total_indices,
                    neutral.indices.len()
                        + 36
                        + 2 * (360 + 36 + 22) * 3
                        + crate::character::lip_index_count()
                );
            }
            "hair_volume" => {
                let extra = crate::character::hair_clip_extra_triangles(
                    scene.objects[0].geometry.facial_form().unwrap(),
                ) * 3;
                assert!(
                    total_indices > neutral.indices.len() + 36
                        && total_indices <= neutral.indices.len() + 36 + extra,
                    "hair_volume indices {total_indices} outside clipped bound"
                );
            }
            _ => {
                assert_eq!(total_indices, neutral.indices.len() + 36);
            }
        }
        assert!(
            !generated.has_vertex_rgb(),
            "static CPU trace must see ordinary scalar materials"
        );
        let body = Animator::new(&scene.objects[0]).unwrap().bind_mesh();
        assert_eq!(body.indices, neutral.indices);
        let changed = body
            .vertices
            .iter()
            .zip(&neutral.vertices)
            .filter(|(a, b)| a.position != b.position)
            .count();
        assert!(changed > 4, "{field} produced no usable target");
        assert!(body
            .vertices
            .iter()
            .zip(&neutral.vertices)
            .all(|(a, b)| a.position.is_finite()
                && a.normal.is_normalized()
                && (b.position.y > 1.48 || a.position == b.position)));
        let actor = Animator::new(&scene.objects[0]).unwrap();
        for clip in [Clip::Walk, Clip::Run] {
            let frame = actor.mesh_at(clip, 0.21);
            assert_eq!(body.indices, frame.indices);
            assert!(frame
                .vertices
                .iter()
                .all(|v| v.position.is_finite() && v.normal.is_normalized()));
        }
    }
}

#[test]
fn r147_skinned_glb_has_two_independently_editable_expression_targets() {
    let form = json!({"jaw_width":0,"cheek_depth":0,"smile":0.65,"brow_raise":0.3,"eye_size":0.6,"hair_volume":0.7});
    let scene = parse(&shaped(&original(), form));
    let rig = Animator::new(&scene.objects[0]).unwrap();
    let mut bytes = vec![];
    rig.write_clip_glb(Clip::Walk, 5, &mut bytes).unwrap();
    let len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let doc: Value = serde_json::from_slice(&bytes[20..20 + len]).unwrap();
    let m = &doc["meshes"][0];
    assert_eq!(m["extras"]["targetNames"], json!(["Smile", "BrowRaise"]));
    assert_eq!(m["weights"].as_array().unwrap().len(), 2);
    let p = &m["primitives"][0];
    assert!(p["attributes"]["COLOR_0"].is_number());
    for id in 0..2 {
        let a = p["targets"][id]["POSITION"].as_u64().unwrap() as usize;
        assert_eq!(
            doc["accessors"][a]["count"].as_u64().unwrap() as usize,
            crate::character::budget().0
        );
        assert_eq!(doc["accessors"][a]["type"], "VEC3");
    }
}

#[test]
fn r147_present_numeric_or_boolean_fields_reject_null_instead_of_resetting_authorship() {
    for name in ["smile", "brow_raise"] {
        let mut f = json!({"jaw_width":0,"cheek_depth":0});
        f[name] = Value::Null;
        assert!(
            Scene::parse(&shaped(&original(), f).to_string()).is_err(),
            "unexpected null {name}"
        );
    }
    for name in ["eyes", "legs", "wings", "horns"] {
        let mut c = json!({"family":"dune_runner","seed":1,"length":1,"build":0,"limb_span":1,"tail_ratio":1});
        c[name] = Value::Null;
        assert!(
            serde_json::from_value::<crate::creature::Params>(c).is_err(),
            "unexpected null {name}"
        );
    }
}
