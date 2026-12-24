use super::*;
use serde_json::json;
use std::io::{BufWriter, Write};

fn dump_vertices(out: &mut impl Write, mesh: &crate::scene::Mesh) {
    for v in &mesh.vertices {
        for value in v.position.to_array().into_iter().chain(v.normal.to_array()) {
            out.write_all(&value.to_le_bytes()).unwrap();
        }
    }
}

fn translate() -> Scene {
    let mut scene = Scene::parse(include_str!("../examples/human.scene.json")).unwrap();
    scene.objects[0].position = Vec3::new(1.25, 0.375, -0.625);
    scene
}

fn add(radius: f64) -> serde_json::Value {
    json!({"op":"add_custom_joint","id":"adult_manikin","joint":{
        "id":"nose_tip_demo","profile":"stock_nose_v1","parent":"head","triangle_index":346,
        "barycentric":[1.0/3.0,1.0/3.0,1.0/3.0],"radius_m":radius,"axis":"x","angle_deg":10
    }})
}

fn command(op: serde_json::Value) -> String {
    json!({"version":1,"commands":[op]}).to_string()
}

#[test]
fn transfers_only_parent_weight_and_only_applies_on_the_intended_actor() {
    let mut scene = translate();
    scene
        .apply_json(&command(json!({
            "op":"duplicate_object","id":"adult_manikin","new_id":"bystander","position":[-1,0,0]
        })))
        .unwrap();
    let plain = scene.generate().unwrap();
    let legacy = serde_json::to_string(&scene).unwrap();
    scene.apply_json(&command(add(0.018))).unwrap();
    let mut reopened = Scene::parse(&serde_json::to_string(&scene).unwrap()).unwrap();
    assert_eq!(scene, reopened);
    let actor = &reopened.objects[0];
    let skin = CustomSkin::new(actor).unwrap();
    let staged = skin.preview(&reopened, actor).unwrap();
    let mut dump = std::env::var_os("ROZZ_TEST_CUSTOM_NOSE_CPU")
        .map(|path| BufWriter::new(std::fs::File::create_new(path).unwrap()));
    if let Some(out) = &mut dump {
        dump_vertices(out, &staged.meshes[0]);
    }
    assert_eq!(skin.splits.len(), 74);
    assert_eq!(skin.splits.iter().map(|s| s.taken).max(), Some(49177));
    assert_eq!(&staged.meshes[1..], &plain.meshes[1..]);
    assert_eq!(staged.meshes[0].indices, plain.meshes[0].indices);
    let mut pmax = 0.0_f32;
    for (i, (new, old)) in staged.meshes[0]
        .vertices
        .iter()
        .zip(&plain.meshes[0].vertices)
        .enumerate()
    {
        if let Ok(s) = skin.splits.binary_search_by_key(&(i as u16), |s| s.vertex) {
            let split = skin.splits[s];
            let (head, child) = split.fractions();
            assert_eq!(
                f64::from(head) + f64::from(child),
                f64::from(unit_weight(split.donor_units))
            );
            assert_eq!((f64::from(child) * 65535.).round() as u16, split.taken);
            assert_eq!(
                (f64::from(head) * 65535.).round() as u16,
                split.donor_units - split.taken
            );
            pmax = pmax.max(new.position.distance(old.position));
        } else {
            assert_eq!(new, old);
        }
    }
    assert!((0.0007..=0.0008).contains(&pmax), "{pmax}");
    reopened
        .apply_json(&command(json!({"op":"set_custom_joint_angle","id":"adult_manikin","joint_id":"nose_tip_demo","angle_deg":-10})))
        .unwrap();
    let actor = reopened.custom_joint_owner().unwrap();
    let negative = CustomSkin::new(actor)
        .unwrap()
        .preview(&reopened, actor)
        .unwrap();
    assert_ne!(staged.meshes[0].vertices, negative.meshes[0].vertices);
    if let Some(out) = &mut dump {
        dump_vertices(out, &negative.meshes[0]);
        out.flush().unwrap();
    }
    reopened.apply_json(&command(json!({"op":"set_custom_joint_angle","id":"adult_manikin","joint_id":"nose_tip_demo","angle_deg":0}))).unwrap();
    let actor = reopened.custom_joint_owner().unwrap();
    let neutral = CustomSkin::new(actor)
        .unwrap()
        .preview(&reopened, actor)
        .unwrap();
    assert_eq!(neutral.meshes, plain.meshes);
    reopened
        .apply_json(&command(
            json!({"op":"clear_custom_joint","id":"adult_manikin","joint_id":"nose_tip_demo"}),
        ))
        .unwrap();
    assert_eq!(serde_json::to_string(&reopened).unwrap(), legacy);
}

#[test]
fn a_required_fifth_influence_is_rejected_without_partial_edits() {
    let mut scene = translate();
    let original = scene.clone();
    for r in [0.022, 0.028] {
        let draft = json!({"version":1,"commands":[
            {"op":"modify_object","id":"studio_ground","position":[1,0,0]},
            add(r),
        ]});
        let e = scene.apply_json(&draft.to_string()).unwrap_err();
        assert_eq!(e.code, "custom_joint_weight_budget");
        assert!(e.message.contains("fifth"), "{e:?}");
        assert_eq!(scene, original);
    }
    scene.apply_json(&command(add(0.018))).unwrap();
    let before = scene.clone();
    let e = scene.apply_json(&command(json!({"op":"set_custom_joint_angle","id":"adult_manikin","joint_id":"wrong","angle_deg":0}))).unwrap_err();
    assert_eq!(e.code, "unknown_custom_joint");
    assert_eq!(scene, before);
    let e = scene.apply_json(&command(json!({"op":"set_custom_joint_angle","id":"adult_manikin","joint_id":"nose_tip_demo","angle_deg":10.01}))).unwrap_err();
    assert_eq!(e.code, "invalid_custom_joint");
    assert_eq!(scene, before);
}

#[test]
fn stock_weighted_leaf_right_forearm_keeps_exact_non_donor_support_and_rollback() {
    let armpose = |radius, angle| {
        json!({"op":"add_custom_joint","id":"adult_manikin","joint":{
            "id":"demo_forearm_leaf","profile":"stock_weighted_leaf_v1","parent":"lowerarm02.R",
            "triangle_index":7217,"barycentric":[0.48152469947719395,0.2611103980192575,0.2573649025035485],
            "radius_m":radius,"axis":"x","angle_deg":angle
        }})
    };
    let mut scene = translate();
    let prior = serde_json::to_string(&scene).unwrap();
    let neutral = scene.generate().unwrap();
    let error = scene.apply_json(&command(armpose(0.012, 10))).unwrap_err();
    assert_eq!(error.code, "custom_joint_support");
    assert_eq!(serde_json::to_string(&scene).unwrap(), prior);
    scene.apply_json(&command(armpose(0.028, 10))).unwrap();
    let mut dump = std::env::var_os("ROZZ_TEST_STOCK_WEIGHTED_LEAF_CPU")
        .map(|path| BufWriter::new(std::fs::File::create_new(path).unwrap()));
    for signed in [10, -10, 0] {
        scene
            .apply_json(&command(
                json!({"op":"set_custom_joint_angle","id":"adult_manikin",
            "joint_id":"demo_forearm_leaf","angle_deg":signed}),
            ))
            .unwrap();
        let actor = &scene.objects[0];
        let skin = CustomSkin::new(actor).unwrap();
        assert_eq!(skin.parent_index(), 79);
        assert_eq!(skin.splits.len(), 24);
        assert_eq!(skin.splits.iter().map(|s| s.taken).max(), Some(31502));
        let changed = skin.preview(&scene, actor).unwrap();
        assert_eq!(changed.meshes[1..], neutral.meshes[1..]);
        assert_eq!(changed.meshes[0].indices, neutral.meshes[0].indices);
        if signed == 0 {
            assert_eq!(changed.meshes, neutral.meshes);
            continue;
        }
        let mut peak = 0.0_f32;
        for (i, (a, b)) in changed.meshes[0]
            .vertices
            .iter()
            .zip(&neutral.meshes[0].vertices)
            .enumerate()
        {
            if let Ok(j) = skin.splits.binary_search_by_key(&(i as u16), |s| s.vertex) {
                let s = skin.splits[j];
                let raw = rows()[i];
                assert_eq!(raw[s.donor_slot], 79);
                let (keep, take) = s.fractions();
                assert_eq!(
                    f64::from(keep) + f64::from(take),
                    f64::from(unit_weight(s.donor_units))
                );
                assert!(a.normal.is_finite() && (a.normal.length_squared() - 1.).abs() < 2e-6);
                peak = peak.max(a.position.distance(b.position));
            } else {
                assert_eq!(a, b);
            }
        }
        assert!((0.0006..0.0007).contains(&peak), "{peak}");
        if let Some(out) = &mut dump {
            dump_vertices(out, &changed.meshes[0]);
            out.flush().unwrap();
        }
    }
    scene
        .apply_json(&command(
            json!({"op":"clear_custom_joint","id":"adult_manikin",
        "joint_id":"demo_forearm_leaf"}),
        ))
        .unwrap();
    assert_eq!(serde_json::to_string(&scene).unwrap(), prior);
}
