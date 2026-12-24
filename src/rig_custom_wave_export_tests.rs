use super::*;
use serde_json::json;

fn forearm(degrees: f32) -> Scene {
    let mut scene = Scene::parse(include_str!("../examples/human.scene.json")).unwrap();
    scene
        .apply_json(&json!({"version":1,"commands":[
            {"op":"modify_object","id":"adult_manikin","position":[1.25,0.375,-0.625]},
            {"op":"add_custom_joint","id":"adult_manikin","joint":{
                "id":"demo_forearm_leaf","profile":"stock_weighted_leaf_v1","parent":"lowerarm02.R",
                "triangle_index":7217,"barycentric":[0.48152469947719395,0.2611103980192575,0.2573649025035485],
                "radius_m":0.028,"axis":"x","angle_deg":degrees
            }}
        ]}).to_string())
        .unwrap();
    scene
}

#[test]
fn signed_and_neutral_export_validate_actual_stock_wave_grid_and_closing_key() {
    for sign in [0.0, 10.0, -10.0] {
        let scene = forearm(sign);
        let actor = scene.custom_joint_owner().unwrap();
        let skin = CustomSkin::new(actor).unwrap();
        let ready = skin.prepare_wave_export(&scene, actor).unwrap();
        assert_eq!(ready.times, animation_times(Clip::Wave, 30).unwrap());
        assert_eq!(ready.times.len(), 79);
        assert_eq!(ready.joints.len(), 164);
        assert_eq!(ready.joints[163].parent, Some(79));
        assert_eq!(ready.skin.len(), 13380);
        assert!(ready.joints.iter().all(|joint| joint.keys.len() == 79
            && joint.keys[0].rotation == joint.keys[78].rotation
            && joint.keys[0].translation == joint.keys[78].translation));
        assert_eq!(ready.joints[163].keys[78].rotation, skin.rotation());
        assert_eq!(
            ready
                .skin
                .iter()
                .filter(|s| s.joints.contains(&163))
                .count(),
            24
        );
        let mut bytes = Vec::new();
        ready.write(&mut bytes).unwrap();
        assert!(bytes.starts_with(b"glTF"));
    }
}

#[test]
fn collapsed_real_wave_face_is_a_typed_preflight_error_at_closing_key() {
    let scene = forearm(10.0);
    let actor = scene.custom_joint_owner().unwrap();
    let skin = CustomSkin::new(actor).unwrap();
    let animator = Animator::new(actor).unwrap();
    let affected = skin.wave_face_neighborhood(&animator.mesh).unwrap();
    assert_eq!(affected.iter().filter(|&&a| a).count(), 47);
    let times = animation_times(Clip::Wave, 30).unwrap();
    let (_, world) = animator.motion(Clip::Wave, times[78]);
    let mut mesh = animator.mesh.clone();
    animator.skin_from_world::<true>(&world, &mut mesh.vertices, &affected);
    let indices = *mesh
        .indices
        .as_chunks::<3>()
        .0
        .iter()
        .find(|f| {
            f.iter().any(|v| {
                skin.splits
                    .binary_search_by_key(v, |s| u32::from(s.vertex))
                    .is_ok()
            })
        })
        .unwrap();
    // The masked evaluator's actual posed face is deliberately destroyed after
    // skinning. An error must leave staging intact and identify the sampled key.
    mesh.vertices[indices[0] as usize].position = mesh.vertices[indices[1] as usize].position;
    let prior = mesh.vertices.clone();
    let e = skin
        .validate_wave_export_sample(78, &animator, &world, &mut mesh)
        .unwrap_err();
    assert_eq!(e.code, "custom_wave_export_geometry");
    assert!(e.path.starts_with("keys[78].custom_joint.triangles"), "{e}");
    assert_eq!(mesh.vertices, prior);
}
