use crate::{character, rig::Animator, scene::Scene};
use glam::Vec3;
use serde_json::{json, Value};
fn scene(form: Value) -> Scene {
    let mut s: Value = serde_json::from_str(include_str!("../examples/human.scene.json")).unwrap();
    s["objects"][0]["geometry"]["facial_form"] = form;
    Scene::parse(&s.to_string()).unwrap()
}
fn identity(body: &str, face: &str) -> Value {
    json!({"jaw_width":0,"cheek_depth":0,"identity":{"body":body,"face":face,"seed":722},"expression":"concern"})
}
#[test]
fn r148_body_and_face_axes_are_independent_and_not_uniform_scalings() {
    let get = |b, f| {
        let s = scene(identity(b, f));
        Animator::new(&s.objects[0]).unwrap().bind_mesh()
    };
    let a = get("rangy", "oval");
    let b = get("compact", "oval");
    let c = get("rangy", "angular");
    let canonical = character::form_positions(1., 0., 0., 42.).collect::<Vec<_>>();
    let mut low = [0usize; 3];
    let mut high = 0;
    for (i, p) in canonical.iter().enumerate() {
        let v = a.vertices[i].position;
        if p.y < 0.855 {
            assert_eq!(v, c.vertices[i].position);
        } else if v.distance(c.vertices[i].position) > 0.001 {
            high += 1;
        }
        for (k, (lo, hi)) in [(0.23, 0.40), (0.45, 0.58), (0.63, 0.78)]
            .into_iter()
            .enumerate()
        {
            if (lo..hi).contains(&p.y) && v.distance(b.vertices[i].position) > 0.005 {
                low[k] += 1;
            }
        }
    }
    assert!(low.iter().all(|&x| x > 80) && high > 300, "{low:?} {high}");
}
#[test]
fn r148_seeded_pores_are_real_weighted_geometry_and_held_expression_has_four_targets() {
    let mut f = identity("powerful", "round");
    f["skin_detail"] = json!({"seed":15,"density":0.95,"depth":0.75});
    let s = scene(f.clone());
    let anim = Animator::new(&s.objects[0]).unwrap();
    let m = anim.bind_mesh();
    let n = character::budget().0;
    assert!(m.vertices.len() > n + 70 && m.indices.len() > character::budget().1 * 3);
    assert_eq!((m.vertices.len() - n) % 7, 0);
    for cup in m.vertices[n..].as_chunks::<7>().0 {
        let ring = cup[..6].iter().map(|r| r.position).sum::<Vec3>() / 6.;
        let depth = (ring - cup[6].position).dot(cup[6].normal);
        assert!(depth > 0.000001 && depth < 0.0009, "{depth}");
    }
    let actor = &s.objects[0];
    let form = actor.geometry.facial_form().unwrap();
    let (base, t) = character::face_targets(
        &crate::scene::Placement::from(actor),
        form,
        [1.75, 0., 0., 42.],
    )
    .unwrap();
    assert_eq!(t.deltas.len(), 4);
    assert_eq!(t.weights.len(), 4);
    for d in &t.deltas {
        assert_eq!(d.len(), base.vertices.len());
        assert!(d.iter().filter(|v| v.position.length() > 1e-5).count() > 12);
    }
    let mut second = f;
    second["skin_detail"]["seed"] = json!(16);
    let b = scene(second);
    assert_ne!(
        m.vertices,
        Animator::new(&b.objects[0]).unwrap().bind_mesh().vertices
    );
}

#[test]
fn r148_seed_alone_resolves_body_and_face_independently_and_repeats() {
    let get = |seed| {
        let s = scene(json!({"jaw_width":0,"cheek_depth":0,"identity":{"seed":seed}}));
        Animator::new(&s.objects[0]).unwrap().bind_mesh()
    };
    let a = get(51);
    let again = get(51);
    let b = get(52);
    assert_eq!(a, again);
    for range in [0.24..0.74, 0.87..0.99] {
        assert!(
            character::form_positions(1., 0., 0., 42.)
                .enumerate()
                .filter(|(i, p)| range.contains(&p.y)
                    && a.vertices[*i].position.distance(b.vertices[*i].position) > 0.001)
                .count()
                > 150
        );
    }
}

#[test]
fn custom_eye_and_hair_colors_and_layered_hair_locks_round_trip() {
    let styled = scene(json!({
        "jaw_width": 0,
        "cheek_depth": 0,
        "eye_size": 0.72,
        "eye_color": [0.14, 0.30, 0.44],
        "hair_volume": 0.65,
        "hair_length": 0.62,
        "hair_color": [0.11, 0.055, 0.028]
    }));
    let generated = styled.generate().unwrap();
    assert!(
        !generated.has_vertex_rgb(),
        "styled head must emit ordinary scalar PBR materials"
    );
    let iris = generated
        .meshes
        .iter()
        .find(|m| (m.material.base_color.z - 0.44).abs() < 1e-4);
    assert!(iris.is_some(), "expected iris mesh with custom eye_color");
    let locks = generated
        .meshes
        .iter()
        .find(|m| (m.material.roughness - 0.44).abs() < 1e-4);
    assert!(locks.is_some(), "expected 3D layered hair locks mesh");
    let locks = locks.unwrap();
    assert!(locks
        .vertices
        .iter()
        .all(|v| v.position.is_finite() && v.normal.is_normalized()));
    assert!(
        (locks.material.base_color.x - 0.11).abs() < 1e-4,
        "locks must use custom hair_color"
    );
    // Out-of-range color rejects cleanly.
    let bad = json!({"jaw_width":0,"cheek_depth":0,"eye_color":[1.2,0.1,0.1]});
    let mut s: Value = serde_json::from_str(include_str!("../examples/human.scene.json")).unwrap();
    s["objects"][0]["geometry"]["facial_form"] = bad;
    assert_eq!(
        Scene::parse(&s.to_string()).unwrap_err().code,
        "invalid_range"
    );
    // RozzModeling Script compiles eye_color, hair color, and hair length cleanly.
    let script = r#"
        human "Alex" {
            face { eye_size: 0.7 eye_color: [0.12, 0.28, 0.42] }
            hair { volume: 0.6 length: 0.5 color: [0.1, 0.05, 0.02] }
        }
    "#;
    let compiled: Value = serde_json::from_str(&crate::script::compile(script).unwrap()).unwrap();
    let ff = &compiled["commands"][0]["object"]["geometry"]["facial_form"];
    assert_eq!(ff["eye_color"], json!([0.12, 0.28, 0.42]));
    assert_eq!(ff["hair_length"], json!(0.5));
    assert_eq!(ff["hair_color"], json!([0.1, 0.05, 0.02]));
}
