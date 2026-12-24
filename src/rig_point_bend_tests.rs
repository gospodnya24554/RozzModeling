//! Real source surface witnesses, independent double-precision oracle and inherited weights.
use super::*;
use crate::scene::{Scene, Vertex};
use glam::DVec3;
use serde_json::{json, Value};

fn base() -> Scene {
    Scene::parse(include_str!("../examples/human.scene.json")).unwrap()
}
fn command(actor: &str, id: &str, anchor: Vec3, radius: f32, angle: f32) -> Value {
    json!({"op":"set_point_bend","id":actor,"controller":{"id":id,"space":"object_local_m",
        "anchor_m":anchor,"axis":[1,0,0],"radius_m":radius,"angle_deg":angle,"falloff":"quartic_sphere"}})
}
fn apply(scene: &mut Scene, cmds: &[Value]) -> Result<(), crate::scene::SceneError> {
    scene.apply_json(&json!({"version":1,"commands":cmds}).to_string())
}
fn bitvec(v: Vec3) -> [u32; 3] {
    v.to_array().map(f32::to_bits)
}
fn same(a: Vertex, b: Vertex) {
    assert_eq!(bitvec(a.position), bitvec(b.position));
    assert_eq!(bitvec(a.normal), bitvec(b.normal));
}

// Independent analytic Rodrigues map plus numerically differentiated tangent frame for normals.
fn predicted(p: DVec3, anchor: DVec3, r: f64, deg: f64) -> DVec3 {
    let d = p - anchor;
    let t = (1.0 - d.length_squared() / (r * r)).max(0.0);
    let (sin, cos) = (deg.to_radians() * t * t).sin_cos();
    anchor + DVec3::new(d.x, cos * d.y - sin * d.z, sin * d.y + cos * d.z)
}
fn predicted_normal(p: Vec3, normal: Vec3, a: Vec3, r: f32, deg: f32) -> Vec3 {
    let n = normal.as_dvec3();
    let t = n
        .cross(if n.x.abs() < 0.8 { DVec3::X } else { DVec3::Y })
        .normalize();
    let b = n.cross(t);
    let deriv = |v: DVec3| {
        predicted(p.as_dvec3() + 1e-7 * v, a.as_dvec3(), r.into(), deg.into())
            - predicted(p.as_dvec3() - 1e-7 * v, a.as_dvec3(), r.into(), deg.into())
    };
    deriv(t).cross(deriv(b)).normalize().as_vec3()
}

#[test]
fn nose_and_cheek_real_vertices_are_deformed_before_inherited_skinning() {
    let base = base();
    let original = Animator::new(&base.objects[0]).unwrap();
    let original_set = base.generate().unwrap();
    assert_eq!(original.mesh.vertices.len(), 13380);
    assert_eq!(original.mesh.indices.len() / 3, 26756);
    assert_eq!(original.joint_count(), 163);
    for (name, tri, expected_ids, radius, expected_max, expected_support) in [
        ("nose", 346, [291, 201, 200], 0.028, 0.00478, 296usize),
        (
            "cheek",
            23291,
            [11927, 11909, 11937],
            0.022,
            0.00376,
            29usize,
        ),
    ] {
        let [i, j, k] = expected_ids;
        assert_eq!(
            &original.mesh.indices[3 * tri..3 * tri + 3],
            expected_ids.as_slice()
        );
        let p = |i: u32| original.mesh.vertices[i as usize].position;
        let anchor = (p(i) + p(j) + p(k)) / 3.;
        let mut changed = base.clone();
        apply(
            &mut changed,
            &[command("adult_manikin", name, anchor, radius, -35.)],
        )
        .unwrap();
        let restored = Scene::parse(&serde_json::to_string(&changed).unwrap()).unwrap();
        let edited = Animator::new(&restored.objects[0]).unwrap();
        let stat = restored.generate().unwrap();
        assert_eq!(stat.meshes[1], original_set.meshes[1]);
        assert_eq!(edited.mesh.indices, original.mesh.indices);
        assert_eq!(edited.heads, original.heads);
        assert_eq!(edited.tails, original.tails);
        assert_eq!(edited.locals, original.locals);
        let mut count = 0;
        let mut max = 0.0_f32;
        let mut eyes = 0;
        let old_pose = original.mesh_at(Clip::Wave, 0.79);
        let new_pose = edited.mesh_at(Clip::Wave, 0.79);
        let (_, world) = original.motion(Clip::Wave, 0.79);
        for (i, (v, w)) in original
            .mesh
            .vertices
            .iter()
            .zip(&edited.mesh.vertices)
            .enumerate()
        {
            same(*w, stat.meshes[0].vertices[i]);
            let inf = asset().weights[i];
            let in_eye = inf.ids.iter().zip(inf.weights).any(|(j, w)| {
                w > 0. && matches!(asset().bones[*j as usize].name, "eye.L" | "eye.R")
            });
            if in_eye {
                eyes += 1
            }
            if v.position.distance_squared(anchor) >= radius * radius || in_eye {
                same(*v, *w);
                same(old_pose.vertices[i], new_pose.vertices[i]);
                continue;
            }
            let expected = predicted(
                v.position.as_dvec3(),
                anchor.as_dvec3(),
                radius.into(),
                -35.,
            )
            .as_vec3();
            assert!(w.position.distance(expected) < 3e-7, "{name}:{i}");
            assert!(
                w.normal
                    .distance(predicted_normal(v.position, v.normal, anchor, radius, -35.))
                    < 3e-5,
                "{name}:{i}"
            );
            let delta = w.position - v.position;
            let inherited_delta = inf
                .ids
                .iter()
                .zip(inf.weights)
                .map(|(&j, weight)| world[j as usize].q * delta * weight)
                .sum::<Vec3>();
            assert!(
                (new_pose.vertices[i].position - old_pose.vertices[i].position)
                    .distance(inherited_delta)
                    < 8e-7
            );
            if bitvec(v.position) != bitvec(w.position) {
                count += 1
            }
            max = max.max(delta.length());
        }
        eprintln!(
            "{name}: changed_positions={count} max_mm={:.4} unaffected_eye_vertices={eyes}",
            max * 1000.
        );
        assert_eq!(eyes, 80);
        assert!(
            count >= expected_support - 2 && count <= expected_support,
            "{name}: changed {count}"
        );
        assert!((max - expected_max).abs() < 0.00003, "{name}: {max}");
    }
}

#[test]
fn named_edits_are_atomic_and_zero_clear_preserve_project_and_vertices() {
    let mut scene = base();
    let orig_bytes = serde_json::to_vec(&scene).unwrap();
    let anchor = Vec3::new(0., 1.61, 0.05);
    let set = command("adult_manikin", "nose", anchor, 0.028, 0.);
    apply(&mut scene, std::slice::from_ref(&set)).unwrap();
    assert_eq!(
        scene.generate().unwrap().meshes,
        base().generate().unwrap().meshes
    );
    let before = scene.clone();
    for invalid in [
        command("studio_ground", "nose", anchor, 0.028, 1.),
        command("adult_manikin", "cheek", anchor, 0.028, 1.),
        command("adult_manikin", "nose", anchor, 0., 1.),
        command("adult_manikin", "nose", anchor, 0.028, 181.),
        json!({"op":"clear_point_bend","id":"adult_manikin","controller_id":"different"}),
        json!({"op":"clear_point_bend","id":"studio_ground","controller_id":"nose"}),
        {
            let mut c = set.clone();
            c["controller"]["axis"] = json!([0., 0., 0.]);
            c
        },
        {
            let mut c = set.clone();
            c["controller"]["space"] = json!("world");
            c
        },
        {
            let mut c = set.clone();
            c["controller"]["unknown"] = json!(42);
            c
        },
    ] {
        assert!(apply(
            &mut scene,
            &[
                json!({"op":"modify_object","id":"adult_manikin","position":[3,1,0]}),
                invalid
            ]
        )
        .is_err());
        assert_eq!(scene, before);
    }
    apply(
        &mut scene,
        &[json!({"op":"clear_point_bend","id":"adult_manikin","controller_id":"nose"})],
    )
    .unwrap();
    assert_eq!(serde_json::to_vec(&scene).unwrap(), orig_bytes);
}

#[test]
fn translated_actor_leaves_world_legacy_normals_exact_outside_local_support() {
    let mut a = base();
    let placement = Vec3::new(2.345678, 3.456789, -1.234567);
    a.objects[0].position = placement;
    let prior = a.generate().unwrap();
    let local = Animator::new(&a.objects[0]).unwrap();
    let anchor = Vec3::new(-0.00128683, 1.6081367, 0.0530749);
    let radius = 0.028;
    apply(
        &mut a,
        &[command("adult_manikin", "nose", anchor, radius, -35.)],
    )
    .unwrap();
    let post = a.generate().unwrap();
    let mut changed = 0;
    for ((v, x), y) in local
        .mesh
        .vertices
        .iter()
        .zip(&prior.meshes[0].vertices)
        .zip(&post.meshes[0].vertices)
    {
        if v.position.distance_squared(anchor) >= radius * radius {
            same(*x, *y)
        } else {
            let p = predicted(
                v.position.as_dvec3(),
                anchor.as_dvec3(),
                radius.into(),
                -35.,
            )
            .as_vec3()
                + placement;
            assert!(y.position.distance(p) < 6e-7);
            assert!(
                y.normal
                    .distance(predicted_normal(v.position, x.normal, anchor, radius, -35.))
                    < 5e-5
            );
            if x.position != y.position {
                changed += 1
            }
        }
    }
    assert!(changed > 280);
}

#[test]
fn jaw_moves_only_its_existing_weighted_subtree_and_closes_exactly() {
    let scene = base();
    let a = Animator::new(&scene.objects[0]).unwrap();
    let rig = asset();
    let pivot = a.heads[rig.jaw].as_dvec3();
    let mut lower = [false; CAP];
    for (i, node) in rig.bones.iter().enumerate() {
        lower[i] = i == rig.jaw || node.parent != NONE && lower[usize::from(node.parent)];
    }
    assert_eq!(lower.iter().filter(|&&x| x).count(), 19);
    let closed = a.mesh_at(Clip::Jaw, 0.);
    let looped = a.mesh_at(Clip::Jaw, Clip::Jaw.duration());
    for (x, y) in closed.vertices.iter().zip(looped.vertices) {
        same(*x, y);
    }
    let mut eye_count = 0;
    let mut count = 0;
    let mut max = 0.0_f32;
    for frame in [0, 2, 4, 6, 8] {
        let t = Clip::Jaw.duration() * (frame as f32 / 8.);
        let shot = a.mesh_at(Clip::Jaw, t);
        assert_eq!(closed.indices, shot.indices);
        let phase = std::f64::consts::TAU * frame as f64 / 8.;
        let theta = 7.0_f64.to_radians() * (1. - phase.cos()) * 0.5;
        let (s, c) = theta.sin_cos();
        let rotate = |p: DVec3| DVec3::new(p.x, c * p.y - s * p.z, s * p.y + c * p.z);
        for (i, ((v0, v1), skin)) in closed
            .vertices
            .iter()
            .zip(&shot.vertices)
            .zip(&rig.weights)
            .enumerate()
        {
            let weight = skin
                .ids
                .iter()
                .zip(skin.weights)
                .filter(|(&joint, _)| lower[usize::from(joint)])
                .map(|(_, w)| f64::from(w))
                .sum::<f64>();
            let eye = skin.ids.iter().zip(skin.weights).any(|(&joint, w)| {
                w > 0. && matches!(rig.bones[usize::from(joint)].name, "eye.L" | "eye.R")
            });
            if weight == 0. {
                same(*v0, *v1);
            }
            if eye {
                assert_eq!(weight, 0.);
            }
            let bind = a.mesh.vertices[i];
            let position = bind.position.as_dvec3();
            let normal = bind.normal.as_dvec3();
            let expected = position + (pivot + rotate(position - pivot) - position) * weight;
            let expected_n = (normal + (rotate(normal) - normal) * weight).normalize();
            assert!(
                v1.position.as_dvec3().distance(expected) < 8e-7,
                "{frame}/{i}"
            );
            assert!(
                v1.normal.as_dvec3().distance(expected_n) < 1e-6,
                "{frame}/{i}"
            );
            if frame == 4 {
                eye_count += usize::from(eye);
                count += usize::from(bitvec(v0.position) != bitvec(v1.position));
                max = max.max(v0.position.distance(v1.position));
            }
        }
        for i in [474, 493, 5337, 297, 11937] {
            let Vertex {
                position: p,
                normal: n,
            } = shot.vertices[i];
            eprintln!(
                "jaw-ref {frame} {i} {:.9} {:.9} {:.9} {:.9} {:.9} {:.9}",
                p.x, p.y, p.z, n.x, n.y, n.z
            );
        }
        for &t in shot.indices.as_chunks::<3>().0 {
            let [p, q, r] = t.map(|i| shot.vertices[i as usize].position);
            let [u, v, w] = t.map(|i| closed.vertices[i as usize].position);
            let d = (q - p).cross(r - p);
            assert!(d.length_squared() > 0. && d.dot((v - u).cross(w - u)) > 0.);
        }
    }
    assert_eq!(count, 831);
    assert_eq!(eye_count, 80);
    assert!((0.0123..0.0125).contains(&max), "{max}");
    eprintln!(
        "jaw bind max displacement {:.4} mm, {count} moved, {eye_count} eyes held",
        max * 1000.
    );
}

#[test]
fn surface_tutorial_fields_place_a_bend_without_moving_eye_or_outside_vertices() {
    // Third-party coaches should be able to copy the numeric metadata directly into
    // set_point_bend; it is actor-local, not the chosen character's world position.
    for (params, expected_supports) in [
        ((1.76, 0.12, 0.16, 38.), [296, 29]),
        ((2.05, 0.8, -0.55, 64.), [293, 29]),
    ] {
        let mut model = base();
        model.objects[0].position = Vec3::new(23.4, -0.17, 3.23);
        let Geometry::Human {
            height,
            build,
            shoulder_width,
            age,
            ..
        } = &mut model.objects[0].geometry
        else {
            panic!("expected direct human");
        };
        (*height, *build, *shoulder_width, *age) = params;

        let neutral = Animator::new(&model.objects[0]).unwrap();
        let report =
            serde_json::to_value(inspect_scene(&model, Some("adult_manikin")).unwrap()).unwrap();
        let guide = &report["point_bend"]["surface_placement"];
        let samples = guide["samples"].as_array().unwrap();
        assert_eq!(samples.len(), 2);
        for (sample, expected_support) in samples.iter().zip(expected_supports) {
            let anchor: Vec3 = serde_json::from_value(sample["anchor_m"].clone()).unwrap();
            let radius = sample["example_radius_m"].as_f64().unwrap() as f32;
            let ti = sample["triangle_index"].as_u64().unwrap() as usize * 3;
            let i = &neutral.mesh.indices[ti..ti + 3];
            assert_eq!(sample["vertex_indices"], json!(i));
            let vertex = |k: usize| neutral.mesh.vertices[i[k] as usize].position;
            assert_eq!(
                bitvec(anchor),
                bitvec((vertex(0) + vertex(1) + vertex(2)) / 3.)
            );

            let mut copy = model.clone();
            apply(
                &mut copy,
                &[command(
                    "adult_manikin",
                    "demonstration",
                    anchor,
                    radius,
                    -35.,
                )],
            )
            .unwrap();
            let bent = Animator::new(&copy.objects[0]).unwrap();
            assert_eq!(bent.mesh.indices, neutral.mesh.indices);
            let mut support = 0;
            let mut ocular_count = 0;
            let mut max = 0.0_f32;
            for (k, (&stock, &edited)) in neutral
                .mesh
                .vertices
                .iter()
                .zip(&bent.mesh.vertices)
                .enumerate()
            {
                let weights = asset().weights[k];
                let ocular = weights.ids.iter().zip(weights.weights).any(|(i, w)| {
                    w > 0. && matches!(asset().bones[*i as usize].name, "eye.L" | "eye.R")
                });
                ocular_count += usize::from(ocular);
                if stock.position.distance_squared(anchor) < radius * radius {
                    assert!(!ocular, "eye vertex inside the tutorial sphere: {k}");
                    max = max.max(stock.position.distance(edited.position));
                    support += 1;
                } else {
                    same(stock, edited);
                }
            }
            assert_eq!((support, ocular_count), (expected_support, 80));
            assert!(max > 0.001, "the sample really moves the requested surface");
        }
    }
}
