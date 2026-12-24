use super::super::{asset, Bone};
use super::*;
use crate::scene::{Scene, Vertex};
use glam::{DQuat, DVec3};

fn fixture() -> (Scene, Animator) {
    let scene = Scene::parse(include_str!("../examples/human.scene.json")).unwrap();
    let animator = Animator::new(&scene.objects[0]).unwrap();
    (scene, animator)
}

fn same(a: &Vertex, b: &Vertex) {
    let bits = |v: Vec3| v.to_array().map(f32::to_bits);
    assert_eq!(bits(a.position), bits(b.position));
    assert_eq!(bits(a.normal), bits(b.normal));
}

fn as_double(q: Quat) -> DQuat {
    DQuat::from_array(q.to_array().map(f64::from)).normalize()
}

#[test]
fn a_noncommuting_wave_pose_rotates_existing_subtree_in_sampled_local_frame() {
    let (scene, a) = fixture();
    let clip = Clip::Wave;
    let t = clip.duration() * (6.0 / 32.0);
    let request = ManualPose::parse("lowerarm01.R", "0,0,1", "15").unwrap();
    let (preview, report) = a
        .mesh_at_manual_pose(&scene.objects[0].id, clip, t, request)
        .unwrap();
    let reference = a.mesh_at(clip, t);
    assert_eq!(preview.indices, reference.indices);
    assert_eq!(preview.material, reference.material);
    assert_eq!(report.direct_weighted_vertices, 365);
    assert_eq!(report.subtree_weighted_vertices, 1941);
    let (_, world) = a.motion(clip, t);
    let target = report.joint_index;
    let pivot = world[target].p.as_dvec3();
    let joint = as_double(world[target].q);
    let parent = as_double(world[usize::from(asset().bones[target].parent)].q);
    let requested = DQuat::from_axis_angle(DVec3::Z, 15.0_f64.to_radians());
    let right = joint * requested * joint.conjugate();
    let wrong = parent * requested * parent.conjugate();
    let mut affected = [false; CAP];
    for (i, &Bone { parent, .. }) in asset().bones.iter().enumerate() {
        affected[i] = i == target || (parent != NONE && affected[usize::from(parent)]);
    }
    let (mut correct_error, mut wrong_error) = (0.0_f64, 0.0_f64);
    let mut unchanged = 0;
    for (i, inf) in asset().weights.iter().enumerate() {
        let source = a.mesh.vertices[i];
        let (mut expected, mut reversed, mut normal) = (DVec3::ZERO, DVec3::ZERO, DVec3::ZERO);
        let mut hit = false;
        for (&joint, weight) in inf.ids.iter().zip(inf.weights) {
            if weight == 0. {
                continue;
            }
            let j = usize::from(joint);
            let r = as_double(world[j].q);
            let base = world[j].p.as_dvec3() + r * (source.position - a.heads[j]).as_dvec3();
            let n = r * source.normal.as_dvec3();
            let w = f64::from(weight);
            if affected[j] {
                hit = true;
                expected += (pivot + right * (base - pivot)) * w;
                reversed += (pivot + wrong * (base - pivot)) * w;
                normal += (right * n) * w;
            } else {
                expected += base * w;
                reversed += base * w;
                normal += n * w;
            }
        }
        let v = &preview.vertices[i];
        if !hit {
            same(v, &reference.vertices[i]);
            unchanged += 1;
        }
        correct_error = correct_error.max(v.position.as_dvec3().distance(expected));
        wrong_error = wrong_error.max(v.position.as_dvec3().distance(reversed));
        assert!(
            v.normal.as_dvec3().distance(normal.normalize()) < 2e-6,
            "normal {i}"
        );
    }
    assert_eq!(unchanged, 11439);
    assert!(correct_error < 2e-6, "{correct_error}");
    assert!(wrong_error > 0.05, "{wrong_error}");
    for i in [2119, 1927, 2038, 297, 11937] {
        let p = preview.vertices[i].position;
        let n = preview.vertices[i].normal;
        eprintln!(
            "manual-ref {i} {:.9} {:.9} {:.9} {:.9} {:.9} {:.9}",
            p.x, p.y, p.z, n.x, n.y, n.z
        );
    }
    eprintln!("manual post-order oracle {correct_error:.9} m; wrong order {wrong_error:.9} m; {unchanged} vertices unchanged");
}

#[test]
fn inherited_skin_is_accepted_but_nonweighted_tongue_is_not() {
    let (s, a) = fixture();
    let clip = Clip::Jaw;
    let (preview, report) = a
        .mesh_at_manual_pose(
            &s.objects[0].id,
            clip,
            0.,
            ManualPose::parse("oris02", "1,0,0", "7").unwrap(),
        )
        .unwrap();
    assert_eq!(report.direct_weighted_vertices, 0);
    assert_eq!(report.subtree_weighted_vertices, 213);
    assert!(report.fold_check_applied);
    let before = a.mesh_at(clip, 0.);
    let changed = preview
        .vertices
        .iter()
        .zip(&before.vertices)
        .filter(|(q, p)| q.position.distance(p.position) > 0.000001)
        .count();
    assert_eq!(changed, 213);
    let result = a.mesh_at_manual_pose(
        &s.objects[0].id,
        clip,
        0.,
        ManualPose::parse("tongue03", "1,0,0", "7").unwrap(),
    );
    assert!(matches!(result,Err(e) if e.code=="joint_without_skin"));
}

#[test]
fn conservative_guard_rejects_collapsed_triangle_even_without_flipped_winding() {
    let (_, a) = fixture();
    let mut mesh = a.mesh_at(Clip::Jaw, 0.);
    let before = mesh.vertices.iter().map(|v| v.position).collect::<Vec<_>>();
    mesh.indices.truncate(3);
    let mut mask = vec![false; mesh.vertices.len()];
    let pivot = before[mesh.indices[0] as usize];
    for &id in &mesh.indices {
        let i = id as usize;
        mesh.vertices[i].position = pivot + (before[i] - pivot) * 0.05;
        mask[i] = true;
    }
    let err = check_triangles(&mesh, &before, &mask).unwrap_err();
    assert_eq!(err.code, "joint_pose_geometry");
    assert_eq!(err.path, "triangles[0]");
}

#[test]
fn saved_surface_bend_stays_in_bind_before_manual_joint_skinning() {
    let (mut scene, plain) = fixture();
    scene
        .apply_json(include_str!("../examples/human-nose.commands.json"))
        .unwrap();
    let shaped = Animator::new(&scene.objects[0]).unwrap();
    let clip = Clip::Jaw;
    let base = shaped.mesh_at(clip, 0.);
    let (manual, _) = shaped
        .mesh_at_manual_pose(
            "adult_manikin",
            clip,
            0.,
            ManualPose::parse("lowerarm01.L", "0,0,1", "15").unwrap(),
        )
        .unwrap();
    let original = plain.mesh_at(clip, 0.);
    assert!(
        base.vertices[297]
            .position
            .distance(original.vertices[297].position)
            > 0.003
    );
    same(&manual.vertices[297], &base.vertices[297]);
    assert!(
        manual.vertices[9718]
            .position
            .distance(base.vertices[9718].position)
            > 0.07
    );
}

#[test]
fn old_manual_fk_does_not_replace_or_partially_skin_an_authored_layer() {
    let scene = Scene::parse(include_str!("../examples/authored-motion.scene.json")).unwrap();
    let a = Animator::new(&scene.objects[0]).unwrap();
    for angle in ["0", "9"] {
        let pose = ManualPose::parse("lowerarm01.R", "0,0,1", angle).unwrap();
        let err = a
            .mesh_at_manual_pose("adult_manikin", Clip::Walk, 0.3, pose)
            .err()
            .unwrap();
        assert_eq!(err.code, "motion_scope");
    }
}
