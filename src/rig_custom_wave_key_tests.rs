use super::*;
use serde_json::json;
use std::io::{BufWriter, Write};

const ACTOR: &str = "adult_manikin";
const JOINT: &str = "demo_forearm_leaf";

fn apply(scene: &mut Scene, op: serde_json::Value) {
    scene
        .apply_json(&json!({"version":1,"commands":[op]}).to_string())
        .unwrap();
}

#[test]
fn wave_key_preview_neutral_tracks_native_wave_and_signed_offsets_keep_outside_exact() {
    let mut scene = Scene::parse(include_str!("../examples/human.scene.json")).unwrap();
    scene.objects[0].position = Vec3::new(1.25, 0.375, -0.625);
    apply(
        &mut scene,
        json!({"op":"duplicate_object","id":ACTOR,"new_id":"bystander","position":[-1,0,0]}),
    );
    let key = 19;
    let t = animation_times(Clip::Wave, 30).unwrap()[key];
    assert_eq!(t, 0.633_333_3_f32);
    let mut reference = scene.generate_excluding(&[ACTOR]).unwrap();
    reference.meshes.push(
        Animator::new(&scene.objects[0])
            .unwrap()
            .mesh_at(Clip::Wave, t),
    );
    apply(
        &mut scene,
        json!({"op":"add_custom_joint","id":ACTOR,"joint":{
            "id":JOINT,"profile":"stock_weighted_leaf_v1","parent":"lowerarm02.R",
            "triangle_index":7217,"barycentric":[0.48152469947719395,0.2611103980192575,0.2573649025035485],
            "radius_m":0.028,"axis":"x","angle_deg":0
        }}),
    );
    let mut dump = std::env::var_os("ROZZ_TEST_WAVE_KEY_CPU")
        .map(|file| BufWriter::new(std::fs::File::create_new(file).unwrap()));
    let reference_mesh = reference.meshes.last().unwrap();
    // A deliberately collapsed face in this same posed reference must not
    // be accepted by the Wave-specific guard.
    let face = &reference_mesh.indices[0..3];
    let collapsed = [(face[0] as u16, reference_mesh.vertices[face[1] as usize])];
    let e = check_wave_faces(reference_mesh, &collapsed).unwrap_err();
    assert_eq!(e.code, "custom_wave_preview_geometry");
    assert_eq!(e.path, "custom_joint.triangles[0]");
    let mut write = |vertices: &[Vertex]| {
        if let Some(out) = &mut dump {
            for v in vertices {
                for value in v.position.to_array().into_iter().chain(v.normal.to_array()) {
                    out.write_all(&value.to_le_bytes()).unwrap();
                }
            }
            out.flush().unwrap();
        }
    };
    write(&reference_mesh.vertices);
    let mut positive = None;
    for angle in [0, 10, -10] {
        apply(
            &mut scene,
            json!({"op":"set_custom_joint_angle","id":ACTOR,"joint_id":JOINT,"angle_deg":angle}),
        );
        let actor = &scene.objects[0];
        let skin = CustomSkin::new(actor).unwrap();
        let (world, sample) = skin.preview_wave_key(&scene, actor, key as u32).unwrap();
        assert_eq!(sample.seconds, t);
        assert_eq!(sample.key, key as u32);
        let mesh = world.meshes.last().unwrap();
        write(&mesh.vertices);
        assert_eq!(
            &world.meshes[..world.meshes.len() - 1],
            &reference.meshes[..reference.meshes.len() - 1],
        );
        assert_eq!(mesh.indices, reference_mesh.indices);
        if angle == 0 {
            assert_eq!(mesh.vertices, reference_mesh.vertices);
        } else {
            let mut moved = 0;
            let mut peak: f32 = 0.;
            for (n, (deformed, bind)) in mesh
                .vertices
                .iter()
                .zip(&reference_mesh.vertices)
                .enumerate()
            {
                if skin
                    .splits
                    .binary_search_by_key(&(n as u16), |s| s.vertex)
                    .is_ok()
                {
                    assert!(deformed.normal.is_finite());
                    assert!((deformed.normal.length_squared() - 1.).abs() < 2e-6);
                    peak = peak.max(deformed.position.distance(bind.position));
                    moved += usize::from(deformed.position != bind.position);
                } else {
                    assert_eq!(deformed, bind);
                }
            }
            assert_eq!(moved, 24);
            assert!((0.0006..0.0007).contains(&peak), "{peak}");
            if angle == 10 {
                positive = Some(mesh.vertices.clone());
            } else {
                assert_ne!(positive.take().unwrap(), mesh.vertices);
            }
        }
    }
}
