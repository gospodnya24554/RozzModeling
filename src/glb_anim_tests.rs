use super::*;
use crate::scene::{Material, Vertex};
use serde_json::{json, Value};

fn fixture() -> (Mesh, Vec<SkinVertex>, Vec<Joint>) {
    let mesh = Mesh {
        double_sided: false,
        vertex_rgb: None,
        normal_paint: None,
        metallic_roughness: None,
        paint: None,
        uv: Vec::new(),
        vertices: [[0., 1., 0.], [1., 1., 0.], [0., 2., 0.]]
            .map(|p| Vertex {
                position: Vec3::from_array(p),
                normal: Vec3::Z,
            })
            .to_vec(),
        indices: vec![0, 1, 2],
        material: Material {
            base_color: Vec3::new(0.25, 0.5, 0.75),
            metallic: 0.125,
            roughness: 0.625,
        },
    };
    let skin = vec![
        SkinVertex {
            joints: [1, 0, 0, 0],
            weights: [1., 0., 0., 0.],
        },
        SkinVertex {
            joints: [0, 1, 999, 999],
            weights: [3., 1., 0., 0.],
        },
        SkinVertex {
            joints: [0, 0, 0, 0],
            weights: [1., 0., 0., 0.],
        },
    ];
    let joints = vec![
        Joint {
            name: "Pivot".into(),
            parent: Some(1),
            translation: Vec3::Y,
            rotation: Quat::IDENTITY,
            inverse_bind: Mat4::from_translation(-Vec3::Y),
            keys: [0., 0.25, 0.5]
                .map(|turn| Key {
                    translation: Vec3::Y,
                    rotation: Quat::from_rotation_z(turn * std::f32::consts::PI),
                })
                .to_vec(),
        },
        Joint {
            name: "Root".into(),
            parent: None,
            translation: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            inverse_bind: Mat4::IDENTITY,
            keys: [0., 1., 2.]
                .map(|x| Key {
                    translation: Vec3::X * x,
                    rotation: Quat::IDENTITY,
                })
                .to_vec(),
        },
    ];
    (mesh, skin, joints)
}

fn word(bytes: &[u8], at: usize) -> usize {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize
}

fn index(value: &Value) -> usize {
    value.as_u64().unwrap() as usize
}

struct Asset<'a> {
    json: Value,
    bin: &'a [u8],
}

impl<'a> Asset<'a> {
    fn read(bytes: &'a [u8]) -> Self {
        assert_eq!(&bytes[..8], b"glTF\x02\0\0\0");
        assert_eq!(word(bytes, 8), bytes.len());
        let end = 20 + word(bytes, 12);
        assert!(end.is_multiple_of(4));
        assert_eq!(&bytes[16..20], b"JSON");
        assert_eq!(&bytes[end + 4..end + 8], b"BIN\0");
        let bin = &bytes[end + 8..];
        assert_eq!(word(bytes, end), bin.len());
        assert!(bin.len().is_multiple_of(4));
        let json: Value = serde_json::from_slice(&bytes[20..end]).unwrap();
        assert_eq!(json["buffers"][0]["byteLength"], bin.len());
        for view in json["bufferViews"].as_array().unwrap() {
            let start = index(&view["byteOffset"]);
            assert!(start.is_multiple_of(4));
            assert!(start + index(&view["byteLength"]) <= bin.len());
        }
        Self { json, bin }
    }

    fn element(&self, accessor: usize, i: usize, width: usize) -> &[u8] {
        let a = &self.json["accessors"][accessor];
        assert!(i < index(&a["count"]));
        let view = &self.json["bufferViews"][index(&a["bufferView"])];
        let start = index(&view["byteOffset"])
            + a["byteOffset"].as_u64().unwrap_or_default() as usize
            + i * view["byteStride"].as_u64().map_or(width, |v| v as usize);
        &self.bin[start..start + width]
    }

    fn floats<const N: usize>(&self, acc: usize, i: usize) -> [f32; N] {
        let b = self.element(acc, i, N * 4);
        std::array::from_fn(|i| f32::from_bits(word(b, i * 4) as u32))
    }

    fn matrix(&self, joint: usize) -> Mat4 {
        Mat4::from_cols_array(
            &self.floats(index(&self.json["skins"][0]["inverseBindMatrices"]), joint),
        )
    }

    fn local(&self, node: usize, frame: usize) -> Mat4 {
        let bind = &self.json["nodes"][node];
        let mut t = Vec3::from_array(serde_json::from_value(bind["translation"].clone()).unwrap());
        let mut r = Quat::from_array(serde_json::from_value(bind["rotation"].clone()).unwrap());
        let anim = &self.json["animations"][0];
        for channel in anim["channels"].as_array().unwrap() {
            let target = &channel["target"];
            if target["node"] != node {
                continue;
            }
            let sampler = &anim["samplers"][index(&channel["sampler"])];
            assert_eq!(sampler["interpolation"], "LINEAR");
            let data = index(&sampler["output"]);
            match target["path"].as_str().unwrap() {
                "translation" => t = Vec3::from_array(self.floats(data, frame)),
                "rotation" => r = Quat::from_array(self.floats(data, frame)),
                _ => panic!("unexpected target {target}"),
            }
        }
        Mat4::from_rotation_translation(r, t)
    }

    fn replay(&self, vertex: usize, frame: usize) -> Vec3 {
        let root = index(&self.json["skins"][0]["skeleton"]);
        let child = index(&self.json["nodes"][root]["children"][0]);
        let listed = &self.json["skins"][0]["joints"];
        assert_eq!(listed[0], child);
        assert_eq!(listed[1], root);
        let poses = [
            self.local(root, frame) * self.local(child, frame) * self.matrix(0),
            self.local(root, frame) * self.matrix(1),
        ];
        let attrs = &self.json["meshes"][0]["primitives"][0]["attributes"];
        let ids = self.element(index(&attrs["JOINTS_0"]), vertex, 8);
        let weights = self.floats::<4>(index(&attrs["WEIGHTS_0"]), vertex);
        let p = Vec3::from_array(self.floats(index(&attrs["POSITION"]), vertex));
        assert!((weights.iter().sum::<f32>() - 1.).abs() < 1e-7);
        ids.as_chunks::<2>()
            .0
            .iter()
            .zip(weights)
            .map(|(&id, w)| poses[u16::from_le_bytes(id) as usize].transform_point3(p) * w)
            .sum()
    }
}

#[test]
fn exported_tracks_replay_bind_shape_and_skinned_world_vertices() {
    let (mesh, skin, joints) = fixture();
    let data = SkeletonExport {
        mesh: &mesh,
        origin: Vec3::ZERO,
        skin: &skin,
        joints: &joints,
        times: &[0., 0.5, 1.],
        clip_name: "Turn",
    };
    let mut bytes = Vec::new();
    write_glb(&data, &mut bytes).unwrap();
    let asset = Asset::read(&bytes);
    let skin_node = index(&asset.json["scenes"][0]["nodes"][0]);
    assert_eq!(asset.json["nodes"][skin_node]["mesh"], 0);
    assert_eq!(asset.json["nodes"][skin_node]["skin"], 0);
    assert_eq!(asset.json["animations"][0]["name"], "Turn");
    let time = index(&asset.json["animations"][0]["samplers"][0]["input"]);
    assert_eq!(asset.json["accessors"][time]["min"], json!([0.]));
    assert_eq!(asset.json["accessors"][time]["max"], json!([1.]));
    for (frame, t) in [0., 0.5, 1.].into_iter().enumerate() {
        assert_eq!(asset.floats::<1>(time, frame)[0], t);
    }
    let pbr = &asset.json["materials"][0]["pbrMetallicRoughness"];
    assert_eq!(pbr["baseColorFactor"], json!([0.25, 0.5, 0.75, 1.]));
    assert_eq!(pbr["roughnessFactor"], 0.625);
    assert_eq!(pbr["metallicFactor"], 0.125);
    let pos = [
        Vec3::new(2., 1., 0.),
        Vec3::new(2.25, 1.75, 0.),
        Vec3::new(1., 1., 0.),
    ];
    for (i, &p) in pos.iter().enumerate() {
        assert!(asset
            .replay(i, 0)
            .abs_diff_eq(mesh.vertices[i].position, 1e-6));
        assert!(asset.replay(i, 2).abs_diff_eq(p, 1e-6));
    }
}

#[test]
fn real_translated_humanoid_replays_the_same_pose_as_the_cpu_skinner() {
    use crate::{
        rig::{Animator, Clip},
        scene::{Geometry, Object},
    };
    let actor = Object {
        double_sided: false,
        normal_texture: None,
        metallic_roughness_texture: None,
        base_color_texture: None,
        id: "translated".into(),
        position: Vec3::new(3.0, 0.7, -2.0),
        material: fixture().0.material,
        geometry: Geometry::Human {
            height: 1.86,
            build: 0.2,
            shoulder_width: 0.1,
            age: 41.,
            point_bend: None,
            joint_pose: None,
            custom_joint: None,
            motion: None,
            facial_form: Default::default(),
        },
    };
    let animator = Animator::new(&actor).unwrap();
    let mut glb = Vec::new();
    animator.write_clip_glb(Clip::Wave, 12, &mut glb).unwrap();
    let asset = Asset::read(&glb);
    let skin = &asset.json["skins"][0];
    let nodes = asset.json["nodes"].as_array().unwrap();
    let joints = skin["joints"].as_array().unwrap();
    let input = index(&asset.json["animations"][0]["samplers"][0]["input"]);
    let frame = index(&asset.json["accessors"][input]["count"]) / 3;
    let time = asset.floats::<1>(input, frame)[0];
    let pose = animator.mesh_at(Clip::Wave, time);
    let mut global = vec![Mat4::IDENTITY; nodes.len()];
    let mut todo = vec![(index(&skin["skeleton"]), Mat4::IDENTITY)];
    while let Some((node, parent)) = todo.pop() {
        global[node] = parent * asset.local(node, frame);
        if let Some(children) = nodes[node]["children"].as_array() {
            todo.extend(children.iter().map(|j| (index(j), global[node])));
        }
    }
    let palette: Vec<_> = joints
        .iter()
        .enumerate()
        .map(|(id, j)| global[index(j)] * asset.matrix(id))
        .collect();
    let attributes = &asset.json["meshes"][0]["primitives"][0]["attributes"];
    let mut difference = 0.0f32;
    for (i, vertex) in pose.vertices.iter().enumerate() {
        let ids = asset.element(index(&attributes["JOINTS_0"]), i, 8);
        let weights = asset.floats::<4>(index(&attributes["WEIGHTS_0"]), i);
        let p0 = Vec3::from_array(asset.floats(index(&attributes["POSITION"]), i));
        let n0 = Vec3::from_array(asset.floats(index(&attributes["NORMAL"]), i));
        let mut p = Vec3::ZERO;
        let mut n = Vec3::ZERO;
        for (&joint, weight) in ids.as_chunks::<2>().0.iter().zip(weights) {
            let m = palette[usize::from(u16::from_le_bytes(joint))];
            p += m.transform_point3(p0) * weight;
            n += m.transform_vector3(n0) * weight;
        }
        difference = difference.max(p.distance(p0));
        assert!(p.abs_diff_eq(vertex.position, 2e-5));
        assert!(n.normalize().abs_diff_eq(vertex.normal, 2e-5));
    }
    assert!(
        difference > 0.1,
        "clip should visibly pose the original mesh"
    );
}

#[test]
fn malformed_skin_animation_hierarchy_and_bind_are_rejected_before_any_write() {
    type Malform = fn(&mut Vec<SkinVertex>, &mut Vec<Joint>, &mut [f32; 3]);
    let bad: &[Malform] = &[
        |s, _, _| {
            s.pop();
        },
        |s, _, _| s[1].joints[1] = s[1].joints[0],
        |s, _, _| s[0].joints[0] = 9,
        |s, _, _| s[0].weights = [0.; 4],
        |s, _, _| s[2].weights[1] = f32::NEG_INFINITY,
        |_, j, _| j[0].inverse_bind = Mat4::IDENTITY,
        |_, j, _| j[1].parent = Some(0),
        |_, j, _| j[0].parent = Some(0),
        |_, j, _| {
            j[1].keys.pop();
        },
        |_, j, _| j[0].keys[2].rotation = Quat::from_xyzw(0., 0., 0., 2.),
        |_, j, _| j[0].keys[2].translation.x = f32::NAN,
        |_, _, ts| ts[2] = ts[1],
        |_, _, ts| ts[1] = 0.25,
    ];
    for edit in bad {
        let (mesh, mut skin, mut joints) = fixture();
        let mut times = [0., 0.5, 1.];
        edit(&mut skin, &mut joints, &mut times);
        let data = SkeletonExport {
            mesh: &mesh,
            origin: Vec3::ZERO,
            skin: &skin,
            joints: &joints,
            times: &times,
            clip_name: "Turn",
        };
        let mut bytes = Vec::new();
        let err = write_glb(&data, &mut bytes).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert!(bytes.is_empty());
    }
}

#[test]
fn short_sink_reports_error_instead_of_success() {
    let (mesh, skin, joints) = fixture();
    let data = SkeletonExport {
        mesh: &mesh,
        origin: Vec3::ZERO,
        skin: &skin,
        joints: &joints,
        times: &[0., 0.5, 1.],
        clip_name: "Turn",
    };
    let mut bytes = [0; 64];
    assert_eq!(
        write_glb(&data, &mut bytes[..]).unwrap_err().kind(),
        io::ErrorKind::WriteZero
    );
}

#[test]
fn lowest_frame_rate_run_retains_motion_instead_of_repeating_loop_endpoints() {
    use crate::{
        rig::{Animator, Clip},
        scene::{Geometry, Object},
    };
    let actor = Object {
        double_sided: false,
        normal_texture: None,
        metallic_roughness_texture: None,
        base_color_texture: None,
        id: "runner".into(),
        position: Vec3::ZERO,
        material: fixture().0.material,
        geometry: Geometry::Human {
            height: 1.8,
            build: 0.,
            shoulder_width: 0.,
            age: 42.,
            point_bend: None,
            joint_pose: None,
            custom_joint: None,
            motion: None,
            facial_form: Default::default(),
        },
    };
    let mut glb = Vec::new();
    Animator::new(&actor)
        .unwrap()
        .write_clip_glb(Clip::Run, 1, &mut glb)
        .unwrap();
    let asset = Asset::read(&glb);
    let animation = &asset.json["animations"][0];
    let varying = animation["channels"]
        .as_array()
        .unwrap()
        .iter()
        .any(|channel| {
            let sampler = &animation["samplers"][index(&channel["sampler"])];
            let acc = index(&sampler["output"]);
            let n = index(&asset.json["accessors"][acc]["count"]);
            let width = if channel["target"]["path"] == "rotation" {
                16
            } else {
                12
            };
            (1..n).any(|i| asset.element(acc, 0, width) != asset.element(acc, i, width))
        });
    assert!(
        varying,
        "a low requested sample rate must not freeze the entire run"
    );
}

#[test]
fn omits_tracks_identical_to_bind_pose_but_keeps_constant_offsets() {
    let (mesh, skin, mut joints) = fixture();
    for key in &mut joints[0].keys {
        key.translation = Vec3::Y * 1.25;
    }
    let data = SkeletonExport {
        mesh: &mesh,
        origin: Vec3::ZERO,
        skin: &skin,
        joints: &joints,
        times: &[0., 0.5, 1.],
        clip_name: "Offset",
    };
    let mut bytes = Vec::new();
    write_glb(&data, &mut bytes).unwrap();
    let asset = Asset::read(&bytes);
    let channels = asset.json["animations"][0]["channels"].as_array().unwrap();
    assert!(!channels
        .iter()
        .any(|c| c["target"]["node"] == 2 && c["target"]["path"] == "rotation"));
    assert!(channels
        .iter()
        .any(|c| c["target"]["node"] == 1 && c["target"]["path"] == "translation"));
    assert_eq!(asset.local(1, 2).w_axis.truncate(), Vec3::Y * 1.25);
}

#[test]
fn far_translated_actor_keeps_fine_bind_geometry_and_world_placement() {
    use crate::{
        rig::{Animator, Clip},
        scene::{Geometry, Object},
    };
    let actor = Object {
        double_sided: false,
        normal_texture: None,
        metallic_roughness_texture: None,
        base_color_texture: None,
        id: "distant".into(),
        position: Vec3::new(2048., 1024., -2048.),
        material: fixture().0.material,
        geometry: Geometry::Human {
            height: 0.9,
            build: -1.,
            shoulder_width: -1.,
            age: 18.,
            point_bend: None,
            joint_pose: None,
            custom_joint: None,
            motion: None,
            facial_form: Default::default(),
        },
    };
    let animator = Animator::new(&actor).unwrap();
    let mut bytes = Vec::new();
    animator.write_clip_glb(Clip::Walk, 30, &mut bytes).unwrap();
    let asset = Asset::read(&bytes);
    let skin = &asset.json["skins"][0];
    let placement = index(&skin["skeleton"]);
    assert_eq!(asset.local(placement, 0).w_axis.truncate(), actor.position);
    assert_eq!(asset.local(placement, 12).w_axis.truncate(), actor.position);
    let index_pos = index(&asset.json["meshes"][0]["primitives"][0]["attributes"]["POSITION"]);
    let anchor = Object {
        position: Vec3::ZERO,
        ..actor.clone()
    };
    let local = Animator::new(&anchor).unwrap();
    let far_pose = animator.mesh_at(Clip::Walk, 0.34);
    let origin_pose = local.mesh_at(Clip::Walk, 0.34);
    let far_bind = animator.bind_mesh();
    for (i, v) in local.bind_mesh().vertices.iter().enumerate() {
        assert_eq!(asset.floats::<3>(index_pos, i), v.position.to_array());
        assert_eq!(far_bind.vertices[i].position, v.position + actor.position);
        assert_eq!(
            far_pose.vertices[i].position,
            origin_pose.vertices[i].position + actor.position
        );
        assert_eq!(far_pose.vertices[i].normal, origin_pose.vertices[i].normal);
    }
}

#[test]
fn baked_wave_replays_exact_keys_with_legacy_skin_and_no_live_controller() {
    use crate::{
        rig::{Animator, Clip},
        scene::Scene,
    };
    let mut scene = Scene::parse(include_str!("../examples/human.scene.json")).unwrap();
    scene.objects[0].position = Vec3::new(0.43, 0.72, -0.17);
    let neutral = Animator::new(&scene.objects[0]).unwrap();
    let mut before = Vec::new();
    neutral.write_clip_glb(Clip::Wave, 12, &mut before).unwrap();
    assert!(neutral
        .write_baked_point_bend_glb(Clip::Wave, 12, &mut Vec::new())
        .is_err());
    scene
        .apply_json(include_str!("../examples/human-nose.commands.json"))
        .unwrap();
    let bend = scene.objects[0].geometry.point_bend().unwrap();
    let bound = Animator::new(&scene.objects[0]).unwrap();
    let mut bytes = Vec::new();
    assert!(bound.write_clip_glb(Clip::Wave, 12, &mut bytes).is_err());
    assert!(bytes.is_empty());
    bound
        .write_baked_point_bend_glb(Clip::Wave, 12, &mut bytes)
        .unwrap();
    let old = Asset::read(&before);
    let new = Asset::read(&bytes);
    for key in [
        "nodes",
        "skins",
        "animations",
        "materials",
        "scenes",
        "meshes",
        "bufferViews",
    ] {
        assert_eq!(old.json[key], new.json[key], "{key}");
    }
    for key in ["extras", "extensions", "extensionsUsed"] {
        assert!(new.json.get(key).is_none());
    }
    assert!(new.json["meshes"][0]["primitives"][0]
        .get("targets")
        .is_none());
    assert_eq!(new.json["animations"].as_array().unwrap().len(), 1);
    assert_eq!(new.json["animations"][0]["name"], "Wave");
    let skin = &new.json["skins"][0];
    let joints = skin["joints"].as_array().unwrap();
    let nodes = new.json["nodes"].as_array().unwrap();
    assert_eq!(joints.len(), 163);
    let primitive = &new.json["meshes"][0]["primitives"][0];
    let attrs = &primitive["attributes"];
    let [pa, na, ja, wa] =
        ["POSITION", "NORMAL", "JOINTS_0", "WEIGHTS_0"].map(|a| index(&attrs[a]));
    let vertex_view = &new.json["bufferViews"][index(&new.json["accessors"][pa]["bufferView"])];
    let start = index(&vertex_view["byteOffset"]);
    let end = start + index(&vertex_view["byteLength"]);
    assert_eq!(&old.bin[..start], &new.bin[..start]);
    // This includes all indices, inverse binds, key times and sampled TR tracks.
    assert_eq!(&old.bin[end..], &new.bin[end..]);
    let count = index(&new.json["accessors"][pa]["count"]);
    assert_eq!(count, 13380);
    let mut changed = [0, 0, 0];
    for i in 0..count {
        assert_eq!(old.element(ja, i, 8), new.element(ja, i, 8));
        assert_eq!(old.element(wa, i, 16), new.element(wa, i, 16));
        let p = Vec3::from_array(old.floats(pa, i));
        let weights = old.floats::<4>(wa, i);
        let eye = old
            .element(ja, i, 8)
            .as_chunks::<2>()
            .0
            .iter()
            .zip(weights)
            .any(|(&id, w)| {
                w > 0.
                    && matches!(
                        nodes[index(&joints[usize::from(u16::from_le_bytes(id))])]["name"].as_str(),
                        Some("eye.L" | "eye.R")
                    )
            });
        let dp = old.element(pa, i, 12) != new.element(pa, i, 12);
        let dn = old.element(na, i, 12) != new.element(na, i, 12);
        if eye || p.distance_squared(bend.anchor_m) >= bend.radius_m * bend.radius_m {
            assert!(!dp && !dn);
        }
        changed[0] += usize::from(dp);
        changed[1] += usize::from(dn);
        changed[2] += usize::from(eye);
    }
    assert_eq!(changed, [296, 296, 80]);

    let timer = index(&new.json["animations"][0]["samplers"][0]["input"]);
    assert_eq!(new.json["accessors"][timer]["count"], 33);
    let first = bound.mesh_at(Clip::Wave, 0.);
    let mut amplitude = 0.0_f32;
    let mut error = [0.0_f32, 0.0];
    for frame in [0, 5, 11, 18, 25, 32] {
        let t = new.floats::<1>(timer, frame)[0];
        let cpu = bound.mesh_at(Clip::Wave, t);
        if frame == 32 {
            assert_eq!(cpu.vertices, first.vertices);
        }
        let mut matrices = vec![Mat4::IDENTITY; nodes.len()];
        let mut todo = vec![(index(&skin["skeleton"]), Mat4::IDENTITY)];
        while let Some((joint, parent)) = todo.pop() {
            matrices[joint] = parent * new.local(joint, frame);
            if let Some(children) = nodes[joint]["children"].as_array() {
                todo.extend(children.iter().map(|j| (index(j), matrices[joint])));
            }
        }
        let palette = joints
            .iter()
            .enumerate()
            .map(|(id, j)| matrices[index(j)] * new.matrix(id))
            .collect::<Vec<_>>();
        let mut max_motion = (0, 0.0_f32);
        for (i, vertex) in cpu.vertices.iter().enumerate() {
            let p0 = Vec3::from_array(new.floats(pa, i));
            let n0 = Vec3::from_array(new.floats(na, i));
            let mut p = Vec3::ZERO;
            let mut n = Vec3::ZERO;
            for (&joint, w) in new
                .element(ja, i, 8)
                .as_chunks::<2>()
                .0
                .iter()
                .zip(new.floats::<4>(wa, i))
            {
                let m = palette[usize::from(u16::from_le_bytes(joint))];
                p += m.transform_point3(p0) * w;
                n += m.transform_vector3(n0) * w;
            }
            error[0] = error[0].max(p.distance(vertex.position));
            error[1] = error[1].max(n.normalize().distance(vertex.normal));
            let moved = first.vertices[i].position.distance(vertex.position);
            if moved > max_motion.1 {
                max_motion = (i, moved);
            }
        }
        amplitude = amplitude.max(max_motion.1);
        // Reproducible CPU samples from the actual released bind fixture,
        // captured with --nocapture for independent readers and Blender.
        for i in [297, 291, 201, 12000, max_motion.0] {
            let Vertex {
                position: p,
                normal: n,
            } = cpu.vertices[i];
            eprintln!(
                "wave-ref {frame} {t:.9} {i} {:.9} {:.9} {:.9} {:.9} {:.9} {:.9}",
                p.x, p.y, p.z, n.x, n.y, n.z
            );
        }
    }
    eprintln!(
        "wave-max CPU-vs-GLB position {:.9} m, normal {:.9}; movement {:.6} m",
        error[0], error[1], amplitude
    );
    assert!(error[0] < 2e-5 && error[1] < 2e-5);
    assert!(amplitude > 0.3);
}

#[test]
fn named_jaw_bind_replays_five_real_keys_against_cpu_and_weighted_cheek() {
    use crate::{
        rig::{Animator, Clip},
        scene::Scene,
    };
    use glam::{DQuat, DVec3};
    let mut scene = Scene::parse(include_str!("../examples/human.scene.json")).unwrap();
    let origin = Vec3::new(0.43, 0.72, -0.17);
    scene.objects[0].position = origin;
    let neutral = Animator::new(&scene.objects[0]).unwrap();
    let mut old_bytes = Vec::new();
    neutral
        .write_clip_glb(Clip::Jaw, 2, &mut old_bytes)
        .unwrap();
    let mut bytes = Vec::new();
    assert!(neutral
        .write_baked_point_bend_glb(Clip::Jaw, 2, &mut bytes)
        .is_err());
    assert!(bytes.is_empty());
    let anchor = Vec3::new(0.050_196_633, 1.591_235_2, 0.022_444_716);
    let radius = 0.022;
    scene
        .apply_json(
            &json!({"version":1,"commands":[{
                "op":"set_point_bend","id":"adult_manikin","controller":{
                    "id":"cheek","space":"object_local_m","anchor_m":anchor,"axis":[1,0,0],
                    "radius_m":radius,"angle_deg":-35,"falloff":"quartic_sphere"
                }
            }]})
            .to_string(),
        )
        .unwrap();
    let bent = Animator::new(&scene.objects[0]).unwrap();
    assert!(bent.write_clip_glb(Clip::Jaw, 2, &mut bytes).is_err());
    assert!(bent
        .write_baked_point_bend_glb(Clip::Run, 2, &mut bytes)
        .is_err());
    assert!(bytes.is_empty());
    bent.write_baked_point_bend_glb(Clip::Jaw, 2, &mut bytes)
        .unwrap();
    let stock = Asset::read(&old_bytes);
    let baked = Asset::read(&bytes);
    for section in [
        "nodes",
        "scenes",
        "skins",
        "meshes",
        "animations",
        "bufferViews",
        "materials",
    ] {
        assert_eq!(stock.json[section], baked.json[section], "{section}");
    }
    let skin = &baked.json["skins"][0];
    let joints = skin["joints"].as_array().unwrap();
    assert_eq!(joints.len(), 163);
    let nodes = &baked.json["nodes"];
    let jaw = index(&joints[104]);
    assert_eq!(nodes[jaw]["name"], "jaw");
    let mut descendants = vec![jaw];
    let mut next = 0;
    while next < descendants.len() {
        if let Some(children) = nodes[descendants[next]]["children"].as_array() {
            descendants.extend(children.iter().map(index));
        }
        next += 1;
    }
    assert_eq!(descendants.len(), 19);
    let anim = &baked.json["animations"][0];
    assert_eq!(anim["name"], "Jaw");
    assert_eq!(
        anim["channels"],
        json!([{"sampler":0,"target":{"node":jaw,"path":"rotation"}}])
    );
    let timer = index(&anim["samplers"][0]["input"]);
    let rotation = index(&anim["samplers"][0]["output"]);
    assert_eq!(baked.json["accessors"][timer]["count"], 5);
    let attrs = &baked.json["meshes"][0]["primitives"][0]["attributes"];
    let [pa, na, ja, wa] =
        ["POSITION", "NORMAL", "JOINTS_0", "WEIGHTS_0"].map(|a| index(&attrs[a]));
    let view = &baked.json["bufferViews"][index(&baked.json["accessors"][pa]["bufferView"])];
    let start = index(&view["byteOffset"]);
    let end = start + index(&view["byteLength"]);
    // Raw indices, inverse binds and complete key times/TR tracks.
    assert_eq!(&stock.bin[..start], &baked.bin[..start]);
    assert_eq!(&stock.bin[end..], &baked.bin[end..]);
    let count = index(&baked.json["accessors"][pa]["count"]);
    assert_eq!(count, 13380);
    let mut outside = vec![false; count];
    let mut jaw_weight = vec![0.; count];
    let mut eyes = Vec::new();
    let mut overlap = Vec::new();
    for (i, (is_outside, weight)) in outside.iter_mut().zip(&mut jaw_weight).enumerate() {
        assert_eq!(stock.element(ja, i, 8), baked.element(ja, i, 8));
        assert_eq!(stock.element(wa, i, 16), baked.element(wa, i, 16));
        let p = Vec3::from_array(stock.floats(pa, i));
        let difference = p.distance_squared(anchor);
        *is_outside = difference >= radius * radius;
        for (&id, w) in baked
            .element(ja, i, 8)
            .as_chunks::<2>()
            .0
            .iter()
            .zip(baked.floats::<4>(wa, i))
        {
            let node = index(&joints[usize::from(u16::from_le_bytes(id))]);
            if descendants.contains(&node) {
                *weight += f64::from(w);
            }
            if w > 0. && matches!(nodes[node]["name"].as_str(), Some("eye.L" | "eye.R")) {
                assert!(*is_outside);
                if eyes.last() != Some(&i) {
                    eyes.push(i);
                }
            }
        }
        assert_eq!(
            stock.element(pa, i, 12) == baked.element(pa, i, 12),
            *is_outside
        );
        assert_eq!(
            stock.element(na, i, 12) == baked.element(na, i, 12),
            *is_outside
        );
        if !*is_outside && *weight > 0. {
            overlap.push(i);
        }
    }
    assert_eq!(outside.iter().filter(|&&v| v).count(), 13351);
    assert_eq!(eyes.len(), 80);
    assert_eq!(overlap, [11767, 11893, 11894, 11895, 11906, 11907, 11937]);
    let pivot = -baked.matrix(104).w_axis.truncate().as_dvec3();
    let save = scene.clone();
    let first = bent.mesh_at(Clip::Jaw, 0.);
    let bit = |p: Vec3| p.to_array().map(f32::to_bits);
    let mut error = [0.0_f64, 0.0];
    for frame in 0..5 {
        let time = baked.floats::<1>(timer, frame)[0];
        let a = baked.floats::<4>(rotation, frame).map(f64::from);
        let q = DQuat::from_xyzw(a[0], a[1], a[2], a[3]);
        let plain_cpu = neutral.mesh_at(Clip::Jaw, time);
        let actual = bent.mesh_at(Clip::Jaw, time);
        if frame == 4 {
            assert_eq!(first.vertices, actual.vertices);
        }
        assert_eq!(actual.indices, plain_cpu.indices);
        for (i, v) in actual.vertices.iter().enumerate() {
            if outside[i] {
                assert_eq!(bit(v.position), bit(plain_cpu.vertices[i].position));
                assert_eq!(bit(v.normal), bit(plain_cpu.vertices[i].normal));
            }
            let p = DVec3::from_array(baked.floats::<3>(pa, i).map(f64::from));
            let n = DVec3::from_array(baked.floats::<3>(na, i).map(f64::from));
            let expected = p + origin.as_dvec3() + jaw_weight[i] * (pivot + q * (p - pivot) - p);
            let expected_n = (n + jaw_weight[i] * (q * n - n)).normalize();
            error[0] = error[0].max(expected.distance(v.position.as_dvec3()));
            error[1] = error[1].max(expected_n.distance(v.normal.as_dvec3()));
        }
        for i in overlap.iter().copied().chain([493, 297, eyes[0]]) {
            let Vertex {
                position: p,
                normal: n,
            } = actual.vertices[i];
            eprintln!(
                "jaw-bake-ref {frame} {time:.9} {i} {:.9} {:.9} {:.9} {:.9} {:.9} {:.9}",
                p.x, p.y, p.z, n.x, n.y, n.z
            );
        }
    }
    assert!(error[0] < 2e-6 && error[1] < 2e-6, "{error:?}");
    assert_eq!(save, scene);
    eprintln!("jaw-bake all 13380 P/N at five keys, max CPU residuals {error:?}");
}

#[test]
fn translated_editorial_hold_replays_every_real_cpu_vertex_and_normal() {
    use crate::{rig::Animator, scene::Scene};

    let mut scene = Scene::parse(include_str!("../examples/human.scene.json")).unwrap();
    scene
        .apply_json(
            &json!({"version":1,"commands":[
                {"op":"modify_object","id":"adult_manikin","position":[1.25,0.375,-0.625]},
                {"op":"set_joint_pose","id":"adult_manikin","pose":{
                    "joint":"lowerarm01.R","axis":[0,0,1],"angle_deg":15,
                    "base_clip":"wave","base_seconds":0.48749998211860657
                }}
            ]})
            .to_string(),
        )
        .unwrap();
    let saved = serde_json::to_string(&scene).unwrap();
    let reopened = Scene::parse(&saved).unwrap();
    let actor = reopened.saved_pose_owner().unwrap();
    let artist = Animator::new(actor).unwrap();
    let sample = artist.evaluate_saved_pose(actor).unwrap();
    let mut bytes = Vec::new();
    artist.write_held_pose_glb(&sample, &mut bytes).unwrap();
    let asset = Asset::read(&bytes);
    assert_eq!(asset.json["animations"][0]["name"], "EditorialPose");
    let skin = &asset.json["skins"][0];
    let joints = skin["joints"].as_array().unwrap();
    let nodes = asset.json["nodes"].as_array().unwrap();
    let primitive = &asset.json["meshes"][0]["primitives"][0];
    let attrs = &primitive["attributes"];
    let [pa, na, ja, wa] =
        ["POSITION", "NORMAL", "JOINTS_0", "WEIGHTS_0"].map(|a| index(&attrs[a]));
    assert_eq!(joints.len(), 163);
    assert_eq!(sample.mesh.vertices.len(), 13_380);
    assert_eq!(sample.mesh.indices.len() / 3, 26_756);
    let mut error = [0.0_f32; 2];
    for (frame, time) in [0.0, 1.0].into_iter().enumerate() {
        let animation = &asset.json["animations"][0];
        for sampler in animation["samplers"].as_array().unwrap() {
            let ta = index(&sampler["input"]);
            assert_eq!(asset.json["accessors"][ta]["count"], 2);
            assert_eq!(asset.floats::<1>(ta, frame), [time]);
        }
        let mut world = vec![Mat4::IDENTITY; nodes.len()];
        let mut todo = vec![(index(&skin["skeleton"]), Mat4::IDENTITY)];
        while let Some((joint, parent)) = todo.pop() {
            world[joint] = parent * asset.local(joint, frame);
            if let Some(children) = nodes[joint]["children"].as_array() {
                todo.extend(children.iter().map(|j| (index(j), world[joint])));
            }
        }
        let palette = joints
            .iter()
            .enumerate()
            .map(|(i, j)| world[index(j)] * asset.matrix(i))
            .collect::<Vec<_>>();
        for (i, cpu) in sample.mesh.vertices.iter().enumerate() {
            let p0 = Vec3::from_array(asset.floats(pa, i));
            let n0 = Vec3::from_array(asset.floats(na, i));
            let mut p = Vec3::ZERO;
            let mut n = Vec3::ZERO;
            for (&joint, w) in asset
                .element(ja, i, 8)
                .as_chunks::<2>()
                .0
                .iter()
                .zip(asset.floats::<4>(wa, i))
            {
                let m = palette[usize::from(u16::from_le_bytes(joint))];
                p += m.transform_point3(p0) * w;
                n += m.transform_vector3(n0) * w;
            }
            error[0] = error[0].max(p.distance(cpu.position));
            error[1] = error[1].max(n.normalize().distance(cpu.normal));
        }
    }
    assert!(error[0].max(error[1]) < 3e-6, "{error:?}");
    eprintln!("editorial hold: 13380 CPU position/normal pairs and portable GLB numerical errors {error:?}");
    // Test-only capture for the independent Python/Blender acceptance. No
    // production process sees this environment variable or file capability.
    if let Some(path) = std::env::var_os("ROZZ_TEST_EDITORIAL_CPU") {
        let mut out = BufWriter::new(std::fs::File::create_new(path).unwrap());
        for v in &sample.mesh.vertices {
            floats(&mut out, v.position.to_array()).unwrap();
            floats(&mut out, v.normal.to_array()).unwrap();
        }
        out.flush().unwrap();
    }
}

#[test]
fn irregular_motion_times_are_explicit_and_never_admit_nan_reverse_or_duplicates() {
    let (mesh, skin, joints) = fixture();
    for times in [
        [0., 0.317, 1.],
        [0., 0., 1.],
        [0., 1., 0.7],
        [0., f32::NAN, 1.],
        [-0.1, 0.2, 1.],
    ] {
        let data = SkeletonExport {
            mesh: &mesh,
            skin: &skin,
            joints: &joints,
            times: &times,
            origin: Vec3::ZERO,
            clip_name: "Walk",
        };
        let mut legacy = Vec::new();
        assert!(write_glb(&data, &mut legacy).is_err());
        assert!(legacy.is_empty());
        let mut out = Vec::new();
        let ok = write_face_glb(&data, None, true, &mut out).is_ok();
        assert_eq!(ok, times[1] == 0.317);
        if ok {
            let glb = Asset::read(&out);
            let acc = index(&glb.json["animations"][0]["samplers"][0]["input"]);
            assert_eq!(glb.floats::<1>(acc, 1), [0.317]);
        } else {
            assert!(out.is_empty());
        }
    }
}

#[test]
fn r148_pore_rows_and_four_morphs_skin_to_the_same_runtime_positions_and_normals() {
    use crate::{
        rig::{Animator, Clip},
        scene::Scene,
    };
    let scene = Scene::parse(include_str!("../examples/r148-portrait.scene.json")).unwrap();
    let animator = Animator::new(&scene.objects[0]).unwrap();
    for clip in [Clip::Walk, Clip::Run] {
        let mut glb = Vec::new();
        animator.write_clip_glb(clip, 12, &mut glb).unwrap();
        let asset = Asset::read(&glb);
        let doc = &asset.json;
        let skin = &doc["skins"][0];
        let nodes = doc["nodes"].as_array().unwrap();
        let mesh = &doc["meshes"][0];
        let prim = &mesh["primitives"][0];
        let input = index(&doc["animations"][0]["samplers"][0]["input"]);
        let count = index(&doc["accessors"][input]["count"]);
        let weights = [0, 1, 2, 3].map(|i| mesh["weights"][i].as_f64().unwrap() as f32);
        for k in [count / 4, count / 2] {
            let time = asset.floats::<1>(input, k)[0];
            let pose = animator.mesh_at(clip, time);
            let mut world = vec![Mat4::IDENTITY; nodes.len()];
            let mut stack = vec![(index(&skin["skeleton"]), Mat4::IDENTITY)];
            while let Some((id, parent)) = stack.pop() {
                world[id] = parent * asset.local(id, k);
                if let Some(children) = nodes[id]["children"].as_array() {
                    stack.extend(children.iter().map(|v| (index(v), world[id])));
                }
            }
            let palette = skin["joints"]
                .as_array()
                .unwrap()
                .iter()
                .enumerate()
                .map(|(i, id)| world[index(id)] * asset.matrix(i))
                .collect::<Vec<_>>();
            let at = &prim["attributes"];
            let base = index(&at["POSITION"]);
            let norm = index(&at["NORMAL"]);
            let ids = index(&at["JOINTS_0"]);
            let w = index(&at["WEIGHTS_0"]);
            let targets = [0, 1, 2, 3].map(|t| {
                (
                    index(&prim["targets"][t]["POSITION"]),
                    index(&prim["targets"][t]["NORMAL"]),
                )
            });
            let mut p_err = 0.0f32;
            let mut n_err = 0.0f32;
            for (i, cpu) in pose.vertices.iter().enumerate() {
                let v = |id| Vec3::from_array(asset.floats::<3>(id, i));
                let (mut p, mut n) = (v(base), v(norm));
                for ((dp, dn), w) in targets.into_iter().zip(weights) {
                    p += v(dp) * w;
                    n += v(dn) * w;
                }
                let mut projected = Vec3::ZERO;
                let mut normal = Vec3::ZERO;
                for (&joint, w) in asset
                    .element(ids, i, 8)
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(asset.floats::<4>(w, i))
                {
                    let m = palette[usize::from(u16::from_le_bytes(joint))];
                    projected += m.transform_point3(p) * w;
                    normal += m.transform_vector3(n) * w;
                }
                p_err = p_err.max(projected.distance(cpu.position));
                n_err = n_err.max(normal.normalize().distance(cpu.normal));
            }
            eprintln!(
                "{} k{k} all {} rows, independently replayed error P={p_err} N={n_err}",
                clip.name(),
                pose.vertices.len()
            );
            assert!(p_err < 2.8e-6 && n_err < 2.8e-5, "P {p_err}; N {n_err}");
        }
    }
}
