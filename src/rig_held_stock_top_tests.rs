//! Source-first held-action witnesses. The previous R85 proof evaluated all
//! 118 real native frames; the shipped-shaped surface here exposes only three.
use super::super::{animation_times, Animator, Clip};
use super::valid_top_winding;
use crate::{
    rig::{HeldStockTop, HeldStockTopError, HeldStockTopPose, StockTopLoop},
    scene::{Geometry, Material, Mesh, Scene, Vertex},
    stock_garment,
};
use glam::{Quat, Vec2, Vec3};

fn scene() -> Scene {
    Scene::parse(include_str!("../examples/human.scene.json")).unwrap()
}

fn bits(v: &Vertex) -> [u32; 6] {
    let [x, y, z] = v.position.to_array();
    let [nx, ny, nz] = v.normal.to_array();
    [x, y, z, nx, ny, nz].map(f32::to_bits)
}

fn exact_vertices(a: &[Vertex], b: &[Vertex]) -> bool {
    a.len() == b.len() && a.iter().map(bits).eq(b.iter().map(bits))
}

fn pair(held: &HeldStockTop) -> (Mesh, Mesh) {
    (
        held.animator.bind_mesh(),
        Mesh {
            double_sided: false,
            vertex_rgb: None,
            paint: None,
            normal_paint: None,
            metallic_roughness: None,
            uv: Vec::new(),
            vertices: held
                .garment
                .vertices()
                .map(|v| Vertex {
                    position: Vec3::from_array(v.position),
                    normal: Vec3::from_array(v.normal),
                })
                .collect(),
            indices: held.garment.triangles().flatten().map(u32::from).collect(),
            material: Material {
                base_color: Vec3::new(0.055, 0.19, 0.26),
                roughness: 0.88,
                metallic: 0.,
            },
        },
    )
}

#[test]
fn held_stock_top_two_poses_bind_reset_and_local_tint_are_bit_stable() {
    use HeldStockTopPose::{Bind, Run45, Walk40};

    let scene = scene();
    let actor = &scene.objects[0];
    assert!(HeldStockTop::supports(actor));
    let mut held = HeldStockTop::new(actor, stock_garment::stock().unwrap()).unwrap();
    let (mut body, mut top) = pair(&held);
    let raw = (body.vertices.clone(), top.vertices.clone());
    let indices = (body.indices.clone(), top.indices.clone());
    let before = (body.material, top.material);
    let allocations = (
        body.vertices.as_ptr(),
        body.indices.as_ptr(),
        top.vertices.as_ptr(),
        top.indices.as_ptr(),
        held.staged_top.as_ptr(),
    );
    let memory = held.memory_bytes();
    assert_eq!(
        memory,
        held.animator.memory_bytes() + stock_garment::VERTICES * size_of::<Vertex>()
    );
    assert_eq!(
        [(StockTopLoop::Walk, 40), (StockTopLoop::Run, 45)].map(|(clip, i)| clip
            .grid()
            .unwrap()
            .times()[i]
            .to_bits()),
        [0.66086954_f32, 0.74347824_f32].map(f32::to_bits)
    );
    let independent = Animator::new(actor).unwrap();

    let mut poses = Vec::new();
    for (held_pose, clip, key) in [(Walk40, Clip::Walk, 40), (Run45, Clip::Run, 45)] {
        let t = animation_times(clip, 60).unwrap()[key];
        let ordinary = independent.mesh_at(clip, t);
        held.apply(held_pose, &mut body, &mut top).unwrap();
        assert!(exact_vertices(&body.vertices, &ordinary.vertices));
        assert!(top
            .vertices
            .iter()
            .zip(&raw.1)
            .any(|(a, b)| a.position.distance(b.position) > 0.005));
        assert!(valid_top_winding(held.garment, &top.vertices));
        assert_eq!((body.material, top.material), before);
        poses.push(top.vertices.clone());
    }
    assert!(!exact_vertices(&poses[0], &poses[1]));

    // A legitimate color-only edit makes no change to the retained bind or
    // posed model, and is preserved through both kinds of subsequent action.
    let tint = Vec3::new(0.24, 0.12, 0.39);
    top.material.base_color = tint;
    held.apply(Walk40, &mut body, &mut top).unwrap();
    assert!(exact_vertices(&top.vertices, &poses[0]));
    held.apply(Bind, &mut body, &mut top).unwrap();
    assert!(exact_vertices(&body.vertices, &raw.0));
    assert!(exact_vertices(&top.vertices, &raw.1));
    assert_eq!(top.material.base_color, tint);
    assert_eq!((top.material.metallic, top.material.roughness), (0., 0.88));
    assert_eq!(body.material, before.0);
    assert_eq!((&body.indices, &top.indices), (&indices.0, &indices.1));
    assert_eq!(
        (
            body.vertices.as_ptr(),
            body.indices.as_ptr(),
            top.vertices.as_ptr(),
            top.indices.as_ptr(),
            held.staged_top.as_ptr(),
        ),
        allocations
    );
    assert_eq!(held.memory_bytes(), memory);
}

#[test]
fn held_stock_top_first_use_rejects_even_a_same_index_wrong_bind() {
    use HeldStockTopPose::{Bind, Walk40};

    let scene = scene();
    let actor = &scene.objects[0];
    let mut held = HeldStockTop::new(actor, stock_garment::stock().unwrap()).unwrap();
    let (correct_body, correct_garment) = pair(&held);

    let mut body = correct_body.clone();
    let mut garment = correct_garment.clone();
    body.vertices[1].position.x += 0.003;
    let wrong_body = body.clone();
    assert_eq!(
        held.apply(Walk40, &mut body, &mut garment),
        Err(HeldStockTopError::Slots)
    );
    assert_eq!(body, wrong_body);
    assert_eq!(garment, correct_garment);

    let mut body = correct_body.clone();
    garment.vertices[0].normal = -garment.vertices[0].normal;
    let wrong_garment = garment.clone();
    assert_eq!(
        held.apply(Bind, &mut body, &mut garment),
        Err(HeldStockTopError::Slots)
    );
    assert_eq!(body, correct_body);
    assert_eq!(garment, wrong_garment);
    let mut garment = correct_garment;
    held.apply(Walk40, &mut body, &mut garment).unwrap();
}

#[test]
fn held_stock_top_errors_keep_prior_pose_and_materials_intact() {
    use HeldStockTopPose::{Bind, Run45, Walk40};
    let scene = scene();
    let actor = &scene.objects[0];
    let garment = stock_garment::stock().unwrap();
    let mut moved = actor.clone();
    moved.position.y = 0.001;
    let mut morphed = actor.clone();
    let Geometry::Human { ref mut build, .. } = morphed.geometry else {
        unreachable!();
    };
    *build += 0.001;
    let mut bent = scene.clone();
    bent.apply_json(include_str!("../examples/human-nose.commands.json"))
        .unwrap();
    for unsupported in [&moved, &morphed, &bent.objects[0], &scene.objects[1]] {
        assert!(!HeldStockTop::supports(unsupported));
        assert_eq!(
            HeldStockTop::new(unsupported, garment).err(),
            Some(HeldStockTopError::Profile)
        );
    }

    let mut held = HeldStockTop::new(actor, garment).unwrap();
    let (mut body, mut top) = pair(&held);
    held.apply(Walk40, &mut body, &mut top).unwrap();
    let prior = (body.clone(), top.clone());
    for edit in [0, 1, 2, 3] {
        let (mut body, mut top) = prior.clone();
        match edit {
            0 => body.indices.swap(0, 1),
            1 => top.indices.swap(0, 1),
            2 => top.uv.push(Vec2::ZERO),
            3 => {
                let _ = top.vertices.pop();
            }
            _ => unreachable!(),
        }
        let expected = (body.clone(), top.clone());
        for action in [Run45, Bind] {
            assert_eq!(
                held.apply(action, &mut body, &mut top),
                Err(HeldStockTopError::Slots)
            );
            assert_eq!((&body, &top), (&expected.0, &expected.1));
        }
    }
    for inval in [0, 1] {
        let (_, mut bad) = held
            .animator
            .motion(Clip::Run, StockTopLoop::Run.grid().unwrap().times()[45]);
        if inval == 0 {
            bad[0].p.x = f32::NAN;
        } else {
            bad[0].q = Quat::from_xyzw(0., 0., 0., 0.);
        }
        assert_eq!(
            held.apply_animated_pose(
                &bad,
                &mut body,
                &mut top,
                &stock_garment::StockTopMeshLayout::PLAIN
            ),
            Err(HeldStockTopError::Pose)
        );
        assert_eq!((&body, &top), (&prior.0, &prior.1));
    }
    held.apply(Run45, &mut body, &mut top).unwrap();
    assert!(!exact_vertices(&body.vertices, &prior.0.vertices));
    assert!(!exact_vertices(&top.vertices, &prior.1.vertices));
}

#[test]
fn typed_loop_keys_share_held_arithmetic_and_reject_bad_targets() {
    let scene = scene();
    let actor = &scene.objects[0];
    let mut held = HeldStockTop::new(actor, stock_garment::stock().unwrap()).unwrap();
    let (mut body, mut top) = pair(&held);
    let raw = (body.clone(), top.clone());
    let allocations = (
        body.vertices.as_ptr(),
        top.vertices.as_ptr(),
        held.staged_top.as_ptr(),
    );
    let memory = held.memory_bytes();

    for (kind, key, action) in [
        (StockTopLoop::Walk, 40, HeldStockTopPose::Walk40),
        (StockTopLoop::Run, 45, HeldStockTopPose::Run45),
    ] {
        let typed = kind.grid().unwrap().key(key).unwrap();
        held.apply(action, &mut body, &mut top).unwrap();
        let retained = (body.clone(), top.clone());
        held.apply_loop_key(typed, &mut body, &mut top).unwrap();
        assert!(exact_vertices(&body.vertices, &retained.0.vertices));
        assert!(exact_vertices(&top.vertices, &retained.1.vertices));
    }

    let reference = Animator::new(actor).unwrap();
    for (kind, clip) in [
        (StockTopLoop::Walk, Clip::Walk),
        (StockTopLoop::Run, Clip::Run),
    ] {
        let grid = kind.grid().unwrap();
        for (ordinal, &t) in grid.times().iter().enumerate() {
            held.apply_loop_key(grid.key(ordinal).unwrap(), &mut body, &mut top)
                .unwrap();
            let legacy = reference.mesh_at(clip, t);
            assert!(
                exact_vertices(&body.vertices, &legacy.vertices),
                "{kind:?} {ordinal}"
            );
            assert_eq!(
                (&body.indices, &top.indices),
                (&raw.0.indices, &raw.1.indices)
            );
            assert_eq!(
                (body.material, top.material),
                (raw.0.material, raw.1.material)
            );
            assert_eq!(
                (
                    body.vertices.as_ptr(),
                    top.vertices.as_ptr(),
                    held.staged_top.as_ptr()
                ),
                allocations
            );
            assert_eq!(held.memory_bytes(), memory);
        }
    }

    let request = StockTopLoop::Walk.grid().unwrap().key(17).unwrap();
    let retained = (body.clone(), top.clone());
    assert_eq!(
        held.apply_loop_key(request.invalid_for_test(), &mut body, &mut top),
        Err(HeldStockTopError::Key)
    );
    assert_eq!((&body, &top), (&retained.0, &retained.1));
    assert_eq!(
        held.apply_loop_key(request, &mut top, &mut body),
        Err(HeldStockTopError::Slots)
    );
    assert_eq!((&body, &top), (&retained.0, &retained.1));
    for corrupt_body in [true, false] {
        let (mut a, mut b) = retained.clone();
        if corrupt_body {
            a.indices.swap(0, 1);
        } else {
            b.indices.swap(0, 1);
        }
        let expected = (a.clone(), b.clone());
        assert_eq!(
            held.apply_loop_key(request, &mut a, &mut b),
            Err(HeldStockTopError::Slots)
        );
        assert_eq!((a, b), expected);
    }
    held.apply(HeldStockTopPose::Bind, &mut body, &mut top)
        .unwrap();
    assert!(exact_vertices(&body.vertices, &raw.0.vertices));
    assert!(exact_vertices(&top.vertices, &raw.1.vertices));
}

#[test]
fn painted_sinks_reject_noncanonical_first_alias_and_invalid_palette_before_write() {
    let scene = scene();
    let actor = &scene.objects[0];
    let asset = stock_garment::stock().unwrap();
    let mut png = Vec::new();
    {
        let mut p = png::Encoder::new(&mut png, 64, 64);
        p.set_color(png::ColorType::Rgb);
        p.set_depth(png::BitDepth::Eight);
        p.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
        let mut w = p.write_header().unwrap();
        w.write_image_data(&[255; 64 * 64 * 3]).unwrap();
        w.finish().unwrap();
    }
    let source = crate::scene::StockTopTexture::from_png(png).unwrap();
    let (mut top, view) =
        stock_garment::build_stock_top_view(asset, Vec3::ONE, Some(&source)).unwrap();
    let mut held = HeldStockTop::new(actor, asset).unwrap();
    let mut body = held.animator.bind_mesh();
    let edge = stock_garment::VERTICES;
    let bind_alias = top.vertices[edge];
    top.vertices[edge].position.x += 0.01;
    let invalid = (body.clone(), top.clone());
    assert_eq!(
        held.apply_in_view(HeldStockTopPose::Walk40, &mut body, &mut top, &view),
        Err(HeldStockTopError::Slots)
    );
    assert_eq!((&body, &top), (&invalid.0, &invalid.1));
    assert!(!held.initialized);
    top.vertices[edge] = bind_alias;
    let bind = (body.clone(), top.clone());
    held.apply_in_view(HeldStockTopPose::Walk40, &mut body, &mut top, &view)
        .unwrap();
    let (_, mut bad) = held
        .animator
        .motion(Clip::Run, StockTopLoop::Run.grid().unwrap().times()[45]);
    bad[0].p.x = f32::NAN;
    let posed = (body.clone(), top.clone());
    assert_eq!(
        held.apply_animated_pose(&bad, &mut body, &mut top, &view),
        Err(HeldStockTopError::Pose)
    );
    assert_eq!((&body, &top), (&posed.0, &posed.1));
    held.apply_in_view(HeldStockTopPose::Bind, &mut body, &mut top, &view)
        .unwrap();
    assert!(exact_vertices(&body.vertices, &bind.0.vertices));
    assert!(exact_vertices(&top.vertices, &bind.1.vertices));
    assert_eq!((&body, &top), (&bind.0, &bind.1));
    assert_eq!(source.decode_entries(), 1);
}
