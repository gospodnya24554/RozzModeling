use glam::Vec3;
use rozz_physics::{
    BodyShape, ClothGrid, HairStrand, PhysicsWorld, RigidBody, SphereCollider, WindField,
};

#[test]
fn sphere_free_fall_matches_gravity_and_bounces() {
    let mut world = PhysicsWorld::default();
    let mut ball = RigidBody::dynamic(
        "ball",
        BodyShape::Sphere { radius: 0.2 },
        Vec3::new(0.0, 2.2, 0.0),
        1.0,
    );
    ball.restitution = 0.72;
    world.bodies.push(ball);

    // After 0.5 s free fall: y ~= 2.2 - 0.5*9.81*0.25 = 0.974 (slight air drag)
    for _ in 0..30 {
        world.step(1.0 / 60.0, 4);
    }
    let y_mid = world.bodies[0].position.y;
    assert!(
        y_mid > 0.85 && y_mid < 1.15,
        "unexpected mid height {y_mid}"
    );

    // Advance until settled on ground
    for _ in 0..300 {
        world.step(1.0 / 60.0, 4);
    }
    let y_rest = world.bodies[0].position.y;
    assert!(
        (y_rest - 0.2).abs() < 0.015,
        "ball should rest at y=0.2, got {y_rest}"
    );
    assert!(
        world.bodies[0].sleeping,
        "resting ball should enter sleep state"
    );
}

#[test]
fn sphere_sphere_collision_transfers_momentum() {
    let mut world = PhysicsWorld {
        gravity: Vec3::ZERO,
        ground_y: -10.0,
        ..Default::default()
    };
    let mut a = RigidBody::dynamic(
        "a",
        BodyShape::Sphere { radius: 0.5 },
        Vec3::new(-1.0, 1.0, 0.0),
        1.0,
    );
    a.velocity = Vec3::new(4.0, 0.0, 0.0);
    a.restitution = 1.0;
    let mut b = RigidBody::dynamic(
        "b",
        BodyShape::Sphere { radius: 0.5 },
        Vec3::new(1.0, 1.0, 0.0),
        1.0,
    );
    b.restitution = 1.0;
    world.bodies.push(a);
    world.bodies.push(b);

    for _ in 0..60 {
        world.step(1.0 / 60.0, 4);
    }
    assert!(
        world.bodies[1].velocity.x > 2.5,
        "target sphere should gain +X velocity, got {:?}",
        world.bodies[1].velocity
    );
}

#[test]
fn box_stack_settles_stably_without_sinking() {
    let mut world = PhysicsWorld::default();
    let h = Vec3::splat(0.25);
    world.bodies.push(RigidBody::dynamic(
        "b0",
        BodyShape::Box { half_extents: h },
        Vec3::new(0.0, 0.25, 0.0),
        2.0,
    ));
    world.bodies.push(RigidBody::dynamic(
        "b1",
        BodyShape::Box { half_extents: h },
        Vec3::new(0.0, 0.78, 0.0),
        1.5,
    ));
    world.bodies.push(RigidBody::dynamic(
        "b2",
        BodyShape::Box { half_extents: h },
        Vec3::new(0.0, 1.32, 0.0),
        1.0,
    ));

    for _ in 0..240 {
        world.step(1.0 / 60.0, 6);
    }
    assert!(
        world.bodies[0].position.y >= 0.22,
        "bottom crate sank: {}",
        world.bodies[0].position.y
    );
    assert!(
        world.bodies[1].position.y > world.bodies[0].position.y + 0.40,
        "middle crate collapsed"
    );
    assert!(
        world.bodies[2].position.y > world.bodies[1].position.y + 0.40,
        "top crate collapsed"
    );
}

#[test]
fn xpbd_hair_strand_stays_pinned_sways_in_wind_and_respects_head_collider() {
    let root = Vec3::new(0.0, 1.68, 0.0);
    let mut strand = HairStrand::new("lock_0", root, 10, 0.045, Vec3::new(0.1, -1.0, 0.0));
    let head = [SphereCollider {
        center: Vec3::new(0.0, 1.56, 0.0),
        radius: 0.11,
    }];
    let wind = WindField {
        direction: Vec3::new(3.2, 0.2, 0.8),
        gust_strength: 1.5,
        frequency: 2.5,
    };

    for step in 0..90 {
        strand.step(
            1.0 / 60.0,
            step as f32 / 60.0,
            Vec3::new(0.0, -9.81, 0.0),
            &wind,
            &head,
        );
    }
    assert_eq!(strand.positions[0], root, "root must remain pinned");
    assert!(
        strand.positions.last().unwrap().x > 0.08,
        "tip must sway downwind"
    );
    for (i, &p) in strand.positions.iter().enumerate().skip(1) {
        let d = (p - head[0].center).length();
        assert!(
            d >= head[0].radius - 0.005,
            "vertex {i} penetrated head sphere ({d})"
        );
    }
}

#[test]
fn xpbd_cloth_banner_waves_and_emits_valid_mesh() {
    let mut banner = ClothGrid::banner("flag", Vec3::new(-0.4, 2.2, 0.0), 10, 8, 0.8, 1.2);
    let wind = WindField {
        direction: Vec3::new(0.8, 0.1, 2.4),
        gust_strength: 1.2,
        frequency: 3.0,
    };
    for step in 0..90 {
        banner.step(
            1.0 / 60.0,
            step as f32 / 60.0,
            Vec3::new(0.0, -9.81, 0.0),
            &wind,
            &[],
        );
    }
    let (pos, nrm, idx, uv) = banner.to_mesh_arrays();
    assert_eq!(pos.len(), 80);
    assert_eq!(nrm.len(), 80);
    assert_eq!(uv.len(), 80);
    assert_eq!(idx.len(), 9 * 7 * 6);
    assert!(
        pos.iter().skip(10).any(|p| p.z.abs() > 0.08),
        "banner must billow in wind"
    );
    assert!(nrm
        .iter()
        .all(|n| n.is_finite() && (n.length() - 1.0).abs() < 0.05));
}
