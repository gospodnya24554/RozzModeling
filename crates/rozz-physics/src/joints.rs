//! Position-based / Baumgarte rigid-body joints & articulated ragdoll builder:
//! - `Distance`: keeps two body anchors separated by `rest_len` (chains, limbs, ragdolls)
//! - `Pin`: pins a body local anchor to a fixed world point (pendulums, hanging signs)
//! - `Hinge`: constrains a body to swing around a world axis & pivot (doors, flaps, signs)
use crate::rigid::{BodyShape, PhysicsWorld, RigidBody};
use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Joint {
    Distance {
        a: usize,
        b: usize,
        #[serde(default)]
        anchor_a: Vec3,
        #[serde(default)]
        anchor_b: Vec3,
        rest_len: f32,
        #[serde(default = "default_stiffness")]
        stiffness: f32,
    },
    Pin {
        body: usize,
        #[serde(default)]
        local_anchor: Vec3,
        world_anchor: Vec3,
        #[serde(default = "default_stiffness")]
        stiffness: f32,
    },
    Hinge {
        body: usize,
        #[serde(default)]
        local_anchor: Vec3,
        world_anchor: Vec3,
        axis: Vec3,
        #[serde(default = "default_stiffness")]
        stiffness: f32,
    },
}

fn default_stiffness() -> f32 {
    0.92
}

/// Solve all joint constraints iteratively using positional projection + velocity correction.
pub fn solve_joints(bodies: &mut [RigidBody], joints: &[Joint], dt: f32, iterations: usize) {
    if joints.is_empty() || bodies.is_empty() || dt <= 1e-6 {
        return;
    }
    let inv_dt = 1.0 / dt;
    for _ in 0..iterations.max(1) {
        for j in joints {
            match *j {
                Joint::Distance {
                    a,
                    b,
                    anchor_a,
                    anchor_b,
                    rest_len,
                    stiffness,
                } => {
                    if a >= bodies.len() || b >= bodies.len() || a == b {
                        continue;
                    }
                    let inv_a = if bodies[a].mass > 0.0 {
                        1.0 / bodies[a].mass
                    } else {
                        0.0
                    };
                    let inv_b = if bodies[b].mass > 0.0 {
                        1.0 / bodies[b].mass
                    } else {
                        0.0
                    };
                    let w_sum = inv_a + inv_b;
                    if w_sum <= 1e-8 {
                        continue;
                    }
                    let pa = bodies[a].position + bodies[a].rotation * anchor_a;
                    let pb = bodies[b].position + bodies[b].rotation * anchor_b;
                    let delta = pb - pa;
                    let dist = delta.length();
                    if dist <= 1e-6 {
                        continue;
                    }
                    let err = dist - rest_len.max(0.0);
                    let dir = delta / dist;
                    let corr = dir * (err * stiffness.clamp(0.0, 1.0) / w_sum);
                    if inv_a > 0.0 {
                        bodies[a].position += corr * inv_a;
                        let dv = corr * (inv_a * inv_dt * 0.045);
                        bodies[a].velocity += dv.clamp_length_max(0.6);
                        bodies[a].sleeping = false;
                    }
                    if inv_b > 0.0 {
                        bodies[b].position -= corr * inv_b;
                        let dv = corr * (inv_b * inv_dt * 0.045);
                        bodies[b].velocity -= dv.clamp_length_max(0.6);
                        bodies[b].sleeping = false;
                    }
                }
                Joint::Pin {
                    body,
                    local_anchor,
                    world_anchor,
                    stiffness,
                } => {
                    if body >= bodies.len() || bodies[body].mass <= 0.0 {
                        continue;
                    }
                    let p = bodies[body].position + bodies[body].rotation * local_anchor;
                    let err = world_anchor - p;
                    let s = stiffness.clamp(0.0, 1.0);
                    bodies[body].position += err * s;
                    // Dampen radial velocity along anchor error for smooth pendulum swing
                    bodies[body].velocity += err * (s * inv_dt * 0.22);
                    // Apply mild torque aligning local anchor toward vertical hang
                    let r = bodies[body].rotation * local_anchor;
                    if r.length_squared() > 1e-6 {
                        let tau = r.cross(err) * (s * 4.5);
                        bodies[body].angular_velocity += tau * dt;
                    }
                    bodies[body].sleeping = false;
                }
                Joint::Hinge {
                    body,
                    local_anchor,
                    world_anchor,
                    axis,
                    stiffness,
                } => {
                    if body >= bodies.len() || bodies[body].mass <= 0.0 {
                        continue;
                    }
                    let ax = axis.normalize_or(Vec3::Y);
                    let s = stiffness.clamp(0.0, 1.0);
                    let p = bodies[body].position + bodies[body].rotation * local_anchor;
                    let err = world_anchor - p;
                    bodies[body].position += err * s;
                    bodies[body].velocity += err * (s * inv_dt * 0.22);
                    // Keep angular velocity strictly parallel to hinge axis (door/sign swing)
                    let w = bodies[body].angular_velocity;
                    bodies[body].angular_velocity = ax * w.dot(ax);
                    // Align body local Y axis softly perpendicular or parallel to hinge axis
                    let curr_ax = bodies[body].rotation * Vec3::Y;
                    let tilt_err = curr_ax.cross(ax);
                    let q_fix = Quat::from_scaled_axis(tilt_err * (s * 0.35));
                    bodies[body].rotation = (q_fix * bodies[body].rotation).normalize();
                    bodies[body].sleeping = false;
                }
            }
        }
    }
}

/// Append a 5-body articulated ragdoll (pelvis, torso, head, left/right arms) into `world`.
/// Returns the indices of the created bodies.
pub fn build_ragdoll(world: &mut PhysicsWorld, prefix: &str, base_pos: Vec3) -> [usize; 5] {
    let i0 = world.bodies.len();
    let pelvis = RigidBody::dynamic(
        format!("{prefix}_pelvis"),
        BodyShape::Box {
            half_extents: Vec3::new(0.14, 0.10, 0.09),
        },
        base_pos + Vec3::new(0.0, 0.0, 0.0),
        12.0,
    );
    let torso = RigidBody::dynamic(
        format!("{prefix}_torso"),
        BodyShape::Box {
            half_extents: Vec3::new(0.16, 0.22, 0.10),
        },
        base_pos + Vec3::new(0.0, 0.36, 0.0),
        18.0,
    );
    let head = RigidBody::dynamic(
        format!("{prefix}_head"),
        BodyShape::Sphere { radius: 0.11 },
        base_pos + Vec3::new(0.0, 0.72, 0.0),
        5.0,
    );
    let arm_l = RigidBody::dynamic(
        format!("{prefix}_arm_l"),
        BodyShape::Capsule {
            radius: 0.055,
            half_height: 0.22,
        },
        base_pos + Vec3::new(-0.28, 0.34, 0.0),
        4.0,
    );
    let arm_r = RigidBody::dynamic(
        format!("{prefix}_arm_r"),
        BodyShape::Capsule {
            radius: 0.055,
            half_height: 0.22,
        },
        base_pos + Vec3::new(0.28, 0.34, 0.0),
        4.0,
    );
    world.bodies.extend([pelvis, torso, head, arm_l, arm_r]);

    world.joints.extend([
        Joint::Distance {
            a: i0,
            b: i0 + 1,
            anchor_a: Vec3::new(0.0, 0.10, 0.0),
            anchor_b: Vec3::new(0.0, -0.22, 0.0),
            rest_len: 0.04,
            stiffness: 0.94,
        },
        Joint::Distance {
            a: i0 + 1,
            b: i0 + 2,
            anchor_a: Vec3::new(0.0, 0.22, 0.0),
            anchor_b: Vec3::new(0.0, -0.11, 0.0),
            rest_len: 0.03,
            stiffness: 0.94,
        },
        Joint::Distance {
            a: i0 + 1,
            b: i0 + 3,
            anchor_a: Vec3::new(-0.16, 0.16, 0.0),
            anchor_b: Vec3::new(0.0, 0.22, 0.0),
            rest_len: 0.04,
            stiffness: 0.90,
        },
        Joint::Distance {
            a: i0 + 1,
            b: i0 + 4,
            anchor_a: Vec3::new(0.16, 0.16, 0.0),
            anchor_b: Vec3::new(0.0, 0.22, 0.0),
            rest_len: 0.04,
            stiffness: 0.90,
        },
    ]);
    [i0, i0 + 1, i0 + 2, i0 + 3, i0 + 4]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pendulum_pin_joint_swings_and_holds_radius() {
        let mut w = PhysicsWorld::default();
        let anchor = Vec3::new(0.0, 2.5, 0.0);
        let mut bob = RigidBody::dynamic(
            "pend_bob",
            BodyShape::Sphere { radius: 0.15 },
            Vec3::new(0.85, 2.2, 0.0),
            2.0,
        );
        bob.velocity = Vec3::ZERO;
        w.bodies.push(bob);
        let rest = (w.bodies[0].position - anchor).length();
        w.joints.push(Joint::Distance {
            a: 0,
            b: 1,
            anchor_a: Vec3::ZERO,
            anchor_b: Vec3::ZERO,
            rest_len: rest,
            stiffness: 0.98,
        });
        let mut pivot =
            RigidBody::dynamic("pivot", BodyShape::Sphere { radius: 0.05 }, anchor, 0.0);
        pivot.mass = 0.0;
        w.bodies.push(pivot);

        for _ in 0..90 {
            w.step(1.0 / 60.0, 6);
        }
        let d = (w.bodies[0].position - anchor).length();
        assert!((d - rest).abs() < 0.08, "pendulum stretched: {d} vs {rest}");
        assert!(w.bodies[0].position.x < 0.5, "pendulum did not swing");
    }

    #[test]
    fn ragdoll_joints_stay_connected_after_drop() {
        let mut w = PhysicsWorld::default();
        let ids = build_ragdoll(&mut w, "rd", Vec3::new(0.0, 1.4, 0.0));
        w.bodies[ids[1]].velocity = Vec3::new(1.2, 0.0, 0.0);
        for _ in 0..120 {
            w.step(1.0 / 60.0, 6);
        }
        let head_torso = (w.bodies[ids[2]].position - w.bodies[ids[1]].position).length();
        assert!(head_torso < 0.55, "ragdoll head detached: {head_torso}");
        assert!(
            w.bodies[ids[0]].position.y > -0.05,
            "ragdoll fell through ground"
        );
    }
}
