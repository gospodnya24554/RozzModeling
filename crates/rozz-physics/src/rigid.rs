//! Deterministic symplectic Euler + sequential impulse rigid-body solver.
use crate::collision::{self, Contact};
use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BodyShape {
    Sphere { radius: f32 },
    Box { half_extents: Vec3 },
    Capsule { radius: f32, half_height: f32 },
}

impl BodyShape {
    pub fn bounding_radius(self) -> f32 {
        match self {
            BodyShape::Sphere { radius } => radius,
            BodyShape::Box { half_extents } => half_extents.length(),
            BodyShape::Capsule {
                radius,
                half_height,
            } => radius + half_height,
        }
    }

    pub fn inv_inertia_scalar(self, inv_mass: f32) -> f32 {
        if inv_mass <= 0.0 {
            return 0.0;
        }
        let m = 1.0 / inv_mass;
        let i = match self {
            BodyShape::Sphere { radius } => 0.4 * m * radius * radius,
            BodyShape::Box { half_extents: h } => {
                let s = 2.0 * h;
                m * (s.x * s.x + s.y * s.y + s.z * s.z) / 18.0
            }
            BodyShape::Capsule {
                radius,
                half_height,
            } => m * (0.4 * radius * radius + 0.5 * half_height * half_height),
        };
        if i > 1e-6 {
            1.0 / i
        } else {
            0.0
        }
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct RigidBody {
    pub id: String,
    pub shape: BodyShape,
    pub position: Vec3,
    #[serde(default = "identity_quat")]
    pub rotation: Quat,
    #[serde(default)]
    pub velocity: Vec3,
    #[serde(default)]
    pub angular_velocity: Vec3,
    /// Mass in kg; 0.0 = static immovable body.
    pub mass: f32,
    #[serde(default = "default_restitution")]
    pub restitution: f32,
    #[serde(default = "default_friction")]
    pub friction: f32,
    #[serde(default)]
    pub sleeping: bool,
    #[serde(default)]
    sleep_timer: f32,
}

fn identity_quat() -> Quat {
    Quat::IDENTITY
}
fn default_restitution() -> f32 {
    0.35
}
fn default_friction() -> f32 {
    0.55
}

impl RigidBody {
    pub fn dynamic(id: impl Into<String>, shape: BodyShape, position: Vec3, mass: f32) -> Self {
        Self {
            id: id.into(),
            shape,
            position,
            rotation: Quat::IDENTITY,
            velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            mass: mass.max(0.01),
            restitution: 0.35,
            friction: 0.55,
            sleeping: false,
            sleep_timer: 0.0,
        }
    }

    pub fn inv_mass(&self) -> f32 {
        if self.mass > 0.0 && !self.sleeping {
            1.0 / self.mass
        } else {
            0.0
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PhysicsWorld {
    #[serde(default = "default_gravity")]
    pub gravity: Vec3,
    #[serde(default)]
    pub ground_y: f32,
    #[serde(default = "default_ground_restitution")]
    pub ground_restitution: f32,
    #[serde(default = "default_ground_friction")]
    pub ground_friction: f32,
    #[serde(default)]
    pub bodies: Vec<RigidBody>,
    #[serde(default)]
    pub joints: Vec<crate::joints::Joint>,
    #[serde(default)]
    pub time: f32,
}

fn default_gravity() -> Vec3 {
    Vec3::new(0.0, -9.81, 0.0)
}
fn default_ground_restitution() -> f32 {
    0.30
}
fn default_ground_friction() -> f32 {
    0.65
}

impl Default for PhysicsWorld {
    fn default() -> Self {
        Self {
            gravity: default_gravity(),
            ground_y: 0.0,
            ground_restitution: default_ground_restitution(),
            ground_friction: default_ground_friction(),
            bodies: Vec::new(),
            joints: Vec::new(),
            time: 0.0,
        }
    }
}

impl PhysicsWorld {
    /// Advance deterministically using fixed substeps (recommended: substeps = 4..=8).
    pub fn step(&mut self, dt: f32, substeps: u32) {
        let n = substeps.max(1);
        let h = dt.clamp(1e-5, 0.1) / n as f32;
        for _ in 0..n {
            self.substep(h);
        }
        self.time += dt.max(0.0);
    }

    fn substep(&mut self, dt: f32) {
        // 1. Integrate forces & velocities (symplectic Euler + mild air drag).
        let lin_damp = (1.0 - 0.08 * dt).max(0.0);
        let ang_damp = (1.0 - 0.25 * dt).max(0.0);
        for b in &mut self.bodies {
            if b.mass <= 0.0 || b.sleeping {
                continue;
            }
            b.velocity += self.gravity * dt;
            b.velocity *= lin_damp;
            b.angular_velocity *= ang_damp;
            b.position += b.velocity * dt;
            let w = b.angular_velocity;
            let w_len = w.length();
            if w_len > 1e-6 {
                let dq = Quat::from_axis_angle(w / w_len, w_len * dt);
                b.rotation = (dq * b.rotation).normalize();
            }
        }

        // 2. Gather ground & pair contacts (broadphase bounding sphere reject).
        let count = self.bodies.len();
        let mut contacts: Vec<Contact> = Vec::with_capacity(count * 4);
        for i in 0..count {
            let b = &self.bodies[i];
            if b.mass <= 0.0 {
                continue;
            }
            match b.shape {
                BodyShape::Sphere { radius } => {
                    if let Some(c) = collision::sphere_plane(i, b.position, radius, self.ground_y) {
                        contacts.push(c);
                    }
                }
                BodyShape::Box { half_extents } => {
                    collision::box_plane(
                        i,
                        b.position,
                        b.rotation,
                        half_extents,
                        self.ground_y,
                        &mut contacts,
                    );
                }
                BodyShape::Capsule {
                    radius,
                    half_height,
                } => {
                    collision::capsule_plane(
                        i,
                        b.position,
                        b.rotation,
                        radius,
                        half_height,
                        self.ground_y,
                        &mut contacts,
                    );
                }
            }
        }
        for i in 0..count {
            for j in (i + 1)..count {
                let a = &self.bodies[i];
                let b = &self.bodies[j];
                if (a.mass <= 0.0 || a.sleeping) && (b.mass <= 0.0 || b.sleeping) {
                    continue;
                }
                let r_sum = a.shape.bounding_radius() + b.shape.bounding_radius();
                if (a.position - b.position).length_squared() > r_sum * r_sum {
                    continue;
                }
                let hit = match (a.shape, b.shape) {
                    (BodyShape::Sphere { radius: ra }, BodyShape::Sphere { radius: rb }) => {
                        collision::sphere_sphere(i, a.position, ra, j, b.position, rb)
                    }
                    (BodyShape::Sphere { radius: sr }, BodyShape::Box { half_extents: bh }) => {
                        collision::sphere_box(i, a.position, sr, j, b.position, b.rotation, bh)
                    }
                    (BodyShape::Box { half_extents: ah }, BodyShape::Sphere { radius: sr }) => {
                        collision::sphere_box(j, b.position, sr, i, a.position, a.rotation, ah)
                    }
                    (BodyShape::Box { half_extents: ha }, BodyShape::Box { half_extents: hb }) => {
                        collision::box_box_manifold(
                            i,
                            a.position,
                            a.rotation,
                            ha,
                            j,
                            b.position,
                            b.rotation,
                            hb,
                            &mut contacts,
                        );
                        None
                    }
                    _ => {
                        // Capsule envelope fallback for smooth robust deflection
                        collision::sphere_sphere(
                            i,
                            a.position,
                            a.shape.bounding_radius() * 0.72,
                            j,
                            b.position,
                            b.shape.bounding_radius() * 0.72,
                        )
                    }
                };
                if let Some(c) = hit {
                    contacts.push(c);
                }
            }
        }

        // 3. Sequential impulse resolution (12 iterations for rock-solid resting stacks).
        for _ in 0..12 {
            for c in &contacts {
                self.solve_contact(c);
            }
        }

        // 4. Positional correction (Baumgarte slop prevents sinking & jitter).
        //    Divide by contact count per body so multi-corner box manifolds never over-correct.
        const SLOP: f32 = 0.001;
        const PERCENT: f32 = 0.65;
        let mut counts = vec![0u32; count];
        for c in &contacts {
            counts[c.a] += 1;
            if let Some(bi) = c.b {
                counts[bi] += 1;
            }
        }
        for c in &contacts {
            let pen = (c.penetration - SLOP).max(0.0);
            if pen <= 0.0 {
                continue;
            }
            let inv_a = self.bodies[c.a].inv_mass() / counts[c.a].max(1) as f32;
            let inv_b = c.b.map_or(0.0, |bi| {
                self.bodies[bi].inv_mass() / counts[bi].max(1) as f32
            });
            let inv_sum = inv_a + inv_b;
            if inv_sum <= 1e-8 {
                continue;
            }
            let corr = c.normal * (PERCENT * pen / inv_sum);
            if inv_a > 0.0 {
                self.bodies[c.a].position += corr * inv_a;
            }
            if let Some(bi) = c.b {
                if inv_b > 0.0 {
                    self.bodies[bi].position -= corr * inv_b;
                }
            }
        }

        // Solve rigid-body joints (Distance / Pin / Hinge constraints)
        crate::joints::solve_joints(&mut self.bodies, &self.joints, dt, 6);

        // 5. Update sleep state cleanly for calm resting piles.
        for b in &mut self.bodies {
            if b.mass <= 0.0 {
                continue;
            }
            let speed = b.velocity.length() + b.angular_velocity.length() * 0.25;
            if speed < 0.06 {
                b.sleep_timer += dt;
                if b.sleep_timer > 0.75 {
                    b.sleeping = true;
                    b.velocity = Vec3::ZERO;
                    b.angular_velocity = Vec3::ZERO;
                }
            } else {
                b.sleep_timer = 0.0;
                b.sleeping = false;
            }
        }
    }

    fn solve_contact(&mut self, c: &Contact) {
        let a_pos = self.bodies[c.a].position;
        let a_vel = self.bodies[c.a].velocity;
        let a_ang = self.bodies[c.a].angular_velocity;
        let a_inv_m = if self.bodies[c.a].mass > 0.0 {
            1.0 / self.bodies[c.a].mass
        } else {
            0.0
        };
        let a_inv_i = self.bodies[c.a].shape.inv_inertia_scalar(a_inv_m);
        let a_rest = self.bodies[c.a].restitution;
        let a_fric = self.bodies[c.a].friction;

        let (b_pos, b_vel, b_ang, b_inv_m, b_inv_i, b_rest, b_fric) = match c.b {
            Some(bi) => {
                let b = &self.bodies[bi];
                let im = if b.mass > 0.0 { 1.0 / b.mass } else { 0.0 };
                (
                    b.position,
                    b.velocity,
                    b.angular_velocity,
                    im,
                    b.shape.inv_inertia_scalar(im),
                    b.restitution,
                    b.friction,
                )
            }
            None => (
                c.point,
                Vec3::ZERO,
                Vec3::ZERO,
                0.0,
                0.0,
                self.ground_restitution,
                self.ground_friction,
            ),
        };
        if a_inv_m + b_inv_m <= 1e-8 {
            return;
        }
        let ra = c.point - a_pos;
        let rb = c.point - b_pos;
        let va = a_vel + a_ang.cross(ra);
        let vb = b_vel + b_ang.cross(rb);
        let rv = va - vb;
        let vel_along_n = rv.dot(c.normal);
        if vel_along_n > 0.0 {
            return;
        }

        // Wake sleeping bodies on meaningful impact.
        if vel_along_n < -0.18 {
            self.bodies[c.a].sleeping = false;
            self.bodies[c.a].sleep_timer = 0.0;
            if let Some(bi) = c.b {
                self.bodies[bi].sleeping = false;
                self.bodies[bi].sleep_timer = 0.0;
            }
        }

        let e = if vel_along_n.abs() < 0.85 {
            0.0
        } else {
            a_rest.min(b_rest)
        };
        let ra_cn = ra.cross(c.normal);
        let rb_cn = rb.cross(c.normal);
        let denom =
            a_inv_m + b_inv_m + ra_cn.length_squared() * a_inv_i + rb_cn.length_squared() * b_inv_i;
        let j = -(1.0 + e) * vel_along_n / denom.max(1e-8);
        let impulse = c.normal * j;

        if a_inv_m > 0.0 {
            self.bodies[c.a].velocity += impulse * a_inv_m;
            self.bodies[c.a].angular_velocity += ra.cross(impulse) * a_inv_i;
        }
        if let Some(bi) = c.b {
            if b_inv_m > 0.0 {
                self.bodies[bi].velocity -= impulse * b_inv_m;
                self.bodies[bi].angular_velocity -= rb.cross(impulse) * b_inv_i;
            }
        }

        // Coulomb tangential friction impulse + natural rolling torque.
        let t_raw = rv - c.normal * rv.dot(c.normal);
        let t_len = t_raw.length();
        if t_len > 1e-5 {
            let tangent = t_raw / t_len;
            let ra_ct = ra.cross(tangent);
            let rb_ct = rb.cross(tangent);
            let t_denom = a_inv_m
                + b_inv_m
                + ra_ct.length_squared() * a_inv_i
                + rb_ct.length_squared() * b_inv_i;
            let jt_raw = -rv.dot(tangent) / t_denom.max(1e-8);
            let mu = (a_fric * b_fric).sqrt();
            let jt = jt_raw.clamp(-j * mu, j * mu);
            let f_imp = tangent * jt;
            if a_inv_m > 0.0 {
                self.bodies[c.a].velocity += f_imp * a_inv_m;
                self.bodies[c.a].angular_velocity += ra.cross(f_imp) * a_inv_i;
            }
            if let Some(bi) = c.b {
                if b_inv_m > 0.0 {
                    self.bodies[bi].velocity -= f_imp * b_inv_m;
                    self.bodies[bi].angular_velocity -= rb.cross(f_imp) * b_inv_i;
                }
            }
        }
    }
}
