//! 1st/3rd-person capsule character controller with coyote-time jump,
//! sliding AABB/Sphere collision resolution, and spring-arm camera helper.
use glam::Vec3;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize)]
pub struct InputFrame {
    /// Local forward/back (-1..+1) and right/left (-1..+1) movement axes.
    pub move_forward: f32,
    pub move_right: f32,
    /// World yaw delta (radians) applied this tick.
    pub yaw_delta: f32,
    pub pitch_delta: f32,
    pub sprint: bool,
    pub jump: bool,
    pub interact: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CameraMode {
    FirstPerson,
    ThirdPerson,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CharacterController {
    /// Feet/base world position of the capsule.
    pub position: Vec3,
    #[serde(default)]
    pub velocity: Vec3,
    #[serde(default)]
    pub yaw: f32,
    #[serde(default)]
    pub pitch: f32,
    #[serde(default = "default_radius")]
    pub radius: f32,
    #[serde(default = "default_height")]
    pub height: f32,
    #[serde(default = "default_walk_speed")]
    pub walk_speed: f32,
    #[serde(default = "default_sprint_speed")]
    pub sprint_speed: f32,
    #[serde(default = "default_jump_speed")]
    pub jump_speed: f32,
    #[serde(default = "default_gravity")]
    pub gravity: f32,
    #[serde(default)]
    pub grounded: bool,
    #[serde(default)]
    pub coyote_timer: f32,
    #[serde(default)]
    pub step_accum: f32,
    #[serde(default = "default_cam_mode")]
    pub camera_mode: CameraMode,
    #[serde(default = "default_arm_dist")]
    pub third_person_dist: f32,
}

fn default_radius() -> f32 {
    0.34
}
fn default_height() -> f32 {
    1.76
}
fn default_walk_speed() -> f32 {
    3.6
}
fn default_sprint_speed() -> f32 {
    6.2
}
fn default_jump_speed() -> f32 {
    5.4
}
fn default_gravity() -> f32 {
    -15.5
}
fn default_cam_mode() -> CameraMode {
    CameraMode::ThirdPerson
}
fn default_arm_dist() -> f32 {
    3.2
}

impl Default for CharacterController {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            yaw: 0.0,
            pitch: -0.14,
            radius: default_radius(),
            height: default_height(),
            walk_speed: default_walk_speed(),
            sprint_speed: default_sprint_speed(),
            jump_speed: default_jump_speed(),
            gravity: default_gravity(),
            grounded: true,
            coyote_timer: 0.12,
            step_accum: 0.0,
            camera_mode: default_cam_mode(),
            third_person_dist: default_arm_dist(),
        }
    }
}

pub struct StepEvents {
    pub jumped: bool,
    pub landed: bool,
    pub footstep: bool,
}

impl CharacterController {
    pub fn center(&self) -> Vec3 {
        self.position + Vec3::new(0.0, self.height * 0.5, 0.0)
    }

    pub fn eye_position(&self) -> Vec3 {
        self.position + Vec3::new(0.0, self.height * 0.90, 0.0)
    }

    pub fn forward(&self) -> Vec3 {
        Vec3::new(self.yaw.sin(), 0.0, -self.yaw.cos()).normalize_or(Vec3::NEG_Z)
    }

    pub fn camera_eye_target(&self) -> (Vec3, Vec3) {
        let look = Vec3::new(
            self.yaw.sin() * self.pitch.cos(),
            self.pitch.sin(),
            -self.yaw.cos() * self.pitch.cos(),
        )
        .normalize_or(Vec3::NEG_Z);
        let eye_anchor = self.eye_position();
        match self.camera_mode {
            CameraMode::FirstPerson => (eye_anchor, eye_anchor + look * 4.0),
            CameraMode::ThirdPerson => {
                let target = self.position + Vec3::new(0.0, self.height * 0.72, 0.0);
                let eye = target - look * self.third_person_dist + Vec3::new(0.0, 0.65, 0.0);
                (eye, target)
            }
        }
    }

    /// Advance the capsule controller with sliding collision against ground & static AABBs.
    pub fn step(
        &mut self,
        dt: f32,
        input: InputFrame,
        ground_y: f32,
        solid_boxes: &[(Vec3, Vec3)], // (center, half_extents)
    ) -> StepEvents {
        let was_grounded = self.grounded;
        self.yaw += input.yaw_delta;
        self.pitch = (self.pitch + input.pitch_delta).clamp(-1.25, 1.15);

        let fwd = self.forward();
        let right = Vec3::new(-fwd.z, 0.0, fwd.x);
        let wish = (fwd * input.move_forward + right * input.move_right).clamp_length_max(1.0);
        let speed = if input.sprint {
            self.sprint_speed
        } else {
            self.walk_speed
        };
        let target_vx = wish.x * speed;
        let target_vz = wish.z * speed;
        let accel = if self.grounded { 14.0 } else { 4.5 };
        let blend = (accel * dt).min(1.0);
        self.velocity.x += (target_vx - self.velocity.x) * blend;
        self.velocity.z += (target_vz - self.velocity.z) * blend;

        if self.grounded {
            self.coyote_timer = 0.12;
        } else {
            self.coyote_timer = (self.coyote_timer - dt).max(0.0);
        }

        let mut jumped = false;
        if input.jump && self.coyote_timer > 0.0 {
            self.velocity.y = self.jump_speed;
            self.grounded = false;
            self.coyote_timer = 0.0;
            jumped = true;
        }

        self.velocity.y += self.gravity * dt;
        self.position += self.velocity * dt;

        // Ground collision
        if self.position.y <= ground_y {
            self.position.y = ground_y;
            if self.velocity.y < 0.0 {
                self.velocity.y = 0.0;
            }
            self.grounded = true;
        } else {
            self.grounded = false;
        }

        // Sliding capsule-vs-AABB resolution (supports stepping onto low ledges!)
        for &(b_center, half) in solid_boxes {
            let min = b_center - half;
            let max = b_center + half;
            // Vertical overlap check (allow step-up <= 0.30 m)
            if self.position.y + self.height <= min.y || self.position.y >= max.y {
                continue;
            }
            let closest_x = self.position.x.clamp(min.x, max.x);
            let closest_z = self.position.z.clamp(min.z, max.z);
            let dx = self.position.x - closest_x;
            let dz = self.position.z - closest_z;
            let d2 = dx * dx + dz * dz;
            if d2 < self.radius * self.radius {
                // Step smoothly onto top if close to box top
                if max.y - self.position.y <= 0.32 && self.velocity.y <= 0.5 {
                    self.position.y = max.y;
                    self.velocity.y = 0.0;
                    self.grounded = true;
                    continue;
                }
                if d2 > 1e-8 {
                    let d = d2.sqrt();
                    let push = self.radius - d;
                    let nx = dx / d;
                    let nz = dz / d;
                    self.position.x += nx * push;
                    self.position.z += nz * push;
                    let vn = self.velocity.x * nx + self.velocity.z * nz;
                    if vn < 0.0 {
                        self.velocity.x -= nx * vn;
                        self.velocity.z -= nz * vn;
                    }
                } else {
                    self.position.x = max.x + self.radius;
                }
            }
        }

        let landed = !was_grounded && self.grounded;
        let h_speed =
            (self.velocity.x * self.velocity.x + self.velocity.z * self.velocity.z).sqrt();
        let mut footstep = false;
        if self.grounded && h_speed > 0.6 {
            self.step_accum += h_speed * dt;
            let stride = if input.sprint { 1.45 } else { 1.05 };
            if self.step_accum >= stride {
                self.step_accum -= stride;
                footstep = true;
            }
        } else {
            self.step_accum = 0.0;
        }
        StepEvents {
            jumped,
            landed,
            footstep,
        }
    }
}
