//! Lightweight deterministic ECS entity & transform store.
use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
pub struct Transform {
    pub position: [f32; 3],
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
        }
    }
}

impl Transform {
    pub fn from_pos(p: Vec3) -> Self {
        Self {
            position: p.to_array(),
            rotation: Quat::IDENTITY.to_array(),
            scale: [1.0, 1.0, 1.0],
        }
    }
    pub fn pos(&self) -> Vec3 {
        Vec3::from_array(self.position)
    }
    pub fn set_pos(&mut self, p: Vec3) {
        self.position = p.to_array();
    }
    pub fn quat(&self) -> Quat {
        Quat::from_array(self.rotation).normalize()
    }
    pub fn set_quat(&mut self, q: Quat) {
        self.rotation = q.normalize().to_array();
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TriggerShape {
    Sphere { radius: f32 },
    Box { half_extents: Vec3 },
}

impl TriggerShape {
    pub fn contains(&self, origin: Vec3, point: Vec3) -> bool {
        let d = point - origin;
        match *self {
            TriggerShape::Sphere { radius } => d.length_squared() <= radius * radius,
            TriggerShape::Box { half_extents } => {
                d.x.abs() <= half_extents.x
                    && d.y.abs() <= half_extents.y
                    && d.z.abs() <= half_extents.z
            }
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PatrolNpc {
    pub waypoints: Vec<Vec3>,
    #[serde(default = "default_npc_speed")]
    pub speed: f32,
    #[serde(default)]
    pub current_idx: usize,
    #[serde(default = "default_true")]
    pub looping: bool,
}

fn default_npc_speed() -> f32 {
    1.8
}
fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Entity {
    pub id: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub transform: Transform,
    #[serde(default = "default_true")]
    pub active: bool,
    /// Optional index into `rozz_physics::PhysicsWorld::bodies`.
    #[serde(default)]
    pub body_index: Option<usize>,
    #[serde(default)]
    pub trigger: Option<TriggerShape>,
    #[serde(default)]
    pub pickup_score: Option<i32>,
    #[serde(default)]
    pub health: Option<f32>,
    #[serde(default)]
    pub patrol: Option<PatrolNpc>,
    #[serde(default = "default_entity_color")]
    pub color: Vec3,
    #[serde(default)]
    pub box_half_extents: Option<Vec3>,
    #[serde(default)]
    pub sphere_radius: Option<f32>,
}

fn default_entity_color() -> Vec3 {
    Vec3::new(0.75, 0.72, 0.68)
}

impl Entity {
    pub fn has_tag(&self, tag: &str) -> bool {
        self.tags.iter().any(|t| t == tag)
    }
}
