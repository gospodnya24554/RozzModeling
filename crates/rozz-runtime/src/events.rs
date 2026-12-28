//! Deterministic event bus and data-driven gameplay rules (JSON-authored).
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct GameEvent {
    pub time_s: f32,
    pub kind: String,
    pub source: String,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(tag = "when", rename_all = "snake_case")]
pub enum RuleTrigger {
    TriggerEnter { trigger_id: String },
    TriggerExit { trigger_id: String },
    Pickup { entity_id: String },
    InteractNear { entity_id: String, radius: f32 },
    TimeReached { time_s: f32 },
    ScoreAtLeast { score: i32 },
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(tag = "do", rename_all = "snake_case")]
pub enum RuleAction {
    EmitEvent {
        kind: String,
        detail: String,
    },
    PlaySfx {
        cue: String,
    },
    AddScore {
        amount: i32,
    },
    SetFlag {
        name: String,
        value: bool,
    },
    Despawn {
        entity_id: String,
    },
    ApplyImpulse {
        body_index: usize,
        impulse: [f32; 3],
    },
    SetVelocity {
        body_index: usize,
        velocity: [f32; 3],
    },
    MoveEntity {
        entity_id: String,
        delta: [f32; 3],
    },
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct GameRule {
    pub id: String,
    pub trigger: RuleTrigger,
    pub actions: Vec<RuleAction>,
    #[serde(default = "default_true")]
    pub once: bool,
    #[serde(default)]
    pub fired: bool,
}

fn default_true() -> bool {
    true
}
