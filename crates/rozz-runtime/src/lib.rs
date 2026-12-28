//! Unified deterministic Game Runtime for RozzModeling (100% MIT, zero external runtime deps).
//!
//! Combines:
//!   - Lightweight ECS entities & scene transforms (`ecs`)
//!   - 1st/3rd-person capsule character controller with coyote jump & sliding collision (`character`)
//!   - Analytic world raycasting (`raycast`)
//!   - Trigger volumes (`on_enter`, `on_stay`, `on_exit`), pickups, score, flags & JSON rules (`events`)
//!   - Full `rozz-physics` coupling (rigid bodies, joints, ragdolls, XPBD cloth & hair)
//!   - Procedural 44.1 kHz 16-bit PCM WAV SFX synthesizer (`audio`)
pub mod audio;
pub mod character;
pub mod ecs;
pub mod events;
pub mod raycast;

pub use audio::{synthesize_wav_bytes, write_wav, SfxEvent};
pub use character::{CameraMode, CharacterController, InputFrame};
pub use ecs::{Entity, PatrolNpc, Transform, TriggerShape};
pub use events::{GameEvent, GameRule, RuleAction, RuleTrigger};
pub use raycast::{ray_aabb, ray_plane, ray_sphere, RayHit};

use glam::Vec3;
use rozz_physics::{BodyShape, PhysicsWorld};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct GameWorld {
    #[serde(default)]
    pub player: CharacterController,
    #[serde(default)]
    pub physics: PhysicsWorld,
    #[serde(default)]
    pub entities: Vec<Entity>,
    #[serde(default)]
    pub rules: Vec<GameRule>,
    #[serde(default)]
    pub score: i32,
    #[serde(default)]
    pub flags: BTreeMap<String, bool>,
    #[serde(default)]
    pub time_s: f32,
    #[serde(default)]
    pub active_triggers: BTreeSet<String>,
    #[serde(default)]
    pub event_log: Vec<GameEvent>,
    #[serde(skip)]
    pub sfx_log: Vec<SfxEvent>,
}

impl Default for GameWorld {
    fn default() -> Self {
        Self {
            player: CharacterController::default(),
            physics: PhysicsWorld::default(),
            entities: Vec::new(),
            rules: Vec::new(),
            score: 0,
            flags: BTreeMap::new(),
            time_s: 0.0,
            active_triggers: BTreeSet::new(),
            event_log: Vec::new(),
            sfx_log: Vec::new(),
        }
    }
}

impl GameWorld {
    fn log_event(
        &mut self,
        kind: impl Into<String>,
        source: impl Into<String>,
        detail: impl Into<String>,
    ) {
        self.event_log.push(GameEvent {
            time_s: self.time_s,
            kind: kind.into(),
            source: source.into(),
            detail: detail.into(),
        });
    }

    fn log_sfx(&mut self, cue: impl Into<String>, gain: f32) {
        self.sfx_log.push(SfxEvent {
            time_s: self.time_s,
            cue: cue.into(),
            gain,
        });
    }

    /// Collect static AABBs from active non-trigger box entities for sliding player collision.
    fn collect_solid_boxes(&self) -> Vec<(Vec3, Vec3)> {
        let mut out = Vec::new();
        for e in &self.entities {
            if !e.active || e.trigger.is_some() || e.pickup_score.is_some() {
                continue;
            }
            if let Some(he) = e.box_half_extents {
                out.push((e.transform.pos(), he));
            }
        }
        out
    }

    /// Perform closest-hit raycast across ground plane and all active entity shapes.
    pub fn raycast(&self, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<RayHit> {
        let d = dir.normalize_or(Vec3::NEG_Z);
        let mut best = ray_plane(origin, d, self.physics.ground_y, max_dist);
        for e in &self.entities {
            if !e.active || e.trigger.is_some() {
                continue;
            }
            let pos = e.transform.pos();
            let hit = if let Some(he) = e.box_half_extents {
                ray_aabb(&e.id, origin, d, pos, he, max_dist)
            } else if let Some(r) = e.sphere_radius {
                ray_sphere(&e.id, origin, d, pos, r, max_dist)
            } else {
                None
            };
            if let Some(h) = hit {
                if best.as_ref().is_none_or(|b| h.distance < b.distance) {
                    best = Some(h);
                }
            }
        }
        best
    }

    fn apply_actions(&mut self, rule_id: &str, actions: Vec<RuleAction>) {
        for act in actions {
            match act {
                RuleAction::EmitEvent { kind, detail } => {
                    self.log_event(kind, rule_id.to_string(), detail);
                }
                RuleAction::PlaySfx { cue } => {
                    self.log_sfx(cue, 0.85);
                }
                RuleAction::AddScore { amount } => {
                    self.score += amount;
                    self.log_event("score", rule_id.to_string(), format!("{}", self.score));
                }
                RuleAction::SetFlag { name, value } => {
                    self.flags.insert(name.clone(), value);
                    self.log_event("flag", name, format!("{value}"));
                }
                RuleAction::Despawn { entity_id } => {
                    if let Some(e) = self.entities.iter_mut().find(|e| e.id == entity_id) {
                        e.active = false;
                        self.log_event("despawn", entity_id, "removed");
                    }
                }
                RuleAction::ApplyImpulse {
                    body_index,
                    impulse,
                } => {
                    if let Some(b) = self.physics.bodies.get_mut(body_index) {
                        let inv_m = if b.mass > 0.0 { 1.0 / b.mass } else { 0.0 };
                        b.velocity += Vec3::from_array(impulse) * inv_m;
                        b.sleeping = false;
                    }
                }
                RuleAction::SetVelocity {
                    body_index,
                    velocity,
                } => {
                    if let Some(b) = self.physics.bodies.get_mut(body_index) {
                        b.velocity = Vec3::from_array(velocity);
                        b.sleeping = false;
                    }
                }
                RuleAction::MoveEntity { entity_id, delta } => {
                    if let Some(e) = self.entities.iter_mut().find(|e| e.id == entity_id) {
                        let p = e.transform.pos() + Vec3::from_array(delta);
                        e.transform.set_pos(p);
                        if let Some(bi) = e.body_index {
                            if let Some(b) = self.physics.bodies.get_mut(bi) {
                                b.position = p;
                                b.sleeping = false;
                            }
                        }
                    }
                }
            }
        }
    }

    /// Execute one deterministic fixed-timestep game tick.
    pub fn fixed_step(&mut self, dt: f32, input: InputFrame) {
        let dt = dt.clamp(1e-4, 0.05);

        // 1. Capsule character controller + SFX cues
        let solids = self.collect_solid_boxes();
        let step_ev = self.player.step(dt, input, self.physics.ground_y, &solids);
        if step_ev.jumped {
            self.log_event("jump", "player", "airborne");
            self.log_sfx("jump", 0.72);
        }
        if step_ev.landed {
            self.log_event("land", "player", "grounded");
            self.log_sfx("land", 0.80);
        }
        if step_ev.footstep {
            self.log_sfx("footstep", 0.42);
        }

        // Player gently pushes dynamic physics spheres/crates on contact
        let p_center = self.player.center();
        for b in &mut self.physics.bodies {
            if b.mass <= 0.0 {
                continue;
            }
            let r_b = match b.shape {
                BodyShape::Sphere { radius } => radius,
                BodyShape::Box { half_extents } => half_extents.x.max(half_extents.z),
                BodyShape::Capsule { radius, .. } => radius,
            };
            let d = b.position - p_center;
            let horiz = Vec3::new(d.x, 0.0, d.z);
            let min_d = self.player.radius + r_b;
            if d.y.abs() < self.player.height * 0.6
                && horiz.length() < min_d
                && horiz.length() > 1e-4
            {
                let n = horiz.normalize();
                let push = (min_d - horiz.length()).max(0.0);
                b.position += n * push;
                b.velocity += n * 2.2;
                b.sleeping = false;
            }
        }

        // 2. NPC waypoint patrols
        for e in &mut self.entities {
            if !e.active {
                continue;
            }
            if let Some(ref mut npc) = e.patrol {
                if !npc.waypoints.is_empty() {
                    let target = npc.waypoints[npc.current_idx % npc.waypoints.len()];
                    let cur = e.transform.pos();
                    let delta = target - cur;
                    let dist = delta.length();
                    let move_step = npc.speed * dt;
                    if dist <= move_step {
                        e.transform.set_pos(target);
                        if npc.current_idx + 1 < npc.waypoints.len() {
                            npc.current_idx += 1;
                        } else if npc.looping {
                            npc.current_idx = 0;
                        }
                    } else if dist > 1e-5 {
                        e.transform.set_pos(cur + (delta / dist) * move_step);
                    }
                }
            }
        }

        // 3. Step rigid-body physics, joints & ragdolls
        self.physics.step(dt, 4);

        // 4. Sync ECS transforms from linked physics bodies
        for e in &mut self.entities {
            if let Some(bi) = e.body_index {
                if let Some(b) = self.physics.bodies.get(bi) {
                    e.transform.set_pos(b.position);
                    e.transform.set_quat(b.rotation);
                }
            }
        }

        // 5. Evaluate triggers & pickups
        let mut entered = Vec::new();
        let mut exited = Vec::new();
        let mut picked = Vec::new();
        let player_pt = self.player.center();

        for e in &mut self.entities {
            if !e.active {
                continue;
            }
            if let Some(pts) = e.pickup_score {
                let pick_r = e.sphere_radius.unwrap_or(0.5) + self.player.radius + 0.35;
                if (e.transform.pos() - player_pt).length() <= pick_r {
                    e.active = false;
                    self.score += pts;
                    picked.push((e.id.clone(), pts));
                }
            }
            if let Some(ref trig) = e.trigger {
                let inside = trig.contains(e.transform.pos(), player_pt);
                let was_in = self.active_triggers.contains(&e.id);
                if inside && !was_in {
                    self.active_triggers.insert(e.id.clone());
                    entered.push(e.id.clone());
                } else if !inside && was_in {
                    self.active_triggers.remove(&e.id);
                    exited.push(e.id.clone());
                }
            }
        }

        for (pid, pts) in &picked {
            self.log_event(
                "pickup",
                pid.clone(),
                format!("+{pts} (score={})", self.score),
            );
            self.log_sfx("pickup", 0.90);
        }
        for tid in &entered {
            self.log_event("trigger_enter", tid.clone(), "player entered");
        }
        for tid in &exited {
            self.log_event("trigger_exit", tid.clone(), "player exited");
        }

        // 6. Fire matching gameplay rules
        let mut to_fire: Vec<(String, Vec<RuleAction>)> = Vec::new();
        for r in &mut self.rules {
            if r.once && r.fired {
                continue;
            }
            let hit = match &r.trigger {
                RuleTrigger::TriggerEnter { trigger_id } => entered.contains(trigger_id),
                RuleTrigger::TriggerExit { trigger_id } => exited.contains(trigger_id),
                RuleTrigger::Pickup { entity_id } => picked.iter().any(|(id, _)| id == entity_id),
                RuleTrigger::InteractNear { entity_id, radius } => {
                    input.interact
                        && self.entities.iter().any(|e| {
                            e.active
                                && e.id == *entity_id
                                && (e.transform.pos() - player_pt).length() <= *radius
                        })
                }
                RuleTrigger::TimeReached { time_s } => self.time_s >= *time_s,
                RuleTrigger::ScoreAtLeast { score } => self.score >= *score,
            };
            if hit {
                r.fired = true;
                to_fire.push((r.id.clone(), r.actions.clone()));
            }
        }
        for (rid, acts) in to_fire {
            self.apply_actions(&rid, acts);
        }

        self.time_s += dt;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rozz_physics::RigidBody;

    #[test]
    fn capsule_controller_walks_jumps_and_slides_around_box() {
        let mut cc = CharacterController::default();
        let wall = vec![(Vec3::new(0.0, 0.9, -1.5), Vec3::new(1.0, 0.9, 0.25))];
        let fwd = InputFrame {
            move_forward: 1.0,
            ..Default::default()
        };
        for _ in 0..45 {
            cc.step(1.0 / 60.0, fwd, 0.0, &wall);
        }
        assert!(
            cc.position.z > -1.25 + cc.radius - 0.05,
            "player clipped through wall: {}",
            cc.position.z
        );

        let jump = InputFrame {
            jump: true,
            ..Default::default()
        };
        let ev = cc.step(1.0 / 60.0, jump, 0.0, &wall);
        assert!(ev.jumped);
        assert!(!cc.grounded);
        for _ in 0..15 {
            cc.step(1.0 / 60.0, InputFrame::default(), 0.0, &wall);
        }
        assert!(
            cc.position.y > 0.25,
            "jump height too low: {}",
            cc.position.y
        );
    }

    #[test]
    fn raycast_hits_closest_entity_and_ground() {
        let mut w = GameWorld::default();
        w.entities.push(Entity {
            id: "crate_near".into(),
            tags: vec![],
            transform: Transform::from_pos(Vec3::new(0.0, 0.5, -2.0)),
            active: true,
            body_index: None,
            trigger: None,
            pickup_score: None,
            health: None,
            patrol: None,
            color: Vec3::ONE,
            box_half_extents: Some(Vec3::splat(0.5)),
            sphere_radius: None,
        });
        let hit = w
            .raycast(Vec3::new(0.0, 0.5, 0.0), Vec3::NEG_Z, 10.0)
            .unwrap();
        assert_eq!(hit.id, "crate_near");
        assert!((hit.distance - 1.5).abs() < 1e-4);

        let g = w
            .raycast(Vec3::new(5.0, 2.0, 0.0), Vec3::NEG_Y, 10.0)
            .unwrap();
        assert_eq!(g.id, "ground");
        assert!((g.distance - 2.0).abs() < 1e-4);
    }

    #[test]
    fn triggers_pickups_rules_and_wav_audio_work_end_to_end() {
        let mut w = GameWorld::default();
        w.physics.bodies.push(RigidBody::dynamic(
            "door",
            BodyShape::Box {
                half_extents: Vec3::new(0.5, 1.0, 0.1),
            },
            Vec3::new(0.0, 1.0, -3.5),
            5.0,
        ));
        w.entities.push(Entity {
            id: "key_orb".into(),
            tags: vec!["pickup".into()],
            transform: Transform::from_pos(Vec3::new(0.0, 0.85, -1.6)),
            active: true,
            body_index: None,
            trigger: None,
            pickup_score: Some(100),
            health: None,
            patrol: None,
            color: Vec3::new(1.0, 0.85, 0.2),
            box_half_extents: None,
            sphere_radius: Some(0.22),
        });
        w.entities.push(Entity {
            id: "door_zone".into(),
            tags: vec!["trigger".into()],
            transform: Transform::from_pos(Vec3::new(0.0, 0.8, -2.5)),
            active: true,
            body_index: None,
            trigger: Some(TriggerShape::Sphere { radius: 0.9 }),
            pickup_score: None,
            health: None,
            patrol: None,
            color: Vec3::ZERO,
            box_half_extents: None,
            sphere_radius: None,
        });
        w.rules.push(GameRule {
            id: "open_door_rule".into(),
            trigger: RuleTrigger::TriggerEnter {
                trigger_id: "door_zone".into(),
            },
            actions: vec![
                RuleAction::SetFlag {
                    name: "door_opened".into(),
                    value: true,
                },
                RuleAction::PlaySfx {
                    cue: "door_creak".into(),
                },
                RuleAction::PlaySfx {
                    cue: "victory".into(),
                },
            ],
            once: true,
            fired: false,
        });

        let run = InputFrame {
            move_forward: 1.0,
            sprint: true,
            ..Default::default()
        };
        for _ in 0..75 {
            w.fixed_step(1.0 / 60.0, run);
        }
        assert_eq!(w.score, 100, "pickup not collected");
        assert_eq!(
            w.flags.get("door_opened"),
            Some(&true),
            "trigger rule did not fire"
        );
        assert!(w.sfx_log.iter().any(|s| s.cue == "pickup"));
        assert!(w.sfx_log.iter().any(|s| s.cue == "door_creak"));

        let wav = synthesize_wav_bytes(&w.sfx_log, w.time_s + 0.5, 0.08);
        assert!(wav.starts_with(b"RIFF"));
        assert_eq!(&wav[8..12], b"WAVE");
        assert!(wav.len() > 44_100);
    }

    #[test]
    fn npc_patrol_advances_along_waypoints() {
        let mut w = GameWorld::default();
        w.entities.push(Entity {
            id: "guard".into(),
            tags: vec!["npc".into()],
            transform: Transform::from_pos(Vec3::new(0.0, 0.0, 0.0)),
            active: true,
            body_index: None,
            trigger: None,
            pickup_score: None,
            health: None,
            patrol: Some(PatrolNpc {
                waypoints: vec![Vec3::new(2.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 0.0)],
                speed: 2.0,
                current_idx: 0,
                looping: true,
            }),
            color: Vec3::ONE,
            box_half_extents: None,
            sphere_radius: Some(0.3),
        });
        for _ in 0..30 {
            w.fixed_step(1.0 / 60.0, InputFrame::default());
        }
        let x = w.entities[0].transform.pos().x;
        assert!(x > 0.8 && x < 1.2, "unexpected NPC patrol x={x}");
    }
}
