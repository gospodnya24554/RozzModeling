//! Owner-thread authoring. Sliders only stage targets; Key / Delete and accessory
//! toggles use the same validated native model, history, save and recovery as other edits.
use super::super::ui::MotionAction;
use super::{Editor, Effects};
use crate::{rig::Clip, scene::Geometry};
use glam::Vec3;
use rozz_motion::{Base, Key, Kind, Layer, Limb};

pub(in super::super) struct MotionDraft {
    pub(in super::super) tick: u16,
    pub(in super::super) selected_key: Option<u16>,
    pub(in super::super) limb: Limb,
    pub(in super::super) clip: Base,
    pub(in super::super) target: Vec3,
}
impl Default for MotionDraft {
    fn default() -> Self {
        Self {
            tick: 0,
            selected_key: None,
            limb: Limb::ArmL,
            clip: Base::Walk,
            target: Limb::ArmL.initial(),
        }
    }
}
impl MotionDraft {
    fn owner(e: &Editor) -> Option<&crate::scene::Object> {
        e.doc.scene.objects.get(e.state.selected).filter(|o| {
            matches!(o.geometry, Geometry::Human { .. })
                && e.doc.preview.active_actor() == Some(o.id.as_str())
        })
    }
    fn refresh(&mut self, layer: Option<&Layer>) {
        self.target = layer
            .and_then(|m| m.tracks.iter().find(|t| t.limb == self.limb))
            .map_or(self.limb.initial(), |t| t.sample(f32::from(self.tick)));
    }
    pub(super) fn opened(&mut self, e: &Editor, fx: &mut Effects) {
        *self = Self::default();
        if let Some(obj) = Self::owner(e) {
            let m = obj.geometry.motion_layer();
            if let Some(l) = m {
                self.clip = l.clip;
            }
            self.refresh(m);
            self.seek(fx);
        }
    }
    fn seek(&self, fx: &mut Effects) {
        fx.motion_cursor = Some((Clip::from(self.clip), self.tick));
        fx.chrome = true;
    }
    pub(super) fn action(&mut self, e: &mut Editor, fx: &mut Effects, a: MotionAction) {
        let Some(o) = Self::owner(e) else {
            e.status("Select a direct Human in the hierarchy first.", true);
            return;
        };
        let layer = o.geometry.motion_layer();
        match a {
            MotionAction::Limb => {
                let i = Limb::ALL.iter().position(|k| *k == self.limb).unwrap();
                self.selected_key = None;
                self.limb = Limb::ALL[(i + 1) % Limb::ALL.len()];
                self.refresh(layer);
                self.seek(fx);
                return;
            }
            MotionAction::Clip => {
                if layer.is_some() {
                    e.status("A saved layer has one clip. Remove its keys and followers before changing clip.",true);
                    return;
                }
                let base = Base::ALL;
                let i = base.iter().position(|k| *k == self.clip).unwrap();
                self.clip = base[(i + 1) % base.len()];
                self.seek(fx);
                return;
            }
            MotionAction::Previous | MotionAction::Next => {
                let Some(t) = layer.and_then(|m| m.tracks.iter().find(|t| t.limb == self.limb))
                else {
                    e.status("No keys on this limb.", true);
                    return;
                };
                let key = if a == MotionAction::Previous {
                    t.keys
                        .iter()
                        .rev()
                        .find(|k| k.tick < self.tick)
                        .unwrap_or(t.keys.last().unwrap())
                } else {
                    t.keys
                        .iter()
                        .find(|k| k.tick > self.tick)
                        .unwrap_or(&t.keys[0])
                };
                self.tick = key.tick;
                self.target = key.target;
                self.selected_key = Some(key.tick);
                self.seek(fx);
                return;
            }
            MotionAction::Time(t) => {
                self.tick = t;
                if layer.is_some_and(|m| {
                    m.tracks
                        .iter()
                        .any(|tr| tr.limb == self.limb && tr.keys.iter().any(|k| k.tick == t))
                }) {
                    self.selected_key = Some(t);
                }
                self.refresh(layer);
                self.seek(fx);
                return;
            }
            MotionAction::Axis(axis, value) => {
                self.target[axis] = value;
                fx.chrome = true;
                e.status(
                    "Target staged. Click Key to add or replace at this tick.",
                    false,
                );
                return;
            }
            _ => {}
        }
        let mut next = layer.cloned().unwrap_or_else(|| Layer::new(self.clip));
        let msg = match a {
            MotionAction::Key => {
                if let Err(why) = next.put(
                    self.limb,
                    Key {
                        tick: self.tick,
                        target: self.target,
                    },
                ) {
                    e.status(why, true);
                    return;
                }
                "Key saved."
            }
            MotionAction::Move => {
                let Some(from) = self.selected_key else {
                    e.status("Select a key with < or > before moving it.", true);
                    return;
                };
                if let Err(why) = next.retime(self.limb, from, self.tick) {
                    e.status(why, true);
                    return;
                }
                "Key moved."
            }
            MotionAction::Delete => {
                if !next.remove(self.limb, self.tick) {
                    e.status("No key at this tick for this limb.", true);
                    return;
                }
                "Key removed."
            }
            MotionAction::Toggle(k) => {
                next.flip(k);
                "Accessory updated."
            }
            _ => unreachable!(),
        };
        let mut geometry = o.geometry.clone();
        let Geometry::Human { motion, .. } = &mut geometry else {
            unreachable!()
        };
        *motion = (!next.empty()).then(|| Box::new(next));
        let cmd=serde_json::json!({"version":1,"commands":[{"op":"modify_object","id":o.id,"geometry":geometry}]}).to_string();
        match e.doc.apply_live_commands(&cmd) {
            Ok(changed) => {
                match a {
                    MotionAction::Key | MotionAction::Move => self.selected_key = Some(self.tick),
                    MotionAction::Delete => self.selected_key = None,
                    _ => {}
                }
                fx.world |= changed;
                self.seek(fx);
                self.refresh(Self::owner(e).and_then(|o| o.geometry.motion_layer()));
                e.status(if changed { msg } else { "Key unchanged." }, false);
            }
            Err(why) => e.status(format!("Motion edit rejected: {why}"), true),
        }
    }
}
pub(in super::super) fn active(layer: Option<&Layer>, kind: Kind) -> bool {
    layer.is_some_and(|l| l.followers.contains(&kind))
}
