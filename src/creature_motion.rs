//! Procedural Walk and bounded anchored Idle through native glTF skinning.
#[path = "creature_idle.rs"]
mod idle;

use super::{normalize, Blueprint, Family, Motion, Params, Shell};
use crate::{
    character,
    glb_anim::{self, Joint, Key, SkeletonExport, SkinVertex},
    scene::{static_mesh, Geometry, Mesh, Object, Placement, SceneError, Vertex},
};
use glam::{Mat4, Quat, Vec3};
use idle::IdleCheck;
use serde_json::{json, Value};

pub(super) struct CreatureRig {
    notes: Blueprint,
    params: Params,
    bind: Vec<Vec3>,
    origin: Vec3,
    mesh: Mesh,
    skin: Vec<SkinVertex>,
    actor: String,
}

impl CreatureRig {
    pub(super) fn new(actor: &Object) -> Result<Self, SceneError> {
        let Geometry::Creature(params) = &actor.geometry else {
            return Err(crate::error(
                "creature_scope",
                &actor.id,
                "expected a direct procedural creature",
            ));
        };
        let origin = actor.position;
        params.budget(origin, &actor.id)?;
        let notes = params.blueprint(&actor.id)?;
        let shell = Shell::build(&notes, &actor.id)?;
        let sole = shell.sole_y();
        let bind = notes
            .bones
            .iter()
            .map(|b| normalize(b.head, params.length, sole))
            .collect();
        let positions = shell
            .points
            .iter()
            .map(|&p| normalize(p, params.length, sole))
            .collect::<Vec<_>>();
        let skin = shell.points.iter().map(|&p| notes.weights(p)).collect();
        let placement = Placement {
            position: Vec3::ZERO,
            material: actor.material,
        };
        let mesh = static_mesh(&placement, &positions, &shell.indices, &[], &[], &actor.id)?;
        Ok(Self {
            notes,
            params: params.clone(),
            bind,
            origin,
            mesh,
            skin,
            actor: actor.id.clone(),
        })
    }

    fn duration(&self) -> f32 {
        match self.params.family {
            Family::DuneRunner => 1.24,
            Family::RidgeStalker => 1.4,
            Family::Authored => self.notes.authored.as_ref().unwrap().seconds,
        }
    }

    fn stride(&self) -> f32 {
        self.params.length
            * match self.params.family {
                Family::DuneRunner => 0.090,
                Family::RidgeStalker => 0.080,
                Family::Authored => self.notes.authored.as_ref().unwrap().stride,
            }
    }

    pub(super) fn report(&self, actor: &str) -> Value {
        let joints = self
            .notes
            .bones
            .iter()
            .zip(&self.bind)
            .enumerate()
            .map(|(i, (bone, p))| {
                json!({"index":i,"name":bone.name,"parent_index":bone.parent,"bind_head_object_m":p,
                   "bind_translation_to_parent_m":bone.parent.map_or(*p,|j|*p-self.bind[j])})
            })
            .collect::<Vec<_>>();
        let mut report = json!({"schema_version":1,"actor":actor,"rig_kind":"procedural_creature_v1",
            "space":"object_local_m","origin_world_m":self.origin,"recipe":self.params,
            "joints":joints,"joint_count":joints.len(),"legs":self.notes.legs.len(),
            "skin_rows":self.skin.len(),"triangles":self.mesh.indices.len()/3,
            "clips":[{"name":"Walk","seconds":self.duration(),"root_distance_m":self.stride(),
                      "root_axis":"+Z","contact":"analytic paw joint targets, not a physical collision system"},
                     {"name":"Idle","seconds":self.idle_seconds(),"root_distance_m":0,
                      "root_axis":"none","contact":"fixed bind paw targets and checked emitted soles over the bind floor"}]});
        if let Some(g) = &self.notes.authored {
            report["rig_kind"] = json!("authored_creature_tree_v1");
            report["gait"] = json!({"source":"derived_from_contact_tree","duty":0.66,"swing_lift_m":g.lift*self.params.length,
                "contacts":self.notes.legs.iter().map(|leg|json!({"hip":leg.hip,"knee":leg.knee,"paw":leg.paw,"phase":leg.phase})).collect::<Vec<_>>()});
        }
        if self.notes.legs.is_empty() {
            report["clips"][0]["contact"] = json!("legless forward glide; no paw contacts");
            report["clips"][1]["contact"] = json!("stationary legless body; no paw contacts");
        }
        report
    }

    fn build_keys(&self, time: f32) -> Result<Vec<Key>, SceneError> {
        let duration = self.duration();
        if !(0. ..=duration).contains(&time) {
            return Err(crate::error(
                "creature_time",
                "--time",
                format!("Walk time must be finite in 0..={duration} seconds"),
            ));
        }
        let cycle = time / duration;
        let phase_angle = if time == duration {
            0.
        } else {
            std::f32::consts::TAU * cycle
        };
        let mut keys = self
            .notes
            .bones
            .iter()
            .enumerate()
            .map(|(i, bone)| Key {
                translation: bone
                    .parent
                    .map_or(self.bind[i], |j| self.bind[i] - self.bind[j]),
                rotation: Quat::IDENTITY,
            })
            .collect::<Vec<_>>();
        keys[0].translation.z += self.stride() * cycle;
        if let Some(g) = &self.notes.authored {
            g.sway(&mut keys, phase_angle, 1.0)
        } else {
            keys[1].rotation = Quat::from_rotation_x(0.075 * phase_angle.sin());
            for (i, &id) in self.notes.tail.iter().enumerate() {
                keys[id].rotation =
                    Quat::from_rotation_y((phase_angle + i as f32 * 0.6).sin() * 0.12);
            }
            for &(id, side) in &self.notes.wings {
                keys[id].rotation = Quat::from_rotation_z(side * 0.11 * phase_angle.sin());
            }
        }
        let duty = 0.66;
        let stride = self.stride();
        for leg in &self.notes.legs {
            // Subtract the root's forward motion during stance. The .5*duty
            // anchor symmetrically centers the planted phase on each bind paw.
            let phase = ((if time == duration { 0. } else { cycle }) + leg.phase).fract();
            let half = 0.5 * stride * duty;
            let (z, y) = if phase < duty {
                (half - stride * phase, 0.)
            } else {
                let a = (phase - duty) / (1. - duty);
                let step = a * a * (3. - 2. * a);
                let tangent = (1. - duty) * stride * a * (1. - a) * (2. * a - 1.);
                (
                    -half + 2. * half * step + tangent,
                    self.params.length
                        * self.notes.authored.as_ref().map_or(0.038, |g| g.lift)
                        * (a * std::f32::consts::PI).sin().powi(2),
                )
            };
            let h = self.bind[leg.hip];
            let k = self.bind[leg.knee];
            let p = self.bind[leg.paw];
            let target = p + Vec3::new(0., y, z);
            let hk = k - h;
            let kp = p - k;
            let leg_top = hk.length();
            let leg_bottom = kp.length();
            let ray = target - h;
            let d = ray.length();
            if !d.is_finite()
                || d >= leg_top + leg_bottom - 1e-5
                || d <= (leg_top - leg_bottom).abs() + 1e-5
            {
                return Err(crate::error(
                    "creature_pose",
                    &self.actor,
                    "generated Walk paw target is outside the two-bone reach",
                ));
            }
            let ray = ray / d;
            let pole = hk - ray * hk.dot(ray);
            let pole = pole.normalize_or(Vec3::Z);
            let along = (leg_top * leg_top - leg_bottom * leg_bottom + d * d) / (2. * d);
            let radius = (leg_top * leg_top - along * along).max(0.).sqrt();
            let knee = h + ray * along + pole * radius;
            let upper = Quat::from_rotation_arc(hk.normalize(), (knee - h).normalize());
            let lower = Quat::from_rotation_arc(kp.normalize(), (target - knee).normalize());
            keys[leg.hip].rotation = upper;
            keys[leg.knee].rotation = (upper.conjugate() * lower).normalize();
            // Keep the claw/sole frame upright, not just its bind point.
            keys[leg.paw].rotation = lower.conjugate();
        }
        Ok(keys)
    }

    fn skin_into(
        &self,
        keys: &[Key],
        sink: &mut [Vertex],
        check: Option<IdleCheck>,
    ) -> Result<(), SceneError> {
        let mut world = Vec::<Key>::with_capacity(keys.len());
        for (key, bone) in keys.iter().zip(&self.notes.bones) {
            let k = bone.parent.map_or(*key, |i| {
                let p = world[i];
                Key {
                    translation: p.translation + p.rotation * key.translation,
                    rotation: (p.rotation * key.rotation).normalize(),
                }
            });
            world.push(k);
        }
        let offsets = world
            .iter()
            .zip(&self.bind)
            .map(|(p, bind)| p.translation - p.rotation * *bind)
            .collect::<Vec<_>>();
        for ((target, &rest), row) in sink.iter_mut().zip(&self.mesh.vertices).zip(&self.skin) {
            *target = character::skin_weighted_vertex(
                rest,
                row.joints,
                row.weights,
                |j| (world[j].rotation, offsets[j]),
                self.origin,
            );
            if !target.position.is_finite() || !target.normal.is_normalized() {
                return Err(crate::error(
                    "creature_pose",
                    &self.actor,
                    "nonfinite or unnormalizable creature skin row",
                ));
            }
        }
        if self.notes.authored.is_some()
            && sink.iter().any(|v| v.position.y < self.origin.y - 0.0012)
        {
            return Err(crate::error(
                "creature_pose",
                &self.actor,
                "authored gait penetrates the emitted support floor",
            ));
        }
        for triangle in self.mesh.indices.as_chunks::<3>().0 {
            let [a, b, c] = triangle.map(|i| sink[i as usize].position);
            let area = (b - a).cross(c - a).length_squared();
            if !area.is_finite() || area < 1e-24 {
                return Err(crate::error(
                    "creature_pose",
                    &self.actor,
                    if check.is_some() {
                        "degenerate triangle in the generated Idle pose"
                    } else {
                        "degenerate triangle in the generated Walk pose"
                    },
                ));
            }
        }
        if let Some(sample) = check {
            self.check_idle_emitted(&world, sink, sample)?;
        }
        Ok(())
    }

    fn keys(&self, motion: Motion, t: f32) -> Result<Vec<Key>, SceneError> {
        match motion {
            Motion::Walk => self.build_keys(t),
            Motion::Idle => self.idle_keys(t),
        }
    }

    fn pose_vertices(
        &self,
        motion: Motion,
        t: f32,
        vertices: &mut [Vertex],
    ) -> Result<(), SceneError> {
        self.skin_into(
            &self.keys(motion, t)?,
            vertices,
            (motion == Motion::Idle).then_some(IdleCheck::Key),
        )
    }

    pub(super) fn pose(&self, motion: Motion, t: f32) -> Result<Mesh, SceneError> {
        let mut mesh = self.mesh.clone();
        self.pose_vertices(motion, t, &mut mesh.vertices)?;
        Ok(mesh)
    }

    pub(super) fn export(
        &self,
        motion: Motion,
        fps: u32,
        destination: &std::path::Path,
    ) -> Result<Value, SceneError> {
        if !(4..=60).contains(&fps) {
            return Err(crate::error(
                "invalid_range",
                "--fps",
                format!("creature {} supports integer 4..=60 fps", motion.name()),
            ));
        }
        let seconds = match motion {
            Motion::Walk => self.duration(),
            Motion::Idle => self.idle_seconds(),
        };
        let steps = (seconds * fps as f32).ceil() as usize;
        let times = (0..=steps)
            .map(|i| {
                if i == steps {
                    seconds
                } else {
                    seconds * (i as f32 / steps as f32)
                }
            })
            .collect::<Vec<_>>();
        let mut joints = self
            .notes
            .bones
            .iter()
            .enumerate()
            .map(|(i, b)| Joint {
                name: b.name.clone(),
                parent: b.parent,
                translation: b
                    .parent
                    .map_or(self.bind[i], |j| self.bind[i] - self.bind[j]),
                rotation: Quat::IDENTITY,
                inverse_bind: Mat4::from_translation(-self.bind[i]),
                keys: Vec::with_capacity(times.len()),
            })
            .collect::<Vec<_>>();
        let mut scratch = self.mesh.vertices.clone();
        let mut prior = None::<Vec<Key>>;
        let mut between = Vec::new();
        for &t in &times {
            let keys = self.keys(motion, t)?;
            self.skin_into(
                &keys,
                &mut scratch,
                (motion == Motion::Idle).then_some(IdleCheck::Key),
            )?;
            if let Some(prior) = &prior {
                between.clear();
                between.extend(prior.iter().zip(&keys).map(|(a, b)| Key {
                    translation: a.translation.lerp(b.translation, 0.5),
                    rotation: a.rotation.normalize().slerp(b.rotation.normalize(), 0.5),
                }));
                self.skin_into(
                    &between,
                    &mut scratch,
                    (motion == Motion::Idle).then_some(IdleCheck::Midpoint),
                )?;
            }
            for (bone, &key) in joints.iter_mut().zip(&keys) {
                bone.keys.push(key);
            }
            if motion == Motion::Idle || self.notes.authored.is_some() {
                prior = Some(keys);
            }
        }
        let data = SkeletonExport {
            mesh: &self.mesh,
            origin: self.origin,
            skin: &self.skin,
            joints: &joints,
            times: &times,
            clip_name: motion.name(),
        };
        crate::output::write_atomic(destination, |file| {
            glb_anim::write_glb(&data, file)?;
            Ok(())
        })
        .map_err(|why| crate::error("output_io", destination.display(), why))?;
        let bytes = std::fs::metadata(destination)
            .map_err(|why| crate::error("output_io", destination.display(), why))?
            .len();
        Ok(
            json!({"ok":true,"command":"export-animation","scope":"procedural_creature_v1","actor":self.actor,
            "clip":motion.name(),"seconds":seconds,"fps":fps,"keys":times.len(),"joints":joints.len(),
            "out":destination,"output_bytes":bytes}),
        )
    }
}

/// One selected direct Creature: the ordinary procedural rig, one retained
/// exact world bind, and one reusable private destination for guarded poses.
/// The generated mesh slot, topology and material stay owned by the editor.
#[cfg(feature = "desktop")]
pub(crate) struct DesktopTimeline {
    rig: CreatureRig,
    world_bind: Vec<Vertex>,
    scratch: Vec<Vertex>,
}

#[cfg(feature = "desktop")]
impl DesktopTimeline {
    pub(crate) fn new(actor: &Object, mesh: &Mesh) -> Result<Self, SceneError> {
        let rig = CreatureRig::new(actor)?;
        let mut timeline = Self {
            rig,
            world_bind: Vec::new(),
            scratch: Vec::new(),
        };
        timeline.validate_slot(mesh)?;
        if mesh
            .vertices
            .iter()
            .zip(&timeline.rig.mesh.vertices)
            .any(|(a, b)| {
                a.position.to_array().map(f32::to_bits)
                    != (timeline.rig.origin + b.position)
                        .to_array()
                        .map(f32::to_bits)
            })
        {
            return Err(timeline.slot_error());
        }
        timeline.world_bind = mesh.vertices.clone();
        timeline.scratch = mesh.vertices.clone();
        Ok(timeline)
    }

    pub(crate) fn durations(&self) -> [f32; 2] {
        [self.rig.idle_seconds(), self.rig.duration()]
    }

    fn slot_error(&self) -> SceneError {
        crate::error(
            "invalid_preview_mesh",
            &self.rig.actor,
            "the procedural creature no longer matches its emitted native slot",
        )
    }

    pub(crate) fn validate_slot(&self, mesh: &Mesh) -> Result<(), SceneError> {
        if mesh.vertices.len() != self.rig.mesh.vertices.len()
            || mesh.indices != self.rig.mesh.indices
            || mesh.material != self.rig.mesh.material
            || mesh.double_sided
            || mesh.vertex_rgb.is_some()
            || mesh.paint.is_some()
            || mesh.normal_paint.is_some()
            || mesh.metallic_roughness.is_some()
            || !mesh.uv.is_empty()
        {
            return Err(self.slot_error());
        }
        Ok(())
    }

    pub(crate) fn restore(&self, mesh: &mut Mesh) -> Result<(), SceneError> {
        self.validate_slot(mesh)?;
        mesh.vertices.copy_from_slice(&self.world_bind);
        Ok(())
    }

    pub(crate) fn pose_into(
        &mut self,
        motion: Motion,
        seconds: f32,
        mesh: &mut Mesh,
    ) -> Result<(), SceneError> {
        self.validate_slot(mesh)?;
        self.rig.pose_vertices(motion, seconds, &mut self.scratch)?;
        std::mem::swap(&mut self.scratch, &mut mesh.vertices);
        Ok(())
    }

    pub(crate) fn memory_bytes(&self) -> usize {
        (self.world_bind.capacity() + self.scratch.capacity() + self.rig.mesh.vertices.capacity())
            * size_of::<Vertex>()
            + self.rig.mesh.indices.capacity() * size_of::<u32>()
            + self.rig.skin.capacity() * size_of::<SkinVertex>()
            + self.rig.bind.capacity() * size_of::<Vec3>()
            + self.rig.actor.capacity()
            + self.rig.params.retained_tree_bytes()
            + self
                .rig
                .notes
                .authored
                .as_ref()
                .map_or(0, super::tree::Gait::retained_bytes)
            + self.rig.notes.wings.capacity() * size_of::<(usize, f32)>()
            + self.rig.notes.bones.capacity() * size_of::<super::Bone>()
            + self.rig.notes.lobes.capacity() * size_of::<super::Lobe>()
            + self.rig.notes.legs.capacity() * size_of::<super::Leg>()
            + self
                .rig
                .notes
                .bones
                .iter()
                .map(|b| b.name.capacity())
                .sum::<usize>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::Scene;

    #[test]
    fn native_walk_advances_root_and_holds_a_support_paw_target_without_freezing_skin() {
        for family in ["dune_runner", "ridge_stalker"] {
            let source = serde_json::json!({"version":1,
                "camera":{"eye":[2.4,1.3,3.8],"target":[0,0.5,0],"fov_y_deg":42},
                "light":{"direction":[-0.55,0.9,0.42],"color":[1,0.93,0.84],"intensity":3.3},
                "objects":[{"id":"specimen","position":[0,0,0],"material":{"base_color":[0.29,0.43,0.36],"roughness":0.69,"metallic":0.04},
                    "geometry":{"kind":"creature","family":family,"seed":48291,"length":2.4,"build":0,"limb_span":1,"tail_ratio":1}}]});
            let scene = Scene::parse(&source.to_string()).unwrap();
            let rig = CreatureRig::new(&scene.objects[0]).unwrap();
            let a = rig.pose(Motion::Walk, 0.).unwrap();
            let b = rig.pose(Motion::Walk, rig.duration() * 0.37).unwrap();
            let c = rig.pose(Motion::Walk, rig.duration()).unwrap();
            assert_eq!(a.indices, b.indices);
            assert_eq!(a.indices, c.indices);
            assert!(
                a.vertices
                    .iter()
                    .zip(&b.vertices)
                    .filter(|(p, q)| p.position.distance(q.position) > 0.02)
                    .count()
                    > 200
            );
            for (p, q) in a.vertices.iter().zip(&c.vertices) {
                assert!(p.position.distance(q.position - Vec3::Z * rig.stride()) < 2e-6);
            }
            let leg = rig.notes.legs[0];
            assert_eq!(leg.phase, 0.);
            let foot = |time| {
                let k = rig.build_keys(time).unwrap();
                let hip = k[0].translation + k[leg.hip].translation;
                let knee = hip + k[leg.hip].rotation * k[leg.knee].translation;
                knee + k[leg.hip].rotation * k[leg.knee].rotation * k[leg.paw].translation
            };
            assert!(foot(0.).distance(foot(rig.duration() * 0.5)) < 2e-6);
            assert!(foot(rig.duration() * 0.83).y - foot(0.).y > 0.03);
        }
    }

    #[test]
    fn idle_has_a_native_exact_loop_and_refuses_emitted_floor_damage() {
        for (family, duration) in [("dune_runner", 2.5), ("ridge_stalker", 3.)] {
            let source = serde_json::json!({"version":1,
                "camera":{"eye":[2.4,1.3,3.8],"target":[0,0.5,0],"fov_y_deg":42},
                "light":{"direction":[-0.55,0.9,0.42],"color":[1,0.93,0.84],"intensity":3.3},
                "objects":[{"id":"specimen","position":[0,0,0],"material":{"base_color":[0.29,0.43,0.36],"roughness":0.69,"metallic":0.04},
                    "geometry":{"kind":"creature","family":family,"seed":48291,"length":2.4,"build":0,"limb_span":1,"tail_ratio":1}}]});
            let scene = Scene::parse(&source.to_string()).unwrap();
            let rig = CreatureRig::new(&scene.objects[0]).unwrap();
            assert_eq!(rig.idle_seconds(), duration);
            let a = rig.pose(Motion::Idle, 0.).unwrap();
            let moved = rig.pose(Motion::Idle, duration * 0.32).unwrap();
            let end = rig.pose(Motion::Idle, duration).unwrap();
            assert_eq!(a.indices, moved.indices);
            assert_eq!(a.indices, end.indices);
            let mut max_moved = 0.0_f32;
            for ((before, after), middle) in
                a.vertices.iter().zip(&end.vertices).zip(&moved.vertices)
            {
                assert_eq!(
                    before.position.to_array().map(f32::to_bits),
                    after.position.to_array().map(f32::to_bits)
                );
                assert_eq!(
                    before.normal.to_array().map(f32::to_bits),
                    after.normal.to_array().map(f32::to_bits)
                );
                assert!(middle.position.y >= -8e-6);
                max_moved = max_moved.max(before.position.distance(middle.position));
            }
            assert!(max_moved > 0.01);
            let keys = rig.keys(Motion::Idle, duration * 0.5).unwrap();
            assert_eq!(keys[0].translation.x, rig.bind[0].x);
            assert_eq!(keys[0].translation.z, rig.bind[0].z);
            assert!(keys[0].translation.y < rig.bind[0].y);
            let mut damaged = a.vertices;
            damaged[0].position.y = -0.001;
            let bind = rig
                .bind
                .iter()
                .map(|&translation| Key {
                    translation,
                    rotation: Quat::IDENTITY,
                })
                .collect::<Vec<_>>();
            let error = rig
                .check_idle_emitted(&bind, &damaged, IdleCheck::Key)
                .unwrap_err();
            assert_eq!(error.code, "creature_pose");
            assert!(error.message.contains("sole or bind floor"));
        }
    }
}
