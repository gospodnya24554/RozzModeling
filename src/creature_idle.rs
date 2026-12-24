//! One anchored Idle loop on the existing procedural bind. The same guard runs
//! on the visible posed skin and on key/midpoint samples before GLB publication.
use super::{CreatureRig, Family, Key, Quat, SceneError, Vec3, Vertex};

const SETTLE: f32 = 0.001;
const TAIL_YAW: [f32; 3] = [0.028, 0.105, 0.130];
const LOW_BAND: f32 = 0.006;
const ORIENTATION_MIN: f32 = 0.35;

fn close_direction_arc(from: Vec3, to: Vec3) -> Option<Quat> {
    let a = from.normalize();
    let b = to.normalize();
    let dot = a.dot(b);
    if !dot.is_finite() || dot <= 0. {
        return None;
    }
    // Keep near-identity arcs: glam's generic from_rotation_arc rounds
    // angles of about 0.001 rad to identity. That is too large for a
    // planted-paw tolerance, even though it remains fine for old Walk.
    let xyz = a.cross(b);
    Some(Quat::from_xyzw(xyz.x, xyz.y, xyz.z, 1. + dot).normalize())
}

#[derive(Clone, Copy)]
pub(super) enum IdleCheck {
    Key,
    Midpoint,
}

impl IdleCheck {
    fn limits(self) -> (f32, f32) {
        match self {
            Self::Key => (8e-6, 4e-6),
            // Standard glTF interpolates the authored keys. Test actual
            // midpoint geometry at export, not just the analytic pose.
            Self::Midpoint => (0.0005, 0.0012),
        }
    }
}

impl CreatureRig {
    pub(super) fn idle_seconds(&self) -> f32 {
        match self.params.family {
            Family::DuneRunner => 2.5,
            Family::RidgeStalker => 3.0,
            Family::Authored => 2.0 * self.notes.authored.as_ref().unwrap().seconds,
        }
    }

    fn idle_error(&self, message: &'static str) -> SceneError {
        crate::error("creature_pose", &self.actor, message)
    }

    pub(super) fn idle_keys(&self, time: f32) -> Result<Vec<Key>, SceneError> {
        let duration = self.idle_seconds();
        if !(0. ..=duration).contains(&time) {
            return Err(crate::error(
                "creature_time",
                "--time",
                format!("Idle time must be finite in 0..={duration} seconds"),
            ));
        }
        let mut keys = self
            .notes
            .bones
            .iter()
            .enumerate()
            .map(|(i, b)| Key {
                translation: b
                    .parent
                    .map_or(self.bind[i], |j| self.bind[i] - self.bind[j]),
                rotation: Quat::IDENTITY,
            })
            .collect::<Vec<_>>();
        // Both endpoints are the exact bind transforms. Do not rely on a
        // floating-point sin(PI) or a zero-distance numerical knee solve.
        if time == 0. || time == duration {
            return Ok(keys);
        }
        let unit = time / duration;
        let phase = std::f32::consts::TAU * unit;
        let pulse = (std::f32::consts::PI * unit).sin().powi(2);
        let shift = if self.notes.legs.is_empty() {
            Vec3::ZERO
        } else {
            Vec3::NEG_Y * (self.params.length * SETTLE * pulse)
        };
        keys[0].translation += shift;
        if let Some(g) = &self.notes.authored {
            g.sway(&mut keys, phase, pulse * 0.55)
        } else {
            keys[1].rotation = Quat::from_rotation_x(-0.032 * pulse)
                * Quat::from_rotation_y(0.020 * pulse * phase.sin());
            for (i, &id) in self.notes.tail.iter().enumerate() {
                keys[id].rotation =
                    Quat::from_rotation_y(TAIL_YAW[i] * pulse * (phase - 0.46 * i as f32).sin());
            }
            for &(id, side) in &self.notes.wings {
                keys[id].rotation = Quat::from_rotation_z(side * 0.042 * pulse);
            }
        }
        for leg in &self.notes.legs {
            let h = self.bind[leg.hip];
            let k = self.bind[leg.knee];
            let p = self.bind[leg.paw];
            let upper_rest = k - h;
            let lower_rest = p - k;
            // The body settles, but the paw target remains the original
            // object-local position. Both segment lengths remain unchanged.
            let to_target = p - (h + shift);
            let up = upper_rest.length();
            let down = lower_rest.length();
            let gap = to_target.length();
            if !gap.is_finite() || gap <= (up - down).abs() + 1e-5 || gap >= up + down - 1e-5 {
                return Err(
                    self.idle_error("generated Idle paw target is outside the two-bone reach")
                );
            }
            let direction = to_target / gap;
            let pole = upper_rest - direction * upper_rest.dot(direction);
            let along = (up * up - down * down + gap * gap) / (2. * gap);
            let radius_sq = (up - along) * (up + along);
            if pole.length_squared() <= 1e-10 || !radius_sq.is_finite() || radius_sq <= 0. {
                return Err(self.idle_error("generated Idle has an unresolved knee plane"));
            }
            let bend = along * direction + radius_sq.sqrt() * pole.normalize();
            let (Some(upper), Some(lower)) = (
                close_direction_arc(upper_rest, bend),
                close_direction_arc(lower_rest, to_target - bend),
            ) else {
                return Err(self.idle_error("generated Idle exceeds its bounded knee rotation"));
            };
            keys[leg.hip].rotation = upper;
            keys[leg.knee].rotation = (upper.conjugate() * lower).normalize();
            keys[leg.paw].rotation = lower.conjugate();
        }
        Ok(keys)
    }

    pub(super) fn check_idle_emitted(
        &self,
        world: &[Key],
        skin: &[Vertex],
        sample: IdleCheck,
    ) -> Result<(), SceneError> {
        let (meters, radians) = sample.limits();
        for leg in &self.notes.legs {
            let foot = world[leg.paw];
            let q = foot.rotation;
            if !q.is_finite()
                || Vec3::new(q.x, q.y, q.z).length() > radians * 0.5
                || foot.translation.distance(self.bind[leg.paw]) > meters
            {
                return Err(self.idle_error("generated Idle violates a fixed paw bind frame"));
            }
        }
        for (posed, rest) in skin.iter().zip(&self.mesh.vertices) {
            if posed.position.y < self.origin.y - meters
                || (rest.position.y <= self.params.length * LOW_BAND
                    && posed.position.distance(rest.position + self.origin) > meters)
            {
                return Err(
                    self.idle_error("generated Idle violates its emitted sole or bind floor")
                );
            }
        }
        for triangle in self.mesh.indices.as_chunks::<3>().0 {
            let [a, b, c] = triangle.map(|i| self.mesh.vertices[i as usize].position);
            let rest = (b - a).cross(c - a);
            let [a, b, c] = triangle.map(|i| skin[i as usize].position);
            let posed = (b - a).cross(c - a);
            let projected = posed.dot(rest) / rest.length_squared();
            if !projected.is_finite() || projected <= ORIENTATION_MIN {
                return Err(
                    self.idle_error("generated Idle folds an emitted triangle beyond its bound")
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_preserves_a_sub_milliradian_paw_correction() {
        let b = Vec3::new(1., 0.0003, 0.).normalize();
        let q = close_direction_arc(Vec3::X, b).unwrap();
        assert_ne!(q, Quat::IDENTITY);
        assert!((q * Vec3::X).distance(b) < 1e-7);
        assert!(close_direction_arc(Vec3::X, Vec3::NEG_X).is_none());
    }
}
