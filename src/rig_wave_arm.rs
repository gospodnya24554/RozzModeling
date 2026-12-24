//! Explicit stock-human right-arm variations of the existing Wave clip.
use super::{animation_times, asset, Animator, Clip, Transform, CAP, NONE};
use crate::scene::{Geometry, Mesh, Object, SceneError};
use glam::{Quat, Vec3};
use serde::Serialize;

pub(crate) const STOCK_HUMAN_SHAPE: [f32; 4] = [1.76, 0.12, 0.16, 38.0];
const PEAK_DEGREES: f32 = 10.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WaveArmMode {
    Forearm,
    Wrist,
}

impl WaveArmMode {
    pub(crate) fn named(value: &str) -> Option<Self> {
        match value {
            "forearm" => Some(Self::Forearm),
            "wrist" => Some(Self::Wrist),
            _ => None,
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Self::Forearm => "forearm",
            Self::Wrist => "wrist",
        }
    }

    pub(crate) const fn clip_name(self) -> &'static str {
        match self {
            Self::Forearm => "WaveForearm",
            Self::Wrist => "WaveWrist",
        }
    }
}

#[derive(Serialize)]
pub(crate) struct WaveArmReport {
    mode: &'static str,
    joint: &'static str,
    joint_index: usize,
    axis: Vec3,
    peak_offset_deg: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    offset_deg: Option<f32>,
}

pub(crate) struct WaveArm {
    animator: Animator,
    mode: WaveArmMode,
    joint: usize,
    wrist: usize,
    axis: Vec3,
}

impl WaveArm {
    pub(crate) fn new(actor: &Object, mode: WaveArmMode) -> Result<Self, SceneError> {
        if !matches!(
            &actor.geometry,
            Geometry::Human { height, build, shoulder_width, age, point_bend: None, joint_pose: None, custom_joint: None, motion:None, .. }
                if [*height, *build, *shoulder_width, *age] == STOCK_HUMAN_SHAPE
        ) || actor.geometry.facial_form().is_some()
            || actor.base_color_texture.is_some()
            || actor.normal_texture.is_some()
            || actor.metallic_roughness_texture.is_some()
        {
            return Err(SceneError {
                code: "unsupported_wave_arm_actor",
                path: actor.id.clone(),
                message: "Wave arm modes require the stock adult shape without a point bend, saved pose, or texture binding".into(),
            });
        }
        let animator = Animator::new(actor)?;
        let rig = asset();
        let wrist = rig.right_arm.end;
        let forearm = usize::from(rig.bones[wrist].parent);
        let invalid_rig = || SceneError {
            code: "unsupported_wave_arm_rig",
            path: actor.id.clone(),
            message: "expected the stock weighted right forearm and wrist chain".into(),
        };
        if rig.bones[wrist].name != "wrist.R"
            || !rig.bones.get(forearm).is_some_and(|b| {
                b.name == "lowerarm02.R" && usize::from(b.parent) == rig.right_arm.hinge
            })
        {
            return Err(invalid_rig());
        }
        let (joint, direction) = match mode {
            // Direct child translation in forearm coordinates: a rotation
            // around it cannot move the wrist centre.
            WaveArmMode::Forearm => (forearm, animator.locals[wrist]),
            WaveArmMode::Wrist => (wrist, animator.tails[wrist] - animator.heads[wrist]),
        };
        if !rig.weights.iter().any(|influence| {
            influence
                .ids
                .iter()
                .zip(influence.weights)
                .any(|(&id, w)| usize::from(id) == joint && w > 0.)
        }) {
            return Err(invalid_rig());
        }
        let axis = direction.try_normalize().ok_or_else(invalid_rig)?;
        Ok(Self {
            animator,
            mode,
            joint,
            wrist,
            axis,
        })
    }

    fn offset_deg(seconds: f32) -> f32 {
        let u = if seconds.is_finite() {
            seconds.rem_euclid(Clip::Wave.duration()) / Clip::Wave.duration()
        } else {
            0.
        };
        if u == 0. || u == 0.5 {
            return 0.;
        }
        // sin(2πu)·sin²(πu) is zero with zero slope at the loop seam.
        // Its extrema at u=1/3 and 2/3 have magnitude 3√3/8.
        let (s, c) = (std::f64::consts::PI * f64::from(u)).sin_cos();
        (16. * f64::from(PEAK_DEGREES) * s * s * s * c / (3. * 3_f64.sqrt())) as f32
    }

    fn apply_local(&self, sample: &mut [Transform; CAP], seconds: f32) -> bool {
        let offset = Self::offset_deg(seconds);
        if offset == 0. {
            return false;
        }
        let delta = Quat::from_axis_angle(self.axis, offset.to_radians());
        let joint = &mut sample[self.joint];
        joint.q = (joint.q * delta).normalize();
        true
    }

    fn motion(&self, seconds: f32) -> ([Transform; CAP], [Transform; CAP]) {
        let (mut local, mut world) = self.animator.motion(Clip::Wave, seconds);
        if self.apply_local(&mut local, seconds) {
            let mut subtree = [false; CAP];
            for (i, b) in asset().bones.iter().enumerate() {
                if b.parent == NONE {
                    continue;
                }
                let parent = usize::from(b.parent);
                subtree[i] = i == self.joint || subtree[parent];
                if !subtree[i] {
                    continue;
                }
                let t = local[i];
                let p = world[parent];
                world[i].q = (p.q * t.q).normalize();
                // Both pivots are invariant. Preserve the stock f32 wrist
                // centre rather than adding roundoff via a second FK pass.
                if i != self.joint && i != self.wrist {
                    world[i].p = p.p + p.q * t.p;
                }
            }
        }
        (local, world)
    }

    pub(crate) fn preview(&self, seconds: f32) -> Mesh {
        let (_, world) = self.motion(seconds);
        let mut mesh = self.animator.mesh.clone();
        self.animator
            .skin_from_world::<false>(&world, &mut mesh.vertices, &[]);
        mesh
    }

    pub(crate) fn write_glb(&self, fps: u32, out: impl std::io::Write) -> std::io::Result<()> {
        let times = animation_times(Clip::Wave, fps)?;
        let samples = times.iter().map(|&seconds| {
            let (mut local, _) = self.animator.motion(Clip::Wave, seconds);
            self.apply_local(&mut local, seconds);
            local
        });
        self.animator
            .write_sampled_glb(self.mode.clip_name(), &times, samples, out)
    }

    pub(crate) fn report(&self, seconds: Option<f32>) -> WaveArmReport {
        WaveArmReport {
            mode: self.mode.name(),
            joint: asset().bones[self.joint].name,
            joint_index: self.joint,
            axis: self.axis,
            peak_offset_deg: PEAK_DEGREES,
            offset_deg: seconds.map(Self::offset_deg),
        }
    }

    pub(crate) fn rig_owned_bytes(&self) -> usize {
        self.animator.memory_bytes()
    }

    pub(crate) fn joint_count(&self) -> usize {
        self.animator.joint_count()
    }
}

#[cfg(test)]
#[path = "rig_wave_arm_tests.rs"]
mod tests;
