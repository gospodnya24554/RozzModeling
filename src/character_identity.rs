//! Smooth changes of anatomical landmarks, independently authored body and head.
//! The fixed correspondence preserves the existing rig; optional pore geometry has its own topology.
use crate::scene::SceneError;
use glam::Vec3;
use serde::{Deserialize, Serialize};
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Body {
    Rangy,
    Compact,
    Powerful,
    Lanky,
    Stocky,
}
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Head {
    Oval,
    Angular,
    Round,
    Heart,
    Square,
}
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Identity {
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::scene::present"
    )]
    body: Option<Body>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::scene::present"
    )]
    face: Option<Head>,
    seed: u32,
    #[serde(default, skip_serializing_if = "super::facial_form::zero")]
    leg_length: f32,
    #[serde(default, skip_serializing_if = "super::facial_form::zero")]
    hip_width: f32,
    #[serde(default, skip_serializing_if = "super::facial_form::zero")]
    torso_width: f32,
    #[serde(default, skip_serializing_if = "super::facial_form::zero")]
    neck_length: f32,
    #[serde(default, skip_serializing_if = "super::facial_form::zero")]
    eye_spacing: f32,
    #[serde(default, skip_serializing_if = "super::facial_form::zero")]
    chin_width: f32,
    #[serde(default, skip_serializing_if = "super::facial_form::zero")]
    forehead_height: f32,
    #[serde(default, skip_serializing_if = "super::facial_form::zero")]
    brow_depth: f32,
    #[serde(default, skip_serializing_if = "super::facial_form::zero")]
    nose_bridge: f32,
}
pub(super) fn mix(mut v: u32) -> u32 {
    v ^= v >> 16;
    v = v.wrapping_mul(0x7feb_352d);
    v ^= v >> 15;
    v = v.wrapping_mul(0x846c_a68b);
    v ^ (v >> 16)
}
pub(super) fn unit(seed: u32, lane: u32) -> f32 {
    (mix(seed ^ lane.wrapping_mul(0x9e37_79b9)) >> 8) as f32 * (1. / 16777216.)
}
#[derive(Clone, Copy)]
pub(super) struct PreparedIdentity {
    leg: f32,
    neck_y: f32,
    trunk_x: f32,
    pelvis_x: f32,
    waist_x: f32,
    limb: f32,
    trunk_z: f32,
    pelvis_z: f32,
    clavicle: f32,
    sternum: f32,
    glute: f32,
    chin_x: f32,
    temple_x: f32,
    cheek_x: f32,
    midface_y: f32,
    forehead_y: f32,
    bridge_z: f32,
    brow_z: f32,
    cheek_z: f32,
    eye_x: f32,
}

impl PreparedIdentity {
    #[inline]
    pub(super) fn apply(&self, p: Vec3, mut out: Vec3) -> Vec3 {
        use super::{bell, facial_form::smooth};
        let y = p.y;
        let x = p.x.abs();
        let pelvis = bell(y, 0.520, 0.14);
        let trunk = bell(y, 0.702, 0.145) * (1. - smooth(0.126, 0.202, x));
        let thigh = bell(y, 0.357, 0.145);
        let calf = bell(y, 0.196, 0.092);
        let forearm = bell(y, 0.587, 0.100) * smooth(0.105, 0.183, x);
        let waist = bell(y, 0.602, 0.074) * (1. - smooth(0.112, 0.178, x));
        out.y += self.leg * smooth(0.031, 0.53, y) * (1. - smooth(0.53, 0.858, y));
        out.y += self.neck_y * smooth(0.805, 0.875, y);
        out.x += p.x
            * (trunk * self.trunk_x
                + pelvis * self.pelvis_x
                + waist * self.waist_x
                + thigh * 0.42 * self.limb
                + calf * 0.32 * self.limb
                + forearm * 0.25 * self.limb);
        out.z += p.z
            * (trunk * self.trunk_z
                + pelvis * self.pelvis_z
                + thigh * self.limb
                + calf * self.limb * 1.25
                + forearm * self.limb);
        out.y += self.clavicle * bell(y, 0.765, 0.084) * smooth(0.048, 0.151, x);
        out.z += self.sternum
            * bell(y, 0.710, 0.101)
            * bell(x, 0.048, 0.095)
            * smooth(-0.02, 0.023, p.z);
        out.z -= self.glute
            * bell(y, 0.505, 0.092)
            * bell(x, 0.048, 0.082)
            * (1. - smooth(-0.055, 0.015, p.z));
        if y < 0.855 {
            return out;
        }
        let front = smooth(-0.006, 0.024, p.z);
        out.x += p.x
            * (self.chin_x * bell(y, 0.883, 0.025)
                + self.temple_x * smooth(0.922, 0.972, y)
                + self.cheek_x * bell(y, 0.912, 0.016) * front);
        out.y += self.midface_y * bell(y, 0.913, 0.031) * front;
        out.y += self.forehead_y * smooth(0.935, 0.992, y);
        out.z += self.bridge_z * bell(y, 0.917, 0.024) * bell(x, 0., 0.015) * front;
        out.z += self.brow_z * bell(y, 0.934, 0.012) * bell(x, 0.016, 0.024) * front;
        out.z += self.cheek_z * bell(y, 0.903, 0.020) * bell(x, 0.024, 0.022) * front;
        out.x += (p.x / 0.009).clamp(-1., 1.)
            * self.eye_x
            * bell(y, 0.926, 0.016)
            * bell(x, 0.020, 0.018)
            * front;
        out
    }
}

impl Identity {
    pub(super) fn prepare(self) -> PreparedIdentity {
        let jitter = |k| 2. * unit(self.seed, k) - 1.;
        let body = self.body.unwrap_or_else(|| {
            [
                Body::Rangy,
                Body::Compact,
                Body::Powerful,
                Body::Lanky,
                Body::Stocky,
            ][(mix(self.seed ^ 0x9ca5e367) % 5) as usize]
        });
        let (leg, thorax, hip, limb, depth) = match body {
            Body::Rangy => (0.037, -0.085, -0.054, -0.055, -0.060),
            Body::Compact => (-0.032, 0.038, 0.125, 0.037, 0.087),
            Body::Powerful => (-0.008, 0.158, -0.030, 0.118, 0.122),
            Body::Lanky => (0.058, -0.135, -0.095, -0.110, -0.095),
            Body::Stocky => (-0.048, 0.120, 0.145, 0.098, 0.140),
        };
        let (clavicle, sternum, glute) = match body {
            Body::Rangy => (-0.007, -0.0025, 0.0015),
            Body::Compact => (-0.002, 0.0020, 0.0058),
            Body::Powerful => (0.007, 0.0061, 0.0038),
            Body::Lanky => (-0.011, -0.0040, -0.0010),
            Body::Stocky => (0.004, 0.0052, 0.0072),
        };
        let (chin, temple, cheek, bridge, midface) = match self.face.unwrap_or_else(|| {
            [
                Head::Oval,
                Head::Angular,
                Head::Round,
                Head::Heart,
                Head::Square,
            ][(mix(self.seed ^ 0x65ef6107) % 5) as usize]
        }) {
            Head::Oval => (-0.074, 0.060, -0.04, 0.0007, 0.0015),
            Head::Angular => (0.108, -0.056, 0.116, 0.0031, -0.0002),
            Head::Round => (0.034, 0.115, 0.142, -0.0017, -0.0020),
            Head::Heart => (-0.125, 0.125, 0.130, 0.0012, 0.0010),
            Head::Square => (0.155, 0.065, 0.055, 0.0022, -0.0010),
        };
        PreparedIdentity {
            leg: leg + 0.020 * self.leg_length + 0.012 * jitter(1),
            neck_y: 0.014 * self.neck_length,
            trunk_x: thorax + 0.12 * self.torso_width + 0.030 * jitter(2),
            pelvis_x: hip + 0.092 * self.hip_width + 0.024 * jitter(3),
            waist_x: 0.050 * jitter(4) - 0.25 * thorax,
            limb,
            trunk_z: depth + 0.075 * self.torso_width,
            pelvis_z: hip * 0.42 + 0.03 * jitter(5),
            clavicle,
            sternum,
            glute,
            chin_x: chin + 0.115 * self.chin_width + 0.035 * jitter(6),
            temple_x: temple + 0.033 * jitter(7),
            cheek_x: cheek + 0.04 * jitter(8),
            midface_y: midface + 0.00065 * jitter(9),
            forehead_y: 0.0075 * self.forehead_height,
            bridge_z: bridge + 0.0028 * self.nose_bridge + 0.00085 * jitter(10),
            brow_z: 0.0034 * self.brow_depth,
            cheek_z: 0.008 * cheek + 0.00055 * jitter(11),
            eye_x: 0.0027 * self.eye_spacing + 0.00085 * jitter(12),
        }
    }

    pub(super) fn validate(self, path: &str) -> Result<(), SceneError> {
        for (k, v) in [
            ("leg_length", self.leg_length),
            ("hip_width", self.hip_width),
            ("torso_width", self.torso_width),
            ("neck_length", self.neck_length),
            ("eye_spacing", self.eye_spacing),
            ("chin_width", self.chin_width),
            ("forehead_height", self.forehead_height),
            ("brow_depth", self.brow_depth),
            ("nose_bridge", self.nose_bridge),
        ] {
            if !(-1.0..=1.).contains(&v) {
                return Err(crate::error(
                    "invalid_range",
                    format!("{path}.identity.{k}"),
                    "expected a finite proportion in -1..=1",
                ));
            }
        }
        Ok(())
    }
    pub(super) fn apply(self, p: Vec3, out: Vec3) -> Vec3 {
        self.prepare().apply(p, out)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Expression {
    Neutral,
    Joy,
    Concern,
    Surprise,
    Focus,
}
impl Expression {
    pub(super) fn weights(self) -> [f32; 4] {
        match self {
            Self::Neutral => [0.; 4],
            Self::Joy => [0.92, 0.15, 0., 0.30],
            Self::Concern => [0., 0.55, 0.72, 0.05],
            Self::Surprise => [0.06, 0.96, 0.04, 0.],
            Self::Focus => [0., 0.05, 0.19, 0.80],
        }
    }
}
