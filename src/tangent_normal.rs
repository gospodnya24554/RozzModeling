//! Isolated glTF authored-tangent normal math; no importer/renderer integration.
//!
//! This profile preserves an explicitly authored frame. It does not calculate
//! MikkTSpace tangents or encode/decode PNG. The texel entry is raw linear/data
//! RGB8 (not sRGB-decoded base color), with its original byte values intact.
#![forbid(unsafe_code)]

use glam::{DMat3, DVec3, Vec3, Vec4};

const UNIT_EPSILON: f32 = 1e-4;
const ORTHOGONAL_EPSILON: f32 = 1e-4;
const MIN_RELATIVE_DETERMINANT: f64 = 1e-12;
const COS_30: f32 = 0.8660254;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    InvalidNormal,
    InvalidTangent,
    InvalidHandedness,
    NonOrthogonal,
    InvalidTransform,
    MixedHandedness,
    IncoherentFrame,
    InvalidScale,
    UnsupportedTexel,
    DegenerateFrame,
}

fn valid_unit(v: Vec3) -> bool {
    v.is_finite() && (v.length_squared() - 1.0).abs() <= UNIT_EPSILON
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Frame {
    normal: Vec3,
    tangent: Vec4,
}

impl Frame {
    /// Check the authored attributes without rewriting identity-space bytes.
    pub fn authored(normal: Vec3, tangent: Vec4) -> Result<Self, Error> {
        if !valid_unit(normal) {
            return Err(Error::InvalidNormal);
        }
        if !valid_unit(tangent.truncate()) {
            return Err(Error::InvalidTangent);
        }
        if tangent.w != 1.0 && tangent.w != -1.0 {
            return Err(Error::InvalidHandedness);
        }
        if normal.dot(tangent.truncate()).abs() > ORTHOGONAL_EPSILON {
            return Err(Error::NonOrthogonal);
        }
        Ok(Self { normal, tangent })
    }

    pub fn normal(self) -> Vec3 {
        self.normal
    }
    pub fn tangent(self) -> Vec4 {
        self.tangent
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Transform {
    linear: DMat3,
    normal_matrix: DMat3,
    orientation: f32,
}

impl Transform {
    /// This is the affine transform's linear part; translation never affects
    /// directions. Precompute one transform for all vertices of a node.
    pub fn from_linear(linear: DMat3) -> Result<Self, Error> {
        if !linear.is_finite() {
            return Err(Error::InvalidTransform);
        }
        let rx = linear.x_axis.abs().max_element();
        let ry = linear.y_axis.abs().max_element();
        let rz = linear.z_axis.abs().max_element();
        let size = rx.max(ry).max(rz);
        if !(size > 0.0 && size.is_finite()) {
            return Err(Error::InvalidTransform);
        }
        // A positive uniform rescale changes neither orientation nor the
        // normalized directions. It avoids overflow/underflow in determinant.
        let linear = DMat3::from_cols(
            linear.x_axis / size,
            linear.y_axis / size,
            linear.z_axis / size,
        );
        let det = linear.determinant();
        if !det.is_finite() || det.abs() < MIN_RELATIVE_DETERMINANT {
            return Err(Error::InvalidTransform);
        }
        let normal_matrix = linear.inverse().transpose();
        if !normal_matrix.is_finite() {
            return Err(Error::InvalidTransform);
        }
        Ok(Self {
            linear,
            normal_matrix,
            orientation: if det < 0.0 { -1.0 } else { 1.0 },
        })
    }

    pub fn apply(self, source: Frame) -> Result<Frame, Error> {
        if self.linear == DMat3::IDENTITY {
            return Ok(source);
        }
        let n = normalized64(self.normal_matrix * source.normal.as_dvec3())
            .ok_or(Error::InvalidTransform)?;
        let t = self.linear * source.tangent.truncate().as_dvec3();
        let t = normalized64(t - n * n.dot(t)).ok_or(Error::InvalidTransform)?;
        // Reflect orientation once. Changing triangle index order during import
        // is separate, and must not flip this basis sign a second time.
        Frame::authored(
            n.as_vec3(),
            t.as_vec3().extend(source.tangent.w * self.orientation),
        )
    }
}

fn normalized64(v: DVec3) -> Option<DVec3> {
    let magnitude = v.abs().max_element();
    if v.is_finite() && magnitude > 0.0 {
        (v / magnitude).try_normalize()
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scale(f32);

impl Scale {
    /// Deliberate first-profile bound, not a restriction of glTF in general.
    pub fn new(value: f32) -> Result<Self, Error> {
        if (0.0..=2.0).contains(&value) {
            Ok(Self(value))
        } else {
            Err(Error::InvalidScale)
        }
    }
    pub fn value(self) -> f32 {
        self.0
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Triangle {
    handedness: f32,
}

impl Triangle {
    /// Reuse an invariant established by preparing every source triangle:
    /// the first vertex's handedness is finite, signed one, and shared.
    pub(crate) fn from_validated_handedness(handedness: f32) -> Self {
        debug_assert!(handedness == 1.0 || handedness == -1.0);
        Self { handedness }
    }

    /// Refuse undefined sign interpolation and dangerously incoherent frames.
    /// Convex combinations within each 30° cone remain in that cone. Since
    /// the two anchor axes are orthogonal, the interpolated N and T cannot
    /// become parallel with positive perspective weights in this profile.
    pub fn prepare(frame: [Frame; 3]) -> Result<Self, Error> {
        let anchor = frame[0];
        let handedness = anchor.tangent.w;
        if frame.iter().any(|v| v.tangent.w != handedness) {
            return Err(Error::MixedHandedness);
        }
        let n0 = anchor.normal.normalize();
        let t0 = anchor.tangent.truncate().normalize();
        if frame.iter().any(|v| {
            v.normal.normalize().dot(n0) < COS_30
                || v.tangent.truncate().normalize().dot(t0) < COS_30
        }) {
            return Err(Error::IncoherentFrame);
        }
        Ok(Self { handedness })
    }

    /// N/z and T/z may include a shared positive reciprocal-depth factor:
    /// length normalization makes division by that factor unnecessary.
    pub fn shade(
        self,
        n_over_z: Vec3,
        t_over_z: Vec3,
        rgb: [u8; 3],
        scale: Scale,
    ) -> Result<Vec3, Error> {
        // Strict profile: the encoded tangent normal points forward.
        if rgb[2] < 128 {
            return Err(Error::UnsupportedTexel);
        }
        let n = normalized32(n_over_z).ok_or(Error::DegenerateFrame)?;
        let t = normalized32(t_over_z).ok_or(Error::DegenerateFrame)?;
        let perp = t - n * n.dot(t);
        if perp.length_squared() < 1e-8 {
            return Err(Error::DegenerateFrame);
        }
        let t = normalized32(perp).ok_or(Error::DegenerateFrame)?;
        if scale.0 == 0.0 {
            return Ok(n);
        }
        let b = n.cross(t) * self.handedness;
        let [x, y, z] = rgb.map(|byte| 2.0 * f32::from(byte) / 255.0 - 1.0);
        normalized32(t * (x * scale.0) + b * (y * scale.0) + n * z).ok_or(Error::DegenerateFrame)
    }
}

fn normalized32(v: Vec3) -> Option<Vec3> {
    let magnitude = v.abs().max_element();
    if v.is_finite() && magnitude > 0.0 {
        (v / magnitude).try_normalize()
    } else {
        None
    }
}

#[cfg(test)]
#[path = "tangent_normal_tests.rs"]
mod tests;
