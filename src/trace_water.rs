//! An ideal, untinted dielectric boundary, not a closed water volume.
use glam::Vec3A;

const INDEX: f32 = 1.333;

#[derive(Clone, Copy)]
pub(super) struct Scatter {
    pub(super) direction: Vec3A,
    pub(super) in_water: bool,
    pub(super) weight: f32,
}

pub(super) struct Interface {
    up: Vec3A,
    reflected: Vec3A,
    refracted: Vec3A,
    in_water: bool,
    eta: f32,
    fresnel: f32,
}

impl Interface {
    pub(super) fn new(d: Vec3A, up: Vec3A, in_water: bool) -> Option<Self> {
        // Track only actual crossings of the finite top. No unstated side
        // walls and no air ray can enter through the back of the open sheet.
        let n = if in_water { -up } else { up };
        let ci = (-d.dot(n)).min(1.0);
        if ci <= 0.0 {
            return None;
        }
        let eta = if in_water { INDEX } else { INDEX.recip() };
        let sin_t2 = eta * eta * (1.0 - ci * ci);
        let reflected = (d + 2.0 * ci * n).normalize();
        let (refracted, fresnel) = if sin_t2 >= 1.0 {
            (Vec3A::ZERO, 1.0) // total internal reflection
        } else {
            let ct = (1.0 - sin_t2).sqrt();
            let refracted = (eta * d + (eta * ci - ct) * n).normalize();
            // Exact unpolarized power reflectance for the modeled interface.
            let rs = (eta * ci - ct) / (eta * ci + ct);
            let rp = (ci - eta * ct) / (ci + eta * ct);
            (refracted, (0.5 * (rs * rs + rp * rp)).clamp(0.0, 1.0))
        };
        Some(Self {
            up,
            reflected,
            refracted,
            in_water,
            eta,
            fresnel,
        })
    }

    pub(super) fn scatter(&self, u: f32) -> Scatter {
        // Probability already carries the Fresnel weight, so divide it
        // out in the estimator. A backward radiance transmission also
        // changes radiance by the squared ratio of indices.
        if u < self.fresnel || self.fresnel == 1.0 {
            Scatter {
                direction: self.reflected,
                in_water: self.in_water,
                weight: 1.0,
            }
        } else {
            Scatter {
                direction: self.refracted,
                in_water: !self.in_water,
                weight: self.eta * self.eta,
            }
        }
    }

    pub(super) fn origin(&self, p: Vec3A, epsilon: f32, scatter: Scatter) -> Vec3A {
        p + self.up * if scatter.in_water { -epsilon } else { epsilon }
    }
}

#[cfg(test)]
#[path = "trace_water_tests.rs"]
mod tests;
