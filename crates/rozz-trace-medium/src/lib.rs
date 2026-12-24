//! Finite homogeneous media and a deterministic, truncated Beer–Lambert event.
//!
//! The caller selects visibility and incident radiance. The pure kernel does
//! not know about a BVH, scene format, threads, files, or lighting profiles.
use glam::{DVec3, Vec3A};

/// One medium with a scalar total extinction and linear RGB single-scatter
/// albedo. Callers validate positive finite extinction and albedo in [0,1].
#[derive(Clone, Copy)]
pub struct Medium {
    pub extinction: f32,
    pub albedo: Vec3A,
}

impl Medium {
    pub fn transmittance(self, distance: f32) -> f32 {
        (-f64::from(self.extinction) * f64::from(distance)).exp() as f32
    }
}

/// A finite interval along a ray in scene metres. Rays have unit direction.
#[derive(Clone, Copy)]
pub struct Span {
    pub start: f32,
    pub end: f32,
}

impl Span {
    pub fn new(start: f32, end: f32) -> Option<Self> {
        (start.is_finite() && end.is_finite() && start >= 0. && end > start)
            .then_some(Self { start, end })
    }

    pub fn transmittance(self, medium: Medium) -> f32 {
        (-f64::from(medium.extinction) * (f64::from(self.end) - f64::from(self.start))).exp() as f32
    }

    /// Sample the contribution of the first collision conditioned on a
    /// collision. Multiplying by the returned mass removes the conditioning.
    /// The stable expm1/log1p pair preserves very optically thin intervals.
    pub fn sample(self, extinction: f32, u: f32) -> Scatter {
        let sigma = f64::from(extinction);
        let start = f64::from(self.start);
        let end = f64::from(self.end);
        let optical_depth = sigma * (end - start);
        let mass = -(-optical_depth).exp_m1();
        let u = f64::from(u.clamp(0., 1. - 0.5 * f32::EPSILON));
        let distance = start - (-u * mass).ln_1p() / sigma;
        Scatter {
            distance: distance.min(end) as f32,
            transmittance: (-optical_depth).exp() as f32,
            mass: mass as f32,
        }
    }
}

#[derive(Clone, Copy)]
pub struct Scatter {
    pub distance: f32,
    pub transmittance: f32,
    pub mass: f32,
}

#[derive(Clone, Copy)]
pub struct Bounds {
    pub min: Vec3A,
    pub max: Vec3A,
}

impl Bounds {
    fn clip(self, origin: Vec3A, direction: Vec3A, limit: f32) -> Option<Span> {
        if !origin.is_finite()
            || !direction.is_finite()
            || direction == Vec3A::ZERO
            || limit <= 0.
            || limit.is_nan()
        {
            return None;
        }
        let mut start = 0.0_f64;
        let mut end = f64::from(limit);
        for i in 0..3 {
            let o = f64::from(origin[i]);
            let d = f64::from(direction[i]);
            let lo = f64::from(self.min[i]);
            let hi = f64::from(self.max[i]);
            if d == 0. {
                if o < lo || o > hi {
                    return None;
                }
                continue;
            }
            let a = (lo - o) / d;
            let b = (hi - o) / d;
            start = start.max(a.min(b));
            end = end.min(a.max(b));
            if end <= start {
                return None;
            }
        }
        Span::new(start as f32, end as f32)
    }
}

#[derive(Clone, Copy)]
pub struct Fog {
    pub bounds: Bounds,
    pub medium: Medium,
}

impl Fog {
    pub fn segment(self, origin: Vec3A, direction: Vec3A, limit: f32) -> Option<Span> {
        self.bounds.clip(origin, direction, limit)
    }

    pub fn transmittance(self, origin: Vec3A, direction: Vec3A, limit: f32) -> f32 {
        self.segment(origin, direction, limit)
            .map_or(1., |span| span.transmittance(self.medium))
    }
}

/// Finite interiors with analytically known exit distances. The sphere uses
/// the authored radius, not the inscribed polygonal raster approximation.
#[derive(Clone, Copy)]
pub enum Interior {
    Box(Bounds),
    Sphere { center: Vec3A, radius: f32 },
}

#[derive(Clone, Copy)]
pub struct Subsurface {
    pub interior: Interior,
    pub medium: Medium,
    pub strength: f32,
}

impl Subsurface {
    pub fn exit_distance(self, origin: Vec3A, direction: Vec3A) -> Option<f32> {
        match self.interior {
            Interior::Box(bounds) => {
                let span = bounds.clip(origin, direction, f32::INFINITY)?;
                (span.start == 0.).then_some(span.end)
            }
            Interior::Sphere { center, radius } => {
                let d = DVec3::from_array(direction.to_array().map(f64::from));
                let p = DVec3::from_array(origin.to_array().map(f64::from))
                    - DVec3::from_array(center.to_array().map(f64::from));
                let r = f64::from(radius);
                let a = d.length_squared();
                let c = p.length_squared() - r * r;
                let b = p.dot(d);
                if !a.is_finite() || a <= 0. || !c.is_finite() || c > 8. * f64::EPSILON * r * r {
                    return None;
                }
                let c = c.min(0.);
                let root = (b * b - a * c).sqrt();
                let exit = if b > 0. {
                    -c / (root + b)
                } else {
                    (root - b) / a
                };
                let exit = exit as f32;
                (exit.is_finite() && exit > 0.).then_some(exit)
            }
        }
    }
}
