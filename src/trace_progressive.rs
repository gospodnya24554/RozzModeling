//! One-shot continuation of fixed-sample pinhole CPU paths, not a new integrator.
use super::{
    bvh::{CandidateFilter, Solid},
    denoise::{self, Guide, Sample},
    luma, masked, pack,
    paint::MaskTraversal,
    paint_guide::Coverage,
    reserved, schedule, Lighting, Rng, TraceError, TraceOptions, Tracer, View,
};
use crate::scene::{Camera, Generated, Scene};
use glam::{Vec3, Vec3A};
use std::{
    mem::size_of,
    sync::atomic::{AtomicU64, Ordering},
};

pub(crate) const LIMIT_SIDE: u32 = 1024;
pub(crate) const LIMIT_PIXELS: u64 = 262_144;
pub(crate) const FINAL: u32 = 32;
pub(crate) const STAGES: [u32; 4] = [4, 8, 16, FINAL];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Profile {
    Untextured,
    OpaqueBaseColor,
    System,
}

impl Profile {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Untextured => "fixed32_untextured_pinhole",
            Self::OpaqueBaseColor => "fixed32_opaque_base_color_pinhole",
            Self::System => "fixed32_system_pinhole",
        }
    }
}

/// The legacy scalar preparation remains byte-stable. The canonical
/// preparation uses the same bounded material and media path as final trace.
pub(crate) struct PreparedTracer {
    tracer: Tracer,
    system: bool,
}

impl PreparedTracer {
    pub(crate) fn new(world: &Generated, profile: Profile) -> Result<Self, TraceError> {
        match profile {
            Profile::Untextured if world.textured() => return Err(TraceError::Texture),
            Profile::OpaqueBaseColor => {
                let mut has_base_color = false;
                for mesh in &world.meshes {
                    if mesh.normal_paint.is_some() || mesh.metallic_roughness.is_some() {
                        return Err(TraceError::Texture);
                    }
                    if let Some(paint) = &mesh.paint {
                        if paint.alpha_cutoff.is_some() || !paint.filter.is_nearest() {
                            return Err(TraceError::Texture);
                        }
                        has_base_color = true;
                    }
                }
                if !has_base_color {
                    return Err(TraceError::Texture);
                }
            }
            Profile::Untextured => {}
            Profile::System => return Err(TraceError::Settings),
        }
        Ok(Self {
            tracer: Tracer::new(world)?,
            system: false,
        })
    }

    pub(crate) fn new_system(
        world: &Generated,
        scene: &Scene,
        owners: &[usize],
    ) -> Result<Self, TraceError> {
        Ok(Self {
            tracer: Tracer::new_system(world, scene, owners)?,
            system: true,
        })
    }

    pub(crate) fn memory_bytes(&self) -> usize {
        self.tracer.memory_bytes()
    }
}

pub(crate) fn bounded(width: u32, height: u32) -> bool {
    (1..=LIMIT_SIDE).contains(&width)
        && (1..=LIMIT_SIDE).contains(&height)
        && u64::from(width) * u64::from(height) <= LIMIT_PIXELS
}

// Keep three full f32 channels, not the fourth SIMD lane or invariant jitter.
#[repr(C, align(8))]
struct Pixel {
    rng: Rng,
    sum: [f32; 3],
}

const _: () = assert!(size_of::<Pixel>() == 24);

#[derive(Default)]
struct Moment {
    squares: f32,
    coverage: Coverage,
}

pub(crate) struct Workspace {
    pub(crate) state_bytes: u64,
    pub(crate) packed_frame_bytes: u64,
}

pub(crate) struct Progressive<'a> {
    tracer: &'a Tracer,
    view: View,
    lights: Lighting,
    exposure: f32,
    seed: u64,
    workers: usize,
    completed: u32,
    traced: u64,
    poisoned: bool,
    pixels: Vec<Pixel>,
    moments: Vec<Moment>,
    mask_budget: Option<masked::WorkBudget>,
    packed: Vec<u32>,
    packed_at: u32,
}

impl<'a> Progressive<'a> {
    pub(crate) fn new(
        prepared: &'a PreparedTracer,
        camera: &Camera,
        o: TraceOptions,
        workers: usize,
    ) -> Result<Self, TraceError> {
        if !bounded(o.width, o.height) {
            return Err(TraceError::Dimensions);
        }
        if o.samples != FINAL
            || (o.denoise && !prepared.system)
            || o.adaptive_error.is_some()
            || o.lens_radius != 0.
            || o.focus_distance.is_some()
        {
            return Err(TraceError::Settings);
        }
        let tracer = &prepared.tracer;
        let (view, count, workers) = tracer.frame_setup(camera, &o, workers)?;
        let mut pixels = reserved(count)?;
        if pixels.capacity() as u64 > LIMIT_PIXELS {
            return Err(TraceError::Allocation);
        }
        pixels.extend((0..count).map(|index| {
            let mut rng = Rng::pixel(o.seed, index);
            // Advance the actual transport RNG past the two camera draws.
            rng.pair();
            Pixel { rng, sum: [0.; 3] }
        }));
        let mut moments = Vec::new();
        if o.denoise {
            moments = reserved(count)?;
            if moments.capacity() as u64 > LIMIT_PIXELS {
                return Err(TraceError::Allocation);
            }
            moments.resize_with(count, Moment::default);
        }
        Ok(Self {
            tracer,
            view,
            lights: Lighting {
                sun: tracer.sun.with_radius(o.sun_angle_deg.to_radians()),
                sky: o.sky_strength,
            },
            exposure: o.exposure_ev.exp2(),
            seed: o.seed,
            workers,
            completed: 0,
            traced: 0,
            poisoned: false,
            pixels,
            moments,
            mask_budget: (prepared.system && tracer.mask_paint().is_some())
                .then(|| masked::WorkBudget::new(masked::MAX_VISITS)),
            packed: Vec::new(),
            packed_at: 0,
        })
    }

    /// A cancelled partial pass is never exposed or resumed.
    pub(crate) fn advance(&mut self, stopped: &(impl Fn() -> bool + Sync)) -> Option<u32> {
        let target = *STAGES.iter().find(|&&n| n > self.completed)?;
        if self.poisoned || stopped() {
            self.poisoned = true;
            return None;
        }
        let made = self.advance_system(target, stopped);
        self.finish_advance(target, made, stopped)
    }

    fn finish_advance(
        &mut self,
        target: u32,
        made: u64,
        stopped: &impl Fn() -> bool,
    ) -> Option<u32> {
        self.traced += made;
        if made != self.pixels.len() as u64 * u64::from(target - self.completed)
            || stopped()
            || self.mask_exhausted()
        {
            self.poisoned = true;
            return None;
        }
        self.completed = target;
        Some(target)
    }

    fn advance_system(&mut self, target: u32, stopped: &(impl Fn() -> bool + Sync)) -> u64 {
        let band = self.view.width * 4;
        let actual = AtomicU64::new(0);
        let pass = SystemPass {
            tracer: self.tracer,
            view: &self.view,
            lights: &self.lights,
            seed: self.seed,
            samples: self.completed..target,
            stopped,
        };
        let mask = self.tracer.mask_paint().zip(self.mask_budget.as_ref());
        let visit = |i, pixels: &mut [Pixel], moments: Option<&mut [Moment]>| {
            let made = if let Some((paint, budget)) = mask {
                let mut filter = MaskTraversal {
                    paint,
                    loan: budget.loan(),
                };
                pass.band(i * band, pixels, moments, &mut filter)
            } else {
                pass.band(i * band, pixels, moments, &mut Solid)
            };
            actual.fetch_add(made, Ordering::Relaxed);
        };
        if self.moments.is_empty() {
            schedule(
                self.pixels.chunks_mut(band).enumerate(),
                self.workers,
                |i, pixels| {
                    visit(i, pixels, None);
                },
            );
        } else {
            schedule(
                self.pixels
                    .chunks_mut(band)
                    .zip(self.moments.chunks_mut(band))
                    .enumerate(),
                self.workers,
                |i, (pixels, moments)| visit(i, pixels, Some(moments)),
            );
        }
        actual.into_inner()
    }

    fn filtered(&self) -> Result<Vec<Sample>, TraceError> {
        let count = self.pixels.len();
        let mut first = reserved(count)?;
        let mut second = reserved(count)?;
        let mut guides = reserved(count)?;
        first.resize(count, Sample::default());
        second.resize(count, Sample::default());
        guides.resize(count, Guide::default());
        let band = self.view.width * 4;
        let mapped = self.tracer.paint.is_some();
        let mask = self.tracer.mask_paint().zip(self.mask_budget.as_ref());
        let build = |index: usize, colors: &mut [Sample], features: &mut [Guide]| {
            if let Some((paint, budget)) = mask {
                let mut filter = MaskTraversal {
                    paint,
                    loan: budget.loan(),
                };
                self.guide_band(index, colors, features, &mut filter);
            } else {
                self.guide_band(index, colors, features, &mut Solid);
            }
        };
        schedule(
            first
                .chunks_mut(band)
                .zip(guides.chunks_mut(band))
                .enumerate(),
            self.workers,
            |i, (colors, features)| build(i * band, colors, features),
        );
        if self.mask_exhausted() {
            return Err(TraceError::MaskWork);
        }
        let shape = [self.view.width, count / self.view.width];
        denoise::resolve_system(
            &mut first,
            &mut second,
            &guides,
            shape,
            self.workers,
            mapped,
        );
        Ok(first)
    }

    fn guide_band<F: CandidateFilter>(
        &self,
        from: usize,
        colors: &mut [Sample],
        features: &mut [Guide],
        filter: &mut F,
    ) {
        for (index, (sample, guide)) in (from..).zip(colors.iter_mut().zip(features)) {
            let moment = &self.moments[index];
            *sample = denoise::estimate_sample(
                Vec3A::from_array(self.pixels[index].sum),
                moment.squares,
                self.completed,
                true,
            );
            let Ok(feature) = self
                .tracer
                .system_guide(&self.view, index, moment.coverage, filter)
            else {
                return;
            };
            *guide = feature;
        }
    }

    pub(crate) fn image(&mut self) -> Result<&[u32], TraceError> {
        if self.poisoned || self.completed == 0 {
            return Err(TraceError::Settings);
        }
        if self.packed_at == self.completed {
            return Ok(&self.packed);
        }
        let filtered = if self.moments.is_empty() {
            None
        } else {
            Some(self.filtered()?)
        };
        if self.packed.is_empty() {
            let mut packed = reserved(self.pixels.len())?;
            if packed.capacity() as u64 > LIMIT_PIXELS {
                return Err(TraceError::Allocation);
            }
            packed.resize(self.pixels.len(), 0);
            self.packed = packed;
        }
        let samples = self.completed as f32;
        let band = self.view.width * 4;
        let exposure = self.exposure;
        let pixels = &self.pixels;
        schedule(
            self.packed.chunks_mut(band).enumerate(),
            self.workers,
            |i, packed| {
                if let Some(filtered) = &filtered {
                    for (dest, src) in packed.iter_mut().zip(&filtered[i * band..]) {
                        *dest = pack(Vec3A::from(src.mean) * exposure);
                    }
                    return;
                }
                for (dest, src) in packed.iter_mut().zip(&pixels[i * band..]) {
                    let mean = Vec3::from(Vec3A::from_array(src.sum) / samples);
                    *dest = pack(Vec3A::from(mean) * exposure);
                }
            },
        );
        self.packed_at = self.completed;
        Ok(&self.packed)
    }

    pub(crate) fn traced_samples(&self) -> u64 {
        self.traced
    }

    pub(crate) fn mask_exhausted(&self) -> bool {
        self.mask_budget
            .as_ref()
            .is_some_and(masked::WorkBudget::stopped)
    }

    pub(crate) fn workspace(&self) -> Workspace {
        Workspace {
            state_bytes: (self.pixels.capacity() * size_of::<Pixel>()
                + self.moments.capacity() * size_of::<Moment>()) as u64,
            packed_frame_bytes: (self.packed.capacity() * size_of::<u32>()) as u64,
        }
    }
}

struct SystemPass<'a, Stop> {
    tracer: &'a Tracer,
    view: &'a View,
    lights: &'a Lighting,
    seed: u64,
    samples: std::ops::Range<u32>,
    stopped: &'a Stop,
}

impl<Stop: Fn() -> bool> SystemPass<'_, Stop> {
    fn band<F: CandidateFilter>(
        &self,
        first: usize,
        pixels: &mut [Pixel],
        mut moments: Option<&mut [Moment]>,
        filter: &mut F,
    ) -> u64 {
        let width = self.view.width;
        let mapped = self.tracer.paint.is_some();
        let mut work = 0;
        for (offset, p) in pixels.iter_mut().enumerate() {
            if offset.is_multiple_of(width) && (self.stopped)() {
                break;
            }
            let index = first + offset;
            // Recover only fixed camera phase; the retained RNG continues
            // the actual light/medium draws instead of retracing earlier spp.
            let [rx, ry] = Rng::pixel(self.seed, index).pair();
            let x = (index % width) as f32;
            let y = (index / width) as f32;
            let mut sum = Vec3A::from_array(p.sum);
            let mut moment = moments.as_deref_mut().map(|m| &mut m[offset]);
            for i in self.samples.clone() {
                let j = i as f32;
                let dx = (rx + 0.754_877_7 * j).fract();
                let dy = (ry + 0.569_840_3 * j).fract();
                let ray = self.view.ray(x + dx, y + dy);
                let result = if let Some(moment) = moment.as_deref_mut().filter(|_| mapped) {
                    self.tracer.system_path(
                        ray,
                        &mut p.rng,
                        self.lights,
                        &mut moment.coverage,
                        filter,
                    )
                } else {
                    self.tracer
                        .system_path(ray, &mut p.rng, self.lights, &mut (), filter)
                };
                let Ok(radiance) = result else { return work };
                sum += radiance;
                if let Some(moment) = moment.as_deref_mut() {
                    let y = luma(radiance);
                    moment.squares += y * y;
                }
                work += 1;
            }
            p.sum = sum.to_array();
        }
        work
    }
}

#[cfg(test)]
#[path = "trace_progressive_tests.rs"]
mod tests;
