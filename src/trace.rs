//! Offline diffuse/specular transport. The real-time reference renderer is
//! independent. This accelerator can be reused for repeated camera renders.
use crate::scene::{
    Camera, Generated, Geometry, Light, Material, Object, Scene, ShoreFoam, MAX_MESHES,
    MAX_TRIANGLES, MAX_VERTICES,
};
use crate::texture;
use crate::trace_medium::PreparedMedia;
use glam::{Vec3, Vec3A};
use rozz_trace_medium::{Fog, Span, Subsurface};
use std::{
    f32::consts::{FRAC_1_PI, TAU},
    fmt,
    mem::size_of,
    sync::{
        atomic::{AtomicU64, Ordering},
        Mutex,
    },
};

#[path = "trace_authored_normals.rs"]
pub(crate) mod authored_normals;
use authored_normals::NormalMap;
#[path = "trace_bvh.rs"]
mod bvh;
use bvh::{Bvh, CandidateFilter, Hit, Ray, Solid, Triangle};
#[path = "trace_denoise.rs"]
mod denoise;
use denoise::{Guide, Sample};
#[path = "trace_masked.rs"]
pub(crate) mod masked;
#[path = "trace_paint.rs"]
mod paint;
use paint::{MaskTraversal, Paints};
#[path = "trace_paint_guide.rs"]
mod paint_guide;
use paint_guide::{Coverage, Observe, Primary};
#[path = "trace_progressive.rs"]
pub(crate) mod progressive;
#[path = "trace_water.rs"]
mod water;

const MAX_SIDE: u32 = 4096;
const MAX_PIXELS: u64 = 4096 * 2160;
const MAX_MAPPED_DENOISE_PIXELS: u64 = 1920 * 1080;
pub const MAX_SAMPLES: u32 = 512;
pub(crate) const LINEAR_BASE_COLOR_FLAG: &str = "--linear-base-color";
pub(crate) const LINEAR_BASE_COLOR_PROFILE: &str = "opaque_linear_base_color";
pub const MAX_PIXEL_SAMPLES: u64 = 1_073_741_824;
const BOUNCES: u32 = 6;
const WORKERS: usize = 6;
const SUN_RADIUS_RAD: f32 = 0.020; // soft studio daylight, ~1.15 degrees
const MIN_ROUGHNESS: f32 = 0.055;

/// Settings for an offline shot. Distances are scene metres, the sun angle
/// is an angular radius, and exposure is applied only to SDR preview output.
#[derive(Debug, Clone, Copy)]
pub struct TraceOptions {
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    pub seed: u64,
    pub denoise: bool,
    pub adaptive_error: Option<f32>,
    pub lens_radius: f32,
    pub focus_distance: Option<f32>,
    pub exposure_ev: f32,
    pub sun_angle_deg: f32,
    pub sky_strength: f32,
}

impl Default for TraceOptions {
    fn default() -> Self {
        Self {
            width: 960,
            height: 540,
            samples: 24,
            seed: 0,
            denoise: false,
            adaptive_error: None,
            lens_radius: 0.0,
            focus_distance: None,
            exposure_ev: 0.0,
            sun_angle_deg: SUN_RADIUS_RAD.to_degrees(),
            sky_strength: 1.0,
        }
    }
}

impl TraceOptions {
    pub(crate) fn check_mapped_denoise(&self) -> Result<(), TraceError> {
        if self.lens_radius != 0. || self.adaptive_error.is_some() {
            return Err(TraceError::DenoiseProfile);
        }
        if u64::from(self.width) * u64::from(self.height) > MAX_MAPPED_DENOISE_PIXELS {
            return Err(TraceError::DenoiseArea);
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct TraceFrame<T> {
    pub pixels: Vec<T>,
    /// Number of camera paths actually traced, including calibration.
    pub traced_samples: u64,
    pub mask_bvh_visits: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TraceError {
    DoubleSided,
    VertexColor,
    Texture,
    LinearBaseColor,
    TextureInvalid,
    TextureBudget,
    AuthoredNormalScope,
    AuthoredNormalSettings,
    AuthoredNormalFrame,
    AuthoredNormalLimit,
    DenoiseProfile,
    DenoiseArea,
    MaskScope,
    MaskGeometry,
    MaskFrame,
    MaskWork,
    Dimensions,
    Samples,
    Settings,
    Camera,
    WaterCamera,
    Light,
    Geometry,
    Allocation,
}

impl fmt::Display for TraceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::DoubleSided => crate::scene::DOUBLE_SIDED_BACKEND,
            Self::VertexColor => crate::scene::packed_rgb::BACKEND,
            Self::Texture => "mapped water optics are not supported by the CPU tracer",
            Self::LinearBaseColor => "LINEAR trace requires static one-sided OPAQUE UV0 base color; binary MASK uses nearest alpha",
            Self::TextureInvalid => texture::INVALID.1,
            Self::TextureBudget => texture::BUDGET.1,
            Self::AuthoredNormalScope => "authored normal trace requires a static one-sided UV0 mesh with a normal map",
            Self::AuthoredNormalSettings => "the guarded legacy normal-map alias requires an unedited saved native scene",
            Self::AuthoredNormalFrame => "expected a coherent authored front NORMAL/TANGENT frame on nondegenerate triangles, forward raw RGB8 data and UV0 within [-128,128]",
            Self::AuthoredNormalLimit => "authored normal trace accepts at most 32 meshes, 32768 vertices, 65536 triangles, 2073600 pixels, 128 samples per pixel and 16777216 primary samples",
            Self::DenoiseProfile => "mapped denoising requires a pinhole camera and fixed samples per pixel",
            Self::DenoiseArea => "mapped denoising requires at most 2,073,600 pixels",
            Self::MaskScope => "binary MASK trace requires authored static triangle meshes, a pinhole camera, and fixed samples without animation or water optics",
            Self::MaskGeometry => "binary MASK trace accepts at most 128 meshes, 65,536 vertices and 65,536 triangles",
            Self::MaskFrame => "binary MASK trace accepts at most 2,073,600 pixels, 64 samples per pixel and 16,777,216 primary samples",
            Self::MaskWork => "binary MASK trace exhausted 64,000,000 BVH visits; reduce samples, resolution or scene complexity",
            Self::Dimensions => {
                "trace target must be 1..=4096 per axis and at most 8,847,360 pixels"
            }
            Self::Samples => {
                "expected 1..=512 samples per pixel and at most 1,073,741,824 total pixel samples"
            }
            Self::Settings => {
                "invalid exposure, lens, sun angle, sky strength or adaptive sampling settings"
            }
            Self::Camera => "trace camera has an invalid pose or field of view",
            Self::WaterCamera => {
                "the optical water camera and lens must start strictly above the finite surface"
            }
            Self::Light => {
                "trace light is nonfinite or outside the supported intensity/color range"
            }
            Self::Geometry => "trace geometry contains invalid values, indices or mesh counts",
            Self::Allocation => "could not allocate bounded trace buffers",
        })
    }
}

impl std::error::Error for TraceError {}

fn reserved<T>(n: usize) -> Result<Vec<T>, TraceError> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| TraceError::Allocation)?;
    Ok(v)
}

fn valid_coord(a: Vec3) -> bool {
    a.is_finite() && a.abs().max_element() <= 32_768.0
}

fn valid_color(a: Vec3) -> bool {
    a.is_finite() && a.min_element() >= 0.0 && a.max_element() <= 1.0
}

struct WaterMesh {
    material: u32,
    highest_y: f32,
    foam: Option<Box<ShoreFoam>>,
}

pub struct Tracer {
    accel: Bvh,
    normals: Vec<Vec3A>,
    materials: Vec<Surface>,
    paint: Option<Paints>,
    authored_normals: Option<NormalMap>,
    anchor: Vec3,
    sun: Sun,
    water: Option<WaterMesh>,
    media: Option<PreparedMedia>,
}

impl Tracer {
    pub(crate) fn new_system(
        world: &Generated,
        scene: &Scene,
        mesh_owners: &[usize],
    ) -> Result<Self, TraceError> {
        let mut tracer = Self::new(world)?;
        if scene.trace_media.is_some() {
            if mesh_owners.len() != world.meshes.len() {
                return Err(TraceError::Geometry);
            }
            tracer.media = Some(PreparedMedia::new(scene, mesh_owners, tracer.anchor)?);
        }
        Ok(tracer)
    }

    pub fn new(world: &Generated) -> Result<Self, TraceError> {
        if world.has_double_sided() {
            return Err(TraceError::DoubleSided);
        }
        if world.has_vertex_rgb() {
            return Err(TraceError::VertexColor);
        }
        let for_masks = world
            .meshes
            .iter()
            .any(|m| m.paint.as_ref().is_some_and(|p| p.alpha_cutoff.is_some()));
        let sun = Sun::new(world.light)?;
        if world.meshes.len() > MAX_MESHES {
            return Err(TraceError::Geometry);
        }
        let mut verts = 0;
        let mut faces = 0;
        for m in &world.meshes {
            let (v, t) = (m.vertices.len(), m.indices.len() / 3);
            if v > MAX_VERTICES - verts
                || t > MAX_TRIANGLES - faces
                || m.indices.len() % 3 != 0
                || !valid_color(m.material.base_color)
                || !(0.0..=1.0).contains(&m.material.roughness)
                || !(0.0..=1.0).contains(&m.material.metallic)
                || m.indices.iter().any(|&i| i as usize >= v)
                || m.vertices
                    .iter()
                    .any(|p| !valid_coord(p.position) || !p.normal.is_finite())
            {
                return Err(TraceError::Geometry);
            }
            verts += v;
            faces += t;
        }
        if for_masks {
            masked::check_counts(world.meshes.len(), verts, faces)?;
        }
        let paint = if world.textured() {
            let paint = Paints::new(world, for_masks)?;
            paint.has_bindings().then_some(paint)
        } else {
            None
        };
        let anchor = world
            .meshes
            .iter()
            .find_map(|m| m.vertices.first())
            .map_or(Vec3::ZERO, |v| v.position);
        let authored_normals = if world.has_normal_maps() {
            Some(NormalMap::prepare(world, anchor)?)
        } else {
            None
        };
        let mut triangles = reserved(faces)?;
        let mut materials = reserved(world.meshes.len())?;
        let mut next_normal = 0u32;
        for (material, m) in world.meshes.iter().enumerate() {
            materials.push(Surface::from(m.material));
            let base = next_normal;
            // Keep the original mesh/vertex ordinals from the validated prefix sums.
            next_normal += m.vertices.len() as u32;
            triangles.extend(m.indices.as_chunks::<3>().0.iter().map(|idx| {
                Triangle::new(
                    idx.map(|i| Vec3A::from(m.vertices[i as usize].position - anchor)),
                    idx.map(|i| base + i),
                    material as u32,
                )
            }));
        }
        let accel = Bvh::new(triangles)?;
        // The build scratch is gone before allocating normals. This fills the
        // same vertex sequence and applies the same normalization as before.
        let mut normals = reserved(verts)?;
        for m in &world.meshes {
            normals.extend(
                m.vertices
                    .iter()
                    .map(|v| Vec3A::from(v.normal).normalize_or_zero()),
            );
        }
        Ok(Self {
            accel,
            normals,
            materials,
            paint,
            authored_normals,
            anchor,
            sun,
            water: None,
            media: None,
        })
    }

    pub(crate) fn new_with_water_optics(
        world: &Generated,
        mesh: usize,
    ) -> Result<Self, TraceError> {
        let selected = world.meshes.get(mesh).ok_or(TraceError::Geometry)?;
        let highest_y = selected
            .vertices
            .iter()
            .map(|v| v.position.y)
            .fold(f32::NEG_INFINITY, f32::max);
        if selected.indices.is_empty() || !highest_y.is_finite() {
            return Err(TraceError::Geometry);
        }
        if world.camera.eye.y <= highest_y {
            return Err(TraceError::WaterCamera);
        }
        if world.textured() {
            return Err(TraceError::Texture);
        }
        let mut tracer = Self::new(world)?;
        tracer.water = Some(WaterMesh {
            material: mesh as u32,
            highest_y,
            foam: None,
        });
        Ok(tracer)
    }

    pub(crate) fn new_with_shore_foam(
        world: &Generated,
        mesh: usize,
        foam: ShoreFoam,
    ) -> Result<Self, TraceError> {
        let mut tracer = Self::new_with_water_optics(world, mesh)?;
        tracer.water.as_mut().expect("validated water").foam = Some(Box::new(foam));
        Ok(tracer)
    }

    /// Owned accelerator, material, normal, optional painted UV and shoreline capacities.
    /// Shared PNG buffers are included in the originating geometry's memory. This count
    /// excludes frame buffers: the returned frame needs 4 (SDR) or 12 (linear RGB) bytes per pixel.
    pub fn memory_bytes(&self) -> usize {
        self.accel.memory_bytes()
            + self.normals.capacity() * size_of::<Vec3A>()
            + self.materials.capacity() * size_of::<Surface>()
            + self.paint.as_ref().map_or(0, Paints::memory_bytes)
            + self
                .authored_normals
                .as_ref()
                .map_or(0, NormalMap::memory_bytes)
            + self
                .water
                .as_ref()
                .and_then(|w| w.foam.as_deref())
                .map_or(0, ShoreFoam::bytes)
            + self.media.as_ref().map_or(0, PreparedMedia::memory_bytes)
    }

    /// Legacy SDR API with default camera, lighting, and sampling settings.
    #[allow(dead_code, reason = "legacy convenience API for renderer embedders")]
    pub fn render(
        &self,
        camera: &Camera,
        width: u32,
        height: u32,
        samples: u32,
        seed: u64,
    ) -> Result<Vec<u32>, TraceError> {
        self.render_with(
            camera,
            TraceOptions {
                width,
                height,
                samples,
                seed,
                ..TraceOptions::default()
            },
        )
        .map(|frame| frame.pixels)
    }

    #[allow(dead_code, reason = "legacy convenience API for renderer embedders")]
    pub fn render_denoised(
        &self,
        camera: &Camera,
        width: u32,
        height: u32,
        samples: u32,
        seed: u64,
    ) -> Result<Vec<u32>, TraceError> {
        self.render_with(
            camera,
            TraceOptions {
                width,
                height,
                samples,
                seed,
                denoise: true,
                ..TraceOptions::default()
            },
        )
        .map(|frame| frame.pixels)
    }

    pub fn render_with(
        &self,
        camera: &Camera,
        o: TraceOptions,
    ) -> Result<TraceFrame<u32>, TraceError> {
        let exposure = o.exposure_ev.exp2();
        self.render_frame(camera, &o, available_workers(), |color| {
            pack(Vec3A::from(color) * exposure)
        })
    }

    /// Scene-linear RGB. The output is not tone mapped or exposure scaled.
    pub fn render_hdr(
        &self,
        camera: &Camera,
        o: TraceOptions,
    ) -> Result<TraceFrame<Vec3>, TraceError> {
        self.render_frame(camera, &o, available_workers(), |color| color)
    }

    fn render_frame<T: Default + Copy + Send>(
        &self,
        camera: &Camera,
        o: &TraceOptions,
        workers: usize,
        encode: impl Fn(Vec3) -> T + Sync,
    ) -> Result<TraceFrame<T>, TraceError> {
        self.render_frame_with_limit::<{ masked::MAX_VISITS }, T>(camera, o, workers, encode)
    }

    fn render_frame_with_limit<const MASK_LIMIT: u64, T: Default + Copy + Send>(
        &self,
        camera: &Camera,
        o: &TraceOptions,
        workers: usize,
        encode: impl Fn(Vec3) -> T + Sync,
    ) -> Result<TraceFrame<T>, TraceError> {
        let (view, count, parallel) = self.frame_setup(camera, o, workers)?;
        let lights = Lighting {
            sun: self.sun.with_radius(o.sun_angle_deg.to_radians()),
            sky: o.sky_strength,
        };
        let shot = Shot {
            view,
            lights,
            samples: o.samples,
            seed: o.seed,
            target_error: o.adaptive_error,
        };
        let allocate_output = || -> Result<Vec<T>, TraceError> {
            let mut out = reserved(count)?;
            out.resize(count, T::default());
            #[cfg(test)]
            plane_tests::output_allocated(&out);
            Ok(out)
        };
        let traced = AtomicU64::new(0);
        let band = 4 * shot.view.width;
        let mut mask_bvh_visits = None;
        let out = if let Some(paint) = self.mask_paint().filter(|_| !o.denoise) {
            let mut out = allocate_output()?;
            let budget = masked::WorkBudget::new(MASK_LIMIT);
            schedule(out.chunks_mut(band).enumerate(), parallel, |i, pixels| {
                let mut n = 0;
                let mut filter = MaskTraversal {
                    paint,
                    loan: budget.loan(),
                };
                for (j, value) in (i * band..).zip(pixels) {
                    if budget.stopped() {
                        break;
                    }
                    let Ok(sample) = self.estimate_transport::<false, (), MaskTraversal<'_>>(
                        &shot,
                        shot.samples,
                        shot.seed,
                        j,
                        &mut (),
                        &mut filter,
                    ) else {
                        // A budget error is not a sky hit or a partial pixel.
                        // The closing loan returns credit before we leave the band.
                        break;
                    };
                    *value = encode(sample.mean);
                    n += u64::from(shot.samples);
                }
                traced.fetch_add(n, Ordering::Relaxed);
            });
            if budget.stopped() {
                return Err(TraceError::MaskWork);
            }
            mask_bvh_visits = Some(budget.visits());
            out
        } else if !o.denoise {
            let mut out = allocate_output()?;
            schedule(out.chunks_mut(band).enumerate(), parallel, |i, pixels| {
                let mut n = 0;
                for (j, value) in (i * band..).zip(pixels) {
                    let (s, work) = self.sample_pixel::<false>(&shot, j);
                    *value = encode(s.mean);
                    n += u64::from(work);
                }
                traced.fetch_add(n, Ordering::Relaxed);
            });
            out
        } else {
            // Two Sample planes and one Guide plane: 52 bytes per pixel, without output.
            let mut first = reserved(count)?;
            let mut second = reserved(count)?;
            let mut guides = reserved(count)?;
            first.resize(count, Sample::default());
            second.resize(count, Sample::default());
            guides.resize(count, Guide::default());
            #[cfg(test)]
            plane_tests::denoise_phase::<T>(
                plane_tests::Phase::Scratch,
                None,
                &[&first, &second],
                Some(&guides),
            );
            let shape = [o.width as usize, o.height as usize];
            if self.paint.is_some() {
                let mask = self
                    .mask_paint()
                    .map(|paint| (paint, masked::WorkBudget::new(MASK_LIMIT)));
                schedule(
                    first
                        .chunks_mut(band)
                        .zip(guides.chunks_mut(band))
                        .enumerate(),
                    parallel,
                    |i, (colors, features)| {
                        let n = if let Some((paint, budget)) = &mask {
                            self.mapped_band(
                                &shot,
                                i * band,
                                colors,
                                features,
                                &mut MaskTraversal {
                                    paint,
                                    loan: budget.loan(),
                                },
                            )
                        } else {
                            self.mapped_band(&shot, i * band, colors, features, &mut Solid)
                        };
                        traced.fetch_add(n, Ordering::Relaxed);
                    },
                );
                if let Some((_, budget)) = mask {
                    if budget.stopped() {
                        return Err(TraceError::MaskWork);
                    }
                    mask_bvh_visits = Some(budget.visits());
                }
            } else {
                schedule(
                    first
                        .chunks_mut(band)
                        .zip(guides.chunks_mut(band))
                        .enumerate(),
                    parallel,
                    |i, (colors, features)| {
                        let mut n = 0;
                        for (j, (value, guide)) in (i * band..).zip(colors.iter_mut().zip(features))
                        {
                            let (sample, work) = self.sample_pixel::<true>(&shot, j);
                            *value = sample;
                            n += u64::from(work);
                            *guide = self.guide(&shot.view, j);
                        }
                        traced.fetch_add(n, Ordering::Relaxed);
                    },
                );
            }
            denoise::resolve_system(
                &mut first,
                &mut second,
                &guides,
                shape,
                parallel,
                self.paint.is_some(),
            );
            // Only the final samples feed the encoder. Release the other two
            // planes before allocating output so the two peaks do not overlap.
            drop(second);
            drop(guides);
            let mut out = allocate_output()?;
            #[cfg(test)]
            plane_tests::denoise_phase(plane_tests::Phase::Resolve, Some(&out), &[&first], None);
            schedule(out.chunks_mut(band).enumerate(), parallel, |i, pixels| {
                for (pixel, sample) in pixels.iter_mut().zip(&first[i * band..]) {
                    *pixel = encode(sample.mean);
                }
            });
            out
        };
        Ok(TraceFrame {
            pixels: out,
            traced_samples: traced.into_inner(),
            mask_bvh_visits,
        })
    }

    fn frame_setup(
        &self,
        camera: &Camera,
        o: &TraceOptions,
        workers: usize,
    ) -> Result<(View, usize, usize), TraceError> {
        if self.authored_normals.is_some() {
            authored_normals::check_settings(o)?;
        }
        if self.paint.as_ref().is_some_and(Paints::has_masks) {
            masked::check_settings(o)?;
        }
        if o.denoise && self.paint.is_some() {
            o.check_mapped_denoise()?;
        }
        let area = u64::from(o.width) * u64::from(o.height);
        if !(1..=MAX_SIDE).contains(&o.width)
            || !(1..=MAX_SIDE).contains(&o.height)
            || area > MAX_PIXELS
        {
            return Err(TraceError::Dimensions);
        }
        if !(1..=MAX_SAMPLES).contains(&o.samples)
            || area * u64::from(o.samples) > MAX_PIXEL_SAMPLES
        {
            return Err(TraceError::Samples);
        }
        if !(-12.0..=12.0).contains(&o.exposure_ev)
            || !(0.1..=20.0).contains(&o.sun_angle_deg)
            || !(0.0..=8.0).contains(&o.sky_strength)
            || !(0.0..=10.0).contains(&o.lens_radius)
            || o.focus_distance
                .is_some_and(|d| !(0.02..=65_536.0).contains(&d))
            || o.adaptive_error
                .is_some_and(|d| !(0.005..=0.25).contains(&d) || o.samples < 16)
        {
            return Err(TraceError::Settings);
        }
        if let Some(water) = &self.water {
            if camera.eye.y <= water.highest_y || o.lens_radius != 0.0 {
                return Err(TraceError::WaterCamera);
            }
            if o.denoise {
                return Err(TraceError::Settings);
            }
        }
        let view = View::configured(camera, self.anchor, o)?;
        let work = (area * u64::from(o.samples)).div_ceil(16_384) as usize;
        Ok((view, area as usize, workers.min(work).clamp(1, WORKERS)))
    }

    fn guide(&self, view: &View, index: usize) -> Guide {
        let x = (index % view.width) as f32 + 0.5;
        let y = (index / view.width) as f32 + 0.5;
        let ray = view.ray(x, y);
        self.accel.nearest(&ray).map_or(
            Guide {
                material: denoise::SKY,
                ..Guide::default()
            },
            |hit| {
                let triangle = self.accel.triangle(hit.triangle);
                let (_, n) = self.normals_at(triangle, &hit, -ray.d);
                let glossy = self.materials[triangle.material as usize].alpha < 0.10;
                Guide {
                    normal: Vec3::from(n),
                    depth: hit.t,
                    material: triangle.material | if glossy { denoise::GLOSSY } else { 0 },
                }
            },
        )
    }

    fn mask_paint(&self) -> Option<&Paints> {
        self.paint.as_ref().filter(|paint| paint.has_masks())
    }

    fn mapped_band<F: CandidateFilter>(
        &self,
        shot: &Shot,
        start: usize,
        colors: &mut [Sample],
        guides: &mut [Guide],
        filter: &mut F,
    ) -> u64 {
        let mut traced = 0;
        for (index, (color, guide)) in (start..).zip(colors.iter_mut().zip(guides)) {
            let mut observed = Coverage::default();
            let Ok(sample) = self.estimate_transport::<true, Coverage, F>(
                shot,
                shot.samples,
                shot.seed,
                index,
                &mut observed,
                filter,
            ) else {
                break;
            };
            let Ok(certified) = self.system_guide(&shot.view, index, observed, filter) else {
                break;
            };
            *color = sample;
            *guide = certified;
            traced += u64::from(shot.samples);
        }
        traced
    }

    fn system_guide<F: CandidateFilter>(
        &self,
        view: &View,
        index: usize,
        seen: Coverage,
        filter: &mut F,
    ) -> Result<Guide, F::Error> {
        let Some(paint) = &self.paint else {
            return Ok(self.guide(view, index));
        };
        let Some(want) = seen.approved() else {
            return Ok(Guide::default());
        };
        let x = (index % view.width) as f32;
        let y = (index / view.width) as f32;
        let mut checked = |x, y| {
            let ray = view.ray(x, y);
            let Some(hit) = self.hit(&ray, filter)? else {
                return Ok(None);
            };
            let tri = self.accel.triangle(hit.triangle);
            // Reject a grazing plane or ambiguous absolute pair even if the
            // wrapped texel ordinal alone strings together the same colors.
            if tri.geometry_normal().dot(ray.d).abs() < 0.005 {
                return Ok(None);
            }
            let got = paint
                .cell_at(tri, &hit)
                .map(|cell| Primary::new(hit.triangle, tri.material, cell))
                .or_else(|| self.plain_companion(paint, tri, &hit));
            Ok((got == Some(want)).then_some((ray, hit)))
        };
        // In a pinhole view a single visible triangle projects its texel
        // edges as lines. Four strict corners must agree before allowing a
        // tap. Only the actual camera samples, above, detect a subpixel
        // foreground triangle wholly inside those corners.
        for (dx, dy) in [(0., 0.), (1., 0.), (0., 1.), (1., 1.)] {
            if checked(x + dx, y + dy)?.is_none() {
                return Ok(Guide::default());
            }
        }
        let Some((ray, hit)) = checked(x + 0.5, y + 0.5)? else {
            return Ok(Guide::default());
        };
        let (_, n) = self.shading_at(self.accel.triangle(hit.triangle), &hit, -ray.d);
        Ok(Guide {
            normal: Vec3::from(n),
            depth: hit.t,
            material: want.label(),
        })
    }

    fn plain_companion(&self, paint: &Paints, tri: &Triangle, hit: &Hit) -> Option<Primary> {
        ((paint.composite_guides() || self.media.is_some())
            && !paint.is_bound(tri)
            && self.materials[tri.material as usize].alpha >= paint_guide::GLOSS_LIMIT)
            .then(|| Primary::plain(hit.triangle, tri.material))
    }

    fn sample_pixel<const VARIANCE: bool>(&self, shot: &Shot, index: usize) -> (Sample, u32) {
        let Some(error) = shot.target_error else {
            return (
                self.estimate::<VARIANCE>(shot, shot.samples, shot.seed, index),
                shot.samples,
            );
        };
        // The pilot and production samples have independent streams. The
        // pilot influences effort, not the estimated brightness, so an
        // unusual pilot cannot selectively bias the displayed color.
        let pilot = (shot.samples / 4).clamp(8, 16);
        let s = self.estimate::<true>(shot, pilot, shot.seed ^ 0xA02B_DBF7_BB3C_0A7D, index);
        let allowed = shot.samples - pilot;
        let scale = error * luma(Vec3A::from(s.mean)).max(0.15);
        let want = (1.4 * s.variance * pilot as f32 / (scale * scale)).ceil() as u32;
        let count = want.clamp(8, allowed);
        let production = self.estimate::<VARIANCE>(shot, count, shot.seed, index);
        (production, pilot + count)
    }

    #[inline]
    fn estimate<const VARIANCE: bool>(
        &self,
        shot: &Shot,
        samples: u32,
        seed: u64,
        index: usize,
    ) -> Sample {
        self.estimate_observed::<VARIANCE, ()>(shot, samples, seed, index, &mut ())
    }

    #[inline]
    fn estimate_observed<const VARIANCE: bool, O: Observe>(
        &self,
        shot: &Shot,
        samples: u32,
        seed: u64,
        index: usize,
        observer: &mut O,
    ) -> Sample {
        self.estimate_transport::<VARIANCE, O, Solid>(
            shot, samples, seed, index, observer, &mut Solid,
        )
        .unwrap_or_else(|never| match never {})
    }

    fn estimate_transport<const VARIANCE: bool, O: Observe, F: CandidateFilter>(
        &self,
        shot: &Shot,
        samples: u32,
        seed: u64,
        index: usize,
        observer: &mut O,
        filter: &mut F,
    ) -> Result<Sample, F::Error> {
        let mut rng = Rng::pixel(seed, index);
        let [rx, ry] = rng.pair();
        let x = (index % shot.view.width) as f32;
        let y = (index / shot.view.width) as f32;
        let mut light = Vec3A::ZERO;
        let mut squares = 0.0;
        // Randomly shifted low-discrepancy subpixel samples; path and
        // lens samples come from a deterministic per-pixel random stream.
        for i in 0..samples {
            let j = i as f32;
            let dx = (rx + 0.754_877_7 * j).fract();
            let dy = (ry + 0.569_840_3 * j).fract();
            let ray = if shot.view.lens_radius > 0.0 {
                shot.view.lens_ray(x + dx, y + dy, rng.pair())
            } else {
                shot.view.ray(x + dx, y + dy)
            };
            let radiance = self.system_path(ray, &mut rng, &shot.lights, observer, filter)?;
            light += radiance;
            if VARIANCE {
                let y = luma(radiance);
                squares += y * y;
            }
        }
        Ok(denoise::estimate_sample(light, squares, samples, VARIANCE))
    }

    fn normals_at(&self, tri: &Triangle, hit: &Hit, wo: Vec3A) -> (Vec3A, Vec3A) {
        let mut geometry = tri.geometry_normal();
        if wo.dot(geometry) < 0.0 {
            geometry = -geometry;
        }
        let [a, b, c] = tri.normals.map(|i| self.normals[i as usize]);
        let mut n = (a * (1.0 - hit.u - hit.v) + b * hit.u + c * hit.v).normalize_or_zero();
        if n.dot(geometry) < 0.0 {
            n = -n;
        }
        if n.dot(wo) < 1e-4 {
            n = geometry;
        }
        (geometry, n)
    }

    #[inline]
    fn shading_at(&self, tri: &Triangle, hit: &Hit, wo: Vec3A) -> (Vec3A, Vec3A) {
        let (geometry, n) = self.normals_at(tri, hit, wo);
        (
            geometry,
            self.authored_normals
                .as_ref()
                .map_or(n, |maps| maps.at_hit(tri, hit, wo, geometry, n)),
        )
    }

    #[inline]
    fn hit<F: CandidateFilter>(&self, ray: &Ray, filter: &mut F) -> Result<Option<Hit>, F::Error> {
        if F::FILTERED {
            self.accel.walk::<false, F>(ray, filter)
        } else {
            Ok(self.accel.nearest(ray))
        }
    }

    #[inline]
    fn visible<F: CandidateFilter>(&self, ray: &Ray, filter: &mut F) -> Result<bool, F::Error> {
        if F::FILTERED {
            self.accel.walk::<true, F>(ray, filter).map(|h| h.is_none())
        } else {
            Ok(!self.accel.blocked(ray))
        }
    }

    /// External illumination of an isotropic single-scatter event. A sun
    /// sample and, when enabled, a uniform sky sample both use the same real
    /// blocker traversal as a surface. An authored closed interior is handled
    /// as one analytic segment, not a random walk or a fake wrap lobe.
    fn medium_light<F: CandidateFilter>(
        &self,
        p: Vec3A,
        lighting: &Lighting,
        rng: &mut Rng,
        fog: Option<Fog>,
        interior: Option<Subsurface>,
        filter: &mut F,
    ) -> Result<Vec3A, F::Error> {
        let mut incident = |wi: Vec3A, radiance: Vec3A| -> Result<Vec3A, F::Error> {
            let (origin, mut attenuation) = if let Some(interior) = interior {
                let Some(distance) = interior.exit_distance(p, wi) else {
                    return Ok(Vec3A::ZERO);
                };
                (
                    offset_surface(p + wi * distance, wi),
                    interior.medium.transmittance(distance),
                )
            } else {
                (p, 1.0)
            };
            if let Some(fog) = fog {
                attenuation *= fog.transmittance(origin, wi, f32::INFINITY);
            }
            if self.visible(&Ray::new(origin, wi), filter)? {
                Ok(radiance * attenuation)
            } else {
                Ok(Vec3A::ZERO)
            }
        };
        let mut result = Vec3A::ZERO;
        let sun = lighting.sun;
        if sun.irradiance.max_element() > 0.0 {
            result += incident(
                sun.sample(rng.pair()),
                sun.irradiance * (0.25 * FRAC_1_PI / sun.mean_cos),
            )?;
        }
        if lighting.sky > 0.0 {
            let [u, v] = rng.pair();
            let y = 1.0 - 2.0 * u;
            let r = (1.0 - y * y).max(0.0).sqrt();
            let (s, c) = (TAU * v).sin_cos();
            let wi = Vec3A::new(r * c, y, r * s);
            result += incident(wi, environment(wi) * lighting.sky)?;
        }
        Ok(result)
    }

    #[cfg(test)]
    fn path(&self, ray: Ray, rng: &mut Rng, lights: &Lighting) -> Vec3A {
        self.system_path(ray, rng, lights, &mut (), &mut Solid)
            .unwrap_or_else(|never| match never {})
    }

    #[inline]
    fn system_path<O: Observe, F: CandidateFilter>(
        &self,
        ray: Ray,
        rng: &mut Rng,
        lights: &Lighting,
        observer: &mut O,
        filter: &mut F,
    ) -> Result<Vec3A, F::Error> {
        if self.paint.is_some() {
            self.path_inner::<false, false, true, O, F>(
                ray,
                rng,
                lights,
                (0, None),
                observer,
                filter,
            )
        } else {
            match &self.water {
                Some(w) => match w.foam.as_deref() {
                    Some(foam) => self.path_inner::<true, true, false, O, F>(
                        ray,
                        rng,
                        lights,
                        (w.material, Some(foam)),
                        observer,
                        filter,
                    ),
                    None => self.path_inner::<true, false, false, O, F>(
                        ray,
                        rng,
                        lights,
                        (w.material, None),
                        observer,
                        filter,
                    ),
                },
                None => self.path_inner::<false, false, false, O, F>(
                    ray,
                    rng,
                    lights,
                    (0, None),
                    observer,
                    filter,
                ),
            }
        }
    }

    fn path_inner<
        const WATER: bool,
        const FOAM: bool,
        const COLOR: bool,
        O: Observe,
        F: CandidateFilter,
    >(
        &self,
        mut ray: Ray,
        rng: &mut Rng,
        lights: &Lighting,
        (water_material, shore): (u32, Option<&ShoreFoam>),
        observer: &mut O,
        filter: &mut F,
    ) -> Result<Vec3A, F::Error> {
        let mut light = Vec3A::ZERO;
        let mut weight = Vec3A::ONE;
        let mut previous_pdf = 0.0;
        let mut last_delta = false;
        let mut in_water = false;
        let mut eta_scale = 1.0;
        let sun = &lights.sun;
        let day = sun.irradiance.max_element() > 0.0;
        let fog = self.media.as_ref().and_then(|m| m.fog);
        for bounce in 0..BOUNCES {
            let hit = self.hit(&ray, filter)?;
            if !in_water {
                if let Some((fog, span)) = fog.and_then(|fog| {
                    fog.segment(ray.o, ray.d, hit.as_ref().map_or(f32::INFINITY, |h| h.t))
                        .map(|span| (fog, span))
                }) {
                    if fog.medium.albedo.max_element() > 0.0 && (day || lights.sky > 0.0) {
                        let event = span.sample(fog.medium.extinction, rng.next());
                        let p = ray.o + ray.d * event.distance;
                        light += weight
                            * fog.medium.albedo
                            * event.mass
                            * self.medium_light(p, lights, rng, Some(fog), None, filter)?;
                        weight *= event.transmittance;
                    } else {
                        weight *= span.transmittance(fog.medium);
                    }
                }
            }
            let Some(hit) = hit else {
                if O::ENABLED && bounce == 0 {
                    observer.primary(None);
                }
                // A path below the open sheet still needs a real exit.
                // No hidden lateral/underwater exterior is modeled.
                if WATER && in_water {
                    break;
                }
                light += weight * environment(ray.d) * lights.sky;
                if day && sun.visible_disk(ray.d) {
                    let mis = if bounce == 0 || (WATER && last_delta) {
                        1.0
                    } else {
                        power_weight(previous_pdf, sun.pdf)
                    };
                    light += weight * sun.radiance * mis;
                }
                break;
            };
            let tri = self.accel.triangle(hit.triangle);
            let water_hit = WATER && tri.material == water_material;
            // Area coverage is a sampling probability, not another throughput
            // multiplier. One continuation; no extra RNG draw off the contour.
            let foam = FOAM
                && water_hit
                && bounce == 0
                && shore.is_some_and(|shore| {
                    // A camera above the highest vertex can still enter the
                    // open footprint laterally and meet a back face first.
                    if ray.d.dot(tri.geometry_normal()) >= 0.0 {
                        return false;
                    }
                    let p = self.anchor + Vec3::from(ray.o + ray.d * hit.t);
                    let c = shore.coverage(p);
                    c > 0.0 && rng.next() < c
                });
            if water_hit && !foam {
                if bounce + 1 == BOUNCES {
                    break;
                }
                let up = tri.geometry_normal();
                let Some(boundary) = water::Interface::new(ray.d, up, in_water) else {
                    break;
                };
                let scatter = boundary.scatter(rng.next());
                let p = ray.o + ray.d * hit.t;
                let eps = 3e-6 + p.abs().dot(up.abs()) * (4.0 * f32::EPSILON);
                if scatter.in_water != in_water {
                    weight *= scatter.weight;
                    // Keep the reversible index change out of roulette only.
                    eta_scale = if scatter.in_water {
                        scatter.weight.recip()
                    } else {
                        1.0
                    };
                    in_water = scatter.in_water;
                }
                last_delta = true;
                ray = Ray::new(boundary.origin(p, eps, scatter), scatter.direction);
                if bounce >= 2 {
                    let survive = (weight.max_element() * eta_scale).clamp(0.05, 0.95);
                    if rng.next() >= survive {
                        break;
                    }
                    weight /= survive;
                }
                continue;
            }
            let mut surface = if foam {
                // A rough, lit surface component. The normal renderer still
                // handles its sky/direct-sun response and real occlusion.
                Surface::from(Material {
                    base_color: Vec3::new(0.74, 0.77, 0.79),
                    roughness: 0.92,
                    metallic: 0.0,
                })
            } else if COLOR {
                // One material feeds diffuse, Fresnel, the BSDF mixture and
                // both PDFs. Tinting radiance after MIS would be incorrect.
                let paint = self.paint.as_ref().expect("painted path");
                if O::ENABLED && bounce == 0 && observer.wants_primary() {
                    let sampled = paint.observed_surface(tri, &hit);
                    observer.primary(
                        sampled
                            .and_then(|(s, cell)| {
                                paint_guide::primary_at(hit.triangle, tri.material, s, cell)
                            })
                            .or_else(|| self.plain_companion(paint, tri, &hit)),
                    );
                    sampled
                        .map(|(surface, _)| surface)
                        .unwrap_or(self.materials[tri.material as usize])
                } else {
                    let sampled = paint.surface(tri, &hit);
                    if O::ENABLED && bounce > 0 && sampled.is_some() {
                        observer.secondary_paint();
                    }
                    sampled.unwrap_or(self.materials[tri.material as usize])
                }
            } else {
                self.materials[tri.material as usize]
            };
            let wo = -ray.d;
            let (geometry, n) = if COLOR {
                self.shading_at(tri, &hit, wo)
            } else {
                self.normals_at(tri, &hit, wo)
            };
            let contact = ray.o + ray.d * hit.t;
            if let Some(sss) = self
                .media
                .as_ref()
                .and_then(|m| m.subsurface_for(tri.material))
            {
                if sss.strength > 0.0 && ray.d.dot(tri.geometry_normal()) < -1e-4 {
                    let entry = offset_surface(contact, -geometry);
                    if let Some(span) = sss
                        .exit_distance(entry, ray.d)
                        .and_then(|chord| Span::new(0.0, chord))
                    {
                        let diffuse = surface.diffuse * sss.strength;
                        surface.diffuse *= 1.0 - sss.strength;
                        if diffuse.max_element() > 0.0
                            && sss.medium.albedo.max_element() > 0.0
                            && (day || lights.sky > 0.0)
                        {
                            let event = span.sample(sss.medium.extinction, rng.next());
                            let p = entry + ray.d * event.distance;
                            light += weight
                                * diffuse
                                * sss.medium.albedo
                                * event.mass
                                * self.medium_light(p, lights, rng, fog, Some(sss), filter)?;
                        }
                    }
                }
            }
            let frame = Frame::new(n, wo, surface);
            let origin = offset_surface(contact, geometry);
            // Existing straight shadow rays cannot bend at the dielectric.
            // Skip direct-sun NEE inside; only actual transport can escape.
            if day && (!WATER || !in_water) {
                let wi = sun.sample(rng.pair());
                let cosine = wi.dot(n);
                if cosine > 0.0
                    && wi.dot(geometry) > 0.0
                    && self.visible(&Ray::new(origin, wi), filter)?
                {
                    let (f, pdf) = frame.eval(wi, cosine);
                    // Supplement the explicit disk draw with the BSDF
                    // draw: a smooth lobe may be much narrower than the sun.
                    let mis = if bounce + 1 == BOUNCES {
                        1.0
                    } else {
                        power_weight(sun.pdf, pdf)
                    };
                    let direct = weight * f * sun.irradiance * (cosine * mis / sun.mean_cos);
                    light += fog.map_or(direct, |fog| {
                        direct * fog.transmittance(origin, wi, f32::INFINITY)
                    });
                }
            }

            if bounce + 1 == BOUNCES {
                break;
            }
            let wi = frame.sample(rng.pair(), rng.next());
            let cosine = wi.dot(n);
            if cosine <= 0.0 || wi.dot(geometry) <= 0.0 {
                break;
            }
            let (f, pdf) = frame.eval(wi, cosine);
            if pdf <= 1e-12 {
                break;
            }
            previous_pdf = pdf;
            if WATER {
                last_delta = false;
            }
            weight *= f * (cosine / pdf);
            let strongest = weight.max_element();
            if strongest <= 0.0 || !weight.is_finite() {
                break;
            }
            if bounce >= 2 {
                let survive = if WATER {
                    strongest * eta_scale
                } else {
                    strongest
                }
                .clamp(0.05, 0.95);
                if rng.next() >= survive {
                    break;
                }
                weight /= survive;
            }
            ray = Ray::new(origin, wi);
        }
        Ok(light)
    }
}

#[inline]
fn offset_surface(p: Vec3A, geometry: Vec3A) -> Vec3A {
    let offset = 3e-6 + p.abs().dot(geometry.abs()) * (4.0 * f32::EPSILON);
    p + geometry * offset
}

// Distinct output slices, deterministic work per pixel, no idle workers.
// OS thread creation failure leaves the caller to finish queued rows.
fn schedule<T: Send>(
    jobs: impl Iterator<Item = (usize, T)> + Send,
    workers: usize,
    draw: impl Fn(usize, T) + Sync,
) {
    if workers <= 1 {
        for (i, job) in jobs {
            draw(i, job);
        }
        return;
    }
    let queue = Mutex::new(jobs);
    let draw = &draw;
    let fill = || loop {
        let next = queue.lock().unwrap_or_else(|e| e.into_inner()).next();
        let Some((i, job)) = next else {
            break;
        };
        draw(i, job);
    };
    std::thread::scope(|scope| {
        for _ in 1..workers {
            if std::thread::Builder::new()
                .stack_size(256 * 1024)
                .spawn_scoped(scope, fill)
                .is_err()
            {
                break;
            }
        }
        fill();
    });
}

pub(crate) fn available_workers() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get().min(WORKERS))
}

struct Shot {
    view: View,
    lights: Lighting,
    samples: u32,
    seed: u64,
    target_error: Option<f32>,
}

struct Lighting {
    sun: Sun,
    sky: f32,
}

struct View {
    origin: Vec3A,
    forward: Vec3A,
    dx: Vec3A,
    dy: Vec3A,
    lens_x: Vec3A,
    lens_y: Vec3A,
    lens_radius: f32,
    focus: f32,
    width: usize,
}

impl View {
    fn configured(c: &Camera, anchor: Vec3, o: &TraceOptions) -> Result<Self, TraceError> {
        if !valid_coord(c.eye) || !valid_coord(c.target) || !(5.0..=150.0).contains(&c.fov_y_deg) {
            return Err(TraceError::Camera);
        }
        let line = Vec3A::from(c.target - c.eye);
        let f = line.try_normalize().ok_or(TraceError::Camera)?;
        let focus = o.focus_distance.unwrap_or_else(|| line.length());
        if o.lens_radius > 0.0 && focus < 0.02 {
            return Err(TraceError::Settings);
        }
        let up = if f.cross(Vec3A::Y).length_squared() < 1e-8 {
            Vec3A::Z
        } else {
            Vec3A::Y
        };
        let right = f.cross(up).normalize();
        let down = f.cross(right);
        let step = 2.0 * (0.5 * c.fov_y_deg.to_radians()).tan() / o.height as f32;
        let dx = right * step;
        let dy = down * step;
        let forward = f - dx * (0.5 * o.width as f32) - dy * (0.5 * o.height as f32);
        Ok(Self {
            origin: Vec3A::from(c.eye - anchor),
            forward,
            dx,
            dy,
            lens_x: right * o.lens_radius,
            lens_y: down * o.lens_radius,
            lens_radius: o.lens_radius,
            focus,
            width: o.width as usize,
        })
    }

    fn ray(&self, x: f32, y: f32) -> Ray {
        Ray::new(
            self.origin,
            (self.forward + self.dx * x + self.dy * y).normalize(),
        )
    }

    fn lens_ray(&self, x: f32, y: f32, [u, v]: [f32; 2]) -> Ray {
        let r = u.sqrt();
        let (s, c) = (TAU * v).sin_cos();
        let offset = self.lens_x * (r * c) + self.lens_y * (r * s);
        let h = (self.forward + self.dx * x + self.dy * y) * self.focus;
        Ray::new(self.origin + offset, (h - offset).normalize())
    }
}

#[derive(Clone, Copy)]
struct Sun {
    direction: Vec3A,
    tangent: Vec3A,
    bitangent: Vec3A,
    irradiance: Vec3A,
    radiance: Vec3A,
    cap: f32,
    pdf: f32,
    mean_cos: f32,
}

impl Sun {
    fn new(l: Light) -> Result<Self, TraceError> {
        if !valid_color(l.color)
            || !valid_coord(l.direction)
            || !(0.0..=256.0).contains(&l.intensity)
        {
            return Err(TraceError::Light);
        }
        let direction = Vec3A::from(l.direction)
            .try_normalize()
            .ok_or(TraceError::Light)?;
        let (tangent, bitangent) = basis(direction);
        Ok(Self {
            direction,
            tangent,
            bitangent,
            irradiance: Vec3A::from(l.color) * l.intensity,
            radiance: Vec3A::ZERO,
            cap: 0.0,
            pdf: 0.0,
            mean_cos: 1.0,
        }
        .with_radius(SUN_RADIUS_RAD))
    }

    fn with_radius(mut self, angle: f32) -> Self {
        let half = (angle * 0.5).sin();
        self.cap = 2.0 * half * half; // 1-cos(angle), stable for a small sun
        self.pdf = (TAU * self.cap).recip();
        self.mean_cos = 1.0 - self.cap * 0.5;
        // Hold normal irradiance constant when changing apparent disk size.
        self.radiance = self.irradiance * (self.pdf / self.mean_cos);
        self
    }

    fn sample(&self, [u, v]: [f32; 2]) -> Vec3A {
        let shift = u * self.cap;
        let z = 1.0 - shift;
        let r = (shift * (2.0 - shift)).sqrt();
        let (s, c) = (TAU * v).sin_cos();
        self.direction * z + self.tangent * (r * c) + self.bitangent * (r * s)
    }

    fn visible_disk(&self, d: Vec3A) -> bool {
        self.direction.dot(d) >= 1.0 - self.cap
    }
}

#[inline]
fn power_weight(a: f32, b: f32) -> f32 {
    (a * a) / (a * a + b * b)
}

fn environment(d: Vec3A) -> Vec3A {
    let tint = if d.y >= 0.0 {
        Vec3A::new(0.12, 0.32, 0.64)
    } else {
        Vec3A::new(0.075, 0.074, 0.069)
    };
    Vec3A::new(0.57, 0.69, 0.83).lerp(tint, d.y.abs().min(1.0).sqrt())
}

// Branchless orthonormal basis, robust around both poles.
fn basis(n: Vec3A) -> (Vec3A, Vec3A) {
    let s = 1.0f32.copysign(n.z);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    (
        Vec3A::new(1.0 + s * n.x * n.x * a, s * b, -s * n.x),
        Vec3A::new(b, s + n.y * n.y * a, -n.y),
    )
}

fn fifth(x: f32) -> f32 {
    let x2 = x * x;
    x2 * x2 * x
}
fn luma(c: Vec3A) -> f32 {
    c.dot(Vec3A::new(0.2126, 0.7152, 0.0722))
}

#[derive(Clone, Copy)]
struct Surface {
    diffuse: Vec3A,
    f0: Vec3A,
    alpha: f32,
    alpha2: f32,
}

impl From<Material> for Surface {
    fn from(m: Material) -> Self {
        let base = Vec3A::from(m.base_color);
        let r = m.roughness.max(MIN_ROUGHNESS);
        let alpha = r * r;
        Self {
            diffuse: base * (1.0 - m.metallic),
            f0: Vec3A::splat(0.04).lerp(base, m.metallic),
            alpha,
            alpha2: alpha * alpha,
        }
    }
}

struct Frame {
    n: Vec3A,
    wo: Vec3A,
    tangent: Vec3A,
    bitangent: Vec3A,
    nv: f32,
    gv: f32,
    p_spec: f32,
    s: Surface,
}

impl Frame {
    fn new(n: Vec3A, wo: Vec3A, s: Surface) -> Self {
        let (tangent, bitangent) = basis(n);
        let nv = n.dot(wo).clamp(1e-5, 1.0);
        let gv = ((1.0 - s.alpha2) * nv * nv + s.alpha2).sqrt();
        let spec = luma(s.f0 + (Vec3A::ONE - s.f0) * fifth(1.0 - nv));
        let diffuse = luma(s.diffuse) * (1.0 - spec);
        let p_spec = if diffuse == 0.0 {
            1.0
        } else {
            (spec / (spec + diffuse)).clamp(0.05, 0.95)
        };
        Self {
            n,
            wo,
            tangent,
            bitangent,
            nv,
            gv,
            p_spec,
            s,
        }
    }

    #[inline]
    fn eval(&self, wi: Vec3A, nl: f32) -> (Vec3A, f32) {
        let h = (self.wo + wi).normalize_or_zero();
        let nh = self.n.dot(h).clamp(0.0, 1.0);
        let vh = self.wo.dot(h).clamp(0.0, 1.0);
        let f = self.s.f0 + (Vec3A::ONE - self.s.f0) * fifth(1.0 - vh);
        let nh2 = nh * nh;
        // Stable at grazing and at nh=1 with very small alpha.
        let denom = nh2 * self.s.alpha2 + (1.0 - nh2);
        let d = self.s.alpha2 * FRAC_1_PI / (denom * denom);
        let gl = ((1.0 - self.s.alpha2) * nl * nl + self.s.alpha2).sqrt();
        let vis = 0.5 / (nl * self.gv + self.nv * gl);
        let bsdf = (Vec3A::ONE - f) * self.s.diffuse * FRAC_1_PI + f * (d * vis);
        let pdf_spec = d / (2.0 * (self.nv + self.gv));
        let pdf = self.p_spec * pdf_spec + (1.0 - self.p_spec) * nl * FRAC_1_PI;
        (bsdf, pdf)
    }

    #[inline]
    fn sample(&self, [u, v]: [f32; 2], choice: f32) -> Vec3A {
        let (sin, cos) = (TAU * v).sin_cos();
        let r = u.sqrt();
        let x = r * cos;
        let y = r * sin;
        if choice >= self.p_spec {
            return self.to_world(Vec3A::new(x, y, (1.0 - u).sqrt()));
        }
        // GGX visible-normal sampling, then reflect around the microfacet.
        // Matching VNDF density is used in eval(), including the mixture.
        let alpha = self.s.alpha;
        let hv = Vec3A::new(
            self.wo.dot(self.tangent) * alpha,
            self.wo.dot(self.bitangent) * alpha,
            self.nv,
        )
        .normalize();
        let slope = Vec3A::new(-hv.y, hv.x, 0.0);
        let t = slope.try_normalize().unwrap_or(Vec3A::X);
        let b = hv.cross(t);
        let mix = 0.5 * (1.0 + hv.z);
        let y = (1.0 - mix) * (1.0 - x * x).max(0.0).sqrt() + mix * y;
        let z = (1.0 - x * x - y * y).max(0.0).sqrt();
        let nh = t * x + b * y + hv * z;
        let local = Vec3A::new(nh.x * alpha, nh.y * alpha, nh.z.max(0.0)).normalize_or_zero();
        let h = self.to_world(local);
        2.0 * self.wo.dot(h) * h - self.wo
    }

    fn to_world(&self, p: Vec3A) -> Vec3A {
        self.tangent * p.x + self.bitangent * p.y + self.n * p.z
    }
}

struct Rng(u64);

impl Rng {
    fn pixel(seed: u64, pixel: usize) -> Self {
        // SplitMix seeds independent of worker partitions.
        let mut x = seed.wrapping_add((pixel as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        Self(x ^ (x >> 31))
    }
    #[inline]
    fn next(&mut self) -> f32 {
        let x = self.0;
        self.0 = x
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = (((x >> 18) ^ x) >> 27) as u32;
        let n = bits.rotate_right((x >> 59) as u32);
        ((n >> 8) as f32) * (1.0 / 16_777_216.0)
    }
    #[inline]
    fn pair(&mut self) -> [f32; 2] {
        [self.next(), self.next()]
    }
}

fn pack(c: Vec3A) -> u32 {
    let convert = |x: f32| {
        let x = x.clamp(0.0, 16.0);
        let y = (x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0);
        let srgb = if y <= 0.003_130_8 {
            y * 12.92
        } else {
            1.055 * y.powf(1.0 / 2.4) - 0.055
        };
        (srgb * 255.0 + 0.5) as u32
    };
    convert(c.x) << 16 | convert(c.y) << 8 | convert(c.z)
}

/// An ordinary editable v1 project: open-roof gallery, two colored side walls,
/// an opaque gold sphere, glazed ceramic and pale plaster. No hidden lights.
pub fn studio_scene() -> Scene {
    let mut objects = Vec::new();
    let neutral = [0.69, 0.64, 0.55];
    let back = [0.72, 0.70, 0.65];
    let copper = [0.96, 0.50, 0.19];
    let clay = [0.54, 0.083, 0.039];
    let teal = [0.038, 0.27, 0.25];

    let shape =
        |id: &str, p: [f32; 3], geometry: Geometry, c: [f32; 3], roughness, metallic| Object {
            double_sided: false,
            normal_texture: None,
            metallic_roughness_texture: None,
            base_color_texture: None,
            id: id.into(),
            position: Vec3::from_array(p),
            geometry,
            material: Material {
                base_color: Vec3::from_array(c),
                roughness,
                metallic,
            },
        };
    let mut slab = |id, p, size, c, r, m| {
        objects.push(shape(
            id,
            p,
            Geometry::Box {
                size: Vec3::from_array(size),
            },
            c,
            r,
            m,
        ))
    };
    slab(
        "limestone-floor",
        [0., -0.09, 0.8],
        [7.0, 0.18, 8.0],
        neutral,
        0.78,
        0.,
    );
    slab(
        "plaster-back",
        [0., 2.20, -3.0],
        [6.2, 4.4, 0.12],
        back,
        0.92,
        0.,
    );
    slab(
        "red-plaster-wall",
        [-3.15, 2.20, 0.],
        [0.12, 4.4, 6.16],
        clay,
        0.90,
        0.,
    );
    slab(
        "teal-plaster-wall",
        [3.15, 2.20, 0.],
        [0.12, 4.4, 6.16],
        teal,
        0.90,
        0.,
    );
    slab(
        "roof-front",
        [0., 4.46, 2.64],
        [6.42, 0.12, 0.94],
        back,
        0.82,
        0.,
    );
    slab(
        "roof-rear",
        [0., 4.46, -2.48],
        [6.42, 0.12, 1.20],
        back,
        0.82,
        0.,
    );
    slab(
        "roof-lintel",
        [-0.88, 4.46, 0.18],
        [0.19, 0.12, 4.13],
        back,
        0.82,
        0.,
    );
    slab(
        "ochre-platform",
        [-0.91, 0.16, -0.10],
        [2.42, 0.32, 1.96],
        [0.49, 0.34, 0.20],
        0.80,
        0.,
    );
    slab(
        "ochre-platform-cap",
        [-0.91, 0.355, -0.10],
        [2.32, 0.07, 1.86],
        back,
        0.71,
        0.,
    );
    slab(
        "blue-platform",
        [1.33, 0.10, -0.18],
        [1.74, 0.20, 1.72],
        [0.095, 0.18, 0.19],
        0.65,
        0.,
    );
    slab(
        "back-wall-reveal",
        [-0.14, 0.14, -2.91],
        [5.96, 0.28, 0.10],
        [0.51, 0.48, 0.43],
        0.78,
        0.,
    );
    slab(
        "bronze-left-inlay",
        [-2.1, 2.65, -2.91],
        [0.047, 2.25, 0.046],
        copper,
        0.44,
        1.,
    );
    slab(
        "bronze-right-inlay",
        [-1.95, 2.65, -2.91],
        [0.047, 2.25, 0.046],
        copper,
        0.44,
        1.,
    );
    objects.extend([
        shape(
            "satin-gold",
            [-0.91, 1.273, -0.08],
            Geometry::Sphere {
                radius: 0.885,
                segments: 104,
            },
            copper,
            0.26,
            1.0,
        ),
        shape(
            "ocean-ceramic",
            [1.33, 0.915, -0.18],
            Geometry::Sphere {
                radius: 0.715,
                segments: 96,
            },
            [0.028, 0.093, 0.24],
            0.225,
            0.0,
        ),
        shape(
            "chalk",
            [0.45, 0.287, 1.37],
            Geometry::Sphere {
                radius: 0.287,
                segments: 64,
            },
            [0.77, 0.66, 0.50],
            0.59,
            0.0,
        ),
    ]);
    Scene {
        images: Vec::new(),
        stock_athletic_top: None,
        trace_media: None,
        point_lights: Vec::new(),
        glass: Vec::new(),
        instances: Vec::new(),
        version: 1,
        camera: Camera {
            eye: Vec3::new(0.1, 2.19, 7.68),
            target: Vec3::new(0., 1.50, -0.32),
            fov_y_deg: 35.0,
        },
        light: Light {
            direction: Vec3::new(-0.45, 0.76, 0.36),
            color: Vec3::new(1.0, 0.89, 0.73),
            intensity: 3.4,
        },
        objects,
    }
}

type ImageWriteResult<T> = Result<T, Box<dyn std::error::Error>>;

#[path = "trace_exr.rs"]
mod exr;
pub(crate) use exr::exr_writer;
pub use exr::write_exr;
#[path = "trace_hdr.rs"]
mod hdr;
pub(crate) use hdr::hdr_writer;
pub use hdr::write_hdr;

#[cfg(test)]
#[path = "trace_paint_tests.rs"]
mod paint_tests;

#[cfg(test)]
#[path = "trace_composition_tests.rs"]
mod composition_tests;

#[cfg(test)]
#[path = "trace_plane_tests.rs"]
mod plane_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{Mesh, Vertex};

    #[test]
    fn actual_delta_path_keeps_visible_sun_energy_not_a_continuous_pdf() {
        let mut world = fixture(vec![horizontal(0.0, 8.0, Vec3::ZERO)]);
        world.light.direction = Vec3::new(1.0, 1.0, 0.0);
        let t = Tracer::new_with_water_optics(&world, 0).unwrap();
        let d = Vec3A::new(1.0, -1.0, 0.0).normalize();
        let ray = Ray::new(Vec3A::from(Vec3::new(-1.0, 1.0, 0.0) - t.anchor), d);
        let lights = Lighting {
            sun: t.sun,
            sky: 0.0,
        };
        let mut sum = 0.0;
        let n = 16_384;
        for seed in 0..n {
            let mut rng = Rng::pixel(4739, seed);
            sum += t.path(ray, &mut rng, &lights).x / lights.sun.radiance.x;
        }
        // F45=0.027898365, sampled at one fixed incident ray. The transmitted
        // ray hits no geometry, and the reflected ray hits the exact disk.
        let avg = sum / n as f32;
        assert!((0.024..=0.032).contains(&avg), "{avg}");
    }

    #[test]
    fn real_submerged_receiver_can_return_to_the_top_and_exit_to_the_sky() {
        let mut empty = fixture(vec![horizontal(0., 8., Vec3::splat(0.1))]);
        empty.light.intensity = 0.0;
        let mut bed = empty.clone();
        bed.meshes.push(horizontal(-0.8, 7.0, Vec3::splat(0.8)));
        let empty = Tracer::new_with_water_optics(&empty, 0).unwrap();
        let bed = Tracer::new_with_water_optics(&bed, 0).unwrap();
        let dir = Vec3A::new(1.0, -1.0, 0.0).normalize();
        let ray = Ray::new(Vec3A::from(Vec3::new(-1.0, 1.0, 0.0) - empty.anchor), dir);
        let lights = Lighting {
            sun: empty.sun,
            sky: 1.0,
        };
        let mut difference = Vec3A::ZERO;
        let n = 8192;
        for seed in 0..n {
            let mut a = Rng::pixel(58792, seed);
            let mut b = Rng::pixel(58792, seed);
            difference += bed.path(ray, &mut a, &lights) - empty.path(ray, &mut b, &lights);
        }
        let mean = difference / n as f32;
        assert!(mean.min_element() > 0.08, "{mean:?}");
    }

    fn horizontal(y: f32, radius: f32, color: Vec3) -> Mesh {
        Mesh {
            double_sided: false,
            vertex_rgb: None,
            normal_paint: None,
            metallic_roughness: None,
            paint: None,
            uv: Vec::new(),
            vertices: [[-1., -1.], [-1., 1.], [1., 1.], [1., -1.]]
                .into_iter()
                .map(|[x, z]| Vertex {
                    position: Vec3::new(x * radius, y, z * radius),
                    normal: Vec3::Y,
                })
                .collect(),
            indices: vec![0, 1, 2, 0, 2, 3],
            material: Material {
                base_color: color,
                roughness: 0.93,
                metallic: 0.0,
            },
        }
    }

    fn fixture(meshes: Vec<Mesh>) -> Generated {
        Generated {
            meshes,
            camera: Camera {
                eye: Vec3::new(0., 0.7, 1.5),
                target: Vec3::ZERO,
                fov_y_deg: 40.0,
            },
            light: Light {
                direction: Vec3::new(0.4, 1.0, 0.6),
                color: Vec3::ONE,
                intensity: 2.8,
            },
        }
    }

    #[test]
    fn validates_work_budget_before_rendering_and_malformed_geometry_before_allocating() {
        let mut s = fixture(vec![horizontal(0., 1., Vec3::ONE)]);
        let t = Tracer::new(&s).unwrap();
        for (w, h, n) in [
            (0, 1, 1),
            (4096, 4096, 1),
            (1, 1, 0),
            (1, 1, 513),
            (4096, 2160, 512),
        ] {
            assert!(t.render(&s.camera, w, h, n, 0).is_err());
        }
        let mut camera = s.camera;
        camera.eye = camera.target;
        assert!(t.render(&camera, 4, 4, 1, 0).is_err());
        s.meshes[0].indices[0] = 99999;
        assert!(matches!(Tracer::new(&s), Err(TraceError::Geometry)));
    }

    #[test]
    fn same_seed_is_independent_of_worker_count() {
        let s = fixture(vec![horizontal(0., 0.75, Vec3::new(0.64, 0.11, 0.02))]);
        let t = Tracer::new(&s).unwrap();
        let o = TraceOptions {
            width: 65,
            height: 65,
            samples: 17,
            seed: 29,
            ..TraceOptions::default()
        };
        let a = t
            .render_frame(&s.camera, &o, 1, |p| pack(Vec3A::from(p)))
            .unwrap()
            .pixels;
        let b = t
            .render_frame(&s.camera, &o, 4, |p| pack(Vec3A::from(p)))
            .unwrap()
            .pixels;
        assert!(a == b);
        assert!(a != t.render(&s.camera, 65, 65, 17, 30).unwrap());
        let p = a[65 * 65 / 2];
        assert!((p >> 16) > (p & 255) + 70, "floor pixel {p:06x}");
    }

    #[test]
    fn small_geometry_remains_stable_after_a_large_world_translation() {
        let mut s = fixture(vec![horizontal(0., 0.125, Vec3::splat(0.52))]);
        s.camera.eye = Vec3::new(0.0, 0.125, 0.25);
        let t = Tracer::new(&s).unwrap();
        let a = t.render(&s.camera, 37, 29, 9, 17).unwrap();
        let shift = Vec3::splat(4096.0);
        for m in &mut s.meshes {
            for v in &mut m.vertices {
                v.position += shift;
            }
        }
        s.camera.eye += shift;
        s.camera.target += shift;
        let moved = Tracer::new(&s)
            .unwrap()
            .render(&s.camera, 37, 29, 9, 17)
            .unwrap();
        assert!(a == moved);
        assert!(a.iter().any(|p| p != &a[0]));
    }

    #[test]
    fn light_off_camera_transfers_saturated_color_to_an_unpainted_surface() {
        let mut s = fixture(vec![
            horizontal(0., 2.0, Vec3::splat(0.72)),
            horizontal(0.7, 1.0, Vec3::new(0.82, 0.0, 0.0)),
        ]);
        s.light.intensity = 0.0;
        s.camera.eye = Vec3::new(0., 0.25, 0.6);
        s.camera.fov_y_deg = 15.0;
        let a = Tracer::new(&s)
            .unwrap()
            .render(&s.camera, 15, 15, 256, 822)
            .unwrap();
        s.meshes[1].material.base_color = Vec3::new(0.0, 0.82, 0.0);
        let b = Tracer::new(&s)
            .unwrap()
            .render(&s.camera, 15, 15, 256, 822)
            .unwrap();
        let (ar, ag, br, bg) = a[97..=122].iter().zip(&b[97..=122]).fold(
            (0, 0, 0, 0),
            |(ar, ag, br, bg), (&p, &q)| {
                (
                    ar + (p >> 16),
                    ag + ((p >> 8) & 255),
                    br + (q >> 16),
                    bg + ((q >> 8) & 255),
                )
            },
        );
        assert!(
            ar > br + 26 * 12 && bg > ag + 26 * 12,
            "{ar} {ag} vs {br} {bg}"
        );
    }

    #[test]
    fn studio_is_a_valid_exportable_scene() {
        let s = studio_scene();
        let world = s.generate().unwrap();
        assert!(world.meshes.len() >= 8);
        assert!(Tracer::new(&world).unwrap().memory_bytes() > 1024);
        assert!(s.objects.iter().any(|o| o.material.metallic > 0.9));
    }

    #[test]
    fn sampled_white_furnace_does_not_create_energy() {
        for (base, metallic, roughness, nv, lo, hi) in [
            (0.76, 0.0, 0.95, 1.0, 0.70, 0.79),
            (1.0, 1.0, 0.13, 0.29, 0.94, 1.01),
            (1.0, 1.0, 0.95, 0.7, 0.35, 0.65),
        ] {
            let s = Surface::from(Material {
                base_color: Vec3::splat(base),
                roughness,
                metallic,
            });
            let wo = Vec3A::new((1.0f32 - nv * nv).sqrt(), 0.0, nv);
            let frame = Frame::new(Vec3A::Z, wo, s);
            let mut rng = Rng::pixel(22, 22);
            let mut reflected = 0.0;
            for _ in 0..16384 {
                let wi = frame.sample(rng.pair(), rng.next());
                if wi.z > 0.0 {
                    let (f, pdf) = frame.eval(wi, wi.z);
                    reflected += f.x * wi.z / pdf;
                }
            }
            let avg = reflected / 16384.0;
            assert!(
                (lo..=hi).contains(&avg),
                "{base} {metallic} {roughness} {avg}"
            );
        }
    }

    #[test]
    fn denoised_image_is_repeatable_and_reduces_monte_carlo_variation() {
        let s = studio_scene().generate().unwrap();
        let t = Tracer::new(&s).unwrap();
        let [w, h] = [67, 43];
        let a = t.render(&s.camera, w, h, 12, 291).unwrap();
        let b = t.render(&s.camera, w, h, 12, 618).unwrap();
        let d = t.render_denoised(&s.camera, w, h, 12, 291).unwrap();
        let e = t.render_denoised(&s.camera, w, h, 12, 618).unwrap();
        assert!(d == t.render_denoised(&s.camera, w, h, 12, 291).unwrap());
        let difference = |a: &[u32], b: &[u32]| {
            a.iter()
                .zip(b)
                .map(|(&a, &b)| {
                    (a >> 16).abs_diff(b >> 16)
                        + ((a >> 8) & 255).abs_diff((b >> 8) & 255)
                        + (a & 255).abs_diff(b & 255)
                })
                .sum::<u32>()
        };
        assert!(difference(&d, &e) * 3 < difference(&a, &b) * 2);
        assert!(d != a);
    }

    #[test]
    fn thin_lens_focus_plane_is_sharp_for_all_lens_origins() {
        let eye = Vec3::ZERO;
        let target = -Vec3::Z * 4.0;
        let c = Camera {
            eye,
            target,
            fov_y_deg: 40.0,
        };
        let o = TraceOptions {
            width: 100,
            height: 80,
            lens_radius: 0.3,
            focus_distance: Some(4.0),
            ..TraceOptions::default()
        };
        let view = View::configured(&c, Vec3::ZERO, &o).unwrap();
        let a = view.lens_ray(66.5, 38.5, [0.0, 0.0]);
        let b = view.lens_ray(66.5, 38.5, [0.96, 0.29]);
        assert!((a.o - b.o).length() > 0.2);
        let p = |r: Ray, z: f32| r.o + r.d * ((z - r.o.z) / r.d.z);
        assert!((p(a, -4.0) - p(b, -4.0)).length() < 2e-6);
        assert!((p(a, -1.0) - p(b, -1.0)).length() > 0.1);
    }

    #[test]
    fn adaptive_sampling_accounts_for_work_and_is_repeatable() {
        let s = fixture(Vec::new());
        let t = Tracer::new(&s).unwrap();
        let o = TraceOptions {
            width: 47,
            height: 31,
            samples: 64,
            seed: 382,
            adaptive_error: Some(0.07),
            ..TraceOptions::default()
        };
        let a = t.render_with(&s.camera, o).unwrap();
        let b = t.render_with(&s.camera, o).unwrap();
        assert_eq!(a.traced_samples, b.traced_samples);
        assert_eq!(a.pixels, b.pixels);
        assert!(
            (47 * 31 * 16..47 * 31 * 48).contains(&a.traced_samples),
            "{}",
            a.traced_samples
        );
        let unsupported = TraceOptions { samples: 5, ..o };
        assert!(t.render_with(&s.camera, unsupported).is_err());
        let invalid = TraceOptions {
            exposure_ev: f32::NAN,
            ..o
        };
        assert!(t.render_hdr(&s.camera, invalid).is_err());
    }

    #[test]
    fn sdr_exposure_is_effective_but_linear_hdr_keeps_energy() {
        let s = fixture(vec![horizontal(0., 2., Vec3::ONE)]);
        let t = Tracer::new(&s).unwrap();
        let o = TraceOptions {
            width: 25,
            height: 17,
            samples: 24,
            seed: 24,
            ..TraceOptions::default()
        };
        let bright = TraceOptions {
            exposure_ev: 2.0,
            ..o
        };
        let hdr = t.render_hdr(&s.camera, o).unwrap();
        assert!(hdr.pixels.iter().any(|p| p.max_element() > 1.0));
        assert_eq!(hdr.pixels, t.render_hdr(&s.camera, bright).unwrap().pixels);
        let before = t.render_with(&s.camera, o).unwrap().pixels;
        let after = t.render_with(&s.camera, bright).unwrap().pixels;
        assert!(before.iter().zip(&after).filter(|(a, b)| a < b).count() > 200);
    }

    #[test]
    fn wide_sun_mis_stabilizes_polished_metal_without_losing_mean_energy() {
        let mut s = fixture(vec![horizontal(0.0, 10.0, Vec3::splat(0.72))]);
        s.meshes[0].material.metallic = 1.0;
        s.meshes[0].material.roughness = 0.15;
        s.light.direction = Vec3::Y;
        s.light.intensity = 3.0;
        let t = Tracer::new(&s).unwrap();
        let sun = t.sun.with_radius(18f32.to_radians());
        let light = Lighting { sun, sky: 0.0 };
        let ray = Ray::new(Vec3A::from(Vec3::Y - t.anchor), -Vec3A::Y);
        let frame = Frame::new(Vec3A::Y, Vec3A::Y, t.materials[0]);
        // Numerical integration over the whole visible disk at normal
        // incidence; azimuth cancels. This is independent of MIS.
        let expected = (0..8192)
            .map(|i| {
                let y = 1.0 - sun.cap * ((i as f32 + 0.5) / 8192.0);
                let wi = Vec3A::new((1.0 - y * y).sqrt(), y, 0.0);
                f64::from(frame.eval(wi, y).0.x * y * sun.irradiance.x / sun.mean_cos)
            })
            .sum::<f64>()
            / 8192.0;
        let mut mis_sum = 0.0f64;
        let mut mse_mis = 0.0f64;
        let mut mse_uniform = 0.0f64;
        let n = 2048;
        for i in 0..n {
            let mut a = Rng::pixel(99, i);
            let mut b = Rng::pixel(99, i);
            let mi = f64::from(t.path(ray, &mut a, &light).x);
            let wi = sun.sample(b.pair());
            let li = f64::from(frame.eval(wi, wi.y).0.x * wi.y * sun.irradiance.x / sun.mean_cos);
            mis_sum += mi;
            mse_mis += (mi - expected).powi(2);
            mse_uniform += (li - expected).powi(2);
        }
        assert!(
            (mis_sum / n as f64 - expected).abs() < 0.06 * expected,
            "mean {} expected {expected}",
            mis_sum / n as f64
        );
        assert!(
            mse_mis < 0.15 * mse_uniform,
            "MIS {mse_mis}, disk only {mse_uniform}"
        );
    }
}
