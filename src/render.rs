//! Portable reference renderer. Camera depth is positive forward; storing 1/z
//! gives an infinite far plane and a single larger-is-nearer depth test.
//! Lighting is in linear RGB. Only the final image is tone mapped and encoded.
#[path = "render_pick.rs"]
mod pick;
pub(crate) use pick::{opaque_pick_scope, PaintedPickError, PickError};

#[path = "render_draft_work.rs"]
mod draft_work;
pub(crate) use draft_work::DraftWorkError;

#[path = "render_shadow_topology.rs"]
mod shadow_topology;
use shadow_topology::ShadowTopology;

use crate::scene::{Camera, Generated, Material, Mesh, MAX_MESHES, MAX_TRIANGLES, MAX_VERTICES};
use crate::tangent_normal as tangent;
use crate::texture::{self, ImageIdentity, Mask, Pixels};
use glam::{DVec2, Vec2, Vec3, Vec4};
use std::sync::atomic::{AtomicBool, Ordering};
use std::{fmt, mem::size_of, ops::Range, sync::LazyLock};

const NEAR: f32 = 0.02;
const MAX_SIDE: u32 = 4096;
const MAX_PIXELS: u32 = 4096 * 2160;
const SHADOW_SIZE: usize = 1024;
const MAX_INDICES: usize = 3 * MAX_TRIANGLES;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderError {
    Dimensions,
    Camera,
    Light,
    Geometry,
    Allocation,
}

impl fmt::Display for RenderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Dimensions => {
                "render target must be 1..=4096 per axis and at most 8,847,360 pixels"
            }
            Self::Camera => "invalid camera pose or vertical field of view",
            Self::Light => "invalid directional light",
            Self::Geometry => "invalid or oversized indexed geometry or material",
            Self::Allocation => "could not allocate render buffers",
        })
    }
}

impl std::error::Error for RenderError {}

fn reserve<T>(v: &mut Vec<T>, required: usize) -> Result<(), RenderError> {
    if v.capacity() < required {
        v.try_reserve_exact(required - v.len())
            .map_err(|_| RenderError::Allocation)?;
    }
    Ok(())
}

#[derive(Default)]
struct Counts {
    vertices: usize,
    topology: usize,
    masked_vertices: usize,
    masks: usize,
}

// Generated is also a public input. Check bounds before reserving memory,
// and validate the complete stream before either raster pass can index it.
fn validate(scene: &Generated) -> Result<Counts, RenderError> {
    let mut counts = Counts::default();
    let mut indices = 0;
    let mut images: [Option<&crate::texture::Image>; crate::texture::MAX_IMAGES] =
        [None; crate::texture::MAX_IMAGES];
    let mut image_count = 0;
    let mut masked = [false; texture::MAX_IMAGES];
    let mut normal_roles = [false; texture::MAX_IMAGES];
    let mut tangent_count = 0;
    let mut budget = crate::texture::Budget::default();
    if scene.meshes.len() > MAX_MESHES {
        return Err(RenderError::Geometry);
    }
    for mesh in &scene.meshes {
        let nv = mesh.vertices.len();
        let ni = mesh.indices.len();
        let mat = &mesh.material;
        if nv > MAX_VERTICES - counts.vertices
            || ni > MAX_INDICES - indices
            || ni % 3 != 0
            || !mat.base_color.is_finite()
            || !(0.0..=1.0).contains(&mat.metallic)
            || !(0.0..=1.0).contains(&mat.roughness)
            || mesh.indices.iter().any(|&i| i as usize >= nv)
            || mesh
                .vertices
                .iter()
                .any(|v| !v.position.is_finite() || !v.normal.is_finite())
        {
            return Err(RenderError::Geometry);
        }
        if mesh.double_sided
            && (!mesh.sided_static_roles()
                || mesh.vertices.iter().any(|v| !v.normal.is_normalized()))
        {
            return Err(RenderError::Geometry);
        }
        if let Some(rgb) = &mesh.vertex_rgb {
            // The input budget for serialized author RGB belongs to Scene admission.
            // Procedural skin/scalp colors are already bounded by the aggregate
            // MAX_VERTICES check above; rendering only borrows these rows.
            if nv < 3
                || rgb.len() != nv
                || rgb.iter().any(|&v| !crate::scene::packed_rgb::valid(v))
                || !mesh.uv.is_empty()
                || mesh.paint.is_some()
                || mesh.normal_paint.is_some()
                || mesh.metallic_roughness.is_some()
            {
                return Err(RenderError::Geometry);
            }
        }
        if let Some(t) = &mesh.paint {
            if (!t.filter.is_nearest() && (mesh.double_sided || t.alpha_cutoff.is_some()))
                || mesh.uv.len() != nv
                || mesh.uv.iter().any(|u| !u.is_finite())
                || !texture::valid_alpha(t.alpha_factor, t.alpha_cutoff)
            {
                return Err(RenderError::Geometry);
            }
            let slot = if let Some(i) = images[..image_count]
                .iter()
                .flatten()
                .position(|i| t.image.same_storage(i))
            {
                i
            } else {
                budget
                    .charge_image(&t.image)
                    .map_err(|_| RenderError::Geometry)?;
                let i = image_count;
                images[i] = Some(&t.image);
                image_count += 1;
                i
            };
            if t.alpha_cutoff.is_some() {
                // Geometry bounds below limit the same vertex count; protect the
                // sum even if someone constructs a bad Generated directly.
                counts.masks += 1;
                counts.masked_vertices = counts
                    .masked_vertices
                    .checked_add(nv)
                    .ok_or(RenderError::Geometry)?;
                masked[slot] = true;
            }
        }
        if let Some(t) = &mesh.normal_paint {
            if mesh.uv.len() != nv || mesh.uv.iter().any(|u| !u.is_finite()) {
                return Err(RenderError::Geometry);
            }
            tangent_count += t.tangents.len();
            if tangent_count > texture::MAX_TANGENT_VERTICES {
                return Err(RenderError::Geometry);
            }
            texture::validate_normal_frames(nv, &mesh.indices, &t.tangents, |i| {
                mesh.vertices[i].normal
            })
            .map_err(|_| RenderError::Geometry)?;
            let slot = if let Some(i) = images[..image_count]
                .iter()
                .flatten()
                .position(|i| t.image.same_storage(i))
            {
                i
            } else {
                budget
                    .charge_image(&t.image)
                    .map_err(|_| RenderError::Geometry)?;
                let i = image_count;
                images[i] = Some(&t.image);
                image_count += 1;
                i
            };
            normal_roles[slot] = true;
        }
        if let Some(image) = &mesh.metallic_roughness {
            if mesh.uv.len() != nv || mesh.uv.iter().any(|u| !u.is_finite()) {
                return Err(RenderError::Geometry);
            }
            if !images[..image_count]
                .iter()
                .flatten()
                .any(|old| image.same_storage(old))
            {
                budget
                    .charge_image(image)
                    .map_err(|_| RenderError::Geometry)?;
                images[image_count] = Some(image);
                image_count += 1;
            }
        }
        counts.vertices += nv;
        indices += ni;
    }
    for (i, image) in images[..image_count].iter().flatten().enumerate() {
        image
            .validate_role(masked[i])
            .map_err(|_| RenderError::Geometry)?;
        if normal_roles[i] {
            image
                .validate_normal_role()
                .map_err(|_| RenderError::Geometry)?;
        }
    }
    counts.topology = indices + 2 * scene.meshes.len();
    Ok(counts)
}

/// The indexed worker, which alone owns the paired depth, certifies its
/// own last raster. A mere recycled allocation is not that certificate.
#[cfg(all(feature = "desktop", target_os = "linux", target_arch = "x86_64"))]
pub(crate) enum IndexedPrevious<'a> {
    InPlace,
    Borrowed(&'a [u32]),
    Missing,
}

#[cfg(all(test, feature = "desktop", target_os = "linux", target_arch = "x86_64"))]
thread_local! {
    static BORROWED_SKY_PIXELS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[derive(Default)]
pub struct Renderer {
    color: Vec<u32>,
    depth: Vec<f32>,
    scratch: Vec<Projected>,
    shadow: ShadowMap,
    worker_limit: usize,
    // Last complete geometry frame. This retains only the ray identity, not
    // an extra sky image or coverage plane.
    previous_sky: Option<View>,
    #[cfg(test)]
    disable_camera_mesh_reject: bool,
    #[cfg(test)]
    camera_mesh_rejects: (usize, usize),
    #[cfg(all(test, feature = "desktop"))]
    replay_phases: Option<[std::time::Duration; 2]>,
    #[cfg(all(test, feature = "desktop", target_os = "linux", target_arch = "x86_64"))]
    indexed_previous_sky_hit: bool,
    #[cfg(all(test, feature = "desktop", target_os = "linux", target_arch = "x86_64"))]
    indexed_handoff_profile: (usize, usize),
}

impl Renderer {
    #[cfg(test)]
    pub(crate) fn set_camera_mesh_reject(&mut self, enabled: bool) {
        self.disable_camera_mesh_reject = !enabled;
    }

    /// Camera-rejected meshes and their indexed triangles in the last frame.
    /// Count each mesh once, not once per row band.
    #[cfg(test)]
    pub(crate) fn camera_mesh_rejects(&self) -> (usize, usize) {
        self.camera_mesh_rejects
    }

    #[cfg(all(test, feature = "desktop"))]
    pub(crate) fn enable_replay_phases(&mut self) {
        self.replay_phases = Some([std::time::Duration::ZERO; 2]);
    }

    #[cfg(all(test, feature = "desktop"))]
    pub(crate) fn replay_frame(&self) -> ([std::time::Duration; 2], &[f32]) {
        (
            self.replay_phases.expect("replay phase timing enabled"),
            &self.depth,
        )
    }

    #[cfg(all(test, feature = "desktop", target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn indexed_color_profile(&self) -> (usize, bool) {
        (
            self.color.capacity() * size_of::<u32>(),
            self.indexed_previous_sky_hit,
        )
    }

    #[cfg(all(test, feature = "desktop", target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn indexed_handoff_profile(&self) -> (usize, usize) {
        self.indexed_handoff_profile
    }

    pub fn new() -> Self {
        Self {
            worker_limit: std::thread::available_parallelism().map_or(1, |n| n.get().min(6)),
            ..Self::default()
        }
    }

    /// Owned buffer capacities in bytes, not a measurement of process RSS.
    pub fn memory_bytes(&self) -> usize {
        self.color.capacity() * size_of::<u32>()
            + self.depth.capacity() * size_of::<f32>()
            + self.scratch.capacity() * size_of::<Projected>()
            + self.shadow.depth.capacity() * size_of::<f32>()
            + self.shadow.positions.capacity() * size_of::<Vec3>()
            + self.shadow.topology.memory_bytes()
            + self.shadow.mask_uvs.capacity() * size_of::<Vec2>()
            + self.shadow.masks.capacity() * size_of::<CachedMask>()
    }

    /// Last successful packed 0x00RRGGBB frame; no redraw or allocation.
    pub fn pixels(&self) -> &[u32] {
        &self.color
    }

    /// Move the matching planes out of a finished raster, without duplicating
    /// either buffer or retaining shadow and projection scratch in the window.
    #[cfg(all(feature = "desktop", target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn into_atlas_planes(self) -> (Vec<u32>, Vec<f32>) {
        (self.color, self.depth)
    }

    /// Release heavily oversized frame storage after the native layout has settled.
    /// The owner supplies the full layout area, not a temporary preview scale.
    #[cfg(any(feature = "desktop", test))]
    pub(crate) fn trim_viewport_buffers(&mut self, full_layout_pixels: usize) -> bool {
        if !(1..=MAX_PIXELS as usize).contains(&full_layout_pixels) {
            return false;
        }
        let keep = full_layout_pixels
            .max(320 * 180)
            .max(self.color.len())
            .max(self.depth.len());
        fn trim<T: Copy>(buffer: &mut Vec<T>, keep: usize) -> bool {
            if buffer.capacity() < keep.saturating_mul(4) {
                return false;
            }
            // A fallible replacement keeps the last successful frame intact if
            // memory is tight; only a small additional allocation is needed.
            let mut smaller = Vec::new();
            if smaller.try_reserve_exact(keep + keep / 4).is_err() {
                return false;
            }
            smaller.extend_from_slice(buffer);
            *buffer = smaller;
            true
        }
        let color = trim(&mut self.color, keep);
        let depth = trim(&mut self.depth, keep);
        color || depth
    }

    /// Force a cold shadow pass, retaining its allocations for like-for-like benchmarks.
    pub fn invalidate_shadows(&mut self) {
        self.shadow.valid = false;
    }

    pub fn render(
        &mut self,
        scene: &Generated,
        camera: &Camera,
        width: u32,
        height: u32,
    ) -> Result<&[u32], RenderError> {
        self.render_with_previous_color(scene, camera, width, height, None)
    }

    // Keep the worker's existing depth and other scratch; draw into the
    // selected writable backing and return it without duplicating RGB.
    #[cfg(all(feature = "desktop", target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn render_indexed_owned(
        &mut self,
        scene: &Generated,
        width: u32,
        height: u32,
        colors: &mut Vec<u32>,
        prior: IndexedPrevious<'_>,
    ) -> Result<(), RenderError> {
        debug_assert_eq!(self.color.capacity(), 0);
        let previous = match prior {
            IndexedPrevious::InPlace => None,
            IndexedPrevious::Borrowed(colors) => Some(colors),
            IndexedPrevious::Missing => Some(&[][..]),
        };
        std::mem::swap(&mut self.color, colors);
        #[cfg(test)]
        BORROWED_SKY_PIXELS.set(0);
        let drawn = self
            .render_with_previous_color(scene, &scene.camera, width, height, previous)
            .map(|_| ());
        #[cfg(test)]
        {
            self.indexed_handoff_profile = (
                self.color.as_ptr() as usize,
                BORROWED_SKY_PIXELS.take() * size_of::<u32>(),
            );
        }
        std::mem::swap(&mut self.color, colors);
        drawn
    }

    // None keeps the ordinary in-place path; an empty supplied slice
    // deliberately denies reuse, even though a writable old Vec was lent.
    fn render_with_previous_color(
        &mut self,
        scene: &Generated,
        camera: &Camera,
        width: u32,
        height: u32,
        borrowed_previous: Option<&[u32]>,
    ) -> Result<&[u32], RenderError> {
        if !(1..=MAX_SIDE).contains(&width)
            || !(1..=MAX_SIDE).contains(&height)
            || width * height > MAX_PIXELS
        {
            return Err(RenderError::Dimensions);
        }
        let dims = [width as usize, height as usize];
        let view = View::new(camera, dims)?;
        let light = &scene.light;
        let sun = light.direction.try_normalize().ok_or(RenderError::Light)?;
        let radiance = light.color * light.intensity;
        if !radiance.is_finite() || radiance.min_element() < 0.0 || light.intensity < 0.0 {
            return Err(RenderError::Light);
        }
        let counts = validate(scene)?;
        let pixels = dims[0] * dims[1];
        reserve(&mut self.color, pixels)?;
        if scene.meshes.is_empty() {
            self.previous_sky = None;
            let jobs = self.worker_limit.min(pixels / 65_536).max(1);
            self.color.resize(pixels, 0);
            render_sky_rows(&mut self.color, view, jobs);
            // An empty frame has no active geometry depth. Keep the capacity
            // for the next edit, and let native viewport trimming reclaim it
            // after a real resize. Invalid requests never reach this point.
            self.depth.clear();
            self.scratch.clear();
            #[cfg(test)]
            {
                self.camera_mesh_rejects = (0, 0);
            }
            #[cfg(all(test, feature = "desktop", target_os = "linux", target_arch = "x86_64"))]
            {
                self.indexed_previous_sky_hit = false;
            }
            return Ok(self.pixels());
        }
        reserve(&mut self.depth, pixels)?;
        reserve(&mut self.scratch, counts.vertices)?;
        #[cfg(all(test, feature = "desktop"))]
        let shadow_start = self.replay_phases.map(|_| std::time::Instant::now());
        if counts.vertices > 0 && radiance.max_element() > 0.0 {
            self.shadow.prepare(scene, sun, counts, &mut self.scratch)?;
        }
        #[cfg(all(test, feature = "desktop"))]
        let phases = shadow_start.map(|start| {
            let camera_start = std::time::Instant::now();
            (camera_start - start, camera_start)
        });

        let jobs = self.worker_limit.min(pixels / 65_536).max(1);
        // Keep the existing worker failure fallback unchanged. Only the
        // serial path can mark coverage and consume it in one pass.
        let prior = self.previous_sky.take();
        let same_sky = jobs == 1
            && self.depth.len() == pixels
            && borrowed_previous.map_or(self.color.len(), <[u32]>::len) == pixels
            && prior.is_some_and(|p| p.same_sky_rays(view));
        let borrowed_sky = if same_sky { borrowed_previous } else { None };
        #[cfg(all(test, feature = "desktop", target_os = "linux", target_arch = "x86_64"))]
        {
            self.indexed_previous_sky_hit = same_sky;
        }
        self.color.resize(pixels, 0);
        self.depth.resize(pixels, 0.0);
        self.scratch.clear();
        #[cfg(not(test))]
        let reject_meshes = true;
        #[cfg(test)]
        let reject_meshes = !self.disable_camera_mesh_reject;
        // Frame-local, shared by every row band and the serial fallback.
        // Keep all projected points in mesh order for triangle picking.
        let mut mesh_outside = [0; MAX_MESHES];
        for (mesh, outside) in scene.meshes.iter().zip(&mut mesh_outside) {
            let first = self.scratch.len();
            self.scratch
                .extend(mesh.vertices.iter().map(|v| view.project(v.position)));
            if reject_meshes {
                *outside = whole_mesh_outside(&self.scratch[first..]);
            }
        }
        let mesh_outside = &mesh_outside[..scene.meshes.len()];
        let normal_failed = AtomicBool::new(false);
        render_rows(
            &mut self.color,
            &mut self.depth,
            dims,
            jobs,
            |first, color, depth| {
                if same_sky {
                    for d in &mut *depth {
                        // Numerically zero in the geometry depth test.
                        // Retain the sign bit only for an already-sky pixel.
                        *d = if *d == 0.0 { -0.0 } else { 0.0 };
                    }
                } else {
                    depth.fill(0.0);
                }
                let previous_rows = borrowed_sky.map(|old| &old[first * dims[0]..][..color.len()]);
                CameraPass {
                    view,
                    radiance,
                    shadow: &self.shadow,
                    rows: first..first + color.len() / dims[0],
                    color,
                    depth,
                    lut: &TONEMAP,
                    normal_failed: &normal_failed,
                }
                .rasterize(scene, &self.scratch, mesh_outside, previous_rows);
            },
        );
        #[cfg(all(test, feature = "desktop"))]
        if let Some((shadow, camera_start)) = phases {
            self.replay_phases = Some([shadow, camera_start.elapsed()]);
        }
        if normal_failed.load(Ordering::Relaxed) {
            return Err(RenderError::Geometry);
        }
        #[cfg(test)]
        {
            let mut rejected = (0, 0);
            for (mesh, &outside) in scene.meshes.iter().zip(mesh_outside) {
                if outside != 0 {
                    rejected.0 += 1;
                    rejected.1 += mesh.indices.len() / 3;
                }
            }
            self.camera_mesh_rejects = rejected;
        }
        self.previous_sky = Some(view);
        Ok(self.pixels())
    }
}

// Disjoint full-width bands preserve triangle order and exact scanline math.
// Scoped workers borrow the scene and frame in place, with no tile lists,
// frame copies or idle threads. If the OS declines a worker, let the scope
// join the others, then render all rows on the caller instead.
fn render_rows(
    color: &mut [u32],
    depth: &mut [f32],
    [width, height]: [usize; 2],
    jobs: usize,
    draw: impl Fn(usize, &mut [u32], &mut [f32]) + Sync,
) {
    if jobs > 1 {
        let lines = height.div_ceil(jobs);
        let len = lines * width;
        let done = std::thread::scope(|scope| {
            let draw = &draw;
            let mut bands = color.chunks_mut(len).zip(depth.chunks_mut(len)).enumerate();
            let Some((_, (first, z))) = bands.next() else {
                return true;
            };
            for (i, (rgb, d)) in bands {
                if std::thread::Builder::new()
                    .stack_size(256 * 1024)
                    .spawn_scoped(scope, move || draw(i * lines, rgb, d))
                    .is_err()
                {
                    return false;
                }
            }
            draw(0, first, z);
            true
        });
        if done {
            return;
        }
    }
    draw(0, color, depth);
}

// Direct sky for an empty world. Use the same ray arithmetic and band
// partition as the depth-backed path, but allocate no visibility plane.
fn render_sky_rows(color: &mut [u32], view: View, jobs: usize) {
    let [width, height] = view.dims;
    let draw = |first: usize, color: &mut [u32]| {
        let lut = &TONEMAP;
        for (y, row) in color.chunks_exact_mut(width).enumerate() {
            let row_ray = view.ray_origin + view.ray_y * (first + y) as f32;
            for (x, rgb) in row.iter_mut().enumerate() {
                let ray = row_ray + view.ray_x * x as f32;
                *rgb = pack(sky(ray.y / ray.length()), lut);
            }
        }
    };
    if jobs > 1 {
        let lines = height.div_ceil(jobs);
        let done = std::thread::scope(|scope| {
            let draw = &draw;
            let mut bands = color.chunks_mut(lines * width).enumerate();
            let Some((_, first)) = bands.next() else {
                return true;
            };
            for (i, rgb) in bands {
                if std::thread::Builder::new()
                    .stack_size(256 * 1024)
                    .spawn_scoped(scope, move || draw(i * lines, rgb))
                    .is_err()
                {
                    return false;
                }
            }
            draw(0, first);
            true
        });
        if done {
            return;
        }
    }
    draw(0, color);
}

// Use a second up reference for the exact pole, not a singular look-at matrix.
fn axes(forward: Vec3) -> (Vec3, Vec3) {
    let reference = if forward.cross(Vec3::Y).length_squared() < 1e-8 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let right = forward.cross(reference).normalize();
    (right, right.cross(forward))
}

#[derive(Clone, Copy)]
struct Projected {
    point: Vec3,
    outside: u8,
    row: u16,
}

// Reuse the exact per-vertex outcodes. Any shared bit rejects every indexed
// triangle by the same test as the camera triangle loop. Stop as soon as
// one point or a combination of points leaves no common outside plane.
fn whole_mesh_outside(points: &[Projected]) -> u8 {
    let Some((first, rest)) = points.split_first() else {
        return 0;
    };
    let mut common = first.outside;
    for point in rest {
        if common == 0 {
            break;
        }
        common &= point.outside;
    }
    common
}

#[derive(Clone, Copy)]
struct View {
    eye: Vec3,
    forward: Vec3,
    x_axis: Vec3,
    y_axis: Vec3,
    half: Vec2,
    ray_origin: Vec3,
    ray_x: Vec3,
    ray_y: Vec3,
    dims: [usize; 2],
}

impl View {
    fn same_sky_rays(self, next: Self) -> bool {
        let bits = |v: Vec3| v.to_array().map(f32::to_bits);
        self.dims == next.dims
            && bits(self.ray_origin) == bits(next.ray_origin)
            && bits(self.ray_x) == bits(next.ray_x)
            && bits(self.ray_y) == bits(next.ray_y)
    }

    fn new(cam: &Camera, dims: [usize; 2]) -> Result<Self, RenderError> {
        let forward = (cam.target - cam.eye)
            .try_normalize()
            .ok_or(RenderError::Camera)?;
        if !(cam.fov_y_deg > 0.0 && cam.fov_y_deg < 180.0) {
            return Err(RenderError::Camera);
        }
        let (right, up) = axes(forward);
        let half = Vec2::new(dims[0] as f32, dims[1] as f32) * 0.5;
        let focal = half.y / (0.5 * cam.fov_y_deg.to_radians()).tan();
        if !focal.is_finite() || focal <= 0.0 {
            return Err(RenderError::Camera);
        }
        let ray_x = right / focal;
        let ray_y = -up / focal;
        Ok(Self {
            eye: cam.eye,
            forward,
            dims,
            half,
            x_axis: right * (focal / half.x),
            y_axis: -up * (focal / half.y),
            ray_origin: forward + ray_x * (0.5 - half.x) + ray_y * (0.5 - half.y),
            ray_x,
            ray_y,
        })
    }

    fn project(&self, world: Vec3) -> Projected {
        let d = world - self.eye;
        let p = Vec3::new(d.dot(self.x_axis), d.dot(self.y_axis), d.dot(self.forward));
        let outside = (p.z < NEAR) as u8
            | (((p.x < -p.z) as u8) << 1)
            | (((p.x > p.z) as u8) << 2)
            | (((p.y < -p.z) as u8) << 3)
            | (((p.y > p.z) as u8) << 4);
        let row = (self.half.y * (p.y * p.z.recip() + 1.0) - 0.5).ceil() as u16;
        Projected {
            point: p,
            outside,
            row,
        }
    }

    fn screen(&self, clip: Vec3) -> Vec3 {
        let z = clip.z.recip();
        // Pixel centers are integers throughout the scan converter.
        (self.half * (clip.truncate() * z + Vec2::ONE) - Vec2::splat(0.5)).extend(z)
    }
}

#[derive(Clone, Copy)]
struct ClipVertex {
    uv: DVec2,
    point: Vec3,
    normal: Vec3,
}

trait ClipAttributes: Copy {
    fn point(self) -> Vec3;
    fn interpolate(self, outside: Self, t: f32) -> Self;
}
impl ClipAttributes for ClipVertex {
    fn point(self) -> Vec3 {
        self.point
    }
    fn interpolate(self, outside: Self, t: f32) -> Self {
        Self {
            point: self.point.lerp(outside.point, t),
            normal: self.normal.lerp(outside.normal, t),
            uv: self.uv.lerp(outside.uv, f64::from(t)),
        }
    }
}

#[derive(Clone, Copy)]
struct NormalClipVertex {
    base: ClipVertex,
    tangent: Vec3,
}
impl ClipAttributes for NormalClipVertex {
    fn point(self) -> Vec3 {
        self.base.point
    }
    fn interpolate(self, outside: Self, t: f32) -> Self {
        Self {
            base: self.base.interpolate(outside.base, t),
            tangent: self.tangent.lerp(outside.tangent, t),
        }
    }
}

fn distance(p: Vec3, plane: u8) -> f32 {
    match plane {
        0 => p.z - NEAR,
        1 => p.z + p.x,
        2 => p.z - p.x,
        3 => p.z + p.y,
        _ => p.z - p.y,
    }
}

// Sutherland-Hodgman in homogeneous view space before the divide. Each of
// the five planes adds at most one vertex to a convex polygon. Canonical
// inside-to-outside intersections keep adjacent clipped edges identical.
fn clip<V: ClipAttributes>(face: [V; 3], mask: u8, mut emit: impl FnMut([V; 3])) {
    let mut src = [face[0]; 8];
    let mut dst = src;
    src[..3].copy_from_slice(&face);
    let mut n = 3;
    for plane in 0..5 {
        if mask & (1 << plane) == 0 {
            continue;
        }
        let mut a = src[n - 1];
        let mut da = distance(a.point(), plane);
        let mut count = 0;
        for &b in &src[..n] {
            let db = distance(b.point(), plane);
            if (da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0) {
                let (inside, outside, d0, d1) = if da > 0.0 {
                    (a, b, da, db)
                } else {
                    (b, a, db, da)
                };
                let t = d0 / (d0 - d1);
                dst[count] = inside.interpolate(outside, t);
                count += 1;
            }
            if db >= 0.0 {
                dst[count] = b;
                count += 1;
            }
            a = b;
            da = db;
        }
        if count < 3 {
            return;
        }
        std::mem::swap(&mut src, &mut dst);
        n = count;
    }
    for i in 1..n - 1 {
        emit([src[0], src[i], src[i + 1]]);
    }
}

// Shared by the orthographic shadow pass and perspective camera pass.
// u,v are screen-space barycentric weights of vertices 1 and 2. The
// gradients let each span step depth and attributes without per-pixel
// divisions by the triangle area or tests outside the covered interval.
struct Triangle {
    points: [Vec3; 3],
    du: Vec2,
    dv: Vec2,
    dz: Vec2,
}

impl Triangle {
    #[inline]
    fn new(points: [Vec3; 3]) -> Option<Self> {
        Self::with_facing(points).map(|(tri, _)| tri)
    }

    #[inline]
    fn with_facing(points: [Vec3; 3]) -> Option<(Self, bool)> {
        let [a, b, c] = points;
        let ab = b - a;
        let ac = c - a;
        let det = ab.x * ac.y - ab.y * ac.x;
        if !det.is_finite() || det.abs() < 1e-9 {
            return None;
        }
        let inv = det.recip();
        let du = Vec2::new(ac.y, -ac.x) * inv;
        let dv = Vec2::new(-ab.y, ab.x) * inv;
        // The camera projection uses Y down. With positive clipped z,
        // counterclockwise front faces therefore have negative screen area.
        Some((
            Self {
                points,
                du,
                dv,
                dz: du * ab.z + dv * ac.z,
            },
            det > 0.,
        ))
    }

    fn uv_plane(&self, [a, b, c]: [DVec2; 3]) -> UvPlane {
        UvPlane {
            origin: a,
            dx: (b - a) * f64::from(self.du.x) + (c - a) * f64::from(self.dv.x),
            dy: (b - a) * f64::from(self.du.y) + (c - a) * f64::from(self.dv.y),
        }
    }

    #[inline]
    fn spans(&self, w: usize, rows: Range<usize>, mut row: impl FnMut(Range<usize>, Vec2, f32)) {
        let [mut a, mut b, mut c] = self.points;
        if a.y > b.y {
            std::mem::swap(&mut a, &mut b);
        }
        if b.y > c.y {
            std::mem::swap(&mut b, &mut c);
        }
        if a.y > b.y {
            std::mem::swap(&mut a, &mut b);
        }
        let long = (c.x - a.x) / (c.y - a.y);
        for (lo, hi) in [(a, b), (b, c)] {
            let start = (lo.y.ceil() as usize).max(rows.start);
            let end = (hi.y.ceil() as usize).min(rows.end);
            if start >= end {
                continue;
            }
            let short = (hi.x - lo.x) / (hi.y - lo.y);
            for y in start..end {
                let xa = a.x + (y as f32 - a.y) * long;
                let xb = lo.x + (y as f32 - lo.y) * short;
                // Half-open intervals include top/left, exclude bottom/right.
                let x0 = xa.min(xb).ceil() as usize;
                let x1 = (xa.max(xb).ceil() as usize).min(w);
                if x0 >= x1 {
                    continue;
                }
                let offset = Vec2::new(x0 as f32, y as f32) - self.points[0].truncate();
                let z = self.points[0].z + self.dz.dot(offset);
                let base = (y - rows.start) * w;
                row(base + x0..base + x1, offset, z);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct UvPlane {
    origin: DVec2,
    dx: DVec2,
    dy: DVec2,
}
impl UvPlane {
    #[inline]
    fn span(self, offset: Vec2) -> UvSpan {
        UvSpan {
            origin: self.origin + self.dx * f64::from(offset.x) + self.dy * f64::from(offset.y),
            dx: self.dx,
        }
    }
}
struct UvSpan {
    origin: DVec2,
    dx: DVec2,
}
impl UvSpan {
    #[inline]
    fn at(&self, x: f32) -> DVec2 {
        self.origin + self.dx * f64::from(x)
    }
}

struct CachedMask {
    mesh_id: usize,
    rule: Mask,
    image: ImageIdentity,
}

#[derive(Default)]
struct ShadowMap {
    anchor: Vec3,
    depth: Vec<f32>,
    // Cache the exact geometry and coverage; do not rely on a lossy hash or a
    // camera revision. Positions, connectivity, sun and alpha coverage matter; camera, normals
    // and RGB material edits do not. Only masked meshes retain UV snapshots.
    positions: Vec<Vec3>,
    topology: ShadowTopology,
    masks: Vec<CachedMask>,
    mask_uvs: Vec<Vec2>,
    valid: bool,
    sun: Vec3,
    right: Vec3,
    up: Vec3,
    origin: Vec2,
    scale: Vec2,
    texel: Vec2,
    bias: f32,
}

impl ShadowMap {
    fn matches(&self, scene: &Generated, sun: Vec3, counts: &Counts) -> bool {
        if !self.valid
            || self.sun != sun
            || self.positions.len() != counts.vertices
            || !self
                .topology
                .matches_length(counts.topology, scene.meshes.len())
            || self.masks.len() != counts.masks
            || self.mask_uvs.len() != counts.masked_vertices
        {
            return false;
        }
        let mut positions = self.positions.as_slice();
        let mut topology = self.topology.cursor();
        let mut mask_uvs = self.mask_uvs.as_slice();
        let mut masks = self.masks.iter();
        for (mesh_id, m) in scene.meshes.iter().enumerate() {
            let nv = m.vertices.len();
            if !topology.next_matches(nv, &m.indices)
                || !m
                    .vertices
                    .iter()
                    .zip(positions)
                    .all(|(v, &p)| v.position == p)
            {
                return false;
            }
            positions = &positions[nv..];
            if let Some((p, rule)) = m
                .paint
                .as_ref()
                .and_then(|p| p.mask().map(|rule| (p, rule)))
            {
                let Some(old) = masks.next() else {
                    return false;
                };
                let Some((uvs, rest)) = mask_uvs.split_at_checked(nv) else {
                    return false;
                };
                if old.mesh_id != mesh_id
                    || old.rule != rule
                    || !old.image.matches(&p.image)
                    || uvs != m.uv
                {
                    return false;
                }
                mask_uvs = rest;
            }
        }
        true
    }

    fn prepare(
        &mut self,
        scene: &Generated,
        sun: Vec3,
        counts: Counts,
        scratch: &mut Vec<Projected>,
    ) -> Result<(), RenderError> {
        if self.matches(scene, sun, &counts) {
            return Ok(());
        }
        reserve(&mut self.positions, counts.vertices)?;
        reserve(&mut self.masks, counts.masks)?;
        reserve(&mut self.mask_uvs, counts.masked_vertices)?;
        reserve(&mut self.depth, SHADOW_SIZE * SHADOW_SIZE)?;
        let narrow = ShadowTopology::can_narrow(scene);
        if self.topology.is_narrow() != narrow {
            // Drop old words before reserving at the new width. On OOM this
            // cache is invalid, but the previously presented planes stay put.
            self.valid = false;
            self.topology = ShadowTopology::with_width(narrow);
        }
        self.topology.reserve(counts.topology, scene.meshes.len())?;
        self.valid = false;
        self.sun = sun;
        // Keep depth and PCF coordinates local: adding a millimetre-scale
        // offset to a kilometre-scale f32 world point loses shadow precision.
        self.anchor = scene
            .meshes
            .iter()
            .find_map(|m| m.vertices.first())
            .map_or(Vec3::ZERO, |v| v.position);
        (self.right, self.up) = axes(sun);
        self.positions.clear();
        self.topology.clear();
        self.masks.clear();
        self.mask_uvs.clear();
        let mut lo = Vec2::splat(f32::INFINITY);
        let mut hi = Vec2::splat(f32::NEG_INFINITY);
        for (mesh_id, mesh) in scene.meshes.iter().enumerate() {
            if let Some((p, rule)) = mesh
                .paint
                .as_ref()
                .and_then(|p| p.mask().map(|rule| (p, rule)))
            {
                self.masks.push(CachedMask {
                    mesh_id,
                    rule,
                    image: p.image.identity(),
                });
                self.mask_uvs.extend_from_slice(&mesh.uv);
            }
            self.topology.push(mesh);
            for v in &mesh.vertices {
                self.positions.push(v.position);
                let p = self.uv(v.position - self.anchor);
                lo = lo.min(p);
                hi = hi.max(p);
            }
        }
        self.origin = lo;
        // A border on every side leaves room for four-tap bilinear PCF.
        self.texel = (hi - lo).max(Vec2::splat(1e-4)) / (SHADOW_SIZE - 3) as f32;
        self.scale = self.texel.recip();
        self.bias = (self.texel.max_element() * 0.40).max(1e-6);
        self.depth
            .resize(SHADOW_SIZE * SHADOW_SIZE, f32::NEG_INFINITY);
        self.depth.fill(f32::NEG_INFINITY);
        for mesh in &scene.meshes {
            let mask = mesh
                .paint
                .as_ref()
                .and_then(|p| p.mask().map(|rule| (p, rule)));
            if mask.is_some_and(|(_, rule)| rule.hides_all()) {
                continue;
            }
            scratch.clear();
            scratch.extend(mesh.vertices.iter().map(|v| Projected {
                point: self.project(v.position - self.anchor),
                outside: 0,
                row: 0,
            }));
            if let Some((paint, rule)) = mask.filter(|(_, rule)| !rule.keeps_all()) {
                let pixels = paint.image.pixels().expect("validated image");
                self.raster_masked(mesh, scratch, pixels, rule);
                continue;
            }
            for idx in mesh.indices.as_chunks::<3>().0 {
                let points = idx.map(|i| scratch[i as usize].point);
                if let Some(tri) = Triangle::new(points) {
                    tri.spans(SHADOW_SIZE, 0..SHADOW_SIZE, |range, _, z| {
                        for (i, d) in self.depth[range].iter_mut().enumerate() {
                            *d = d.max(z + tri.dz.x * i as f32);
                        }
                    });
                }
            }
        }
        self.valid = true;
        Ok(())
    }

    fn raster_masked(&mut self, mesh: &Mesh, projected: &[Projected], pixels: &Pixels, rule: Mask) {
        for idx in mesh.indices.as_chunks::<3>().0 {
            let ids = idx.map(|i| i as usize);
            let Some(tri) = Triangle::new(ids.map(|i| projected[i].point)) else {
                continue;
            };
            // The directional shadow projection is orthographic: UV varies
            // affinely here, not as UV/z as in the perspective camera.
            let plane = tri.uv_plane(ids.map(|i| mesh.uv[i].as_dvec2()));
            tri.spans(SHADOW_SIZE, 0..SHADOW_SIZE, |range, offset, z| {
                let uv = plane.span(offset);
                for (i, d) in self.depth[range].iter_mut().enumerate() {
                    let x = i as f32;
                    let sample_z = z + tri.dz.x * x;
                    if sample_z > *d && rule.keeps(pixels.alpha(pixels.texel(uv.at(x)))) {
                        *d = sample_z;
                    }
                }
            });
        }
    }

    fn uv(&self, p: Vec3) -> Vec2 {
        Vec2::new(p.dot(self.right), p.dot(self.up))
    }

    fn project(&self, p: Vec3) -> Vec3 {
        ((self.uv(p) - self.origin) * self.scale + Vec2::ONE).extend(p.dot(self.sun))
    }

    // Extrapolate the actual triangle plane to each sample. A fixed depth
    // offset alone causes shadow acne on tilted surfaces and floating feet.
    fn receiver_slope(&self, [a, b, c]: [Vec3; 3]) -> Vec3 {
        let normal = (b - a).cross(c - a);
        let denom = self.sun.dot(normal);
        let slope = if denom.abs() < 1e-12 {
            Vec2::ZERO
        } else {
            self.uv(normal) * self.texel * (-1.0 / denom)
        };
        // PCF may sample the next face across a smooth crease. Allow a
        // bounded fraction of one more texel of height at grazing angles.
        slope.extend(self.bias + (0.6 * slope.abs().max_element()).min(4.0 * self.bias))
    }

    #[inline]
    fn visibility(&self, point: Vec3, slope: Vec3) -> f32 {
        let p = self.project(point);
        let x = p.x as usize;
        let y = p.y as usize;
        if x >= SHADOW_SIZE - 1 || y >= SHADOW_SIZE - 1 {
            return 1.0;
        }
        let f = p.truncate() - Vec2::new(x as f32, y as f32);
        let z = p.z + slope.z - slope.truncate().dot(f);
        let i = y * SHADOW_SIZE + x;
        let d = &self.depth[i..=i + SHADOW_SIZE + 1];
        let a = (z >= d[0]) as u8 as f32;
        let b = (z + slope.x >= d[1]) as u8 as f32;
        let c = (z + slope.y >= d[SHADOW_SIZE]) as u8 as f32;
        let e = (z + slope.x + slope.y >= d[SHADOW_SIZE + 1]) as u8 as f32;
        let top = a + (b - a) * f.x;
        top + ((c + (e - c) * f.x) - top) * f.y
    }
}

const HORIZON: Vec3 = Vec3::new(0.64, 0.84, 1.04);
const ZENITH: Vec3 = Vec3::new(0.105, 0.32, 0.72);
const BELOW: Vec3 = Vec3::new(0.055, 0.15, 0.205);

fn sky(elevation: f32) -> Vec3 {
    let pole = if elevation >= 0.0 { ZENITH } else { BELOW };
    HORIZON.lerp(pole, elevation.abs().min(1.0).sqrt())
}

fn fifth(x: f32) -> f32 {
    let squared = x * x;
    squared * squared * x
}

struct Surface {
    diffuse: Vec3,
    f0: Vec3,
    grazing_delta: Vec3,
    env_scale: f32,
    alpha2: f32,
}

impl Surface {
    fn new(material: &Material) -> Self {
        let r = material.roughness.max(0.045);
        let base = material.base_color.clamp(Vec3::ZERO, Vec3::ONE);
        let f0 = Vec3::splat(0.04).lerp(base, material.metallic);
        Self {
            diffuse: base * (1.0 - material.metallic),
            f0,
            grazing_delta: Vec3::splat(1.0 - r).max(f0) - f0,
            env_scale: 1.0 - r * 0.5,
            alpha2: (r * r) * (r * r),
        }
    }

    // Cook-Torrance with GGX, height-correlated Smith visibility and
    // Schlick Fresnel. The reflected fraction is removed from diffuse.
    #[inline]
    fn direct(&self, nl: f32, nv: f32, lv: f32) -> Vec3 {
        let half_len = (2.0 + 2.0 * lv).max(1e-8).sqrt();
        let nh = ((nl + nv) / half_len).min(1.0);
        let vh = (half_len * 0.5).min(1.0);
        let f = self.f0 + (Vec3::ONE - self.f0) * fifth(1.0 - vh);
        let a = self.alpha2;
        let term = nh * nh * (a - 1.0) + 1.0;
        let distribution = a / (term * term);
        let v = nl * (nv * nv * (1.0 - a) + a).sqrt();
        let l = nv * (nl * nl * (1.0 - a) + a).sqrt();
        let visibility = 0.5 / (v + l).max(1e-8);
        ((Vec3::ONE - f) * self.diffuse + f * (distribution * visibility))
            * (nl * std::f32::consts::FRAC_1_PI)
    }

    // A hemispheric diffuse fill and rough reflection of the sky. This
    // is an environment approximation, not traced global illumination.
    #[inline]
    fn environment(&self, n: Vec3, v: Vec3, nv: f32) -> Vec3 {
        let f = self.f0 + self.grazing_delta * fifth(1.0 - nv);
        let fill =
            Vec3::new(0.135, 0.10, 0.08).lerp(Vec3::new(0.255, 0.335, 0.44), 0.5 + 0.5 * n.y);
        (Vec3::ONE - f) * self.diffuse * fill + f * sky(2.0 * nv * n.y - v.y) * self.env_scale
    }
}

// 256 samples per exposure stop, spanning 2^-13 through 2^3. The low and
// high endpoints round to black and white after the ACES fit and sRGB.
// The exponent and upper mantissa bits index this shared 4 KiB table.
const LUT_START: u32 = (127 - 13) << 23;
type Lut = [u8; 4096];
static TONEMAP: LazyLock<Lut> = LazyLock::new(|| {
    std::array::from_fn(|i| {
        let x = f32::from_bits(LUT_START + ((i as u32) << 15));
        let y = (x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14)).min(1.0);
        let srgb = if y <= 0.0031308 {
            12.92 * y
        } else {
            1.055 * y.powf(1.0 / 2.4) - 0.055
        };
        (srgb * 255.0 + 0.5) as u8
    })
});

#[inline]
fn pack(color: Vec3, lut: &Lut) -> u32 {
    let channel = |x: f32| {
        let index = x.max(0.0).to_bits().saturating_sub(LUT_START) >> 15;
        lut[index.min(4095) as usize] as u32
    };
    (channel(color.x) << 16) | (channel(color.y) << 8) | channel(color.z)
}

#[derive(Clone, Copy)]
struct ColorMap<'a> {
    filter: texture::BaseColorFilter,
    pixels: &'a Pixels,
    mask: Option<Mask>,
}

#[derive(Clone, Copy)]
struct ShadingMaps<'a> {
    material: &'a Material,
    color: Option<ColorMap<'a>>,
    metallic_roughness: Option<&'a Pixels>,
}

impl ShadingMaps<'_> {
    fn mapped(self) -> bool {
        self.color.is_some() || self.metallic_roughness.is_some()
    }

    fn sample(self, uv: DVec2) -> Option<Surface> {
        let mut mat = *self.material;
        if let Some(t) = self.color {
            if t.filter == texture::BaseColorFilter::Linear {
                mat.base_color *= t.pixels.linear_repeat(uv);
            } else {
                let texel = t.pixels.texel(uv);
                // Coverage remains exclusively a base-color alpha decision and
                // is evaluated before writing depth or sampling the data role.
                if t.mask.is_some_and(|m| !m.keeps(t.pixels.alpha(texel))) {
                    return None;
                }
                mat.base_color *= t.pixels.linear_rgb(texel);
            }
        }
        if let Some(pixels) = self.metallic_roughness {
            let [_, g, b] = pixels.raw_rgb8(pixels.texel(uv));
            mat.roughness *= f32::from(g) / 255.;
            mat.metallic *= f32::from(b) / 255.;
        }
        Some(Surface::new(&mat))
    }
}

#[derive(Clone, Copy)]
struct NormalMap<'a> {
    pixels: &'a Pixels,
    tangents: &'a [Vec4],
    scale: tangent::Scale,
}
#[derive(Clone, Copy)]
struct RgbClipVertex {
    base: ClipVertex,
    rgb: glam::DVec3,
}

impl ClipAttributes for RgbClipVertex {
    fn point(self) -> Vec3 {
        self.base.point
    }
    fn interpolate(self, outside: Self, t: f32) -> Self {
        Self {
            base: self.base.interpolate(outside.base, t),
            rgb: self.rgb.lerp(outside.rgb, f64::from(t)),
        }
    }
}

struct CameraPass<'a> {
    view: View,
    rows: Range<usize>,
    radiance: Vec3,
    shadow: &'a ShadowMap,
    color: &'a mut [u32],
    depth: &'a mut [f32],
    lut: &'a Lut,
    normal_failed: &'a AtomicBool,
}

impl CameraPass<'_> {
    fn rasterize(
        &mut self,
        scene: &Generated,
        mut projected: &[Projected],
        mesh_outside: &[u8],
        previous_rows: Option<&[u32]>,
    ) {
        for (mesh, &outside) in scene.meshes.iter().zip(mesh_outside) {
            let (mesh_points, rest) = projected.split_at(mesh.vertices.len());
            projected = rest;
            if outside != 0 {
                continue;
            }
            let surface = Surface::new(&mesh.material);
            let vertex_rgb = mesh.vertex_rgb.as_deref();
            let double_sided = mesh.double_sided;
            let maps = ShadingMaps {
                material: &mesh.material,
                color: mesh.paint.as_ref().map(|p| ColorMap {
                    filter: p.filter,
                    pixels: p.image.pixels().expect("validated image"),
                    mask: p.mask().filter(|m| !m.keeps_all()),
                }),
                metallic_roughness: mesh
                    .metallic_roughness
                    .as_ref()
                    .map(|p| p.pixels().expect("validated data image")),
            };
            let normal = mesh.normal_paint.as_ref().map(|n| NormalMap {
                pixels: n.image.pixels().expect("validated normal image"),
                tangents: &n.tangents,
                scale: n.scale,
            });
            if maps
                .color
                .is_some_and(|t| t.mask.is_some_and(Mask::hides_all))
            {
                continue;
            }
            for idx in mesh.indices.as_chunks::<3>().0 {
                let ids = idx.map(|i| i as usize);
                let [a, b, c] = ids.map(|i| mesh_points[i]);
                if a.outside & b.outside & c.outside != 0 {
                    continue;
                }
                let mask = a.outside | b.outside | c.outside;
                // If a vertex lies behind the near plane, screen coordinates
                // are not valid yet; clip first instead of rejecting by row.
                if mask & 1 == 0 {
                    let min_row = a.row.min(b.row).min(c.row) as usize;
                    let max_row = a.row.max(b.row).max(c.row) as usize;
                    if min_row >= self.rows.end || max_row <= self.rows.start || min_row == max_row
                    {
                        continue;
                    }
                }
                let positions = ids.map(|i| mesh.vertices[i].position);
                let slope = self.shadow.receiver_slope(positions);
                let vertices = ids.map(|i| ClipVertex {
                    uv: if maps.mapped() || normal.is_some() {
                        mesh.uv[i].as_dvec2()
                    } else {
                        DVec2::ZERO
                    },
                    point: mesh_points[i].point,
                    normal: mesh.vertices[i].normal,
                });
                if let Some(rgb) = vertex_rgb {
                    let face = [0, 1, 2].map(|i| RgbClipVertex {
                        base: vertices[i],
                        rgb: rgb[ids[i]].as_dvec3(),
                    });
                    let mut draw = |f: [RgbClipVertex; 3]| {
                        self.draw_opaque::<true>(
                            f.map(|v| v.base),
                            &surface,
                            slope,
                            maps,
                            f.map(|v| v.rgb),
                            double_sided,
                        );
                    };
                    if mask == 0 {
                        draw(face);
                    } else {
                        clip(face, mask, draw);
                    }
                } else if let Some(n) = normal {
                    let [a, b, c] = ids
                        .map(|i| tangent::Frame::authored(mesh.vertices[i].normal, n.tangents[i]));
                    let basis = a.and_then(|a| {
                        b.and_then(|b| c.and_then(|c| tangent::Triangle::prepare([a, b, c])))
                    });
                    let Ok(basis) = basis else {
                        self.normal_failed.store(true, Ordering::Relaxed);
                        continue;
                    };
                    let face = [0, 1, 2].map(|i| NormalClipVertex {
                        base: vertices[i],
                        tangent: n.tangents[ids[i]].truncate(),
                    });
                    if mask == 0 {
                        self.draw_normal(face, &surface, slope, maps, n, basis);
                    } else {
                        clip(face, mask, |f| {
                            self.draw_normal(f, &surface, slope, maps, n, basis)
                        });
                    }
                } else if mask == 0 {
                    self.draw(vertices, &surface, slope, maps, double_sided);
                } else {
                    clip(vertices, mask, |face| {
                        self.draw(face, &surface, slope, maps, double_sided)
                    });
                }
            }
        }

        match previous_rows {
            Some(rows) => self.fill_sky::<true>(rows),
            None => self.fill_sky::<false>(&[]),
        }
    }

    fn draw(
        &mut self,
        face: [ClipVertex; 3],
        surface: &Surface,
        slope: Vec3,
        maps: ShadingMaps<'_>,
        double_sided: bool,
    ) {
        self.draw_opaque::<false>(
            face,
            surface,
            slope,
            maps,
            [glam::DVec3::ZERO; 3],
            double_sided,
        );
    }

    fn draw_opaque<const VERTEX_RGB: bool>(
        &mut self,
        face: [ClipVertex; 3],
        surface: &Surface,
        slope: Vec3,
        maps: ShadingMaps<'_>,
        rgb: [glam::DVec3; 3],
        double_sided: bool,
    ) {
        let view = self.view;
        let screen = face.map(|v| view.screen(v.point));
        let Some((tri, reverse_normal)) = (if double_sided {
            Triangle::with_facing(screen)
        } else {
            Triangle::new(screen).map(|tri| (tri, false))
        }) else {
            return;
        };
        // Interpolate N/z. Dividing by interpolated 1/z would only change
        // its length, so normalize directly. Reconstruct world position
        // from the pixel ray and the same reciprocal depth.
        // Only the shading normal changes. The same geometry/depth and
        // geometric receiver slope are used for both winding directions.
        let normals = [0, 1, 2].map(|i| face[i].normal * screen[i].z);
        let [a, b, c] = if reverse_normal {
            normals.map(|n| -n)
        } else {
            normals
        };
        let nx = (b - a) * tri.du.x + (c - a) * tri.dv.x;
        let ny = (b - a) * tri.du.y + (c - a) * tri.dv.y;
        let footprint = maps
            .mapped()
            .then(|| tri.uv_plane([0, 1, 2].map(|i| face[i].uv * f64::from(screen[i].z))));
        // Clip the original linear RGB first, then interpolate RGB/z at
        // the same pixel center and divide by the actual depth test's 1/z.
        // RGB color introduces no additional depth/alpha/geometry plane.
        let rgb_plane = VERTEX_RGB.then(|| {
            let [a, b, c] = [0, 1, 2].map(|i| rgb[i] * f64::from(screen[i].z));
            (
                a,
                (b - a) * f64::from(tri.du.x) + (c - a) * f64::from(tri.dv.x),
                (b - a) * f64::from(tri.du.y) + (c - a) * f64::from(tri.dv.y),
            )
        });
        let ray0 = view.ray_origin + view.ray_x * screen[0].x + view.ray_y * screen[0].y;
        let sun = self.shadow.sun;
        let eye_local = view.eye - self.shadow.anchor;
        tri.spans(view.dims[0], self.rows.clone(), |range, offset, z| {
            let uv_span = footprint.map(|plane| plane.span(offset));
            let rgb_span = rgb_plane
                .map(|(a, dx, dy)| (a + dx * f64::from(offset.x) + dy * f64::from(offset.y), dx));
            let normal = a + nx * offset.x + ny * offset.y;
            let ray = ray0 + view.ray_x * offset.x + view.ray_y * offset.y;
            let depth = &mut self.depth[range.clone()];
            let color = &mut self.color[range];
            for (i, (d, rgb)) in depth.iter_mut().zip(color).enumerate() {
                let x = i as f32;
                let inv_z = z + tri.dz.x * x;
                if inv_z <= *d {
                    continue;
                }
                let painted;
                let surface = if let Some((a, dx)) = rgb_span {
                    let rgb = ((a + dx * f64::from(x)) / f64::from(inv_z))
                        .as_vec3()
                        .clamp(Vec3::ZERO, Vec3::ONE);
                    painted = Surface::new(&Material {
                        base_color: maps.material.base_color * rgb,
                        ..*maps.material
                    });
                    &painted
                } else if let Some(uv) = &uv_span {
                    let Some(shaded) = maps.sample(uv.at(x) / f64::from(inv_z)) else {
                        continue;
                    };
                    painted = shaded;
                    &painted
                } else {
                    surface
                };
                *d = inv_z;
                let ray = ray + view.ray_x * x;
                let len2 = ray.length_squared();
                let v = -ray / len2.sqrt();
                let n = (normal + nx * x).normalize_or_zero();
                let nv = n.dot(v).clamp(0.0, 1.0);
                let nl = n.dot(sun).min(1.0);
                let distance = inv_z.recip();
                let mut light = surface.environment(n, v, nv);
                if nl > 0.0 && nv > 0.0 && self.radiance != Vec3::ZERO {
                    let p = eye_local + ray * distance;
                    let visible = self.shadow.visibility(p, slope);
                    if visible > 0.0 {
                        light += surface.direct(nl, nv, sun.dot(v)) * self.radiance * visible;
                    }
                }
                // Distance, not projected depth, determines the air path.
                let fog = len2 * distance * distance * (0.013 * 0.013);
                *rgb = pack(light.lerp(HORIZON, fog / (1.0 + fog)), self.lut);
            }
        });
    }

    // This span uses the same binary coverage as the ordinary painted path,
    // then evaluates the authored shading frame only for surviving pixels.
    fn draw_normal(
        &mut self,
        face: [NormalClipVertex; 3],
        surface: &Surface,
        slope: Vec3,
        maps: ShadingMaps<'_>,
        normal: NormalMap<'_>,
        basis: tangent::Triangle,
    ) {
        let view = self.view;
        let screen = face.map(|v| view.screen(v.base.point));
        let Some(tri) = Triangle::new(screen) else {
            return;
        };
        let [a, b, c] = [0, 1, 2].map(|i| face[i].base.normal * screen[i].z);
        let nx = (b - a) * tri.du.x + (c - a) * tri.dv.x;
        let ny = (b - a) * tri.du.y + (c - a) * tri.dv.y;
        let [ta, tb, tc] = [0, 1, 2].map(|i| face[i].tangent * screen[i].z);
        let tx = (tb - ta) * tri.du.x + (tc - ta) * tri.dv.x;
        let ty = (tb - ta) * tri.du.y + (tc - ta) * tri.dv.y;
        let footprint = tri.uv_plane([0, 1, 2].map(|i| face[i].base.uv * f64::from(screen[i].z)));
        let ray0 = view.ray_origin + view.ray_x * screen[0].x + view.ray_y * screen[0].y;
        let sun = self.shadow.sun;
        let eye_local = view.eye - self.shadow.anchor;
        tri.spans(view.dims[0], self.rows.clone(), |range, offset, z| {
            let uv_span = footprint.span(offset);
            let normal_row = a + nx * offset.x + ny * offset.y;
            let tangent_row = ta + tx * offset.x + ty * offset.y;
            let ray = ray0 + view.ray_x * offset.x + view.ray_y * offset.y;
            let depth = &mut self.depth[range.clone()];
            let color = &mut self.color[range];
            for (i, (d, rgb)) in depth.iter_mut().zip(color).enumerate() {
                let x = i as f32;
                let inv_z = z + tri.dz.x * x;
                if inv_z <= *d {
                    continue;
                }
                let uv = uv_span.at(x) / f64::from(inv_z);
                // A hole must not sample or evaluate the authored normal,
                // write coverage, or occlude a farther pixel.
                let painted;
                let surface = if maps.mapped() {
                    let Some(shaded) = maps.sample(uv) else {
                        continue;
                    };
                    painted = shaded;
                    &painted
                } else {
                    surface
                };
                let sample = normal.pixels.raw_rgb8(normal.pixels.texel(uv));
                let n_over_z = normal_row + nx * x;
                let Ok(shaded) = basis.shade(n_over_z, tangent_row + tx * x, sample, normal.scale)
                else {
                    self.normal_failed.store(true, Ordering::Relaxed);
                    continue;
                };
                // Use the exactly established base-normal normalization on the
                // zero-strength control, after validating the tangent frame.
                let n = if normal.scale.value() == 0.0 {
                    n_over_z.normalize_or_zero()
                } else {
                    shaded
                };
                *d = inv_z;
                let ray = ray + view.ray_x * x;
                let len2 = ray.length_squared();
                let v = -ray / len2.sqrt();
                let nv = n.dot(v).clamp(0.0, 1.0);
                let nl = n.dot(sun).min(1.0);
                let distance = inv_z.recip();
                let mut light = surface.environment(n, v, nv);
                if nl > 0.0 && nv > 0.0 && self.radiance != Vec3::ZERO {
                    let p = eye_local + ray * distance;
                    let visible = self.shadow.visibility(p, slope);
                    if visible > 0.0 {
                        light += surface.direct(nl, nv, sun.dot(v)) * self.radiance * visible;
                    }
                }
                let fog = len2 * distance * distance * (0.013 * 0.013);
                *rgb = pack(light.lerp(HORIZON, fog / (1.0 + fog)), self.lut);
            }
        });
    }

    fn fill_sky<const COPY_PREVIOUS: bool>(&mut self, previous: &[u32]) {
        let view = self.view;
        let width = view.dims[0];
        #[cfg(all(test, feature = "desktop", target_os = "linux", target_arch = "x86_64"))]
        let mut copied_previous = 0;
        for (y, (depth, color)) in self
            .depth
            .chunks_exact_mut(width)
            .zip(self.color.chunks_exact_mut(width))
            .enumerate()
        {
            let row_ray = view.ray_origin + view.ray_y * (self.rows.start + y) as f32;
            let old_row = if COPY_PREVIOUS {
                &previous[y * width..][..width]
            } else {
                &[]
            };
            for (x, (d, rgb)) in depth.iter_mut().zip(color).enumerate() {
                if *d == 0.0 {
                    if d.is_sign_negative() {
                        // Same sky and no triangle wrote this pixel. Restore
                        // canonical +0 so no marker survives the frame.
                        *d = 0.0;
                        if COPY_PREVIOUS {
                            *rgb = old_row[x];
                            #[cfg(all(
                                test,
                                feature = "desktop",
                                target_os = "linux",
                                target_arch = "x86_64"
                            ))]
                            {
                                copied_previous += 1;
                            }
                        }
                    } else {
                        let ray = row_ray + view.ray_x * x as f32;
                        *rgb = pack(sky(ray.y / ray.length()), self.lut);
                    }
                }
            }
        }
        #[cfg(all(test, feature = "desktop", target_os = "linux", target_arch = "x86_64"))]
        if COPY_PREVIOUS {
            // Same-sky is serial, so this is the one camera pass on the
            // owning thread. Report actual writes, not covered-pixel guesses.
            BORROWED_SKY_PIXELS.set(copied_previous);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{Light, Mesh, Vertex};

    // Odd resolution and a 90-degree field of view make the middle pixel
    // exactly the -Z ray. All three vertices have the same projected x,y
    // across the fixtures, even when their depths differ.
    const SIZE: u32 = 65;
    const MID: usize = (SIZE * SIZE / 2) as usize;

    fn triangle(z: [f32; 3], color: Vec3) -> Mesh {
        let vertices = [
            Vec3::new(-0.8, -0.8, -1.0) * z[0],
            Vec3::new(0.8, -0.8, -1.0) * z[1],
            Vec3::new(0.0, 0.8, -1.0) * z[2],
        ]
        .into_iter()
        .map(|position| Vertex {
            position,
            normal: Vec3::Z,
        })
        .collect();
        Mesh {
            double_sided: false,
            vertex_rgb: None,
            normal_paint: None,
            metallic_roughness: None,
            paint: None,
            uv: Vec::new(),
            vertices,
            indices: vec![0, 1, 2],
            material: Material {
                base_color: color,
                roughness: 1.0,
                metallic: 0.0,
            },
        }
    }

    fn fixture(meshes: Vec<Mesh>) -> Generated {
        Generated {
            meshes,
            camera: Camera {
                eye: Vec3::ZERO,
                target: -Vec3::Z,
                fov_y_deg: 90.0,
            },
            light: Light {
                direction: Vec3::Z,
                color: Vec3::ONE,
                intensity: 3.0,
            },
        }
    }

    fn center(r: &mut Renderer, s: &Generated) -> u32 {
        r.render(s, &s.camera, SIZE, SIZE).unwrap()[MID]
    }

    #[test]
    fn serial_sky_replay_matches_fresh_rgb_and_depth_across_coverage_and_view_changes() {
        let left = fixture(vec![triangle([2.0; 3], Vec3::ONE)]);
        let mut right = left.clone();
        let mut left = left;
        for v in &mut left.meshes[0].vertices {
            v.position.x -= 0.6;
        }
        for v in &mut right.meshes[0].vertices {
            v.position.x += 0.6;
        }
        let mut orbit = left.camera;
        orbit.target.y = 0.2;
        let mut empty = left.clone();
        empty.meshes.clear();

        fn check(
            retained: &mut Renderer,
            scene: &Generated,
            camera: &Camera,
            [width, height]: [u32; 2],
        ) {
            let mut reference = Renderer::new();
            reference.worker_limit = 1;
            retained.render(scene, camera, width, height).unwrap();
            reference.render(scene, camera, width, height).unwrap();
            assert_eq!(retained.pixels(), reference.pixels());
            assert!(retained
                .depth
                .iter()
                .map(|&d| d.to_bits())
                .eq(reference.depth.iter().map(|&d| d.to_bits())));
        }

        let mut retained = Renderer::new();
        retained.worker_limit = 1;
        check(&mut retained, &left, &left.camera, [97, 65]);
        let before: Vec<_> = retained.depth.iter().map(|&d| d != 0.0).collect();
        let bytes = retained.memory_bytes();
        assert_eq!(
            retained.render(&left, &left.camera, 0, 65),
            Err(RenderError::Dimensions)
        );
        check(&mut retained, &right, &right.camera, [97, 65]);
        assert_eq!(retained.memory_bytes(), bytes);
        assert!(before
            .iter()
            .zip(&retained.depth)
            .any(|(&old, &new)| old && new == 0.0));
        assert!(before
            .iter()
            .zip(&retained.depth)
            .any(|(&old, &new)| !old && new != 0.0));
        check(&mut retained, &left, &orbit, [97, 65]);
        check(&mut retained, &right, &orbit, [65, 97]);
        check(&mut retained, &empty, &orbit, [65, 97]);
        check(&mut retained, &left, &orbit, [65, 97]);
        check(&mut retained, &right, &orbit, [65, 97]);

        retained.worker_limit = 6;
        check(&mut retained, &left, &orbit, [643, 365]);
        check(&mut retained, &right, &orbit, [643, 365]);
    }

    #[test]
    fn empty_scene_sky_matches_depth_backed_path_without_owning_depth() {
        let empty = crate::scene::Scene::empty().generate().unwrap();
        let mut depth_backed = empty.clone();
        // An inert mesh is a direct renderer fixture, not a native project.
        // It draws no triangles while deliberately using the populated path.
        let mut inert = triangle([2.0; 3], Vec3::ONE);
        inert.indices.clear();
        depth_backed.meshes.push(inert);
        for (width, height) in [(97, 65), (643, 365)] {
            let mut reference = Renderer::new();
            reference.worker_limit = 1;
            let expected = reference
                .render(&depth_backed, &empty.camera, width, height)
                .unwrap()
                .to_vec();
            assert!(expected.iter().any(|&v| v != expected[0]));
            assert!(reference.depth.capacity() >= (width * height) as usize);
            for workers in [1, 6] {
                let mut direct = Renderer::new();
                direct.worker_limit = workers;
                assert_eq!(
                    direct.render(&empty, &empty.camera, width, height).unwrap(),
                    expected,
                    "{width}x{height} with {workers} requested workers"
                );
                assert_eq!(
                    direct.depth.capacity(),
                    0,
                    "empty sky allocated camera depth"
                );
                assert_eq!(
                    direct.memory_bytes(),
                    direct.color.capacity() * size_of::<u32>()
                );
            }
        }
    }

    #[test]
    fn empty_scene_preserves_previous_frame_on_failure_and_reuses_capacity() {
        let mut populated = fixture(vec![triangle([2.0; 3], Vec3::ONE)]);
        let empty = fixture(Vec::new());
        let mut renderer = Renderer::new();
        let w = SIZE;
        let h = SIZE;
        let expected_sky = Renderer::new()
            .render(&empty, &empty.camera, w, h)
            .unwrap()
            .to_vec();
        let previous = renderer
            .render(&populated, &populated.camera, w, h)
            .unwrap()
            .to_vec();
        let depth_cap = renderer.depth.capacity();
        let memory = renderer.memory_bytes();
        assert_ne!(previous, expected_sky);
        assert_eq!(renderer.depth.len(), (w * h) as usize);

        assert_eq!(
            renderer.render(&empty, &empty.camera, 0, h),
            Err(RenderError::Dimensions)
        );
        let bad_camera = Camera {
            target: empty.camera.eye,
            ..empty.camera
        };
        assert_eq!(
            renderer.render(&empty, &bad_camera, w, h),
            Err(RenderError::Camera)
        );
        let mut bad_light = empty.clone();
        bad_light.light.direction = Vec3::ZERO;
        assert_eq!(
            renderer.render(&bad_light, &empty.camera, w, h),
            Err(RenderError::Light)
        );
        assert_eq!(renderer.pixels(), previous);
        assert_eq!(renderer.memory_bytes(), memory);
        assert_eq!(renderer.depth.len(), (w * h) as usize);

        assert_eq!(
            renderer.render(&empty, &empty.camera, w, h).unwrap(),
            expected_sky
        );
        assert!(
            renderer.depth.is_empty(),
            "successful empty render retained active depth"
        );
        assert_eq!(renderer.depth.capacity(), depth_cap);
        assert_eq!(renderer.memory_bytes(), memory);

        assert_eq!(
            renderer
                .render(&populated, &populated.camera, w, h)
                .unwrap(),
            previous
        );
        assert_eq!(renderer.depth.capacity(), depth_cap);
        // The same cache also handles a viewport/color and semantic change.
        populated.meshes[0].material.base_color = Vec3::X;
        assert_ne!(
            renderer
                .render(&populated, &populated.camera, w, h)
                .unwrap(),
            previous
        );
    }

    #[test]
    fn nearer_surface_wins_in_either_draw_order() {
        // At the middle pixel the tilted red surface is at z=32/11,
        // not 6.25 (affine interpolation), so the green surface is behind.
        let mut s = fixture(vec![
            triangle([1.0, 8.0, 8.0], Vec3::X),
            triangle([4.0; 3], Vec3::Y),
        ]);
        let mut r = Renderer::new();
        let rgb = center(&mut r, &s);
        assert!((rgb >> 16) > ((rgb >> 8) & 255) + 60, "{rgb:06x}");
        s.meshes.reverse();
        assert_eq!(center(&mut r, &s), rgb);
    }

    #[test]
    fn repeated_uv_perspective_weights_survive_near_clipping() {
        // For the center ray, screen weights are (1/4,1/4,1/2).
        // Correct camera-space weights favor vertex zero, not the blue pair.
        // The second fixture has a vertex before the near clipping plane.
        let image = crate::texture::make_test_image(2, 1, 3, &[255, 0, 0, 0, 0, 255]);
        for z in [[1.0, 8.0, 8.0], [0.01, 0.04, 0.04]] {
            let mut r = Renderer::new();
            let mut m = triangle(z, Vec3::ONE);
            m.uv = vec![
                Vec2::new(-1.9, 2.1),
                Vec2::new(-1.1, 2.1),
                Vec2::new(-1.1, 2.1),
            ];
            m.paint = Some(crate::texture::Paint {
                filter: crate::texture::BaseColorFilter::Nearest,
                image: image.clone(),
                alpha_factor: 0.2,
                alpha_cutoff: None,
            });
            let rendered = center(&mut r, &fixture(vec![m]));
            let red = center(&mut r, &fixture(vec![triangle(z, Vec3::X)]));
            let blue = center(&mut r, &fixture(vec![triangle(z, Vec3::Z)]));
            assert_ne!(red, blue);
            assert_eq!(rendered, red, "z={z:?}");
        }
    }

    #[test]
    fn clipped_perspective_mask_does_not_write_depth_for_holes() {
        let mut r = Renderer::new();
        let sky = center(&mut r, &fixture(Vec::new()));
        // Screen-affine weights prefer column 1 for the center. Real
        // perspective weighting prefers column 0 before and after clipping.
        for z in [[1.0, 8.0, 8.0], [0.01, 0.04, 0.04]] {
            let mut front = triangle(z, Vec3::X);
            front.uv = vec![
                Vec2::new(-1.9, 2.1),
                Vec2::new(-1.1, 2.1),
                Vec2::new(-1.1, 2.1),
            ];
            let red = center(&mut r, &fixture(vec![front.clone()]));
            for (alpha, expected) in [([255, 0], red), ([0, 255], sky)] {
                let image = crate::texture::make_test_image(
                    2,
                    1,
                    4,
                    &[255, 255, 255, alpha[0], 255, 255, 255, alpha[1]],
                );
                front.paint = Some(crate::texture::Paint {
                    filter: crate::texture::BaseColorFilter::Nearest,
                    image,
                    alpha_factor: 1.,
                    alpha_cutoff: Some(0.5),
                });
                assert_eq!(
                    center(&mut r, &fixture(vec![front.clone()])),
                    expected,
                    "z={z:?}, alpha={alpha:?}"
                );
            }
            // Isolate camera depth from the PCF footprint: at this metre
            // scale the clipped foreground fits inside a shadow-map texel.
            // Separate controls check lit receiver shadows at ample resolution.
            let back = triangle([16.; 3], Vec3::Y);
            let mut only_back = fixture(vec![back.clone()]);
            only_back.light.intensity = 0.0;
            let expected = center(&mut r, &only_back);
            let mut stacked = fixture(vec![front, back]);
            stacked.light.intensity = 0.0;
            assert_ne!(expected, sky);
            assert_eq!(center(&mut r, &stacked), expected, "z={z:?}");
        }
    }

    /// Images compare to surfaces made with explicit geometry: an absent tile
    /// literally never calls the coverage machinery. Both camera and offset
    /// receiver probes are several texels from raster/texture edges.
    mod mask_cache {
        use super::*;
        const SIZE: u32 = 161;
        const CENTERS: [(f32, f32); 4] = [(-0.5, 0.5), (0.5, 0.5), (-0.5, -0.5), (0.5, -0.5)];
        const PAINT: Vec3 = Vec3::new(0.8, 0.13, 0.04);
        fn rect([l, b, r, t]: [f32; 4], z: f32, color: Vec3) -> Mesh {
            let vertices = [[l, b], [r, b], [r, t], [l, t]].map(|[x, y]| Vertex {
                position: Vec3::new(x, y, z),
                normal: Vec3::Z,
            });
            Mesh {
                double_sided: false,
                vertex_rgb: None,
                normal_paint: None,
                metallic_roughness: None,
                paint: None,
                uv: Vec::new(),
                vertices: vertices.into(),
                indices: vec![0, 1, 2, 0, 2, 3],
                material: Material {
                    base_color: color,
                    roughness: 0.8,
                    metallic: 0.,
                },
            }
        }
        fn world(front: Vec<Mesh>) -> Generated {
            let mut s = fixture(vec![rect(
                [-4., -2.5, 4., 2.5],
                -0.8,
                Vec3::new(0.23, 0.24, 0.26),
            )]);
            s.meshes.extend(front);
            s.camera.eye = Vec3::new(0., 0., 6.);
            s.camera.target = Vec3::ZERO;
            s.camera.fov_y_deg = 48.;
            s.light.direction = Vec3::new(2.5, 0., 1.);
            s.light.intensity = 4.;
            s
        }
        fn img(a: [u8; 4]) -> crate::texture::Image {
            crate::texture::make_test_image(2, 2, 4, &a.map(|v| [255, 255, 255, v]).concat())
        }
        fn probes(rgb: &[u32]) -> [u32; 8] {
            std::array::from_fn(|i| {
                let (mut x, y) = CENTERS[i % 4];
                let mut z = 0.;
                if i >= 4 {
                    x -= 2.;
                    z = -0.8;
                }
                let half = (6. - z) * 24_f32.to_radians().tan();
                let col = (SIZE as f32 * 0.5 * (1. + x / half) - 0.5).round() as usize;
                let row = (SIZE as f32 * 0.5 * (1. - y / half) - 0.5).round() as usize;
                rgb[row * SIZE as usize + col]
            })
        }
        fn farthest(a: u32, b: u32) -> u32 {
            [0, 8, 16]
                .map(|shift| ((a >> shift) & 255).abs_diff((b >> shift) & 255))
                .into_iter()
                .max()
                .unwrap()
        }
        #[test]
        fn metallic_roughness_changes_shading_but_never_the_real_camera_or_shadow_depth() {
            let data = |v: [u8; 8]| crate::texture::make_test_image(2, 1, 4, &v);
            let mut plate = rect([-1., -1., 1., 1.], 0., PAINT);
            plate.uv = vec![Vec2::Y, Vec2::ONE, Vec2::X, Vec2::ZERO];
            let mut actual = world(vec![plate]);
            let mut renderer = Renderer::new();
            let base = renderer
                .render(&actual, &actual.camera, SIZE, SIZE)
                .unwrap()
                .to_vec();
            let depth = renderer.depth.clone();
            let shadow = renderer.shadow.depth.clone();
            let open = world(Vec::new());
            let open_rgb = Renderer::new()
                .render(&open, &open.camera, SIZE, SIZE)
                .unwrap()
                .to_vec();
            assert!(probes(&base)[4..]
                .iter()
                .zip(&probes(&open_rgb)[4..])
                .all(|(&a, &b)| farthest(a, b) > 20));
            actual.meshes[1].metallic_roughness = Some(data([255, 20, 232, 0, 1, 202, 37, 0]));
            let mut previous = probes(&base);
            for edit in 0..4 {
                let m = &mut actual.meshes[1];
                match edit {
                    1 => m.uv.iter_mut().for_each(|v| v.x += 0.5),
                    2 => m.metallic_roughness = Some(data([13, 51, 255, 0, 202, 255, 0, 255])),
                    3 => m.material.metallic = 0.8,
                    _ => {
                        m.material.metallic = 1.;
                    }
                }
                assert!(renderer.shadow.matches(
                    &actual,
                    actual.light.direction.normalize(),
                    &validate(&actual).unwrap()
                ));
                let frame = renderer
                    .render(&actual, &actual.camera, SIZE, SIZE)
                    .unwrap()
                    .to_vec();
                let samples = probes(&frame);
                assert_ne!(samples[..4], previous[..4], "unchanged BRDF at edit {edit}");
                assert_eq!(
                    samples[4..],
                    previous[4..],
                    "unexpected true receiver change at edit {edit}"
                );
                assert_eq!(renderer.depth, depth);
                assert_eq!(renderer.shadow.depth, shadow);
                renderer.invalidate_shadows();
                assert_eq!(
                    renderer
                        .render(&actual, &actual.camera, SIZE, SIZE)
                        .unwrap(),
                    frame
                );
                previous = samples;
            }
        }

        #[test]
        fn attached_normal_changes_accepted_camera_pixels_but_not_masked_shadow_cache() {
            let shared = crate::texture::make_test_image(
                2,
                2,
                4,
                &[
                    255, 128, 210, 255, 62, 102, 213, 254, 209, 132, 196, 0, 212, 155, 198, 128,
                ],
            );
            let mut plate = rect([-1., -1., 1., 1.], 0., PAINT);
            plate.uv = vec![Vec2::Y, Vec2::ONE, Vec2::X, Vec2::ZERO];
            plate.paint = Some(crate::texture::Paint {
                filter: crate::texture::BaseColorFilter::Nearest,
                image: shared.clone(),
                alpha_factor: 0.5,
                alpha_cutoff: Some(0.5),
            });
            let mut actual = world(vec![plate]);
            let sun = actual.light.direction.normalize();
            let mut r = Renderer::new();
            let baseline = r
                .render(&actual, &actual.camera, SIZE, SIZE)
                .unwrap()
                .to_vec();
            let cam_depth = r.depth.clone();
            let depth = r.shadow.depth.clone();
            actual.meshes[1].normal_paint = Some(Box::new(texture::NormalPaint {
                image: shared.clone(),
                scale: tangent::Scale::new(0.65).unwrap(),
                tangents: vec![Vec3::X.extend(1.); 4].into(),
            }));
            assert!(r.shadow.matches(&actual, sun, &validate(&actual).unwrap()));
            let first = r
                .render(&actual, &actual.camera, SIZE, SIZE)
                .unwrap()
                .to_vec();
            assert_ne!(probes(&first)[0], probes(&baseline)[0]);
            assert_eq!(probes(&first)[1..], probes(&baseline)[1..]);
            assert_eq!(r.depth, cam_depth);
            assert_eq!(r.shadow.depth, depth);
            let mut duplicate = actual.clone();
            let alias_bytes = duplicate.memory_bytes();
            duplicate.meshes[1].normal_paint.as_mut().unwrap().image =
                texture::Image::new(shared.bytes().to_vec()).unwrap();
            assert_eq!(
                r.render(&duplicate, &duplicate.camera, SIZE, SIZE).unwrap(),
                first
            );
            assert_eq!(
                duplicate.memory_bytes(),
                alias_bytes + shared.retained_bytes()
            );

            let n = actual.meshes[1].normal_paint.as_mut().unwrap();
            n.image = crate::texture::make_test_image(1, 1, 4, &[0, 128, 240, 255]);
            n.scale = tangent::Scale::new(1.0).unwrap();
            assert!(r.shadow.matches(&actual, sun, &validate(&actual).unwrap()));
            let second = r
                .render(&actual, &actual.camera, SIZE, SIZE)
                .unwrap()
                .to_vec();
            assert_ne!(probes(&first)[0], probes(&second)[0]);
            assert_eq!(probes(&first)[1..], probes(&second)[1..]);
            assert_eq!(r.depth, cam_depth);
            assert_eq!(r.shadow.depth, depth);

            actual.meshes[1].paint.as_mut().unwrap().alpha_cutoff = Some(0.49);
            assert!(!r.shadow.matches(&actual, sun, &validate(&actual).unwrap()));
            let lo = r
                .render(&actual, &actual.camera, SIZE, SIZE)
                .unwrap()
                .to_vec();
            assert_ne!(probes(&lo)[4..], probes(&second)[4..]);
            actual.meshes[1].uv.iter_mut().for_each(|uv| uv.y += 0.5);
            assert!(!r.shadow.matches(&actual, sun, &validate(&actual).unwrap()));
            let flipped = r
                .render(&actual, &actual.camera, SIZE, SIZE)
                .unwrap()
                .to_vec();
            assert_ne!(probes(&flipped)[4..], probes(&lo)[4..]);
            r.invalidate_shadows();
            assert_eq!(
                r.render(&actual, &actual.camera, SIZE, SIZE).unwrap(),
                flipped
            );
        }

        #[test]
        fn cpu_raster_composes_all_three_png_roles_only_after_the_real_mask_cutout() {
            let color = |alternate| {
                let a = if alternate {
                    [45, 193, 239, 255]
                } else {
                    [212, 152, 205, 255]
                };
                let b = if alternate {
                    [225, 125, 53, 255]
                } else {
                    [56, 103, 221, 255]
                };
                crate::texture::make_test_image(
                    2,
                    2,
                    4,
                    &[a, [100, 153, 222, 0], [161, 171, 209, 0], b].concat(),
                )
            };
            let mut plate = rect([-1., -1., 1., 1.], 0., PAINT);
            plate.material.roughness = 0.6;
            plate.material.metallic = 0.85;
            plate.uv = vec![Vec2::Y, Vec2::ONE, Vec2::X, Vec2::ZERO];
            plate.paint = Some(texture::Paint {
                filter: texture::BaseColorFilter::Nearest,
                image: color(false),
                alpha_factor: 1.0,
                alpha_cutoff: Some(0.5),
            });
            let mut scene = world(vec![plate]);
            let mut renderer = Renderer::new();
            let raster = |r: &mut Renderer, s: &Generated| {
                r.render(s, &s.camera, SIZE, SIZE).unwrap().to_vec()
            };
            let control = raster(&mut renderer, &scene);
            let expected_depth = renderer.depth.clone();
            let expected_shadow = renderer.shadow.depth.clone();
            let open = world(Vec::new());
            let open_rgb = raster(&mut Renderer::new(), &open);
            for i in [1, 2, 5, 6] {
                assert_eq!(probes(&control)[i], probes(&open_rgb)[i], "hole {i}");
            }
            assert_ne!(
                probes(&control)[4],
                probes(&open_rgb)[4],
                "opaque blocker must cast a shadow"
            );

            scene.meshes[1].normal_paint = Some(Box::new(texture::NormalPaint {
                image: crate::texture::make_test_image(1, 1, 3, &[205, 164, 231]),
                scale: tangent::Scale::new(0.8).unwrap(),
                tangents: vec![Vec3::X.extend(-1.0); 4].into(),
            }));
            scene.meshes[1].metallic_roughness =
                Some(crate::texture::make_test_image(1, 1, 4, &[255, 139, 32, 0]));
            let full = raster(&mut renderer, &scene);
            assert_eq!(
                expected_depth, renderer.depth,
                "composite camera hit/depth changed"
            );
            assert_eq!(
                expected_shadow, renderer.shadow.depth,
                "composite shadow hit/depth changed"
            );
            let full_samples = probes(&full);
            for i in [1, 2, 4, 5, 6, 7] {
                assert_eq!(full_samples[i], probes(&control)[i], "hole/receiver {i}");
            }

            let mut without_normal = scene.clone();
            without_normal.meshes[1].normal_paint = None;
            let mut without_mr = scene.clone();
            without_mr.meshes[1].metallic_roughness = None;
            let mut rgb_only = scene.clone();
            rgb_only.meshes[1].paint.as_mut().unwrap().image = color(true);
            for (name, variant) in [
                ("normal", without_normal),
                ("MR", without_mr),
                ("tint", rgb_only),
            ] {
                let changed = probes(&raster(&mut renderer, &variant));
                assert!(
                    [0, 3].into_iter().any(|i| changed[i] != full_samples[i]),
                    "{name} was ignored"
                );
                for i in [1, 2, 4, 5, 6, 7] {
                    assert_eq!(
                        changed[i], full_samples[i],
                        "{name} touched a hole/receiver {i}"
                    );
                }
                assert_eq!(renderer.depth, expected_depth);
                assert_eq!(renderer.shadow.depth, expected_shadow);
            }
        }

        #[test]
        fn mask_alpha_factor_cutoff_uv_and_image_refresh_real_cached_shadows() {
            let mut plate = rect([-1., -1., 1., 1.], 0., PAINT);
            plate.uv = vec![Vec2::Y, Vec2::ONE, Vec2::X, Vec2::ZERO];
            plate.paint = Some(crate::texture::Paint {
                filter: crate::texture::BaseColorFilter::Nearest,
                image: img([255, 254, 0, 128]),
                alpha_factor: 0.5,
                alpha_cutoff: Some(0.5),
            });
            let mut actual = world(vec![plate]);
            let mut renderer = Renderer::new();
            let mut previous = None;
            for (edit, bits) in [
                ("initial", [true, false, false, false]),
                ("cutoff", [true, true, false, false]),
                ("factor", [true, true, false, true]),
                ("uv", [true, true, true, false]),
                ("image", [true, false, true, true]),
                ("opaque", [true, true, true, true]),
            ] {
                match edit {
                    "cutoff" => actual.meshes[1].paint.as_mut().unwrap().alpha_cutoff = Some(0.3),
                    "factor" => actual.meshes[1].paint.as_mut().unwrap().alpha_factor = 1.,
                    "uv" => actual.meshes[1].uv.iter_mut().for_each(|u| u.x += 0.5),
                    "image" => {
                        actual.meshes[1].paint.as_mut().unwrap().image = img([0, 255, 128, 255])
                    }
                    "opaque" => actual.meshes[1].paint.as_mut().unwrap().alpha_cutoff = None,
                    _ => {}
                }
                let warm = renderer
                    .render(&actual, &actual.camera, SIZE, SIZE)
                    .unwrap()
                    .to_vec();
                let lp = probes(&warm);
                if let Some(old) = previous {
                    assert_ne!(lp[4..], old, "receiver shadow failed to change: {edit}");
                }
                previous = Some(lp[4..].to_vec());
                assert_eq!(
                    &warm,
                    renderer
                        .render(&actual, &actual.camera, SIZE, SIZE)
                        .unwrap()
                );
                renderer.invalidate_shadows();
                assert_eq!(
                    &warm,
                    renderer
                        .render(&actual, &actual.camera, SIZE, SIZE)
                        .unwrap(),
                    "a warm draw reused a stale mask after {edit}"
                );
                let reference = world(
                    CENTERS
                        .into_iter()
                        .zip(bits)
                        .filter(|(_, keep)| *keep)
                        .map(|((x, y), _)| rect([x - 0.5, y - 0.5, x + 0.5, y + 0.5], 0., PAINT))
                        .collect(),
                );
                let oracle = probes(
                    Renderer::new()
                        .render(&reference, &reference.camera, SIZE, SIZE)
                        .unwrap(),
                );
                assert!(
                    lp.into_iter().zip(oracle).all(|(a, r)| farthest(a, r) <= 3),
                    "{edit}: {lp:?} vs {oracle:?}"
                );
            }
        }
    }

    #[test]
    fn authored_double_sided_flips_only_the_clipped_backface_shading_normal() {
        let equal_bits = |a: &[f32], b: &[f32]| {
            a.iter()
                .map(|d| d.to_bits())
                .eq(b.iter().map(|d| d.to_bits()))
        };
        let turn = |v: Vec3| Vec3::new(v.z, v.y, -v.x);
        let rgb = [
            Vec3::new(0.9, 0.1, 0.3),
            Vec3::new(0.2, 0.8, 0.1),
            Vec3::new(0.3, 0.25, 0.85),
        ];
        // Includes varying authored normals, real near-plane quad split, an
        // orthogonal camera basis, and a back whose authored normals point
        // toward the eye (the winding, not an N dot V heuristic, decides).
        for (z, back, rotated, colored, opposing_normals) in [
            ([1., 1.7, 2.], false, false, false, false),
            ([1., 1.7, 2.], true, false, false, false),
            ([0.010, 0.20, 0.20], true, false, true, true),
            ([0.010, 0.20, 0.20], false, true, true, true),
            ([1., 1.7, 2.], true, true, true, true),
        ] {
            let mut s = fixture(vec![triangle(z, Vec3::new(0.72, 0.49, 0.24))]);
            let m = &mut s.meshes[0];
            m.material.roughness = 0.75;
            m.material.metallic = 0.10;
            m.double_sided = true;
            if back {
                m.indices.swap(1, 2);
            }
            if colored {
                m.vertex_rgb = Some(std::sync::Arc::new(rgb.to_vec()));
            }
            for (v, n) in m.vertices.iter_mut().zip([
                Vec3::new(0., 0.6, 0.8),
                Vec3::new(-0.6, 0., 0.8),
                Vec3::new(0.48, -0.36, 0.8),
            ]) {
                v.normal = if back && !opposing_normals { -n } else { n };
                if rotated {
                    v.position = turn(v.position);
                    v.normal = turn(v.normal);
                }
            }
            if rotated {
                s.camera.target = turn(s.camera.target);
                s.light.direction = turn(s.light.direction);
            }
            let view = View::new(&s.camera, [SIZE as usize; 2]).unwrap();
            let triangle = [0, 1, 2].map(|i| {
                view.project(s.meshes[0].vertices[s.meshes[0].indices[i] as usize].position)
            });
            let mask = triangle.iter().fold(0, |mask, p| mask | p.outside);
            if z[0] < NEAR {
                assert_eq!(mask, 1, "the only clip is at the near plane");
                let mut pieces = 0;
                clip(
                    triangle.map(|p| ClipVertex {
                        point: p.point,
                        normal: Vec3::Z,
                        uv: DVec2::ZERO,
                    }),
                    mask,
                    |_| pieces += 1,
                );
                assert_eq!(
                    pieces, 2,
                    "the camera clips to a quad and rasterizes both subfaces"
                );
            }
            let mut oracle = s.clone();
            oracle.meshes[0].double_sided = false;
            if back {
                for v in &mut oracle.meshes[0].vertices {
                    v.normal = -v.normal;
                }
            }
            let mut old = s.clone();
            old.meshes[0].double_sided = false;
            let (mut candidate, mut expected, mut unflagged) =
                (Renderer::new(), Renderer::new(), Renderer::new());
            let actual_rgb = center(&mut candidate, &s);
            let oracle_rgb = center(&mut expected, &oracle);
            let unflagged_rgb = center(&mut unflagged, &old);
            assert!(
                candidate.depth[MID] > 0.0,
                "oracle and candidate actually see the face"
            );
            assert!(
                candidate.shadow.depth.iter().any(|d| d.is_finite()),
                "opaque face casts"
            );
            assert_eq!(
                actual_rgb, oracle_rgb,
                "{z:?} back={back} rotated={rotated}"
            );
            if back {
                assert_ne!(
                    actual_rgb, unflagged_rgb,
                    "the old back-face normals demonstrably differ"
                );
            } else {
                assert_eq!(
                    candidate.color, unflagged.color,
                    "front shading is untouched"
                );
            }
            assert!(
                equal_bits(&candidate.depth, &unflagged.depth),
                "raw camera depth including clipped edges"
            );
            assert!(
                equal_bits(&candidate.shadow.depth, &unflagged.shadow.depth),
                "raw shadow depth unchanged"
            );
            assert!(
                candidate
                    .shadow
                    .matches(&old, candidate.shadow.sun, &validate(&old).unwrap()),
                "the old flag shares the exact opaque caster and can retain the shadow cache"
            );
        }
    }

    #[test]
    fn sidedness_does_not_make_edge_on_geometry_fill_a_camera_pixel() {
        let mut scene = fixture(vec![triangle([1., 1.5, 2.], Vec3::ONE)]);
        for v in &mut scene.meshes[0].vertices {
            v.position.x = 0.;
        }
        let [a, b, c] = [0, 1, 2].map(|i| scene.meshes[0].vertices[i].position);
        assert!(
            (b - a).cross(c - a).length_squared() > 0.1,
            "world triangle is not degenerate"
        );
        scene.meshes[0].double_sided = true;
        let mut r = Renderer::new();
        let _ = center(&mut r, &scene);
        assert!(
            r.depth.iter().all(|d| *d == 0.),
            "edge-on projection has no filled depth"
        );
        scene.meshes[0].double_sided = false;
        let mut old = Renderer::new();
        let _ = center(&mut old, &scene);
        assert_eq!(r.color, old.color);
    }

    #[test]
    fn authored_vertex_rgb_is_linear_perspective_correct_without_changing_depth() {
        let color = [
            Vec3::new(0.9, 0.1, 0.2),
            Vec3::new(0.05, 0.8, 0.2),
            Vec3::new(0.2, 0.3, 0.85),
        ];
        let base = Vec3::new(0.875, 0.75, 0.625);
        let equal_bits = |a: &[f32], b: &[f32]| {
            a.iter()
                .map(|d| d.to_bits())
                .eq(b.iter().map(|d| d.to_bits()))
        };
        let distance = |a: u32, b: u32| {
            [0, 8, 16]
                .into_iter()
                .map(|i| ((a >> i) & 255).abs_diff((b >> i) & 255))
                .max()
                .unwrap()
        };
        // Same known screen triangle and center weights (1/4, 1/4, 1/2)
        // for distinct camera distances. Case two really crosses the near
        // plane but the test pixel is still inside the remaining polygon.
        for z in [[1., 8., 8.], [0.010, 0.20, 0.20]] {
            let mut s = fixture(vec![triangle(z, base)]);
            s.meshes[0].material.roughness = 0.65;
            s.meshes[0].material.metallic = 0.125;
            s.meshes[0].vertex_rgb = Some(std::sync::Arc::new(color.to_vec()));
            let independent = |weights: [f64; 3]| {
                let t: f64 = weights.iter().sum();
                (color[0].as_dvec3() * weights[0]
                    + color[1].as_dvec3() * weights[1]
                    + color[2].as_dvec3() * weights[2])
                    / t
            };
            let screen = [0.25, 0.25, 0.50];
            let perspective = independent([0, 1, 2].map(|i| screen[i] / f64::from(z[i])));
            let mut expected = s.clone();
            expected.meshes[0].vertex_rgb = None;
            expected.meshes[0].material.base_color = base * perspective.as_vec3();
            let mut target = Renderer::new();
            let actual_rgb = center(&mut target, &s);
            let mut reference = Renderer::new();
            let oracle_rgb = center(&mut reference, &expected);
            assert!(target.depth[MID] > 0.0);
            assert!(
                distance(actual_rgb, oracle_rgb) <= 1,
                "{z:?}: {actual_rgb:06x} vs {oracle_rgb:06x}"
            );
            assert!(
                equal_bits(&target.depth, &reference.depth),
                "raw camera reciprocal-depth bits"
            );
            assert!(
                equal_bits(&target.shadow.depth, &reference.shadow.depth),
                "raw shadow-depth bits"
            );
            expected.meshes[0].material.base_color = base * independent(screen).as_vec3();
            assert!(
                distance(actual_rgb, center(&mut reference, &expected)) > 12,
                "not affine"
            );
            expected.meshes[0].material.base_color = base;
            assert!(
                distance(actual_rgb, center(&mut reference, &expected)) > 12,
                "not ignored"
            );
        }
    }

    #[test]
    fn vertex_normals_use_perspective_weights() {
        let mut s = fixture(vec![triangle([1.0, 8.0, 8.0], Vec3::ONE)]);
        s.meshes[0].vertices[1].normal = Vec3::X;
        s.meshes[0].vertices[2].normal = Vec3::X;
        let mut r = Renderer::new();
        let smooth = center(&mut r, &s);
        assert!((smooth & 255) > 190, "{smooth:06x}");
        // Screen weights (.25, .25, .50) times reciprocal depths (1,1/8,1/8).
        let expected = Vec3::new(3.0, 0.0, 8.0).normalize();
        for v in &mut s.meshes[0].vertices {
            v.normal = expected;
        }
        let flat = center(&mut r, &s);
        for shift in [0, 8, 16] {
            assert!(((smooth >> shift) & 255u32).abs_diff((flat >> shift) & 255) <= 1);
        }
    }

    #[test]
    fn clip_crossing_faces_but_reject_behind_eye_and_inside_near_plane() {
        let mut r = Renderer::new();
        let mut s = fixture(Vec::new());
        let sky = center(&mut r, &s);
        s.meshes.push(triangle([-0.5; 3], Vec3::X));
        s.meshes.push(triangle([0.001; 3], Vec3::X));
        assert_eq!(center(&mut r, &s), sky);
        let mut crossing = triangle([1.0; 3], Vec3::X);
        crossing.vertices[2].position.z = 0.1;
        s.meshes.push(crossing);
        let rgb = center(&mut r, &s);
        assert_ne!(rgb, sky);
        assert!((rgb >> 16) > (rgb & 255) + 60);
    }

    #[test]
    fn off_camera_blocker_casts_shadow_and_in_place_edits_refresh_it() {
        let mut s = fixture(vec![triangle([4.0; 3], Vec3::ONE)]);
        s.light.direction = Vec3::new(1.5, 0.0, 1.0).normalize();
        let mut r = Renderer::new();
        let lit = center(&mut r, &s);
        let mut blocker = triangle([2.0; 3], Vec3::X);
        for v in &mut blocker.vertices {
            v.position.x = 3.0 + 0.3 * v.position.x;
            v.position.y *= 0.3;
        }
        s.meshes.push(blocker);
        let shadow = center(&mut r, &s);
        assert!(
            (shadow & 255) + 20 < (lit & 255),
            "{shadow:06x} vs {lit:06x}"
        );
        let bytes = r.memory_bytes();
        assert_eq!(center(&mut r, &s), shadow);
        r.invalidate_shadows();
        assert_eq!(center(&mut r, &s), shadow);
        assert_eq!(bytes, r.memory_bytes());
        for v in &mut s.meshes[1].vertices {
            v.position.x += 2.0;
        }
        assert_eq!(center(&mut r, &s), lit);
        assert_eq!(r.pixels()[MID], lit);
    }

    fn assert_camera_mesh_reject_parity(actual: &Renderer, per_face: &Renderer) {
        let equal_bits = |a: &[f32], b: &[f32]| {
            a.iter()
                .map(|d| d.to_bits())
                .eq(b.iter().map(|d| d.to_bits()))
        };
        assert_eq!(actual.pixels(), per_face.pixels());
        assert!(equal_bits(&actual.depth, &per_face.depth), "camera depth");
        assert!(
            equal_bits(&actual.shadow.depth, &per_face.shadow.depth),
            "shadow depth"
        );
    }

    #[test]
    fn camera_mesh_reject_avoids_whole_offscreen_caster_but_keeps_its_shadow() {
        let mut scene = fixture(vec![triangle([4.; 3], Vec3::ONE)]);
        scene.light.direction = Vec3::new(1.5, 0., 1.).normalize();
        let lit = center(&mut Renderer::new(), &scene);
        let mut blocker = triangle([2.; 3], Vec3::X);
        for v in &mut blocker.vertices {
            v.position.x = 3. + 0.3 * v.position.x;
            v.position.y *= 0.3;
        }
        // Each face is actually submitted to the per-face baseline. Repeat
        // this harmless opaque triangle to make the exact work visible.
        blocker.indices = [0, 1, 2].repeat(64);
        scene.meshes.push(blocker);
        let mut actual = Renderer::new();
        let mut per_face = Renderer::new();
        actual.set_camera_mesh_reject(true);
        per_face.set_camera_mesh_reject(false);
        for _ in 0..2 {
            let shaded = center(&mut actual, &scene);
            center(&mut per_face, &scene);
            assert!(
                (shaded & 255) + 20 < (lit & 255),
                "offscreen shadow disappeared"
            );
            assert_eq!(actual.camera_mesh_rejects(), (1, 64));
            assert_eq!(per_face.camera_mesh_rejects(), (0, 0));
            assert_camera_mesh_reject_parity(&actual, &per_face);
        }
    }

    #[test]
    fn camera_mesh_reject_is_strict_and_keeps_intersections_in_serial_and_row_bands() {
        for (size, workers) in [(65, 1), (385, 6)] {
            // 385² supplies two row bands even though this fixture is tiny.
            let mut scene = fixture(Vec::new());
            let fixed = scene.camera;
            let view = View::new(&fixed, [size as usize; 2]).unwrap();
            let translate = |offset: Vec3| {
                let mut m = triangle([1.; 3], Vec3::X);
                for v in &mut m.vertices {
                    v.position += offset;
                }
                m
            };
            let outside = [
                triangle([NEAR * 0.5; 3], Vec3::ONE),
                translate(Vec3::NEG_X * 4.),
                translate(Vec3::X * 4.),
                translate(Vec3::Y * 4.),
                translate(Vec3::NEG_Y * 4.),
            ];
            let common = |m: &Mesh| {
                m.vertices
                    .iter()
                    .fold(0x1f, |mask, v| mask & view.project(v.position).outside)
            };
            for (i, m) in outside.iter().enumerate() {
                assert_eq!(common(m), 1 << i, "fixture must isolate plane {i}");
            }
            let mut side = triangle([1.; 3], Vec3::ONE);
            // At x=1 and z=-x_axis.x the positive x plane is exact in f32.
            // Only a boundary point survives; the strict common bit is 0.
            let z = -view.x_axis.x;
            for (v, p) in side.vertices.iter_mut().zip([
                Vec3::new(1., 0., z),
                Vec3::new(1.25, -0.5, z),
                Vec3::new(1.5, 0.5, z),
            ]) {
                v.position = p;
            }
            let mut near_edge = triangle([NEAR * 0.5; 3], Vec3::ONE);
            near_edge.vertices[0].position = Vec3::new(0., 0., -NEAR);
            assert_eq!(common(&side), 0);
            assert_eq!(common(&near_edge), 0);

            let mut actual = Renderer::new();
            let mut per_face = Renderer::new();
            actual.worker_limit = workers;
            per_face.worker_limit = workers;
            actual.set_camera_mesh_reject(true);
            per_face.set_camera_mesh_reject(false);
            scene.meshes = vec![side, near_edge];
            actual.render(&scene, &fixed, size, size).unwrap();
            per_face.render(&scene, &fixed, size, size).unwrap();
            assert_eq!(actual.camera_mesh_rejects(), (0, 0));
            assert_camera_mesh_reject_parity(&actual, &per_face);

            scene.meshes.extend(outside);
            let mut spans = triangle([2.; 3], Vec3::X);
            for (v, p) in spans.vertices.iter_mut().zip([
                Vec3::new(-3.5, -0.5, -2.),
                Vec3::new(3.5, -0.5, -2.),
                Vec3::new(0., 3.5, -2.),
            ]) {
                v.position = p;
            }
            assert!(spans
                .vertices
                .iter()
                .all(|v| view.project(v.position).outside != 0));
            assert_eq!(common(&spans), 0);
            let clipped = triangle([NEAR * 0.5, 1., 1.], Vec3::Y);
            assert_ne!(view.project(clipped.vertices[0].position).outside & 1, 0);
            assert_eq!(common(&clipped), 0);
            scene.meshes.extend([spans, clipped]);

            let shift = Vec3::X * 3.5;
            let moved = Camera {
                eye: fixed.eye + shift,
                target: fixed.target + shift,
                ..fixed
            };
            for cam in [fixed, moved, fixed] {
                actual.render(&scene, &cam, size, size).unwrap();
                per_face.render(&scene, &cam, size, size).unwrap();
                assert_camera_mesh_reject_parity(&actual, &per_face);
                if cam.eye == fixed.eye {
                    assert_eq!(actual.camera_mesh_rejects(), (5, 5));
                    assert!(
                        actual.depth.iter().any(|&d| d > 1.),
                        "near-clipped face must be visible"
                    );
                    assert!(actual.depth.contains(&0.5), "spanning face must be visible");
                    let middle = (size as usize / 2, size as usize / 2);
                    let hit = actual
                        .probe_triangle(&scene, &cam, (size, size), middle)
                        .unwrap();
                    assert!(hit.is_some());
                    assert_eq!(
                        hit,
                        per_face
                            .probe_triangle(&scene, &cam, (size, size), middle)
                            .unwrap()
                    );
                }
            }
        }
    }

    #[test]
    fn camera_mesh_reject_does_not_exempt_an_offscreen_mesh_from_validation() {
        let visible = triangle([2.; 3], Vec3::Y);
        let mut hidden = triangle([2.; 3], Vec3::X);
        for v in &mut hidden.vertices {
            v.position.x += 8.;
        }
        let mut scene = fixture(vec![visible, hidden]);
        let mut actual = Renderer::new();
        let mut per_face = Renderer::new();
        actual.set_camera_mesh_reject(true);
        per_face.set_camera_mesh_reject(false);
        center(&mut actual, &scene);
        center(&mut per_face, &scene);
        assert_eq!(actual.camera_mesh_rejects(), (1, 1));
        assert_camera_mesh_reject_parity(&actual, &per_face);
        let retained_bytes = actual.memory_bytes();
        let mesh = &mut scene.meshes[1];
        mesh.indices[2] = mesh.vertices.len() as u32;
        assert_eq!(
            actual.render(&scene, &scene.camera, SIZE, SIZE),
            Err(RenderError::Geometry)
        );
        assert_camera_mesh_reject_parity(&actual, &per_face);
        scene.meshes[1].indices[2] = 2;
        scene.meshes[1].vertices[2].normal.x = f32::NAN;
        assert_eq!(
            actual.render(&scene, &scene.camera, SIZE, SIZE),
            Err(RenderError::Geometry)
        );
        assert_camera_mesh_reject_parity(&actual, &per_face);
        assert_eq!(actual.camera_mesh_rejects(), (1, 1));
        assert_eq!(actual.memory_bytes(), retained_bytes);
    }

    #[test]
    fn lower_roughness_concentrates_a_metal_highlight() {
        let mut s = fixture(vec![triangle([1.5; 3], Vec3::splat(0.18))]);
        s.meshes[0].material.metallic = 1.0;
        let mut r = Renderer::new();
        let rough = center(&mut r, &s);
        s.meshes[0].material.roughness = 0.18;
        let smooth = center(&mut r, &s);
        assert!((smooth & 255) > (rough & 255) + 40);
    }

    #[test]
    fn rejected_input_does_not_allocate_or_replace_the_last_good_frame() {
        let mut r = Renderer::new();
        let mut s = fixture(vec![triangle([2.0; 3], Vec3::Y)]);
        let ok = center(&mut r, &s);
        let bytes = r.memory_bytes();
        for (w, h) in [(0, 65), (4096, 4096), (u32::MAX, 1)] {
            assert!(r.render(&s, &s.camera, w, h).is_err());
        }
        s.meshes[0].indices[1] = 3;
        assert!(r.render(&s, &s.camera, SIZE, SIZE).is_err());
        s.meshes[0].indices[1] = 1;
        s.camera.target = s.camera.eye;
        assert!(r.render(&s, &s.camera, SIZE, SIZE).is_err());
        assert_eq!(r.memory_bytes(), bytes);
        assert_eq!(r.pixels()[MID], ok);
    }
    #[test]
    fn smooth_crease_does_not_shadow_itself_under_an_overhead_sun() {
        let mut s = fixture(vec![triangle([2.0; 3], Vec3::ONE)]);
        let mut r = Renderer::new();
        let flat = center(&mut r, &s);
        // The two faces meet at the middle pixel. Neither can block a ray
        // along +Z, but the shadow filter straddles the shallow crease.
        s.meshes[0].vertices = [
            Vec3::new(0.0, -1.0, -2.0),
            Vec3::new(0.0, 1.0, -2.0),
            Vec3::new(-1.0, 0.0, -1.7),
            Vec3::new(1.0, 0.0, -1.7),
        ]
        .into_iter()
        .map(|position| Vertex {
            position,
            normal: Vec3::Z,
        })
        .collect();
        s.meshes[0].indices = vec![0, 1, 2, 1, 0, 3];
        assert_eq!(center(&mut r, &s), flat);
    }

    #[test]
    fn stable_smaller_viewport_reclaims_frame_storage_without_changing_pixels() {
        let scene = fixture(vec![triangle([2.0; 3], Vec3::Y)]);
        let (big_w, big_h) = (1280, 720);
        let (small_w, small_h) = (320, 180);
        let big = (big_w * big_h) as usize;
        let small = (small_w * small_h) as usize;
        let mut r = Renderer::new();
        r.render(&scene, &scene.camera, big_w, big_h).unwrap();
        let first = r
            .render(&scene, &scene.camera, small_w, small_h)
            .unwrap()
            .to_vec();
        let before = r.memory_bytes();
        let buffers_before = (r.color.capacity() + r.depth.capacity()) * size_of::<u32>();
        assert!(buffers_before >= 8 * big);

        // A drag-scale frame in a still-large native viewport is not a resize.
        assert!(!r.trim_viewport_buffers(big));
        assert_eq!(r.memory_bytes(), before);
        assert!(r.render(&scene, &scene.camera, 0, small_h).is_err());
        assert_eq!(r.memory_bytes(), before);
        assert_eq!(r.pixels(), first);

        // The native viewport is now known small and stable.
        assert!(
            r.trim_viewport_buffers(small),
            "obsolete frame allocations were retained"
        );
        let after = r.memory_bytes();
        let buffers_after = (r.color.capacity() + r.depth.capacity()) * size_of::<u32>();
        assert_eq!(before - after, buffers_before - buffers_after);
        assert!(buffers_after <= 8 * (small + small / 4));
        assert_eq!(r.pixels(), first);
        assert!(r.render(&scene, &scene.camera, u32::MAX, small_h).is_err());
        assert_eq!(r.memory_bytes(), after);
        assert_eq!(r.pixels(), first);
        assert_eq!(
            r.render(&scene, &scene.camera, small_w, small_h).unwrap(),
            first
        );
        assert!(!r.trim_viewport_buffers(small));

        // The next large view can be drawn normally: reclamation is reversible.
        assert_eq!(
            r.render(&scene, &scene.camera, big_w, big_h).unwrap(),
            Renderer::new()
                .render(&scene, &scene.camera, big_w, big_h)
                .unwrap()
        );
        eprintln!("viewport Vec capacities in bytes: {buffers_before} -> {buffers_after}");
    }

    #[test]
    fn cached_and_rebuilt_demo_images_are_bit_identical() {
        let s = crate::scene::Scene::demo().generate().unwrap();
        let mut r = Renderer::new();
        r.worker_limit = 6;
        let first = r.render(&s, &s.camera, 513, 289).unwrap().to_vec();
        let bytes = r.memory_bytes();
        r.worker_limit = 1;
        assert!(r.render(&s, &s.camera, 513, 289).unwrap() == first);
        r.worker_limit = 6;
        r.invalidate_shadows();
        assert!(r.render(&s, &s.camera, 513, 289).unwrap() == first);
        assert_eq!(r.memory_bytes(), bytes);
    }
    #[test]
    fn shadows_on_small_objects_are_invariant_to_a_large_translation() {
        let mut m = triangle([1.0; 3], Vec3::splat(0.7));
        m.vertices = [(-1.0, -1.0), (-1.0, 1.0), (1.0, 1.0), (1.0, -1.0)]
            .into_iter()
            .map(|(x, z)| Vertex {
                position: Vec3::new(x, 0.0, z) * 0.0625,
                normal: Vec3::Y,
            })
            .collect();
        m.indices = vec![0, 1, 2, 0, 2, 3];
        let mut s = fixture(vec![m]);
        s.camera = Camera {
            eye: Vec3::new(0.0, 0.125, 0.25),
            target: Vec3::ZERO,
            fov_y_deg: 25.0,
        };
        s.light.direction = Vec3::new(-0.52, 0.82, 0.62);
        s.light.intensity = 4.0;
        let mut r = Renderer::new();
        let origin = r.render(&s, &s.camera, 256, 256).unwrap().to_vec();
        let offset = Vec3::splat(4096.0);
        for v in &mut s.meshes[0].vertices {
            v.position += offset;
        }
        s.camera.eye += offset;
        s.camera.target += offset;
        let moved = r.render(&s, &s.camera, 256, 256).unwrap();
        assert!(origin == moved);
    }

    #[test]
    fn near_vertical_valid_views_keep_the_same_horizontal_axis() {
        for z in [0.045, 0.044] {
            let camera = Camera {
                eye: Vec3::new(0.0, 10.0, z),
                target: Vec3::ZERO,
                fov_y_deg: 40.0,
            };
            let view = View::new(&camera, [100; 2]).unwrap();
            assert!(view.project(Vec3::X).point.x > 0.0);
        }
    }
}

#[cfg(test)]
#[path = "sided_mask_depth_tests.rs"]
mod sided_mask_depth_tests;
