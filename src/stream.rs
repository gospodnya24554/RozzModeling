//! Camera-driven procedural terrain with a one-request mailbox.
//!
//! Only camera/LOD parameters and optional installed tile keys cross to the
//! worker. A new demand supersedes queued and in-flight work; the caller keeps
//! its last complete window until the newest generation can be installed.
use crate::scene::{
    Camera, Generated, Geometry, Mesh, Object, Placement, SceneError, Terrain, TerrainCache,
    Vertex, MAX_MESHES, MAX_TRIANGLES, MAX_VERTICES,
};
use glam::Vec3;
use serde::Serialize;
use std::{
    collections::VecDeque,
    mem::size_of,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Condvar, Mutex,
    },
    thread::{self, JoinHandle},
    time::Instant,
};

const MAX_RADIUS: i32 = 2;
const MAX_WINDOW_TILES: usize = ((2 * MAX_RADIUS + 1) * (2 * MAX_RADIUS + 1)) as usize;
const MESH_CACHE_BYTES: usize = 8 * 1024 * 1024;
const MESH_CACHE_ENTRIES: usize = 64;
const WORLD_EDGE: f32 = 8192.;

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct StreamStats {
    pub center: [i32; 2],
    pub dimensions: [usize; 2],
    pub chunks: usize,
    pub vertices: usize,
    pub triangles: usize,
    pub loaded_bytes: usize,
    pub cache_bytes: usize,
    pub sample_cache_bytes: usize,
    pub sample_budget_bytes: usize,
    pub loading: bool,
    pub generation: u64,
    pub build_ms: f64,
}

// Tiny certificates for the currently displayed mesh set: each bounds box
// and error interval is enough to prove that travel has not changed its LOD.
struct LodBand {
    bounds: [Vec3; 2],
    tolerance: std::ops::Range<f32>,
}

pub struct TerrainUpdate {
    pub meshes: Vec<Mesh>,
    pub stats: StreamStats,
    bands: Vec<LodBand>,
    visible: Option<VisibleUpdate>,
}

pub struct TerrainStreamer {
    shared: Arc<Mailbox>,
    worker: Option<JoinHandle<()>>,
    window: Window,
    current: Option<View>,
    token: u64,
    stats: StreamStats,
    lod_pixels: f32,
    bands: Vec<LodBand>,
    session: u64,
    prefix: usize,
    resolution: usize,
    installed: Option<InstalledWindow>,
    retry_full: bool,
    #[cfg(test)]
    last_transfer: (usize, usize, usize),
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct WindowStamp {
    session: u64,
    generation: u64,
}

#[derive(Clone, Copy)]
struct InstalledKeys {
    stamp: WindowStamp,
    keys: [Option<Chunk>; MAX_WINDOW_TILES],
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct MeshStorage {
    vertices: (usize, usize, usize),
    indices: (usize, usize, usize),
}

impl MeshStorage {
    fn of(mesh: &Mesh) -> Self {
        fn buffer<T>(data: &Vec<T>) -> (usize, usize, usize) {
            (data.as_ptr() as usize, data.len(), data.capacity())
        }
        Self {
            vertices: buffer(&mesh.vertices),
            indices: buffer(&mesh.indices),
        }
    }
}

struct InstalledWindow {
    logical: InstalledKeys,
    // These are equality witnesses, never dereferenced or sent to the worker.
    storage: [Option<MeshStorage>; MAX_WINDOW_TILES],
}

#[derive(Clone, Copy)]
struct VisibleDemand {
    session: u64,
    installed: Option<InstalledKeys>,
}

struct VisibleUpdate {
    session: u64,
    source: Option<WindowStamp>,
    view: View,
    slots: Vec<VisibleSlot>,
}

struct VisibleSlot {
    key: Chunk,
    // None consumes the next owned mesh from TerrainUpdate::meshes.
    reuse: Option<usize>,
}

#[derive(Clone, Copy)]
struct Window {
    placement: Placement,
    step: f32,
    radius: i32,
    min_center: [i32; 2],
    max_center: [i32; 2],
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct View {
    center: [i32; 2],
    eye: [i32; 3],
    fov: u32,
    height: u32,
}

impl Window {
    fn new(placement: Placement, step: f32, radius: i32) -> Self {
        let offsets = [placement.position.x, placement.position.z];
        let mut min_center = [0; 2];
        let mut max_center = [0; 2];
        for i in 0..2 {
            // Whole tile extents must remain in the scene's precision domain.
            // Recheck in f32, exactly like terrain's generated coordinates.
            // The authored origin may itself be 8192 units from zero.
            // A live camera may cross up to 16384 one-unit tiles without
            // ever leaving the world; only authored indices are capped.
            let origin = f64::from(offsets[i]);
            let extent = f64::from(WORLD_EDGE);
            let mut lo = ((-extent - origin) / f64::from(step)).ceil() as i32;
            let mut hi = ((extent - origin) / f64::from(step)).floor() as i32 - 1;
            if offsets[i] + lo as f32 * step < -WORLD_EDGE {
                lo += 1;
            }
            if offsets[i] + (hi + 1) as f32 * step > WORLD_EDGE {
                hi -= 1;
            }
            min_center[i] = lo + radius;
            max_center[i] = hi - radius;
        }
        Self {
            placement,
            step,
            radius,
            min_center,
            max_center,
        }
    }

    fn view(self, camera: &Camera, viewport_height: u32, last: Option<View>) -> Option<View> {
        if !camera.eye.is_finite()
            || !camera.target.is_finite()
            || camera.eye.abs().max_element() > 32768.
            || camera.target.abs().max_element() > 32768.
            || !(5. ..=150.).contains(&camera.fov_y_deg)
            || viewport_height == 0
        {
            return None;
        }
        let eye = camera.eye - self.placement.position;
        let look = camera.target - camera.eye;
        let lead = Vec3::new(look.x, 0., look.z).clamp_length_max(self.step * 0.7);
        let focus = (eye + lead) / self.step;
        let mut center = [focus.x.floor() as i32, focus.z.floor() as i32];
        let focus = [focus.x, focus.z];
        for i in 0..2 {
            if let Some(last) = last {
                let edge = last.center[i] as f32;
                if (edge - 0.13..edge + 1.13).contains(&focus[i]) {
                    center[i] = last.center[i];
                }
            }
            center[i] = center[i].clamp(self.min_center[i], self.max_center[i]);
        }
        // Approximate screen error: small orbit jitter should not trigger a
        // re-tessellation. Quantization also makes repeat requests deterministic.
        Some(View {
            center,
            eye: eye
                .to_array()
                .map(|v| (v / (self.step * 0.25)).round() as i32),
            fov: (camera.fov_y_deg * 2.).round() as u32,
            height: viewport_height.min(4096).div_ceil(32) * 32,
        })
    }

    fn sampling_view(self, view: View) -> (Vec3, f32) {
        let eye = self.placement.position
            + Vec3::from_array(view.eye.map(|v| v as f32 * self.step * 0.25));
        let fov_y_deg = view.fov as f32 * 0.5;
        let focal = 0.5 * view.height as f32 / (fov_y_deg.to_radians() * 0.5).tan();
        (eye, focal)
    }

    fn tiles(self, view: View) -> Vec<[i32; 2]> {
        let r = self.radius;
        let mut coords = Vec::with_capacity(((2 * r + 1) * (2 * r + 1)) as usize);
        for z in -r..=r {
            for x in -r..=r {
                coords.push([view.center[0] + x, view.center[1] + z]);
            }
        }
        coords.sort_unstable_by_key(|&[x, z]| {
            let x = x - view.center[0];
            let z = z - view.center[1];
            (x * x + z * z, z, x)
        });
        coords
    }
}

#[derive(Clone, Copy)]
struct Demand {
    token: u64,
    view: View,
    visible: Option<VisibleDemand>,
}

#[derive(Default)]
struct State {
    pending: Option<Demand>,
    ready: Option<TerrainUpdate>,
    closed: bool,
}

#[derive(Default)]
struct Mailbox {
    state: Mutex<State>,
    wake: Condvar,
    newest: AtomicU64,
}

impl Mailbox {
    fn latest(&self, token: u64) -> bool {
        self.newest.load(Ordering::Acquire) == token
    }

    fn next(&self) -> Option<Demand> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut state = self
            .wake
            .wait_while(state, |s| !s.closed && s.pending.is_none())
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.closed {
            None
        } else {
            state.pending.take()
        }
    }

    fn publish(&self, result: TerrainUpdate) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !state.closed && self.latest(result.stats.generation) {
            state.ready = Some(result);
        }
    }
}

impl TerrainStreamer {
    /// Base contains all meshes the caller will retain during streaming. The
    /// worker independently reserves geometry before building extra tiles.
    pub fn new(object: &Object, base: &Generated) -> Result<Self, SceneError> {
        static NEXT_SESSION: AtomicU64 = AtomicU64::new(1);
        let Geometry::Terrain(terrain) = &object.geometry else {
            return Err(err("stream_type", "only a terrain object can stream"));
        };
        let placement = Placement::from(object);
        if !placement.position.is_finite() || placement.position.abs().max_element() > WORLD_EDGE {
            return Err(err(
                "invalid_range",
                "terrain origin is outside the world bounds",
            ));
        }
        terrain.budget(&placement, "stream.terrain")?;
        let base_vertices: usize = base.meshes.iter().map(|m| m.vertices.len()).sum();
        let base_triangles: usize = base.meshes.iter().map(|m| m.indices.len() / 3).sum();
        let n = terrain.resolution as usize;
        let tiles = (MAX_VERTICES.saturating_sub(base_vertices) / (n + 1).pow(2))
            .min(MAX_TRIANGLES.saturating_sub(base_triangles) / (2 * n * n))
            .min(MAX_MESHES.saturating_sub(base.meshes.len()));
        let radius = (0..=MAX_RADIUS)
            .rev()
            .find(|&r| ((2 * r + 1) * (2 * r + 1)) as usize <= tiles)
            .ok_or_else(|| {
                err(
                    "budget_exceeded",
                    "no terrain chunk fits alongside the scene",
                )
            });
        let window = Window::new(placement, terrain.chunk_size, radius?);
        let shared = Arc::new(Mailbox::default());
        let worker = thread::Builder::new()
            .name("rozz-terrain".into())
            .spawn({
                let (shared, terrain) = (Arc::clone(&shared), terrain.clone());
                move || Worker::new(terrain, window).run(&shared)
            })
            .map_err(|e| err("stream_unavailable", e.to_string()))?;
        Ok(Self {
            shared,
            worker: Some(worker),
            window,
            current: None,
            token: 0,
            lod_pixels: terrain.lod_pixels,
            bands: Vec::new(),
            stats: StreamStats {
                sample_budget_bytes: TerrainCache::MAX_BYTES,
                ..Default::default()
            },
            session: NEXT_SESSION.fetch_add(1, Ordering::Relaxed),
            prefix: base.meshes.len(),
            resolution: n,
            installed: None,
            retry_full: false,
            #[cfg(test)]
            last_transfer: (0, 0, 0),
        })
    }

    /// Queue only the newest quantized camera. This does not tessellate,
    /// clone meshes or wait for the worker. The full window API never refers
    /// to meshes held by its caller.
    #[allow(dead_code)]
    pub fn request(&mut self, camera: &Camera, viewport_height: u32) -> bool {
        self.request_window(camera, viewport_height, false)
    }

    /// The native presentation can reuse tiles only from a prior poll_into.
    pub fn request_visible(&mut self, camera: &Camera, viewport_height: u32) -> bool {
        self.request_window(camera, viewport_height, true)
    }

    fn request_window(&mut self, camera: &Camera, viewport_height: u32, visible: bool) -> bool {
        let Some(view) = self.window.view(camera, viewport_height, self.current) else {
            return false;
        };
        if !self.retry_full && self.current == Some(view) {
            return false;
        }
        self.current = Some(view);
        // Avoid copying identical geometry and invalidating a shadow map
        // when only the eye, lens, or window height changed. Do not ignore
        // a return to the displayed view while another job is in flight.
        if !self.retry_full
            && !self.stats.loading
            && !self.bands.is_empty()
            && self.stats.center == view.center
        {
            let (eye, focal) = self.window.sampling_view(view);
            if self.lod_pixels == 0.
                || self.bands.iter().all(|band| {
                    let [lo, hi] = band.bounds;
                    let distance = (eye - eye.clamp(lo, hi)).length().max(0.05);
                    band.tolerance
                        .contains(&(self.lod_pixels * distance / focal))
                })
            {
                return false;
            }
        }
        let visible = visible.then(|| VisibleDemand {
            session: self.session,
            installed: self.installed.as_ref().map(|old| old.logical),
        });
        self.retry_full = false;
        self.token = self.token.wrapping_add(1).max(1);
        self.stats.loading = true;
        let mut state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let obsolete = state.ready.take();
        state.pending = Some(Demand {
            view,
            token: self.token,
            visible,
        });
        self.shared.newest.store(self.token, Ordering::Release);
        drop(state);
        self.shared.wake.notify_one();
        // Variable size deallocation must not run under the queue lock.
        drop(obsolete);
        true
    }

    /// Called by the presentation thread; no blocking receive or mesh copying.
    #[allow(dead_code)]
    pub fn poll(&mut self) -> Option<TerrainUpdate> {
        let mut result = self.take_latest()?;
        if result.visible.is_some() {
            // A transfer intended for the native presenter is not a full
            // legacy result merely because it has some owned meshes.
            self.reject_visible();
            return None;
        }
        self.installed = None;
        self.bands = std::mem::take(&mut result.bands);
        self.stats = result.stats;
        #[cfg(test)]
        {
            self.last_transfer = (
                0,
                result.meshes.len(),
                result.meshes.iter().map(mesh_bytes).sum(),
            );
        }
        Some(result)
    }

    fn take_latest(&self) -> Option<TerrainUpdate> {
        let mut state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let result = state.ready.take()?;
        drop(state);
        if result.stats.generation != self.token {
            return None;
        }
        Some(result)
    }

    fn reject_visible(&mut self) {
        // Keep the published window and its stats/bands. Bypass both fast
        // paths once, without disturbing quantization/hysteresis history.
        // Leaving installed empty also prevents reuse if that retry itself
        // is superseded before a complete new presentation.
        self.installed = None;
        self.retry_full = true;
        self.stats.loading = false;
    }

    fn validate_visible(
        &self,
        meshes: &[Mesh],
        first: usize,
        result: &TerrainUpdate,
    ) -> Option<InstalledWindow> {
        let plan = result.visible.as_ref()?;
        let side = (2 * self.window.radius + 1) as usize;
        let count = side * side;
        let stats = result.stats;
        if first != self.prefix
            || first > meshes.len()
            || plan.session != self.session
            || Some(plan.view) != self.current
            || stats.loading
            || stats.center != plan.view.center
            || stats.dimensions != [side, side]
            || stats.chunks != count
            || plan.slots.len() != count
            || result.bands.len() != count
        {
            return None;
        }
        let old = match plan.source {
            Some(source) => {
                let old = self.installed.as_ref()?;
                if source != old.logical.stamp
                    || source.session != self.session
                    || source.generation != self.stats.generation
                    || meshes.len() != first + count
                    || old.storage[..count]
                        .iter()
                        .zip(&meshes[first..])
                        .any(|(witness, mesh)| *witness != Some(MeshStorage::of(mesh)))
                {
                    return None;
                }
                Some(old)
            }
            None => None,
        };
        let mut installed = InstalledWindow {
            logical: InstalledKeys {
                stamp: WindowStamp {
                    session: self.session,
                    generation: stats.generation,
                },
                keys: [None; MAX_WINDOW_TILES],
            },
            storage: [None; MAX_WINDOW_TILES],
        };
        let mut seen = [false; MAX_WINDOW_TILES];
        let mut incoming = result.meshes.iter();
        let mut previous = None;
        let (mut vertices, mut triangles, mut payload) = (0, 0, 0);
        for (i, slot) in plan.slots.iter().enumerate() {
            let [x, z] = slot.key.coords;
            let dx = x.checked_sub(plan.view.center[0])?;
            let dz = z.checked_sub(plan.view.center[1])?;
            let r = self.window.radius;
            if !(-r..=r).contains(&dx) || !(-r..=r).contains(&dz) {
                return None;
            }
            // A strictly ordered, complete set in the window contains
            // exactly the positions from Window::tiles, without resorting.
            let order = (dx * dx + dz * dz, dz, dx);
            if previous.is_some_and(|p| p >= order) {
                return None;
            }
            previous = Some(order);
            let mesh = if let Some(from) = slot.reuse {
                let old = old?;
                if from >= count
                    || std::mem::replace(&mut seen[from], true)
                    || old.logical.keys[from] != Some(slot.key)
                {
                    return None;
                }
                &meshes[first + from]
            } else {
                incoming.next()?
            };
            if !slot
                .key
                .matches_mesh(mesh, self.resolution, &self.window.placement)
            {
                return None;
            }
            vertices += mesh.vertices.len();
            triangles += mesh.indices.len() / 3;
            payload += mesh_bytes(mesh);
            installed.logical.keys[i] = Some(slot.key);
            installed.storage[i] = Some(MeshStorage::of(mesh));
        }
        if incoming.next().is_some()
            || old.is_some() != seen.into_iter().any(|kept| kept)
            || vertices != stats.vertices
            || triangles != stats.triangles
            || payload + result.meshes.capacity() * size_of::<Mesh>() != stats.loaded_bytes
        {
            return None;
        }
        Some(installed)
    }

    /// Only a complete, newest plan can replace the actual visible suffix.
    /// Reused tiles move their owned storage; no Mesh/Generated redesign.
    pub fn poll_into(&mut self, meshes: &mut Vec<Mesh>, first: usize) -> bool {
        let Some(result) = self.take_latest() else {
            return false;
        };
        let Some(installed) = self.validate_visible(meshes, first, &result) else {
            self.reject_visible();
            return false;
        };
        let extra = (first + result.stats.chunks).saturating_sub(meshes.len());
        if meshes.try_reserve_exact(extra).is_err() {
            self.reject_visible();
            return false;
        }
        let TerrainUpdate {
            meshes: staged,
            stats,
            bands,
            visible,
        } = result;
        #[cfg(test)]
        {
            self.last_transfer = (
                stats.chunks - staged.len(),
                staged.len(),
                staged.iter().map(mesh_bytes).sum(),
            );
        }
        let plan = visible.expect("checked complete visible plan");
        let mut previous: [Option<Mesh>; MAX_WINDOW_TILES] = std::array::from_fn(|_| None);
        if plan.source.is_some() {
            for (slot, mesh) in previous.iter_mut().zip(meshes.drain(first..)) {
                *slot = Some(mesh);
            }
        } else {
            meshes.truncate(first);
        }
        let mut staged = staged.into_iter();
        for slot in plan.slots {
            let mesh = match slot.reuse {
                Some(from) => previous[from].take().expect("checked unique resident slot"),
                None => staged.next().expect("checked owned slot"),
            };
            meshes.push(mesh);
        }
        self.installed = Some(installed);
        self.stats = stats;
        self.bands = bands;
        true
    }

    #[cfg(test)]
    pub fn transfer_counts(&self) -> (usize, usize, usize) {
        self.last_transfer
    }

    pub fn stats(&self) -> StreamStats {
        self.stats
    }
}

impl Drop for TerrainStreamer {
    fn drop(&mut self) {
        let mut state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.closed = true;
        self.shared.newest.store(0, Ordering::Release);
        drop(state);
        self.shared.wake.notify_one();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Chunk {
    coords: [i32; 2],
    detail: usize,
}

impl Chunk {
    fn matches_mesh(self, mesh: &Mesh, native: usize, placement: &Placement) -> bool {
        let m = self.detail;
        if !m.is_power_of_two() || !(4..=native).contains(&m) {
            return false;
        }
        let (vertices, triangles) = if m == native {
            ((m + 1).pow(2), 2 * m * m)
        } else {
            // Coarse grid plus every fine border point and a center fan in
            // each edge cell, matching the private terrain tessellator.
            (
                (m + 1).pow(2) + 4 * native - 4,
                2 * m * m + 4 * m + 4 * native - 8,
            )
        };
        mesh.vertices.len() == vertices
            && mesh.indices.len() == 3 * triangles
            && mesh.uv.is_empty()
            && mesh.paint.is_none()
            && mesh.normal_paint.is_none()
            && mesh.metallic_roughness.is_none()
            && mesh.material == placement.material
    }
}

struct MeshCache {
    data: VecDeque<(Chunk, Mesh)>,
    bytes: usize,
}

impl Default for MeshCache {
    fn default() -> Self {
        Self {
            data: VecDeque::with_capacity(MESH_CACHE_ENTRIES),
            bytes: 0,
        }
    }
}

impl MeshCache {
    fn touch(&mut self, key: Chunk) -> Option<&Mesh> {
        let i = self.data.iter().position(|(k, _)| *k == key)?;
        let entry = self.data.remove(i).expect("known cache index");
        self.data.push_back(entry);
        self.data.back().map(|(_, mesh)| mesh)
    }

    /// Keep one copy on the worker. Transfer a separate packed (len, not
    /// spare capacity) copy only into the newest complete staging window.
    fn load(&mut self, key: Chunk, build: impl FnOnce() -> Mesh) -> Mesh {
        if let Some(mesh) = self.touch(key) {
            mesh.clone()
        } else {
            // Reserving for a whole tile bounds temporary work before build.
            let max_tile = 2 * 65 * 65 * 3 * size_of::<u32>() + 65 * 65 * size_of::<Vertex>();
            let overhead = self.data.capacity() * size_of::<(Chunk, Mesh)>();
            while self.bytes + overhead + max_tile > MESH_CACHE_BYTES
                || self.data.len() >= MESH_CACHE_ENTRIES
            {
                let (_, old) = self.data.pop_front().expect("one tile fits cache");
                self.bytes -= mesh_bytes(&old);
            }
            let mesh = build();
            let copy = mesh.clone();
            self.bytes += mesh_bytes(&mesh);
            self.data.push_back((key, mesh));
            copy
        }
    }
}

fn mesh_bytes(m: &Mesh) -> usize {
    m.vertices.capacity() * size_of::<Vertex>() + m.indices.capacity() * size_of::<u32>()
}

struct Worker {
    terrain: Terrain,
    window: Window,
    samples: TerrainCache,
    meshes: MeshCache,
}

impl Worker {
    fn new(terrain: Terrain, window: Window) -> Self {
        Self {
            terrain,
            window,
            samples: TerrainCache::default(),
            meshes: MeshCache::default(),
        }
    }

    fn run(mut self, mailbox: &Mailbox) {
        while let Some(demand) = mailbox.next() {
            if let Some(result) = self.build(mailbox, demand) {
                mailbox.publish(result);
            }
        }
    }

    fn build(&mut self, mailbox: &Mailbox, demand: Demand) -> Option<TerrainUpdate> {
        // Demand-local and lazy: only an actual cache miss sizes the remap.
        // Neither the completed window nor an idle worker retains it.
        let mut remap = Vec::new();
        self.build_using(
            mailbox,
            demand,
            |terrain, placement, at, detail, samples| {
                terrain.stream_mesh(placement, at, detail, samples, &mut remap)
            },
        )
    }

    fn build_using(
        &mut self,
        mailbox: &Mailbox,
        demand: Demand,
        mut tessellate: impl FnMut(&Terrain, &Placement, [i32; 2], usize, &mut TerrainCache) -> Mesh,
    ) -> Option<TerrainUpdate> {
        let started = Instant::now();
        let (eye, focal) = self.window.sampling_view(demand.view);
        let placement = &self.window.placement;
        let positions = self.window.tiles(demand.view);
        let mut meshes = Vec::with_capacity(positions.len());
        let mut bands = Vec::with_capacity(positions.len());
        let installed = demand.visible.and_then(|visible| visible.installed);
        let mut visible = demand.visible.map(|d| VisibleUpdate {
            session: d.session,
            source: None,
            view: demand.view,
            slots: Vec::with_capacity(positions.len()),
        });
        let (mut vertices, mut triangles, mut loaded_payload) = (0, 0, 0);
        for coords in positions {
            if !mailbox.latest(demand.token) {
                return None;
            }
            let (detail, bounds, tolerance) =
                self.terrain
                    .stream_detail(placement, coords, eye, focal, &mut self.samples);
            bands.push(LodBand { bounds, tolerance });
            if !mailbox.latest(demand.token) {
                return None;
            }
            let chunk = Chunk { coords, detail };
            let reusable = installed.as_ref().and_then(|old| {
                old.keys
                    .iter()
                    .position(|key| *key == Some(chunk))
                    .map(|from| (old.stamp, from))
            });
            if let Some((stamp, from)) = reusable {
                if let Some(mesh) = self.meshes.touch(chunk) {
                    // Same LRU hit/recency as load. Only the copy is omitted;
                    // a previously evicted key still follows the cold path.
                    vertices += mesh.vertices.len();
                    triangles += mesh.indices.len() / 3;
                    loaded_payload += mesh.vertices.len() * size_of::<Vertex>()
                        + mesh.indices.len() * size_of::<u32>();
                    let plan = visible
                        .as_mut()
                        .expect("installed keys require a visible plan");
                    plan.source = Some(stamp);
                    plan.slots.push(VisibleSlot {
                        key: chunk,
                        reuse: Some(from),
                    });
                    continue;
                }
            }
            let mesh = self.meshes.load(chunk, || {
                tessellate(&self.terrain, placement, coords, detail, &mut self.samples)
            });
            vertices += mesh.vertices.len();
            triangles += mesh.indices.len() / 3;
            loaded_payload += mesh_bytes(&mesh);
            meshes.push(mesh);
            if let Some(plan) = &mut visible {
                plan.slots.push(VisibleSlot {
                    key: chunk,
                    reuse: None,
                });
            }
        }
        let side = (2 * self.window.radius + 1) as usize;
        let sample_cache_bytes = self.samples.reserved_bytes();
        Some(TerrainUpdate {
            stats: StreamStats {
                center: demand.view.center,
                dimensions: [side, side],
                chunks: side * side,
                vertices,
                triangles,
                loaded_bytes: meshes.capacity() * size_of::<Mesh>() + loaded_payload,
                cache_bytes: self.meshes.bytes
                    + self.meshes.data.capacity() * size_of::<(Chunk, Mesh)>()
                    + sample_cache_bytes,
                sample_cache_bytes,
                sample_budget_bytes: TerrainCache::MAX_BYTES,
                generation: demand.token,
                build_ms: started.elapsed().as_secs_f64() * 1000.,
                loading: false,
            },
            meshes,
            bands,
            visible,
        })
    }
}

fn err(code: &'static str, message: impl Into<String>) -> SceneError {
    SceneError {
        code,
        path: "stream.terrain".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{Geometry, Object, Scene, Terrain};
    use glam::Vec3;
    use std::time::{Duration, Instant};

    fn fixture() -> (Generated, Object) {
        let s = Scene::demo();
        let base = Generated {
            meshes: vec![],
            camera: s.camera,
            light: s.light,
        };
        let o = Object {
            double_sided: false,
            normal_texture: None,
            metallic_roughness_texture: None,
            base_color_texture: None,
            id: "t".into(),
            position: Vec3::ZERO,
            material: s.objects[0].material,
            geometry: Geometry::Terrain(Terrain {
                seed: 17,
                min_chunk: [0, 0],
                chunks: [1, 1],
                chunk_size: 12.,
                height: 7.,
                resolution: 32,
                lod_pixels: 3.,
            }),
        };
        (base, o)
    }

    fn camera(x: f32, y: f32, z: f32) -> Camera {
        Camera {
            eye: Vec3::new(x, y, z),
            target: Vec3::new(x, 0., z - 0.5),
            fov_y_deg: 48.,
        }
    }

    fn ready(s: &mut TerrainStreamer) -> TerrainUpdate {
        let stop = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(result) = s.poll() {
                return result;
            }
            assert!(
                Instant::now() < stop,
                "timed out waiting for terrain worker"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn saved_terrain_workload(resolution: u32) -> (Scene, Terrain, Window, [View; 3]) {
        let scene = Scene::parse(include_str!("../examples/terrain.scene.json")).unwrap();
        let object = &scene.objects[0];
        let Geometry::Terrain(terrain) = &object.geometry else {
            unreachable!("native fixture is terrain")
        };
        let mut terrain = terrain.clone();
        terrain.resolution = resolution;
        let window = Window::new(Placement::from(object), terrain.chunk_size, 2);
        let eye = scene.camera;
        let shift = Vec3::X * terrain.chunk_size;
        let shifted = Camera {
            eye: eye.eye + shift,
            target: eye.target + shift,
            ..eye
        };
        let a = window.view(&eye, 720, None).unwrap();
        let b = window.view(&shifted, 720, Some(a)).unwrap();
        assert_eq!(b.center, [a.center[0] + 1, a.center[1]]);
        (scene, terrain, window, [a, b, b])
    }

    fn assert_exact_mesh_bits(a: &[Mesh], b: &[Mesh]) {
        assert_eq!(a, b);
        for (old, new) in a.iter().zip(b) {
            for (va, vb) in old.vertices.iter().zip(&new.vertices) {
                assert_eq!(
                    va.position.to_array().map(f32::to_bits),
                    vb.position.to_array().map(f32::to_bits)
                );
                assert_eq!(
                    va.normal.to_array().map(f32::to_bits),
                    vb.normal.to_array().map(f32::to_bits)
                );
            }
        }
    }

    fn assert_same_terrain_window(old: &TerrainUpdate, new: &TerrainUpdate) {
        assert_exact_mesh_bits(&old.meshes, &new.meshes);
        assert_eq!(old.bands.len(), new.bands.len());
        for (x, y) in old.bands.iter().zip(&new.bands) {
            assert_eq!(
                x.bounds.map(|v| v.to_array().map(f32::to_bits)),
                y.bounds.map(|v| v.to_array().map(f32::to_bits))
            );
            assert_eq!(x.tolerance.start.to_bits(), y.tolerance.start.to_bits());
            assert_eq!(x.tolerance.end.to_bits(), y.tolerance.end.to_bits());
        }
        let same_stats = |s: StreamStats| {
            (
                s.center,
                s.dimensions,
                s.chunks,
                s.vertices,
                s.triangles,
                s.loaded_bytes,
                s.cache_bytes,
                s.sample_cache_bytes,
                s.sample_budget_bytes,
                s.loading,
                s.generation,
            )
        };
        assert_eq!(same_stats(old.stats), same_stats(new.stats));
    }

    #[test]
    fn demand_mesh_remap_allocates_once_on_real_misses() {
        use crate::render::Renderer;
        for n in [32_usize, 64] {
            let (scene, terrain, window, views) = saved_terrain_workload(n as u32);
            let mut legacy = Worker::new(terrain.clone(), window);
            let mut worker = Worker::new(terrain, window);
            let mailbox = Mailbox::default();
            let shift = Vec3::X * window.step;
            for (step, view) in views.into_iter().enumerate() {
                let token = step as u64 + 1;
                mailbox.newest.store(token, Ordering::Release);
                let demand = Demand {
                    token,
                    view,
                    visible: None,
                };
                let (old, before) = Terrain::measure_remap(|| {
                    legacy
                        .build_using(&mailbox, demand, Terrain::stream_mesh_fresh)
                        .unwrap()
                });
                let (result, after) =
                    Terrain::measure_remap(|| worker.build(&mailbox, demand).unwrap());
                assert_eq!(result.meshes.len(), 25);
                assert_eq!(before.uses, [25, 5, 0][step]);
                assert_eq!(before.growths, before.uses);
                assert_eq!(after.uses, before.uses);
                assert_eq!(after.growths, usize::from(step < 2));
                let capacity = if step < 2 {
                    (n + 1).pow(2) * size_of::<u32>()
                } else {
                    0
                };
                assert_eq!(before.max_capacity_bytes, capacity);
                assert_eq!(after.max_capacity_bytes, capacity);
                assert_same_terrain_window(&old, &result);
                let mut camera = scene.camera;
                if step != 0 {
                    camera.eye += shift;
                    camera.target += shift;
                }
                let world = |meshes| Generated {
                    meshes,
                    camera,
                    light: scene.light,
                };
                let pixels = |meshes| {
                    Renderer::new()
                        .render(&world(meshes), &camera, 113, 67)
                        .unwrap()
                        .to_vec()
                };
                assert_eq!(pixels(old.meshes), pixels(result.meshes));
                eprintln!(
                    "terrain n={n} demand={step}: {before:?} -> {after:?}; exact mesh/LOD/RGB"
                );
            }
        }
    }

    #[test]
    fn remap_resets_for_mixed_lods_and_real_grid_growth() {
        let (_, terrain, window, _) = saved_terrain_workload(32);
        let mut old_cache = TerrainCache::default();
        let mut cache = TerrainCache::default();
        let mut remap = Vec::new();
        let (_, count) = Terrain::measure_remap(|| {
            for (size, at, detail) in [
                (32, [0, 0], 4),
                (32, [1, 0], 32),
                (64, [1, 0], 4),
                (32, [0, 1], 8),
            ] {
                let mut tile = terrain.clone();
                tile.resolution = size;
                let got = tile.stream_mesh(&window.placement, at, detail, &mut cache, &mut remap);
                // No old indices from a smaller or differently triangulated tile
                // may be reused. Its independent allocation is the oracle.
                let want = tile.stream_mesh_fresh(&window.placement, at, detail, &mut old_cache);
                assert_exact_mesh_bits(&[want], &[got]);
                assert_eq!(remap.len(), (size as usize + 1).pow(2));
            }
        });
        // Four fresh oracle tables and two necessary scratch capacity growths.
        assert_eq!(count.uses, 8);
        assert_eq!(count.growths, 6);
        assert_eq!(count.max_capacity_bytes, 65 * 65 * size_of::<u32>());
    }

    #[test]
    fn cancelled_remap_demand_leaves_no_buffer_for_next_request() {
        let (_, terrain, window, views) = saved_terrain_workload(32);
        let mut worker = Worker::new(terrain.clone(), window);
        let mailbox = Mailbox::default();
        mailbox.newest.store(1, Ordering::Release);
        let (result, cancelled) = Terrain::measure_remap(|| {
            let mut remap = Vec::new();
            worker.build_using(
                &mailbox,
                Demand {
                    token: 1,
                    view: views[0],
                    visible: None,
                },
                |t, place, at, detail, samples| {
                    let mesh = t.stream_mesh(place, at, detail, samples, &mut remap);
                    mailbox.newest.store(2, Ordering::Release);
                    mesh
                },
            )
        });
        assert!(result.is_none());
        assert_eq!(cancelled.uses, 1);
        assert_eq!(cancelled.growths, 1);
        assert_eq!(cancelled.max_capacity_bytes, 33 * 33 * size_of::<u32>());
        let demand = Demand {
            token: 2,
            view: views[1],
            visible: None,
        };
        let (result, next) = Terrain::measure_remap(|| worker.build(&mailbox, demand).unwrap());
        assert!(next.uses > 0);
        assert_eq!(
            next.growths, 1,
            "next demand should own exactly one fresh remap table"
        );
        assert_eq!(next.max_capacity_bytes, 33 * 33 * size_of::<u32>());
        let old = Worker::new(terrain, window)
            .build_using(&mailbox, demand, Terrain::stream_mesh_fresh)
            .unwrap();
        assert_exact_mesh_bits(&old.meshes, &result.meshes);
        assert_eq!(result.stats.generation, 2);
    }

    #[test]
    fn moving_beyond_authored_window_changes_stitched_chunks_without_exceeding_budget() {
        let (base, o) = fixture();
        let mut stream = TerrainStreamer::new(&o, &base).unwrap();
        let c = camera(1., 7., 1.);
        assert!(stream.request(&c, 720));
        assert!(!stream.request(&c, 720));
        let near = ready(&mut stream);
        assert!(near.stats.chunks >= 9);
        let far_camera = camera(780., 90., -870.);
        assert!(stream.request(&far_camera, 720));
        let far = ready(&mut stream);
        assert_ne!(near.stats.center, far.stats.center);
        assert!(far.meshes.iter().all(|m| m
            .vertices
            .iter()
            .all(|v| v.position.x > 730. && v.position.z < -825.)));
        assert!(near.stats.vertices <= MAX_VERTICES && far.stats.vertices <= MAX_VERTICES);
        assert!(near.stats.triangles <= MAX_TRIANGLES && far.stats.triangles <= MAX_TRIANGLES);
        assert!(!stream.stats().loading);
        assert!(far.stats.triangles < near.stats.triangles);
    }

    #[test]
    fn completed_and_out_of_order_old_jobs_cannot_replace_the_latest_view() {
        let (base, o) = fixture();
        let mut stream = TerrainStreamer::new(&o, &base).unwrap();
        assert!(stream.request(&camera(1., 7., 1.), 720));
        let stop = Instant::now() + Duration::from_secs(10);
        loop {
            if stream.shared.state.lock().unwrap().ready.is_some() {
                break;
            }
            assert!(Instant::now() < stop, "first result never staged");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(stream.request(&camera(250., 9., 40.), 720));
        assert!(stream.request(&camera(972., 7., 222.), 720));
        // Simulate late worker completions even if the prior token was
        // already cancelled between chunks.
        for old in [1, 2] {
            stream.shared.publish(TerrainUpdate {
                meshes: vec![],
                bands: vec![],
                visible: None,
                stats: StreamStats {
                    generation: old,
                    ..Default::default()
                },
            });
        }
        let update = ready(&mut stream);
        assert_eq!(update.stats.generation, 3);
        assert_eq!(update.stats.center, [81, 18]);
        assert!(!update.meshes.is_empty());
    }

    #[test]
    fn epoch_change_stops_work_and_drop_joins_worker() {
        let (base, o) = fixture();
        let Geometry::Terrain(t) = &o.geometry else {
            panic!()
        };
        let window = Window::new(Placement::from(&o), t.chunk_size, 2);
        let view = window.view(&camera(0., 8., 0.), 720, None).unwrap();
        let mailbox = Mailbox::default();
        mailbox.newest.store(2, Ordering::Release);
        let mut worker = Worker::new(t.clone(), window);
        assert!(worker
            .build(
                &mailbox,
                Demand {
                    token: 1,
                    view,
                    visible: None
                }
            )
            .is_none());
        assert!(worker.meshes.data.is_empty());
        let mut stream = TerrainStreamer::new(&o, &base).unwrap();
        assert!(stream.request(&camera(1., 7., 1.), 720));
        let shared = Arc::clone(&stream.shared);
        drop(stream);
        assert_eq!(Arc::strong_count(&shared), 1);
        assert!(shared.state.lock().unwrap().closed);
        assert_eq!(shared.newest.load(Ordering::Acquire), 0);
    }

    #[test]
    fn live_window_crossing_preserves_seams_and_revisits_bit_exactly() {
        let (base, o) = fixture();
        let mut s = TerrainStreamer::new(&o, &base).unwrap();
        let a = camera(0.7, 6., 1.);
        assert!(s.request(&a, 720));
        let origin = ready(&mut s);
        assert!(s.request(&camera(18., 7., 1.), 720));
        let moved = ready(&mut s);
        let edge = |u: &TerrainUpdate| {
            let mut points = u
                .meshes
                .iter()
                .flat_map(|m| m.vertices.iter())
                .filter(|v| v.position.x == 12. && (0. ..=12.).contains(&v.position.z))
                .copied()
                .collect::<Vec<_>>();
            points.sort_by(|a, b| a.position.z.total_cmp(&b.position.z));
            points.dedup();
            points
        };
        assert_eq!(edge(&origin), edge(&moved));
        assert_eq!(edge(&origin).len(), 33);
        for i in 1..=4 {
            assert!(s.request(&camera(i as f32 * 160., 20., -270.), 720));
            let p = ready(&mut s);
            assert!(p.stats.cache_bytes <= MESH_CACHE_BYTES + TerrainCache::MAX_BYTES);
            assert!(p.stats.sample_cache_bytes <= p.stats.sample_budget_bytes);
            assert!(p.stats.loaded_bytes <= 5 * 1024 * 1024);
        }
        assert!(s.request(&a, 720));
        let same = ready(&mut s);
        assert_eq!(origin.meshes, same.meshes);
        assert_eq!(origin.stats.center, same.stats.center);
    }

    #[test]
    fn translated_terrain_reaches_opposite_world_edge_with_unit_chunks() {
        let (base, mut o) = fixture();
        o.position = Vec3::new(8192., 0., -8192.);
        let Geometry::Terrain(ref mut terrain) = o.geometry else {
            unreachable!()
        };
        terrain.min_chunk = [-1, 0];
        terrain.chunk_size = 1.;
        terrain.resolution = 8;
        let mut s = TerrainStreamer::new(&o, &base).unwrap();
        assert!(s.request(&camera(-8191.75, 4., 8191.75), 720));
        let edge = ready(&mut s);
        assert_eq!(edge.stats.center, [-16382, 16381]);
        assert!(edge.meshes.iter().flat_map(|m| &m.vertices).all(|v| {
            (-8192. ..=-8187.).contains(&v.position.x) && (8187. ..=8192.).contains(&v.position.z)
        }));
    }

    #[test]
    fn a_small_flight_skips_identical_meshes_but_lod_changes_still_publish() {
        let (base, o) = fixture();
        let mut s = TerrainStreamer::new(&o, &base).unwrap();
        assert!(s.request(&camera(7., 7., 1.), 720));
        let near = ready(&mut s);
        // Change the quantized eye without crossing a tile or LOD boundary.
        assert!(!s.request(&camera(10., 7., 1.), 720));
        assert!(!s.stats().loading);
        // In this scene, crossing back to x=4 changes an outer tile's LOD.
        assert!(s.request(&camera(4., 7., 1.), 720));
        let shifted = ready(&mut s);
        assert_ne!(shifted.stats.triangles, near.stats.triangles);
        assert!(s.request(&camera(4., 900., 1.), 720));
        let high = ready(&mut s);
        assert_eq!(high.stats.center, near.stats.center);
        assert!(high.stats.triangles < near.stats.triangles);
        assert!(s.request(&camera(7., 7., 1.), 720));
        let landed = ready(&mut s);
        assert_eq!(landed.meshes, near.meshes);
    }

    /// Replay the same 601 camera positions with and without the LOD fast
    /// path. Count geometry bytes, not RSS or display frames. Run explicitly:
    /// cargo test --release --locked flight_benchmark -- --ignored --nocapture
    #[test]
    #[ignore = "streaming performance and full geometry equivalence replay"]
    fn flight_benchmark() {
        for resolution in [32, 64] {
            let mut scene = Scene::parse(include_str!("../examples/terrain.scene.json")).unwrap();
            let Geometry::Terrain(t) = &mut scene.objects[0].geometry else {
                unreachable!()
            };
            t.resolution = resolution;
            let base = Generated {
                meshes: vec![],
                camera: scene.camera,
                light: scene.light,
            };
            let make = || TerrainStreamer::new(&scene.objects[0], &base).unwrap();
            let mut pair = [make(), make()];
            let mut displayed = [Vec::new(), Vec::new()];
            let mut swaps = [0; 2];
            let mut bytes = [0_usize; 2];
            let (mut peak_geometry, mut peak_cache) = (0, 0);
            for frame in 0..=600 {
                let time = frame as f32 / 60.;
                let shift = Vec3::new(20. * time, (time * 0.38).sin() * 4., -30. * time);
                let mut c = scene.camera;
                c.eye += shift;
                c.target += shift;
                // Instance 0 rebuilds on every new quantized view, as before
                // the fast path. Instance 1 receives ordinary editor requests.
                pair[0].bands.clear();
                let mut changed = false;
                for (i, stream) in pair.iter_mut().enumerate() {
                    if stream.request(&c, 720) {
                        let update = ready(stream);
                        let stats = update.stats;
                        assert_eq!(stats.chunks, 25);
                        assert!(stats.cache_bytes <= MESH_CACHE_BYTES + TerrainCache::MAX_BYTES);
                        assert!(stats.loaded_bytes <= 5 * 1024 * 1024);
                        peak_geometry = peak_geometry.max(stats.loaded_bytes);
                        peak_cache = peak_cache.max(stats.cache_bytes);
                        swaps[i] += 1;
                        bytes[i] += stats.loaded_bytes;
                        displayed[i] = update.meshes;
                        changed = true;
                    }
                }
                // If neither changed, the prior equality still holds.
                if changed {
                    assert!(displayed[0] == displayed[1], "geometry mismatch at {frame}");
                }
            }
            assert!(swaps[1] < swaps[0] && bytes[1] < bytes[0]);
            println!(
                "{}",
                serde_json::json!({
                    "resolution": resolution, "positions": 601, "viewport_height": 720,
                    "baseline_swaps": swaps[0], "optimized_swaps": swaps[1],
                    "baseline_bytes": bytes[0], "optimized_bytes": bytes[1],
                    "peak_loaded_bytes": peak_geometry, "peak_cache_bytes": peak_cache,
                    "cache_budget_bytes": MESH_CACHE_BYTES + TerrainCache::MAX_BYTES,
                    "geometry_matches": true,
                })
            );
        }
    }

    #[test]
    fn streaming_works_at_world_edge_and_refuses_to_exceed_existing_budgets() {
        let (mut b, o) = fixture();
        let tile_vertices = 33 * 33;
        b.meshes.push(Mesh {
            double_sided: false,
            vertex_rgb: None,
            normal_paint: None,
            metallic_roughness: None,
            paint: None,
            uv: Vec::new(),
            vertices: vec![
                Vertex {
                    position: Vec3::ZERO,
                    normal: Vec3::Y
                };
                MAX_VERTICES - tile_vertices + 1
            ],
            indices: vec![],
            material: o.material,
        });
        let failed = TerrainStreamer::new(&o, &b).err().unwrap();
        assert_eq!(failed.code, "budget_exceeded");
        b.meshes[0].vertices.pop();
        let mut s = TerrainStreamer::new(&o, &b).unwrap();
        assert!(s.request(&camera(9000., 8., -9000.), 720));
        let edge = ready(&mut s);
        assert_eq!(edge.stats.dimensions, [1, 1]);
        assert!(edge.meshes[0]
            .vertices
            .iter()
            .all(|v| v.position.x.abs().max(v.position.z.abs()) <= 8192.));
    }
}

#[cfg(test)]
#[path = "stream_r97_replay.rs"]
mod r97_replay;

#[cfg(test)]
#[path = "stream_resident_tests.rs"]
mod resident_tests;
