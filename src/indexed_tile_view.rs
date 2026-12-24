//! Read-only native route session. Only the worker reads or renders a visit.
use super::{
    command::{resolve_leaf, Route},
    context::{self, Overlay, StaticContext},
    wire::{allocated, Catalog, Receipt, Source, SourceWitness, MAX_PAYLOAD},
    CAPTURE_ROUTE_FLAG,
};
use crate::{
    error,
    render::{IndexedPrevious, Renderer},
    scene::{Camera, Generated, Light, Scene},
    Result, SceneError,
};
use std::{
    io::{self, Read, Write},
    os::{
        fd::{AsFd, BorrowedFd},
        unix::net::UnixStream,
    },
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, SyncSender, TryRecvError},
        Arc,
    },
    thread,
};

pub(crate) const WIDTH: u32 = super::command::WIDTH;
pub(crate) const HEIGHT: u32 = super::command::HEIGHT;
const ORBIT_STEPS: i8 = 4;
const ORBIT_STEP_DEG: i8 = 15;

#[cfg(target_pointer_width = "64")]
pub(crate) use crate::stock_top_texture_command::PinnedNewLocalOutput as CaptureOutput;

#[cfg(not(target_pointer_width = "64"))]
pub(crate) struct CaptureOutput<'a>(std::marker::PhantomData<&'a str>);

#[cfg(not(target_pointer_width = "64"))]
impl CaptureOutput<'_> {
    fn publish(&self, _: &[u8], _: impl FnOnce() -> Result<()>) -> Result<()> {
        Err(error(
            "unsupported_indexed_platform",
            CAPTURE_ROUTE_FLAG,
            "route capture requires 64-bit Linux x86_64",
        ))
    }
}

pub(crate) fn pin_capture_output(path: &str) -> Result<CaptureOutput<'_>> {
    #[cfg(target_pointer_width = "64")]
    {
        CaptureOutput::pin(path, CAPTURE_ROUTE_FLAG, ".route.json")
    }
    #[cfg(not(target_pointer_width = "64"))]
    {
        let _ = path;
        Err(error(
            "unsupported_indexed_platform",
            CAPTURE_ROUTE_FLAG,
            "route capture requires 64-bit Linux x86_64",
        ))
    }
}

#[derive(Clone, Copy)]
pub(crate) enum OrbitInput {
    Left,
    Right,
    Reset,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Demand {
    pub(crate) generation: u64,
    pub(crate) visit: usize,
}

#[derive(Clone, Copy)]
enum View {
    Authored,
    Orbit(i8),
}

#[derive(Clone, Copy)]
struct Request {
    demand: Demand,
    view: View,
}

struct Job {
    request: Request,
    presented: Option<Arc<IndexedFrame>>,
    spare: Option<ColorSpare>,
}

#[derive(Default)]
struct ColorSpare {
    // Storage can be reused regardless, but only last_raster can certify
    // that these are the colors paired with the worker's current depth.
    producer: Option<Demand>,
    pixels: Vec<u32>,
}

struct ResidentTile {
    demand: Demand,
    // A same-visit orbit changed only the camera. If its result has not
    // presented (e.g. superseded by a new key), the same world is still
    // authorized by the exact prior presenter. No alias for authored jobs.
    orbit_presented: Option<Demand>,
    tile: usize,
    // One exact ordered set, only if an authored camera can revisit it or
    // the session explicitly supports orbit. Never a neighbor cache.
    world: Option<Generated>,
}

impl ResidentTile {
    fn is_presented(&self, stamp: Option<Demand>) -> bool {
        stamp.is_some_and(|stamp| self.demand == stamp || self.orbit_presented == Some(stamp))
    }
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct GeometryWork {
    pub(crate) decoded_tiles: usize,
    pub(crate) built_meshes: usize,
    pub(crate) pni_allocations: usize,
    pub(crate) pni_capacity_bytes: usize,
    pub(crate) pni_filled_bytes: usize,
    pub(crate) native_index_copy_bytes: usize,
}

#[cfg(test)]
thread_local! {
    static GEOMETRY_WORK: std::cell::Cell<Option<GeometryWork>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) struct GeometryProbe;

#[cfg(test)]
impl GeometryProbe {
    pub(crate) fn start() -> Self {
        GEOMETRY_WORK.with(|current| {
            assert!(current.replace(Some(GeometryWork::default())).is_none());
        });
        Self
    }

    pub(crate) fn finish(self) -> GeometryWork {
        GEOMETRY_WORK.take().expect("active indexed geometry probe")
    }
}

#[cfg(test)]
impl Drop for GeometryProbe {
    fn drop(&mut self) {
        GEOMETRY_WORK.take();
    }
}

#[cfg(test)]
pub(crate) fn geometry_backings(
    tiles: usize,
    meshes: usize,
    allocations: usize,
    capacity: usize,
    filled: usize,
    index_copy: usize,
) {
    if let Some(mut work) = GEOMETRY_WORK.get() {
        work.decoded_tiles += tiles;
        work.built_meshes += meshes;
        work.pni_allocations += allocations;
        work.pni_capacity_bytes += capacity;
        work.pni_filled_bytes += filled;
        work.native_index_copy_bytes += index_copy;
        GEOMETRY_WORK.set(Some(work));
    }
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub(crate) struct FrameTransfer {
    pub(crate) raster_capacity: usize,
    pub(crate) raster_allocated: usize,
    pub(crate) payload_capacity: usize,
    pub(crate) payload_allocated: usize,
    pub(crate) copied_bytes: usize,
    pub(crate) borrowed_sky_bytes: usize,
    pub(crate) raster_ptr: usize,
    pub(crate) ready_ptr: usize,
    pub(crate) renderer_kept_color: usize,
    pub(crate) used_previous_sky: bool,
    pub(crate) raster_ns: u128,
    pub(crate) handoff_ns: u128,
}

pub(crate) struct IndexedFrame {
    pub(crate) demand: Demand,
    pub(crate) orbit_degrees: i8,
    pub(crate) pixels: Vec<u32>,
    pub(crate) tiles: Vec<usize>,
    pub(crate) vertices: usize,
    pub(crate) triangles: usize,
    camera: Camera,
    source_light: Light,
    #[cfg(test)]
    pub(crate) read_ranges: Vec<[u64; 2]>,
    #[cfg(test)]
    pub(crate) raw_staging_capacity_bytes: usize,
    #[cfg(test)]
    pub(crate) geometry_work: GeometryWork,
    #[cfg(test)]
    pub(crate) world_geometry_capacity_bytes: usize,
    #[cfg(test)]
    pub(crate) renderer_capacity_bytes: usize,
    #[cfg(test)]
    pub(crate) frame_transfer: FrameTransfer,
    #[cfg(test)]
    pub(crate) retained_world_capacity_bytes: usize,
}

#[cfg(test)]
impl IndexedFrame {
    pub(crate) fn for_context_test_camera(&self) -> Camera {
        self.camera
    }
    pub(crate) fn for_context_test_light(&self) -> Light {
        self.source_light
    }
}

#[cfg(test)]
pub(crate) enum Probe<'a> {
    BeforeRead {
        demand: Demand,
        tile: usize,
        range: [u64; 2],
    },
    BeforeReuse {
        demand: Demand,
        tile: usize,
    },
    BeforeWorldReuse {
        demand: Demand,
    },
    Rendered {
        demand: Demand,
        world: &'a crate::scene::Generated,
        depth: &'a [f32],
    },
    BeforeReady {
        demand: Demand,
    },
    AfterReady {
        demand: Demand,
    },
    Failed {
        demand: Demand,
        depth: &'a [f32],
    },
}

trait Observer: Send + 'static {
    #[cfg(test)]
    fn before_read(&mut self, _demand: Demand, _tile: usize, _range: [u64; 2]) {}
    #[cfg(test)]
    fn before_reuse(&mut self, _demand: Demand, _tile: usize) {}
    #[cfg(test)]
    fn before_world_reuse(&mut self, _demand: Demand) {}
    #[cfg(test)]
    fn rendered(&mut self, _demand: Demand, _world: &crate::scene::Generated, _depth: &[f32]) {}
    fn before_ready(&mut self, _demand: Demand) {}
    #[cfg(test)]
    fn after_ready(&mut self, _demand: Demand) {}
    #[cfg(test)]
    fn failed(&mut self, _demand: Demand, _depth: &[f32]) {}
}
impl Observer for () {}

#[cfg(test)]
struct Observed<F>(F);

#[cfg(test)]
impl<F: for<'a> FnMut(Probe<'a>) + Send + 'static> Observer for Observed<F> {
    fn before_read(&mut self, demand: Demand, tile: usize, range: [u64; 2]) {
        (self.0)(Probe::BeforeRead {
            demand,
            tile,
            range,
        });
    }
    fn before_reuse(&mut self, demand: Demand, tile: usize) {
        (self.0)(Probe::BeforeReuse { demand, tile });
    }
    fn before_world_reuse(&mut self, demand: Demand) {
        (self.0)(Probe::BeforeWorldReuse { demand });
    }
    fn rendered(&mut self, demand: Demand, world: &crate::scene::Generated, depth: &[f32]) {
        (self.0)(Probe::Rendered {
            demand,
            world,
            depth,
        });
    }
    fn before_ready(&mut self, demand: Demand) {
        (self.0)(Probe::BeforeReady { demand });
    }
    fn after_ready(&mut self, demand: Demand) {
        (self.0)(Probe::AfterReady { demand });
    }
    fn failed(&mut self, demand: Demand, depth: &[f32]) {
        (self.0)(Probe::Failed { demand, depth });
    }
}

struct Pins {
    atlas: SourceWitness,
    route: SourceWitness,
    context: Option<Box<SourceWitness>>,
}

impl Pins {
    fn check(&self) -> Result<()> {
        self.atlas.check()?;
        self.route.check()?;
        if let Some(context) = &self.context {
            context.check()?;
        }
        Ok(())
    }
}

struct Session<'a> {
    atlas: Source<'a>,
    route_file: Source<'a>,
    catalog: Catalog,
    route: Route,
    context: Option<StaticContext<'a>>,
    staging: Vec<u8>,
    // This marker is only meaningful for these two pinned Sources and the
    // bytes still in the one existing staging allocation.
    resident: Option<ResidentTile>,
    orbit: bool,
    renderer: Renderer,
    last_raster: Option<Demand>,
    // In the normal path the spare is lent by the presenter, drawn and
    // returned. A local error can keep the one spare with the worker.
    spare: Option<ColorSpare>,
}

impl<'a> Session<'a> {
    fn open(paths: &'a ViewerPaths, orbit: bool) -> Result<(Self, Pins)> {
        let mut atlas = Source::open(&paths.atlas)?;
        let mut route_file = Source::open(&paths.route)?;
        if atlas.stamp.same_inode(route_file.stamp) {
            return Err(error(
                "indexed_path",
                "window",
                "atlas and route must be distinct files",
            ));
        }
        let context_source = paths
            .context
            .as_deref()
            .map(|path| context::open_source(path, &atlas, &route_file))
            .transpose()?;
        let catalog = Catalog::read(&mut atlas)?;
        let route = Route::read(&mut route_file, catalog.entries.len())?;
        let context = context_source.map(StaticContext::prepare).transpose()?;
        let max = route
            .visits
            .iter()
            .flat_map(|visit| &visit.tiles)
            .map(|&tile| catalog.entries[tile].bytes)
            .max()
            .expect("validated indexed visits");
        let mut staging = allocated(max)?;
        if staging.capacity() > MAX_PAYLOAD {
            return Err(error(
                "indexed_budget",
                "atlas",
                "staging exceeds the fixed tile budget",
            ));
        }
        staging.resize(max, 0);
        let renderer = Renderer::new();
        #[cfg(test)]
        let renderer = {
            let mut renderer = renderer;
            renderer.enable_replay_phases();
            renderer
        };
        let pins = Pins {
            atlas: atlas.witness()?,
            route: route_file.witness()?,
            context: context
                .as_ref()
                .map(|area| area.source.witness().map(Box::new))
                .transpose()?,
        };
        Ok((
            Self {
                atlas,
                route_file,
                catalog,
                route,
                context,
                staging,
                resident: None,
                orbit,
                renderer,
                last_raster: None,
                spare: None,
            },
            pins,
        ))
    }

    fn check(&self) -> Result<()> {
        self.atlas.check()?;
        self.route_file.check()?;
        if let Some(context) = &self.context {
            context.check()?;
        }
        Ok(())
    }

    fn render(
        &mut self,
        mut job: Job,
        observer: &mut impl Observer,
        stopped: &AtomicBool,
    ) -> Result<IndexedFrame> {
        if let Some(spare) = job.spare.take() {
            debug_assert!(self.spare.is_none(), "the worker already has the one spare");
            self.spare = Some(spare);
        }
        self.check()?;
        // The finite command's 18-range receipt is unchanged. The viewer
        // only keeps this demand's at-most-two actual selected payload reads.
        self.atlas.receipt = Receipt::default();
        let demand = job.request.demand;
        let result = self.render_selected(job, observer, stopped);
        if result.is_ok() {
            observer.before_ready(demand);
        }
        // A global identity change outranks a stale or local tile error.
        self.check()?;
        result
    }

    fn render_selected(
        &mut self,
        job: Job,
        observer: &mut impl Observer,
        stopped: &AtomicBool,
    ) -> Result<IndexedFrame> {
        #[cfg(test)]
        let geometry_probe = GeometryProbe::start();
        let Request { demand, view } = job.request;
        let presented = job.presented.as_ref().map(|frame| frame.demand);
        let visit = self
            .route
            .visits
            .get(demand.visit)
            .ok_or_else(|| error("indexed_route", "window", "unknown authored visit"))?;
        let is_orbit = matches!(view, View::Orbit(_));
        let orbit_steps = match view {
            View::Authored => 0,
            View::Orbit(steps) => steps,
        };
        let camera = orbit_camera(visit.camera, self.route.light, orbit_steps)?;
        let retain = self.orbit
            || self
                .route
                .visits
                .iter()
                .enumerate()
                .any(|(i, v)| i != demand.visit && v.tiles == visit.tiles);
        // The request may rotate only an already displayed generation's
        // exact static world for this visit. A miss is never an implicit load.
        if is_orbit
            && (!self.orbit
                || !self.resident.as_ref().is_some_and(|r| {
                    r.demand.visit == demand.visit && r.is_presented(presented) && r.world.is_some()
                }))
        {
            return Err(orbit_state_error());
        }
        let prior = self.resident.take().filter(|r| r.is_presented(presented));
        let restore = prior.as_ref().map(|r| (r.demand, r.orbit_presented));
        let last_tile = prior.as_ref().map(|r| r.tile);
        // Consume and drop a different world here, before any allocations in
        // generate_selected. Only the original single raw tile survives a miss.
        let retained = prior
            .filter(|r| self.route.visits[r.demand.visit].tiles == visit.tiles)
            .and_then(|r| r.world.map(|world| (world, r.tile)));
        let (mut world, tile) = if let Some(retained) = retained {
            #[cfg(test)]
            observer.before_world_reuse(demand);
            if stopped.load(Ordering::Acquire) {
                return Err(worker_error("indexed viewer closed"));
            }
            // Exactly the same static tiles and fixed normalized route light;
            // recheck both live source stamps even though no payload is read.
            self.check()?;
            retained
        } else if is_orbit {
            return Err(orbit_state_error());
        } else {
            self.generate_selected(demand, last_tile, observer, stopped)?
        };
        world.camera = camera;
        #[cfg(test)]
        let geometry_work = geometry_probe.finish();
        if let Err(why) = Overlay::reserve(&mut world, self.context.as_ref()) {
            if is_orbit {
                let (demand, orbit_presented) = restore.expect("certified orbit world");
                self.resident = Some(ResidentTile {
                    demand,
                    orbit_presented,
                    tile,
                    world: Some(world),
                });
            }
            return Err(why);
        }
        let overlay = Overlay::new(&mut world, self.context.as_mut());
        let drawn_world = overlay.world();
        let mut colors = self.spare.take().unwrap_or_default();
        // Presentation controls world residency. CPU sky reuse is a separate
        // proof pairing this exact last raster (possibly superseded) and depth.
        let previous = match self.last_raster {
            Some(last) if colors.producer == Some(last) => IndexedPrevious::InPlace,
            Some(last) => job
                .presented
                .as_ref()
                .filter(|frame| frame.demand == last)
                .map_or(IndexedPrevious::Missing, |frame| {
                    IndexedPrevious::Borrowed(&frame.pixels)
                }),
            None => IndexedPrevious::Missing,
        };
        #[cfg(test)]
        let (before, started) = (
            colors.pixels.capacity() * size_of::<u32>(),
            std::time::Instant::now(),
        );
        let drawn = self
            .renderer
            .render_indexed_owned(drawn_world, WIDTH, HEIGHT, &mut colors.pixels, previous)
            .map_err(|why| error("render", "indexed frame", why));
        #[cfg(test)]
        let handoff = std::time::Instant::now();
        if let Err(why) = drawn {
            drop(overlay);
            self.last_raster = None;
            colors.producer = None;
            self.spare = Some(colors);
            if is_orbit {
                // A local draw/allocation failure did not change the
                // geometry. Leave that world available for a fresh orbit.
                let (demand, orbit_presented) = restore.expect("certified orbit world");
                self.resident = Some(ResidentTile {
                    demand,
                    orbit_presented,
                    tile,
                    world: Some(world),
                });
            }
            return Err(why);
        }
        self.last_raster = Some(demand);
        let pixels = colors.pixels;
        #[cfg(test)]
        let frame_transfer = {
            let elapsed = handoff.elapsed().as_nanos();
            let (renderer_kept_color, used_previous_sky) = self.renderer.indexed_color_profile();
            let (raster_ptr, borrowed_sky_bytes) = self.renderer.indexed_handoff_profile();
            let after = pixels.capacity() * size_of::<u32>();
            FrameTransfer {
                raster_capacity: after,
                raster_allocated: if before != after { after } else { 0 },
                payload_capacity: after,
                payload_allocated: 0,
                copied_bytes: 0,
                borrowed_sky_bytes,
                raster_ptr,
                ready_ptr: pixels.as_ptr() as usize,
                renderer_kept_color,
                used_previous_sky,
                raster_ns: (handoff - started).as_nanos(),
                handoff_ns: elapsed,
            }
        };
        #[cfg(test)]
        observer.rendered(demand, drawn_world, self.renderer.replay_frame().1);
        #[cfg(test)]
        let world_geometry_capacity_bytes = geometry_capacity(drawn_world);
        let (vertices, triangles) = context::counts(drawn_world);
        drop(overlay);
        let frame = IndexedFrame {
            demand,
            orbit_degrees: orbit_steps * ORBIT_STEP_DEG,
            pixels,
            tiles: self.route.visits[demand.visit].tiles.clone(),
            vertices,
            triangles,
            camera: world.camera,
            source_light: self.route.light, // Do not author Generated's normalized light.
            #[cfg(test)]
            read_ranges: std::mem::take(&mut self.atlas.receipt.read_ranges),
            #[cfg(test)]
            raw_staging_capacity_bytes: self.staging.capacity(),
            #[cfg(test)]
            geometry_work,
            #[cfg(test)]
            world_geometry_capacity_bytes,
            #[cfg(test)]
            renderer_capacity_bytes: self.renderer.memory_bytes(),
            #[cfg(test)]
            frame_transfer,
            #[cfg(test)]
            retained_world_capacity_bytes: if retain {
                if self.context.is_some() {
                    geometry_capacity(&world)
                } else {
                    world_geometry_capacity_bytes
                }
            } else {
                0
            },
        };
        self.resident = Some(ResidentTile {
            demand,
            orbit_presented: if is_orbit { presented } else { None },
            tile,
            world: retain.then_some(world),
        });
        Ok(frame)
    }

    fn generate_selected(
        &mut self,
        demand: Demand,
        resident_tile: Option<usize>,
        _observer: &mut impl Observer,
        stopped: &AtomicBool,
    ) -> Result<(Generated, usize)> {
        let visit = &self.route.visits[demand.visit];
        let hit = resident_tile.and_then(|r| visit.tiles.iter().position(|&tile| tile == r));
        // Materialize a hit before a miss can overwrite it. Actual misses
        // still read in authored order, and rendering keeps that same order.
        let order = if hit == Some(1) { [1, 0] } else { [0, 1] };
        let mut objects = allocated(visit.tiles.len())?;
        for i in order.into_iter().take(visit.tiles.len()) {
            let tile = visit.tiles[i];
            let entry = self.catalog.entries[tile];
            let reuse = hit == Some(i);
            #[cfg(test)]
            if reuse {
                _observer.before_reuse(demand, tile);
            } else {
                _observer.before_read(demand, tile, entry.extent());
            }
            if stopped.load(Ordering::Acquire) {
                return Err(worker_error("indexed viewer closed"));
            }
            self.route_file.check()?;
            let bytes = &mut self.staging[..entry.bytes];
            if reuse {
                self.atlas.check()?;
            } else {
                entry.read_validated(&mut self.atlas, bytes)?;
            }
            objects.push(entry.object(tile, bytes)?);
        }
        if order[0] != 0 {
            objects.swap(0, 1);
        }
        if stopped.load(Ordering::Acquire) {
            return Err(worker_error("indexed viewer closed"));
        }
        self.check()?;
        let world = Scene {
            version: 1,
            stock_athletic_top: None,
            trace_media: None,
            images: Vec::new(),
            light: self.route.light,
            point_lights: Vec::new(),
            glass: Vec::new(),
            instances: Vec::new(),
            camera: visit.camera,
            objects,
        }
        .generate()
        .map_err(|why| error("indexed_geometry", "atlas", why))?;
        // A world hit left the marker unchanged; on this build path the only
        // raw bytes left are those for the last materialized tile.
        Ok((world, visit.tiles[order[visit.tiles.len() - 1]]))
    }
}

#[cfg(test)]
fn geometry_capacity(world: &Generated) -> usize {
    world.meshes.capacity() * size_of::<crate::scene::Mesh>()
        + world
            .meshes
            .iter()
            .map(|m| {
                m.vertices.capacity() * size_of::<crate::scene::Vertex>()
                    + m.indices.capacity() * size_of::<u32>()
            })
            .sum::<usize>()
}

fn orbit_state_error() -> SceneError {
    error(
        "indexed_orbit_state",
        "window",
        "visit is not resident and presented",
    )
}

fn orbit_camera(base: Camera, light: crate::scene::Light, steps: i8) -> Result<Camera> {
    if steps == 0 {
        return Ok(base); // Authored visit and Reset preserve exact camera bits.
    }
    debug_assert!((-ORBIT_STEPS..=ORBIT_STEPS).contains(&steps));
    let (sin, cos) = f64::from(steps * ORBIT_STEP_DEG).to_radians().sin_cos();
    let x = f64::from(base.target.x);
    let z = f64::from(base.target.z);
    let dx = f64::from(base.eye.x) - x;
    let dz = f64::from(base.eye.z) - z;
    let mut camera = base;
    camera.eye.x = (x + (dx * cos + dz * sin)) as f32;
    camera.eye.z = (z + (dz * cos - dx * sin)) as f32;
    // The rotated eye may cross the native coordinate limits even when the
    // original authored camera fits. Use the same native validator, without
    // constructing/cloning geometry or involving any range reads.
    Scene {
        version: 1,
        stock_athletic_top: None,
        trace_media: None,
        images: Vec::new(),
        light,
        point_lights: Vec::new(),
        glass: Vec::new(),
        instances: Vec::new(),
        camera,
        objects: Vec::new(),
    }
    .validate()
    .map_err(|why| error("indexed_orbit_camera", "window", why))?;
    Ok(camera)
}

struct Opened {
    count: usize,
    pins: Pins,
}

enum Message {
    Opened(Result<Opened>),
    Visit(Demand, Result<Arc<IndexedFrame>>),
}

struct Outbox {
    messages: SyncSender<Message>,
    signal: UnixStream,
}

impl Outbox {
    fn send(&mut self, message: Message) -> bool {
        if self.messages.send(message).is_err() {
            return false;
        }
        // Publish the mailbox first. A full nonblocking socket already has
        // an unread wake, and Interrupted must never drop the only wake.
        loop {
            match self.signal.write(&[1]) {
                Ok(1) => return true,
                Err(why) if why.kind() == io::ErrorKind::Interrupted => continue,
                Err(why) if why.kind() == io::ErrorKind::WouldBlock => return true,
                _ => return false,
            }
        }
    }
}

struct ViewerPaths {
    atlas: PathBuf,
    route: PathBuf,
    context: Option<PathBuf>,
}

impl ViewerPaths {
    fn resolve(&self) -> Result<Self> {
        Ok(Self {
            atlas: resolve_leaf(&self.atlas)?,
            route: resolve_leaf(&self.route)?,
            context: self.context.as_deref().map(resolve_leaf).transpose()?,
        })
    }
}

fn serve(
    paths: ViewerPaths,
    jobs: Receiver<Job>,
    mut out: Outbox,
    stopped: Arc<AtomicBool>,
    orbit: bool,
    mut observer: impl Observer,
) {
    if stopped.load(Ordering::Acquire) {
        return;
    }
    let paths = match paths.resolve() {
        Ok(paths) => paths,
        Err(why) => {
            out.send(Message::Opened(Err(why)));
            return;
        }
    };
    let (mut session, pins) = match Session::open(&paths, orbit) {
        Ok(session) => session,
        Err(why) => {
            out.send(Message::Opened(Err(why)));
            return;
        }
    };
    if !out.send(Message::Opened(Ok(Opened {
        count: session.route.visits.len(),
        pins,
    }))) {
        return;
    }
    while let Ok(job) = jobs.recv() {
        if stopped.load(Ordering::Acquire) {
            break;
        }
        let demand = job.request.demand;
        let result = session.render(job, &mut observer, &stopped);
        if stopped.load(Ordering::Acquire) {
            break;
        }
        let terminal = result
            .as_ref()
            .is_err_and(|why| why.code == "indexed_changed");
        #[cfg(test)]
        if result.is_ok() {
            // Both worker checks already succeeded; the UI has not yet
            // received or promoted the verified terminal.
            observer.after_ready(demand);
        } else {
            observer.failed(demand, session.renderer.replay_frame().1);
        }
        // The Job (and its temporary read-only presenter Arc) has already
        // dropped. No reader holds a retired frame when the UI detaches it.
        if !out.send(Message::Visit(demand, result.map(Arc::new))) || terminal {
            break;
        }
    }
}

fn worker_error(why: impl std::fmt::Display) -> SceneError {
    error("indexed_view_worker", "window", why)
}

struct Worker {
    jobs: SyncSender<Job>,
    messages: Receiver<Message>,
    wake: UnixStream,
    stopped: Arc<AtomicBool>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.stopped.store(true, Ordering::Release);
    }
}

pub(crate) struct IndexedViewer {
    worker: Option<Worker>,
    pins: Option<Pins>,
    count: Option<usize>,
    generation: u64,
    orbit: bool,
    has_context: bool,
    wanted: Option<Request>,
    running: Option<Demand>,
    staged: Option<Arc<IndexedFrame>>,
    current: Option<Arc<IndexedFrame>>,
    spare: Option<ColorSpare>,
    failure: Option<(Option<usize>, View, SceneError)>,
}

impl IndexedViewer {
    pub(crate) fn open(atlas: &Path, route: &Path) -> Result<Self> {
        Self::start(atlas, route, None, false, ())
    }

    pub(crate) fn open_orbit(atlas: &Path, route: &Path) -> Result<Self> {
        Self::start(atlas, route, None, true, ())
    }

    pub(crate) fn open_context(
        atlas: &Path,
        route: &Path,
        context: &Path,
        orbit: bool,
    ) -> Result<Self> {
        Self::start(atlas, route, Some(context), orbit, ())
    }

    #[cfg(test)]
    pub(crate) fn with_hook(
        atlas: &Path,
        route: &Path,
        hook: impl for<'a> FnMut(Probe<'a>) + Send + 'static,
    ) -> Result<Self> {
        Self::start(atlas, route, None, false, Observed(hook))
    }

    #[cfg(test)]
    pub(crate) fn with_orbit_hook(
        atlas: &Path,
        route: &Path,
        hook: impl for<'a> FnMut(Probe<'a>) + Send + 'static,
    ) -> Result<Self> {
        Self::start(atlas, route, None, true, Observed(hook))
    }

    #[cfg(test)]
    pub(crate) fn with_context_hook(
        atlas: &Path,
        route: &Path,
        context: &Path,
        orbit: bool,
        hook: impl for<'a> FnMut(Probe<'a>) + Send + 'static,
    ) -> Result<Self> {
        Self::start(atlas, route, Some(context), orbit, Observed(hook))
    }

    fn start(
        atlas: &Path,
        route: &Path,
        context: Option<&Path>,
        orbit: bool,
        observer: impl Observer,
    ) -> Result<Self> {
        let (wake, signal) = UnixStream::pair().map_err(worker_error)?;
        wake.set_nonblocking(true).map_err(worker_error)?;
        signal.set_nonblocking(true).map_err(worker_error)?;
        let (jobs, requests) = mpsc::sync_channel(1);
        let (out, messages) = mpsc::sync_channel(1);
        let has_context = context.is_some();
        let paths = ViewerPaths {
            atlas: atlas.to_path_buf(),
            route: route.to_path_buf(),
            context: context.map(Path::to_path_buf),
        };
        let stopped = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stopped);
        // Endpoint drop cancels publication and releases a blocked sender
        // or parked worker. The UI never joins a read/render in progress.
        drop(
            thread::Builder::new()
                .name("rozz-indexed-view".into())
                .spawn(move || {
                    serve(
                        paths,
                        requests,
                        Outbox {
                            messages: out,
                            signal,
                        },
                        worker_stop,
                        orbit,
                        observer,
                    )
                })
                .map_err(worker_error)?,
        );
        Ok(Self {
            worker: Some(Worker {
                jobs,
                messages,
                wake,
                stopped,
            }),
            pins: None,
            count: None,
            generation: 0,
            orbit,
            has_context,
            wanted: None,
            running: None,
            staged: None,
            current: None,
            spare: None,
            failure: None,
        })
    }

    pub(crate) fn visit_count(&self) -> Option<usize> {
        self.count
    }
    pub(crate) fn current(&self) -> Option<&IndexedFrame> {
        self.current.as_deref()
    }
    pub(crate) fn ready(&self) -> Option<&IndexedFrame> {
        self.staged.as_deref()
    }

    #[cfg(test)]
    pub(crate) fn parked_color_bytes(&self) -> usize {
        self.spare
            .as_ref()
            .map_or(0, |s| s.pixels.capacity() * size_of::<u32>())
    }

    fn recycle(&mut self, frame: Arc<IndexedFrame>) {
        if let Some(frame) = Arc::into_inner(frame) {
            debug_assert!(self.spare.is_none(), "only one retired RGB backing");
            self.spare = Some(ColorSpare {
                producer: Some(frame.demand),
                pixels: frame.pixels,
            });
        }
    }
    pub(crate) fn target(&self) -> Option<usize> {
        self.wanted.map(|job| job.demand.visit)
    }
    pub(crate) fn orbit_enabled(&self) -> bool {
        self.orbit
    }
    pub(crate) fn orbit_target(&self) -> Option<i8> {
        match self.wanted?.view {
            View::Orbit(steps) => Some(steps * ORBIT_STEP_DEG),
            View::Authored => None,
        }
    }
    pub(crate) fn error(&self) -> Option<&SceneError> {
        self.failure.as_ref().map(|(_, _, why)| why)
    }
    pub(crate) fn failure_visit(&self) -> Option<usize> {
        self.failure.as_ref().and_then(|(visit, _, _)| *visit)
    }
    pub(crate) fn pending(&self) -> bool {
        self.worker.is_some() && (self.count.is_none() || self.wanted.is_some())
    }
    pub(crate) fn is_open(&self) -> bool {
        self.worker.is_some()
    }
    pub(crate) fn wake_fd(&self) -> Option<BorrowedFd<'_>> {
        self.worker.as_ref().map(|w| w.wake.as_fd())
    }

    pub(crate) fn can_capture(&self, displayed: Option<Demand>) -> bool {
        self.orbit
            && !self.has_context
            && self.is_open()
            && self.pins.is_some()
            && self.wanted.is_none()
            && self.running.is_none()
            && self.staged.is_none()
            && self.failure.is_none()
            && displayed
                .is_some_and(|stamp| self.current.as_ref().is_some_and(|f| f.demand == stamp))
    }

    pub(crate) fn capture(&mut self, displayed: Demand, output: CaptureOutput<'_>) -> Result<()> {
        self.capture_with(displayed, output, || Ok(()))
    }

    pub(crate) fn capture_with(
        &mut self,
        displayed: Demand,
        output: CaptureOutput<'_>,
        before_link: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        if !self.can_capture(Some(displayed)) {
            return Err(error(
                "indexed_capture_state",
                CAPTURE_ROUTE_FLAG,
                "capture needs the current idle, presented indexed frame",
            ));
        }
        let pins = self.pins.as_ref().expect("checked capture witnesses");
        let frame = self.current.as_ref().expect("checked capture frame");
        let result = (|| {
            pins.check()?;
            let bytes = Route::capture(frame.camera, frame.source_light, &frame.tiles)?;
            output.publish(&bytes, || {
                before_link()?;
                pins.check()
            })
        })();
        if let Err(why) = &result {
            if why.code == "indexed_changed" {
                self.fail(
                    Some(displayed.visit),
                    error(why.code, &why.path, &why.message),
                );
            }
        }
        result
    }

    pub(crate) fn request(&mut self, visit: usize) -> Result<bool> {
        let Some(count) = self.count.filter(|_| self.worker.is_some()) else {
            return Ok(false);
        };
        if visit >= count {
            return Err(error("indexed_route", "window", "unknown authored visit"));
        }
        if self.target() == Some(visit)
            || (self.wanted.is_none()
                && self.failure.is_none()
                && self
                    .current
                    .as_ref()
                    .is_some_and(|frame| frame.demand.visit == visit))
        {
            return Ok(false);
        }
        self.enqueue(visit, View::Authored)
    }

    pub(crate) fn request_orbit(&mut self, input: OrbitInput) -> Result<bool> {
        let Some(frame) = self
            .current
            .as_ref()
            .filter(|_| self.orbit && self.is_open())
        else {
            return Ok(false);
        };
        let visit = frame.demand.visit;
        let steps = match self.wanted {
            Some(Request {
                demand,
                view: View::Orbit(steps),
            }) if demand.visit == visit => steps,
            // Navigation owns the worker until an authored visit presents.
            Some(_) => return Ok(false),
            None => {
                if self
                    .failure
                    .as_ref()
                    .is_some_and(|(_, mode, _)| matches!(mode, View::Authored))
                {
                    // The old displayed pixels may outlive their one backing
                    // world after a different authored visit failed to load.
                    return Ok(false);
                }
                frame.orbit_degrees / ORBIT_STEP_DEG
            }
        };
        let next = match input {
            OrbitInput::Left => (steps - 1).max(-ORBIT_STEPS),
            OrbitInput::Right => (steps + 1).min(ORBIT_STEPS),
            OrbitInput::Reset => 0,
        };
        if steps == next && self.failure.is_none() {
            return Ok(false);
        }
        self.enqueue(visit, View::Orbit(next))
    }

    fn enqueue(&mut self, visit: usize, view: View) -> Result<bool> {
        self.generation = self
            .generation
            .checked_add(1)
            .ok_or_else(|| worker_error("indexed demand limit reached"))?;
        self.wanted = Some(Request {
            demand: Demand {
                generation: self.generation,
                visit,
            },
            view,
        });
        if let Some(discarded) = self.staged.take() {
            self.recycle(discarded);
        }
        self.failure = None;
        self.dispatch();
        Ok(true)
    }

    fn dispatch(&mut self) {
        if self.staged.is_some() {
            return;
        }
        if let (None, Some(request), Some(worker)) = (self.running, self.wanted, &self.worker) {
            // Only a successful presenter promotes current. Never lend
            // residency authority to a staged or superseded completion.
            let demand = request.demand;
            let job = Job {
                request,
                presented: self.current.as_ref().map(Arc::clone),
                spare: self.spare.take(),
            };
            if worker.jobs.try_send(job).is_ok() {
                self.running = Some(demand);
            } else {
                self.fail(
                    Some(demand.visit),
                    worker_error("worker could not accept an indexed visit"),
                );
            }
        }
    }

    fn drain_wake(&mut self) {
        let Some(worker) = &mut self.worker else {
            return;
        };
        let mut bytes = [0; 32];
        loop {
            match worker.wake.read(&mut bytes) {
                Ok(0) => break,
                Ok(_) => {}
                Err(why) if why.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
    }

    pub(crate) fn stage_ready(&mut self) -> bool {
        // Drain before inspecting the mailbox. An enqueue racing with this
        // read either is consumed below or retains a new readable wake.
        self.drain_wake();
        let mut changed = false;
        while let Some(worker) = &self.worker {
            match worker.messages.try_recv() {
                Ok(event) => {
                    self.accept(event);
                    changed = true;
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    self.fail(self.target(), worker_error("indexed worker stopped"));
                    return true;
                }
            }
        }
        changed
    }

    #[cfg(test)]
    pub(crate) fn wait_event(&mut self, timeout: std::time::Duration) -> bool {
        let changed = self.wait_ready_for_test(timeout);
        if let Some(expected) = self.ready().map(|frame| frame.demand) {
            self.submit_ready(expected, |_, _| Ok::<(), std::convert::Infallible>(()))
                .expect("infallible test presenter");
        }
        changed
    }

    #[cfg(test)]
    pub(crate) fn wait_ready_for_test(&mut self, timeout: std::time::Duration) -> bool {
        self.drain_wake();
        let Some(worker) = &self.worker else {
            return false;
        };
        match worker.messages.recv_timeout(timeout) {
            Ok(event) => {
                self.accept(event);
                true
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                self.fail(self.target(), worker_error("indexed worker stopped"));
                true
            }
            Err(mpsc::RecvTimeoutError::Timeout) => false,
        }
    }

    pub(crate) fn submit_ready<E>(
        &mut self,
        expected: Demand,
        present: impl FnOnce(&Self, &IndexedFrame) -> std::result::Result<(), E>,
    ) -> std::result::Result<bool, E> {
        let Some(frame) = self
            .staged
            .as_ref()
            .filter(|f| f.demand == expected && self.wanted.is_some_and(|w| w.demand == expected))
        else {
            return Ok(false);
        };
        // A staged worker result is not yet a displayed frame. Sample both
        // pinned sources again at the actual presenter, without rereading
        // payloads. This is a last check, not a lock or display-time snapshot.
        let checked = self
            .pins
            .as_ref()
            .ok_or_else(|| worker_error("indexed presenter lost its source witnesses"))
            .and_then(Pins::check);
        if let Err(why) = checked {
            self.fail(Some(expected.visit), why);
            return Ok(false);
        }
        present(self, frame)?;
        let promoted = self.staged.take().expect("checked staged frame");
        if let Some(retired) = self.current.replace(promoted) {
            self.recycle(retired);
        }
        self.wanted = None;
        self.failure = None;
        Ok(true)
    }

    fn accept(&mut self, event: Message) {
        match event {
            Message::Opened(Ok(opened)) => {
                if let Err(why) = opened.pins.check() {
                    self.fail(None, why);
                    return;
                }
                self.pins = Some(opened.pins);
                self.count = Some(opened.count);
                if let Err(why) = self.request(0) {
                    self.fail(Some(0), why);
                }
            }
            Message::Opened(Err(why)) => self.fail(None, why),
            Message::Visit(demand, result) => {
                let result = match result {
                    Err(why) if why.code == "indexed_changed" => {
                        self.fail(Some(demand.visit), why);
                        return;
                    }
                    result => result,
                };
                if let Some(why) = self.pins.as_ref().and_then(|pins| pins.check().err()) {
                    self.fail(Some(demand.visit), why);
                    return;
                }
                if self.running.take() != Some(demand) {
                    self.fail(
                        Some(demand.visit),
                        worker_error("unexpected indexed completion token"),
                    );
                    return;
                }
                if let Some(request) = self.wanted.filter(|w| w.demand == demand) {
                    match result {
                        Ok(frame) if frame.demand == demand => {
                            self.staged = Some(frame);
                        }
                        Ok(_) => self.fail(
                            Some(demand.visit),
                            worker_error("indexed frame token changed"),
                        ),
                        Err(why) => {
                            self.wanted = None;
                            self.failure = Some((Some(demand.visit), request.view, why));
                        }
                    }
                } else if let Ok(discarded) = result {
                    if discarded.demand == demand {
                        self.recycle(discarded);
                    }
                }
                self.dispatch();
            }
        }
    }

    fn fail(&mut self, visit: Option<usize>, why: SceneError) {
        self.close();
        self.failure = Some((visit, View::Authored, why));
    }

    pub(crate) fn close(&mut self) {
        self.worker = None;
        self.pins = None;
        self.running = None;
        self.wanted = None;
        self.staged = None;
        self.spare = None;
    }
}
