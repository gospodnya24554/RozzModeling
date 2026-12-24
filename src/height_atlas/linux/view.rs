//! Direct, bounded authored height demand. Never generates procedural heights;
//! the previous matching camera/color/depth is untouched until presentation.
mod checked_records;
mod landmarks;

pub(crate) mod person_place;

use crate::{
    error,
    scene::{Placement, Terrain},
    Result,
};

#[cfg(feature = "desktop")]
use self::checked_records::CheckedRecords;
#[cfg(feature = "desktop")]
use super::{grid, Source, BLOCK_BYTES, HEADER_BYTES};
#[cfg(feature = "desktop")]
use crate::{
    height_atlas::Stats,
    render::Renderer,
    scene::{Camera, Generated, Geometry, Light, Mesh, Scene},
};
#[cfg(feature = "desktop")]
use glam::Vec3;
#[cfg(feature = "desktop")]
use std::path::Path;

pub(crate) const WIDTH: u32 = 640;
pub(crate) const HEIGHT: u32 = 360;
#[cfg(feature = "desktop")]
const MAX_DESCRIPTOR: u64 = 64 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Packet {
    pub(crate) min: [i32; 2],
    pub(crate) chunks: [u32; 2],
}

struct Axis {
    min: i32,
    borders: Vec<f32>,
}
impl Axis {
    fn new(min: i32, borders: impl IntoIterator<Item = f32>) -> Result<Self> {
        let borders: Vec<_> = borders.into_iter().collect();
        if borders.len() < 2
            || borders.iter().any(|f| !f.is_finite())
            || borders.windows(2).any(|p| p[0] >= p[1])
        {
            return Err(error(
                "atlas_view_layout",
                "objects[0].geometry",
                "emitted tile boundaries must be finite and strictly increasing",
            ));
        }
        Ok(Self { min, borders })
    }
    /// Inclusive lower border, exclusive upper border, including the outermost tiles.
    fn own(&self, v: f32) -> Result<(i32, u32)> {
        if !v.is_finite() || v < self.borders[0] || v >= self.borders[self.borders.len() - 1] {
            return Err(error(
                "atlas_view_bounds",
                "camera.target",
                "target is outside the saved half-open finite terrain window",
            ));
        }
        let i = self.borders.partition_point(|&b| b <= v) - 1;
        Ok((
            self.min + i as i32,
            (self.borders.len() - 1 - i).min(2) as u32,
        ))
    }
}
struct Region {
    axis: [Axis; 2],
}
impl Region {
    fn new(t: &Terrain, p: &Placement) -> Result<Self> {
        let axis = |i: usize, origin: f32| {
            let min = t.min_chunk[i];
            Axis::new(
                min,
                (min..=min + t.chunks[i] as i32).map(|coord| t.world_tile_border(origin, coord)),
            )
        };
        Ok(Self {
            axis: [axis(0, p.position.x)?, axis(1, p.position.z)?],
        })
    }
    fn packet(&self, target: [f32; 2]) -> Result<Packet> {
        let (x, w) = self.axis[0].own(target[0])?;
        let (z, h) = self.axis[1].own(target[1])?;
        Ok(Packet {
            min: [x, z],
            chunks: [w, h],
        })
    }
}

#[cfg(feature = "desktop")]
pub(crate) struct Frame {
    pub(crate) camera: Camera,
    pub(crate) packet: Packet,
    pub(crate) rgb: Vec<u32>,
    pub(crate) depth: Vec<f32>,
    pub(crate) stats: Stats,
    records: CheckedRecords,
    reused_records: usize,
}

#[cfg(feature = "desktop")]
#[derive(serde::Serialize)]
pub(crate) struct DemandStats {
    header_bytes: usize,
    height_reads: usize,
    logical_height_bytes: usize,
    reused_records: usize,
    packet_payload_bytes: usize,
    packet_metadata_bytes: usize,
}

#[cfg(feature = "desktop")]
impl Frame {
    pub(crate) fn demand_stats(&self) -> DemandStats {
        // Per successful staged packet. The one startup header is separate.
        let byte_count = self.stats.logical_bytes - HEADER_BYTES;
        let read_count = self.stats.read_requests - 1;
        debug_assert_eq!(byte_count, read_count * BLOCK_BYTES);
        debug_assert_eq!(
            self.records.payload_bytes(),
            (read_count + self.reused_records) * BLOCK_BYTES,
        );
        DemandStats {
            header_bytes: HEADER_BYTES,
            height_reads: read_count,
            logical_height_bytes: byte_count,
            reused_records: self.reused_records,
            packet_payload_bytes: self.records.payload_bytes(),
            packet_metadata_bytes: self.records.metadata_bytes(),
        }
    }
}

#[cfg(feature = "desktop")]
pub(crate) struct Viewport<'a> {
    scene_file: Source<'a>,
    atlas: Source<'a>,
    // The pinned descriptor remains authoritative. After setup the retained
    // parsed scene contains only the terrain; static mesh arrays live here.
    scene: Scene,
    landmark_meshes: Vec<Mesh>,
    landmark_ids: Vec<String>,
    region: Region,
    chunk_size: f32,
    pub(crate) home: Camera,
    staged: Option<Frame>,
    pub(crate) current: Option<Frame>,
}

#[cfg(feature = "desktop")]
impl<'a> Viewport<'a> {
    pub(crate) fn open(scene_path: &'a Path, atlas_path: &'a Path) -> Result<Self> {
        let scene_error =
            |e: crate::SceneError| error("atlas_view_source", scene_path.display(), e.message);
        let mut scene_file = Source::open_read_only(scene_path).map_err(scene_error)?;
        if !(2..=MAX_DESCRIPTOR).contains(&scene_file.stamp.size) {
            return Err(error(
                "atlas_view_budget",
                "--scene",
                "one height-view descriptor must fit in 64 KiB",
            ));
        }
        let mut bytes = vec![0; scene_file.stamp.size as usize];
        scene_file.read(0, &mut bytes).map_err(scene_error)?;
        let text =
            std::str::from_utf8(&bytes).map_err(|why| error("invalid_json", "--scene", why))?;
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        if !text.trim_start().starts_with('{') {
            return Err(error(
                "invalid_json",
                "--scene",
                "expected a named scene object",
            ));
        }
        let mut scene: Scene =
            serde_json::from_str(text).map_err(|why| error("invalid_json", "--scene", why))?;
        // Reject non-profile generators and image tables before native validation.
        let landmarks::Profile {
            terrain_slot,
            terrain,
            counts,
        } = landmarks::profile(&scene)?;
        scene.validate_persistable()?;
        let home = scene.camera;
        let region = Region::new(terrain, &Placement::from(&scene.objects[terrain_slot]))?;
        region.packet([home.target.x, home.target.z])?;
        let chunk_size = terrain.chunk_size;
        let mut atlas = Source::open_read_only(atlas_path)?;
        if atlas.stamp.dev == scene_file.stamp.dev && atlas.stamp.ino == scene_file.stamp.ino {
            return Err(error(
                "atlas_view_alias",
                "--height-atlas",
                "scene and atlas are the same file",
            ));
        }
        let mut header = [0; HEADER_BYTES];
        atlas.read(0, &mut header)?;
        // Validate that the whole *declared* finite scene extent is represented.
        // Payload records outside the first demand are deliberately not scanned.
        grid(&header, atlas.stamp.size, terrain)?;

        // Native materials/mesh validation once. The terrain is excluded from
        // all native tessellation, so no procedural fallback can appear.
        let (landmark_meshes, landmark_ids) = if scene.objects.len() == 1 {
            (Vec::new(), Vec::new())
        } else {
            let ids = scene
                .objects
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != terrain_slot)
                .map(|(_, object)| object.id.clone())
                .collect::<Vec<_>>();
            let meshes = scene
                .generate_excluding(&[scene.objects[terrain_slot].id.as_str()])?
                .meshes;
            let actual = [
                meshes.iter().map(|m| m.vertices.len()).sum::<usize>(),
                meshes.iter().map(|m| m.indices.len() / 3).sum::<usize>(),
            ];
            if meshes.len() != ids.len() || actual != counts {
                return Err(error(
                    "atlas_view_scope",
                    "--scene",
                    "a static landmark did not emit exactly its validated native mesh",
                ));
            }
            (meshes, ids)
        };
        if !landmark_ids.is_empty() {
            let direct_terrain = scene.objects.swap_remove(terrain_slot);
            scene.objects = vec![direct_terrain];
        }
        let view = Self {
            scene_file,
            atlas,
            home,
            chunk_size,
            scene,
            landmark_meshes,
            landmark_ids,
            region,
            staged: None,
            current: None,
        };
        view.check()?;
        Ok(view)
    }
    fn check(&self) -> Result<()> {
        self.scene_file.check().map_err(|_| {
            error(
                "atlas_view_changed",
                "--scene",
                "the saved scene was changed or replaced",
            )
        })?;
        self.atlas.check()
    }
    pub(crate) fn landmark_ids(&self) -> &[String] {
        &self.landmark_ids
    }

    pub(crate) fn pan(&self, dx: i8, dz: i8) -> Camera {
        let cam = self.current.as_ref().map_or(self.home, |f| f.camera);
        let delta = Vec3::new(f32::from(dx), 0., f32::from(dz)) * (self.chunk_size * 0.5);
        Camera {
            target: cam.target + delta,
            eye: cam.eye + delta,
            ..cam
        }
    }
    pub(crate) fn stage(&mut self, camera: Camera) -> Result<()> {
        // A superseding invalid request cannot leave a publishable old candidate.
        self.staged = None;
        self.check()?;
        let packet = self.region.packet([camera.target.x, camera.target.z])?;
        let mut visit = self.scene.clone();
        visit.camera = camera;
        // A camera move must still satisfy native coordinate and projection limits.
        visit.validate()?;
        let o = &mut visit.objects[0];
        let placement = Placement::from(&*o);
        let Geometry::Terrain(t) = &mut o.geometry else {
            unreachable!("checked direct terrain")
        };
        t.min_chunk = packet.min;
        t.chunks = packet.chunks;
        self.atlas.logical = 0;
        self.atlas.reads = 0;
        // A superseded or unacknowledged packet never participates, even if
        // earlier staging finished every read and the render.
        let acknowledged = self.current.as_ref().map(|f| &f.records);
        let (window, records, reused_records) =
            CheckedRecords::load(&mut self.atlas, t, placement.position.y, acknowledged)?;
        let meshes = t.generate_from_atlas(&placement, &camera, &window);
        let stats = Stats {
            file_bytes: self.atlas.stamp.size,
            logical_bytes: self.atlas.logical,
            read_requests: self.atlas.reads,
            retained_sample_bytes: window.samples.capacity() * size_of::<f32>(),
            // Blocks are read directly into the staged packet; account for its
            // storage separately in the viewport-specific demand receipt.
            staging_bytes: HEADER_BYTES,
        };
        drop(window);
        let mut world = Generated {
            meshes,
            camera,
            light: Light {
                direction: self.scene.light.direction.normalize(),
                ..self.scene.light
            },
        };
        // Keep terrain tile order first, then context in authored row order.
        // Transfer the resident mesh owners, not copies of their backing arrays.
        let terrain_mesh_count = world.meshes.len();
        world.meshes.append(&mut self.landmark_meshes);
        #[cfg(test)]
        super::read_probe::geometry(&world);
        let mut renderer = Renderer::new();
        let rendered = renderer.render(&world, &camera, WIDTH, HEIGHT).map(|_| ());
        // Repatriate the exact resident arrays *before* returning any renderer
        // or later input-pin error. They never enter a staged/current receipt.
        self.landmark_meshes
            .extend(world.meshes.drain(terrain_mesh_count..));
        rendered.map_err(|why| error("atlas_view_render", "window", why))?;
        let (rgb, depth) = renderer.into_atlas_planes();
        self.check()?;
        self.staged = Some(Frame {
            camera,
            packet,
            rgb,
            depth,
            stats,
            records,
            reused_records,
        });
        Ok(())
    }
    pub(crate) fn present(&mut self, submit: impl FnOnce(&[u32]) -> Result<()>) -> Result<()> {
        let frame = self.staged.take().ok_or_else(|| {
            error(
                "atlas_view_no_frame",
                "window",
                "no complete candidate to submit",
            )
        })?;
        self.check()?;
        submit(&frame.rgb)?;
        // The native pump may observe closure, or a source may change while
        // it runs. The adapter restores current on a failed acknowledgement.
        self.check()?;
        self.current = Some(frame);
        Ok(())
    }
}
#[cfg(all(test, feature = "desktop"))]
mod tests;
