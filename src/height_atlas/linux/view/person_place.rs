//! Finite authored place: two checked demands become one stable six-tile world.
use super::{
    super::{grid, AtlasPin, Source, Stamp, BLOCK_BYTES, HEADER_BYTES},
    checked_records::CheckedRecords,
    landmarks, Packet, Region,
};
pub(crate) use super::{HEIGHT, WIDTH};
use crate::{
    error,
    scene::{Generated, Light, Mesh, Placement, Scene},
    Result,
};
use std::{collections::BTreeMap, fs::File, path::Path};

const ANCHORS: [[i32; 2]; 2] = [[-2, -1], [-2, 0]];
const TILES: [[i32; 2]; 6] = [[-2, -1], [-1, -1], [-2, 0], [-1, 0], [-2, 1], [-1, 1]];
const RESOLUTION: u32 = 16;

#[derive(Clone, Copy)]
pub(crate) struct Bounds([[f32; 2]; 2]);

impl Bounds {
    pub(crate) fn checked(rect: [[f32; 2]; 2]) -> Result<Self> {
        if rect.iter().flatten().any(|v| !v.is_finite())
            || (0..2).any(|axis| rect[0][axis] >= rect[1][axis])
        {
            return Err(error(
                "person_place_corridor",
                "corridor_xz",
                "expected finite, strictly ordered X/Z bounds",
            ));
        }
        Ok(Self(rect))
    }

    pub(crate) fn contains(self, [x, z]: [f32; 2]) -> bool {
        let [[lx, lz], [hx, hz]] = self.0;
        x >= lx && x < hx && z >= lz && z < hz
    }

    fn covers(self, sub: Self) -> bool {
        self.contains(sub.0[0]) && (0..2).all(|axis| sub.0[1][axis] <= self.0[1][axis])
    }

    fn meets(self, a: [f32; 2], b: [f32; 2]) -> bool {
        // Conservative for a level test: include both triangles of every cell
        // touching the closed corridor, including exact seam/border contact.
        (0..2).all(|i| a[i] <= self.0[1][i] && b[i] >= self.0[0][i])
    }
}

#[derive(serde::Serialize)]
pub(crate) struct Demand {
    min: [i32; 2],
    chunks: [u32; 2],
    header_bytes: usize,
    height_reads: usize,
    logical_height_bytes: usize,
    reused_records: usize,
    packet_payload_bytes: usize,
    packet_metadata_bytes: usize,
}

pub(crate) struct Place<'a> {
    pub(crate) world: Generated,
    pub(crate) union_bounds: Bounds,
    pub(crate) union_tiles: [[i32; 2]; 6],
    pub(crate) landmark_ids: [String; 2],
    pub(crate) demands: [Demand; 2],
    pub(crate) startup_header_bytes: usize,
    pub(crate) positioned_reads: usize,
    pub(crate) logical_bytes: usize,
    pub(crate) pin: AtlasPin<'a>,
}

fn scope(why: &'static str) -> crate::SceneError {
    error("person_place_atlas_scope", "--scene", why)
}

fn same_mesh(a: &Mesh, b: &Mesh) -> bool {
    a == b
        && a.vertices.iter().zip(&b.vertices).all(|(m, n)| {
            m.position.to_array().map(f32::to_bits) == n.position.to_array().map(f32::to_bits)
                && m.normal.to_array().map(f32::to_bits) == n.normal.to_array().map(f32::to_bits)
        })
}

fn check_datum(meshes: &[Mesh], corridor: Bounds, floor: f32) -> Result<()> {
    let bad = || {
        error(
            "person_place_datum",
            "--height-atlas",
            "corridor triangles are not the exact authored level datum",
        )
    };
    let mut intersects = false;
    for mesh in meshes {
        if mesh.vertices.len() != 17 * 17 || mesh.indices.len() != 16 * 16 * 6 {
            return Err(scope(
                "an admitted N16 tile did not keep full native detail",
            ));
        }
        for tri in mesh.indices.as_chunks::<3>().0 {
            let p = tri.map(|index| mesh.vertices[index as usize].position);
            let min = p[0].min(p[1]).min(p[2]);
            let max = p[0].max(p[1]).max(p[2]);
            if corridor.meets([min.x, min.z], [max.x, max.z]) {
                intersects = true;
                if p.iter().any(|pos| pos.y.to_bits() != floor.to_bits()) {
                    return Err(bad());
                }
            }
        }
    }
    if !intersects {
        return Err(bad());
    }
    Ok(())
}

pub(crate) fn stage<'a>(
    scene: &Scene,
    path: &'a Path,
    atlas_file: File,
    targets: [[f32; 2]; 2],
    corridor: Bounds,
    floor: f32,
) -> Result<Place<'a>> {
    let landmarks::Profile {
        terrain_slot,
        terrain,
        counts,
    } = landmarks::profile(scene)?;
    if terrain.resolution != RESOLUTION
        || scene.objects.len() != 3
        || scene.objects[terrain_slot].id != "authored"
    {
        return Err(scope(
            "expected N16 authored terrain and exactly two finite landmarks",
        ));
    }
    let ids = scene
        .objects
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != terrain_slot)
        .map(|(_, object)| object.id.as_str())
        .collect::<Vec<_>>();
    if ids != ["red-threshold", "blue-cairn"] {
        return Err(scope(
            "expected red-threshold then blue-cairn in descriptor order",
        ));
    }
    scene.validate_persistable()?;
    let placement = Placement::from(&scene.objects[terrain_slot]);
    let region = Region::new(terrain, &placement)?;
    let owner = |target, min| -> Result<Packet> {
        let packet = region.packet(target)?;
        if packet.min != min || packet.chunks != [2, 2] {
            return Err(error(
                "person_place_demands",
                "demand_targets",
                "expected two distinct ordered adjacent 2 by 2 packet owners",
            ));
        }
        Ok(packet)
    };
    let packets = [
        owner(targets[0], ANCHORS[0])?,
        owner(targets[1], ANCHORS[1])?,
    ];
    let border = |[x, z]: [i32; 2]| {
        [
            terrain.world_tile_border(placement.position.x, x),
            terrain.world_tile_border(placement.position.z, z),
        ]
    };
    let union_bounds = Bounds::checked([border([-2, -1]), border([0, 2])])?;
    if !union_bounds.covers(corridor) {
        return Err(error(
            "person_place_corridor",
            "corridor_xz",
            "corridor must fit entirely inside the admitted terrain union",
        ));
    }

    // The caller already obtained this regular inode from its pinned directory
    // entry. Never reopen the mutable path for content; path is for pin checks.
    let stamp = atlas_file
        .metadata()
        .ok()
        .and_then(Stamp::regular)
        .ok_or_else(|| {
            error(
                "atlas_source",
                "--height-atlas",
                "expected a regular pinned atlas descriptor",
            )
        })?;
    let mut atlas = Source {
        file: atlas_file,
        path,
        stamp,
        logical: 0,
        reads: 0,
    };
    atlas.check()?;
    let mut header = [0; HEADER_BYTES];
    atlas.read(0, &mut header)?;
    grid(&header, atlas.stamp.size, terrain)?;
    let startup_header_bytes = atlas.logical;

    // The second request only borrows the first verified packet; it does not
    // turn the region into an unbounded cache. Every reused record is checked
    // again by the stock wire reader before its samples reach tessellation.
    let mut prior = None;
    let mut demands = Vec::with_capacity(2);
    let mut ordered = BTreeMap::<(i32, i32), Mesh>::new();
    for p in packets {
        let mut tile_terrain = terrain.clone();
        tile_terrain.min_chunk = p.min;
        tile_terrain.chunks = p.chunks;
        let (before_reads, before_bytes) = (atlas.reads, atlas.logical);
        let (window, records, reused_records) = CheckedRecords::load(
            &mut atlas,
            &tile_terrain,
            placement.position.y,
            prior.as_ref(),
        )?;
        let height_reads = atlas.reads - before_reads - 1;
        let logical_height_bytes = atlas.logical - before_bytes - HEADER_BYTES;
        if logical_height_bytes != height_reads * BLOCK_BYTES
            || records.payload_bytes() != (height_reads + reused_records) * BLOCK_BYTES
        {
            return Err(scope(
                "positioned atlas receipt and checked records disagree",
            ));
        }
        demands.push(Demand {
            min: p.min,
            chunks: p.chunks,
            header_bytes: HEADER_BYTES,
            height_reads,
            logical_height_bytes,
            reused_records,
            packet_payload_bytes: records.payload_bytes(),
            packet_metadata_bytes: records.metadata_bytes(),
        });
        let meshes = tile_terrain.generate_from_atlas(&placement, &scene.camera, &window);
        drop(window);
        if meshes.len() != 4 {
            return Err(scope("each checked packet must emit its four tiles"));
        }
        let [x, z] = p.min;
        for (key, mesh) in [(z, x), (z, x + 1), (z + 1, x), (z + 1, x + 1)]
            .into_iter()
            .zip(meshes)
        {
            match ordered.entry(key) {
                std::collections::btree_map::Entry::Vacant(slot) => {
                    slot.insert(mesh);
                }
                std::collections::btree_map::Entry::Occupied(slot) => {
                    if !same_mesh(&mesh, slot.get()) {
                        return Err(scope("shared tile geometry differs between checked views"));
                    }
                }
            }
        }
        prior = Some(records);
    }
    drop(prior);
    if !ordered.keys().map(|&(z, x)| [x, z]).eq(TILES) {
        return Err(scope("expected the exact six ordered finite union tiles"));
    }
    let mut meshes: Vec<_> = ordered.into_values().collect();
    check_datum(&meshes, corridor, floor)?;

    let mut context = scene.generate_excluding(&[scene.objects[terrain_slot].id.as_str()])?;
    let actual = [
        context
            .meshes
            .iter()
            .map(|m| m.vertices.len())
            .sum::<usize>(),
        context
            .meshes
            .iter()
            .map(|m| m.indices.len() / 3)
            .sum::<usize>(),
    ];
    if context.meshes.len() != 2 || actual != counts {
        return Err(scope(
            "each named static landmark must emit its one native mesh",
        ));
    }
    meshes.append(&mut context.meshes);
    atlas.check()?;
    Ok(Place {
        world: Generated {
            meshes,
            camera: scene.camera,
            light: Light {
                direction: scene.light.direction.normalize(),
                ..scene.light
            },
        },
        union_bounds,
        union_tiles: TILES,
        landmark_ids: [ids[0].into(), ids[1].into()],
        demands: demands
            .try_into()
            .unwrap_or_else(|_| unreachable!("two demands")),
        startup_header_bytes,
        positioned_reads: atlas.reads,
        logical_bytes: atlas.logical,
        pin: AtlasPin(atlas),
    })
}

#[cfg(all(test, feature = "desktop"))]
pub(crate) fn capture_reads<R>(atlas: &Path, work: impl FnOnce() -> R) -> (R, Vec<[u64; 2]>) {
    let (result, trace) = super::super::read_probe::capture(atlas, work);
    (
        result,
        trace.reads.iter().map(|r| [r.at, r.bytes as u64]).collect(),
    )
}

#[cfg(all(test, feature = "desktop"))]
pub(crate) fn capture_all_reads<R>(work: impl FnOnce() -> R) -> (R, Vec<[u64; 2]>) {
    let (result, trace) = super::super::read_probe::capture_all(work);
    (
        result,
        trace.reads.iter().map(|r| [r.at, r.bytes as u64]).collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn level_corridor_uses_finite_half_open_footprint_and_closed_triangles() {
        let region = Bounds::checked([[-2., -1.], [0., 2.]]).unwrap();
        assert!(region.contains([-2., -1.]));
        assert!(!region.contains([0., 0.]));
        assert!(!region.contains([f32::NAN, 1.]));
        assert!(region.covers(Bounds::checked([[-2., -1.], [0., 2.]]).unwrap()));
        assert!(region.meets([0., 0.], [1., 1.]));
        assert!(!region.meets([0.1, 0.], [1., 1.]));
        assert!(Bounds::checked([[0., 0.], [0., 1.]]).is_err());
    }
}
