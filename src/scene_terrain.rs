//! Stateless world lattice, camera-distance LOD, crack-free chunk boundaries,
//! and a small LRU for sampled heights. Static terrain is an authored window;
//! the optional streamer uses this same lattice and tessellator.
use super::{count, error, noise, range, smooth, Camera, Checked, Mesh, Placement};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::{collections::VecDeque, mem::size_of};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Terrain {
    pub seed: u32,
    pub min_chunk: [i32; 2],
    pub chunks: [u32; 2],
    pub chunk_size: f32,
    pub height: f32,
    pub resolution: u32,
    /// Pixel error target at a reference image height of 720; zero is full detail.
    pub lod_pixels: f32,
}

impl Terrain {
    #[cfg(all(
        any(target_os = "linux", target_os = "windows"),
        target_arch = "x86_64"
    ))]
    pub(crate) fn generate_from_atlas(
        &self,
        o: &Placement,
        camera: &Camera,
        heightmap: &crate::height_atlas::HeightWindow,
    ) -> Vec<Mesh> {
        let focal = 360. / (camera.fov_y_deg.to_radians() * 0.5).tan();
        let mut meshes = Vec::with_capacity(self.mesh_count());
        for z in 0..self.chunks[1] as i32 {
            for x in 0..self.chunks[0] as i32 {
                let key = TileKey::new(self, x + self.min_chunk[0], z + self.min_chunk[1]);
                let n = key.n();
                let mut heights = Vec::with_capacity((n + 1) * (n + 1));
                let mut range = [f32::INFINITY, f32::NEG_INFINITY];
                for j in 0..=n {
                    for i in 0..=n {
                        let h = heightmap.height(key.lattice(0, i), key.lattice(1, j));
                        range[0] = range[0].min(h);
                        range[1] = range[1].max(h);
                        heights.push(h);
                    }
                }
                let tile = Tile::from_samples(key, heights, range);
                let lo = o.position + Vec3::new(key.coord(0, 0), range[0], key.coord(1, 0));
                let hi = o.position + Vec3::new(key.coord(0, n), range[1], key.coord(1, n));
                let dist = (camera.eye - camera.eye.clamp(lo, hi)).length().max(0.05);
                let detail = tile.resolution(
                    key,
                    if self.lod_pixels == 0. {
                        -1.
                    } else {
                        self.lod_pixels * dist / focal
                    },
                );
                meshes.push(Surface::with_halo(o, key, &tile, detail, heightmap));
            }
        }
        meshes
    }

    /// Compute the same f32 world coordinate as an emitted Surface vertex.
    /// No inverse division, widening, epsilon, or border recentering.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn world_tile_border(&self, origin: f32, tile: i32) -> f32 {
        origin + TileKey::new(self, tile, 0).coord(0, 0)
    }

    pub(crate) fn budget(&self, o: &Placement, path: &str) -> Checked<(usize, usize)> {
        for count_ in self.chunks {
            count(count_, 1, 16, &format!("{path}.chunks"))?;
        }
        let tiles = self.chunks[0] as usize * self.chunks[1] as usize;
        if tiles > 64 {
            return Err(error(
                "budget_exceeded",
                &format!("{path}.chunks"),
                "terrain window exceeds 64 chunks",
            ));
        }
        for i in self.min_chunk {
            if !(-8192..=8192).contains(&i) {
                return Err(error(
                    "invalid_range",
                    &format!("{path}.min_chunk"),
                    "chunk coordinates must be in -8192..=8192",
                ));
            }
        }
        range(self.chunk_size, 1., 256., &format!("{path}.chunk_size"))?;
        range(self.height, 0.01, 256., &format!("{path}.height"))?;
        range(self.lod_pixels, 0., 16., &format!("{path}.lod_pixels"))?;
        let n = count(self.resolution, 8, 64, &format!("{path}.resolution"))?;
        if !n.is_power_of_two() {
            return Err(error(
                "invalid_range",
                &format!("{path}.resolution"),
                "expected 8, 16, 32 or 64",
            ));
        }
        for (i, offset) in [o.position.x, o.position.z].into_iter().enumerate() {
            let first = self.min_chunk[i];
            let past_last = first + self.chunks[i] as i32;
            for border in [first, past_last] {
                range(
                    offset + border as f32 * self.chunk_size,
                    -8192.,
                    8192.,
                    &format!("{path}.min_chunk"),
                )?;
            }
        }
        Ok((tiles * (n + 1) * (n + 1), tiles * 2 * n * n))
    }

    pub(super) fn mesh_count(&self) -> usize {
        self.chunks[0] as usize * self.chunks[1] as usize
    }

    #[cfg(any(feature = "desktop", test))]
    pub(crate) fn stream_detail(
        &self,
        placement: &Placement,
        at: [i32; 2],
        eye: Vec3,
        focal: f32,
        cache: &mut TerrainCache,
    ) -> (usize, [Vec3; 2], std::ops::Range<f32>) {
        let key = TileKey::new(self, at[0], at[1]);
        let tile = cache.sample(key);
        let lo = placement.position + Vec3::new(key.coord(0, 0), tile.range[0], key.coord(1, 0));
        let hi = placement.position
            + Vec3::new(key.coord(0, key.n()), tile.range[1], key.coord(1, key.n()));
        let distance = (eye - eye.clamp(lo, hi)).length().max(0.05);
        let tolerance = if self.lod_pixels == 0. {
            -1.
        } else {
            self.lod_pixels * distance / focal
        };
        let detail = tile.resolution(key, tolerance);
        // Any tolerance in this half-open interval selects the same level.
        // Errors aren't necessarily monotone, so all coarser candidates count.
        let level = (detail / 4).ilog2() as usize;
        let lower = if detail == key.n() {
            f32::NEG_INFINITY
        } else {
            tile.errors[level]
        };
        let upper = tile.errors[..level]
            .iter()
            .copied()
            .fold(f32::INFINITY, f32::min);
        (detail, [lo, hi], lower..upper)
    }

    #[cfg(any(feature = "desktop", test))]
    pub(crate) fn stream_mesh(
        &self,
        placement: &Placement,
        at: [i32; 2],
        detail: usize,
        cache: &mut TerrainCache,
        remap: &mut Vec<u32>,
    ) -> Mesh {
        let key = TileKey::new(self, at[0], at[1]);
        let tile = cache.sample(key);
        #[cfg(test)]
        let previous_capacity = remap.capacity();
        // Coarse meshes still stitch to the full native lattice at the edge.
        // Start every tile with a clean table, sized for this actual lattice.
        remap.clear();
        remap.resize((key.n() + 1).pow(2), u32::MAX);
        #[cfg(test)]
        observe_remap(previous_capacity, remap.capacity());
        Surface::with_remap(placement, key, tile, detail, key, remap)
    }

    #[cfg(test)]
    pub(crate) fn stream_mesh_fresh(
        &self,
        placement: &Placement,
        at: [i32; 2],
        detail: usize,
        cache: &mut TerrainCache,
    ) -> Mesh {
        let key = TileKey::new(self, at[0], at[1]);
        Surface::mesh(placement, key, cache.sample(key), detail)
    }

    pub(super) fn generate(
        &self,
        o: &Placement,
        camera: &Camera,
        cache: &mut TerrainCache,
        meshes: &mut Vec<Mesh>,
    ) {
        let focal = 360. / (camera.fov_y_deg.to_radians() * 0.5).tan();
        for z in 0..self.chunks[1] as i32 {
            for x in 0..self.chunks[0] as i32 {
                let key = TileKey::new(self, x + self.min_chunk[0], z + self.min_chunk[1]);
                let tile = cache.sample(key);
                let lo = o.position + Vec3::new(key.coord(0, 0), tile.range[0], key.coord(1, 0));
                let hi = o.position
                    + Vec3::new(key.coord(0, key.n()), tile.range[1], key.coord(1, key.n()));
                let dist = (camera.eye - camera.eye.clamp(lo, hi)).length().max(0.05);
                let mesh_resolution = tile.resolution(
                    key,
                    if self.lod_pixels == 0. {
                        -1.
                    } else {
                        self.lod_pixels * dist / focal
                    },
                );
                meshes.push(Surface::mesh(o, key, tile, mesh_resolution));
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct TileKey {
    seed: u32,
    cell_bits: u32,
    height_bits: u32,
    tile: [i32; 2],
    resolution: u32,
}

impl TileKey {
    fn new(t: &Terrain, x: i32, z: i32) -> Self {
        Self {
            seed: t.seed,
            cell_bits: (t.chunk_size / t.resolution as f32).to_bits(),
            height_bits: t.height.to_bits(),
            tile: [x, z],
            resolution: t.resolution,
        }
    }

    fn n(self) -> usize {
        self.resolution as usize
    }

    fn step(self) -> f32 {
        f32::from_bits(self.cell_bits)
    }

    fn sample(self, x: i32, z: i32) -> f32 {
        let [u, v] = [x, z].map(|i| i as f32 * self.step() * 0.038);
        let s = self.seed;
        let a = u + 0.32 * noise(s ^ 1, 0.64 * u, 0.64 * v);
        let b = v + 0.32 * noise(s ^ 2, 0.64 * u, 0.64 * v);
        let mask = smooth(0.45 + 0.64 * noise(s, a * 0.56, b * 0.56));
        let mut undulation = 0.;
        let (mut x, mut z) = (a, b);
        let mut w = 0.47;
        for i in 0..5 {
            let n = noise(s ^ (19 + i), x, z);
            let ridge = (1. - n.abs()).powi(2);
            undulation += w * (0.55 * n + 0.45 * ridge);
            (x, z) = (1.77 * x + 1.15 * z, 1.77 * z - 1.15 * x);
            w *= 0.49;
        }
        f32::from_bits(self.height_bits) * (0.13 + 0.42 * mask + undulation * (0.48 + 0.52 * mask))
    }

    fn lattice(self, axis: usize, i: usize) -> i32 {
        self.tile[axis] * self.resolution as i32 + i as i32
    }

    fn coord(self, axis: usize, i: usize) -> f32 {
        self.lattice(axis, i) as f32 * self.step()
    }
}

struct Tile {
    heights: Vec<f32>,
    errors: [f32; 5],
    range: [f32; 2],
}

impl Tile {
    fn new(key: TileKey) -> Self {
        let n = key.n();
        let mut heights = Vec::with_capacity((n + 1) * (n + 1));
        let mut range = [f32::INFINITY, f32::NEG_INFINITY];
        for j in 0..=n {
            for i in 0..=n {
                let h = key.sample(key.lattice(0, i), key.lattice(1, j));
                range[0] = range[0].min(h);
                range[1] = range[1].max(h);
                heights.push(h);
            }
        }
        Self::from_samples(key, heights, range)
    }

    fn from_samples(key: TileKey, heights: Vec<f32>, range: [f32; 2]) -> Self {
        let n = key.n();
        let h = |x: usize, z: usize| heights[z * (n + 1) + x];
        let mut errors = [0.0_f32; 5];
        for (level, err) in errors.iter_mut().enumerate() {
            let m = 4 << level;
            if m >= n {
                break;
            }
            let step = n / m;
            for z in 0..=n {
                for x in 0..=n {
                    let i = (x / step).min(m - 1) * step;
                    let k = (z / step).min(m - 1) * step;
                    let u = (x - i) as f32 / step as f32;
                    let v = (z - k) as f32 / step as f32;
                    let base = if u + v <= 1. {
                        h(i, k) * (1. - u - v) + h(i + step, k) * u + h(i, k + step) * v
                    } else {
                        h(i + step, k + step) * (u + v - 1.)
                            + h(i + step, k) * (1. - v)
                            + h(i, k + step) * (1. - u)
                    };
                    let e = (h(x, z) - base).abs();
                    *err = (*err).max(e);
                }
            }
        }
        Self {
            heights,
            errors,
            range,
        }
    }

    fn resolution(&self, key: TileKey, tolerance: f32) -> usize {
        for (level, &e) in self.errors.iter().enumerate() {
            let m = 4 << level;
            if m >= key.n() {
                break;
            }
            if e <= tolerance {
                return m;
            }
        }
        key.n()
    }

    fn bytes(&self) -> usize {
        self.heights.capacity() * size_of::<f32>()
    }
}

// Fixed memory budget includes LRU metadata and separately allocated sample
// arrays. A miss computes precisely one bounded native-resolution chunk.
const CACHE_BYTES: usize = 512 * 1024;
const CACHE_ENTRIES: usize = 32;

#[derive(Default)]
pub struct TerrainCache {
    entries: VecDeque<(TileKey, Tile)>,
    data_bytes: usize,
}

impl TerrainCache {
    #[cfg(any(feature = "desktop", test))]
    pub(crate) const MAX_BYTES: usize = CACHE_BYTES;

    #[cfg(any(feature = "desktop", test))]
    pub(crate) fn reserved_bytes(&self) -> usize {
        self.data_bytes + self.entries.capacity() * size_of::<(TileKey, Tile)>()
    }

    fn sample(&mut self, key: TileKey) -> &Tile {
        if let Some(i) = self.entries.iter().position(|&(k, _)| k == key) {
            let entry = self.entries.remove(i).expect("known tile index");
            self.entries.push_back(entry);
        } else {
            if self.entries.capacity() == 0 {
                self.entries.reserve_exact(CACHE_ENTRIES);
            }
            let tile_bytes = (key.n() + 1).pow(2) * size_of::<f32>();
            while self.data_bytes
                + tile_bytes
                + self.entries.capacity() * size_of::<(TileKey, Tile)>()
                > CACHE_BYTES
                || self.entries.len() >= CACHE_ENTRIES
            {
                let (_, old) = self.entries.pop_front().expect("one chunk fits cache");
                self.data_bytes -= old.bytes();
            }
            let tile = Tile::new(key);
            self.data_bytes += tile.bytes();
            self.entries.push_back((key, tile));
        }
        &self.entries.back().expect("inserted tile").1
    }
}

trait Halo {
    fn sample(&self, x: i32, z: i32) -> f32;
}

impl Halo for TileKey {
    fn sample(&self, x: i32, z: i32) -> f32 {
        TileKey::sample(*self, x, z)
    }
}

#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
impl Halo for &crate::height_atlas::HeightWindow {
    fn sample(&self, x: i32, z: i32) -> f32 {
        self.height(x, z)
    }
}

#[cfg(test)]
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RemapCounts {
    pub uses: usize,
    pub growths: usize,
    pub max_capacity_bytes: usize,
}

#[cfg(test)]
thread_local! {
    static REMAP_COUNTS: std::cell::Cell<Option<RemapCounts>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
impl Terrain {
    pub(crate) fn measure_remap<T>(action: impl FnOnce() -> T) -> (T, RemapCounts) {
        use std::cell::Cell;
        struct Reset<'a>(&'a Cell<Option<RemapCounts>>);
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                self.0.set(None);
            }
        }
        REMAP_COUNTS.with(|cell| {
            assert!(cell.replace(Some(RemapCounts::default())).is_none());
            let _reset = Reset(cell);
            (action(), cell.take().unwrap())
        })
    }
}

#[cfg(test)]
fn observe_remap(before: usize, after: usize) {
    REMAP_COUNTS.with(|cell| {
        if let Some(mut data) = cell.get() {
            data.uses += 1;
            data.growths += usize::from(after > before);
            data.max_capacity_bytes = data.max_capacity_bytes.max(after * size_of::<u32>());
            cell.set(Some(data));
        }
    });
}

struct Surface<'a, H> {
    halo: H,
    key: TileKey,
    tile: &'a Tile,
    origin: Vec3,
    mesh: Mesh,
    remap: &'a mut [u32],
}

impl Surface<'_, TileKey> {
    fn mesh(o: &Placement, key: TileKey, tile: &Tile, m: usize) -> Mesh {
        Self::with_halo(o, key, tile, m, key)
    }
}

impl<H: Halo> Surface<'_, H> {
    fn with_halo(o: &Placement, key: TileKey, tile: &Tile, m: usize, halo: H) -> Mesh {
        let mut remap = vec![u32::MAX; (key.n() + 1).pow(2)];
        #[cfg(test)]
        observe_remap(0, remap.capacity());
        Self::with_remap(o, key, tile, m, halo, &mut remap)
    }

    fn with_remap(
        o: &Placement,
        key: TileKey,
        tile: &Tile,
        m: usize,
        halo: H,
        remap: &mut [u32],
    ) -> Mesh {
        let n = key.n();
        debug_assert_eq!(remap.len(), (n + 1).pow(2));
        let step = n / m;
        let predicted = ((m + 1) * (m + 1) + 8 * n).min((n + 1) * (n + 1));
        let mut s = Surface {
            halo,
            key,
            tile,
            origin: o.position,
            mesh: Mesh::with_capacity(o.material, predicted, 2 * predicted),
            remap,
        };
        for z in (0..n).step_by(step) {
            for x in (0..n).step_by(step) {
                let p = [[x, z], [x, z + step], [x + step, z + step], [x + step, z]];
                let split = [x == 0, z + step == n, x + step == n, z == 0];
                if step > 1 && split.into_iter().any(|b| b) {
                    // Keep the finest boundary segmentation regardless of the
                    // neighbouring chunk's LOD. A fan to the interior cell center
                    // avoids triangles with three collinear boundary vertices.
                    let mid = s.vertex([x + step / 2, z + step / 2]);
                    for k in 0..4 {
                        let a = p[k];
                        let b = p[(k + 1) % 4];
                        let parts = if split[k] { step } else { 1 };
                        let at = |j: usize| {
                            std::array::from_fn(|i| (a[i] * (parts - j) + b[i] * j) / parts)
                        };
                        let mut first = s.vertex(at(0));
                        for j in 1..=parts {
                            let next = s.vertex(at(j));
                            s.mesh.indices.extend_from_slice(&[mid, first, next]);
                            first = next;
                        }
                    }
                } else {
                    let [a, b, c, d] = p.map(|p| s.vertex(p));
                    s.mesh.indices.extend_from_slice(&[a, b, d, d, b, c]);
                }
            }
        }
        s.mesh
    }

    fn vertex(&mut self, [x, z]: [usize; 2]) -> u32 {
        let i = z * (self.key.n() + 1) + x;
        let cached = self.remap[i];
        if cached != u32::MAX {
            return cached;
        }
        let p = self.origin
            + Vec3::new(
                self.key.coord(0, x),
                self.tile.heights[i],
                self.key.coord(1, z),
            );
        let (ix, iz) = (self.key.lattice(0, x), self.key.lattice(1, z));
        let n = self.key.n();
        let stride = n + 1;
        let h = &self.tile.heights;
        // Full-resolution neighbour samples already exist inside the tile.
        // Only query the deterministic one-sample halo at its boundaries.
        // This preserves bit-identical derivatives between different LODs.
        let left = if x > 0 {
            h[i - 1]
        } else {
            self.halo.sample(ix - 1, iz)
        };
        let right = if x < n {
            h[i + 1]
        } else {
            self.halo.sample(ix + 1, iz)
        };
        let near = if z > 0 {
            h[i - stride]
        } else {
            self.halo.sample(ix, iz - 1)
        };
        let far = if z < n {
            h[i + stride]
        } else {
            self.halo.sample(ix, iz + 1)
        };
        let (dx, dz) = (left - right, near - far);
        let v = self
            .mesh
            .push(p, Vec3::new(dx, 2. * self.key.step(), dz).normalize());
        self.remap[i] = v;
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{Material, Vertex};

    fn terrain() -> Terrain {
        Terrain {
            seed: 24,
            min_chunk: [0, 0],
            chunks: [1, 1],
            chunk_size: 32.,
            height: 9.,
            resolution: 64,
            lod_pixels: 2.,
        }
    }

    fn placement() -> Placement {
        Placement {
            position: Vec3::ZERO,
            material: Material {
                base_color: Vec3::ONE,
                roughness: 0.8,
                metallic: 0.,
            },
        }
    }

    #[test]
    fn coarse_and_fine_edges_are_position_and_normal_identical() {
        let t = terrain();
        let mut c = TerrainCache::default();
        let key = TileKey::new(&t, 0, 0);
        let left = Surface::mesh(&placement(), key, c.sample(key), 64);
        let key = TileKey::new(&t, 1, 0);
        let right = Surface::mesh(&placement(), key, c.sample(key), 4);
        assert!(left.vertices.len() > 10 * right.vertices.len());
        let side = |m: &Mesh| {
            let mut v: Vec<Vertex> = m
                .vertices
                .iter()
                .filter(|v| v.position.x == 32.)
                .copied()
                .collect();
            v.sort_by(|a, b| a.position.z.total_cmp(&b.position.z));
            v
        };
        let edge = side(&left);
        assert_eq!(edge.len(), 65);
        assert_eq!(edge, side(&right));
        for mesh in [&left, &right] {
            assert!(mesh.indices.as_chunks::<3>().0.iter().all(|f| {
                let [a, b, c] = f.map(|i| mesh.vertices[i as usize].position);
                (b - a).cross(c - a).y > 0.
            }));
        }
    }

    #[test]
    fn cache_is_bounded_reusable_and_evicts_oldest_unless_touched() {
        let mut c = TerrainCache::default();
        let mut t = terrain();
        t.resolution = 32;
        for i in 0..CACHE_ENTRIES as i32 {
            c.sample(TileKey::new(&t, i, 0));
        }
        assert_eq!(c.entries.len(), CACHE_ENTRIES);
        let key = TileKey::new(&t, 0, 0);
        let before = c.sample(key).heights.clone();
        c.sample(TileKey::new(&t, CACHE_ENTRIES as i32, 0));
        assert!(!c.entries.iter().any(|&(k, _)| k.tile == [1, 0]));
        assert_eq!(c.sample(key).heights, before);
        t.resolution = 64;
        for i in 0..50 {
            c.sample(TileKey::new(&t, i, 0));
        }
        assert!(c.data_bytes + c.entries.capacity() * size_of::<(TileKey, Tile)>() <= CACHE_BYTES);
    }

    #[test]
    fn distant_camera_selects_fewer_triangles() {
        let t = terrain();
        let mut c = TerrainCache::default();
        let mut camera = Camera {
            eye: Vec3::new(16., 5., 35.),
            target: Vec3::new(16., 0., 0.),
            fov_y_deg: 40.,
        };
        let mut meshes = vec![];
        let o = placement();
        t.generate(&o, &camera, &mut c, &mut meshes);
        camera.eye = Vec3::new(16., 1000., 1000.);
        t.generate(&o, &camera, &mut c, &mut meshes);
        assert!(meshes[0].indices.len() > 4 * meshes[1].indices.len());
        assert_eq!(c.entries.len(), 1);
    }
}
