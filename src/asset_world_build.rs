//! Build authored finite catchments once. Both LODs are physical seekable
//! records with identical full-resolution edges, water and shading normals.
use super::{bad, Meta, TILE};
use crate::{
    scene::{Camera, Geometry, Material, Scene},
    Result,
};
use glam::Vec3;
use rozz_world::{drainage, Drainage};
use rozzmodeling_assets::PackWriter;
use serde::Deserialize;
use std::io::{Read, Seek, Write};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Field {
    version: u32,
    intervals: usize,
    origin_xz: [f32; 2],
    cell_m: f32,
    heights: Vec<f32>,
    river_cells: u32,
    #[serde(default = "super::default_cache_kib")]
    cache_kib: usize,
    camera: Camera,
}
pub(super) struct Source {
    meta: Meta,
    h: Vec<f32>,
    hydro: Drainage,
    river: Vec<bool>,
    river_cells: u32,
    sea: Option<f32>,
    n: usize,
}
impl Source {
    pub(super) fn from_bytes(bytes: &[u8], is_field: bool) -> Result<Self> {
        let mut scene = Scene::empty();
        let (default_land, mut sea) = (
            Material {
                base_color: Vec3::new(0.23, 0.38, 0.16),
                roughness: 0.87,
                metallic: 0.,
            },
            None,
        );
        let (f, land) = if is_field {
            let f: Field = serde_json::from_slice(bytes).map_err(|why| bad(why.to_string()))?;
            (f, default_land)
        } else {
            let input = Scene::parse(
                std::str::from_utf8(bytes)
                    .map_err(|_| bad("expected UTF-8 native scene"))?
                    .trim_start_matches('\u{feff}'),
            )?;
            let [obj] = input.objects.as_slice() else {
                return Err(bad("supply exactly one bare native Island; separate props and ocean are not discarded"));
            };
            let Geometry::Island {
                resolution,
                size,
                palms: 0,
                biome: None,
                ..
            } = obj.geometry
            else {
                return Err(bad(
                    "expected one Island with palms:0 and no biome; these roles are not packed",
                ));
            };
            if resolution > 160
                || !resolution.is_multiple_of(TILE as u32)
                || !input.images.is_empty()
                || input.trace_media.is_some()
                || input.stock_athletic_top.is_some()
            {
                return Err(bad("native world requires an unpainted Island, no media, and 8..160 intervals in multiples of eight"));
            }
            scene.light = input.light;
            sea = Some(obj.position.y);
            (
                Field {
                    version: 1,
                    intervals: resolution as usize,
                    origin_xz: [obj.position.x - size * 0.5, obj.position.z - size * 0.5],
                    cell_m: size / resolution as f32,
                    heights: crate::scene::spatial_samples(obj)?,
                    river_cells: (resolution / 3).max(5),
                    cache_kib: super::default_cache_kib(),
                    camera: input.camera,
                },
                obj.material,
            )
        };
        let n = f
            .intervals
            .checked_add(1)
            .ok_or_else(|| bad("interval count overflow"))?;
        if f.version != 1
            || !(TILE..=160).contains(&f.intervals)
            || !f.intervals.is_multiple_of(TILE)
            || !(0.02..=128.).contains(&f.cell_m)
            || f.heights.len() != n * n
            || !(2..=(n * n) as u32).contains(&f.river_cells)
            || f.heights.iter().any(|v| !v.is_finite() || v.abs() > 8191.)
        {
            return Err(bad(
                "invalid bounded heightfield dimensions, heights or drainage threshold",
            ));
        }
        let hydro = drainage(n, &f.heights).map_err(bad)?;
        let mut river = vec![false; n * n];
        // An upstream height range keeps genuine reaches across flats but
        // does not invent channels on an entirely level sheet. Catchment
        // area is a topological ordering (strictly increases downstream).
        let mut sources = f.heights.clone();
        let mut order: Vec<usize> = (0..n * n).collect();
        order.sort_unstable_by_key(|&i| hydro.area[i]);
        let mut arms = vec![0u8; n * n];
        for &i in &order {
            if let Some(j) = hydro.receiver[i] {
                sources[j] = sources[j].max(sources[i]);
                arms[j] += 1; // six grid neighbors at most
            }
        }
        // A large upstream count alone is not a channel: on a planar slope
        // every parallel sheet-flow column would become a river. Start at an
        // actual confluence; keep that reach connected along its receivers.
        for i in order {
            if hydro.area[i] < f.river_cells
                || (arms[i] < 2 && !river[i])
                || sea.is_some_and(|s| f.heights[i] <= s)
                || f.heights[i] < hydro.spill[i]
            {
                continue;
            }
            if let Some(j) = hydro.receiver[i] {
                if hydro.spill[i] > hydro.spill[j] || sources[i] > hydro.spill[i] {
                    river[i] = true;
                    river[j] = true;
                }
            }
        }
        if river.contains(&true) && f.heights.iter().any(|&y| y + f.cell_m * 0.003 <= y) {
            return Err(bad(
                "water surface clearance falls below world-coordinate precision",
            ));
        }
        let meta = Meta {
            kind: "RZWORLD1".into(),
            cache_kib: f.cache_kib,
            tiles: f.intervals / TILE,
            origin_xz: f.origin_xz,
            cell_m: f.cell_m,
            y_range: [
                f.heights.iter().copied().fold(f32::INFINITY, f32::min),
                f.heights.iter().copied().fold(f32::NEG_INFINITY, f32::max) + f.cell_m * 0.005,
            ],
            camera: f.camera,
            light: scene.light,
            land,
        };
        meta.check()?;
        Ok(Self {
            meta,
            h: f.heights,
            hydro,
            sea,
            river_cells: f.river_cells,
            river,
            n,
        })
    }
    fn position(&self, i: usize) -> Vec3 {
        Vec3::new(
            self.meta.axis(0, i % self.n),
            self.h[i],
            self.meta.axis(1, i / self.n),
        )
    }
    fn normal(&self, i: usize) -> Vec3 {
        let (x, z) = (i % self.n, i / self.n);
        let axis = self.meta.cell_m;
        let (xl, xr, zl, zr) = (
            x.saturating_sub(1),
            (x + 1).min(self.n - 1),
            z.saturating_sub(1),
            (z + 1).min(self.n - 1),
        );
        Vec3::new(
            (self.h[z * self.n + xl] - self.h[z * self.n + xr]) / ((xr - xl) as f32 * axis),
            1.,
            (self.h[zl * self.n + x] - self.h[zr * self.n + x]) / ((zr - zl) as f32 * axis),
        )
        .normalize()
    }
    fn deep(&self, i: usize) -> bool {
        self.hydro.spill[i] > self.h[i] && self.sea.is_none_or(|s| self.hydro.spill[i] > s)
    }
    fn chunk(&self, cx: usize, cz: usize, coarse: bool) -> [Part; 3] {
        let mut land = Part::default();
        let mut river = Part::default();
        let mut lake = Part::default();
        let mut slots = [[u32::MAX; TILE + 1]; TILE + 1];
        let global = |x: usize, z: usize| (cz * TILE + z) * self.n + cx * TILE + x;
        let mut face = |p: [(usize, usize); 3]| {
            for (x, z) in p {
                let s = &mut slots[z][x];
                if *s == u32::MAX {
                    *s = land.vertex(self.position(global(x, z)), self.normal(global(x, z)));
                }
                land.idx.push(*s);
            }
        };
        for z in (0..TILE).step_by(4) {
            for x in (0..TILE).step_by(4) {
                let has_water = (z..=z + 4).any(|b| {
                    (x..=x + 4).any(|a| {
                        let i = global(a, b);
                        self.deep(i) || self.river[i]
                    })
                });
                if coarse && !has_water {
                    // Full-density perimeter plus a four-cell fan. Neighbors can be
                    // any resolution without cracks or moving edge normals.
                    let rim: Vec<_> = (0..4)
                        .map(|v| (x, z + v))
                        .chain((0..4).map(|v| (x + v, z + 4)))
                        .chain((0..4).map(|v| (x + 4, z + 4 - v)))
                        .chain((0..4).map(|v| (x + 4 - v, z)))
                        .collect();
                    for j in 0..rim.len() {
                        face([(x + 2, z + 2), rim[j], rim[(j + 1) % rim.len()]]);
                    }
                } else {
                    for b in z..z + 4 {
                        for a in x..x + 4 {
                            let tris = [
                                [(a, b), (a, b + 1), (a + 1, b)],
                                [(a + 1, b), (a, b + 1), (a + 1, b + 1)],
                            ];
                            for tri in tris {
                                face(tri);
                                let ids = tri.map(|(x, z)| global(x, z));
                                if let Some(&wet) = ids.iter().find(|&&i| self.deep(i)) {
                                    let h = self.hydro.spill[wet];
                                    let dist = ids.map(|i| f64::from(h) - f64::from(self.h[i]));
                                    self.clipped(ids, dist, &mut lake, Some(h));
                                }
                                if ids.iter().any(|&i| self.river[i])
                                    && !ids.iter().all(|&i| self.deep(i))
                                {
                                    let dist = ids.map(|i| {
                                        if self.river[i] && !self.deep(i) {
                                            // Stronger catchments receive a wider band
                                            // without crossing the adjacent dry nodes.
                                            0.14 + 0.12
                                                * (f64::from(self.hydro.area[i])
                                                    / f64::from(self.river_cells))
                                                .sqrt()
                                                .min(5.)
                                        } else {
                                            -1.
                                        }
                                    });
                                    self.clipped(ids, dist, &mut river, None);
                                }
                            }
                        }
                    }
                }
            }
        }
        [land, river, lake]
    }
    fn clipped(&self, ids: [usize; 3], depth: [f64; 3], out: &mut Part, lake: Option<f32>) {
        if depth.iter().all(|&v| v <= 0.) {
            return;
        }
        let mut pts = Vec::with_capacity(4);
        for b in 0..3 {
            let a = (b + 2) % 3;
            if (depth[a] > 0.) != (depth[b] > 0.) {
                // Canonical endpoint order (including across tile/LOD edges).
                let (p, q) = if ids[a] < ids[b] { (a, b) } else { (b, a) };
                let t = depth[p] / (depth[p] - depth[q]);
                let s = self.position(ids[p]).as_dvec3();
                pts.push(s.lerp(self.position(ids[q]).as_dvec3(), t).as_vec3());
            }
            if depth[b] > 0. {
                pts.push(self.position(ids[b]));
            }
        }
        for p in &mut pts {
            p.y = lake.unwrap_or(p.y + self.meta.cell_m * 0.003);
        }
        // Exact duplicates on a saddle and sub-ULP fragments contribute no area.
        for j in 1..pts.len().saturating_sub(1) {
            let [a, b, c] = [pts[0], pts[j], pts[j + 1]];
            let cross = (b - a).cross(c - a);
            if cross.y <= 0. || cross.length_squared() < 1e-18 {
                continue;
            }
            let n = cross.normalize();
            for p in [a, b, c] {
                let id = out.vertex(p, n);
                out.idx.push(id);
            }
        }
    }
    pub(super) fn write<W: Read + Write + Seek>(
        &self,
        file: &mut W,
    ) -> Result<(rozzmodeling_assets::Stats, usize, usize)> {
        let mut w = PackWriter::new(file).map_err(super::io)?;
        let m = serde_json::to_vec(&self.meta).map_err(|e| bad(e.to_string()))?;
        w.add_page(&m, 0, &[]).map_err(super::io)?;
        let mut lakes = 0;
        let mut rivers = 0;
        for z in 0..self.meta.tiles {
            for x in 0..self.meta.tiles {
                for low in [false, true] {
                    let p = self.chunk(x, z, low);
                    if !low {
                        rivers += p[1].idx.len() / 3;
                        lakes += p[2].idx.len() / 3;
                    }
                    let mut raw = b"RZTILE1\0".to_vec();
                    for w in [x as u32, z as u32, u32::from(low)] {
                        raw.extend(w.to_le_bytes());
                    }
                    let count = p.iter().filter(|v| !v.idx.is_empty()).count();
                    for pp in p {
                        pp.append(&mut raw);
                    }
                    let page = 1 + 2 * (z * self.meta.tiles + x) + usize::from(low);
                    let mut checked = self.meta.empty(self.meta.camera);
                    checked.objects = super::decode(&self.meta, page, &raw)?;
                    checked.validate()?;
                    w.add_page(&raw, count, &[]).map_err(super::io)?;
                }
            }
        }
        Ok((w.finish().map_err(super::io)?, rivers, lakes))
    }
}
#[derive(Default)]
struct Part {
    verts: Vec<(Vec3, Vec3)>,
    idx: Vec<u32>,
}
impl Part {
    fn vertex(&mut self, p: Vec3, n: Vec3) -> u32 {
        let i = self.verts.len();
        self.verts.push((p, n));
        i as u32
    }
    fn append(self, out: &mut Vec<u8>) {
        out.extend((self.verts.len() as u32).to_le_bytes());
        out.extend((self.idx.len() as u32).to_le_bytes());
        for (p, n) in self.verts {
            for v in p.to_array().into_iter().chain(n.to_array()) {
                out.extend(v.to_le_bytes());
            }
        }
        for i in self.idx {
            out.extend(i.to_le_bytes());
        }
    }
}
