//! Finite RZWORLD1 spatial profile inside the RZASSET1 seekable container.
//! Ordinary pages are independent documents. Spatial pages are deliberately a
//! different profile: one absolute coordinate system, material roles and camera.
use super::{asset_io, ext, local_read_pinned, need_ext, PinnedReader};
use crate::{
    error,
    scene::{Camera, Geometry, Light, Material, Object, Scene},
    Result, SceneError,
};
use glam::Vec3;
use rozzmodeling_assets::PayloadLru;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::Path;
#[path = "asset_world_build.rs"]
mod build;
const TILE: usize = 8;
pub(super) fn default_cache_kib() -> usize {
    512
}
const MAX_TILE: usize = 64 * 1024;
const ACTIVE: usize = 768 * 1024;
const ASPECT: f32 = 16. / 9.;
fn bad(why: impl ToString) -> SceneError {
    error("world_profile", "spatial world", why.to_string())
}
pub(super) fn bad_page() -> SceneError {
    bad("world has spatial addressing, not a document page index")
}
fn io(e: std::io::Error) -> SceneError {
    error("world_format", "spatial world", e)
}
pub(super) fn path(p: &Path) -> bool {
    ext(p, "rzworld")
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Meta {
    kind: String,
    #[serde(default = "default_cache_kib")]
    cache_kib: usize,
    tiles: usize,
    origin_xz: [f32; 2],
    cell_m: f32,
    y_range: [f32; 2],
    camera: Camera,
    light: Light,
    land: Material,
}
#[derive(Default)]
pub(crate) struct Focus {
    tile: Option<[i32; 2]>,
    far: bool,
}
#[cfg(feature = "desktop")]
impl Focus {
    pub(crate) fn coordinate(&self) -> [i32; 2] {
        self.tile.unwrap_or_default()
    }
}
impl Meta {
    fn check(&self) -> Result<()> {
        if self.kind != "RZWORLD1"
            || !(64..=1024).contains(&self.cache_kib)
            || !(1..=20).contains(&self.tiles)
            || !(0.02..=128.).contains(&self.cell_m)
            || self.y_range[0] > self.y_range[1]
            || self
                .y_range
                .iter()
                .any(|v| !v.is_finite() || v.abs() > 8192.)
            || (0..2).any(|k| {
                [self.axis(k, 0), self.axis(k, self.tiles * TILE)]
                    .iter()
                    .any(|v| !v.is_finite() || v.abs() > 8192.)
            })
            || !self.land.base_color.is_finite()
            || self.land.base_color.min_element() < 0.
            || self.land.base_color.max_element() > 1.
            || !(0.04..=1.).contains(&self.land.roughness)
            || !(0.0..=1.).contains(&self.land.metallic)
        {
            return Err(bad("invalid spatial metadata or world coordinates"));
        }
        self.empty(self.camera).validate()
    }
    fn axis(&self, k: usize, i: usize) -> f32 {
        self.origin_xz[k] + self.cell_m * i as f32
    }
    pub(crate) fn tile_m(&self) -> f32 {
        self.cell_m * TILE as f32
    }
    pub(crate) fn home(&self) -> Camera {
        self.camera
    }
    fn empty(&self, camera: Camera) -> Scene {
        Scene {
            camera,
            light: self.light,
            ..Scene::empty()
        }
    }
    /// Up to 5x5 adjacent tiles around the look target. Conservative frustum
    /// testing uses the pack's full elevation interval; never drops a visible
    /// triangle within this draw radius. Ordered IDs also key an atomic update.
    pub(crate) fn visible(&self, c: &Camera, aspect: f32) -> Vec<usize> {
        self.visible_stable(c, aspect, &mut Focus::default())
    }
    pub(crate) fn visible_stable(&self, c: &Camera, aspect: f32, focus: &mut Focus) -> Vec<usize> {
        let rel = [
            (c.target.x - self.origin_xz[0]) / self.tile_m(),
            (c.target.z - self.origin_xz[1]) / self.tile_m(),
        ];
        let center = std::array::from_fn(|k| {
            if let Some(old) = focus.tile {
                if rel[k] >= old[k] as f32 - 0.1 && rel[k] < old[k] as f32 + 1.1 {
                    return old[k];
                }
            }
            rel[k].floor() as i32
        });
        let distance = c.eye.distance(c.target) / self.tile_m();
        focus.far = if focus.tile.is_none() {
            distance > 10.
        } else if focus.far {
            distance > 9.5
        } else {
            distance > 10.5
        };
        focus.tile = Some(center);
        let f = (c.target - c.eye).normalize_or_zero();
        let r = f.cross(Vec3::Y).normalize_or_zero();
        let up = r.cross(f);
        let ty = (c.fov_y_deg.to_radians() * 0.5).tan();
        let tx = ty * aspect.max(0.001);
        let planes = [f, tx * f + r, tx * f - r, ty * f + up, ty * f - up];
        let mut ids = Vec::with_capacity(25);
        for z in center[1].saturating_sub(2).max(0)
            ..=center[1].saturating_add(2).min(self.tiles as i32 - 1)
        {
            for x in center[0].saturating_sub(2).max(0)
                ..=center[0].saturating_add(2).min(self.tiles as i32 - 1)
            {
                let (xu, zu) = (x as usize, z as usize);
                let min = Vec3::new(
                    self.axis(0, xu * TILE),
                    self.y_range[0],
                    self.axis(1, zu * TILE),
                );
                let max = Vec3::new(
                    self.axis(0, (xu + 1) * TILE),
                    self.y_range[1],
                    self.axis(1, (zu + 1) * TILE),
                );
                // Support point for each half-space, using f64 arithmetic at the edge.
                if planes.iter().any(|n| {
                    let v = Vec3::select(n.cmpge(Vec3::ZERO), max, min);
                    n.as_dvec3().dot(v.as_dvec3() - c.eye.as_dvec3()) < -0.00001
                }) {
                    continue;
                }
                let low = (x - center[0]).abs().max((z - center[1]).abs()) > 0 || focus.far;
                ids.push(1 + 2 * (zu * self.tiles + xu) + usize::from(low));
            }
        }
        ids
    }
}
pub(super) struct Working {
    pub(super) meta: Meta,
    cache: PayloadLru,
}
impl Working {
    pub(super) fn open(store: &mut PinnedReader) -> Result<Self> {
        let (obj, len) = store.reader.plain_extent(0).map_err(io)?;
        if obj != 0 || len > 4096 {
            return Err(bad("invalid world header extent"));
        }
        let m: Meta =
            serde_json::from_slice(&store.page(0)?.descriptor).map_err(|e| bad(e.to_string()))?;
        m.check()?;
        if store.reader.stats().pages != 1 + 2 * m.tiles * m.tiles {
            return Err(bad("spatial directory has missing or extra chunks"));
        }
        // Only catalog lengths, never distant payload, are checked here.
        for p in 1..store.reader.stats().pages {
            let (n, len) = store.reader.plain_extent(p).map_err(io)?;
            if !(1..=3).contains(&n) || !(44..=MAX_TILE).contains(&len) {
                return Err(bad("invalid spatial tile extent"));
            }
        }
        let cache = PayloadLru::new(m.cache_kib * 1024).map_err(io)?;
        Ok(Self { meta: m, cache })
    }
    pub(super) fn scene(
        &mut self,
        store: &mut PinnedReader,
        ids: &[usize],
        c: Camera,
    ) -> Result<Scene> {
        store.proof.check()?;
        if ids.len() > 25 || !ids.windows(2).all(|a| a[0] < a[1]) {
            return Err(bad("invalid spatial demand"));
        }
        let bytes = ids.iter().try_fold(0usize, |sum, &id| -> Result<usize> {
            if id == 0 {
                return Err(bad("tile zero is metadata"));
            }
            Ok(sum + store.reader.plain_extent(id).map_err(io)?.1)
        })?;
        if bytes > ACTIVE {
            return Err(bad("visible geometry exceeds active mesh payload budget"));
        }
        let mut scene = self.meta.empty(c);
        for &id in ids {
            let (n, len) = store.reader.plain_extent(id).map_err(io)?;
            let raw = self
                .cache
                .get_or_load(id, len, || store.reader.page(id).map(|p| p.descriptor))
                .map_err(io)?;
            let mut chunk = decode(&self.meta, id, raw)?;
            if chunk.len() != n {
                return Err(bad("invalid catalog mesh count"));
            }
            scene.objects.append(&mut chunk);
        }
        scene.validate()?;
        store.proof.check()?;
        Ok(scene)
    }
}
fn word(bytes: &mut &[u8]) -> Result<u32> {
    let (a, b) = bytes
        .split_at_checked(4)
        .ok_or_else(|| bad("truncated tile"))?;
    *bytes = b;
    Ok(u32::from_le_bytes(a.try_into().expect("four bytes")))
}
fn decode(m: &Meta, id: usize, raw: &[u8]) -> Result<Vec<Object>> {
    let mut b = raw
        .strip_prefix(b"RZTILE1\0")
        .ok_or_else(|| bad("invalid spatial tile signature"))?;
    let (x, z, low) = (
        word(&mut b)? as usize,
        word(&mut b)? as usize,
        word(&mut b)? as usize,
    );
    if x >= m.tiles || z >= m.tiles || low > 1 || 1 + 2 * (z * m.tiles + x) + low != id {
        return Err(bad("tile position or LOD disagrees with catalog"));
    }
    let mut v = vec![];
    for (role, mat) in [
        ("land", m.land),
        (
            "river",
            Material {
                base_color: Vec3::new(0.025, 0.22, 0.32),
                roughness: 0.19,
                metallic: 0.,
            },
        ),
        (
            "lake",
            Material {
                base_color: Vec3::new(0.035, 0.31, 0.37),
                roughness: 0.14,
                metallic: 0.,
            },
        ),
    ] {
        let (nv, ni) = (word(&mut b)? as usize, word(&mut b)? as usize);
        if role != "land" && nv == 0 && ni == 0 {
            continue;
        }
        if !(3..=1024).contains(&nv)
            || !(3..=2304).contains(&ni)
            || !ni.is_multiple_of(3)
            || nv * 24 + ni * 4 > b.len()
        {
            return Err(bad("invalid spatial mesh extent"));
        }
        let mut p = Vec::with_capacity(nv);
        let mut n = Vec::with_capacity(nv);
        let mut ix = Vec::with_capacity(ni);
        let lo = Vec3::new(m.axis(0, x * TILE), m.y_range[0], m.axis(1, z * TILE));
        let hi = Vec3::new(
            m.axis(0, (x + 1) * TILE),
            m.y_range[1],
            m.axis(1, (z + 1) * TILE),
        );
        for _ in 0..nv {
            let mut vec3 = || -> Result<Vec3> {
                Ok(Vec3::new(
                    f32::from_bits(word(&mut b)?),
                    f32::from_bits(word(&mut b)?),
                    f32::from_bits(word(&mut b)?),
                ))
            };
            let pos = vec3()?;
            let no = vec3()?;
            if !pos.is_finite()
                || !pos.cmpge(lo).all()
                || !pos.cmple(hi).all()
                || !no.is_normalized()
            {
                return Err(bad("invalid vertex outside spatial tile or nonunit normal"));
            }
            p.push(pos);
            n.push(no);
        }
        for _ in 0..ni {
            let i = word(&mut b)?;
            if i as usize >= nv {
                return Err(bad("out-of-range tile index"));
            }
            ix.push(i);
        }
        v.push(Object {
            id: format!("{role}_{x}_{z}"),
            position: Vec3::ZERO,
            material: mat,
            double_sided: false,
            base_color_texture: None,
            normal_texture: None,
            metallic_roughness_texture: None,
            geometry: Geometry::MeshCompact {
                positions: p,
                normals: n,
                indices: ix,
                uv: vec![],
            },
        });
    }
    if !b.is_empty() {
        return Err(bad("trailing bytes in tile"));
    }
    Ok(v)
}
pub(super) fn load(path: &Path, page: usize, aspect: f32) -> Result<Scene> {
    if page != 0 {
        return Err(bad_page());
    }
    let mut file = PinnedReader::open_world(path)?;
    let mut world = Working::open(&mut file)?;
    let c = world.meta.home();
    world.scene(&mut file, &world.meta.visible(&c, aspect), c)
}
#[cfg(feature = "desktop")]
pub(crate) fn default_aspect() -> f32 {
    ASPECT
}
pub(super) fn run(args: &[String]) -> Result<String> {
    let usage = || {
        bad("build-world (--scene ISLAND.json | --heightfield GRID.json) --out NEW.rzworld; stream-world --store FILE.rzworld --at X,Z [--at X,Z ...] [--edits EDITS.json]")
    };
    let (pairs, remainder) = args[1..].as_chunks::<2>();
    let mut input = None;
    let mut out = None;
    let mut path = None;
    let mut edits = None;
    let mut path_points = vec![];
    for kv in pairs {
        let p = Path::new(&kv[1]);
        match kv[0].as_str() {
            k @ ("--scene" | "--heightfield") if input.is_none() => {
                input = Some((p, k == "--heightfield"))
            }
            "--out" if out.is_none() => out = Some(p),
            "--store" if path.is_none() => path = Some(p),
            "--edits" if edits.is_none() => edits = Some(p),
            "--at" if path_points.len() < 64 => {
                let (a, b) = kv[1].split_once(',').ok_or_else(usage)?;
                let pair = [a, b].map(|s| {
                    s.parse::<f32>()
                        .ok()
                        .filter(|v| v.is_finite() && v.abs() <= 8192.)
                });
                if let [Some(x), Some(z)] = pair {
                    path_points.push([x, z]);
                } else {
                    return Err(usage());
                }
            }
            _ => return Err(usage()),
        }
    }
    if !remainder.is_empty() {
        return Err(usage());
    }
    if args[0] == "build-world" {
        let (p, field) = input.ok_or_else(usage)?;
        let dst = out.ok_or_else(usage)?;
        if path.is_some() || edits.is_some() || !path_points.is_empty() {
            return Err(usage());
        }
        need_ext(p, "json")?;
        need_ext(dst, "rzworld")?;
        asset_io::new_output(dst)?;
        let (bytes, proof) = local_read_pinned(
            p,
            if field { "--heightfield" } else { "--scene" },
            crate::scene::MAX_SCENE_BYTES,
        )?;
        let src = build::Source::from_bytes(&bytes, field)?;
        let mut summary = Value::Null;
        asset_io::publish(
            dst,
            |f| {
                let (s, r, l) = src.write(f)?;
                summary = json!({"ok":true,"format":"RZWORLD1","chunks":(s.pages-1)/2,"river_triangles":r,"lake_triangles":l,"file_bytes":s.file_bytes});
                Ok(s.file_bytes as usize)
            },
            || proof.check(),
        )?;
        return Ok(summary.to_string());
    }
    if input.is_some() || out.is_some() || path_points.is_empty() {
        return Err(usage());
    }
    let edit_state = if let Some(ep) = edits {
        need_ext(ep, "json")?;
        let (ebytes, eproof) = local_read_pinned(ep, "--edits", crate::scene::MAX_SCENE_BYTES)?;
        let log: crate::world_chunk_edit::ChunkEditLog = serde_json::from_slice(&ebytes)
            .map_err(|e| bad(format!("invalid chunk edit log: {e}")))?;
        Some((log, eproof))
    } else {
        None
    };
    let mut file = PinnedReader::open_world(path.ok_or_else(usage)?)?;
    let mut world = Working::open(&mut file)?;
    let mut frames = vec![];
    let mut focus = Focus::default();
    for [x, z] in path_points {
        let mut c = world.meta.home();
        let d = Vec3::new(x - c.target.x, 0., z - c.target.z);
        c.eye += d;
        c.target += d;
        let ids = world.meta.visible_stable(&c, ASPECT, &mut focus);
        let mut scene = world.scene(&mut file, &ids, c)?;
        let applied_edits = edit_state
            .as_ref()
            .map(|(log, _)| log.apply_to_scene(&mut scene));
        let g = scene.generate()?;
        let active_ids: Vec<_> = scene.objects.iter().map(|o| o.id.as_str()).collect();
        let hi = ids.iter().filter(|k| *k % 2 == 1).count();
        let native_geometry_bytes: usize = scene
            .objects
            .iter()
            .map(|o| match &o.geometry {
                Geometry::MeshCompact {
                    positions,
                    normals,
                    indices,
                    ..
                } => {
                    (positions.capacity() + normals.capacity()) * std::mem::size_of::<Vec3>()
                        + indices.capacity() * 4
                }
                _ => 0,
            })
            .sum();
        let mut frame = json!({"visible_chunks":ids.len(),"high":hi,"low":ids.len()-hi,"pages":ids,"active_ids":active_ids,
            "cache_hits":world.cache.hits(),"evictions":world.cache.evictions(),"source_payload_bytes_read":file.reader.io().payload_bytes,
            "retained_payload_bytes":world.cache.bytes(),"decoded_geometry_bytes":native_geometry_bytes,"active_mesh_bytes":g.memory_bytes(),
            "triangles":g.meshes.iter().map(|m|m.indices.len()/3).sum::<usize>()});
        if let Some(n) = applied_edits {
            frame["applied_chunk_edits"] = json!(n);
        }
        frames.push(frame);
    }
    file.proof.check()?;
    let mut response = json!({"ok":true,"format":"RZWORLD1","cache_budget_bytes":world.cache.budget(),"active_payload_limit_bytes":ACTIVE,"frames":frames});
    if let Some((log, eproof)) = edit_state {
        eproof.check()?;
        response["edit_revision"] = json!(log.revision());
    }
    Ok(response.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tile_and_zoom_hysteresis_preserve_boundary_detail_without_hiding_frustum_changes() {
        let base = Scene::empty();
        let m = Meta {
            kind: "RZWORLD1".into(),
            cache_kib: default_cache_kib(),
            tiles: 12,
            origin_xz: [0., 0.],
            cell_m: 1.,
            y_range: [-1., 2.],
            camera: base.camera,
            light: base.light,
            land: Material {
                base_color: Vec3::ONE,
                roughness: 1.,
                metallic: 0.,
            },
        };
        let mut f = Focus::default();
        let cam = |x, dist| {
            let target = Vec3::new(x, 0., 40.);
            Camera {
                eye: target + Vec3::new(0., 0.6, 0.8) * dist,
                target,
                fov_y_deg: 32.,
            }
        };
        let h = m.visible_stable(&cam(39.95, 21.), 1.8, &mut f);
        assert!(h.iter().any(|id| id % 2 == 1));
        assert_eq!(f.tile, Some([4, 5]));
        m.visible_stable(&cam(40.4, 21.), 1.8, &mut f);
        assert_eq!(f.tile, Some([4, 5]));
        m.visible_stable(&cam(41., 21.), 1.8, &mut f);
        assert_eq!(f.tile, Some([5, 5]));
        m.visible_stable(&cam(39.7, 21.), 1.8, &mut f);
        assert_eq!(f.tile, Some([5, 5]));
        m.visible_stable(&cam(39., 21.), 1.8, &mut f);
        assert_eq!(f.tile, Some([4, 5]));
        assert!(m
            .visible_stable(&cam(39., 83.), 1.8, &mut f)
            .iter()
            .any(|id| id % 2 == 1));
        assert!(m
            .visible_stable(&cam(39., 85.), 1.8, &mut f)
            .iter()
            .all(|id| id % 2 == 0));
        assert!(m
            .visible_stable(&cam(39., 79.), 1.8, &mut f)
            .iter()
            .all(|id| id % 2 == 0));
        assert!(m
            .visible_stable(&cam(39., 75.), 1.8, &mut f)
            .iter()
            .any(|id| id % 2 == 1));
        assert!(m.visible(&cam(39., 21.), 0.4).len() < m.visible(&cam(39., 21.), 3.).len());
    }
}
