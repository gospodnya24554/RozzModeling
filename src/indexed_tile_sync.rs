//! Platform-independent synchronous RZIMT1 CLI contract and ordered draw loop.
//! The caller owns OS handles and commits the last complete frame.
use super::wire::{allocated, rgba_crc32, Catalog, Entry, Source, MAX_PAYLOAD};
use crate::{
    error,
    render::Renderer,
    scene::{Camera, Generated, Light, Object, Scene},
    Result,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::HashSet, path::Path};

const MAX_ROUTE_BYTES: u64 = 16 * 1024;
pub(super) const WIDTH: u32 = 640;
pub(super) const HEIGHT: u32 = 360;

pub(super) struct Args<'a> {
    pub(super) atlas: &'a Path,
    pub(super) route: &'a Path,
    pub(super) out: &'a Path,
    pub(super) cancel: Option<&'a Path>,
    pub(super) context: Option<&'a Path>,
    pub(super) prefetch: bool,
}

impl<'a> Args<'a> {
    pub(super) fn parse(args: &'a [String], extended: bool) -> Result<Self> {
        let mut atlas = None;
        let mut route = None;
        let mut out = None;
        let mut cancel = None;
        let mut context = None;
        let mut prefetch = false;
        let mut seen = HashSet::new();
        let mut it = args.iter().map(String::as_str);
        while let Some(flag) = it.next() {
            if !extended && matches!(flag, "--context" | "--prefetch" | "--cancel-file") {
                return Err(error(
                    "unsupported_indexed",
                    flag,
                    "the Windows indexed CPU profile only supports synchronous --atlas, --route and --out",
                ));
            }
            if !matches!(
                flag,
                "--atlas" | "--route" | "--out" | "--cancel-file" | "--prefetch" | "--context"
            ) {
                return Err(error(
                    "unsupported_indexed",
                    flag,
                    "expected the synchronous indexed CPU profile",
                ));
            }
            if !seen.insert(flag) {
                return Err(error("usage", flag, "duplicate option"));
            }
            if flag == "--prefetch" {
                prefetch = true;
                continue;
            }
            let value = it
                .next()
                .filter(|s| !s.is_empty() && !s.starts_with("--"))
                .ok_or_else(|| error("usage", flag, "expected a named path"))?;
            let path = Some(Path::new(value));
            match flag {
                "--atlas" => atlas = path,
                "--route" => route = path,
                "--out" => out = path,
                "--cancel-file" => cancel = path,
                "--context" => context = path,
                _ => unreachable!(),
            }
        }
        let atlas = atlas.ok_or_else(|| error("usage", "--atlas", "provide a .rzim file"))?;
        let route = route.ok_or_else(|| error("usage", "--route", "provide a route .json file"))?;
        let out = out.ok_or_else(|| error("usage", "--out", "provide a final .png path"))?;
        for (path, suffix, flag) in [
            (atlas, "rzim", "--atlas"),
            (route, "json", "--route"),
            (out, "png", "--out"),
        ] {
            if !path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case(suffix))
            {
                return Err(error(
                    "indexed_path",
                    flag,
                    format!("expected a .{suffix} path"),
                ));
            }
        }
        if let Some(path) = context {
            if !path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("json"))
            {
                return Err(error("indexed_path", "--context", "expected a .json path"));
            }
            if prefetch {
                return Err(error(
                    "unsupported_indexed",
                    "--prefetch",
                    "static context is sync only",
                ));
            }
        }
        Ok(Self {
            atlas,
            route,
            out,
            cancel,
            context,
            prefetch,
        })
    }
}

#[derive(Deserialize)]
#[cfg_attr(feature = "desktop", derive(serde::Serialize))]
#[serde(deny_unknown_fields)]
pub(super) struct Route {
    version: u32,
    pub(super) light: Light,
    pub(super) visits: Vec<Visit>,
}

#[derive(Deserialize)]
#[cfg_attr(feature = "desktop", derive(serde::Serialize))]
#[serde(deny_unknown_fields)]
pub(super) struct Visit {
    pub(super) camera: Camera,
    pub(super) tiles: Vec<usize>,
}

impl Route {
    #[cfg(all(feature = "desktop", target_os = "linux"))]
    pub(super) fn capture(camera: Camera, light: Light, tiles: &[usize]) -> Result<Vec<u8>> {
        let local = |why| error("indexed_capture_encoding", super::CAPTURE_ROUTE_FLAG, why);
        if !(1..=2).contains(&tiles.len()) || tiles.windows(2).any(|p| p[0] >= p[1]) {
            return Err(local(
                "captured route needs one or two ordered unique tiles",
            ));
        }
        let route = Self {
            version: 1,
            light,
            visits: vec![Visit {
                camera,
                tiles: tiles.to_vec(),
            }],
        };
        let mut bytes =
            serde_json::to_vec(&route).map_err(|_| local("could not encode the captured route"))?;
        bytes.push(b'\n');
        if bytes.len() as u64 > MAX_ROUTE_BYTES {
            return Err(local("captured route exceeded the 16 KiB route budget"));
        }
        // Reopening uses this exact parser. Keep numeric provenance bit
        // preserving, including signed zeros, instead of assuming JSON
        // round trips every legal camera/light on every parser change.
        let decoded: Self = serde_json::from_slice(&bytes)
            .map_err(|_| local("could not decode the captured route"))?;
        let [reopened] = decoded.visits.as_slice() else {
            return Err(local("captured route did not round trip one visit"));
        };
        let exact = |a: glam::Vec3, b: glam::Vec3| {
            a.to_array().map(f32::to_bits) == b.to_array().map(f32::to_bits)
        };
        if !exact(reopened.camera.eye, camera.eye)
            || !exact(reopened.camera.target, camera.target)
            || reopened.camera.fov_y_deg.to_bits() != camera.fov_y_deg.to_bits()
            || !exact(decoded.light.direction, light.direction)
            || !exact(decoded.light.color, light.color)
            || decoded.light.intensity.to_bits() != light.intensity.to_bits()
            || reopened.tiles != tiles
        {
            return Err(local("captured camera, light or tiles did not round trip"));
        }
        Ok(bytes)
    }

    pub(super) fn read(source: &mut Source<'_>, count: usize) -> Result<Self> {
        let path = source.path;
        let bad_route = |why: &str| error("indexed_route", path.display(), why);
        let len = source.len();
        if !(2..=MAX_ROUTE_BYTES).contains(&len) {
            return Err(bad_route("route must fit in 16 KiB"));
        }
        let mut data = allocated(len as usize)?;
        data.resize(len as usize, 0);
        source.read(0, &mut data)?;
        let route: Self = serde_json::from_slice(&data)
            .map_err(|e| error("indexed_route", source.path.display(), e))?;
        if route.version != 1 || !(1..=8).contains(&route.visits.len()) {
            return Err(bad_route("expected route version 1 and 1..=8 visits"));
        }
        for visit in &route.visits {
            if !(1..=2).contains(&visit.tiles.len())
                || visit.tiles.iter().any(|&id| id >= count)
                || visit.tiles.windows(2).any(|w| w[0] >= w[1])
            {
                return Err(bad_route(
                    "each visit needs 1..=2 unique in-range tile IDs in increasing order",
                ));
            }
            Scene {
                version: 1,
                stock_athletic_top: None,
                trace_media: None,
                point_lights: Vec::new(),
                glass: Vec::new(),
                instances: Vec::new(),
                camera: visit.camera,
                light: route.light,
                objects: Vec::new(),
                images: Vec::new(),
            }
            .validate_persistable()
            .map_err(|e| error("indexed_route", source.path.display(), e))?;
        }
        Ok(route)
    }
}

struct Slot {
    id: usize,
    bytes: Vec<u8>,
}

pub(super) struct Cache {
    slots: [Option<Slot>; 2], // [MRU, LRU]
    pub(super) staging: Vec<u8>,
    peak: usize,
    misses: Vec<usize>,
    hits: Vec<usize>,
    evictions: Vec<usize>,
}

impl Cache {
    pub(super) fn new(max_payload: usize) -> Result<Self> {
        let mut staging = allocated(max_payload)?;
        if staging.capacity() > MAX_PAYLOAD {
            return Err(error(
                "indexed_budget",
                "atlas",
                "staging exceeds the fixed tile budget",
            ));
        }
        staging.resize(max_payload, 0);
        Ok(Self {
            slots: [None, None],
            staging,
            peak: 0,
            misses: Vec::new(),
            hits: Vec::new(),
            evictions: Vec::new(),
        })
    }

    pub(super) fn slot(&self, id: usize) -> Option<usize> {
        self.slots
            .iter()
            .position(|slot| slot.as_ref().is_some_and(|s| s.id == id))
    }

    pub(super) fn object_with(
        &mut self,
        id: usize,
        entry: Entry,
        fill: impl FnOnce(&mut Vec<u8>) -> Result<()>,
    ) -> Result<Object> {
        if let Some(i) = self.slot(id) {
            self.slots.swap(0, i);
            self.hits.push(id);
        } else {
            fill(&mut self.staging)?;
            let data = &self.staging[..entry.bytes];
            if let Some(prior) = self.slots[1].take() {
                self.evictions.push(prior.id);
            }
            let mut bytes = allocated(entry.bytes)?;
            if bytes.capacity() > MAX_PAYLOAD {
                return Err(error(
                    "indexed_budget",
                    "atlas",
                    "cache slot exceeds the fixed tile budget",
                ));
            }
            bytes.extend_from_slice(data);
            self.slots[1] = self.slots[0].take();
            self.slots[0] = Some(Slot { id, bytes });
            self.misses.push(id);
            self.peak = self.peak.max(
                self.slots
                    .iter()
                    .flatten()
                    .map(|s| s.bytes.capacity())
                    .sum(),
            );
        }
        entry.object(
            id,
            &self.slots[0].as_ref().expect("requested tile is MRU").bytes,
        )
    }
}

pub(super) fn selected_max(route: &Route, catalog: &Catalog) -> usize {
    route
        .visits
        .iter()
        .flat_map(|v| v.tiles.iter())
        .map(|&i| catalog.entries[i].bytes)
        .max()
        .expect("route has at least one validated tile")
}

pub(super) fn visit_scene(visit: &Visit, light: Light, objects: Vec<Object>) -> Result<Generated> {
    Scene {
        version: 1,
        stock_athletic_top: None,
        trace_media: None,
        point_lights: Vec::new(),
        glass: Vec::new(),
        instances: Vec::new(),
        images: Vec::new(),
        light,
        camera: visit.camera,
        objects,
    }
    .generate()
    .map_err(|why| error("indexed_geometry", "atlas", why))
}

pub(super) fn frame(visit: &Visit, counts: (usize, usize), pixels: &[u32]) -> Value {
    let (vertices, triangles) = counts;
    json!({"tiles": visit.tiles, "vertices": vertices, "triangles": triangles, "rgba_crc32": rgba_crc32(pixels)})
}

pub(super) fn report(
    out: &Path,
    frames: &[Value],
    route_file: &Source<'_>,
    atlas: &Source<'_>,
    cache: &Cache,
    catalog: &Catalog,
) -> Value {
    json!({
        "ok": true, "command": "render-indexed", "backend": "cpu", "format": "png",
        "profile": "RZIMT1_sync", "width": WIDTH, "height": HEIGHT, "out": out,
        "frames": frames, "route_positioned_read_calls": route_file.receipt.positioned_read_calls,
        "atlas": {
            "file_bytes": atlas.len(),
            "logical_reads": atlas.receipt.logical_reads, "logical_bytes": atlas.receipt.logical_bytes,
            "positioned_read_calls": atlas.receipt.positioned_read_calls,
            "positioned_bytes": atlas.receipt.positioned_bytes, "read_ranges": atlas.receipt.read_ranges,
            "tile_misses": cache.misses, "tile_hits": cache.hits, "lru_evictions": cache.evictions,
            "peak_raw_cache_bytes": cache.peak, "staging_capacity_bytes": cache.staging.capacity(),
            "directory_staging_bytes": catalog.directory_staging_bytes, "directory_retained_bytes": catalog.retained_bytes(),
        },
    })
}

// Exactly the same validation, I/O ranges, LRU order, world generation, and
// pixels on both admitted platforms. No worker, context or borrowed UI state.
pub(super) fn execute(
    mut atlas: Source<'_>,
    route_file: Source<'_>,
    catalog: Catalog,
    route: Route,
    out: &Path,
    publish: impl FnOnce(&[u32], &Source<'_>, &Source<'_>) -> Result<()>,
) -> Result<String> {
    let mut cache = Cache::new(selected_max(&route, &catalog))?;
    let mut renderer = Renderer::new();
    let mut frames = Vec::with_capacity(route.visits.len());
    let mut publish = Some(publish);
    for (i, visit) in route.visits.iter().enumerate() {
        let mut objects = allocated(visit.tiles.len())?;
        for &id in &visit.tiles {
            let entry = catalog.entries[id];
            objects.push(cache.object_with(id, entry, |stage| {
                entry.read_validated(&mut atlas, &mut stage[..entry.bytes])
            })?);
        }
        atlas.check()?;
        route_file.check()?;
        let world = visit_scene(visit, route.light, objects)?;
        let pixels = renderer
            .render(&world, &world.camera, WIDTH, HEIGHT)
            .map_err(|why| error("render", "indexed frame", why))?;
        let counts = world.meshes.iter().fold((0, 0), |(v, t), m| {
            (v + m.vertices.len(), t + m.indices.len() / 3)
        });
        frames.push(frame(visit, counts, pixels));
        if i + 1 == route.visits.len() {
            publish.take().expect("one final visit")(pixels, &atlas, &route_file)?;
        }
    }
    Ok(report(out, &frames, &route_file, &atlas, &cache, &catalog).to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn restricted_sync_parser_refuses_extended_options_before_paths() {
        for (flag, value) in [
            ("--prefetch", None),
            ("--context", Some("scene.json")),
            ("--cancel-file", Some("CANCEL")),
        ] {
            let mut args: Vec<_> = [
                "--atlas", "a.rzim", "--route", "r.json", "--out", "o.png", flag,
            ]
            .into_iter()
            .map(str::to_owned)
            .collect();
            if let Some(v) = value {
                args.push(v.to_string());
            }
            let e = Args::parse(&args, false)
                .err()
                .expect("explicitly unsupported Windows option");
            assert_eq!(e.code, "unsupported_indexed");
            assert_eq!(e.path, flag);
            assert!(Args::parse(&args, true).is_ok());
        }
    }
}
