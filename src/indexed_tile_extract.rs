//! Materialize one authored RZIMT1 visit as ordinary editable static meshes.
use super::{
    publish::{extraction_input, Kind, NewOutput},
    sync::Route,
    wire::{allocated, Catalog, Source, MAX_PAYLOAD},
};
use crate::{
    error,
    scene::{Geometry, Scene, MAX_SCENE_BYTES},
    Result,
};
use serde_json::{json, Value};
use std::{
    io::{BufWriter, Write},
    path::Path,
};

const OUTPUT_BUFFER: usize = 8192;

struct Args<'a> {
    atlas: &'a Path,
    route: &'a Path,
    visit: usize,
    out: &'a Path,
}

fn path_arg<'a>(value: &'a str, suffix: &str, flag: &'static str) -> Result<&'a Path> {
    let path = Path::new(value);
    // Match the literal terminal component; Path can otherwise normalize
    // a trailing separator or `/.` into an apparently eligible filename.
    let leaf = value
        .rsplit(std::path::is_separator)
        .next()
        .unwrap_or_default();
    if !(leaf.len() > suffix.len()
        && leaf.as_bytes()[leaf.len() - suffix.len()..].eq_ignore_ascii_case(suffix.as_bytes())
        && path.file_name().and_then(|n| n.to_str()) == Some(leaf))
    {
        return Err(error(
            "indexed_path",
            flag,
            format!("expected a named {suffix} file"),
        ));
    }
    Ok(path)
}

impl<'a> Args<'a> {
    fn parse(args: &'a [String]) -> Result<Self> {
        let (mut atlas, mut route, mut visit, mut out) = (None, None, None, None);
        let mut it = args.iter().map(String::as_str);
        while let Some(flag) = it.next() {
            let dest = match flag {
                "--atlas" => &mut atlas,
                "--route" => &mut route,
                "--visit" => &mut visit,
                "--out" => &mut out,
                _ => {
                    return Err(error(
                        "usage",
                        flag,
                        "extract-indexed expects only --atlas, --route, --visit and --out",
                    ))
                }
            };
            if dest.is_some() {
                return Err(error("usage", flag, "duplicate option"));
            }
            *dest = Some(
                it.next()
                    .filter(|v| !v.is_empty() && !v.starts_with("--"))
                    .ok_or_else(|| error("usage", flag, "expected one value"))?,
            );
        }
        let visit_error = || {
            error(
                "usage",
                "--visit",
                "specify one zero-based authored visit ordinal",
            )
        };
        let visit = visit
            .filter(|v| v.bytes().all(|b| b.is_ascii_digit()))
            .ok_or_else(visit_error)?;
        Ok(Self {
            atlas: path_arg(
                atlas.ok_or_else(|| error("usage", "--atlas", "provide an existing .rzim"))?,
                ".rzim",
                "--atlas",
            )?,
            route: path_arg(
                route
                    .ok_or_else(|| error("usage", "--route", "provide an authored route .json"))?,
                ".json",
                "--route",
            )?,
            visit: visit.parse().map_err(|_| visit_error())?,
            out: path_arg(
                out.ok_or_else(|| error("usage", "--out", "provide a new .scene.json"))?,
                ".scene.json",
                "--out",
            )?,
        })
    }
}

fn receipt(source: &Source<'_>) -> Value {
    json!({
        "file_bytes": source.len(),
        "logical_reads": source.receipt.logical_reads,
        "logical_bytes": source.receipt.logical_bytes,
        "positioned_read_calls": source.receipt.positioned_read_calls,
        "positioned_bytes": source.receipt.positioned_bytes,
        "read_ranges": source.receipt.read_ranges,
    })
}

pub(crate) fn run(args: &[String]) -> Result<String> {
    run_with(args, || Ok(()))
}

fn run_with(args: &[String], before_publish: impl FnOnce() -> Result<()>) -> Result<String> {
    let args = Args::parse(args)?;
    let destination = NewOutput::open(args.out, Kind::Scene)?;
    let out = destination.path();
    let atlas_path = extraction_input(args.atlas)?;
    let route_path = extraction_input(args.route)?;
    let mut atlas = Source::open_named(&atlas_path, "--atlas")?;
    let mut route_file = Source::open_named(&route_path, "--route")?;
    if atlas.same_file(&route_file) {
        return Err(error(
            "indexed_path",
            "extract-indexed",
            "atlas and route must be distinct files",
        ));
    }
    let catalog = Catalog::read(&mut atlas)?;
    let Route { light, visits, .. } = Route::read(&mut route_file, catalog.entries.len())?;
    let visit = visits
        .into_iter()
        .nth(args.visit)
        .ok_or_else(|| error("indexed_route", "--visit", "unknown authored visit"))?;
    let cap = visit
        .tiles
        .iter()
        .map(|&tile| catalog.entries[tile].bytes)
        .max()
        .expect("validated visits contain one or two authored tiles");
    let directory_staging_bytes = catalog.directory_staging_bytes;
    let directory_retained_bytes = catalog.retained_bytes();
    let mut staging = allocated(cap)?;
    let payload_staging_bytes = staging.capacity();
    if payload_staging_bytes > MAX_PAYLOAD {
        return Err(error(
            "indexed_budget",
            "atlas",
            "staging exceeds the fixed tile budget",
        ));
    }
    staging.resize(cap, 0);
    let mut objects = allocated(visit.tiles.len())?;
    let (mut vertices, mut triangles, mut selected_payload_bytes) = (0, 0, 0);
    let read = (|| -> Result<()> {
        for &tile in &visit.tiles {
            route_file.check()?;
            let entry = catalog.entries[tile];
            let bytes = &mut staging[..entry.bytes];
            entry.read_validated(&mut atlas, bytes)?;
            let object = entry.object(tile, bytes)?;
            let Geometry::Mesh {
                positions, indices, ..
            } = &object.geometry
            else {
                unreachable!("an indexed entry makes one direct native mesh");
            };
            vertices += positions.len();
            triangles += indices.len() / 3;
            selected_payload_bytes += entry.bytes;
            objects.push(object);
        }
        Ok(())
    })();
    // Both global input pins outrank an ordinary selected tile read error.
    atlas.check()?;
    route_file.check()?;
    read?;
    drop(staging);
    drop(catalog);

    let scene = Scene {
        version: 1,
        stock_athletic_top: None,
        trace_media: None,
        point_lights: Vec::new(),
        glass: Vec::new(),
        instances: Vec::new(),
        images: Vec::new(),
        camera: visit.camera,
        light,
        objects,
    };
    // The wire geometry is a narrow static subset, but the normal native
    // persistability checks still apply (for example roughness and smoothing).
    scene
        .validate()
        .map_err(|why| error("indexed_geometry", "atlas", why))?;
    let compact = scene.compact_save_size()?;
    let newline = compact < MAX_SCENE_BYTES;
    let output_bytes = compact + usize::from(newline);
    let mut output_buffer_bytes = 0;
    destination.publish(
        output_bytes,
        |file| {
            let mut writer = BufWriter::with_capacity(OUTPUT_BUFFER, file);
            output_buffer_bytes = writer.capacity();
            serde_json::to_writer(&mut writer, &scene)?;
            if newline {
                writer.write_all(b"\n")?;
            }
            writer.flush()?;
            if writer.get_ref().metadata()?.len() != output_bytes as u64 {
                return Err(error(
                    "output_io",
                    out.display(),
                    "native output size changed before publication",
                )
                .into());
            }
            Ok(())
        },
        || {
            before_publish()?;
            atlas.check()?;
            route_file.check()?;
            Ok(())
        },
    )?;

    Ok(json!({
        "ok": true, "command": "extract-indexed", "profile": "RZIMT1_selection", "format": "scene_json", "out": out,
        "visit": args.visit, "tiles": visit.tiles, "vertices": vertices, "triangles": triangles,
        "selected_payload_bytes": selected_payload_bytes, "payload_staging_bytes": payload_staging_bytes,
        "directory_staging_bytes": directory_staging_bytes, "directory_retained_bytes": directory_retained_bytes,
        "output_buffer_bytes": output_buffer_bytes, "output_bytes": output_bytes,
        "atlas": receipt(&atlas), "route": receipt(&route_file),
    }).to_string())
}

#[cfg(all(test, target_os = "linux", feature = "desktop"))]
#[path = "indexed_tile_extract_tests.rs"]
mod tests;
