//! Linux additions to the synchronous indexed route: existing-file replacement,
//! cancellation, optional prefetch and optional static context.
pub(super) use super::sync::{Route, HEIGHT, WIDTH};
#[cfg(all(test, feature = "desktop"))]
use super::wire::rgba_crc32;
use super::{
    context::{self, Overlay, StaticContext},
    prefetch::Worker,
    sync,
    sync::{Args, Cache},
    wire::{allocated, Catalog, Entry, Source, Stamp},
};
#[cfg(all(test, feature = "desktop"))]
use crate::scene::{Camera, Scene};
use crate::{
    error, output,
    render::Renderer,
    scene::{Object, SceneError},
    Result,
};
use serde_json::json;
use std::{
    fs, io,
    path::{Path, PathBuf},
};

pub(super) fn resolve_leaf(p: &Path) -> Result<PathBuf> {
    let leaf = p
        .file_name()
        .ok_or_else(|| error("indexed_path", p.display(), "expected a named leaf"))?;
    let parent = p
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let parent = parent
        .canonicalize()
        .map_err(|e| error("indexed_path", p.display(), e))?;
    if !parent.is_dir() {
        return Err(error(
            "indexed_path",
            p.display(),
            "containing directory must already exist",
        ));
    }
    Ok(parent.join(leaf))
}

fn output_stamp(path: &Path) -> Result<Option<Stamp>> {
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(error("output_io", path.display(), e)),
        Ok(m) if m.permissions().readonly() || !m.is_file() => Err(error(
            "output_conflict",
            path.display(),
            "refusing a read-only file, symlink or special output",
        )),
        Ok(m) => Ok(Stamp::regular(&m)),
    }
}

fn marker(path: Option<&Path>) -> Result<()> {
    let Some(path) = path else {
        return Ok(());
    };
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(error("indexed_cancel_marker", path.display(), e)),
        Ok(m) if m.is_file() => Err(error(
            "indexed_cancelled",
            path.display(),
            "cancelled before publication",
        )),
        Ok(_) => Err(error(
            "indexed_cancel_marker",
            path.display(),
            "cancellation marker must be a regular file",
        )),
    }
}

impl Cache {
    fn first_miss(&self, tiles: &[usize]) -> Option<usize> {
        tiles.iter().copied().find(|&id| self.slot(id).is_none())
    }

    fn object(
        &mut self,
        id: usize,
        entry: Entry,
        source: &mut Source<'_>,
        worker: Option<&mut Worker<'_>>,
    ) -> Result<Object> {
        self.object_with(id, entry, |stage| {
            if let Some(ready) = worker.map(|io| io.on_miss(id)).transpose()?.flatten() {
                source.check()?;
                source.receipt.absorb_tile(entry, ready.receipt)?;
                *stage = ready.staging;
            } else {
                entry.read_validated(source, &mut stage[..entry.bytes])?;
            }
            Ok(())
        })
    }
}

pub(crate) fn run(args: &[String]) -> Result<String> {
    run_with(args, || Ok(()))
}

fn write_error(e: Box<dyn std::error::Error>, path: &Path) -> SceneError {
    match e.downcast::<SceneError>() {
        Ok(problem) => *problem,
        Err(e) => error("output_io", path.display(), e),
    }
}

fn run_with(args: &[String], before_rename: impl FnOnce() -> Result<()>) -> Result<String> {
    run_with_hooks(args, before_rename, |_| {})
}

fn run_with_hooks(
    args: &[String],
    before_rename: impl FnOnce() -> Result<()>,
    after_dispatch: impl FnMut(usize),
) -> Result<String> {
    let args = Args::parse(args, true)?;
    let atlas_path = resolve_leaf(args.atlas)?;
    let route_path = resolve_leaf(args.route)?;
    let out = resolve_leaf(args.out)?;
    let cancel = args.cancel.map(resolve_leaf).transpose()?;
    let context_path = args.context.map(resolve_leaf).transpose()?;
    if cancel
        .as_ref()
        .is_some_and(|p| p == &out || p == &atlas_path || p == &route_path)
    {
        return Err(error(
            "output_conflict",
            "paths",
            "cancellation marker aliases an input or output path",
        ));
    }
    let mut atlas = Source::open(&atlas_path)?;
    let mut route_file = Source::open(&route_path)?;
    let held = output_stamp(&out)?;
    let context_source = context_path
        .as_deref()
        .map(|path| context::open_source(path, &atlas, &route_file))
        .transpose()?;
    if let Some(source) = &context_source {
        if out.as_path() == source.path
            || held.is_some_and(|s| s.same_inode(source.stamp))
            || cancel.as_ref().is_some_and(|path| {
                path.as_path() == source.path
                    || fs::symlink_metadata(path)
                        .ok()
                        .as_ref()
                        .and_then(Stamp::regular)
                        .is_some_and(|s| s.same_inode(source.stamp))
            })
        {
            return Err(error(
                "output_conflict",
                out.display(),
                "output and cancellation paths must not alias the static context",
            ));
        }
    }
    if atlas.stamp.same_inode(route_file.stamp)
        || out == atlas_path
        || out == route_path
        || held.is_some_and(|s| atlas.stamp.same_inode(s) || route_file.stamp.same_inode(s))
    {
        return Err(error(
            "output_conflict",
            out.display(),
            "atlas, route and output must be distinct, unaliased files",
        ));
    }
    marker(cancel.as_deref())?;
    let catalog = Catalog::read(&mut atlas)?;
    let route = Route::read(&mut route_file, catalog.entries.len())?;
    if !args.prefetch && context_source.is_none() && cancel.is_none() {
        return sync::execute(
            atlas,
            route_file,
            catalog,
            route,
            &out,
            |pixels, atlas, route_file| {
                output::write_png_guarded(&out, WIDTH, HEIGHT, pixels, held.is_none(), || {
                    before_rename()?;
                    atlas.check()?;
                    route_file.check()?;
                    if !output_stamp(&out).is_ok_and(|current| current == held) {
                        return Err(error(
                            "output_changed",
                            out.display(),
                            "the final path changed during rendering",
                        )
                        .into());
                    }
                    Ok(())
                })
                .map_err(|why| write_error(why, &out))
            },
        );
    }
    let context = context_source.map(StaticContext::prepare).transpose()?;
    let max_payload = sync::selected_max(&route, &catalog);
    let executor = RenderRoute {
        atlas,
        route_file,
        out: &out,
        cancel: cancel.as_deref(),
        held,
        catalog,
        route,
        context,
        max_payload,
    };
    if args.prefetch && executor.route.visits.len() > 1 {
        let background = executor.atlas.fork_for_prefetch()?;
        std::thread::scope(|scope| {
            let worker = Worker::spawn(scope, background)?;
            executor.execute(true, Some(worker), before_rename, after_dispatch)
        })
    } else {
        executor.execute(args.prefetch, None, before_rename, after_dispatch)
    }
}

struct RenderRoute<'a> {
    atlas: Source<'a>,
    route_file: Source<'a>,
    out: &'a Path,
    cancel: Option<&'a Path>,
    held: Option<Stamp>,
    catalog: Catalog,
    route: Route,
    context: Option<StaticContext<'a>>,
    max_payload: usize,
}

impl RenderRoute<'_> {
    fn execute(
        self,
        asynchronous: bool,
        mut worker: Option<Worker<'_>>,
        before_rename: impl FnOnce() -> Result<()>,
        mut after_dispatch: impl FnMut(usize),
    ) -> Result<String> {
        let Self {
            mut atlas,
            route_file,
            out,
            cancel,
            held,
            catalog,
            route,
            mut context,
            max_payload,
        } = self;
        let mut cache = Cache::new(max_payload)?;
        let mut renderer = Renderer::new();
        let mut frames = Vec::with_capacity(route.visits.len());
        let mut hook = Some(before_rename);
        let worker_count = usize::from(worker.is_some());
        let mut transitions = Vec::new();

        for (i, visit) in route.visits.iter().enumerate() {
            marker(cancel)?;
            if let Some(context) = &context {
                context.check()?;
            }
            let mut objects = allocated(visit.tiles.len())?;
            for &id in &visit.tiles {
                marker(cancel)?;
                objects.push(cache.object(id, catalog.entries[id], &mut atlas, worker.as_mut())?);
            }
            atlas.check()?;
            route_file.check()?;
            marker(cancel)?;
            let mut world = sync::visit_scene(visit, route.light, objects)?;
            Overlay::reserve(&mut world, context.as_ref())?;
            let overlay = Overlay::new(&mut world, context.as_mut());
            let drawn_world = overlay.world();

            let timed = if let (Some(io), Some(next)) = (worker.as_mut(), route.visits.get(i + 1)) {
                if let Some(id) = cache.first_miss(&next.tiles) {
                    // Ownership, not a copy: the renderer needs neither this
                    // buffer nor the next tile until its ordinary demand.
                    io.dispatch(
                        i,
                        id,
                        catalog.entries[id],
                        std::mem::take(&mut cache.staging),
                    )?;
                    after_dispatch(i);
                    marker(cancel)?;
                    Some(io)
                } else {
                    None
                }
            } else {
                None
            };
            let first = timed.as_ref().map(|io| io.ticks());
            let pixels = renderer
                .render(drawn_world, &drawn_world.camera, WIDTH, HEIGHT)
                .map_err(|e| error("render", "indexed frame", e))?;
            if let (Some(io), Some(first)) = (timed, first) {
                io.finish_render([first, io.ticks()])?;
            }

            let (vertices, triangles) = context::counts(drawn_world);
            drop(overlay);
            if let Some(context) = &context {
                context.check()?;
            }
            frames.push(sync::frame(visit, (vertices, triangles), pixels));
            if i + 1 == route.visits.len() {
                if let Some(io) = worker.take() {
                    transitions = io.finish()?;
                }
                marker(cancel)?;
                output::write_png_guarded(out, WIDTH, HEIGHT, pixels, held.is_none(), || {
                    hook.take().expect("only one final commit")()?;
                    atlas.check()?;
                    route_file.check()?;
                    if let Some(context) = &context {
                        context.check()?;
                    }
                    if !output_stamp(out).is_ok_and(|current| current == held) {
                        return Err(error(
                            "output_changed",
                            out.display(),
                            "the final path changed during rendering",
                        )
                        .into());
                    }
                    marker(cancel)?;
                    Ok(())
                })
                .map_err(|e| write_error(e, out))?;
            }
        }

        let mut report = sync::report(out, &frames, &route_file, &atlas, &cache, &catalog);
        if let Some(context) = &context {
            report["context"] = json!(context.stats);
        }
        if asynchronous {
            report["profile"] = json!("RZIMT1_prefetch");
            report["prefetch"] = json!({
                "worker_count": worker_count,
                "stage_capacity_bytes": cache.staging.capacity(),
                "transitions": transitions,
            });
        }
        Ok(report.to_string())
    }
}

#[cfg(test)]
#[path = "indexed_tile_command_tests.rs"]
mod tests;
