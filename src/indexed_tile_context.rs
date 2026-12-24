//! One pinned static native context, independent of route camera and light.
use super::wire::{
    allocated, Source, MAX_TRIANGLES as TILE_TRIANGLES, MAX_VERTICES as TILE_VERTICES,
};
use crate::{
    error,
    scene::{Generated, Geometry, Mesh, Scene},
    Result, SceneError,
};
use serde::Serialize;
use std::path::Path;

const MAX_BYTES: u64 = 256 * 1024;
const MAX_OBJECTS: usize = 16;
const MAX_VERTICES: usize = 8192;
const MAX_TRIANGLES: usize = 16_384;
const MAX_TILES: usize = 2;

#[derive(Clone, Copy, Serialize)]
pub(super) struct ContextStats {
    file_bytes: u64,
    logical_reads: usize,
    positioned_read_calls: usize,
    positioned_bytes: u64,
    meshes: usize,
    vertices: usize,
    triangles: usize,
}

pub(super) struct StaticContext<'a> {
    pub(super) source: Source<'a>,
    pub(super) stats: ContextStats,
    meshes: Vec<Mesh>,
}

fn profile(path: &Path, problem: impl std::fmt::Display) -> SceneError {
    error("indexed_context_profile", path.display(), problem)
}

fn budget(path: &Path, problem: &'static str) -> SceneError {
    error("indexed_context_budget", path.display(), problem)
}

fn key_reserved(id: &str) -> bool {
    let bytes = id.as_bytes();
    bytes.len() == 5 && bytes[0] == b't' && bytes[1..].iter().all(u8::is_ascii_digit)
}

pub(super) fn open_source<'a>(
    path: &'a Path,
    atlas: &Source<'_>,
    route: &Source<'_>,
) -> Result<Source<'a>> {
    let source = Source::open(path)?;
    if source.stamp.same_inode(atlas.stamp) || source.stamp.same_inode(route.stamp) {
        return Err(error(
            "indexed_context_alias",
            path.display(),
            "context must be distinct from atlas and route",
        ));
    }
    Ok(source)
}

impl<'a> StaticContext<'a> {
    pub(super) fn prepare(mut source: Source<'a>) -> Result<Self> {
        let path = source.path;
        let size = source.stamp.len;
        if !(2..=MAX_BYTES).contains(&size) {
            return Err(budget(path, "context JSON must fit in 256 KiB"));
        }
        let mut bytes = allocated(size as usize)?;
        bytes.resize(size as usize, 0);
        source.read(0, &mut bytes)?;
        let text = std::str::from_utf8(&bytes).map_err(|why| profile(path, why))?;
        let native: Scene = serde_json::from_str(text.strip_prefix('\u{feff}').unwrap_or(text))
            .map_err(|why| profile(path, why))?;
        drop(bytes);
        // Bound and constrain the profile before asking the native generator
        // to validate descriptors, decode roles or tessellate anything.
        if !(1..=MAX_OBJECTS).contains(&native.objects.len()) {
            return Err(budget(path, "context needs 1..=16 static objects"));
        }
        if !native.images.is_empty() || native.stock_athletic_top.is_some() {
            return Err(profile(
                path,
                "context cannot contain images or a stock top",
            ));
        }
        let mut vertices = 0;
        let mut triangles = 0;
        for obj in &native.objects {
            if obj.double_sided
                || obj.base_color_texture.is_some()
                || obj.normal_texture.is_some()
                || obj.metallic_roughness_texture.is_some()
                || key_reserved(&obj.id)
            {
                return Err(profile(
                    path,
                    format_args!(
                        "{}: mapped/double-sided surfaces and reserved tNNNN IDs are not allowed",
                        obj.id
                    ),
                ));
            }
            let (v, t) = match &obj.geometry {
                Geometry::Box { .. } => (24, 12),
                Geometry::Mesh {
                    positions,
                    indices,
                    uv,
                    ..
                }
                | Geometry::MeshPacked {
                    positions,
                    indices,
                    uv,
                    ..
                }
                | Geometry::MeshCompact {
                    positions,
                    indices,
                    uv,
                    ..
                } if uv.is_empty() => (positions.len(), indices.len() / 3),
                _ => {
                    return Err(profile(
                        path,
                        format_args!(
                            "{}: expected a direct Box or an untextured static mesh without UV0",
                            obj.id
                        ),
                    ))
                }
            };
            // Source size is independently bounded. Check the actual declared
            // counts before any Generated mesh allocation.
            vertices += v;
            triangles += t;
            if vertices > MAX_VERTICES || triangles > MAX_TRIANGLES {
                return Err(budget(
                    path,
                    "context exceeds 8192 vertices or 16384 triangles",
                ));
            }
        }
        native.check_save_size().map_err(|why| profile(path, why))?;
        let world = native.generate().map_err(|why| profile(path, why))?;
        if world.meshes.len() != native.objects.len() || counts(&world) != (vertices, triangles) {
            return Err(profile(
                path,
                "native context generated unexpected topology",
            ));
        }
        // Keep only its generated geometry and open file. No context camera,
        // light, document, PNG/UV table, or original JSON is kept by the route.
        source.check()?;
        let stats = ContextStats {
            file_bytes: size,
            logical_reads: source.receipt.logical_reads,
            positioned_read_calls: source.receipt.positioned_read_calls,
            positioned_bytes: source.receipt.positioned_bytes,
            meshes: world.meshes.len(),
            vertices,
            triangles,
        };
        Ok(Self {
            source,
            stats,
            meshes: world.meshes,
        })
    }

    pub(super) fn check(&self) -> Result<()> {
        self.source.check()
    }
}

pub(super) fn counts(world: &Generated) -> (usize, usize) {
    world.meshes.iter().fold((0, 0), |(v, t), m| {
        (v + m.vertices.len(), t + m.indices.len() / 3)
    })
}

/// Present the single shared context after the ordered terrain prefix.
/// Only move small Mesh headers. The draw always uses the same context
/// vertex and index allocations, and the worker retains plain tile worlds.
pub(super) struct Overlay<'a> {
    world: &'a mut Generated,
    restore: Option<(&'a mut Vec<Mesh>, usize)>,
}

impl<'a> Overlay<'a> {
    pub(super) fn reserve(
        world: &mut Generated,
        context: Option<&StaticContext<'_>>,
    ) -> Result<()> {
        if let Some(context) = context {
            let at = world.meshes.len();
            let (vertices, triangles) = counts(world);
            if !(1..=MAX_TILES).contains(&at)
                || vertices > MAX_TILES * TILE_VERTICES
                || triangles > MAX_TILES * TILE_TRIANGLES
                || context.meshes.len() != context.stats.meshes
            {
                return Err(budget(
                    context.source.path,
                    "invalid combined indexed geometry bounds",
                ));
            }
            world
                .meshes
                .try_reserve_exact(context.meshes.len())
                .map_err(|_| {
                    budget(
                        context.source.path,
                        "could not reserve bounded combined mesh headers",
                    )
                })?;
        }
        Ok(())
    }

    /// The caller already reserved these two exact lists on its owner thread.
    pub(super) fn new(
        world: &'a mut Generated,
        context: Option<&'a mut StaticContext<'_>>,
    ) -> Self {
        let restore = context.map(|context| {
            let at = world.meshes.len();
            debug_assert!(world.meshes.capacity() - at >= context.meshes.len());
            world.meshes.append(&mut context.meshes);
            (&mut context.meshes, at)
        });
        Self { world, restore }
    }

    pub(super) fn world(&self) -> &Generated {
        self.world
    }
}

impl Drop for Overlay<'_> {
    fn drop(&mut self) {
        if let Some((meshes, at)) = self.restore.take() {
            // Vec::append didn't shrink the context header allocation.
            debug_assert!(meshes.is_empty() && meshes.capacity() >= self.world.meshes.len() - at);
            meshes.extend(self.world.meshes.drain(at..));
        }
    }
}
