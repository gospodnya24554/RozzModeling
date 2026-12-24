//! Produce the existing static indexed wire format, with no second archive copy.
use super::super::publish::{Kind, NewOutput};
use super::{
    allocated, crc32, Entry, Source, ENTRY_BYTES, HEADER_BYTES, MAGIC, MAX_ENTRIES, MAX_PAYLOAD,
    MAX_SOURCE_BYTES, MAX_TRIANGLES, MAX_VERTICES,
};
use crate::{
    error, height_atlas, ms,
    scene::{Geometry, Mesh, Scene, SceneError, Terrain, MAX_SCENE_BYTES},
    Result,
};
use glam::Vec3;
use serde_json::json;
use std::{
    fs::File,
    io::{Seek, SeekFrom, Write},
    path::Path,
    time::Instant,
};

struct Args<'a> {
    scene: &'a Path,
    atlas: Option<&'a Path>,
    out: &'a Path,
}

impl<'a> Args<'a> {
    fn parse(args: &'a [String]) -> Result<Self> {
        let (mut scene, mut atlas, mut out) = (None, None, None);
        let mut args = args.iter().map(String::as_str);
        while let Some(flag) = args.next() {
            let slot = match flag {
                "--scene" => &mut scene,
                "--height-atlas" => &mut atlas,
                "--out" => &mut out,
                _ => {
                    return Err(error(
                        "usage",
                        flag,
                        "pack-indexed expects --scene and --out",
                    ))
                }
            };
            if slot.is_some() {
                return Err(error("usage", flag, "duplicate option"));
            }
            *slot = Some(Path::new(
                args.next()
                    .filter(|s| !s.is_empty() && !s.starts_with("--"))
                    .ok_or_else(|| error("usage", flag, "expected a named path"))?,
            ));
        }
        let scene = scene.ok_or_else(|| error("usage", "--scene", "provide a native .json"))?;
        let out = out.ok_or_else(|| error("usage", "--out", "provide a new .rzim"))?;
        for (path, suffix, flag) in [
            (Some(scene), "json", "--scene"),
            (Some(out), "rzim", "--out"),
            (atlas, "rzhf", "--height-atlas"),
        ] {
            let Some(path) = path else { continue };
            #[cfg(windows)]
            if path
                .to_str()
                .and_then(|value| value.rsplit(std::path::is_separator).next())
                != path.file_name().and_then(|name| name.to_str())
            {
                return Err(error(
                    "indexed_path",
                    flag,
                    "expected one literal file leaf",
                ));
            }
            if !path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case(suffix))
            {
                return Err(error(
                    "indexed_path",
                    flag,
                    format!("expected a .{suffix} path"),
                ));
            }
        }
        Ok(Self { scene, atlas, out })
    }
}

fn load_scene(source: &mut Source<'_>) -> Result<Scene> {
    let len = source.len();
    if len > MAX_SCENE_BYTES as u64 {
        return Err(error(
            "input_too_large",
            source.path.display(),
            format!("maximum {MAX_SCENE_BYTES} bytes"),
        ));
    }
    let mut bytes = allocated(len as usize)?;
    bytes.resize(len as usize, 0);
    source.read(0, &mut bytes)?;
    let text = std::str::from_utf8(&bytes)
        .map_err(|why| error("input_encoding", source.path.display(), why))?;
    Scene::parse(text.strip_prefix('\u{feff}').unwrap_or(text))
}

fn pack_scope(scene: &Scene) -> Result<()> {
    if scene.objects.is_empty() {
        return Err(error(
            "indexed_pack_scope",
            "objects",
            "expected at least one source object",
        ));
    }
    if !scene.images.is_empty() {
        return Err(error(
            "indexed_pack_scope",
            "images",
            "RZIMT1 does not store images",
        ));
    }
    if scene.stock_athletic_top.is_some() {
        return Err(error(
            "indexed_pack_scope",
            "stock_athletic_top",
            "RZIMT1 does not store a stock top",
        ));
    }
    for (i, object) in scene.objects.iter().enumerate() {
        if object.double_sided {
            return Err(error(
                "unsupported_double_sided_backend",
                format!("objects[{i}]"),
                "RZIMT1 does not store authored double-sided materials",
            ));
        }
        if object.base_color_texture.is_some()
            || object.normal_texture.is_some()
            || object.metallic_roughness_texture.is_some()
        {
            return Err(error(
                "indexed_pack_scope",
                format!("objects[{i}]"),
                "RZIMT1 does not store material maps",
            ));
        }
        match &object.geometry {
            Geometry::Terrain(_) => {}
            Geometry::MeshCompactRgb { .. } => {
                return Err(error(
                    "unsupported_vertex_color_backend",
                    format!("objects[{i}].geometry"),
                    "RZIMT1 does not store authored vertex RGB",
                ))
            }
            Geometry::Mesh { uv, .. }
            | Geometry::MeshPacked { uv, .. }
            | Geometry::MeshCompact { uv, .. }
                if uv.is_empty() => {}
            _ => return Err(error(
                "indexed_pack_scope",
                format!("objects[{i}].geometry"),
                "expected direct static indexed geometry without UV or a finite procedural terrain",
            )),
        }
    }
    Ok(())
}

fn atlas_scope(scene: &Scene) -> Result<&Terrain> {
    let mismatch = || {
        error(
            "atlas_scene",
            "--height-atlas",
            "RZHF1 packing requires exactly one direct, untextured finite Terrain",
        )
    };
    let [object] = scene.objects.as_slice() else {
        return Err(mismatch());
    };
    let Geometry::Terrain(terrain) = &object.geometry else {
        return Err(mismatch());
    };
    if terrain.lod_pixels != 0. {
        return Err(error(
            "indexed_atlas_detail",
            "objects[0].geometry.lod_pixels",
            "RZHF1 packing requires exact full detail (lod_pixels = 0)",
        ));
    }
    // The full-resolution native tile has (n+1)^2 rows and 2*n^2 faces.
    // Reject known out-of-profile resolutions before reading an atlas block.
    if !matches!(terrain.resolution, 8 | 16) {
        return Err(tile_error(
            0,
            "RZHF1 full-detail tiles must fit the existing RZIMT1 vertex/triangle limits (8 or 16 cells)",
        ));
    }
    Ok(terrain)
}

fn tile_error(ordinal: usize, why: impl std::fmt::Display) -> SceneError {
    error("indexed_pack_geometry", format!("tiles[{ordinal}]"), why)
}

fn extent_error() -> SceneError {
    error(
        "indexed_budget",
        "--out",
        "RZIMT1 archive exceeds its byte or tile limits",
    )
}

fn tile_len(mesh: &Mesh, ordinal: usize) -> Result<usize> {
    let vertices = mesh.vertices.len();
    let triangles = mesh.indices.len() / 3;
    if !(3..=MAX_VERTICES).contains(&vertices)
        || !(1..=MAX_TRIANGLES).contains(&triangles)
        || !mesh.indices.len().is_multiple_of(3)
    {
        return Err(tile_error(
            ordinal,
            "a tile needs 3..=1024 vertices and 1..=2048 complete triangles",
        ));
    }
    vertices
        .checked_mul(24)
        .and_then(|v| triangles.checked_mul(12).and_then(|t| v.checked_add(t)))
        .filter(|&bytes| bytes <= MAX_PAYLOAD)
        .ok_or_else(extent_error)
}

struct Layout {
    file_bytes: u64,
    directory_bytes: usize,
    data_start: u64,
    max_payload: usize,
    vertices: usize,
    triangles: usize,
}

impl Layout {
    fn new(meshes: &[Mesh]) -> Result<Self> {
        if meshes.is_empty() {
            return Err(error(
                "indexed_pack_scope",
                "tiles",
                "the source emitted no indexed tiles",
            ));
        }
        if meshes.len() > MAX_ENTRIES {
            return Err(extent_error());
        }
        let directory_bytes = meshes
            .len()
            .checked_mul(ENTRY_BYTES)
            .ok_or_else(extent_error)?;
        let data_start = (HEADER_BYTES as u64)
            .checked_add(directory_bytes as u64)
            .ok_or_else(extent_error)?;
        let mut layout = Self {
            file_bytes: data_start,
            directory_bytes,
            data_start,
            max_payload: 0,
            vertices: 0,
            triangles: 0,
        };
        for (ordinal, mesh) in meshes.iter().enumerate() {
            let len = tile_len(mesh, ordinal)?;
            layout.file_bytes = bounded_end(layout.file_bytes, len)?;
            layout.max_payload = layout.max_payload.max(len);
            layout.vertices = layout
                .vertices
                .checked_add(mesh.vertices.len())
                .ok_or_else(extent_error)?;
            layout.triangles = layout
                .triangles
                .checked_add(mesh.indices.len() / 3)
                .ok_or_else(extent_error)?;
        }
        Ok(layout)
    }
}

fn bounded_end(offset: u64, bytes: usize) -> Result<u64> {
    offset
        .checked_add(bytes as u64)
        .filter(|&end| end <= MAX_SOURCE_BYTES)
        .ok_or_else(extent_error)
}

fn encode_payload(mesh: &Mesh, payload: &mut Vec<u8>) {
    payload.clear();
    for vertex in &mesh.vertices {
        for component in vertex
            .position
            .to_array()
            .into_iter()
            .chain(vertex.normal.to_array())
        {
            payload.extend_from_slice(&component.to_le_bytes());
        }
    }
    for &index in &mesh.indices {
        payload.extend_from_slice(&index.to_le_bytes());
    }
}

fn reader_reconstruction(mesh: &Mesh, ordinal: usize) -> Result<()> {
    let bits = |p: Vec3| p.to_array().map(f32::to_bits);
    if mesh
        .vertices
        .iter()
        .any(|v| bits(Vec3::ZERO + v.position) != bits(v.position))
    {
        return Err(tile_error(
            ordinal,
            "reader zero translation would change world coordinates",
        ));
    }
    // The shared wire check has already established the exact
    // indices and nondegenerate faces. Native static_mesh still accumulates
    // geometric normals in face order before restoring the authored normals.
    // Match that f32 add/normalizability check without a second decoded world.
    let mut sums = [Vec3::ZERO; MAX_VERTICES];
    for indices in mesh.indices.as_chunks::<3>().0 {
        let [a, b, c] = indices.map(|i| i as usize);
        let [p, q, r] = [a, b, c].map(|i| mesh.vertices[i].position);
        let normal = (q - p).cross(r - p);
        sums[a] += normal;
        sums[b] += normal;
        sums[c] += normal;
    }
    if sums[..mesh.vertices.len()]
        .iter()
        .any(|sum| sum.try_normalize().is_none())
    {
        return Err(tile_error(
            ordinal,
            "reader cannot reconstruct uncancelled native normals",
        ));
    }
    Ok(())
}

fn put_u32(data: &mut [u8], at: usize, value: u32) {
    data[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(data: &mut [u8], at: usize, value: u64) {
    data[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

fn write_archive(
    file: &mut File,
    meshes: &[Mesh],
    layout: &Layout,
    directory: &mut [u8],
    payload: &mut Vec<u8>,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    // Reserve only file offsets (not an in-memory spool), then stream each
    // validated tile and fill the metadata at the front of the same inode.
    file.seek(SeekFrom::Start(layout.data_start))?;
    let mut offset = layout.data_start;
    let (rows, extra) = directory.as_chunks_mut::<ENTRY_BYTES>();
    if !extra.is_empty() || rows.len() != meshes.len() {
        return Err(extent_error().into());
    }
    for (ordinal, (mesh, row)) in meshes.iter().zip(rows).enumerate() {
        let bytes = tile_len(mesh, ordinal)?;
        if !mesh.uv.is_empty()
            || mesh.paint.is_some()
            || mesh.normal_paint.is_some()
            || mesh.metallic_roughness.is_some()
        {
            return Err(tile_error(ordinal, "cannot drop a generated UV or material map").into());
        }
        let material = mesh.material;
        if !material.base_color.is_finite()
            || material.base_color.min_element() < 0.
            || material.base_color.max_element() > 1.
            || !(0.04..=1.).contains(&material.roughness)
            || !(0.0..=1.).contains(&material.metallic)
        {
            return Err(tile_error(
                ordinal,
                "generated material is outside the native reader profile",
            )
            .into());
        }
        encode_payload(mesh, payload);
        if payload.len() != bytes {
            return Err(tile_error(
                ordinal,
                "encoded payload size differs from its indexed extent",
            )
            .into());
        }
        let entry = Entry {
            vertices: mesh.vertices.len(),
            triangles: mesh.indices.len() / 3,
            crc: crc32(payload),
            offset,
            bytes,
            material: mesh.material,
        };
        entry
            .validate_payload_geometry(payload)
            .map_err(|why| tile_error(ordinal, why.message))?;
        reader_reconstruction(mesh, ordinal)?;
        put_u32(row, 0, ordinal as u32);
        put_u32(row, 4, entry.vertices as u32);
        put_u32(row, 8, entry.triangles as u32);
        put_u32(row, 12, entry.crc);
        put_u64(row, 16, entry.offset);
        put_u32(row, 24, entry.bytes as u32);
        let material = entry.material;
        for (i, component) in material
            .base_color
            .to_array()
            .into_iter()
            .chain([material.roughness, material.metallic])
            .enumerate()
        {
            put_u32(row, 32 + 4 * i, component.to_bits());
        }
        file.write_all(payload)?;
        offset = bounded_end(offset, bytes)?;
    }
    if offset != layout.file_bytes || file.metadata()?.len() != layout.file_bytes {
        return Err(extent_error().into());
    }
    let mut header = [0; HEADER_BYTES];
    header[..MAGIC.len()].copy_from_slice(MAGIC);
    put_u32(&mut header, 8, HEADER_BYTES as u32);
    put_u32(&mut header, 16, meshes.len() as u32);
    put_u32(&mut header, 20, ENTRY_BYTES as u32);
    put_u64(&mut header, 24, HEADER_BYTES as u64);
    put_u64(&mut header, 32, layout.file_bytes);
    put_u32(&mut header, 40, crc32(directory));
    let header_crc = crc32(&header[..60]);
    put_u32(&mut header, 60, header_crc);
    file.seek(SeekFrom::Start(0))?;
    file.write_all(&header)?;
    file.write_all(directory)?;
    Ok(())
}

pub(crate) fn run(args: &[String]) -> Result<String> {
    run_with_commit(args, || Ok(()))
}

fn run_with_commit(args: &[String], before_publish: impl FnOnce() -> Result<()>) -> Result<String> {
    let args = Args::parse(args)?;
    let destination = NewOutput::open(args.out, Kind::Archive)?;
    let out = destination.path();
    let mut source = Source::open_named(args.scene, "--scene")?;
    let scene = load_scene(&mut source)?;
    pack_scope(&scene)?;
    let start = Instant::now();
    let mut atlas = None;
    let world = if let Some(path) = args.atlas {
        let terrain = atlas_scope(&scene)?;
        let (world, stats, pin) = height_atlas::render_world_pinned(
            &scene,
            path,
            #[cfg(target_os = "linux")]
            out,
        )?;
        atlas = Some((
            pin,
            stats,
            terrain.min_chunk,
            terrain.chunks,
            terrain.resolution,
        ));
        world
    } else {
        scene.generate()?
    };
    let generation_ms = ms(start.elapsed());
    drop(scene);
    let start = Instant::now();
    let layout = Layout::new(&world.meshes)?;
    let mut directory = allocated(layout.directory_bytes)?;
    let mut payload = allocated(layout.max_payload)?;
    if directory.capacity() > MAX_ENTRIES * ENTRY_BYTES || payload.capacity() > MAX_PAYLOAD {
        return Err(extent_error());
    }
    directory.resize(layout.directory_bytes, 0);
    destination.publish(
        layout.file_bytes as usize,
        |file| write_archive(file, &world.meshes, &layout, &mut directory, &mut payload),
        || {
            before_publish()?;
            source.check()?;
            if let Some((pin, ..)) = &atlas {
                pin.check()?;
            }
            Ok(())
        },
    )?;
    let pack_publish_ms = ms(start.elapsed());
    let mut report = json!({
        "ok": true, "command": "pack-indexed", "format": "rzim", "profile": "RZIMT1", "out": out,
        "tiles": world.meshes.len(), "vertices": layout.vertices, "triangles": layout.triangles,
        "output_bytes": layout.file_bytes, "payload_staging_bytes": payload.capacity(),
        "directory_staging_bytes": directory.capacity(), "generation_ms": generation_ms,
        "pack_publish_ms": pack_publish_ms,
    });
    if let Some((_, stats, min_chunk, chunks, resolution)) = atlas {
        report["height_atlas"] = json!(stats);
        report["terrain_window"] = json!({
            "min_chunk": min_chunk, "chunks": chunks, "resolution": resolution,
            "tile_order": "z_then_x",
        });
    }
    Ok(report.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{Material, Vertex};

    #[test]
    fn archive_rejects_wire_valid_faces_whose_native_normals_cancel() {
        let mesh = Mesh {
            double_sided: false,
            vertex_rgb: None,
            paint: None,
            normal_paint: None,
            metallic_roughness: None,
            uv: Vec::new(),
            vertices: [Vec3::ZERO, Vec3::X, Vec3::Y]
                .into_iter()
                .map(|position| Vertex {
                    position,
                    normal: Vec3::Z,
                })
                .collect(),
            indices: vec![0, 1, 2, 0, 2, 1],
            material: Material {
                base_color: Vec3::ONE,
                roughness: 0.8,
                metallic: 0.0,
            },
        };
        let bytes = tile_len(&mesh, 0).unwrap();
        let mut payload = Vec::with_capacity(bytes);
        encode_payload(&mesh, &mut payload);
        let entry = Entry {
            vertices: mesh.vertices.len(),
            triangles: mesh.indices.len() / 3,
            crc: crc32(&payload),
            offset: 128,
            bytes,
            material: mesh.material,
        };
        // The original wire check alone doesn't promise renderability.
        entry.validate_payload_geometry(&payload).unwrap();
        assert_eq!(
            reader_reconstruction(&mesh, 0).unwrap_err().code,
            "indexed_pack_geometry"
        );
    }
}

#[cfg(all(test, target_os = "linux"))]
#[path = "indexed_tile_pack_atlas_tests.rs"]
mod atlas_tests;
