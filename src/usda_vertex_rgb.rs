//! New-file-only displayColor exchange in the existing closed USDA reader profile.
use super::{materials, validate_triangles, write_stage};
use crate::{
    error, geometry,
    import::MAX_IMPORT_BYTES,
    ms, output, read_json,
    scene::{packed_rgb, Generated, Geometry, Scene, SceneError, MAX_SCENE_BYTES},
    Result,
};
use serde_json::json;
use std::{fs, io, path::Path, time::Instant};

pub(crate) const PRESERVE_VERTEX_RGB: &str = "--preserve-usda-vertex-colors";
const MAX_PROFILE_TRIANGLES: usize = 32_768;

fn scope(path: &str, reason: &'static str) -> SceneError {
    error("unsupported_usda_vertex_colors", path, reason)
}

fn source_scope(scene: &Scene) -> Result<()> {
    let [object] = scene.objects.as_slice() else {
        return Err(scope(
            "objects",
            "expected exactly one direct vertex-RGB mesh",
        ));
    };
    if !scene.images.is_empty()
        || scene.stock_athletic_top.is_some()
        || object.base_color_texture.is_some()
        || object.normal_texture.is_some()
        || object.metallic_roughness_texture.is_some()
        || object.double_sided
    {
        return Err(scope(
            "objects[0]",
            "expected one untextured, one-sided vertex-RGB mesh with no attachments",
        ));
    }
    let Geometry::MeshCompactRgb { indices, .. } = &object.geometry else {
        return Err(scope(
            "objects[0].geometry",
            "expected one direct authored vertex-RGB mesh and no modifiers or UVs",
        ));
    };
    if indices.len() > 3 * MAX_PROFILE_TRIANGLES {
        return Err(error(
            "usda_vertex_color_limit",
            "objects[0].geometry",
            "at most 32768 triangles fit this readable vertex-RGB profile",
        ));
    }
    let m = object.material;
    if m.base_color.to_array().map(f32::to_bits) != [1.0_f32.to_bits(); 3]
        || m.roughness.to_bits() != 0.8_f32.to_bits()
        || m.metallic.to_bits() != 0.0_f32.to_bits()
    {
        return Err(scope("objects[0].material", "expected the reader's exact unbound white/.8/0 neutral material; no material factors can be discarded"));
    }
    Ok(())
}

fn readable_rows(world: &Generated) -> Result<usize> {
    validate_triangles(world).map_err(|why| error("invalid_usda_export", "--out", why))?;
    let [mesh] = world.meshes.as_slice() else {
        return Err(scope("objects", "expected one generated mesh"));
    };
    let Some(rgb) = &mesh.vertex_rgb else {
        return Err(scope("objects[0].geometry", "missing generated vertex RGB"));
    };
    if world.textured()
        || mesh.double_sided
        || !mesh.uv.is_empty()
        || rgb.len() != mesh.vertices.len()
        || rgb.len() > packed_rgb::MAX_ROWS
        || rgb.iter().any(|&v| !packed_rgb::valid(v))
    {
        return Err(scope(
            "objects[0].geometry",
            "expected valid authored RGB parallel to points, without UVs or other roles",
        ));
    }
    // The existing reader takes the origin-zero path for these coordinates
    // (marking negative-zero axes when required) and never rebases a point.
    if mesh
        .vertices
        .iter()
        .any(|v| v.position.abs().max_element() > 8192.0)
        || mesh.indices.as_chunks::<3>().0.iter().any(|tri| {
            let [a, b, c] = tri.map(|i| mesh.vertices[i as usize].position);
            let area = (b - a).cross(c - a);
            !area.is_finite() || area.length_squared() < 1e-24
        })
    {
        return Err(scope(
            "objects[0].geometry",
            "world points and triangles must fit the exact static USDA reader without rebasing",
        ));
    }
    Ok(rgb.len())
}

pub(crate) fn run_vertex_rgb_export(source: &Path, destination: &Path) -> Result<String> {
    run_with(source, destination, MAX_IMPORT_BYTES, || Ok(()))
}

fn run_with(
    source: &Path,
    destination: &Path,
    limit: usize,
    before_publish: impl FnOnce() -> io::Result<()>,
) -> Result<String> {
    match fs::symlink_metadata(destination) {
        Ok(_) => {
            return Err(materials::output_error(
                destination,
                io::Error::from(io::ErrorKind::AlreadyExists).into(),
            ))
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(error("output_io", destination.display(), e)),
    }
    let scene = Scene::parse(&read_json(source, MAX_SCENE_BYTES)?)?;
    source_scope(&scene)?;
    let start = Instant::now();
    let world = scene.generate()?;
    let generation_ms = ms(start.elapsed());
    let rows = readable_rows(&world)?;
    let mut written = 0;
    output::write_new_atomic(
        destination,
        |file| {
            let mut out = materials::Cap {
                out: file,
                remaining: limit,
                exceeded: false,
            };
            let result = write_stage(&world, None, &mut out);
            if out.exceeded {
                return Err(error(
                    "usda_output_limit",
                    "--out",
                    "static USDA output exceeds 16 MiB",
                )
                .into());
            }
            result?;
            written = limit - out.remaining;
            Ok(())
        },
        || Ok(before_publish()?),
    )
    .map_err(|why| materials::output_error(destination, why))?;
    Ok(json!({
        "ok":true, "command":"export", "format":"usda", "scope":"static_usda_vertex_rgb",
        "vertex_color_rows":rows, "geometry":geometry(&world),
        "generation_ms":generation_ms, "out":destination, "output_bytes":written
    })
    .to_string())
}

#[cfg(test)]
#[path = "usda_vertex_rgb_tests.rs"]
mod tests;
