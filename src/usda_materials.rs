//! Closed, new-file-only scalar material export, not the legacy USDA writer.
use super::{validate, write_stage};
use crate::{
    error, geometry,
    import::MAX_IMPORT_BYTES,
    ms, output, read_json,
    scene::{Generated, Geometry, Material, Scene, SceneError, MAX_SCENE_BYTES},
    Result,
};
use serde_json::json;
use std::{
    fs,
    io::{self, Write},
    path::Path,
    time::Instant,
};

pub(crate) const PRESERVE_MATERIALS: &str = "--preserve-usda-materials";
const MAX_MATERIALS: usize = 64;

fn profile(path: &str, message: &'static str) -> SceneError {
    error("unsupported_usda_materials", path, message)
}

fn source_scope(scene: &Scene) -> Result<()> {
    if scene.stock_athletic_top.is_some() {
        return Err(profile(
            "stock_athletic_top",
            "this USDA profile does not include stock attachments",
        ));
    }
    if !scene.images.is_empty() {
        return Err(error(
            "unsupported_texture_backend",
            "--out",
            "this USDA profile does not carry images or texture bindings",
        ));
    }
    for (i, object) in scene.objects.iter().enumerate() {
        if object.double_sided {
            return Err(error(
                "unsupported_double_sided_backend",
                "--out",
                crate::scene::DOUBLE_SIDED_BACKEND,
            ));
        }
        if object.base_color_texture.is_some()
            || object.normal_texture.is_some()
            || object.metallic_roughness_texture.is_some()
        {
            return Err(error(
                "unsupported_texture_backend",
                "--out",
                "this USDA profile does not carry images or texture bindings",
            ));
        }
        if matches!(&object.geometry, Geometry::MeshCompactRgb { .. }) {
            return Err(error(
                "unsupported_vertex_color_backend",
                "--out",
                crate::scene::packed_rgb::BACKEND,
            ));
        }
        if !matches!(
            &object.geometry,
            Geometry::Mesh { positions, normals, .. }
                | Geometry::MeshPacked { positions, normals, .. }
                | Geometry::MeshCompact { positions, normals, .. }
                | Geometry::MeshCompactUv { positions, normals, .. }
                    if !normals.is_empty() && normals.len() == positions.len()
        ) {
            return Err(profile(
                &format!("objects[{i}].geometry"),
                "expected a direct indexed static mesh with authored normals",
            ));
        }
    }
    Ok(())
}

pub(super) struct Table {
    values: Vec<Material>,
    bindings: Vec<usize>,
}

fn key(m: Material) -> [u32; 5] {
    let [r, g, b] = m.base_color.to_array();
    [r, g, b, m.roughness, m.metallic].map(f32::to_bits)
}

impl Table {
    fn prepare(world: &Generated) -> Result<Self> {
        validate(world).map_err(|why| error("invalid_usda_export", "--out", why))?;
        let mut table = Self {
            values: Vec::new(),
            bindings: Vec::with_capacity(world.meshes.len()),
        };
        for (i, mesh) in world.meshes.iter().enumerate() {
            let m = mesh.material;
            if !m
                .base_color
                .to_array()
                .into_iter()
                .chain([m.metallic])
                .all(|v| (0.0..=1.0).contains(&v))
                || !(0.04..=1.0).contains(&m.roughness)
            {
                return Err(profile(
                    &format!("objects[{i}].material"),
                    "expected linear RGB and metallic in [0,1] and roughness in [0.04,1]",
                ));
            }
            // The canonical native importer will replay these exact rows
            // only in its triangle profile. Extend neither it nor the
            // geometry-only export's older validation.
            if mesh.vertices.iter().any(|v| {
                v.position
                    .to_array()
                    .map(f32::to_bits)
                    .contains(&(-0.0_f32).to_bits())
            }) || mesh.indices.as_chunks::<3>().0.iter().any(|f| {
                let [a, b, c] = f.map(|n| mesh.vertices[n as usize].position);
                (b - a).cross(c - a).length_squared() < 1e-24
            }) {
                return Err(profile(
                    &format!("objects[{i}].geometry"),
                    "world positions and triangles must fit the exact static USDA profile",
                ));
            }
            let wanted = key(m);
            if let Some(slot) = table.values.iter().position(|&old| key(old) == wanted) {
                table.bindings.push(slot);
            } else {
                if table.values.len() >= MAX_MATERIALS {
                    return Err(error(
                        "usda_material_limit",
                        "materials",
                        "at most 64 distinct material factor sets are supported",
                    ));
                }
                table.bindings.push(table.values.len());
                table.values.push(m);
            }
        }
        Ok(table)
    }

    pub(super) fn write_looks(&self, out: &mut impl Write) -> io::Result<()> {
        out.write_all(b"    def Scope \"Looks\"\n    {\n")?;
        for (i, m) in self.values.iter().enumerate() {
            let [r, g, b] = m.base_color.to_array();
            writeln!(
                out,
                "        def Material \"Material_{i}\"\n\
                 \x20       {{\n\
                 \x20           token outputs:surface.connect = </RozzModeling/Looks/Material_{i}/Preview.outputs:surface>\n\
                 \x20           def Shader \"Preview\"\n\
                 \x20           {{\n\
                 \x20               uniform token info:id = \"UsdPreviewSurface\"\n\
                 \x20               color3f inputs:diffuseColor = ({r:e}, {g:e}, {b:e})\n\
                 \x20               float inputs:metallic = {:e}\n\
                 \x20               float inputs:roughness = {:e}\n\
                 \x20               token outputs:surface\n\
                 \x20           }}\n\
                 \x20       }}",
                m.metallic, m.roughness,
            )?;
        }
        out.write_all(b"    }\n")
    }

    pub(super) fn write_binding(&self, out: &mut impl Write, mesh: usize) -> io::Result<()> {
        write!(
            out,
            "\n        rel material:binding = </RozzModeling/Looks/Material_{}>",
            self.bindings[mesh],
        )
    }
}

pub(super) struct Cap<W> {
    pub(super) out: W,
    pub(super) remaining: usize,
    pub(super) exceeded: bool,
}

impl<W: Write> Write for Cap<W> {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if data.len() > self.remaining {
            self.exceeded = true;
            return Err(io::Error::other("USDA encoded output byte limit"));
        }
        let count = self.out.write(data)?;
        self.remaining -= count;
        Ok(count)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.out.flush()
    }
}

pub(super) fn output_error(path: &Path, cause: Box<dyn std::error::Error>) -> SceneError {
    match cause.downcast::<SceneError>() {
        Ok(problem) => *problem,
        Err(why)
            if why
                .downcast_ref::<io::Error>()
                .is_some_and(|e| e.kind() == io::ErrorKind::AlreadyExists) =>
        {
            error(
                "output_conflict",
                path.display(),
                "expected a new, unoccupied .usda output",
            )
        }
        Err(why) => error("output_io", path.display(), why),
    }
}

pub(crate) fn run_material_export(source: &Path, destination: &Path) -> Result<String> {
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
            return Err(output_error(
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
    let materials = Table::prepare(&world)?;
    let mut written = 0;
    output::write_new_atomic(
        destination,
        |file| {
            let mut out = Cap {
                out: file,
                remaining: limit,
                exceeded: false,
            };
            let result = write_stage(&world, Some(&materials), &mut out);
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
    .map_err(|why| output_error(destination, why))?;
    Ok(json!({
        "ok":true, "command":"export", "format":"usda", "scope":"static_usda_preview_materials",
        "materials":materials.values.len(), "geometry":geometry(&world),
        "generation_ms":generation_ms, "out":destination, "output_bytes":written
    })
    .to_string())
}

#[cfg(test)]
#[path = "usda_materials_tests.rs"]
mod tests;
