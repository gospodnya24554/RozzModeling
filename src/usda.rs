//! Static geometry writer for a self-contained OpenUSD text stage.
//!
//! Geometry-only is the default; an explicit static profile can carry
//! same-layer scalar UsdPreviewSurface factors. No composition or rig data.
use crate::scene::{Generated, MAX_MESHES, MAX_TRIANGLES, MAX_VERTICES};
use glam::Vec3;
use std::io::{self, BufWriter, Write};

#[path = "usda_materials.rs"]
mod materials;
pub(crate) use materials::{run_material_export, PRESERVE_MATERIALS};
#[path = "usda_vertex_rgb.rs"]
mod vertex_rgb;
pub(crate) use vertex_rgb::{run_vertex_rgb_export, PRESERVE_VERTEX_RGB};

fn invalid(reason: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, reason)
}

pub const NO_TEXTURE: &str =
    "geometry-only USDA cannot carry the base-color PNG; export static GLB to preserve it";
fn validate(scene: &Generated) -> io::Result<()> {
    if scene.has_double_sided() {
        return Err(invalid(crate::scene::DOUBLE_SIDED_BACKEND));
    }
    if scene.has_vertex_rgb() {
        return Err(invalid(crate::scene::packed_rgb::BACKEND));
    }
    if scene.textured() {
        return Err(invalid(NO_TEXTURE));
    }
    validate_triangles(scene)
}

fn validate_triangles(scene: &Generated) -> io::Result<()> {
    if scene.meshes.is_empty() || scene.meshes.len() > MAX_MESHES {
        return Err(invalid("USDA requires a bounded nonempty set of meshes"));
    }
    let (mut vertices_left, mut faces_left) = (MAX_VERTICES, MAX_TRIANGLES);
    for mesh in &scene.meshes {
        let vertices = mesh.vertices.len();
        if vertices == 0 || mesh.indices.is_empty() || !mesh.indices.len().is_multiple_of(3) {
            return Err(invalid("USDA requires indexed triangles"));
        }
        vertices_left = vertices_left
            .checked_sub(vertices)
            .ok_or_else(|| invalid("USDA vertex budget exceeded"))?;
        faces_left = faces_left
            .checked_sub(mesh.indices.len() / 3)
            .ok_or_else(|| invalid("USDA triangle budget exceeded"))?;
        if mesh
            .vertices
            .iter()
            .any(|v| !v.position.is_finite() || !v.normal.is_normalized())
        {
            return Err(invalid("USDA requires finite positions and unit normals"));
        }
        if !mesh.uv.is_empty()
            && (mesh.uv.len() != vertices || mesh.uv.iter().any(|pair| !pair.is_finite()))
        {
            return Err(invalid("USDA requires one finite UV pair per point"));
        }
        for triangle in mesh.indices.as_chunks::<3>().0 {
            if triangle.iter().any(|&i| i as usize >= vertices) {
                return Err(invalid("USDA triangle index outside vertex array"));
            }
            let [a, b, c] = triangle.map(|i| mesh.vertices[i as usize].position);
            let normal = (b - a).cross(c - a);
            if normal == Vec3::ZERO || !normal.is_finite() {
                return Err(invalid("USDA degenerate or invalid triangle"));
            }
        }
    }
    Ok(())
}

fn array<W: Write, I: IntoIterator>(
    out: &mut W,
    attribute: &str,
    values: I,
    mut write_item: impl FnMut(&mut W, I::Item) -> io::Result<()>,
) -> io::Result<()> {
    write!(out, "        {attribute} = [")?;
    for (i, value) in values.into_iter().enumerate() {
        if i != 0 {
            if i.is_multiple_of(8) {
                write!(out, ",\n            ")?;
            } else {
                out.write_all(b", ")?;
            }
        }
        write_item(out, value)?;
    }
    out.write_all(b"]")
}

fn vec3(out: &mut impl Write, value: Vec3) -> io::Result<()> {
    let [x, y, z] = value.to_array();
    write!(out, "({x}, {y}, {z})")
}

pub fn write_usda(scene: &Generated, out: impl Write) -> io::Result<()> {
    validate(scene)?;
    write_stage(scene, None, out)
}

fn write_stage(
    scene: &Generated,
    materials: Option<&materials::Table>,
    out: impl Write,
) -> io::Result<()> {
    let mut out = BufWriter::new(out);
    out.write_all(
        b"#usda 1.0\n(\n    defaultPrim = \"RozzModeling\"\n    upAxis = \"Y\"\n    metersPerUnit = 1\n)\n\ndef Xform \"RozzModeling\"\n{\n",
    )?;
    if let Some(materials) = materials {
        materials.write_looks(&mut out)?;
    }
    for (i, mesh) in scene.meshes.iter().enumerate() {
        if materials.is_some() {
            writeln!(
                out,
                "    def Mesh \"Mesh_{i}\" (prepend apiSchemas = [\"MaterialBindingAPI\"])\n    {{"
            )?;
        } else {
            writeln!(out, "    def Mesh \"Mesh_{i}\"\n    {{")?;
        }
        out.write_all(
            b"        uniform token subdivisionScheme = \"none\"\n        uniform token orientation = \"rightHanded\"\n",
        )?;
        array(
            &mut out,
            "point3f[] points",
            mesh.vertices.iter().map(|v| v.position),
            vec3,
        )?;
        out.write_all(b"\n")?;
        array(
            &mut out,
            "normal3f[] normals",
            mesh.vertices.iter().map(|v| v.normal),
            vec3,
        )?;
        out.write_all(b" (\n            interpolation = \"vertex\"\n        )\n")?;
        // Only the checked vertex-RGB route can reach this with a color
        // table. Scientific float literals preserve signed zero and tiny
        // values; an integer spelling of `-0` could be parsed as unsigned zero.
        if let Some(rgb) = &mesh.vertex_rgb {
            array(
                &mut out,
                "color3f[] primvars:displayColor",
                rgb.iter(),
                |out, value| {
                    let [r, g, b] = value.to_array();
                    write!(out, "({r:e}, {g:e}, {b:e})")
                },
            )?;
            out.write_all(b" (\n            interpolation = \"vertex\"\n        )\n")?;
        }
        // Our authored UVs use glTF's upper-left origin. OpenUSD st uses lower-left;
        // preserve U, convert V exactly once and do not clamp tiled coordinates.
        if !mesh.uv.is_empty() {
            array(&mut out, "texCoord2f[] primvars:st", &mesh.uv, |out, uv| {
                // Explicit floating literals also avoid the USD text parser's integer-range
                // diagnostic on genuine, extreme finite float32 values.
                write!(out, "({:e}, {:e})", uv.x, 1.0_f32 - uv.y)
            })?;
            out.write_all(b" (\n            interpolation = \"vertex\"\n        )\n")?;
        }
        array(
            &mut out,
            "int[] faceVertexCounts",
            std::iter::repeat_n(3, mesh.indices.len() / 3),
            |out, v| write!(out, "{v}"),
        )?;
        out.write_all(b"\n")?;
        array(
            &mut out,
            "int[] faceVertexIndices",
            &mesh.indices,
            |out, v| write!(out, "{v}"),
        )?;
        if let Some(materials) = materials {
            materials.write_binding(&mut out, i)?;
        }
        out.write_all(b"\n    }\n")?;
    }
    out.write_all(b"}\n")?;
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::Scene;
    use glam::Vec2;

    #[test]
    fn refuses_to_drop_attached_image_before_writing_any_bytes() {
        let mut scene = Scene::demo().generate().unwrap();
        scene.meshes.truncate(1);
        let n = scene.meshes[0].vertices.len();
        scene.meshes[0].uv = vec![Vec2::ZERO; n];
        scene.meshes[0].paint = Some(crate::texture::Paint {
            filter: crate::texture::BaseColorFilter::Nearest,
            image: crate::texture::make_test_image(1, 1, 3, &[128, 32, 255]),
            alpha_factor: 1.,
            alpha_cutoff: None,
        });
        let mut output = Vec::new();
        assert_eq!(
            write_usda(&scene, &mut output).unwrap_err().to_string(),
            NO_TEXTURE
        );
        assert!(output.is_empty());
    }

    #[test]
    fn malformed_uv_is_rejected_before_any_stage_bytes() {
        let mut scene = Scene::demo().generate().unwrap();
        scene.meshes.truncate(1);
        let n = scene.meshes[0].vertices.len();
        for uv in [vec![Vec2::ZERO; n - 1], vec![Vec2::new(0., f32::NAN); n]] {
            scene.meshes[0].uv = uv;
            let mut output = Vec::new();
            assert_eq!(
                write_usda(&scene, &mut output).unwrap_err().kind(),
                io::ErrorKind::InvalidInput
            );
            assert!(output.is_empty());
        }
    }
}
