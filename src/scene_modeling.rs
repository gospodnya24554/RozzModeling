//! Scene ownership and attribute-preservation contract for the portable geometry kernels.
use super::{error, Checked, Geometry, Object, SceneError};
use glam::Vec3;
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum Stroke {
    Smooth { strength: f32 },
    Inflate { amount: f32 },
    Grab { offset: Vec3 },
}
type MeshRows<'a> = (&'a mut Vec<Vec3>, &'a mut Vec<u32>);
fn rows(o: &mut Object) -> Checked<MeshRows<'_>> {
    if o.base_color_texture.is_some()
        || o.normal_texture.is_some()
        || o.metallic_roughness_texture.is_some()
    {
        return Err(error(
            "modeling_attributes",
            "geometry",
            "texture bindings cannot be discarded",
        ));
    }
    let (p, i, n, u) = match &mut o.geometry {
        Geometry::Mesh {
            positions,
            indices,
            normals,
            uv,
        }
        | Geometry::MeshPacked {
            positions,
            indices,
            normals,
            uv,
        }
        | Geometry::MeshCompact {
            positions,
            indices,
            normals,
            uv,
        }
        | Geometry::MeshCompactUv {
            positions,
            indices,
            normals,
            uv,
        } => (positions, indices, normals, uv),
        Geometry::MeshCompactRgb { .. } => {
            return Err(error(
                "modeling_attributes",
                "geometry",
                "authored vertex colors cannot be discarded",
            ))
        }
        _ => {
            return Err(error(
                "modeling_scope",
                "geometry",
                "expected direct indexed static mesh, not a primitive, stack or skinned mesh",
            ))
        }
    };
    if !n.is_empty() || !u.is_empty() {
        return Err(error("modeling_attributes","geometry","use a plain mesh without authored normals, UVs or colors; no attributes were discarded"));
    }
    Ok((p, i))
}
fn kernel(why: rozz_modeling::Error) -> SceneError {
    error(why.code, why.path, why.message)
}
pub(super) fn stroke(o: &mut Object, c: Vec3, r: f32, s: Stroke) -> Checked<()> {
    let (p, i) = rows(o)?;
    let b = match s {
        Stroke::Smooth { strength } => rozz_modeling::Brush::Smooth { strength },
        Stroke::Inflate { amount } => rozz_modeling::Brush::Inflate { amount },
        Stroke::Grab { offset } => rozz_modeling::Brush::Grab { offset },
    };
    *p = rozz_modeling::sculpt(p, i, c, r, b).map_err(kernel)?;
    Ok(())
}
pub(super) fn simplify(o: &mut Object, target: u32) -> Checked<()> {
    let (p, i) = rows(o)?;
    let reduced = rozz_modeling::simplify(p, i, target as usize).map_err(kernel)?;
    *p = reduced.positions;
    *i = reduced.indices;
    Ok(())
}
