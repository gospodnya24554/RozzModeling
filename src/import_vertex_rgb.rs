//! Opt-in strict identity-root static GLB profile. Reuse the checked GLB
//! container and accessor views, not the legacy attribute discard/remap path.
use super::{chunks, invalid, texture_error, Build, Document, ExtensionUses, Result, Span};
use crate::scene::{packed_rgb, Geometry, Material, MAX_VERTICES};
use crate::texture::{Binding, Image};
use glam::Vec3;
use std::mem;

#[path = "import_sided_paint.rs"]
mod sided_paint;

struct Piece<'a> {
    name: &'a str,
    material: Material,
    double_sided: bool,
    positions: Span<'a>,
    normals: Span<'a>,
    indices: Span<'a>,
    rgb: Option<Span<'a>>,
    uv: Option<Span<'a>>,
    base_paint: Option<Binding>,
}

// Short integer COLOR_0 uses the exact same externally checked BIN range as
// the legacy FLOAT reader, but is deliberately not a legal POSITION/NORMAL.
fn rgb_row(a: &Span<'_>, i: usize) -> Result<Vec3> {
    let at = i * a.stride;
    let opaque = || {
        super::error(
            "invalid_vertex_color",
            "COLOR_0",
            "normalized RGBA must have a maximum raw alpha component on every row",
        )
    };
    let v = match a.width {
        3 | 4 => {
            if a.width == 4 && a.bytes[at + 3] != u8::MAX {
                return Err(opaque());
            }
            Vec3::from_array([at, at + 1, at + 2].map(|off| f32::from(a.bytes[off]) / 255.))
        }
        6 | 8 => {
            let value = |off| u16::from_le_bytes([a.bytes[off], a.bytes[off + 1]]);
            if a.width == 8 && value(at + 6) != u16::MAX {
                return Err(opaque());
            }
            Vec3::from_array([at, at + 2, at + 4].map(|off| f32::from(value(off)) / 65535.))
        }
        12 => a.vec3(i),
        _ => unreachable!("checked COLOR_0 format"),
    };
    if !packed_rgb::valid(v) {
        return Err(super::error(
            "invalid_vertex_color",
            "COLOR_0",
            "each RGB component must be finite in [0,1]",
        ));
    }
    Ok(v)
}

// Two distinct vertex attribute accessors in the same view require an explicit
// byteStride. Reusing the same accessor does not imply a second layout.
fn shared_vertex_views(glb: &Document) -> Vec<bool> {
    let mut first = vec![None; glb.buffer_views.len()];
    let mut shared = vec![false; first.len()];
    for &id in glb
        .meshes
        .iter()
        .flat_map(|m| m.primitives.iter())
        .flat_map(|p| p.attributes.values())
    {
        if let Some(view) = glb
            .accessors
            .get(id)
            .and_then(|a| a.buffer_view)
            .filter(|&v| v < first.len())
        {
            shared[view] |= *first[view].get_or_insert(id) != id;
        }
    }
    shared
}

pub(super) fn read(
    bytes: &[u8],
    build: &mut Build,
    preserve_rgb: bool,
    preserve_double_sided: bool,
) -> Result<()> {
    let unsupported = |path: &str, message: &'static str| {
        let code = if preserve_double_sided {
            "unsupported_double_sided"
        } else {
            "unsupported_vertex_color"
        };
        super::error(code, path, message)
    };
    let (meta, bin) = chunks(bytes, build)?;
    let glb: Document = serde_json::from_slice(meta)
        .map_err(|_| invalid("JSON", "invalid static vertex RGB metadata"))?;
    let texture_tables =
        !glb.images.is_empty() || !glb.textures.is_empty() || !glb.samplers.is_empty();
    let textured_sides = preserve_double_sided && !preserve_rgb && texture_tables;
    if !build.warnings.is_empty()
        || !glb.extensions_used.is_empty()
        || !glb.extensions_required.is_empty()
        || (texture_tables && !textured_sides)
        || !glb.cameras.is_empty()
        || serde_json::from_slice::<ExtensionUses>(meta).map_or(true, |v| v.0 != 0)
    {
        return Err(unsupported(
            "asset",
            "vertex RGB does not admit extensions, images, maps or auxiliary scene roles",
        ));
    }
    let bin = glb.validate(bin, build, false, false)?;
    let painted = textured_sides
        .then(|| sided_paint::inspect(meta, bin, &glb))
        .transpose()?;
    let mut used_materials = painted.as_ref().map(|a| vec![false; a.materials.len()]);
    let [graph] = glb.scenes.as_slice() else {
        return Err(unsupported("scenes", "expected exactly one static scene"));
    };
    if glb.scene.unwrap_or(0) != 0
        || graph.nodes.is_empty()
        || graph.nodes.len() != glb.nodes.len()
        || graph.nodes.len() != glb.meshes.len()
        || graph.nodes.len() > build.object_limit
    {
        return Err(unsupported("nodes", "expected one identity root per mesh"));
    }
    let mut used_nodes = vec![false; glb.nodes.len()];
    let mut used_meshes = vec![false; glb.meshes.len()];
    let mut plans = Vec::with_capacity(graph.nodes.len());
    let mut rgb_rows = 0;
    let mut shared_views = None;
    let mut sided_materials = 0;
    let mut painted_pieces = 0;
    let (mut vertex_count, mut triangle_count) = (0, 0);
    for &slot in &graph.nodes {
        let n = glb
            .nodes
            .get(slot)
            .ok_or_else(|| invalid("nodes", "invalid root node index"))?;
        if mem::replace(&mut used_nodes[slot], true)
            || n.skin.is_some()
            || n.weights.is_some()
            || !n.children.is_empty()
            || n.matrix.is_some()
            || n.translation.is_some()
            || n.rotation.is_some()
            || n.scale.is_some()
        {
            return Err(unsupported(
                "nodes",
                "expected distinct identity mesh roots without authored transforms",
            ));
        }
        let id = n
            .mesh
            .ok_or_else(|| unsupported("nodes", "every root must own a mesh"))?;
        let m = glb
            .meshes
            .get(id)
            .ok_or_else(|| invalid("meshes", "mesh index out of range"))?;
        let [p] = m.primitives.as_slice() else {
            return Err(unsupported(
                "meshes",
                "expected one indexed triangle primitive per mesh",
            ));
        };
        if mem::replace(&mut used_meshes[id], true)
            || m.weights.is_some()
            || p.targets.is_some()
            || p.mode.unwrap_or(4) != 4
        {
            return Err(unsupported(
                "meshes",
                "expected distinct static triangle meshes without morphs",
            ));
        }
        if p.attributes.keys().any(|a| match a.as_str() {
            "POSITION" | "NORMAL" | "COLOR_0" => false,
            "TEXCOORD_0" => !textured_sides,
            _ => true,
        }) {
            return Err(unsupported(
                "attributes",
                if textured_sides {
                    "expected only POSITION, authored NORMAL and base-color TEXCOORD_0"
                } else {
                    "expected only POSITION, authored NORMAL and optional COLOR_0"
                },
            ));
        }
        let position_id = p
            .attributes
            .get("POSITION")
            .copied()
            .ok_or_else(|| invalid("POSITION", "missing POSITION accessor"))?;
        let normal_id = p
            .attributes
            .get("NORMAL")
            .copied()
            .ok_or_else(|| unsupported("NORMAL", "authored FLOAT VEC3 NORMAL is required"))?;
        let index_id = p
            .indices
            .ok_or_else(|| unsupported("indices", "indexed triangles are required"))?;
        let positions = glb.span(bin, position_id, "VEC3")?;
        let normals = glb.span(bin, normal_id, "VEC3")?;
        let indices = glb.span(bin, index_id, "SCALAR")?;
        if positions.count < 3
            || positions.count > MAX_VERTICES
            || normals.count != positions.count
            || indices.count < 3
            || !indices.count.is_multiple_of(3)
        {
            return Err(invalid(
                "geometry",
                "invalid triangle, position or authored normal cardinality",
            ));
        }
        let rgb = p
            .attributes
            .get("COLOR_0")
            .copied()
            .map(|id| {
                if !preserve_rgb {
                    return Err(super::error(
                        "unsupported_vertex_color",
                        "COLOR_0",
                        "also pass --preserve-vertex-colors to keep authored RGB",
                    ));
                }
                let a = glb
                    .accessors
                    .get(id)
                    .ok_or_else(|| invalid("COLOR_0", "color accessor out of range"))?;
                let format = (a.shape.as_str(), a.component_type, a.normalized);
                let rgb = if format == ("VEC3", 5126, false) {
                    glb.span(bin, id, "VEC3")?
                } else {
                    let width = match format {
                        ("VEC3", 5121, true) => 3,
                        ("VEC4", 5121, true) => 4,
                        ("VEC3", 5123, true) => 6,
                        ("VEC4", 5123, true) => 8,
                        _ => {
                            return Err(unsupported(
                                "COLOR_0",
                                "expected FLOAT VEC3 or normalized unsigned byte/short VEC3/VEC4 linear color",
                            ))
                        }
                    };
                    let (slot, view) = a
                        .buffer_view
                        .and_then(|slot| glb.buffer_views.get(slot).map(|v| (slot, v)))
                        .ok_or_else(|| invalid("COLOR_0", "color requires an embedded buffer view"))?;
                    if view.byte_stride.is_none()
                        && shared_views.get_or_insert_with(|| shared_vertex_views(&glb))[slot]
                    {
                        return Err(invalid("COLOR_0", "a shared vertex buffer view needs byteStride"));
                    }
                    Span::checked(bin, a, view, width, true, "COLOR_0")?
                };
                if rgb.count != positions.count {
                    return Err(super::error(
                        "invalid_vertex_color",
                        "COLOR_0",
                        "expected one RGB row per position",
                    ));
                }
                rgb_rows += rgb.count;
                if rgb_rows > packed_rgb::MAX_ROWS {
                    return Err(super::error(
                        "vertex_color_budget",
                        "COLOR_0",
                        "scene exceeds 32768 authored RGB rows",
                    ));
                }
                Ok(rgb)
            })
            .transpose()?;
        vertex_count += positions.count;
        triangle_count += indices.count / 3;
        build.room(vertex_count, triangle_count, "primitives")?;
        let (material, double_sided, base_paint) = if let Some(id) = p.material {
            let m = glb
                .materials
                .get(id)
                .ok_or_else(|| invalid("material", "material index out of range"))?;
            if let Some(a) = &painted {
                let v = a.materials[id];
                used_materials.as_mut().expect("paint material table")[id] = true;
                (v.material, v.double_sided, v.base_paint)
            } else {
                let f = &m.pbr_metallic_roughness;
                if (m.double_sided && !preserve_double_sided)
                    || m.alpha_mode.as_deref().is_some_and(|a| a != "OPAQUE")
                    || m.alpha_cutoff.is_some()
                    || m.normal_texture.is_some()
                    || m.occlusion_texture.is_some()
                    || m.emissive_texture.is_some()
                    || m.emissive_factor.is_some_and(|a| a != [0.; 3])
                    || f.base_color_texture.is_some()
                    || f.metallic_roughness_texture.is_some()
                    || f.base_color_factor[3] != 1.
                    || f.roughness_factor < 0.04
                {
                    return Err(unsupported(
                        "material",
                        if preserve_double_sided {
                            "expected OPAQUE scalar RGB/roughness/metallic without maps"
                        } else {
                            "expected default-sided OPAQUE scalar RGB/roughness/metallic"
                        },
                    ));
                }
                (
                    m.material_with_sides(build, preserve_double_sided)?,
                    m.double_sided,
                    None,
                )
            }
        } else {
            (
                Material {
                    base_color: Vec3::ONE,
                    roughness: 1.,
                    metallic: 1.,
                },
                false,
                None,
            )
        };
        let uv = match (p.attributes.get("TEXCOORD_0"), base_paint) {
            (Some(&id), Some(_)) => {
                let a = glb.span(bin, id, "VEC2")?;
                if a.width != 8 || a.count != positions.count {
                    return Err(unsupported(
                        "TEXCOORD_0",
                        "expected one FLOAT VEC2 UV0 per vertex",
                    ));
                }
                painted_pieces += 1;
                Some(a)
            }
            (None, None) => None,
            _ => {
                return Err(unsupported(
                    "TEXCOORD_0",
                    "base PNG and authored UV0 are required together",
                ))
            }
        };
        sided_materials += usize::from(double_sided);
        plans.push(Piece {
            name: n.name.as_deref().or(m.name.as_deref()).unwrap_or("mesh"),
            material,
            double_sided,
            positions,
            normals,
            indices,
            rgb,
            uv,
            base_paint,
        });
    }
    if preserve_rgb && rgb_rows == 0 {
        return Err(super::error(
            "unsupported_vertex_color",
            "COLOR_0",
            "no admitted authored vertex RGB",
        ));
    }
    if preserve_double_sided && sided_materials == 0 {
        return Err(unsupported(
            "material.doubleSided",
            "no admitted material explicitly enables double-sided shading",
        ));
    }

    let image = if let Some(a) = painted {
        if painted_pieces == 0 || used_materials.is_some_and(|used| used.into_iter().any(|u| !u)) {
            return Err(unsupported(
                "material",
                "every material and the embedded base PNG must be used",
            ));
        }
        let masked = a
            .materials
            .iter()
            .any(|m| m.base_paint.is_some_and(|p| p.alpha_cutoff.is_some()));
        let image = Image::new(a.png.into()).map_err(texture_error)?;
        image.validate_role(masked).map_err(texture_error)?;
        let slot = build.images.len();
        build.images.push(image);
        Some(slot)
    } else {
        None
    };

    // All piece counts were charged before allocating any native geometry/color.
    for p in plans {
        let pv: Vec<_> = (0..p.positions.count)
            .map(|i| p.positions.vec3(i))
            .collect();
        if p.uv.is_some()
            && pv
                .iter()
                .any(|v| v.to_array().map(f32::to_bits).contains(&0x8000_0000))
        {
            return Err(unsupported(
                "POSITION",
                "native placement cannot retain signed-zero POSITION",
            ));
        }
        let nv = (0..p.normals.count).map(|i| p.normals.vec3(i)).collect();
        let uv = if let Some(a) = p.uv {
            (0..a.count)
                .map(|i| {
                    let v = a.uv(i);
                    if !v.is_finite() {
                        return Err(invalid("TEXCOORD_0", "expected finite UV0"));
                    }
                    Ok(v)
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let max = match p.indices.width {
            1 => u32::from(u8::MAX),
            2 => u32::from(u16::MAX),
            _ => u32::MAX,
        };
        let idx = (0..p.indices.count)
            .map(|i| {
                let v = p.indices.index(i);
                if v == max || v as usize >= p.positions.count {
                    return Err(invalid("indices", "index is reserved or outside POSITION"));
                }
                Ok(v)
            })
            .collect::<Result<Vec<_>>>()?;
        let rgb = p
            .rgb
            .map(|a| {
                (0..a.count)
                    .map(|i| rgb_row(&a, i))
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?;
        // Keep exact vertex/index order and existing native static topology,
        // placement and authored-normal validation. Unreferenced or
        // degenerate geometry fails there instead of silently reindexing.
        build.mesh(p.name, Vec3::ZERO, p.material, pv, idx, (nv, uv))?;
        let object = build.objects.last_mut().expect("piece inserted");
        object.double_sided = p.double_sided;
        if let Some(mut paint) = p.base_paint {
            paint.image = image.expect("validated base PNG");
            object.base_color_texture = Some(paint);
        }
        if let Some(rgb) = rgb {
            let leaf = &mut object.geometry;
            let Geometry::Mesh {
                positions,
                indices,
                normals,
                ..
            } = leaf
            else {
                unreachable!("direct build piece");
            };
            *leaf = Geometry::MeshCompactRgb {
                positions: mem::take(positions),
                indices: mem::take(indices),
                normals: mem::take(normals),
                rgb: std::sync::Arc::new(rgb),
            };
        }
    }
    Ok(())
}
