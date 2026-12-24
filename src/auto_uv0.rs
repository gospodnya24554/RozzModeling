//! Map an editable untextured mesh to disjoint UV islands. Only UV seams receive
//! duplicate vertex rows; source face order, per-corner positions and shading stay intact.
use crate::{
    error,
    scene::{static_mesh, Geometry, Object, Placement},
    Result,
};
use serde_json::{json, Value};

pub(super) fn apply(o: &mut Object) -> Result<Value> {
    let places = Placement::from(&*o);
    if o.base_color_texture.is_some()
        || o.normal_texture.is_some()
        || o.metallic_roughness_texture.is_some()
    {
        return Err(error(
            "auto_uv_bound",
            "--object",
            "cannot replace UV layout on a textured object",
        ));
    }
    let (positions,indices,normals,uv)=match &mut o.geometry {
        Geometry::Mesh{positions,indices,normals,uv} |
        Geometry::MeshPacked{positions,indices,normals,uv} |
        Geometry::MeshCompact{positions,indices,normals,uv} |
        Geometry::MeshCompactUv{positions,indices,normals,uv} => (positions,indices,normals,uv),
        _=>return Err(error("unsupported_auto_uv","--object",
            "expected one editable indexed geometry with positions, normals and UV0 (no skin or vertex colors)")),
    };
    if !uv.is_empty() {
        return Err(error(
            "auto_uv_exists",
            "--object",
            "authored UV0 will not be overwritten",
        ));
    }
    let faces = indices.as_chunks::<3>().0;
    if faces.is_empty() || faces.len() > 16_384 || positions.len() > faces.len() * 3 {
        return Err(error(
            "auto_uv_budget",
            "--object",
            "atlas supports up to 16384 indexed triangles",
        ));
    }
    // Compute smooth source normals before splitting, in the same placed f32
    // coordinates the native mesh generator uses. Never recompute them on seams.
    let result_n: Vec<_> = if normals.is_empty() {
        static_mesh(&places, positions, indices, &[], &[], "geometry")?
            .vertices
            .iter()
            .map(|v| v.normal)
            .collect()
    } else {
        normals.clone()
    };
    let vertex_count = positions.len();
    let face_count = faces.len();
    let chart = rozz_modeling::atlas(positions, indices)
        .map_err(|why| error(why.code, why.path, why.message))?;
    let charts = chart.charts;
    *positions = chart
        .source
        .iter()
        .map(|&i| positions[i as usize])
        .collect();
    *normals = chart.source.iter().map(|&i| result_n[i as usize]).collect();
    *indices = chart.indices;
    *uv = chart.uv;
    Ok(
        json!({"scope":"connected-uv-atlas-v2","vertices":positions.len(),"source_vertices":vertex_count,
        "triangles":face_count,"charts":charts,"seam_duplicates":positions.len()-vertex_count}),
    )
}
