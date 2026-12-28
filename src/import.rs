//! Import bounded, self-contained static triangle geometry into editable scene
//! descriptors. Parsers receive only bytes and do not resolve external resources.
use crate::scene::{
    packed_uv_encoded_len, Geometry, Material, Object, Scene, SceneError, MAX_OBJECTS,
    MAX_TRIANGLES, MAX_VERTICES,
};
use glam::{Vec2, Vec3};
use serde::Serialize;
use std::{borrow::Cow, collections::HashSet, fmt, io};

#[path = "import_glb.rs"]
mod binary;
#[path = "import_ply.rs"]
mod polygon;
#[path = "import_stl.rs"]
mod stereolithography;
#[path = "import_usda.rs"]
mod usd_ascii;
#[path = "import_obj.rs"]
mod wavefront;

pub const MAX_IMPORT_BYTES: usize = 64 * 1024 * 1024;
pub(crate) const PRESERVE_LINEAR_BASE_COLOR: &str = "--preserve-linear-base-color";
pub(crate) const PRESERVE_VERTEX_COLORS: &str = "--preserve-vertex-colors";
pub(crate) const PRESERVE_DOUBLE_SIDED: &str = "--preserve-double-sided";
pub(crate) const BAKE_BASE_COLOR_UV_TRANSFORM: &str = "--bake-base-color-uv-transform";

#[derive(Clone, Copy, Debug)]
pub enum ImportKind {
    Glb,
    GlbBakeBaseColorUvTransform,
    GlbLinearBaseColor,
    GlbVertexRgb,
    GlbDoubleSided { vertex_rgb: bool },
    Gltf,
    GltfLinearBaseColor,
    Obj,
    Stl,
    Ply,
    PlyVertexRgb,
    Usda,
}

#[derive(Debug, Serialize)]
pub struct ImportReport {
    pub objects: usize,
    pub vertices: usize,
    pub triangles: usize,
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub warnings: Vec<String>,
}

#[derive(Debug, Serialize)]
pub struct ImportError {
    pub code: &'static str,
    pub path: String,
    pub message: String,
}

impl fmt::Display for ImportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} at {}: {}", self.code, self.path, self.message)
    }
}

impl std::error::Error for ImportError {}

type Result<T> = std::result::Result<T, ImportError>;

fn error(code: &'static str, path: impl Into<String>, message: impl Into<String>) -> ImportError {
    ImportError {
        code,
        path: path.into(),
        message: message.into(),
    }
}

fn too_large(path: impl Into<String>) -> ImportError {
    error(
        "import_limit",
        path,
        "import exceeds editable scene object, vertex or triangle limits",
    )
}

struct Build {
    images: Vec<crate::texture::Image>,
    objects: Vec<Object>,
    vertices: usize,
    triangles: usize,
    tangent_vertices: usize,
    object_limit: usize,
    warnings: Vec<String>,
    min: Vec3,
    max: Vec3,
}

impl Build {
    fn room(&self, vertices: usize, triangles: usize, path: &str) -> Result<()> {
        if self.objects.len() >= self.object_limit
            || vertices > MAX_VERTICES - self.vertices
            || triangles > MAX_TRIANGLES - self.triangles
        {
            return Err(too_large(path));
        }
        Ok(())
    }

    fn warning(&mut self, text: &'static str) {
        if !self.warnings.iter().any(|w| w == text) {
            self.warnings.push(text.into());
        }
    }

    fn mesh(
        &mut self,
        name: &str,
        origin: Vec3,
        material: Material,
        positions: Vec<Vec3>,
        indices: Vec<u32>,
        (normals, uv): (Vec<Vec3>, Vec<Vec2>),
    ) -> Result<()> {
        self.room(positions.len(), indices.len() / 3, "objects")?;
        self.vertices += positions.len();
        self.triangles += indices.len() / 3;
        for &p in &positions {
            let world = origin + p;
            self.min = self.min.min(world);
            self.max = self.max.max(world);
        }
        self.objects.push(Object {
            double_sided: false,
            normal_texture: None,
            metallic_roughness_texture: None,
            base_color_texture: None,
            id: identifier(name),
            position: origin,
            material,
            geometry: Geometry::Mesh {
                positions,
                indices,
                normals,
                uv,
            },
        });
        Ok(())
    }
}

fn identifier(name: &str) -> String {
    let mut id = String::from("import-");
    for ch in name.trim().chars() {
        // Leave room for a collision suffix and stay below the UTF-8 byte cap.
        if id.len() + ch.len_utf8() > 55 {
            break;
        }
        id.push(if ch.is_alphanumeric() || matches!(ch, '.' | '-' | '_') {
            ch
        } else {
            '_'
        });
    }
    if id == "import-" {
        id.push_str("mesh");
    }
    id
}

// Only the appended suffix and image table can change. Keeping the caller's
// original payloads in place avoids copying every native mesh before validation.
struct StagedAppend<'a> {
    scene: &'a mut Scene,
    first_import: usize,
    old_images: Option<Vec<crate::texture::Image>>,
}

impl<'a> StagedAppend<'a> {
    fn new(
        scene: &'a mut Scene,
        images: Vec<crate::texture::Image>,
        mut objects: Vec<Object>,
    ) -> Self {
        let first_import = scene.objects.len();
        let old_images = Some(std::mem::replace(&mut scene.images, images));
        let staged = Self {
            scene,
            first_import,
            old_images,
        };
        staged.scene.objects.append(&mut objects);
        staged
    }

    fn check(&mut self) -> Result<()> {
        let validation = self.scene.validate_persistable();
        fit_imported_project(self.scene, self.first_import, validation)
    }

    fn commit(mut self) {
        self.old_images = None;
    }
}

impl Drop for StagedAppend<'_> {
    fn drop(&mut self) {
        if let Some(images) = self.old_images.take() {
            self.scene.objects.truncate(self.first_import);
            self.scene.images = images;
        }
    }
}

/// Atomically append imported geometry without changing the supplied camera or light.
pub fn into_scene(bytes: &[u8], kind: ImportKind, scene: &mut Scene) -> Result<ImportReport> {
    into_scene_impl(Cow::Borrowed(bytes), kind, scene)
}

/// The file entry owns the textual envelope. Its decoder can release that
/// allocation as soon as the sanitized metadata and BIN belong to it.
pub(crate) fn into_scene_owned_gltf(
    bytes: Vec<u8>,
    kind: ImportKind,
    scene: &mut Scene,
) -> Result<ImportReport> {
    debug_assert!(matches!(
        kind,
        ImportKind::Gltf | ImportKind::GltfLinearBaseColor
    ));
    into_scene_impl(Cow::Owned(bytes), kind, scene)
}

fn into_scene_impl(
    bytes: Cow<'_, [u8]>,
    kind: ImportKind,
    scene: &mut Scene,
) -> Result<ImportReport> {
    if matches!(
        kind,
        ImportKind::GlbLinearBaseColor | ImportKind::GltfLinearBaseColor
    ) && (!scene.objects.is_empty() || !scene.images.is_empty())
    {
        return Err(error(
            "unsupported_texture",
            "scene",
            "LINEAR base-color import requires a fresh native project",
        ));
    }
    if matches!(kind, ImportKind::GlbVertexRgb)
        && (!scene.objects.is_empty() || !scene.images.is_empty())
    {
        return Err(error(
            "unsupported_vertex_color",
            "scene",
            "vertex RGB import requires a fresh native project",
        ));
    }
    if matches!(kind, ImportKind::PlyVertexRgb)
        && (!scene.objects.is_empty() || !scene.images.is_empty())
    {
        return Err(error(
            "unsupported_ply_vertex_colors",
            "scene",
            "PLY sRGB8 import requires a fresh native project",
        ));
    }
    if matches!(kind, ImportKind::GlbDoubleSided { .. })
        && (!scene.objects.is_empty() || !scene.images.is_empty())
    {
        return Err(error(
            "unsupported_double_sided",
            "scene",
            "double-sided import requires a fresh native project",
        ));
    }
    scene
        .require_no_stock_top()
        .map_err(|e| error(e.code, e.path, e.message))?;
    if bytes.len() > MAX_IMPORT_BYTES {
        return Err(error(
            "import_limit",
            "input",
            "import input exceeds 16 MiB",
        ));
    }
    // Refuse an invalid existing scene before parsing the asset. The caller
    // may also supply an empty scene as a destination for a new file.
    if !scene.objects.is_empty() {
        scene
            .validate_persistable()
            .map_err(|e| error(e.code, e.path, e.message))?;
    }
    let mut build = Build {
        images: scene.images.clone(),
        objects: Vec::new(),
        vertices: 0,
        triangles: 0,
        tangent_vertices: scene
            .objects
            .iter()
            .filter_map(|o| o.normal_texture.as_ref())
            .map(|t| t.tangents.len())
            .sum(),
        object_limit: MAX_OBJECTS.saturating_sub(scene.objects.len()),
        warnings: Vec::new(),
        min: Vec3::splat(f32::INFINITY),
        max: Vec3::splat(f32::NEG_INFINITY),
    };
    match kind {
        ImportKind::Glb => binary::read(&bytes, &mut build)?,
        ImportKind::GlbLinearBaseColor => binary::read_linear_base_color(&bytes, &mut build)?,
        ImportKind::GlbVertexRgb => binary::read_vertex_rgb(&bytes, &mut build)?,
        ImportKind::GlbDoubleSided { vertex_rgb } => {
            binary::read_double_sided(&bytes, &mut build, vertex_rgb)?;
        }
        ImportKind::GlbBakeBaseColorUvTransform => {
            binary::read_base_color_uv_transform(&bytes, &mut build)?;
        }
        ImportKind::Gltf => binary::read_gltf(bytes, &mut build, false)?,
        ImportKind::GltfLinearBaseColor => binary::read_gltf(bytes, &mut build, true)?,
        ImportKind::Obj => wavefront::read(&bytes, &mut build)?,
        ImportKind::Stl => stereolithography::read(&bytes, &mut build)?,
        ImportKind::Ply => polygon::read(&bytes, &mut build)?,
        ImportKind::PlyVertexRgb => polygon::read_vertex_rgb(&bytes, &mut build)?,
        ImportKind::Usda => usd_ascii::read(&bytes, &mut build)?,
    }
    if build.objects.is_empty() {
        return Err(error(
            "empty_import",
            "objects",
            "no drawable triangles found",
        ));
    }
    let report = ImportReport {
        objects: build.objects.len(),
        vertices: build.vertices,
        triangles: build.triangles,
        min: build.min.to_array(),
        max: build.max.to_array(),
        warnings: build.warnings,
    };
    {
        let mut used: HashSet<String> = scene.objects.iter().map(|o| o.id.clone()).collect();
        for object in &mut build.objects {
            if !used.insert(object.id.clone()) {
                let base = object.id.clone();
                for suffix in 2..=MAX_OBJECTS + 1 {
                    object.id = format!("{base}-{suffix}");
                    if used.insert(object.id.clone()) {
                        break;
                    }
                }
            }
        }
    }
    let mut staged = StagedAppend::new(scene, build.images, build.objects);
    staged.check()?;
    staged.commit();
    Ok(report)
}

/// Fresh CLI import changes only the camera after the imported scene was
/// validated. Check its exact final JSON before the destination is opened.
pub(crate) fn fit_framed_project(scene: &mut Scene) -> Result<()> {
    let size = scene.check_save_size();
    fit_imported_project(scene, 0, size)
}

fn compact_uv_is_smaller(uv: &[Vec2]) -> bool {
    let Some(chars) = packed_uv_encoded_len(uv.len()) else {
        return false;
    };
    // The positions, indices and normals use the same encoding. Count only
    // the old numeric array, up to the exact new field plus kind/key delta.
    const EXTRA: usize =
        "mesh_compact_uv".len() - "mesh_compact".len() + ("uv_f32le".len() - "uv".len()) + 2; // JSON string quotes
    struct Probe {
        remaining: usize,
        exceeded: bool,
    }
    impl io::Write for Probe {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if let Some(remaining) = self.remaining.checked_sub(bytes.len()) {
                self.remaining = remaining;
                Ok(bytes.len())
            } else {
                self.exceeded = true;
                Err(io::Error::other("UV array is larger than packed UV"))
            }
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let mut probe = Probe {
        remaining: chars + EXTRA,
        exceeded: false,
    };
    serde_json::to_writer(&mut probe, uv).is_err() && probe.exceeded
}

fn fit_imported_project(
    scene: &mut Scene,
    first_import: usize,
    validation: std::result::Result<(), SceneError>,
) -> Result<()> {
    let Err(e) = validation else {
        return Ok(());
    };
    if e.code != "budget_exceeded" || e.path != "$" {
        return Err(error(e.code, e.path, e.message));
    }
    // Keep the existing packed position/normal representation (and old
    // index arrays) whenever it already suffices.
    let mut legacy_packed = false;
    for object in &mut scene.objects[first_import..] {
        if let Geometry::Mesh {
            positions,
            indices,
            normals,
            uv,
        } = &mut object.geometry
        {
            if !normals.is_empty() {
                object.geometry = Geometry::MeshPacked {
                    positions: std::mem::take(positions),
                    indices: std::mem::take(indices),
                    normals: std::mem::take(normals),
                    uv: std::mem::take(uv),
                };
                legacy_packed = true;
            }
        }
    }
    if legacy_packed && scene.check_save_size().is_ok() {
        return Ok(());
    }
    // Only the lossless wire representation changes; do not rewrite any
    // objects that were already present when this import began.
    let mut compacted = false;
    for object in &mut scene.objects[first_import..] {
        match &mut object.geometry {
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
            } => {
                object.geometry = Geometry::MeshCompact {
                    positions: std::mem::take(positions),
                    indices: std::mem::take(indices),
                    normals: std::mem::take(normals),
                    uv: std::mem::take(uv),
                };
                compacted = true;
            }
            _ => {}
        }
    }
    let failure = if compacted {
        let Err(failure) = scene.check_save_size() else {
            return Ok(());
        };
        failure
    } else {
        e
    };
    // The final framing check can arrive with compact indices already
    // selected. Only move newly imported, strictly smaller UV encodings.
    let mut packed_uv = false;
    for object in &mut scene.objects[first_import..] {
        if let Geometry::MeshCompact {
            positions,
            indices,
            normals,
            uv,
        } = &mut object.geometry
        {
            if compact_uv_is_smaller(uv) {
                object.geometry = Geometry::MeshCompactUv {
                    positions: std::mem::take(positions),
                    indices: std::mem::take(indices),
                    normals: std::mem::take(normals),
                    uv: std::mem::take(uv),
                };
                packed_uv = true;
            }
        }
    }
    if !packed_uv {
        return Err(error(failure.code, failure.path, failure.message));
    }
    scene
        .check_save_size()
        .map_err(|e| error(e.code, e.path, e.message))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{glb, render::Renderer, scene::Geometry};
    use glam::Vec3;
    use serde_json::{json, Value};

    fn empty() -> Scene {
        let mut scene = Scene::demo();
        scene.objects.clear();
        scene
    }

    fn glb_fixture(doc: &Value, bin: &[u8]) -> Vec<u8> {
        let mut json = serde_json::to_vec(doc).unwrap();
        json.resize(json.len().next_multiple_of(4), b' ');
        let bin_len = bin.len().next_multiple_of(4);
        let size = 28 + json.len() + bin_len;
        let mut out = Vec::new();
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(size as u32).to_le_bytes());
        out.extend_from_slice(&(json.len() as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(&json);
        out.extend_from_slice(&(bin_len as u32).to_le_bytes());
        out.extend_from_slice(b"BIN\0");
        out.extend_from_slice(bin);
        out.resize(size, 0);
        out
    }

    fn glb_triangle() -> (Value, Vec<u8>) {
        let mut bin: Vec<u8> = [0f32, 0., 0., 1., 0., 0., 0., 1., 0.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        bin.extend_from_slice(&[0, 1, 2]);
        let doc = json!({
            "asset":{"version":"2.0"},
            "buffers":[{"byteLength":39}],
            "bufferViews":[{"buffer":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":3}],
            "accessors":[
              {"bufferView":0,"type":"VEC3","componentType":5126,"count":3,"min":[0,0,0],"max":[1,1,0]},
              {"bufferView":1,"type":"SCALAR","componentType":5121,"count":3}
            ],
            "scenes":[{"nodes":[0]}],
            "nodes":[{"translation":[2,3,4],"children":[1,2]}, {"mesh":0,"scale":[-2,1,1]}, {"mesh":0,"translation":[0,0,1]}],
            "meshes":[{"name":"Plate","primitives":[{"attributes":{"POSITION":0},"indices":1,"material":0}]}],
            "materials":[{"pbrMetallicRoughness":{"baseColorFactor":[0.25,0.5,0.75,1],"roughnessFactor":0.625,"metallicFactor":0.125}}]
        });
        (doc, bin)
    }

    #[test]
    fn authored_glb_normals_survive_scaled_reflection_and_scene_save() {
        let (mut doc, mut bin) = glb_triangle();
        bin.resize(40, 0);
        for _ in 0..3 {
            bin.extend([0.6_f32, 0., 0.8].into_iter().flat_map(f32::to_le_bytes));
        }
        doc["buffers"][0]["byteLength"] = json!(76);
        doc["bufferViews"]
            .as_array_mut()
            .unwrap()
            .push(json!({"buffer":0,"byteOffset":40,"byteLength":36}));
        doc["accessors"]
            .as_array_mut()
            .unwrap()
            .push(json!({"bufferView":2,"type":"VEC3","componentType":5126,"count":3}));
        doc["meshes"][0]["primitives"][0]["attributes"]["NORMAL"] = json!(2);
        let mut scene = empty();
        let report = into_scene(&glb_fixture(&doc, &bin), ImportKind::Glb, &mut scene).unwrap();
        assert!(report
            .warnings
            .iter()
            .all(|w| !w.contains("normals were recomputed")));
        let bytes = serde_json::to_string(&scene).unwrap();
        let reopened = Scene::parse(&bytes).unwrap();
        let world = reopened.generate().unwrap();
        for (mesh, reference) in world.meshes.iter().zip([
            Vec3::new(-0.3, 0., 0.8).normalize(),
            Vec3::new(0.6, 0., 0.8),
        ]) {
            assert!(mesh
                .vertices
                .iter()
                .all(|v| v.normal.distance(reference) < 1e-6));
        }
        assert_eq!(&world.meshes[0].indices, &[0, 2, 1]);
    }

    #[test]
    fn glb_instances_keep_two_transforms_winding_and_material() {
        let (doc, bin) = glb_triangle();
        let mut scene = empty();
        let report = into_scene(&glb_fixture(&doc, &bin), ImportKind::Glb, &mut scene).unwrap();
        assert_eq!(
            (report.objects, report.vertices, report.triangles),
            (2, 6, 2)
        );
        assert_eq!(report.min, [0., 3., 4.]);
        assert_eq!(report.max, [3., 4., 5.]);
        assert_ne!(scene.objects[0].id, scene.objects[1].id);
        let world = scene.generate().unwrap();
        let mesh = &world.meshes[0];
        assert_eq!(mesh.vertices[0].position, Vec3::new(2., 3., 4.));
        assert!(mesh
            .vertices
            .iter()
            .any(|v| v.position == Vec3::new(0., 3., 4.)));
        assert!(mesh.vertices.iter().all(|v| v.normal == Vec3::Z));
        assert_eq!(mesh.material.base_color, Vec3::new(0.25, 0.5, 0.75));
        assert_eq!(mesh.material.roughness, 0.625);
        assert_eq!(mesh.material.metallic, 0.125);
        assert_eq!(world.meshes[1].vertices[0].position, Vec3::new(2., 3., 5.));
    }

    #[test]
    fn glb_column_major_node_matrix_and_strip_produce_consistent_winding() {
        let mut bin: Vec<_> = [0f32, 0., 0., 1., 0., 0., 0., 1., 0., 1., 1., 0.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        bin.extend(0u16.to_le_bytes());
        bin.extend(1u16.to_le_bytes());
        bin.extend(2u16.to_le_bytes());
        bin.extend(3u16.to_le_bytes());
        let doc = json!({
            "asset":{"version":"2.0"},
            "buffers":[{"byteLength":56}],
            "bufferViews":[
                {"buffer":0,"byteLength":48,"byteStride":12,"target":34962},
                {"buffer":0,"byteOffset":48,"byteLength":8,"target":34963}
            ],
            "accessors":[
                {"bufferView":0,"componentType":5126,"type":"VEC3","count":4,"min":[0,0,0],"max":[1,1,0]},
                {"bufferView":1,"componentType":5123,"type":"SCALAR","count":4}
            ],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0},"mode":5,"indices":1}]}],
            "nodes":[{"mesh":0,"matrix":[0,1,0,0, -1,0,0,0, 0,0,1,0, 4,5,6,1]}],
            "scenes":[{"nodes":[0]}]
        });
        let mut scene = empty();
        let report = into_scene(&glb_fixture(&doc, &bin), ImportKind::Glb, &mut scene).unwrap();
        assert_eq!((report.vertices, report.triangles), (6, 2));
        assert_eq!(report.min, [3., 5., 6.]);
        assert_eq!(report.max, [4., 6., 6.]);
        let generated = scene.generate().unwrap();
        for v in &generated.meshes[0].vertices {
            assert_eq!(v.normal, Vec3::Z);
        }
    }

    #[test]
    fn glb_invalid_chunks_sparse_offsets_external_and_graph_fail_atomically() {
        let (doc, bin) = glb_triangle();
        let mut live = Scene::demo();
        let before = live.clone();
        let edits: &[fn(&mut Value)] = &[
            |d| d["buffers"][0]["uri"] = json!("file:///etc/passwd"),
            |d| d["buffers"][0]["byteLength"] = json!(u32::MAX),
            |d| d["accessors"][0]["byteOffset"] = json!(u64::MAX),
            |d| d["accessors"][0]["sparse"] = json!({"count":1}),
            |d| d["accessors"][0]["count"] = json!(u32::MAX),
            |d| d["bufferViews"][0]["byteStride"] = json!(3),
            |d| d["bufferViews"][1]["byteOffset"] = json!(37),
            |d| d["accessors"][1]["componentType"] = json!(5126),
            |d| d["nodes"][1]["children"] = json!([0]),
            |d| d["nodes"][2]["children"] = json!([1]),
            |d| d["materials"][0]["alphaMode"] = json!("BLEND"),
            |d| d["meshes"][0]["primitives"][0]["mode"] = json!(1),
            |d| d["extensionsRequired"] = json!(["KHR_draco_mesh_compression"]),
        ];
        for edit in edits {
            let mut broken = doc.clone();
            edit(&mut broken);
            let result = into_scene(&glb_fixture(&broken, &bin), ImportKind::Glb, &mut live);
            assert!(result.is_err(), "{broken}");
            assert_eq!(live, before);
        }
        let mut broken = glb_fixture(&doc, &bin);
        broken[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(
            into_scene(&broken, ImportKind::Glb, &mut live)
                .unwrap_err()
                .code,
            "invalid_glb"
        );
        assert_eq!(live, before);
    }

    #[test]
    fn glb_reserved_indices_nonfinite_positions_and_prefixes_do_not_publish() {
        let (doc, mut bin) = glb_triangle();
        let mut scene = empty();
        let old = scene.clone();
        let complete = glb_fixture(&doc, &bin);
        for prefix in 0..complete.len() {
            assert!(into_scene(&complete[..prefix], ImportKind::Glb, &mut scene).is_err());
        }
        bin[36] = u8::MAX;
        assert!(into_scene(&glb_fixture(&doc, &bin), ImportKind::Glb, &mut scene).is_err());
        bin[36] = 0;
        bin[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(into_scene(&glb_fixture(&doc, &bin), ImportKind::Glb, &mut scene).is_err());
        assert_eq!(scene, old);
    }

    #[test]
    fn obj_supports_independent_relative_indices_and_concave_faces() {
        let source = b"o Notch\nv 0 0 0\nv 3 0 0\nv 3 3 0\nv 2 1 0\nv 0 3 0\nvt .5 .25\nvn .6 0 .8\nmtllib not-opened.mtl\nusemtl Bronze\nf -5/1/1 -4/-1/-1 -3/1/1 -2/1/1 -1/1/1\n";
        let mut scene = empty();
        let report = into_scene(source, ImportKind::Obj, &mut scene).unwrap();
        assert_eq!(
            (report.objects, report.vertices, report.triangles),
            (1, 5, 3)
        );
        assert!(report
            .warnings
            .iter()
            .any(|warning| warning.contains("MTL")));
        assert_eq!(report.warnings.len(), 1);
        let generated = scene.generate().unwrap();
        let mesh = &generated.meshes[0];
        assert_eq!(mesh.uv, vec![glam::Vec2::new(0.5, 0.75); 5]);
        assert!(mesh
            .vertices
            .iter()
            .all(|v| v.normal == Vec3::new(0.6, 0.0, 0.8)));
        let area: f32 = mesh
            .indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| mesh.vertices[i as usize].position);
                let z = (b - a).cross(c - a).z;
                assert!(z > 0.);
                z * 0.5
            })
            .sum();
        assert_eq!(area, 6.0);
    }

    #[test]
    fn obj_group_edges_and_flat_smoothing_retain_indexed_geometry() {
        let mut scene = empty();
        let source = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\ns off\nf 1 2 3\nf 1 3 4\ng smooth\ns 1\nf 1 2 3\nf 1 3 4\n";
        into_scene(source, ImportKind::Obj, &mut scene).unwrap();
        let Geometry::Mesh {
            positions: flat, ..
        } = &scene.objects[0].geometry
        else {
            panic!()
        };
        let Geometry::Mesh {
            positions: smooth, ..
        } = &scene.objects[1].geometry
        else {
            panic!()
        };
        assert_eq!((flat.len(), smooth.len()), (6, 4));
    }

    #[test]
    fn obj_rejects_bad_indices_nonplanar_crossed_polygons_and_non_geometry() {
        let head = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\n";
        for tail in [
            "f 0 1 2",
            "f -6 -2 -1",
            "f 1/4 2/4 3/4",
            "f 1// 2// 3//",
            "f 1 2 3 5",
            "f 1 3 2 4",
            "f 1 2 1",
            "call external.obj",
            "curv 0 1 2",
        ] {
            let mut scene = Scene::demo();
            let before = scene.clone();
            let error = into_scene(
                format!("{head}{tail}").as_bytes(),
                ImportKind::Obj,
                &mut scene,
            )
            .unwrap_err();
            assert!(error.path.contains('6'), "{tail}: {error}");
            assert_eq!(scene, before);
        }
    }

    #[test]
    fn import_merge_keeps_camera_light_and_unique_names_until_budget_is_full() {
        let obj = b"o Plate\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3";
        let mut scene = empty();
        let (camera, light) = (scene.camera, scene.light);
        into_scene(obj, ImportKind::Obj, &mut scene).unwrap();
        into_scene(obj, ImportKind::Obj, &mut scene).unwrap();
        assert_eq!(scene.objects[0].id, "import-Plate");
        assert_eq!(scene.objects[1].id, "import-Plate-2");
        assert_eq!((scene.camera, scene.light), (camera, light));
        let base = scene.objects[0].clone();
        while scene.objects.len() < MAX_OBJECTS {
            let mut object = base.clone();
            object.id = format!("dummy-{}", scene.objects.len());
            scene.objects.push(object);
        }
        let old = scene.clone();
        assert_eq!(
            into_scene(obj, ImportKind::Obj, &mut scene)
                .unwrap_err()
                .code,
            "import_limit"
        );
        assert_eq!(scene, old);
    }

    #[test]
    fn demo_glb_becomes_a_saved_editable_scene_that_renders() {
        let demo = Scene::demo().generate().unwrap();
        let mut asset = Vec::new();
        glb::write_glb(&demo, &mut asset).unwrap();
        let mut scene = empty();
        let report = into_scene(&asset, ImportKind::Glb, &mut scene).unwrap();
        assert_eq!(report.objects, demo.meshes.len());
        assert_eq!(
            report.triangles,
            demo.meshes
                .iter()
                .map(|m| m.indices.len() / 3)
                .sum::<usize>()
        );
        assert!(report
            .warnings
            .iter()
            .all(|warning| !warning.contains("normals were recomputed")));
        assert!(scene.objects.iter().any(|object| matches!(
            object.geometry,
            Geometry::Mesh { .. } | Geometry::MeshPacked { .. } | Geometry::MeshCompact { .. }
        )));
        let characters = serde_json::to_string(&scene).unwrap();
        let mut bad: Value = serde_json::from_str(&characters).unwrap();
        let mesh = bad["objects"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|o| {
                matches!(
                    o["geometry"]["kind"].as_str(),
                    Some("mesh" | "mesh_packed" | "mesh_compact")
                )
            })
            .unwrap();
        mesh["geometry"]["normals"] = json!("!!!!!!!!!!!!!!!!");
        assert!(Scene::parse(&bad.to_string()).is_err());
        let mut scene = Scene::parse(&characters).unwrap();
        let first = &scene.objects[0].id;
        scene.apply_json(&json!({"version":1,"commands":[{"op":"modify_object","id":first,"position":[0,0.1,0]}]}).to_string()).unwrap();
        let world = scene.generate().unwrap();
        let mut renderer = Renderer::new();
        let image = renderer.render(&world, &world.camera, 96, 64).unwrap();
        assert!(image.iter().any(|color| *color != image[0]));
    }
}

#[cfg(test)]
#[path = "import_memory_tests.rs"]
mod memory_tests;
