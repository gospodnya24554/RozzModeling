//! Editable scene descriptions and their CPU tessellator.
//!
//! Right-handed coordinates in metres, Y up, outward winding counter-clockwise.
//! Descriptors retain their generator parameters. Agent commands have no paths,
//! executable callbacks, or access to the host. Validate before tessellation.

#[path = "scene_point_bend.rs"]
mod point_bend;
pub(crate) use point_bend::PointBend;

#[path = "scene_joint_pose.rs"]
mod joint_pose;
pub(crate) use joint_pose::SavedJointPose;
#[path = "scene_custom_joint.rs"]
mod custom_joint;
pub(crate) use custom_joint::{CustomJoint, CustomJointAxis, STOCK_NOSE_SHAPE};

#[path = "scene_loop_subdivision.rs"]
mod loop_subdivision;
#[path = "scene_modeling.rs"]
mod modeling;
#[path = "scene_modifiers.rs"]
mod modifiers;
#[path = "scene_radial.rs"]
mod radial;
pub use modifiers::Modifier;
#[path = "scene_csg.rs"]
mod csg;
pub use csg::{CsgStep, Solid};
#[path = "scene_sdf.rs"]
mod sdf;
pub use sdf::SdfSpec;
#[path = "scene_terrain.rs"]
mod terrain;
pub use terrain::{Terrain, TerrainCache};
#[path = "scene_island_clip.rs"]
mod island_clip;
#[path = "scene_island_erosion.rs"]
mod island_erosion;
pub use island_erosion::ThermalErosion;
#[path = "scene_island_world.rs"]
mod island_world;
pub(crate) use island_world::spatial_samples;
pub use island_world::{Biome, HydraulicErosion};
#[path = "scene_shore_foam.rs"]
mod shore_foam;
pub(crate) use shore_foam::ShoreFoam;
#[cfg(any(
    all(
        target_os = "linux",
        target_arch = "x86_64",
        target_pointer_width = "64"
    ),
    all(target_os = "windows", target_arch = "x86_64")
))]
#[path = "scene_base_color_texture.rs"]
mod base_color_texture;
#[path = "scene_draft_profile.rs"]
mod draft_profile;
#[path = "scene_compact_indices.rs"]
mod packed_indices;
#[path = "scene_compact_rgb.rs"]
pub(crate) mod packed_rgb;
#[path = "scene_compact_uv.rs"]
mod packed_uv;
#[path = "scene_pick_profile.rs"]
mod pick_profile;
pub(crate) use pick_profile::PickProfile;
#[path = "scene_stock_top.rs"]
mod stock_top;
#[path = "scene_trace_media.rs"]
mod trace_media;
pub(crate) use draft_profile::{DRAFT_BATCH_BYTES, DRAFT_COMMANDS};
pub(crate) use packed_uv::encoded_len as packed_uv_encoded_len;
pub(crate) use stock_top::StockTopAttachment;
#[cfg(feature = "desktop")]
pub(crate) use stock_top::StockTopReloadBudget;
#[cfg(any(
    feature = "desktop",
    test,
    all(
        target_os = "linux",
        target_arch = "x86_64",
        target_pointer_width = "64"
    ),
    all(target_os = "windows", target_arch = "x86_64")
))]
pub(crate) use stock_top::StockTopTexture;
pub(crate) use trace_media::TraceMedia;

use crate::character::FacialForm;
use glam::{Vec2, Vec3};
use serde::{de::DeserializeOwned, Deserialize, Deserializer, Serialize};
use std::{collections::HashSet, fmt, io, mem::size_of};

pub const MAX_SCENE_BYTES: usize = 48 * 1024 * 1024;
pub const MAX_POINT_LIGHTS: usize = 16;
pub const MAX_COMMAND_BYTES: usize = 256 * 1024;
pub const MAX_OBJECTS: usize = 256;
pub const MAX_VERTICES: usize = 262_144;
pub const MAX_TRIANGLES: usize = 524_288;
pub const MAX_MESHES: usize = MAX_OBJECTS * 7;
pub(crate) const DOUBLE_SIDED_BACKEND: &str =
    "authored double-sided shading requires the CPU rasterizer or a preserving GLB/glTF export";

const MAX_COMMANDS: usize = 64;
const VERSION: u32 = 1;

#[derive(Debug, Serialize)]
pub struct SceneError {
    pub code: &'static str,
    pub path: String,
    pub message: String,
}

impl fmt::Display for SceneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} at {}: {}", self.code, self.path, self.message)
    }
}

impl std::error::Error for SceneError {}

type Checked<T> = Result<T, SceneError>;

fn error(code: &'static str, path: &str, message: impl Into<String>) -> SceneError {
    SceneError {
        code,
        path: path.to_owned(),
        message: message.into(),
    }
}

// Serde's derived structs can also accept positional arrays. Restrict the
// JSON boundary to named keys, as specified by the public JSON schemas.
#[derive(Deserialize)]
#[serde(bound(deserialize = "T: Deserialize<'de>"))]
struct Named<T>(#[serde(deserialize_with = "named")] T);

fn named<'de, D: Deserializer<'de>, T: Deserialize<'de>>(d: D) -> Result<T, D::Error> {
    use serde::de::{value::MapAccessDeserializer, MapAccess, Visitor};
    struct Map<T>(std::marker::PhantomData<T>);
    impl<'de, T: Deserialize<'de>> Visitor<'de> for Map<T> {
        type Value = T;
        fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
            f.write_str("a JSON object")
        }
        fn visit_map<A: MapAccess<'de>>(self, a: A) -> Result<T, A::Error> {
            T::deserialize(MapAccessDeserializer::new(a))
        }
    }
    d.deserialize_map(Map(std::marker::PhantomData))
}

fn named_list<'de, D: Deserializer<'de>, T: Deserialize<'de>>(d: D) -> Result<Vec<T>, D::Error> {
    Vec::<Named<T>>::deserialize(d).map(|v| v.into_iter().map(|n| n.0).collect())
}

fn patch<'de, D: Deserializer<'de>, T: Deserialize<'de>>(d: D) -> Result<Option<T>, D::Error> {
    named(d).map(Some)
}

fn decode<T: DeserializeOwned>(source: &str, limit: usize) -> Checked<T> {
    if source.len() > limit {
        return Err(error(
            "budget_exceeded",
            "$",
            format!("JSON exceeds {limit} bytes"),
        ));
    }
    serde_json::from_str::<Named<T>>(source)
        .map(|item| item.0)
        .map_err(|e| {
            let detail: String = e.to_string().chars().take(240).collect();
            error("invalid_json", "$", detail)
        })
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Material {
    /// Linear RGB reflectance, not sRGB bytes.
    pub base_color: Vec3,
    pub roughness: f32,
    pub metallic: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Camera {
    pub eye: Vec3,
    pub target: Vec3,
    pub fov_y_deg: f32,
}

fn is_zero_f32(v: &f32) -> bool {
    *v == 0.0
}

fn default_one_f32() -> f32 {
    1.0
}

fn default_ior() -> f32 {
    1.50
}

fn default_dispersion() -> f32 {
    0.025
}

fn default_glass_rough() -> f32 {
    0.045
}

fn default_tint() -> Vec3 {
    Vec3::ONE
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GlassBinding {
    /// Existing object id in `scene.objects` rendered in the depth-sorted BLEND glass pass.
    pub object: String,
    #[serde(default = "default_ior")]
    pub ior: f32,
    #[serde(default = "default_one_f32")]
    pub transmission: f32,
    #[serde(default = "default_one_f32")]
    pub alpha: f32,
    #[serde(default = "default_tint")]
    pub tint: Vec3,
    #[serde(default = "default_dispersion")]
    pub dispersion: f32,
    #[serde(default = "default_glass_rough")]
    pub roughness: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct InstanceTransform {
    pub position: Vec3,
    #[serde(default)]
    pub yaw_deg: f32,
    #[serde(default = "default_one_f32")]
    pub scale: f32,
    #[serde(default = "default_tint")]
    pub tint: Vec3,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct InstancedGroup {
    pub id: String,
    /// Existing object id in `scene.objects` whose mesh (and optional base-color texture) is GPU-instanced.
    pub source_object: String,
    pub transforms: Vec<InstanceTransform>,
}

pub const MAX_GLASS_OBJECTS: usize = 64;
pub const MAX_INSTANCED_GROUPS: usize = 32;
pub const MAX_INSTANCES_PER_GROUP: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PointLight {
    pub position: Vec3,
    /// Linear RGB color.
    pub color: Vec3,
    pub intensity: f32,
    /// Smooth cutoff range in meters (UE4 inverse-square window attenuation).
    pub radius: f32,
    /// Optional HDR emissive core radius (meters). Surfaces inside this sphere
    /// radiate warm/colored HDR glow directly into separable Gaussian bloom.
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub emissive_radius: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Light {
    /// Direction from a surface towards the sun. Normalized on generation.
    pub direction: Vec3,
    pub color: Vec3,
    pub intensity: f32,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
#[allow(clippy::large_enum_variant)]
pub enum Geometry {
    Terrain(Terrain),
    Creature(crate::creature::Params),
    Csg {
        base: Solid,
        operations: Vec<CsgStep>,
        resolution: u32,
    },
    Human {
        height: f32,
        build: f32,
        shoulder_width: f32,
        age: f32,
        #[serde(
            default,
            skip_serializing_if = "FacialForm::is_neutral",
            deserialize_with = "named"
        )]
        facial_form: FacialForm,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "patch"
        )]
        point_bend: Option<PointBend>,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "patch"
        )]
        joint_pose: Option<Box<SavedJointPose>>,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "patch"
        )]
        custom_joint: Option<Box<CustomJoint>>,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "patch"
        )]
        motion: Option<Box<rozz_motion::Layer>>,
    },
    Modified {
        source: Box<Geometry>,
        modifiers: Vec<Modifier>,
    },
    Cylinder {
        radius: f32,
        height: f32,
        segments: u32,
    },
    Cone {
        radius: f32,
        height: f32,
        segments: u32,
    },
    Capsule {
        radius: f32,
        height: f32,
        segments: u32,
    },
    Torus {
        major_radius: f32,
        minor_radius: f32,
        segments: u32,
        tube_segments: u32,
    },
    Lathe {
        profile: Vec<[f32; 2]>,
        segments: u32,
    },
    Box {
        size: Vec3,
    },
    Sphere {
        radius: f32,
        segments: u32,
    },
    Mesh {
        positions: Vec<Vec3>,
        indices: Vec<u32>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        normals: Vec<Vec3>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        uv: Vec<Vec2>,
    },
    MeshPacked {
        #[serde(with = "packed_vec3")]
        positions: Vec<Vec3>,
        indices: Vec<u32>,
        #[serde(with = "packed_vec3")]
        normals: Vec<Vec3>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        uv: Vec<Vec2>,
    },
    MeshCompact {
        #[serde(with = "packed_vec3")]
        positions: Vec<Vec3>,
        #[serde(with = "packed_indices")]
        indices: Vec<u32>,
        #[serde(default, skip_serializing_if = "Vec::is_empty", with = "packed_vec3")]
        normals: Vec<Vec3>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        uv: Vec<Vec2>,
    },
    MeshCompactUv {
        #[serde(with = "packed_vec3")]
        positions: Vec<Vec3>,
        #[serde(with = "packed_indices")]
        indices: Vec<u32>,
        #[serde(default, skip_serializing_if = "Vec::is_empty", with = "packed_vec3")]
        normals: Vec<Vec3>,
        #[serde(rename = "uv_f32le", with = "packed_uv")]
        uv: Vec<Vec2>,
    },
    MeshCompactRgb {
        #[serde(with = "packed_vec3")]
        positions: Vec<Vec3>,
        #[serde(with = "packed_indices")]
        indices: Vec<u32>,
        #[serde(with = "packed_vec3")]
        normals: Vec<Vec3>,
        #[serde(rename = "rgb_f32le", with = "packed_rgb")]
        rgb: std::sync::Arc<Vec<Vec3>>,
    },
    Island {
        seed: u32,
        size: f32,
        height: f32,
        resolution: u32,
        #[serde(default)]
        palms: u32,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "patch"
        )]
        thermal_erosion: Option<ThermalErosion>,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "patch"
        )]
        hydraulic_erosion: Option<HydraulicErosion>,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "patch"
        )]
        biome: Option<Biome>,
    },
    Water {
        size: f32,
        resolution: u32,
        amplitude: f32,
    },
    Sdf(SdfSpec),
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Object {
    /// Legacy materials remain unchanged. True adds back-face normal reversal.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(crate) double_sided: bool,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "patch"
    )]
    pub base_color_texture: Option<crate::texture::Binding>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "patch"
    )]
    pub normal_texture: Option<Box<crate::texture::NormalBinding>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "patch"
    )]
    pub metallic_roughness_texture: Option<crate::texture::MetallicRoughnessBinding>,
    pub id: String,
    pub position: Vec3,
    #[serde(deserialize_with = "named")]
    pub geometry: Geometry,
    #[serde(deserialize_with = "named")]
    pub material: Material,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Placement {
    pub(crate) position: Vec3,
    pub(crate) material: Material,
}

impl From<&Object> for Placement {
    fn from(o: &Object) -> Self {
        Self {
            position: o.position,
            material: o.material,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Scene {
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "crate::texture::image_table"
    )]
    pub images: Vec<crate::texture::Image>,
    pub version: u32,
    #[serde(deserialize_with = "named")]
    pub camera: Camera,
    #[serde(deserialize_with = "named")]
    pub light: Light,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub point_lights: Vec<PointLight>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub glass: Vec<GlassBinding>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub instances: Vec<InstancedGroup>,
    #[serde(deserialize_with = "named_list")]
    pub objects: Vec<Object>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "patch"
    )]
    pub(crate) stock_athletic_top: Option<StockTopAttachment>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "patch"
    )]
    pub(crate) trace_media: Option<TraceMedia>,
}

#[cfg(any(
    all(
        target_os = "linux",
        target_arch = "x86_64",
        target_pointer_width = "64"
    ),
    all(target_os = "windows", target_arch = "x86_64")
))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BaseColorDisposition {
    Unchanged,
    Reused,
    Replaced,
    Appended,
}

#[cfg(any(
    all(
        target_os = "linux",
        target_arch = "x86_64",
        target_pointer_width = "64"
    ),
    all(target_os = "windows", target_arch = "x86_64")
))]
#[derive(Debug)]
pub(crate) struct BaseColorBindReport {
    pub(crate) image: usize,
    pub(crate) disposition: BaseColorDisposition,
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) embedded_bytes: usize,
    pub(crate) compact_save_bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vertex {
    pub position: Vec3,
    pub normal: Vec3,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Mesh {
    pub(crate) double_sided: bool,
    pub(crate) vertex_rgb: Option<std::sync::Arc<Vec<Vec3>>>,
    pub paint: Option<crate::texture::Paint>,
    pub normal_paint: Option<Box<crate::texture::NormalPaint>>,
    pub metallic_roughness: Option<crate::texture::Image>,
    pub uv: Vec<Vec2>,
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub material: Material,
}

impl Mesh {
    // Shared generated-role guard for the CPU raster and static GLB writer.
    // Generic checks still enforce complete finite UVs, normal and image bounds.
    pub(crate) fn sided_static_roles(&self) -> bool {
        self.normal_paint.is_none()
            && self.metallic_roughness.is_none()
            && self.material.roughness >= 0.04
            && match &self.paint {
                None => self.uv.is_empty(),
                Some(_) => !self.uv.is_empty() && self.vertex_rgb.is_none(),
            }
    }
}

#[derive(Debug, Clone)]
pub struct Generated {
    pub meshes: Vec<Mesh>,
    pub camera: Camera,
    pub light: Light,
}

#[cfg(feature = "desktop")]
pub(crate) type ObjectMeshSpans = Vec<(usize, std::ops::Range<usize>)>;

#[cfg(feature = "desktop")]
#[derive(Default)]
pub(crate) struct PreviewMeshSpans {
    pub(crate) humans: ObjectMeshSpans,
    pub(crate) creatures: ObjectMeshSpans,
    pub(crate) static_bends: ObjectMeshSpans,
    pub(crate) base_color: ObjectMeshSpans,
    pub(crate) static_materials: Vec<(usize, usize)>,
    pub(crate) proposal_primitives: Vec<(usize, usize)>,
}

enum MeshCapture<'a> {
    #[cfg(feature = "desktop")]
    Editor(&'a mut PreviewMeshSpans),
    PickOwners(&'a mut Vec<usize>),
    TraceOwners(&'a mut Vec<usize>),
}

#[cfg(feature = "desktop")]
mod native_preview_scene {
    use super::{Checked, Generated, MeshCapture, PreviewMeshSpans, Scene, TerrainCache};

    /// Own the exact scene that completed native parsing and full validation.
    /// No construction from a mutable Scene or mutable access to this one.
    pub(crate) struct NativePreviewScene(Scene);

    impl NativePreviewScene {
        pub(crate) fn parse(json: &str) -> Checked<Self> {
            Scene::parse(json).map(Self)
        }

        pub(crate) fn scene(&self) -> &Scene {
            &self.0
        }

        pub(crate) fn into_scene(self) -> Scene {
            self.0
        }

        pub(crate) fn generate_preview_meshes(
            &self,
            ids: &[&str],
        ) -> Checked<(Generated, PreviewMeshSpans)> {
            let mut spans = PreviewMeshSpans::default();
            let capture = Some(MeshCapture::Editor(&mut spans));
            // Scope depends on the preview's exclusions and is not certified
            // by parsing. Skip only the duplicate descriptor scan.
            self.0.check_generation_scope(ids, capture.as_ref())?;
            let (world, _) =
                self.0
                    .tessellate_validated(ids, &mut TerrainCache::default(), None, capture)?;
            Ok((world, spans))
        }
    }
}

#[cfg(feature = "desktop")]
pub(crate) use native_preview_scene::NativePreviewScene;

impl Generated {
    pub(crate) fn has_vertex_rgb(&self) -> bool {
        self.meshes.iter().any(|m| m.vertex_rgb.is_some())
    }
    pub(crate) fn has_double_sided(&self) -> bool {
        self.meshes.iter().any(|m| m.double_sided)
    }
    pub fn textured(&self) -> bool {
        self.meshes.iter().any(|m| {
            m.paint.is_some() || m.normal_paint.is_some() || m.metallic_roughness.is_some()
        })
    }
    pub(crate) fn has_metallic_roughness(&self) -> bool {
        self.meshes.iter().any(|m| m.metallic_roughness.is_some())
    }
    pub(crate) fn has_normal_maps(&self) -> bool {
        self.meshes.iter().any(|m| m.normal_paint.is_some())
    }
    /// Retained buffer bytes (not RSS). An image shared by objects is counted once.
    fn texture_buffer_bytes(&self) -> usize {
        if !self.textured() {
            return 0;
        }
        let mut seen = Vec::new();
        let mut n = 0;
        for image in self.meshes.iter().flat_map(|m| {
            m.paint
                .iter()
                .map(|p| &p.image)
                .chain(m.normal_paint.iter().map(|p| &p.image))
                .chain(m.metallic_roughness.iter())
        }) {
            if !seen.iter().any(|&img| image.same_storage(img)) {
                seen.push(image);
                n += image.retained_bytes();
            }
        }
        n
    }
    /// Reserved mesh and texture buffers, not RSS or graphics-driver allocations.
    pub fn memory_bytes(&self) -> usize {
        let mut seen_tangents = Vec::new();
        let mut tangent_bytes = 0;
        for p in self.meshes.iter().filter_map(|m| m.normal_paint.as_deref()) {
            tangent_bytes += size_of::<crate::texture::NormalPaint>();
            if !seen_tangents
                .iter()
                .any(|q| std::sync::Arc::ptr_eq(q, &p.tangents))
            {
                seen_tangents.push(p.tangents.clone());
                tangent_bytes += std::mem::size_of_val(&*p.tangents);
            }
        }
        let mut seen_rgb = Vec::new();
        let mut rgb_bytes = 0;
        for rgb in self.meshes.iter().filter_map(|m| m.vertex_rgb.as_ref()) {
            if !seen_rgb
                .iter()
                .any(|other| std::sync::Arc::ptr_eq(other, rgb))
            {
                seen_rgb.push(rgb.clone());
                rgb_bytes += size_of::<Vec<Vec3>>() + rgb.capacity() * size_of::<Vec3>();
            }
        }
        self.texture_buffer_bytes()
            + tangent_bytes
            + rgb_bytes
            + self.meshes.capacity() * size_of::<Mesh>()
            + self
                .meshes
                .iter()
                .map(|m| {
                    m.indices.capacity() * size_of::<u32>()
                        + m.vertices.capacity() * size_of::<Vertex>()
                        + m.uv.capacity() * size_of::<Vec2>()
                })
                .sum::<usize>()
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Batch {
    version: u32,
    #[serde(deserialize_with = "named_list")]
    commands: Vec<Command>,
}

// Missing patch fields mean "unchanged", whereas explicit null is an error.
pub(crate) fn present<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    d: D,
) -> Result<Option<T>, D::Error> {
    T::deserialize(d).map(Some)
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Command {
    CreateObject {
        #[serde(deserialize_with = "named")]
        object: Object,
    },
    ModifyObject {
        id: String,
        #[serde(default, deserialize_with = "present")]
        position: Option<Vec3>,
        #[serde(default, deserialize_with = "patch")]
        material: Option<Material>,
        #[serde(default, deserialize_with = "patch")]
        geometry: Option<Geometry>,
    },
    SculptMesh {
        id: String,
        center: Vec3,
        radius: f32,
        #[serde(deserialize_with = "named")]
        brush: modeling::Stroke,
    },
    UnwrapMesh {
        id: String,
    },
    SimplifyMesh {
        id: String,
        target_triangles: u32,
    },
    PreparePointBend {
        id: String,
    },
    UnpreparePointBend {
        id: String,
    },
    SetPointBend {
        id: String,
        #[serde(deserialize_with = "named")]
        controller: PointBend,
    },
    ClearPointBend {
        id: String,
        controller_id: String,
    },
    SetJointPose {
        id: String,
        #[serde(deserialize_with = "named")]
        pose: Box<SavedJointPose>,
    },
    ClearJointPose {
        id: String,
    },
    AddCustomJoint {
        id: String,
        #[serde(deserialize_with = "named")]
        joint: Box<CustomJoint>,
    },
    SetCustomJointAngle {
        id: String,
        joint_id: String,
        angle_deg: f32,
    },
    ClearCustomJoint {
        id: String,
        joint_id: String,
    },
    DuplicateObject {
        id: String,
        new_id: String,
        #[serde(default, deserialize_with = "present")]
        position: Option<Vec3>,
    },
    DeleteObject {
        id: String,
    },
    SetCamera {
        #[serde(deserialize_with = "named")]
        camera: Camera,
    },
    SetLight {
        #[serde(deserialize_with = "named")]
        light: Light,
    },
}

impl Scene {
    pub fn empty() -> Self {
        Self {
            images: Vec::new(),
            stock_athletic_top: None,
            trace_media: None,
            version: VERSION,
            camera: Camera {
                eye: Vec3::new(4.0, 3.0, 7.0),
                target: Vec3::ZERO,
                fov_y_deg: 40.0,
            },
            light: Light {
                direction: Vec3::new(-0.66, 0.82, 0.42),
                color: Vec3::new(1.0, 0.92, 0.79),
                intensity: 4.15,
            },
            point_lights: Vec::new(),
            glass: Vec::new(),
            instances: Vec::new(),
            objects: Vec::new(),
        }
    }

    pub fn demo() -> Self {
        Self {
            images: Vec::new(),
            stock_athletic_top: None,
            trace_media: None,
            version: VERSION,
            camera: Camera {
                eye: Vec3::new(0., 5.1, 12.),
                target: Vec3::new(0.0, 0.70, 0.0),
                fov_y_deg: 34.0,
            },
            light: Light {
                direction: Vec3::new(-0.66, 0.82, 0.42),
                color: Vec3::new(1.0, 0.92, 0.79),
                intensity: 4.15,
            },
            point_lights: Vec::new(),
            glass: Vec::new(),
            instances: Vec::new(),
            objects: vec![
                Object {
                    double_sided: false,
                    normal_texture: None,
                    metallic_roughness_texture: None,
                    base_color_texture: None,
                    id: "island".into(),
                    position: Vec3::ZERO,
                    geometry: Geometry::Island {
                        seed: 48291,
                        size: 12.,
                        height: 2.65,
                        resolution: 132,
                        palms: 18,
                        thermal_erosion: None,
                        hydraulic_erosion: None,
                        biome: None,
                    },
                    material: Material {
                        base_color: Vec3::new(0.071, 0.245, 0.061),
                        roughness: 0.84,
                        metallic: 0.0,
                    },
                },
                Object {
                    double_sided: false,
                    normal_texture: None,
                    metallic_roughness_texture: None,
                    base_color_texture: None,
                    id: "ocean".into(),
                    position: Vec3::ZERO,
                    geometry: Geometry::Water {
                        size: 32.,
                        resolution: 104,
                        amplitude: 0.049,
                    },
                    material: Material {
                        base_color: Vec3::new(0.012, 0.164, 0.221),
                        roughness: 0.17,
                        metallic: 0.0,
                    },
                },
            ],
        }
    }

    pub fn parse(json: &str) -> Checked<Self> {
        #[cfg(all(feature = "desktop", test))]
        crate::native_open_counts::parse_called();
        let scene: Self = decode(json, MAX_SCENE_BYTES)?;
        scene.validate_persistable()?;
        Ok(scene)
    }

    /// All changes happen on a bounded private copy. The original scene is
    /// untouched on parse, identity, property or budget errors.
    pub fn apply_json(&mut self, json: &str) -> Checked<()> {
        *self = self.edited_json::<false>(json)?;
        Ok(())
    }

    #[cfg(feature = "desktop")]
    pub(crate) fn editor_candidate(&self, native: &str) -> Checked<Self> {
        self.edited_json::<false>(native)
    }

    pub(crate) fn preview_draft(&self, json: &str) -> Checked<Self> {
        self.edited_json::<true>(json)
    }

    pub(crate) fn preview_painted_draft(&self, json: &str, owner: &str) -> Checked<Self> {
        self.validate_painted_draft_profile()?;
        let batch: Batch = decode(json, DRAFT_BATCH_BYTES)?;
        check_version(batch.version)?;
        let [command] = batch.commands.as_slice() else {
            return Err(error(
                "draft_scope",
                "commands",
                "expected one painted base-color edit",
            ));
        };
        let Command::ModifyObject {
            id,
            position: None,
            material: Some(material),
            geometry: None,
        } = command
        else {
            return Err(error(
                "draft_scope",
                "commands[0]",
                "expected one material-only modify_object",
            ));
        };
        if id != owner {
            return Err(error(
                "draft_owner",
                "commands[0].id",
                "explicit edit ID does not match the visible painted owner",
            ));
        }
        let index = self.find(id)?;
        let object = &self.objects[index];
        if object.base_color_texture.is_none() {
            return Err(error(
                "draft_owner",
                "commands[0].id",
                "the visible owner must have a base-color texture",
            ));
        }
        for (field, current, proposed) in [
            (
                "commands[0].material.roughness",
                object.material.roughness,
                material.roughness,
            ),
            (
                "commands[0].material.metallic",
                object.material.metallic,
                material.metallic,
            ),
        ] {
            if current.to_bits() != proposed.to_bits() {
                return Err(error(
                    "draft_scope",
                    field,
                    "preserve this coefficient exactly; only base_color may change",
                ));
            }
        }
        // Cloned descriptors borrow existing image storage. The only authored
        // value changed is the selected tint; all other descriptors are exact.
        let mut next = self.clone();
        next.objects[index].material.base_color = material.base_color;
        next.validate().map_err(|mut e| {
            e.path = format!("commands[0].{}", e.path);
            e
        })?;
        next.check_save_size()?;
        Ok(next)
    }

    fn edited_json<const DRAFT: bool>(&self, json: &str) -> Checked<Self> {
        let (max_bytes, max_commands) = if DRAFT {
            (DRAFT_BATCH_BYTES, DRAFT_COMMANDS)
        } else {
            (MAX_COMMAND_BYTES, MAX_COMMANDS)
        };
        let batch: Batch = decode(json, max_bytes)?;
        check_version(batch.version)?;
        if !(1..=max_commands).contains(&batch.commands.len()) {
            return Err(error(
                "invalid_count",
                "commands",
                format!("expected 1..={max_commands} commands"),
            ));
        }
        if batch
            .commands
            .iter()
            .filter(|c| matches!(c, Command::SculptMesh { .. }))
            .count()
            > 8
            || batch
                .commands
                .iter()
                .filter(|c| matches!(c, Command::SimplifyMesh { .. } | Command::UnwrapMesh { .. }))
                .count()
                > 1
        {
            return Err(error(
                "modeling_budget",
                "commands",
                "a batch allows at most eight strokes and one LOD or UV build",
            ));
        }
        if DRAFT {
            self.validate_draft_profile()?;
        }
        self.validate_descriptors()?;
        let mut next = self.clone();
        for (i, command) in batch.commands.into_iter().enumerate() {
            let change = || {
                if DRAFT {
                    draft_profile::check_command(&command)?;
                }
                next.edit(command)?;
                if DRAFT {
                    next.validate_draft_profile()?;
                }
                next.validate()
            };
            change().map_err(|mut e| {
                e.path = format!("commands[{i}].{}", e.path);
                e
            })?;
        }
        // Each command already passed semantic validation. Only bound the
        // saved representation here (duplicate_object can inflate it).
        next.check_save_size()?;
        Ok(next)
    }

    fn find(&self, id: &str) -> Checked<usize> {
        self.objects
            .iter()
            .position(|o| o.id == id)
            .ok_or_else(|| error("unknown_id", "id", "object not found"))
    }

    fn change_point_bend_preparation(&mut self, index: usize, prepare: bool) -> Checked<()> {
        // Only this command-specific comparison generates the target alone.
        // Scene validation and publication still use the common transaction.
        let object = &mut self.objects[index];
        if object.double_sided {
            return Err(error(
                "unsupported_double_sided",
                "id",
                "double-sided shading requires a direct unwrapped mesh",
            ));
        }
        let unsupported = || {
            if prepare {
                error(
                    "point_bend_prepare_scope",
                    "id",
                    "choose one bare unpacked indexed mesh without texture bindings",
                )
            } else {
                error(
                "point_bend_unprepare_scope",
                "id",
                "choose one neutral Rotate on an unpacked indexed mesh; clear any named bend first",
            )
            }
        };
        let source = match &object.geometry {
            g @ Geometry::Mesh { .. } if prepare => g,
            Geometry::Modified { source, modifiers } if !prepare => match modifiers.as_slice() {
                [Modifier::Rotate { degrees }]
                    if degrees.to_array().map(f32::to_bits) == [0; 3] =>
                {
                    source
                }
                _ => return Err(unsupported()),
            },
            _ => return Err(unsupported()),
        };
        let Geometry::Mesh {
            positions, indices, ..
        } = source
        else {
            return Err(unsupported());
        };
        if object.base_color_texture.is_some()
            || object.normal_texture.is_some()
            || object.metallic_roughness_texture.is_some()
        {
            return Err(unsupported());
        }
        if positions.len() > 32_768 || indices.len() > 3 * 65_536 {
            return Err(error(
                "point_bend_prepare_budget",
                "id",
                "preparation supports up to 32768 vertices and 65536 triangles",
            ));
        }
        let placement = Placement::from(&*object);
        let unchanged_error = || {
            error(
                if prepare { "point_bend_prepare_changed" } else { "point_bend_unprepare_changed" },
                "geometry",
                "changing the neutral wrapper would not preserve this mesh exactly; the scene is unchanged",
            )
        };
        let target_mesh = |geometry: &Geometry| {
            let mut meshes = Vec::new();
            placement.tessellate(
                geometry,
                &mut meshes,
                "geometry",
                &self.camera,
                &mut TerrainCache::default(),
            )?;
            if meshes.len() != 1 {
                return Err(unchanged_error());
            }
            meshes.pop().ok_or_else(unchanged_error)
        };
        let before = target_mesh(&object.geometry)?;
        let current = std::mem::replace(&mut object.geometry, Geometry::Box { size: Vec3::ONE });
        object.geometry = if prepare {
            Geometry::Modified {
                source: Box::new(current),
                modifiers: vec![Modifier::Rotate {
                    degrees: Vec3::ZERO,
                }],
            }
        } else if let Geometry::Modified { source, .. } = current {
            *source
        } else {
            unreachable!("the neutral stack was checked above");
        };
        let after = target_mesh(&object.geometry).map_err(|_| unchanged_error())?;
        let position_bits = |v: Vec3| v.to_array().map(f32::to_bits);
        if before.material != after.material
            || before.indices != after.indices
            || !before
                .uv
                .iter()
                .map(|v| v.to_array().map(f32::to_bits))
                .eq(after.uv.iter().map(|v| v.to_array().map(f32::to_bits)))
            || !before
                .vertices
                .iter()
                .map(|v| (position_bits(v.position), position_bits(v.normal)))
                .eq(after
                    .vertices
                    .iter()
                    .map(|v| (position_bits(v.position), position_bits(v.normal))))
        {
            return Err(unchanged_error());
        }
        Ok(())
    }

    fn edit(&mut self, command: Command) -> Checked<()> {
        match command {
            Command::CreateObject { object } => self.objects.push(object),
            Command::ModifyObject {
                id,
                position,
                material,
                geometry,
            } => {
                if position.is_none() && material.is_none() && geometry.is_none() {
                    return Err(error(
                        "empty_patch",
                        "id",
                        "supply position, material or geometry",
                    ));
                }
                let index = self.find(&id)?;
                let o = &mut self.objects[index];
                if let Some(v) = position {
                    o.position = v;
                }
                if let Some(m) = material {
                    o.material = m;
                }
                if let Some(g) = geometry {
                    if o.normal_texture.is_some() {
                        return Err(error(
                            "unsupported_texture",
                            "geometry",
                            "geometry replacement would detach its authored normal-map frame",
                        ));
                    }
                    if o.metallic_roughness_texture.is_some() {
                        return Err(error(
                            "unsupported_texture",
                            "geometry",
                            "geometry replacement would detach its metallic-roughness UV0 binding",
                        ));
                    }
                    if o.geometry.joint_pose().is_some()
                        && o.geometry.joint_pose() != g.joint_pose()
                    {
                        return Err(error(
                            "joint_pose_conflict",
                            "geometry",
                            "preserve the saved joint pose in a human replacement or clear it first",
                        ));
                    }
                    if o.geometry.custom_joint().is_some()
                        && o.geometry.custom_joint() != g.custom_joint()
                    {
                        return Err(error(
                            "custom_joint_conflict",
                            "geometry",
                            "preserve the custom joint or clear it explicitly before replacing geometry",
                        ));
                    }
                    o.geometry = g;
                }
            }
            Command::SculptMesh {
                id,
                center,
                radius,
                brush,
            } => {
                let index = self.find(&id)?;
                modeling::stroke(&mut self.objects[index], center, radius, brush)?;
            }
            Command::UnwrapMesh { id } => {
                let index = self.find(&id)?;
                crate::planar_uv0::unwrap_object(&mut self.objects[index])?;
            }
            Command::SimplifyMesh {
                id,
                target_triangles,
            } => {
                let index = self.find(&id)?;
                modeling::simplify(&mut self.objects[index], target_triangles)?;
            }
            Command::PreparePointBend { id } => {
                let index = self.find(&id)?;
                self.change_point_bend_preparation(index, true)?;
            }
            Command::UnpreparePointBend { id } => {
                let index = self.find(&id)?;
                self.change_point_bend_preparation(index, false)?;
            }
            Command::SetPointBend { id, controller } => {
                let index = self.find(&id)?;
                self.objects[index].geometry.set_point_bend(controller)?;
            }
            Command::ClearPointBend { id, controller_id } => {
                let index = self.find(&id)?;
                self.objects[index]
                    .geometry
                    .clear_point_bend(&controller_id)?;
            }
            Command::SetJointPose { id, pose } => {
                let index = self.find(&id)?;
                let Geometry::Human { joint_pose, .. } = &mut self.objects[index].geometry else {
                    return Err(error(
                        "not_human",
                        "id",
                        "a joint pose requires a direct human object",
                    ));
                };
                *joint_pose = Some(pose);
            }
            Command::ClearJointPose { id } => {
                let index = self.find(&id)?;
                let Geometry::Human { joint_pose, .. } = &mut self.objects[index].geometry else {
                    return Err(error(
                        "not_human",
                        "id",
                        "a joint pose requires a direct human object",
                    ));
                };
                if joint_pose.take().is_none() {
                    return Err(error(
                        "unknown_joint_pose",
                        "id",
                        "this human has no saved joint pose",
                    ));
                }
            }
            Command::AddCustomJoint { id, joint } => {
                let index = self.find(&id)?;
                let custom = self.objects[index].geometry.custom_joint_slot()?;
                if custom.is_some() {
                    return Err(error(
                        "custom_joint_conflict",
                        "joint",
                        "clear the existing custom joint first",
                    ));
                }
                *custom = Some(joint);
            }
            Command::SetCustomJointAngle {
                id,
                joint_id,
                angle_deg,
            } => {
                let index = self.find(&id)?;
                let custom = self.objects[index]
                    .geometry
                    .named_custom_joint_slot(&joint_id)?;
                custom
                    .as_mut()
                    .expect("named custom joint exists")
                    .angle_deg = angle_deg;
            }
            Command::ClearCustomJoint { id, joint_id } => {
                let index = self.find(&id)?;
                *self.objects[index]
                    .geometry
                    .named_custom_joint_slot(&joint_id)? = None;
            }
            Command::DuplicateObject {
                id,
                new_id,
                position,
            } => {
                let mut copy = self.objects[self.find(&id)?].clone();
                copy.id = new_id;
                if let Some(v) = position {
                    copy.position = v;
                }
                self.objects.push(copy);
            }
            Command::DeleteObject { id } => {
                let index = self.find(&id)?;
                if self.objects.len() == 1 {
                    return Err(error(
                        "invalid_count",
                        "objects",
                        "cannot delete the final object",
                    ));
                }
                self.objects.remove(index);
            }
            Command::SetCamera { camera } => self.camera = camera,
            Command::SetLight { light } => self.light = light,
        }
        Ok(())
    }

    // A short duplicate command can expand a large static mesh many times.
    // Check compact output without allocating an unbounded serialization.
    pub(crate) fn check_save_size(&self) -> Checked<()> {
        self.compact_save_size().map(|_| ())
    }

    pub(crate) fn compact_save_size(&self) -> Checked<usize> {
        struct Remaining(usize);
        impl io::Write for Remaining {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                self.0 = self
                    .0
                    .checked_sub(bytes.len())
                    .ok_or_else(|| io::Error::other("size"))?;
                Ok(bytes.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let mut out = Remaining(MAX_SCENE_BYTES);
        serde_json::to_writer(&mut out, self)
            .map_err(|_| error("budget_exceeded", "$", "compact project exceeds 48 MiB"))?;
        Ok(MAX_SCENE_BYTES - out.0)
    }

    pub(crate) fn validate_persistable(&self) -> Checked<()> {
        self.validate()?;
        self.check_save_size()
    }

    pub(crate) fn saved_pose_owner(&self) -> Option<&Object> {
        self.objects
            .iter()
            .find(|o| o.geometry.joint_pose().is_some())
    }

    pub(crate) fn require_no_saved_joint_pose(&self) -> Checked<()> {
        if let Some(actor) = self.saved_pose_owner() {
            actor.require_no_saved_joint_pose()?;
        }
        Ok(())
    }

    pub(crate) fn custom_joint_owner(&self) -> Option<&Object> {
        self.objects
            .iter()
            .find(|o| o.geometry.custom_joint().is_some())
    }

    pub(crate) fn require_no_authored_rig_pose(&self) -> Checked<()> {
        self.require_no_saved_joint_pose()?;
        if let Some(actor) = self.custom_joint_owner() {
            actor.require_no_custom_joint()?;
        }
        Ok(())
    }

    pub fn validate(&self) -> Checked<()> {
        self.validate_descriptors()?;
        // Allocation only after scene, per-object and total geometry bounds.
        if let Some((i, actor)) = self
            .objects
            .iter()
            .enumerate()
            .find(|(_, o)| o.geometry.custom_joint().is_some())
        {
            crate::rig::CustomSkin::new(actor).map_err(|mut e| {
                e.path = format!("objects[{i}].geometry.{}", e.path);
                e
            })?;
        }
        if let Some((i, actor)) = self
            .objects
            .iter()
            .enumerate()
            .find(|(_, o)| o.geometry.joint_pose().is_some())
        {
            crate::rig::Animator::new(actor)?
                .evaluate_saved_pose(actor)
                .map_err(|mut e| {
                    e.path = format!("objects[{i}].geometry.{}", e.path);
                    e
                })?;
        }
        let mut cache = TerrainCache::default();

        for (i, o) in self.objects.iter().enumerate() {
            if matches!(
                &o.geometry,
                Geometry::Modified { .. } | Geometry::Csg { .. } | Geometry::Creature(_)
            ) || o.geometry.facial_form().is_some()
            {
                Placement::from(o).tessellate(
                    &o.geometry,
                    &mut Vec::new(),
                    &format!("objects[{i}].geometry"),
                    &self.camera,
                    &mut cache,
                )?;
            }
        }
        Ok(())
    }

    fn validate_descriptors(&self) -> Checked<()> {
        #[cfg(all(feature = "desktop", test))]
        crate::native_open_counts::descriptors_called();
        check_version(self.version)?;
        if self.point_lights.len() > MAX_POINT_LIGHTS {
            return Err(error(
                "invalid_count",
                "point_lights",
                "expected 0..=16 point lights",
            ));
        }
        if self.glass.len() > MAX_GLASS_OBJECTS {
            return Err(error(
                "invalid_count",
                "glass",
                "expected 0..=64 glass bindings",
            ));
        }
        for (i, g) in self.glass.iter().enumerate() {
            let p = format!("glass[{i}]");
            if !g.ior.is_finite()
                || !(1.0..=2.5).contains(&g.ior)
                || !g.transmission.is_finite()
                || !(0.0..=1.0).contains(&g.transmission)
                || !g.alpha.is_finite()
                || !(0.0..=1.0).contains(&g.alpha)
                || !g.dispersion.is_finite()
                || !(0.0..=0.15).contains(&g.dispersion)
                || !g.roughness.is_finite()
                || !(0.0..=1.0).contains(&g.roughness)
                || !g.tint.is_finite()
                || g.tint.min_element() < 0.0
                || g.tint.max_element() > 1.0
            {
                return Err(error("invalid_glass", &p, "glass parameters out of range"));
            }
        }
        if self.instances.len() > MAX_INSTANCED_GROUPS {
            return Err(error(
                "invalid_count",
                "instances",
                "expected 0..=32 instanced groups",
            ));
        }
        for (i, g) in self.instances.iter().enumerate() {
            let p = format!("instances[{i}]");
            if g.transforms.len() > MAX_INSTANCES_PER_GROUP {
                return Err(error(
                    "invalid_count",
                    &p,
                    "expected 0..=4096 instances per group",
                ));
            }
            for t in &g.transforms {
                if !t.position.is_finite()
                    || !t.yaw_deg.is_finite()
                    || !t.scale.is_finite()
                    || !(0.001..=1000.0).contains(&t.scale)
                    || !t.tint.is_finite()
                    || t.tint.min_element() < 0.0
                    || t.tint.max_element() > 4.0
                {
                    return Err(error(
                        "invalid_instance",
                        &p,
                        "instance transform out of range",
                    ));
                }
            }
        }
        for (i, pl) in self.point_lights.iter().enumerate() {
            let p = format!("point_lights[{i}]");
            if !pl.position.is_finite()
                || !pl.color.is_finite()
                || pl.color.min_element() < 0.0
                || !pl.intensity.is_finite()
                || pl.intensity < 0.0
                || !pl.radius.is_finite()
                || pl.radius <= 0.0
                || !pl.emissive_radius.is_finite()
                || pl.emissive_radius < 0.0
            {
                return Err(error(
                    "invalid_light",
                    &p,
                    "point light requires finite position, non-negative color/intensity/emissive_radius, and positive radius",
                ));
            }
        }
        if self.objects.len() > MAX_OBJECTS {
            return Err(error(
                "invalid_count",
                "objects",
                "expected 0..=256 objects",
            ));
        }
        self.validate_trace_media()?;
        coords(self.camera.eye, "camera.eye")?;
        coords(self.camera.target, "camera.target")?;
        let forward = (self.camera.target - self.camera.eye).normalize_or_zero();
        if forward.cross(Vec3::Y).length_squared() < 1e-8 {
            return Err(error(
                "invalid_camera",
                "camera.target",
                "view must be nonzero and not parallel to Y",
            ));
        }
        range(self.camera.fov_y_deg, 5., 150., "camera.fov_y_deg")?;
        coords(self.light.direction, "light.direction")?;
        let d = self.light.direction.length_squared();
        if !d.is_finite() || d < 1e-12 {
            return Err(error(
                "invalid_light",
                "light.direction",
                "expected a finite nonzero direction",
            ));
        }
        color(self.light.color, "light.color")?;
        range(self.light.intensity, 0., 100., "light.intensity")?;
        // Account for the entire native image table before decoding the first
        // image. All clones share the cache; frame updates do not reinflate PNG.
        let mut texture_budget = self.generic_texture_budget()?;
        self.charge_stock_top_texture(&mut texture_budget)?;
        for image in &self.images {
            image.pixels().map_err(|e| error(e.0, "images", e.1))?;
        }
        let mut ids = HashSet::with_capacity(self.objects.len());
        let (mut verts, mut tris, mut batches) = (0, 0, 0);
        let mut tangent_count = 0;
        let mut rgb_rows = 0;
        let mut has_pose = false;
        let mut has_custom = false;
        for (i, o) in self.objects.iter().enumerate() {
            let path = format!("objects[{i}]");
            if o.geometry.custom_joint().is_some()
                && (has_pose
                    || o.geometry.joint_pose().is_some()
                    || std::mem::replace(&mut has_custom, true))
            {
                return Err(error(
                    "custom_joint_conflict",
                    &format!("{path}.geometry.custom_joint"),
                    "one direct human can own the custom joint; no concurrent saved joint pose",
                ));
            }
            if has_custom && o.geometry.joint_pose().is_some() {
                return Err(error(
                    "custom_joint_conflict",
                    &format!("{path}.geometry.joint_pose"),
                    "clear the custom joint before authoring a saved joint pose",
                ));
            }
            if o.geometry.joint_pose().is_some() && std::mem::replace(&mut has_pose, true) {
                return Err(error(
                    "joint_pose_conflict",
                    &format!("{path}.geometry.joint_pose"),
                    "only one direct human can own an authored joint pose in this project",
                ));
            }
            if o.id.is_empty()
                || o.id.len() > 64
                || !o
                    .id
                    .chars()
                    .all(|c| c.is_alphanumeric() || matches!(c, '_' | '.' | '-'))
            {
                return Err(error(
                    "invalid_id",
                    &format!("{path}.id"),
                    "expected 1..=64 UTF-8 bytes: letters, numbers, _, . or -",
                ));
            }
            if !ids.insert(o.id.as_str()) {
                return Err(error(
                    "duplicate_id",
                    &format!("{path}.id"),
                    "object ID already exists",
                ));
            }
            coords(o.position, &format!("{path}.position"))?;
            if matches!(o.geometry, Geometry::Creature(_))
                && (o.double_sided
                    || o.base_color_texture.is_some()
                    || o.normal_texture.is_some()
                    || o.metallic_roughness_texture.is_some())
            {
                return Err(error("creature_scope", &path,
                    "procedural creature uses one-sided scalar material without authored texture bindings"));
            }
            if o.geometry.facial_form().is_some()
                && (o.double_sided
                    || o.base_color_texture.is_some()
                    || o.normal_texture.is_some()
                    || o.metallic_roughness_texture.is_some()
                    || self
                        .stock_athletic_top
                        .as_ref()
                        .is_some_and(|top| top.actor == o.id))
            {
                return Err(error("facial_form_scope", &format!("{path}.geometry.facial_form"),
                    "face form requires one-sided scalar material without authored textures or the stock top"));
            }
            modifiers::check_loop_object(o, &path)?;
            if o.double_sided {
                let supported = match o.base_color_texture {
                    None => o
                        .geometry
                        .direct_or_yaw_leaf()
                        .is_some_and(|(leaf, _)| leaf.is_double_sided_source()),
                    Some(_) => o.geometry.is_sided_paint_source(),
                };
                if !supported
                    || o.normal_texture.is_some()
                    || o.metallic_roughness_texture.is_some()
                {
                    return Err(error(
                        "unsupported_double_sided", &path,
                        "double-sided shading requires an authored-normal opaque scalar mesh, or a direct UV0 mesh with only OPAQUE or MASK base paint",
                    ));
                }
            }
            // Existing one-level modifier stacks can retain authored RGB.
            // Charge the leaf at the same admission boundary as direct RGB;
            // otherwise several individually valid arrays pass Scene::parse
            // and fail only after opening the project in the CPU renderer.
            let rgb_leaf = match &o.geometry {
                Geometry::Modified { source, .. } => source.as_ref(),
                direct => direct,
            };
            if let Geometry::MeshCompactRgb { rgb, .. } = rgb_leaf {
                rgb_rows += rgb.len();
                if rgb_rows > packed_rgb::MAX_ROWS {
                    return Err(error(
                        "vertex_color_budget",
                        &path,
                        "scene exceeds 32768 authored RGB rows",
                    ));
                }
                if o.base_color_texture.is_some()
                    || o.normal_texture.is_some()
                    || o.metallic_roughness_texture.is_some()
                {
                    return Err(error(
                        "unsupported_vertex_color",
                        &path,
                        "authored vertex RGB is limited to opaque scalar material",
                    ));
                }
            }
            if let Some(b) = &o.base_color_texture {
                if !b.filter.is_nearest() && (o.double_sided || b.alpha_cutoff.is_some()) {
                    let f = crate::texture::LINEAR_PROFILE;
                    return Err(error(f.0, &path, f.1));
                }
                if b.image >= self.images.len()
                    || !crate::texture::valid_alpha(b.alpha_factor, b.alpha_cutoff)
                {
                    return Err(error(
                        "invalid_texture",
                        &path,
                        "invalid image index, alpha factor or mask cutoff",
                    ));
                }
                self.images[b.image]
                    .validate_role(b.alpha_cutoff.is_some())
                    .map_err(|e| error(e.0, &path, e.1))?;
                if !matches!(&o.geometry,
                    Geometry::Mesh { uv, .. }
                        | Geometry::MeshPacked { uv, .. }
                        | Geometry::MeshCompact { uv, .. }
                        | Geometry::MeshCompactUv { uv, .. } if !uv.is_empty())
                {
                    return Err(error(
                        "unsupported_texture",
                        &path,
                        "a base-color texture requires an authored static mesh with UV0",
                    ));
                }
            }
            if let Some(b) = &o.normal_texture {
                let field = format!("{path}.normal_texture");
                let fault = |e: crate::texture::Fault| error(e.0, &field, e.1);
                let image = self
                    .images
                    .get(b.image)
                    .ok_or_else(|| fault(crate::texture::INVALID))?;
                crate::tangent_normal::Scale::new(b.scale)
                    .map_err(|_| fault(crate::texture::NORMAL_PROFILE))?;
                let (positions, indices, normals, uv) = match &o.geometry {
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
                    } if normals.len() == positions.len() && uv.len() == positions.len() => {
                        (positions, indices, normals, uv)
                    }
                    _ => return Err(fault(crate::texture::NORMAL_PROFILE)),
                };
                tangent_count += b.tangents.len();
                if tangent_count > crate::texture::MAX_TANGENT_VERTICES {
                    return Err(fault(crate::texture::NORMAL_COUNT));
                }
                if uv.iter().any(|u| !u.is_finite()) {
                    return Err(fault(crate::texture::INVALID));
                }
                image.validate_normal_role().map_err(fault)?;
                crate::texture::validate_normal_frames(
                    positions.len(),
                    indices,
                    &b.tangents,
                    |i| normals[i],
                )
                .map_err(fault)?;
            }
            if let Some(b) = o.metallic_roughness_texture {
                let field = format!("{path}.metallic_roughness_texture");
                let fault = |e: crate::texture::Fault| error(e.0, &field, e.1);
                if !matches!(&o.geometry,
                        Geometry::Mesh { uv, .. }
                            | Geometry::MeshPacked { uv, .. }
                            | Geometry::MeshCompact { uv, .. }
                            | Geometry::MeshCompactUv { uv, .. } if !uv.is_empty())
                {
                    return Err(fault(crate::texture::METALLIC_ROUGHNESS_PROFILE));
                }
                self.images
                    .get(b.image)
                    .ok_or_else(|| fault(crate::texture::INVALID))?
                    .validate_role(false)
                    .map_err(fault)?;
            }
            o.validate_material(o.material, &path)?;
            let (v, t) = Placement::from(o).budget(&o.geometry, &format!("{path}.geometry"))?;
            verts += v;
            tris += t;
            batches += o.geometry.mesh_upper_bound();
            if batches > MAX_MESHES {
                return Err(error(
                    "budget_exceeded",
                    &path,
                    "scene exceeds material/terrain batch limit",
                ));
            }
            if verts > MAX_VERTICES || tris > MAX_TRIANGLES {
                return Err(error(
                    "budget_exceeded",
                    &path,
                    "scene exceeds 262144 vertices or 524288 triangles (upper bound)",
                ));
            }
        }
        self.validate_stock_top((verts, tris, batches))
    }

    pub fn generate(&self) -> Checked<Generated> {
        self.generate_with_cache(&mut TerrainCache::default())
    }

    pub(crate) fn generate_with_cache(&self, cache: &mut TerrainCache) -> Checked<Generated> {
        self.generate_filtered(&[], cache, None, None)
            .map(|(g, _)| g)
    }

    pub(crate) fn generate_excluding(&self, ids: &[&str]) -> Checked<Generated> {
        self.generate_filtered(ids, &mut TerrainCache::default(), None, None)
            .map(|(g, _)| g)
    }

    #[cfg(feature = "desktop")]
    pub(crate) fn generate_preview_meshes(
        &self,
        ids: &[&str],
    ) -> Checked<(Generated, PreviewMeshSpans)> {
        let mut spans = PreviewMeshSpans::default();
        let (world, _) = self.generate_filtered(
            ids,
            &mut TerrainCache::default(),
            None,
            Some(MeshCapture::Editor(&mut spans)),
        )?;
        Ok((world, spans))
    }

    pub(crate) fn generate_with_raster_owners(
        &self,
        profile: PickProfile,
    ) -> Checked<(Generated, Vec<usize>)> {
        self.validate_pick_profile(profile)?;
        let mut owners = Vec::with_capacity(self.objects.len());
        let (world, _) = self.generate_filtered(
            &[],
            &mut TerrainCache::default(),
            None,
            Some(MeshCapture::PickOwners(&mut owners)),
        )?;
        Ok((world, owners))
    }

    /// Ordered actual emitted owner rows, including native generators that
    /// produce more than one mesh. A trace effect never guesses a mesh ID
    /// from a Scene row or from equal material coefficients.
    pub(crate) fn generate_for_system_trace(&self) -> Checked<(Generated, Vec<usize>)> {
        let mut owners = Vec::with_capacity(self.objects.len());
        let (world, _) = self.generate_filtered(
            &[],
            &mut TerrainCache::default(),
            None,
            Some(MeshCapture::TraceOwners(&mut owners)),
        )?;
        Ok((world, owners))
    }

    pub(crate) fn generate_for_water_trace(&self, id: &str) -> Checked<(Generated, usize)> {
        let selected = self
            .objects
            .iter()
            .position(|o| o.id == id && matches!(&o.geometry, Geometry::Water { .. }))
            .ok_or_else(|| {
                error(
                "unsupported_water_optics",
                "--water-optics",
                "select the exact ID of a direct water object (not a modified or imported mesh)",
            )
            })?;
        let (world, mesh) =
            self.generate_filtered(&[], &mut TerrainCache::default(), Some(selected), None)?;
        let mesh = mesh.ok_or_else(|| {
            error(
                "unsupported_water_optics",
                "--water-optics",
                "the selected water did not generate one finite water mesh",
            )
        })?;
        Ok((world, mesh))
    }

    pub(crate) fn generate_for_custom_joint(&self, id: &str) -> Checked<(Generated, usize)> {
        let target = self.find(id)?;
        let (world, index) =
            self.generate_filtered(&[], &mut TerrainCache::default(), Some(target), None)?;
        let index = index.ok_or_else(|| {
            error(
                "custom_joint_conflict",
                id,
                "expected one direct human mesh",
            )
        })?;
        Ok((world, index))
    }

    #[cfg(feature = "desktop")]
    pub(crate) fn require_no_facial_form_for_desktop(&self) -> Checked<()> {
        if let Some(object) = self.objects.iter().find(|o| {
            o.geometry
                .facial_form()
                .is_some_and(|form| !form.extended())
        }) {
            return Err(error(
                "facial_form_scope",
                &object.id,
                "the native editor does not support facial form; use JSON commands and CPU render",
            ));
        }
        Ok(())
    }

    fn check_generation_scope(
        &self,
        ids: &[&str],
        capture: Option<&MeshCapture<'_>>,
    ) -> Checked<()> {
        #[cfg(not(feature = "desktop"))]
        {
            let _ = (ids, capture);
            self.require_no_stock_top()
        }
        #[cfg(feature = "desktop")]
        {
            if matches!(capture, Some(MeshCapture::Editor(_))) {
                self.require_no_facial_form_for_desktop()?;
            }
            if let Some(top) = &self.stock_athletic_top {
                if !matches!(capture, Some(MeshCapture::Editor(_)))
                    || !ids.contains(&top.actor.as_str())
                {
                    self.require_no_stock_top()?;
                }
            }
            Ok(())
        }
    }

    fn generate_filtered(
        &self,
        ids: &[&str],
        cache: &mut TerrainCache,
        selected: Option<usize>,
        capture: Option<MeshCapture<'_>>,
    ) -> Checked<(Generated, Option<usize>)> {
        self.check_generation_scope(ids, capture.as_ref())?;
        self.validate_descriptors()?;
        self.tessellate_validated(ids, cache, selected, capture)
    }

    // Called only after scope checking and descriptor validation of this
    // exact Scene; the native owner can prove the latter from its parse.
    fn tessellate_validated(
        &self,
        ids: &[&str],
        cache: &mut TerrainCache,
        selected: Option<usize>,
        mut capture: Option<MeshCapture<'_>>,
    ) -> Checked<(Generated, Option<usize>)> {
        let mut meshes = Vec::with_capacity(self.objects.len().saturating_sub(ids.len()));
        let mut selected_mesh = None;
        #[cfg(feature = "desktop")]
        let static_material_scope = ids.is_empty()
            && self.stock_athletic_top.is_none()
            && matches!(capture, Some(MeshCapture::Editor(_)))
            && !self.objects.iter().any(|o| {
                matches!(
                    o.geometry,
                    Geometry::Human { .. } | Geometry::Modified { .. } | Geometry::Csg { .. }
                )
            });
        for (i, o) in self.objects.iter().enumerate() {
            if ids.contains(&o.id.as_str()) {
                continue;
            }
            let first = meshes.len();
            Placement::from(o).tessellate(
                &o.geometry,
                &mut meshes,
                &format!("objects[{i}].geometry"),
                &self.camera,
                cache,
            )?;
            // The editor's moving Human slot is a single canonical skinned mesh;
            // other routes get its ordinary scalar material regions (including trace).
            #[cfg(feature = "desktop")]
            let editor_span = matches!(capture, Some(MeshCapture::Editor(_)));
            #[cfg(not(feature = "desktop"))]
            let editor_span = false;
            if !editor_span {
                if let Some(layer) = o
                    .geometry
                    .motion_layer()
                    .filter(|l| !l.followers.is_empty())
                {
                    let mesh = meshes
                        .pop()
                        .expect("direct Human emitted one canonical mesh");
                    crate::rig::split_motion_mesh(
                        &mut meshes,
                        mesh,
                        o.geometry.facial_form(),
                        o.material,
                        &layer.followers,
                    );
                } else if let Some(face) = o.geometry.facial_form().filter(|f| f.has_pigment()) {
                    let head = meshes
                        .pop()
                        .expect("direct Human emitted one canonical mesh");
                    crate::character::split_static_head(&mut meshes, head, face, o.material);
                }
            }
            if selected == Some(i) && meshes.len() == first + 1 {
                selected_mesh = Some(first);
            }
            if o.double_sided {
                let [mesh] = &mut meshes[first..] else {
                    return Err(error(
                        "unsupported_double_sided",
                        &o.id,
                        "one direct mesh must own double-sided shading",
                    ));
                };
                mesh.double_sided = true;
            }
            match capture.as_mut() {
                #[cfg(feature = "desktop")]
                Some(MeshCapture::Editor(spans)) => {
                    if (ids.is_empty() || self.trace_media.is_some())
                        && meshes.len() == first + 1
                        && o.is_plain_proposal_primitive()
                    {
                        spans.proposal_primitives.push((i, first));
                    }
                    if static_material_scope
                        && meshes.len() == first + 1
                        && o.geometry.static_material_shape().is_some()
                        && o.base_color_texture
                            .is_none_or(|b| b.alpha_cutoff.is_none())
                    {
                        spans.static_materials.push((i, first));
                    }
                    if matches!(o.geometry, Geometry::Human { .. }) {
                        spans.humans.push((i, first..meshes.len()));
                    } else if matches!(o.geometry, Geometry::Creature(_)) {
                        spans.creatures.push((i, first..meshes.len()));
                    } else if o.geometry.static_point_bend().is_some() || o.can_add_static_bend() {
                        spans.static_bends.push((i, first..meshes.len()));
                    }
                    if self.stock_athletic_top.is_none()
                        && o.base_color_texture
                            .is_some_and(|b| b.alpha_cutoff.is_none())
                        && meshes.len() == first + 1
                    {
                        spans.base_color.push((i, first..meshes.len()));
                    }
                }
                Some(MeshCapture::PickOwners(owners)) => {
                    // Record the actual emitted slot, not the object row.
                    // Every object in the first pick profile emits one mesh.
                    if owners.len() != first || meshes.len() != first + 1 {
                        return Err(error(
                            "pick_scope",
                            &o.id,
                            "a captured owner must generate exactly one opaque mesh",
                        ));
                    }
                    owners.push(i);
                }
                Some(MeshCapture::TraceOwners(owners)) => {
                    debug_assert_eq!(owners.len(), first);
                    owners.resize(meshes.len(), i);
                }
                None => {}
            }
            if let Some(b) = o.base_color_texture {
                // Descriptor validation restricts a binding to exactly one static mesh.
                meshes.last_mut().unwrap().paint = Some(crate::texture::Paint {
                    filter: b.filter,
                    image: self.images[b.image].clone(),
                    alpha_factor: b.alpha_factor,
                    alpha_cutoff: b.alpha_cutoff,
                });
            }
            if let Some(b) = o.metallic_roughness_texture {
                meshes.last_mut().unwrap().metallic_roughness = Some(self.images[b.image].clone());
            }
            if let Some(b) = &o.normal_texture {
                meshes.last_mut().unwrap().normal_paint =
                    Some(Box::new(crate::texture::NormalPaint {
                        image: self.images[b.image].clone(),
                        scale: crate::tangent_normal::Scale::new(b.scale).expect("validated scale"),
                        tangents: b.tangents.clone(),
                    }));
            }
        }
        debug_assert!(meshes.len() <= MAX_MESHES);
        Ok((
            Generated {
                meshes,
                camera: self.camera,
                light: Light {
                    direction: self.light.direction.normalize(),
                    ..self.light
                },
            },
            selected_mesh,
        ))
    }
}

impl Object {
    #[cfg(feature = "desktop")]
    pub(crate) fn is_plain_proposal_primitive(&self) -> bool {
        matches!(
            self.geometry,
            Geometry::Box { .. } | Geometry::Sphere { .. }
        ) && self.base_color_texture.is_none()
            && self.normal_texture.is_none()
            && self.metallic_roughness_texture.is_none()
    }

    pub(crate) fn validate_material(&self, m: Material, path: &str) -> Checked<()> {
        color(m.base_color, &format!("{path}.material.base_color"))?;
        let roughness_min = if self.metallic_roughness_texture.is_some() {
            0.
        } else {
            0.04
        };
        range(
            m.roughness,
            roughness_min,
            1.,
            &format!("{path}.material.roughness"),
        )?;
        range(m.metallic, 0., 1., &format!("{path}.material.metallic"))
    }

    #[cfg(feature = "desktop")]
    pub(crate) fn can_add_static_bend(&self) -> bool {
        !self.double_sided
            && self.base_color_texture.is_none()
            && self.normal_texture.is_none()
            && self.metallic_roughness_texture.is_none()
            && self.geometry.accepts_static_point_bend()
            && self.geometry.static_point_bend().is_none()
    }

    pub(crate) fn require_no_custom_joint(&self) -> Checked<()> {
        if self.geometry.custom_joint().is_some() {
            return Err(error(
                "custom_joint_pose_required", &self.id,
                "this mode cannot preserve the custom joint; explicitly preview/export it or clear it",
            ));
        }
        Ok(())
    }

    pub(crate) fn require_no_saved_joint_pose(&self) -> Checked<()> {
        if self.geometry.joint_pose().is_some() {
            return Err(error(
                "saved_joint_pose_required",
                &self.id,
                "this mode would ignore the saved joint pose; explicitly preview/export it or clear it",
            ));
        }
        Ok(())
    }
}

impl Geometry {
    pub(crate) fn motion_layer(&self) -> Option<&rozz_motion::Layer> {
        if let Self::Human { motion, .. } = self {
            motion.as_deref()
        } else {
            None
        }
    }
    /// One non-destructive editor rotation; never matches a tilt, second
    /// modifier or terminal bend. Validate degree bounds through the normal
    /// modifier validation, retaining the original signed-zero angle bits.
    pub(crate) fn direct_or_yaw_leaf(&self) -> Option<(&Self, Option<Vec3>)> {
        match self {
            Self::Modified { source, modifiers } => match modifiers.as_slice() {
                [Modifier::Rotate { degrees }] if degrees.x == 0. && degrees.z == 0. => {
                    Some((source.as_ref(), Some(*degrees)))
                }
                _ => None,
            },
            direct => Some((direct, None)),
        }
    }

    pub(crate) fn is_double_sided_source(&self) -> bool {
        match self {
            Self::Mesh { normals, uv, .. }
            | Self::MeshPacked { normals, uv, .. }
            | Self::MeshCompact { normals, uv, .. } => !normals.is_empty() && uv.is_empty(),
            Self::MeshCompactRgb { normals, .. } => !normals.is_empty(),
            _ => false,
        }
    }

    fn is_sided_paint_source(&self) -> bool {
        matches!(
            self,
            Self::Mesh { positions, normals, uv, .. }
                | Self::MeshPacked { positions, normals, uv, .. }
                | Self::MeshCompact { positions, normals, uv, .. }
                | Self::MeshCompactUv { positions, normals, uv, .. }
                if !normals.is_empty() && normals.len() == positions.len() && uv.len() == positions.len()
        )
    }

    #[cfg(feature = "desktop")]
    pub(crate) fn static_material_shape(&self) -> Option<(usize, usize, usize)> {
        Some(match self {
            Self::Mesh {
                positions,
                indices,
                uv,
                ..
            }
            | Self::MeshPacked {
                positions,
                indices,
                uv,
                ..
            }
            | Self::MeshCompact {
                positions,
                indices,
                uv,
                ..
            }
            | Self::MeshCompactUv {
                positions,
                indices,
                uv,
                ..
            } => (positions.len(), indices.len(), uv.len()),
            Self::MeshCompactRgb {
                positions, indices, ..
            } => (positions.len(), indices.len(), 0),
            _ => return None,
        })
    }

    pub(crate) fn custom_joint(&self) -> Option<&CustomJoint> {
        if let Self::Human { custom_joint, .. } = self {
            custom_joint.as_deref()
        } else {
            None
        }
    }

    fn custom_joint_slot(&mut self) -> Checked<&mut Option<Box<CustomJoint>>> {
        if let Self::Human { custom_joint, .. } = self {
            Ok(custom_joint)
        } else {
            Err(error(
                "not_human",
                "id",
                "a custom joint requires a direct human object",
            ))
        }
    }

    fn named_custom_joint_slot(&mut self, id: &str) -> Checked<&mut Option<Box<CustomJoint>>> {
        let slot = self.custom_joint_slot()?;
        if slot.as_ref().is_none_or(|joint| joint.id != id) {
            return Err(error(
                "unknown_custom_joint",
                "joint_id",
                "this actor does not own that named custom joint",
            ));
        }
        Ok(slot)
    }

    pub(crate) fn joint_pose(&self) -> Option<&SavedJointPose> {
        if let Self::Human { joint_pose, .. } = self {
            joint_pose.as_deref()
        } else {
            None
        }
    }

    pub(crate) fn facial_form(&self) -> Option<FacialForm> {
        if let Self::Human { facial_form, .. } = self {
            (!facial_form.is_neutral()).then_some(*facial_form)
        } else {
            None
        }
    }

    pub(crate) fn point_bend(&self) -> Option<&PointBend> {
        if let Self::Human { point_bend, .. } = self {
            point_bend.as_ref()
        } else {
            None
        }
    }
    pub(crate) fn accepts_static_point_bend(&self) -> bool {
        matches!(self, Self::Modified { source, modifiers }
            if modifiers::static_bend_stack(source, modifiers))
    }

    /// Deliberately separate from the direct Human accessor: rig tools and
    /// other human-only editor actions must not acquire static owners.
    pub(crate) fn static_point_bend(&self) -> Option<&PointBend> {
        let Self::Modified { source, modifiers } = self else {
            return None;
        };
        if !modifiers::static_bend_stack(source, modifiers) {
            return None;
        }
        match modifiers.last()? {
            Modifier::LocalBend { controller } => Some(controller),
            _ => None,
        }
    }

    #[cfg(feature = "desktop")]
    pub(crate) fn static_bend_anchor_mut(&mut self, id: &str) -> Option<&mut Vec3> {
        let Self::Modified { source, modifiers } = self else {
            return None;
        };
        if !modifiers::static_bend_stack(source, modifiers) {
            return None;
        }
        match modifiers.last_mut()? {
            Modifier::LocalBend { controller } if controller.id == id => {
                Some(&mut controller.anchor_m)
            }
            _ => None,
        }
    }

    #[cfg(feature = "desktop")]
    pub(crate) fn static_bend_triangle(
        &self,
        rendered: &Mesh,
        triangle: usize,
        origin: Vec3,
    ) -> Option<[Vec3; 3]> {
        // Native Pick edits an existing controller, not a bare affine prefix.
        self.static_point_bend()?;
        self.static_affine_surface_triangle(rendered, triangle, origin)
    }

    /// Reconstruct only the picked post-affine triangle before any terminal
    /// bend. Exact displayed position bits witness provenance of the slot.
    pub(crate) fn static_affine_surface_triangle(
        &self,
        rendered: &Mesh,
        triangle: usize,
        origin: Vec3,
    ) -> Option<[Vec3; 3]> {
        if !self.accepts_static_point_bend() {
            return None;
        }
        let Self::Modified { source, modifiers } = self else {
            return None;
        };
        let Self::Mesh {
            positions, indices, ..
        } = source.as_ref()
        else {
            return None;
        };
        if rendered.vertices.len() != positions.len() || rendered.indices.len() != indices.len() {
            return None;
        }
        let at = triangle.checked_mul(3)?;
        let range = at..at.checked_add(3)?;
        let &[a, b, c] = indices.get(range.clone())? else {
            return None;
        };
        if rendered.indices.get(range) != Some([a, b, c].as_slice()) {
            return None;
        }
        let ids = [a, b, c].map(|id| id as usize);
        let [a, b, c] = ids.map(|i| positions.get(i));
        let local = modifiers::affine_only_triangle(modifiers.first()?, [*a?, *b?, *c?])?;
        let kernel = self.static_point_bend().and_then(PointBend::kernel);
        for (p, i) in local.into_iter().zip(ids) {
            // The bend's position evaluation is independent of the normal.
            let mut vertex = Vertex {
                position: p,
                normal: Vec3::Y,
            };
            if let Some(k) = &kernel {
                k.apply(p, Vec3::ZERO, &mut vertex);
            }
            let stage = (vertex.position + origin).to_array().map(f32::to_bits);
            let shown = rendered.vertices[i].position.to_array().map(f32::to_bits);
            if stage != shown {
                return None;
            }
        }
        Some(local)
    }

    fn set_point_bend(&mut self, controller: PointBend) -> Checked<()> {
        let name = |old: &PointBend| {
            if old.id != controller.id {
                Err(error(
                    "point_bend_conflict",
                    "controller.id",
                    "clear the existing named controller first",
                ))
            } else {
                Ok(())
            }
        };
        match self {
            Self::Human { point_bend, .. } => {
                if let Some(old) = point_bend {
                    name(old)?;
                }
                *point_bend = Some(controller);
            }
            Self::Modified { source, modifiers }
                if modifiers::static_bend_stack(source, modifiers) =>
            {
                if let Some(Modifier::LocalBend { controller: old }) = modifiers.last_mut() {
                    name(old)?;
                    **old = controller;
                } else {
                    modifiers.push(Modifier::LocalBend {
                        controller: Box::new(controller),
                    });
                }
            }
            _ => return Err(Self::unsupported_bend()),
        }
        Ok(())
    }

    fn clear_point_bend(&mut self, id: &str) -> Checked<()> {
        let unknown = || {
            error(
                "unknown_point_bend",
                "controller_id",
                "this actor does not own that controller",
            )
        };
        match self {
            Self::Human { point_bend, .. } => {
                if point_bend.as_ref().is_none_or(|b| b.id != id) {
                    return Err(unknown());
                }
                *point_bend = None;
            }
            Self::Modified { source, modifiers }
                if modifiers::static_bend_stack(source, modifiers) =>
            {
                if !matches!(modifiers.last(), Some(Modifier::LocalBend { controller }) if controller.id == id)
                {
                    return Err(unknown());
                }
                modifiers.pop();
            }
            _ => return Err(Self::unsupported_bend()),
        }
        Ok(())
    }

    /// A native history step may remove or restore exactly one terminal
    /// static bend. Reuse the same operation and scope as the command writer.
    #[cfg(feature = "desktop")]
    pub(crate) fn swap_static_point_bend(
        &mut self,
        expected: Option<&PointBend>,
        replacement: Option<PointBend>,
    ) -> Checked<Option<PointBend>> {
        if !self.accepts_static_point_bend() {
            return Err(Self::unsupported_bend());
        }
        let previous = self.static_point_bend();
        if previous != expected {
            return Err(error(
                "unknown_point_bend",
                "controller_id",
                "the static bend changed",
            ));
        }
        let previous = previous.cloned();
        if let Some(next) = replacement {
            self.set_point_bend(next)?;
        } else if let Some(old) = &previous {
            self.clear_point_bend(&old.id)?;
        }
        Ok(previous)
    }

    fn unsupported_bend() -> SceneError {
        error("not_human", "id", "point bends require a direct human or an indexed Mesh with one Rotate or nonuniform Scale")
    }

    fn mesh_upper_bound(&self) -> usize {
        match self {
            Self::Island { .. } => 7,
            Self::Human {
                facial_form,
                motion,
                ..
            } => {
                crate::character::face_palette_budget(*facial_form).1
                    + motion.as_ref().map_or(0, |l| l.followers.len())
            }
            Self::Terrain(t) => t.mesh_count(),
            Self::Modified { source, .. } => source.mesh_upper_bound(),
            _ => 1,
        }
    }
}

impl Placement {
    pub(crate) fn tessellate(
        &self,
        g: &Geometry,
        meshes: &mut Vec<Mesh>,
        path: &str,
        camera: &Camera,
        cache: &mut TerrainCache,
    ) -> Checked<()> {
        match g {
            Geometry::Terrain(t) => t.generate(self, camera, cache, meshes),
            Geometry::Creature(recipe) => meshes.push(recipe.mesh(self, path)?),

            Geometry::Csg {
                base,
                operations,
                resolution,
            } => {
                meshes.push(
                    csg::Grid::new(self, *base, operations, *resolution, path)?.mesh(self, path)?,
                );
            }

            Geometry::Human {
                height,
                build,
                shoulder_width,
                age,
                point_bend,
                ..
            } => {
                if let Some(form) = g.facial_form() {
                    meshes.push(crate::character::generate_facial(
                        self,
                        form,
                        [*height, *build, *shoulder_width, *age],
                        path,
                    )?);
                } else {
                    meshes.push(crate::character::generate_controlled(
                        self,
                        *height,
                        *build,
                        *shoulder_width,
                        *age,
                        point_bend.as_ref(),
                    ));
                }
                crate::rig::append_static_followers(
                    self,
                    g,
                    meshes.last_mut().expect("body was emitted"),
                );
            }

            Geometry::Modified { source, modifiers } => {
                if let Some((positions, indices)) = modifiers::loop_inputs(source, modifiers, path)?
                {
                    meshes.push(loop_subdivision::build(self, positions, indices, path)?);
                    return Ok(());
                }
                let local = Self {
                    position: Vec3::ZERO,
                    ..*self
                };
                let first = meshes.len();
                local.tessellate(source, meshes, &format!("{path}.source"), camera, cache)?;
                modifiers::apply(&mut meshes[first..], modifiers, self.position, path)?;
            }
            g @ (Geometry::Cylinder { .. }
            | Geometry::Cone { .. }
            | Geometry::Capsule { .. }
            | Geometry::Torus { .. }
            | Geometry::Lathe { .. }) => meshes.push(radial::generate(self, g)),
            Geometry::Box { size } => meshes.push(cuboid(self, *size)),
            Geometry::Sphere { radius, segments } => meshes.push(sphere(self, *radius, *segments)),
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
            } => meshes.push(static_mesh(self, positions, indices, normals, uv, path)?),
            Geometry::MeshCompactRgb {
                positions,
                indices,
                normals,
                rgb,
            } => {
                let mut mesh = static_mesh(self, positions, indices, normals, &[], path)?;
                mesh.vertex_rgb = Some(rgb.clone());
                meshes.push(mesh);
            }
            g @ Geometry::Island { .. } => island(self, g, meshes, path)?,
            Geometry::Water {
                size,
                resolution,
                amplitude,
            } => {
                meshes.push(water(self, *size, *resolution, *amplitude)?);
            }
            Geometry::Sdf(spec) => {
                meshes.push(spec.generate(self, path)?);
            }
        }

        Ok(())
    }
}

fn check_version(version: u32) -> Checked<()> {
    if version != VERSION {
        return Err(error(
            "unsupported_version",
            "version",
            "only version 1 is supported",
        ));
    }
    Ok(())
}

fn range(v: f32, min: f32, max: f32, path: &str) -> Checked<()> {
    if !(min..=max).contains(&v) {
        return Err(error(
            "invalid_range",
            path,
            format!("expected {min}..={max}"),
        ));
    }
    Ok(())
}

fn coords(v: Vec3, path: &str) -> Checked<()> {
    if !v.is_finite() || v.abs().max_element() > 8192.0 {
        return Err(error(
            "invalid_range",
            path,
            "expected three coordinates in -8192..=8192",
        ));
    }
    Ok(())
}

fn color(c: Vec3, path: &str) -> Checked<()> {
    if !c.is_finite() || c.min_element() < 0. || c.max_element() > 1. {
        return Err(error(
            "invalid_color",
            path,
            "linear RGB components must be in 0..=1",
        ));
    }
    Ok(())
}

fn count(v: u32, lo: u32, hi: u32, path: &str) -> Checked<usize> {
    if !(lo..=hi).contains(&v) {
        return Err(error(
            "invalid_range",
            path,
            format!("expected {lo}..={hi}"),
        ));
    }
    Ok(v as usize)
}

impl Placement {
    fn check_precision(&self, extent: f32, feature: f32, path: &str) -> Checked<()> {
        let rounding = (self.position.abs().max_element() + extent) * f32::EPSILON;
        if feature < 4. * rounding {
            return Err(error("insufficient_precision",path,
                "detail too small at this world position; enlarge the object, reduce detail or move nearer the origin"));
        }
        Ok(())
    }

    /// Upper bounds include split vertices along material boundaries.
    fn budget(&self, g: &Geometry, path: &str) -> Checked<(usize, usize)> {
        match g {
            Geometry::Terrain(t) => t.budget(self, path),
            Geometry::Creature(recipe) => recipe.budget(self.position, path),

            Geometry::Csg {
                base,
                operations,
                resolution,
            } => Ok(csg::Grid::new(self, *base, operations, *resolution, path)?.budget()),

            Geometry::Human {
                height,
                build,
                shoulder_width,
                age,
                point_bend,
                joint_pose,
                custom_joint,
                facial_form,
                motion,
            } => {
                let follower_count = if let Some(layer) = motion {
                    layer
                        .check()
                        .map_err(|why| error("invalid_motion", &format!("{path}.motion"), why))?;
                    if joint_pose.is_some() || point_bend.is_some() || custom_joint.is_some() {
                        return Err(error("motion_scope", &format!("{path}.motion"), "clear the manual pose, custom joint or static bend before authoring a motion layer"));
                    }
                    if !facial_form.is_neutral()
                        && !matches!(layer.clip, rozz_motion::Base::Walk | rozz_motion::Base::Run)
                    {
                        return Err(error(
                            "motion_scope",
                            &format!("{path}.motion.clip"),
                            "authored face forms support Walk and Run",
                        ));
                    }
                    layer.followers.len()
                } else {
                    0
                };
                if !facial_form.is_neutral() {
                    facial_form.validate_scope(
                        [*height, *build, *shoulder_width, *age],
                        self.position,
                        point_bend.is_some()
                            || joint_pose.is_some()
                            || custom_joint
                                .as_ref()
                                .is_some_and(|j| !j.is_universal_leaf()),
                        &format!("{path}.facial_form"),
                    )?;
                }
                if let Some(joint) = custom_joint {
                    let joint_path = format!("{path}.custom_joint");
                    if point_bend.is_some() || joint_pose.is_some() {
                        return Err(error(
                            "custom_joint_conflict", &joint_path,
                            "a custom joint cannot coexist with a point bend or saved joint pose on the actor",
                        ));
                    }
                    joint.validate(&joint_path)?;
                }
                if let Some(pose) = joint_pose {
                    let pose_path = format!("{path}.joint_pose");
                    if point_bend.is_some() {
                        return Err(error(
                            "joint_pose_conflict",
                            &pose_path,
                            "clear the point bend or saved joint pose before authoring the other",
                        ));
                    }
                    pose.validate(&pose_path)?;
                }
                if let Some(b) = point_bend {
                    b.validate(&format!("{path}.point_bend"))?;
                }
                range(*height, 0.9, 2.35, &format!("{path}.height"))?;
                range(*build, -1., 1., &format!("{path}.build"))?;
                range(*shoulder_width, -1., 1., &format!("{path}.shoulder_width"))?;
                range(*age, 18., 80., &format!("{path}.age"))?;
                self.check_precision(*height, *height / 500., path)?;
                Ok((
                    crate::character::face_palette_budget(*facial_form).0
                        + follower_count * rozz_motion::STRAND_VERTICES,
                    crate::character::budget().1
                        + crate::character::detail_triangles(*facial_form)
                        + crate::character::hair_clip_extra_triangles(*facial_form)
                        + crate::character::hair_locks_triangles(*facial_form)
                        + crate::character::eye_triangles(*facial_form)
                        + crate::character::clothing_triangles(*facial_form)
                        + follower_count * rozz_motion::STRAND_TRIANGLES,
                ))
            }

            Geometry::Modified { source, modifiers } => {
                if let Some((positions, indices)) = modifiers::loop_inputs(source, modifiers, path)?
                {
                    return loop_subdivision::bounds(positions, indices, path);
                }
                if source.motion_layer().is_some() {
                    return Err(error(
                        "motion_scope",
                        path,
                        "a human with motion tracks must remain direct",
                    ));
                }
                if matches!(source.as_ref(), Geometry::Creature(_)) {
                    return Err(error("creature_scope", path,
                        "a procedural creature must remain direct to retain its native anatomical recipe and rig"));
                }
                if source.facial_form().is_some() {
                    return Err(error(
                        "facial_form_scope",
                        path,
                        "a face form requires a direct canonical human, not a modifier source",
                    ));
                }
                if source.custom_joint().is_some() {
                    return Err(error(
                        "custom_joint_conflict",
                        path,
                        "a custom joint requires a direct human, not a modifier source",
                    ));
                }
                if source.joint_pose().is_some() {
                    return Err(error(
                        "joint_pose_conflict",
                        path,
                        "a saved joint pose requires a direct human, not a modifier source",
                    ));
                }
                if source.point_bend().is_some() {
                    return Err(error(
                        "invalid_point_bend",
                        path,
                        "point bends require a direct human, not a modifier source",
                    ));
                }
                if matches!(&**source, Geometry::Modified { .. }) {
                    return Err(error(
                        "invalid_modifier",
                        path,
                        "use one modifier stack, not nested stacks",
                    ));
                }
                if matches!(&**source, Geometry::Terrain(_)) {
                    return Err(error(
                        "invalid_modifier",
                        path,
                        "modifier stacks cannot deform stitched terrain chunks",
                    ));
                }
                modifiers::validate(source, modifiers, path)?;
                Self {
                    position: Vec3::ZERO,
                    ..*self
                }
                .budget(source, &format!("{path}.source"))
            }
            g @ (Geometry::Cylinder { .. }
            | Geometry::Cone { .. }
            | Geometry::Capsule { .. }
            | Geometry::Torus { .. }
            | Geometry::Lathe { .. }) => radial::budget(self, g, path),
            Geometry::Box { size } => {
                for v in size.to_array() {
                    range(v, 0.01, 8192., &format!("{path}.size"))?;
                }
                Ok((24, 12))
            }
            Geometry::Sphere { radius, segments } => {
                range(*radius, 0.01, 8192., &format!("{path}.radius"))?;
                let n = count(*segments, 8, 128, &format!("{path}.segments"))?;
                // Near the poles, neighbouring meridians can quantize to the
                // same world-space f32 even for an otherwise legal radius.
                let pi = std::f32::consts::PI;
                let chord = 2. * radius * (pi / n as f32).sin() * (pi / (n / 2) as f32).sin();
                self.check_precision(*radius, chord, path)?;
                Ok((2 + n * (n / 2 - 1), 2 * n * (n / 2 - 1)))
            }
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
            } => {
                if positions.len() > MAX_VERTICES || indices.len() > 3 * MAX_TRIANGLES {
                    return Err(error("budget_exceeded", path, "mesh exceeds scene budgets"));
                }
                if matches!(g, Geometry::MeshCompactUv { .. }) && uv.is_empty() {
                    return Err(error(
                        "invalid_mesh",
                        &format!("{path}.uv"),
                        "expected finite UV pairs parallel to positions",
                    ));
                }
                static_mesh(self, positions, indices, normals, uv, path)?;
                Ok((positions.len(), indices.len() / 3))
            }
            Geometry::MeshCompactRgb {
                positions,
                indices,
                normals,
                rgb,
            } => {
                if positions.len() > packed_rgb::MAX_ROWS || indices.len() > 3 * MAX_TRIANGLES {
                    return Err(error(
                        "vertex_color_budget",
                        path,
                        "mesh exceeds vertex RGB or indexed triangle limits",
                    ));
                }
                if rgb.len() != positions.len()
                    || normals.len() != positions.len()
                    || rgb.iter().any(|&value| !packed_rgb::valid(value))
                {
                    return Err(error("invalid_vertex_color", path, "expected finite linear RGB in [0,1] and authored normals parallel to positions"));
                }
                static_mesh(self, positions, indices, normals, &[], path)?;
                Ok((positions.len(), indices.len() / 3))
            }
            Geometry::Island {
                size,
                height,
                resolution,
                palms,
                thermal_erosion,
                hydraulic_erosion,
                biome,
                ..
            } => {
                range(*size, 1., 8192., &format!("{path}.size"))?;
                range(*height, 0.01, 4096., &format!("{path}.height"))?;
                let n = count(*resolution, 8, 240, &format!("{path}.resolution"))?;
                let p = count(*palms, 0, 64, &format!("{path}.palms"))?;
                if let Some(profile) = thermal_erosion {
                    profile.validate(*resolution, path)?;
                    self.check_precision(
                        size.max(*height),
                        *size / *resolution as f32,
                        &format!("{path}.thermal_erosion"),
                    )?;
                }
                if let Some(hydro) = hydraulic_erosion {
                    hydro.validate(*resolution, path)?;
                    self.check_precision(
                        size.max(*height),
                        *size / *resolution as f32,
                        &format!("{path}.hydraulic_erosion"),
                    )?;
                }
                if let Some(biome) = biome {
                    biome.validate(path)?;
                }
                if p > 0 {
                    // Smallest frond cross-section, including the shortest palm.
                    self.check_precision(size.max(*height), 0.0004 * size, path)?;
                }
                Ok((
                    4 * (n + 1) * (n + 1) + p * PALM_VERTICES,
                    2 * n * n + p * PALM_TRIANGLES,
                ))
            }
            Geometry::Water {
                size,
                resolution,
                amplitude,
            } => {
                range(*size, 1., 8192., &format!("{path}.size"))?;
                range(*amplitude, 0., *size * 0.05, &format!("{path}.amplitude"))?;
                let n = count(*resolution, 1, 480, &format!("{path}.resolution"))?;
                Ok(((n + 1) * (n + 1), 2 * n * n))
            }
            Geometry::Sdf(spec) => spec.budget(path),
        }
    }
}

impl Mesh {
    fn with_capacity(material: Material, vertices: usize, triangles: usize) -> Self {
        Self {
            material,
            double_sided: false,
            vertex_rgb: None,
            normal_paint: None,
            metallic_roughness: None,
            paint: None,
            uv: Vec::new(),
            vertices: Vec::with_capacity(vertices),
            indices: Vec::with_capacity(triangles * 3),
        }
    }

    fn push(&mut self, position: Vec3, normal: Vec3) -> u32 {
        let i = self.vertices.len() as u32;
        self.vertices.push(Vertex { position, normal });
        i
    }

    fn quad(&mut self, a: u32, b: u32, c: u32, d: u32) {
        self.indices.extend_from_slice(&[a, b, c, a, c, d]);
    }

    fn smooth_normals(&mut self, path: &str) -> Checked<()> {
        for (i, f) in self.indices.as_chunks::<3>().0.iter().enumerate() {
            let [a, b, c] = f.map(|k| k as usize);
            if a >= self.vertices.len() || b >= self.vertices.len() || c >= self.vertices.len() {
                return Err(error(
                    "invalid_mesh",
                    &format!("{path}.indices[{}]", i * 3),
                    "vertex index out of bounds",
                ));
            }
            let p = self.vertices[a].position;
            let n = (self.vertices[b].position - p).cross(self.vertices[c].position - p);
            if n.length_squared() < 1e-24 {
                return Err(error(
                    "invalid_mesh",
                    &format!("{path}.indices[{}]", i * 3),
                    "degenerate triangle",
                ));
            }
            self.vertices[a].normal += n;
            self.vertices[b].normal += n;
            self.vertices[c].normal += n;
        }
        for (i, v) in self.vertices.iter_mut().enumerate() {
            v.normal = v.normal.try_normalize().ok_or_else(|| {
                error(
                    "invalid_mesh",
                    &format!("{path}.positions[{i}]"),
                    "unreferenced vertex or cancelling face normals",
                )
            })?;
        }
        Ok(())
    }
}

pub(crate) fn static_mesh(
    o: &Placement,
    positions: &[Vec3],
    indices: &[u32],
    normals: &[Vec3],
    uv: &[Vec2],
    path: &str,
) -> Checked<Mesh> {
    if positions.len() < 3 || indices.is_empty() || !indices.len().is_multiple_of(3) {
        return Err(error(
            "invalid_mesh",
            path,
            "expected at least one complete indexed triangle",
        ));
    }
    let mut mesh = Mesh::with_capacity(o.material, positions.len(), indices.len() / 3);
    for (i, &p) in positions.iter().enumerate() {
        if !p.is_finite() || p.abs().max_element() > 8192. {
            return Err(error(
                "invalid_range",
                &format!("{path}.positions[{i}]"),
                "mesh position outside -8192..=8192",
            ));
        }
        mesh.push(o.position + p, Vec3::ZERO);
    }
    mesh.indices.extend_from_slice(indices);
    // Keep the existing topology checks even when incoming shading is authored.
    mesh.smooth_normals(path)?;
    if !normals.is_empty() {
        if normals.len() != positions.len() {
            return Err(error(
                "invalid_mesh",
                &format!("{path}.normals"),
                "expected one authored normal per position",
            ));
        }
        for (i, (vertex, &normal)) in mesh.vertices.iter_mut().zip(normals).enumerate() {
            if !normal.is_normalized() {
                return Err(error(
                    "invalid_mesh",
                    &format!("{path}.normals[{i}]"),
                    "expected a finite unit vector",
                ));
            }
            vertex.normal = normal;
        }
    }
    if !uv.is_empty() {
        if uv.len() != positions.len() || uv.iter().any(|v| !v.is_finite()) {
            return Err(error(
                "invalid_mesh",
                &format!("{path}.uv"),
                "expected finite UV pairs parallel to positions",
            ));
        }
        mesh.uv.extend_from_slice(uv);
    }
    #[cfg(all(test, feature = "desktop", target_os = "linux", target_arch = "x86_64"))]
    crate::indexed_tiles::view::geometry_backings(
        0,
        1,
        2,
        mesh.vertices.capacity() * size_of::<Vertex>() + mesh.indices.capacity() * size_of::<u32>(),
        mesh.vertices.len() * size_of::<Vertex>() + mesh.indices.len() * size_of::<u32>(),
        mesh.indices.len() * size_of::<u32>(),
    );
    Ok(mesh)
}

fn cuboid(o: &Placement, size: Vec3) -> Mesh {
    let mut mesh = Mesh::with_capacity(o.material, 24, 12);
    let (x, y, z) = (Vec3::X, Vec3::Y, Vec3::Z);
    for (n, u, v) in [
        (x, y, z),
        (-x, z, y),
        (y, z, x),
        (-y, x, z),
        (z, x, y),
        (-z, y, x),
    ] {
        let base = mesh.vertices.len() as u32;
        for p in [n - u - v, n + u - v, n + u + v, n - u + v] {
            mesh.push(o.position + p * (size * 0.5), n);
        }
        mesh.quad(base, base + 1, base + 2, base + 3);
    }
    mesh
}

// Unique poles and modular longitude indices avoid collapsed pole triangles
// and duplicated seam vertices.
fn sphere(o: &Placement, radius: f32, n: u32) -> Mesh {
    use std::f32::consts::{PI, TAU};
    let rings = n / 2 - 1;
    let count = (n * rings) as usize;
    let mut mesh = Mesh::with_capacity(o.material, count + 2, count * 2);
    let north = mesh.push(o.position + Vec3::Y * radius, Vec3::Y);
    for i in 1..=rings {
        let (r, y) = (PI * i as f32 / (rings + 1) as f32).sin_cos();
        for j in 0..n {
            let (z, x) = (TAU * j as f32 / n as f32).sin_cos();
            let normal = Vec3::new(x * r, y, z * r);
            mesh.push(o.position + normal * radius, normal);
        }
    }
    let south = mesh.push(o.position - Vec3::Y * radius, -Vec3::Y);
    for j in 0..n {
        let (mut a, mut b) = (1 + j, 1 + (j + 1) % n);
        mesh.indices.extend_from_slice(&[north, b, a]);
        for _ in 1..rings {
            mesh.quad(a, b, b + n, a + n);
            a += n;
            b += n;
        }
        mesh.indices.extend_from_slice(&[south, a, b]);
    }
    mesh
}

fn grid_axis(i: u32, n: u32) -> f32 {
    2.0 * (i as f32 / n as f32) - 1.0
}

// A grid has (n+1)^2 shared vertices, two triangles per cell. Normals are
// accumulated on the connected topology, before partitioning it by material.
fn grid(o: &Placement, size: f32, n: u32, height: impl Fn(f32, f32) -> f32) -> Checked<Mesh> {
    let stride = n + 1;
    let mut mesh =
        Mesh::with_capacity(o.material, (stride * stride) as usize, (2 * n * n) as usize);
    for iz in 0..=n {
        let z = grid_axis(iz, n);
        for ix in 0..=n {
            let x = grid_axis(ix, n);
            let position = Vec3::new(x * size * 0.5, height(x, z), z * size * 0.5);
            mesh.push(o.position + position, Vec3::ZERO);
            if iz < n && ix < n {
                let a = iz * stride + ix;
                mesh.indices.extend_from_slice(&[
                    a,
                    a + stride,
                    a + 1,
                    a + 1,
                    a + stride,
                    a + stride + 1,
                ]);
            }
        }
    }
    // XZ cells stay non-degenerate within validated world/grid limits.
    mesh.smooth_normals("grid")?;
    Ok(mesh)
}

fn water(o: &Placement, size: f32, n: u32, amplitude: f32) -> Checked<Mesh> {
    let frequency = (0.35 * n as f32).min(53.);
    grid(o, size, n, |x, z| {
        let (u, v) = (frequency * x, frequency * z);
        let warp = noise(77, 0.44 * u, 0.51 * v);
        amplitude
            * (0.33 * (0.52 * u + v + 1.7 * warp).sin()
                + 0.27 * (u - 0.31 * v + 0.8).sin()
                + 0.17 * (0.37 * u + 1.87 * v + 1.1).sin()
                + 0.23 * noise(29, 1.25 * u, 1.25 * v))
    })
}

// Stateless hash: no global RNG state; the same lattice coordinate, seed and
// octave are independent of evaluation order, including negative coordinates.
fn random(seed: u32, x: i32, z: i32) -> f32 {
    let mut v = seed ^ (x as u32).wrapping_mul(0x9e37_79b9) ^ (z as u32).wrapping_mul(0x85eb_ca6b);
    v = (v ^ (v >> 16)).wrapping_mul(0x7feb_352d);
    v = (v ^ (v >> 15)).wrapping_mul(0x846c_a68b);
    ((v ^ (v >> 16)) >> 8) as f32 * (1.0 / 16_777_216.)
}

fn smooth(t: f32) -> f32 {
    let t = t.clamp(0., 1.);
    t * t * (3. - 2. * t)
}

fn noise(seed: u32, x: f32, z: f32) -> f32 {
    let (ix, iz) = (x.floor() as i32, z.floor() as i32);
    let (tx, tz) = (smooth(x - ix as f32), smooth(z - iz as f32));
    let row = |r| {
        let a = random(seed, ix, r);
        a + tx * (random(seed, ix + 1, r) - a)
    };
    let a = row(iz);
    2. * (a + tz * (row(iz + 1) - a)) - 1.
}

fn relief(seed: u32, x: f32, z: f32) -> f32 {
    // Warp the coastline first. The two oblique summits lie on a common
    // shoulder, with short ridges that taper into a gently sloped beach.
    let (a, b) = (0.80 * x + 0.60 * z, 0.80 * z - 0.60 * x);
    let u = x + 0.09 * noise(seed, 3.2 * a, 3.2 * b);
    let v = z + 0.09 * noise(seed ^ 1, 3.2 * a, 3.2 * b);
    let radius = ((u / 0.91).powi(2) + (v / 0.73).powi(2)).sqrt();
    let coast = (1. - radius
        + 0.14 * noise(seed ^ 2, 4. * u, 4. * v)
        + 0.045 * noise(seed ^ 3, 12. * u, 12. * v))
    .min(3.5 * (0.94 - x.abs().max(z.abs())));
    if coast <= 0. {
        return 0.29 * coast;
    }
    let peak = |cx: f32, cz: f32, width: f32| {
        (1. - ((u - cx).powi(2) + (v - cz).powi(2)).sqrt() / width).max(0.)
    };
    let summit = peak(-0.19, -0.09, 0.57).max(0.78 * peak(0.27, -0.14, 0.42));
    let mut ridge = 0.;
    let mut weight = 0.54;
    let (mut a, mut b) = (u * 4.4, v * 4.4);
    for octave in 0..5 {
        let n = noise(seed ^ (octave + 19), a, b);
        ridge += weight * (1. - n.abs()).powi(2);
        // Rotate successive octaves to break grid alignment.
        (a, b) = (1.65 * a - 1.23 * b, 1.23 * a + 1.65 * b);
        weight *= 0.50;
    }
    let foothills = smooth((coast - 0.125) * 3.7);
    (0.29 * coast + foothills * (0.57 * summit + 0.36 * ridge - 0.08)).min(1.)
}

fn island(o: &Placement, geometry: &Geometry, meshes: &mut Vec<Mesh>, path: &str) -> Checked<()> {
    let Geometry::Island {
        seed,
        size,
        height,
        resolution: n,
        palms,
        biome,
        ..
    } = *geometry
    else {
        unreachable!("Island tessellator is only dispatched for Island");
    };
    let terrain = if let Some(heights) = island_world::heights(o.position, geometry, path)? {
        let stride = n as usize + 1;
        grid(o, size, n, |x, z| {
            let ix = island_erosion::sample_index(x, n);
            let iz = island_erosion::sample_index(z, n);
            heights[iz * stride + ix] as f32
        })?
    } else {
        grid(o, size, n, |x, z| height * relief(seed, x, z))?
    };
    let m = o.material;
    // Grass is the supplied linear base color; nearby biomes inherit a tint.
    let palette = [
        m.base_color.lerp(Vec3::new(0.82, 0.64, 0.35), 0.87),
        m.base_color.lerp(Vec3::new(0.55, 0.52, 0.22), 0.23),
        m.base_color * Vec3::new(0.82, 0.83, 0.79),
        m.base_color.lerp(Vec3::new(0.20, 0.16, 0.13), 0.71),
    ];
    let palette = biome.map_or(palette, |climate| climate.palette(m.base_color));
    let mut zones =
        palette.map(|base_color| Mesh::with_capacity(Material { base_color, ..m }, 0, 0));
    let mut remap = vec![[u32::MAX; 4]; terrain.vertices.len()];
    if let Some(climate) = biome {
        for f in terrain.indices.as_chunks::<3>().0 {
            let [a, b, c] = f.map(|j| terrain.vertices[j as usize]);
            let elevation = ((a.position.y - o.position.y)
                + (b.position.y - o.position.y)
                + (c.position.y - o.position.y))
                / (3. * height);
            let slope = (a.normal.y + b.normal.y + c.normal.y) / 3.;
            let centroid =
                ((a.position - o.position) + (b.position - o.position) + (c.position - o.position))
                    / 3.;
            let zone = climate.zone(elevation, slope, seed, centroid, size);
            let batch = &mut zones[zone];
            for &j in f {
                let slot = &mut remap[j as usize][zone];
                if *slot == u32::MAX {
                    *slot = batch.vertices.len() as u32;
                    batch.vertices.push(terrain.vertices[j as usize]);
                }
                batch.indices.push(*slot);
            }
        }
    } else {
        island_clip::split_island_smooth(&terrain, &mut zones, &mut remap, o.position.y, height);
    }
    meshes.extend(zones.into_iter().filter(|m| !m.indices.is_empty()));
    if palms > 0 {
        meshes.extend(grove(o, seed, size, height, n, palms, &terrain));
    }
    Ok(())
}

// Sample the very same triangle split used by grid(), not the continuous
// terrain function. Roots stay seated when tessellation is changed.
fn surface(terrain: &Mesh, n: u32, x: f32, z: f32) -> Vec3 {
    let u = (x + 1.) * 0.5 * n as f32;
    let v = (z + 1.) * 0.5 * n as f32;
    let i = (u as u32).min(n - 1);
    let k = (v as u32).min(n - 1);
    let (s, t) = (u - i as f32, v - k as f32);
    let at = |dx: u32, dz: u32| terrain.vertices[((k + dz) * (n + 1) + i + dx) as usize].position;
    if s + t <= 1. {
        at(0, 0) * (1. - s - t) + at(1, 0) * s + at(0, 1) * t
    } else {
        at(1, 1) * (s + t - 1.) + at(1, 0) * (1. - t) + at(0, 1) * (1. - s)
    }
}

// Each tree is a tapered curved hexagonal trunk plus eight closed, arched
// fronds with diamond sections. Both include two cap vertices per sweep.
const PALM_VERTICES: usize = 6 * 6 + 2 + 8 * (5 * 4 + 2);
const PALM_TRIANGLES: usize = 2 * 6 * 6 + 8 * 2 * 5 * 4;

fn sweep(
    mesh: &mut Mesh,
    sides: u32,
    rings: u32,
    start: Vec3,
    end: Vec3,
    section: impl Fn(u32) -> (Vec3, Vec3, Vec3),
) {
    let (_, u, v) = section(0);
    let base = mesh.push(start, -u.cross(v).normalize());
    for k in 0..rings {
        let (center, u, v) = section(k);
        for j in 0..sides {
            let (s, c) = (std::f32::consts::TAU * j as f32 / sides as f32).sin_cos();
            // The fronds have a thin diamond-shaped section. Summing adjacent
            // triangle areas biases their side normals towards the diagonal
            // used to split each quad; instead use the section's gradient.
            let normal = (u * (c / u.length_squared()) + v * (s / v.length_squared())).normalize();
            mesh.push(center + u * c + v * s, normal);
        }
    }
    let (_, u, v) = section(rings - 1);
    let tip = mesh.push(end, u.cross(v).normalize());
    for j in 0..sides {
        let (mut a, mut b) = (base + 1 + j, base + 1 + (j + 1) % sides);
        mesh.indices.extend_from_slice(&[base, b, a]);
        for _ in 1..rings {
            mesh.quad(a, b, b + sides, a + sides);
            a += sides;
            b += sides;
        }
        mesh.indices.extend_from_slice(&[tip, a, b]);
    }
}

fn palm(batches: &mut [Mesh; 3], root: Vec3, h: f32, seed: u32) {
    let angle = std::f32::consts::TAU * random(seed, 0, 0);
    let (s, c) = angle.sin_cos();
    let lean = Vec3::new(c, 0., s) * (0.12 + 0.14 * random(seed, 1, 0));
    let stem = |t: f32| root + (Vec3::Y * t + lean * t * (1.7 - 0.7 * t)) * h;
    let crown = stem(1.);
    sweep(&mut batches[0], 6, 6, root, crown, |k| {
        let t = k as f32 / 5.;
        let radius = h * (0.029 - 0.014 * t);
        (stem(t), Vec3::X * radius, -Vec3::Z * radius)
    });
    for i in 0..8 {
        let (s, c) = (angle + 2.399_963 * i as f32).sin_cos();
        let dir = Vec3::new(c, 0., s);
        let right = Vec3::Y.cross(dir);
        let length = 0.36 + 0.24 * random(seed, i, 1);
        let lift = 0.39 + 0.36 * random(seed, i, 2);
        let midrib =
            |t: f32| crown + h * (dir * (length * t) + Vec3::Y * (lift * t - 0.69 * t * t));
        sweep(
            &mut batches[1 + (i % 2) as usize],
            4,
            5,
            crown,
            midrib(1.),
            |k| {
                let t = (k as f32 + 0.3) * 0.19;
                let tangent = dir * length + Vec3::Y * (lift - 1.38 * t);
                let up = tangent.normalize().cross(right);
                let width = h * (0.021 + 0.051 * (std::f32::consts::PI * t).sin());
                (midrib(t), right * width, up * (0.23 * width))
            },
        );
    }
}

fn grove(
    o: &Placement,
    seed: u32,
    size: f32,
    height: f32,
    n: u32,
    count: u32,
    terrain: &Mesh,
) -> [Mesh; 3] {
    let mut foliage = [
        Vec3::new(0.26, 0.12, 0.049),
        o.material.base_color * Vec3::new(0.57, 0.68, 0.55),
        o.material
            .base_color
            .lerp(Vec3::new(0.25, 0.46, 0.024), 0.42),
    ]
    .map(|base_color| {
        Mesh::with_capacity(
            Material {
                base_color,
                ..o.material
            },
            0,
            0,
        )
    });
    for i in 0..count as i32 {
        // Three-tree clusters around the coastline, with independent size,
        // crown and root elevation per tree. Search outwards from high ground.
        let angle = 0.6435
            + 2.399_963 * (i / 3) as f32
            + 0.14 * (i % 3) as f32
            + 0.055 * random(seed, i, 41);
        let (s, c) = angle.sin_cos();
        let desired = o.position.y + height * (0.061 + 0.064 * random(seed, i, 42));
        let (mut lo, mut hi) = (0., 1.);
        for _ in 0..16 {
            let r = (lo + hi) * 0.5;
            if surface(terrain, n, c * r, s * r).y > desired {
                lo = r;
            } else {
                hi = r;
            }
        }
        let h = size * (0.058 + 0.057 * random(seed, i, 43));
        let root = surface(terrain, n, c * lo, s * lo) - Vec3::Y * (h * 0.025);
        palm(&mut foliage, root, h, seed.wrapping_add(i as u32));
    }
    foliage
}

#[cfg(all(test, feature = "desktop", target_os = "linux", target_arch = "x86_64"))]
pub(crate) use packed_vec3::{measure as measure_packed_vec3, Scratch as PackedVec3Scratch};
#[cfg(all(test, feature = "desktop", target_os = "linux", target_arch = "x86_64"))]
pub(crate) use packed_vec3::{
    measure_decode as measure_packed_vec3_decode, DecodeProbe as PackedVec3DecodeProbe,
};

mod packed_vec3 {
    use super::{Vec3, MAX_VERTICES};
    use base64::{
        engine::general_purpose::{STANDARD, STANDARD_NO_PAD},
        DecodeError, DecodeSliceError, Engine,
    };
    use serde::{
        de::{Error, Visitor},
        Deserializer, Serializer,
    };
    use std::{fmt, str};
    const RAW_CAP: usize = MAX_VERTICES * 12;
    const RAW_DECODE_BLOCK: usize = 64 * 12;
    const ENCODED_DECODE_BLOCK: usize = RAW_DECODE_BLOCK / 3 * 4;

    #[cfg(test)]
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub(crate) struct Scratch {
        pub(crate) fields: usize,
        pub(crate) raw_heap_allocations: usize,
        pub(crate) raw_heap_total_bytes: usize,
        pub(crate) peak_raw_heap_bytes: usize,
        pub(crate) peak_raw_stack_bytes: usize,
        pub(crate) encoder_stack_bytes: usize,
    }

    #[cfg(test)]
    thread_local! {
        static ACTIVE: std::cell::Cell<Option<Scratch>> = const { std::cell::Cell::new(None) };
    }

    #[cfg(test)]
    fn observe_field(raw_heap_bytes: usize, raw_stack_bytes: usize, encoder_stack_bytes: usize) {
        if let Some(mut stats) = ACTIVE.get() {
            stats.fields += 1;
            stats.raw_heap_allocations += usize::from(raw_heap_bytes != 0);
            stats.raw_heap_total_bytes += raw_heap_bytes;
            stats.peak_raw_heap_bytes = stats.peak_raw_heap_bytes.max(raw_heap_bytes);
            stats.peak_raw_stack_bytes = stats.peak_raw_stack_bytes.max(raw_stack_bytes);
            stats.encoder_stack_bytes = stats.encoder_stack_bytes.max(encoder_stack_bytes);
            ACTIVE.set(Some(stats));
        }
    }

    #[cfg(test)]
    pub(crate) fn measure<T>(measure: impl FnOnce() -> T) -> (T, Scratch) {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                ACTIVE.set(None);
            }
        }
        assert!(ACTIVE.replace(Some(Scratch::default())).is_none());
        let _reset = Reset;
        (
            measure(),
            ACTIVE.take().expect("active packed-vector measurement"),
        )
    }

    #[cfg(test)]
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize)]
    pub(crate) struct DecodeField {
        pub(crate) owned_encoded_heap: usize,
        pub(crate) decoded_raw_heap: usize,
        pub(crate) final_typed_heap: usize,
        pub(crate) base64_phase_live_heap: usize,
        pub(crate) rows_phase_live_heap: usize,
        pub(crate) raw_stack: usize,
        pub(crate) borrowed_input: bool,
    }

    #[cfg(test)]
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub(crate) struct DecodeProbe {
        pub(crate) fields: usize,
        pub(crate) observed: [DecodeField; 4],
    }

    #[cfg(test)]
    thread_local! {
        static ACTIVE_DECODE: std::cell::Cell<Option<DecodeProbe>> = const { std::cell::Cell::new(None) };
    }

    #[cfg(test)]
    fn observe_decode(field: DecodeField) {
        if let Some(mut stats) = ACTIVE_DECODE.get() {
            if let Some(place) = stats.observed.get_mut(stats.fields) {
                *place = field;
            }
            stats.fields += 1;
            ACTIVE_DECODE.set(Some(stats));
        }
    }

    #[cfg(test)]
    pub(crate) fn measure_decode<T>(measure: impl FnOnce() -> T) -> (T, DecodeProbe) {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                ACTIVE_DECODE.set(None);
            }
        }
        assert!(ACTIVE_DECODE
            .replace(Some(DecodeProbe::default()))
            .is_none());
        let _reset = Reset;
        (
            measure(),
            ACTIVE_DECODE
                .take()
                .expect("active packed decode measurement"),
        )
    }

    struct PackedVectors<'a>(&'a [Vec3]);

    impl fmt::Display for PackedVectors<'_> {
        fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
            // One f32x3 row is 12 bytes, a multiple of Base64's three-byte
            // group. Blocks therefore concatenate without any padding, even
            // for the last short block, at the same 1024-byte output boundary.
            const ROWS_PER_BLOCK: usize = 64;
            const RAW_BLOCK_BYTES: usize = ROWS_PER_BLOCK * 12;
            const ENCODED_BLOCK_BYTES: usize = RAW_BLOCK_BYTES / 3 * 4;
            let mut raw = [0; RAW_BLOCK_BYTES];
            let mut encoded = [0; ENCODED_BLOCK_BYTES];
            #[cfg(test)]
            observe_field(0, raw.len(), encoded.len());

            for rows in self.0.chunks(ROWS_PER_BLOCK) {
                let block = &mut raw[..rows.len() * 12];
                for (bytes, row) in block.as_chunks_mut::<12>().0.iter_mut().zip(rows) {
                    for (dst, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(row.to_array())
                    {
                        *dst = value.to_le_bytes();
                    }
                }
                let count = STANDARD
                    .encode_slice(block, &mut encoded)
                    .expect("fixed buffer fits a complete packed vector block");
                let fragment = str::from_utf8(&encoded[..count]).expect("standard Base64 is ASCII");
                out.write_str(fragment)?;
            }
            Ok(())
        }
    }

    pub(super) fn serialize<S: Serializer>(
        vectors: &[Vec3],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        if vectors.len() > MAX_VERTICES {
            return Err(serde::ser::Error::custom(
                "packed mesh vector budget exceeded",
            ));
        }
        serializer.collect_str(&PackedVectors(vectors))
    }

    fn block_error(
        error: DecodeSliceError,
        block: &[u8],
        start: usize,
        interior: bool,
    ) -> DecodeError {
        let DecodeSliceError::DecodeError(error) = error else {
            unreachable!("fixed raw storage fits the largest encoded block");
        };
        match error {
            DecodeError::InvalidByte(i, byte) => DecodeError::InvalidByte(start + i, byte),
            DecodeError::InvalidLastSymbol(i, byte) => {
                DecodeError::InvalidLastSymbol(start + i, byte)
            }
            DecodeError::InvalidLength(i) => DecodeError::InvalidLength(start + i),
            DecodeError::InvalidPadding if interior => {
                // Syntactically valid padding at the end of this block
                // would be an illegal '=' in the middle of the whole field.
                let i = block
                    .iter()
                    .position(|&b| b == b'=')
                    .expect("interior padding");
                DecodeError::InvalidByte(start + i, b'=')
            }
            other => other,
        }
    }

    enum ReadError {
        Length,
        Rows,
        Allocation,
        Base64(DecodeError),
    }

    impl fmt::Display for ReadError {
        fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
            match self {
                Self::Length => out.write_str("invalid packed mesh vector length"),
                Self::Rows => out.write_str("invalid packed mesh vector bytes"),
                Self::Allocation => out.write_str("could not allocate packed mesh vectors"),
                Self::Base64(why) => fmt::Display::fmt(why, out),
            }
        }
    }

    fn decode_rows(encoded: &str) -> Result<Vec<Vec3>, ReadError> {
        if encoded.len() > RAW_CAP / 3 * 4 || !encoded.len().is_multiple_of(16) {
            return Err(ReadError::Length);
        }
        let mut rows = Vec::new();
        rows.try_reserve_exact(encoded.len() / 16)
            .map_err(|_| ReadError::Allocation)?;
        let mut raw = [0; RAW_DECODE_BLOCK];
        for (i, block) in encoded.as_bytes().chunks(ENCODED_DECODE_BLOCK).enumerate() {
            let start = i * ENCODED_DECODE_BLOCK;
            let interior = start + block.len() < encoded.len();
            let engine = if interior {
                &STANDARD_NO_PAD
            } else {
                &STANDARD
            };
            let written = engine
                .decode_slice(block, &mut raw)
                .map_err(|error| ReadError::Base64(block_error(error, block, start, interior)))?;
            let (full, tail) = raw[..written].as_chunks::<12>();
            if !tail.is_empty() {
                return Err(ReadError::Rows);
            }
            rows.extend(full.iter().map(|bytes| {
                let components = bytes.as_chunks::<4>().0;
                Vec3::new(
                    f32::from_le_bytes(components[0]),
                    f32::from_le_bytes(components[1]),
                    f32::from_le_bytes(components[2]),
                )
            }));
        }
        Ok(rows)
    }

    #[cfg(test)]
    fn observe_rows(rows: &Vec<Vec3>, owned_encoded_heap: usize, borrowed_input: bool) {
        let final_typed_heap = rows.capacity() * size_of::<Vec3>();
        // Unlike the old one-shot raw Vec, the bounded raw stack and typed
        // backing are live together. Any handed-in owned Serde string is
        // also still alive here, and is not an allocation by this codec.
        observe_decode(DecodeField {
            owned_encoded_heap,
            decoded_raw_heap: 0,
            final_typed_heap,
            base64_phase_live_heap: owned_encoded_heap + final_typed_heap,
            rows_phase_live_heap: owned_encoded_heap + final_typed_heap,
            raw_stack: RAW_DECODE_BLOCK,
            borrowed_input,
        });
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<Vec3>, D::Error> {
        struct Vectors;
        impl<'de> Visitor<'de> for Vectors {
            // The old String decoder raised format errors *outside* the
            // string visitor. Keep Serde's enclosing location attribution
            // rather than having deserialize_string attach an inner column.
            type Value = Result<Vec<Vec3>, ReadError>;

            fn expecting(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
                out.write_str("a string")
            }

            fn visit_borrowed_str<E: Error>(self, encoded: &'de str) -> Result<Self::Value, E> {
                let rows = decode_rows(encoded);
                #[cfg(test)]
                if let Ok(rows) = &rows {
                    observe_rows(rows, 0, true);
                }
                Ok(rows)
            }

            fn visit_str<E: Error>(self, encoded: &str) -> Result<Self::Value, E> {
                let rows = decode_rows(encoded);
                #[cfg(test)]
                if let Ok(rows) = &rows {
                    observe_rows(rows, 0, false);
                }
                Ok(rows)
            }

            fn visit_string<E: Error>(self, encoded: String) -> Result<Self::Value, E> {
                let rows = decode_rows(&encoded);
                #[cfg(test)]
                if let Ok(rows) = &rows {
                    observe_rows(rows, encoded.capacity(), false);
                }
                Ok(rows)
            }
        }
        deserializer
            .deserialize_string(Vectors)?
            .map_err(D::Error::custom)
    }
}

#[cfg(test)]
#[path = "packed_vec3_tests.rs"]
mod packed_vec3_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn fixture(geometry: serde_json::Value) -> String {
        json!({
            "version": 1,
            "camera": {"eye":[3,2,4],"target":[0,0,0],"fov_y_deg":48},
            "light":{"direction":[1,2,1],"color":[1,0.9,0.8],"intensity":4},
            "objects":[{
                "id":"объект","position":[0,0,0],
                "material":{"base_color":[0.3,0.4,0.2],"roughness":0.7,"metallic":0},
                "geometry": geometry
            }]
        })
        .to_string()
    }

    #[test]
    fn demo_survives_json_round_trip_and_seed_has_visible_effect() {
        let original = Scene::demo();
        let mut read = Scene::parse(&serde_json::to_string(&original).unwrap()).unwrap();
        let before = original.generate().unwrap();
        assert_eq!(before.meshes, read.generate().unwrap().meshes);
        assert!(before.memory_bytes() > 0);
        assert!((before.light.direction.length() - 1.0).abs() < 1e-5);
        let Geometry::Island { seed, .. } = &mut read.objects[0].geometry else {
            panic!()
        };
        *seed = seed.wrapping_add(1);
        let after = read.generate().unwrap();
        assert_ne!(before.meshes[0].vertices, after.meshes[0].vertices);
        assert_eq!(before.meshes.last(), after.meshes.last());
    }

    #[test]
    fn indexed_topology_has_unit_normals_and_outward_faces() {
        let mut meshes = Scene::demo().generate().unwrap().meshes;
        for (shape, v, t) in [
            (json!({"kind":"sphere","radius":1,"segments":16}), 114, 224),
            (json!({"kind":"box","size":[2,1,3]}), 24, 12),
            (
                json!({"kind":"mesh","positions":[[0,0,0],[0,0,1],[1,0,0]],"indices":[0,1,2]}),
                3,
                1,
            ),
            (
                json!({"kind":"water","resolution":4,"size":4,"amplitude":0.02}),
                25,
                32,
            ),
        ] {
            let generated = Scene::parse(&fixture(shape)).unwrap().generate().unwrap();
            assert_eq!(generated.meshes[0].vertices.len(), v);
            assert_eq!(generated.meshes[0].indices.len(), 3 * t);
            meshes.extend(generated.meshes);
        }
        for mesh in meshes {
            assert!(!mesh.indices.is_empty());
            assert_eq!(mesh.indices.len() % 3, 0);
            for v in &mesh.vertices {
                assert!(v.position.is_finite());
                assert!((v.normal.length() - 1.0).abs() < 1e-4);
            }
            for face in mesh.indices.as_chunks::<3>().0 {
                let [a, b, c] = face.map(|i| mesh.vertices[i as usize]);
                let n = (b.position - a.position).cross(c.position - a.position);
                assert!(
                    n.dot(a.normal + b.normal + c.normal) > 0.0,
                    "bad face: {a:?} {b:?} {c:?}"
                );
            }
        }
    }

    #[test]
    fn commands_apply_in_order_and_preserve_untouched_descriptors() {
        let mut scene = Scene::demo();
        let original = scene.objects.clone();
        let commands = json!({"version":1,"commands":[
            {"op":"create_object","object":{
                "id":"test","position":[1,0,0],
                "geometry":{"kind":"box","size":[1,1,1]},
                "material":{"base_color":[1,0,0],"roughness":0.5,"metallic":1}
            }},
            {"op":"duplicate_object","id":"test","new_id":"copy","position":[2,3,4]},
            {"op":"modify_object","id":"copy","geometry":{"kind":"sphere","radius":0.5,"segments":12}},
            {"op":"delete_object","id":"test"},
            {"op":"set_camera","camera":{"eye":[3,2,1],"target":[0,0,0],"fov_y_deg":33}},
            {"op":"set_light","light":{"direction":[0,2,1],"color":[1,1,1],"intensity":1.2}}
        ]});
        scene.apply_json(&commands.to_string()).unwrap();
        assert_eq!(&scene.objects[..original.len()], &original);
        let copy = scene.objects.last().unwrap();
        assert_eq!(copy.id, "copy");
        assert_eq!(copy.position, Vec3::new(2.0, 3.0, 4.0));
        assert!(matches!(
            copy.geometry,
            Geometry::Sphere { segments: 12, .. }
        ));
        assert_eq!(scene.camera.fov_y_deg, 33.);
        assert_eq!(scene.light.intensity, 1.2);
        assert_eq!(
            scene
                .generate()
                .unwrap()
                .meshes
                .last()
                .unwrap()
                .vertices
                .len(),
            62
        );
    }

    #[test]
    fn bad_batch_rolls_back_with_machine_readable_error() {
        let mut scene = Scene::demo();
        let original = scene.clone();
        for invalid in [
            json!({"op":"delete_object","id":"missing"}),
            json!({"op":"duplicate_object","id":"island","new_id":"island"}),
            json!({"op":"modify_object","id":"island","position":null}),
            json!({"op":"modify_object","id":"island"}),
            json!({"op":"modify_object","id":"island","position":[99999,0,0]}),
            json!({"op":"set_light","light":{"direction":[0,0,0],"color":[1,1,1],"intensity":1}}),
            json!({"op":"set_camera","camera":{"eye":[0,1,0],"target":[0,0,0],"fov_y_deg":60}}),
            json!({"op":"delete_object","id":"island","force":true}),
            json!({"op":"run","path":"no"}),
        ] {
            let batch = json!({"version":1,"commands":[
                {"op":"modify_object","id":"island","position":[0,2,0]},invalid
            ]});
            let err = scene.apply_json(&batch.to_string()).unwrap_err();
            assert!(serde_json::to_value(&err).unwrap()["code"].is_string());
            assert!(!err.path.is_empty());
            assert_eq!(scene, original);
        }
    }

    #[test]
    fn geometry_ranges_unknown_fields_and_bad_meshes_are_rejected_before_generation() {
        for invalid in [
            json!({"kind":"box","size":[-1,1,2]}),
            json!({"kind":"sphere","radius":1,"segments":8,"hair":true}),
            json!({"kind":"island","resolution":4294967295u32,"seed":0,"size":12,"height":1}),
            json!({"kind":"water","resolution":1024,"size":2,"amplitude":0.1}),
            json!({"kind":"mesh","positions":[[0,0,0],[0,0,1],[1,0,0]],"indices":[0,1,3]}),
            json!({"kind":"mesh","positions":[[0,0,0],[0,0,1],[0,0,2]],"indices":[0,1,2]}),
            json!({"kind":"mesh","positions":[[0,0,0],[0,0,1],[1,0,0]],"indices":[0,1,2,2,1,0]}),
        ] {
            assert!(Scene::parse(&fixture(invalid)).is_err());
        }
    }

    #[test]
    fn aggregate_and_input_budgets_are_enforced() {
        let mut scene = Scene::parse(&fixture(json!({
            "kind":"water","resolution":480,"size":12,"amplitude":0
        })))
        .unwrap();
        let batch =
            json!({"version":1,"commands":[{"op":"duplicate_object","id":"объект","new_id":"b"}]});
        assert_eq!(
            scene.apply_json(&batch.to_string()).unwrap_err().code,
            "budget_exceeded"
        );
        assert_eq!(scene.objects.len(), 1);
        assert!(Scene::parse(&" ".repeat(MAX_SCENE_BYTES + 1)).is_err());
        assert!(scene
            .apply_json(&" ".repeat(MAX_COMMAND_BYTES + 1))
            .is_err());
        assert!(scene.apply_json(r#"{"version":2,"commands":[]}"#).is_err());
        assert!(scene.apply_json(r#"{"version":1,"commands":[]}"#).is_err());
    }

    #[test]
    fn reject_directions_and_detail_beyond_world_precision() {
        let mut scene = Scene::demo();
        let original = scene.clone();
        for command in [
            json!({"op":"set_light","light":{"direction":[9000,1,0],"color":[1,1,1],"intensity":1}}),
            json!({"op":"modify_object","id":"island","position":[8192,8192,8192],
                "geometry":{"kind":"sphere","radius":0.01,"segments":128}}),
            json!({"op":"modify_object","id":"island","position":[8192,8192,8192],
                "geometry":{"kind":"island","size":1,"height":0.01,"seed":0,"resolution":8,"palms":18}}),
        ] {
            let batch = json!({"version":1,"commands":[command]});
            assert!(scene.apply_json(&batch.to_string()).is_err());
            assert_eq!(scene, original);
        }
    }

    #[test]
    fn non_object_positional_forms_are_not_the_project_schema() {
        let mut s = Scene::demo();
        let positional = json!([1, s.camera, s.light, s.objects]);
        assert!(Scene::parse(&positional.to_string()).is_err());
        let mut data = serde_json::to_value(&s).unwrap();
        data["camera"] = json!([[1, 2, 3], [0, 0, 0], 60]);
        assert!(Scene::parse(&data.to_string()).is_err());
        let batch = json!({"version":1,"commands":[{"op":"modify_object","id":"island","material":[[1,1,1],0.7,0]}]});
        assert!(s.apply_json(&batch.to_string()).is_err());
    }
}

#[cfg(test)]
mod expanded_geometry_tests {
    use super::*;
    use serde_json::{json, Value};

    fn project(g: Value) -> Scene {
        let mut s = serde_json::to_value(Scene::demo()).unwrap();
        s["objects"].as_array_mut().unwrap().truncate(1);
        s["objects"][0]["geometry"] = g;
        Scene::parse(&s.to_string()).unwrap()
    }

    fn checked(mesh: &Mesh) {
        assert!(!mesh.vertices.is_empty());
        assert!(!mesh.indices.is_empty());
        let mut edges = std::collections::HashMap::new();
        let key = |i: u32| {
            mesh.vertices[i as usize]
                .position
                .to_array()
                .map(|f| if f == 0. { 0 } else { f.to_bits() })
        };
        for f in mesh.indices.as_chunks::<3>().0 {
            for [u, v] in [[f[0], f[1]], [f[1], f[2]], [f[2], f[0]]] {
                let (u, v) = (key(u), key(v));
                assert_ne!(u, v);
                *edges.entry([u.min(v), u.max(v)]).or_insert(0) += 1;
            }
            let [a, b, c] = f.map(|i| mesh.vertices[i as usize]);
            assert!(
                (b.position - a.position)
                    .cross(c.position - a.position)
                    .dot(a.normal + b.normal + c.normal)
                    > 0.
            );
        }
        assert!(edges.values().all(|&n| n == 2));
        assert!(mesh
            .vertices
            .iter()
            .all(|v| (v.normal.length() - 1.).abs() < 1e-4));
    }

    #[test]
    fn radial_primitives_are_watertight_outward_and_reproducible() {
        for input in [
            json!({"kind":"cylinder","radius":1,"height":2,"segments":28}),
            json!({"kind":"cone","radius":0.75,"height":3,"segments":28}),
            json!({"kind":"capsule","radius":0.62,"height":3.7,"segments":28}),
            json!({"kind":"capsule","radius":1,"height":2,"segments":28}),
            json!({"kind":"torus","major_radius":1.25,"minor_radius":0.24,"segments":28,"tube_segments":12}),
            json!({"kind":"lathe","profile":[[1,-1],[0.7,-0.3],[0.9,0],[0.6,0.7],[0,1]],"segments":28}),
        ] {
            let scene = project(input);
            let a = scene.generate().unwrap();
            let b = scene.generate().unwrap();
            assert_eq!(a.meshes, b.meshes);
            checked(&a.meshes[0]);
        }
    }

    #[test]
    fn invalid_profile_and_nonring_torus_do_not_commit() {
        let mut scene = Scene::demo();
        for g in [
            json!({"kind":"lathe","profile":[[1,0],[0,-1]],"segments":32}),
            json!({"kind":"lathe","profile":[[1,0],[0,1],[1,2]],"segments":32}),
            json!({"kind":"torus","major_radius":1,"minor_radius":1,"segments":16,"tube_segments":32}),
            json!({"kind":"capsule","radius":1.1,"height":2,"segments":12}),
            json!({"kind":"cylinder","radius":0,"height":2,"segments":8}),
        ] {
            let before = scene.clone();
            let batch =
                json!({"version":1,"commands":[{"op":"modify_object","id":"island","geometry":g}]});
            assert!(scene.apply_json(&batch.to_string()).is_err());
            assert_eq!(before, scene);
        }
    }

    #[test]
    fn modifiers_persist_source_and_transform_geometry_and_normals() {
        let source = json!({"kind":"box","size":[1,2,3]});
        let descriptor = json!({"kind":"modified","source":source,"modifiers":[
            {"kind":"scale","factors":[2,1,1]},{"kind":"rotate","degrees":[0,0,90]}
        ]});
        let scene = project(descriptor.clone());
        let restored = serde_json::to_value(&scene).unwrap();
        assert_eq!(restored["objects"][0]["geometry"]["source"]["kind"], "box");
        let mut scene = scene;
        let meshes = scene.generate().unwrap().meshes;
        checked(&meshes[0]);
        let max = meshes[0]
            .vertices
            .iter()
            .fold(Vec3::ZERO, |a, b| a.max(b.position.abs()));
        assert!((max - Vec3::new(1., 1., 1.5)).length() < 1e-5);
        let original = scene.clone();
        let bad = json!({"version":1,"commands":[{"op":"modify_object","id":"island","geometry":{
            "kind":"modified","source":descriptor,"modifiers":[{"kind":"scale","factors":[1,1,1]}]
        }}]});
        assert!(scene.apply_json(&bad.to_string()).is_err());
        assert_eq!(scene, original);
    }

    #[test]
    fn nonlinear_modifiers_use_smooth_inverse_transpose_normals() {
        let source = json!({"kind":"lathe","profile":[[0.4,-2],[0.5,-1],[0.6,0],[0.5,1],[0.4,2]],"segments":32});
        let scene = project(json!({"kind":"modified","source":source,"modifiers":[
            {"kind":"twist","degrees":50},{"kind":"taper","bottom":0.7,"top":1.6}
        ]}));
        let mesh = scene.generate().unwrap().meshes.remove(0);
        checked(&mesh);
        let (s, c) = 50_f32.to_radians().sin_cos();
        let expected = Vec3::new(0.64 * c, 2., -0.64 * s);
        assert!(mesh
            .vertices
            .iter()
            .any(|v| v.position.distance(expected) < 1e-4));
    }

    #[test]
    fn sdf_subtraction_makes_an_open_bore_and_closed_cavity_surface() {
        let b = json!({"kind":"box","center":[0,0,0],"size":[2,2,2]});
        let drill = json!({"kind":"cylinder","center":[0,0,0],"radius":0.32,"height":3});
        let scene = project(
            json!({"kind":"csg","resolution":24,"base":b,"operations":[{"op":"subtract","solid":drill}]}),
        );
        let mesh = scene.generate().unwrap().meshes.remove(0);
        let mut edges = std::collections::HashMap::new();
        let mut signed = 0.;
        for f in mesh.indices.as_chunks::<3>().0 {
            for (u, v) in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
                *edges.entry((u.min(v), u.max(v))).or_insert(0) += 1;
            }
            let [a, b, c] = f.map(|i| mesh.vertices[i as usize].position);
            assert!((b - a).cross(c - a).length_squared() > 0.0);
            signed += a.dot(b.cross(c)) / 6.;
            // No cap may cross the bore axis at either end.
            let p = (a + b + c) / 3.;
            assert!(p.x.hypot(p.z) > 0.24);
        }
        assert!(signed > 6.9 && signed < 7.8, "unexpected volume {signed}");
        assert!(edges.values().all(|&n| n == 2));
        assert!(mesh
            .vertices
            .iter()
            .any(|v| v.position.x.hypot(v.position.z) < 0.37
                && v.normal.dot(Vec3::new(v.position.x, 0., v.position.z)) < -0.22));
    }

    #[test]
    fn removing_entire_csg_output_or_exceeding_grid_budget_is_atomic() {
        let mut s = Scene::demo();
        let before = s.clone();
        let sphere = json!({"kind":"sphere","center":[0,0,0],"radius":1});
        for resolution in [24, 1024] {
            let batch = json!({"version":1,"commands":[{"op":"modify_object","id":"island","geometry":{
                "kind":"csg","resolution":resolution,"base":sphere,
                "operations":[{"op":"subtract","solid":sphere}]
            }}]});
            assert!(s.apply_json(&batch.to_string()).is_err());
            assert_eq!(s, before);
        }
    }

    #[test]
    fn terrain_windows_share_identical_boundary_attributes() {
        let window = |x| {
            json!({"kind":"terrain","seed":48291,"min_chunk":[x,-1],"chunks":[1,1],
            "chunk_size":32,"height":12,"resolution":32,"lod_pixels":7})
        };
        let left = project(window(-1)).generate().unwrap().meshes.remove(0);
        let right = project(window(0)).generate().unwrap().meshes.remove(0);
        let side = |m: Mesh| {
            let mut v: Vec<_> = m
                .vertices
                .into_iter()
                .filter(|v| v.position.x == 0.)
                .collect();
            v.sort_by(|a, b| a.position.z.total_cmp(&b.position.z));
            v
        };
        let left = side(left);
        assert_eq!(left.len(), 33);
        assert_eq!(left, side(right));
    }

    #[test]
    fn sdf_union_and_intersection_change_bounds_without_mutating_solids() {
        let base = json!({"kind":"sphere","radius":1,"center":[-0.4,0,0]});
        let solid = json!({"kind":"sphere","radius":1,"center":[0.4,0,0]});
        let make = |op| {
            project(json!({"kind":"csg","resolution":24,"base":base,
            "operations":[{"op":op,"solid":solid}]}))
        };
        let union = make("union");
        let intersection = make("intersect");
        let width = |s: &Scene| {
            let mesh = s.generate().unwrap().meshes.remove(0);
            let low = mesh
                .vertices
                .iter()
                .map(|v| v.position.x)
                .fold(f32::INFINITY, f32::min);
            let high = mesh
                .vertices
                .iter()
                .map(|v| v.position.x)
                .fold(f32::NEG_INFINITY, f32::max);
            high - low
        };
        assert!((2.7..2.81).contains(&width(&union)));
        assert!((1.1..1.21).contains(&width(&intersection)));
        let encoded = serde_json::to_value(&union).unwrap();
        assert_eq!(encoded["objects"][0]["geometry"]["base"]["kind"], "sphere");
        assert!(
            (encoded["objects"][0]["geometry"]["base"]["radius"]
                .as_f64()
                .unwrap()
                - 1.)
                .abs()
                < f64::EPSILON
        );
    }
}
