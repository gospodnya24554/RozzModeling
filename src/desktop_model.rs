//! Property edits, bounded history, explicit saves and local recovery snapshots.
#[path = "desktop_asset_merge_history.rs"]
mod asset_merge;
#[path = "desktop_model_live_batch.rs"]
mod live_batch;
use asset_merge::AssetSuffix;
pub(crate) use asset_merge::StartupAssetMerge;
pub(super) use live_batch::DroppedAsset;
#[path = "desktop_base_color_attach_model.rs"]
mod base_color_attach;
use base_color_attach::BaseColorAttachChange;
#[path = "desktop_base_color_clear_model.rs"]
mod base_color_clear;
pub(super) use base_color_attach::{
    BaseColorAttachLease, BaseColorAttachWork, PreparedBaseColorAttach,
};
pub(super) use base_color_clear::base_color_clear_candidate;
use base_color_clear::BaseColorClearChange;

use super::{
    preview::{Preview, StockStep, StockTopState, StockTopView},
    stock_loop::StockTransportAction,
};
use crate::{
    output::write_atomic,
    scene::{
        Generated, Geometry, Material, Mesh, Modifier, Object, PointBend, Scene, SceneError,
        StockTopReloadBudget, StockTopTexture, MAX_SCENE_BYTES,
    },
    texture::{self, Image},
};
use glam::{Vec2, Vec3};
use std::{
    collections::VecDeque,
    error::Error,
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const HISTORY: usize = 64;
const HISTORY_HEAP_BYTES: usize = 8 * 1024 * 1024;
const NO_BEND: &str = "Selected object has no authored surface bend";

/// Retain both the representation and the original angle bits (including signed
/// zero). A yaw history entry does not retain any of the source mesh arrays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum YawState {
    Bare,
    Wrapped([u32; 3]),
}

impl YawState {
    pub(super) fn of(object: &Object) -> Option<Self> {
        if object.base_color_texture.is_some()
            || object.normal_texture.is_some()
            || object.metallic_roughness_texture.is_some()
        {
            return None;
        }
        let (source, yaw) = object.geometry.direct_or_yaw_leaf()?;
        if !matches!(
            source,
            Geometry::Mesh { .. }
                | Geometry::MeshPacked { .. }
                | Geometry::MeshCompact { .. }
                | Geometry::MeshCompactUv { .. }
                | Geometry::MeshCompactRgb { .. }
        ) || (object.double_sided && !source.is_double_sided_source())
        {
            return None;
        }
        Some(match yaw {
            Some(degrees) => Self::Wrapped(degrees.to_array().map(f32::to_bits)),
            None => Self::Bare,
        })
    }

    fn degrees(self) -> f32 {
        match self {
            Self::Bare => 0.,
            Self::Wrapped([_, y, _]) => f32::from_bits(y),
        }
    }

    fn changed_to(self, value: f32) -> Self {
        if value == 0. {
            return Self::Bare;
        }
        let mut bits = match self {
            Self::Bare => [0; 3],
            Self::Wrapped(bits) => bits,
        };
        bits[1] = value.to_bits();
        Self::Wrapped(bits)
    }

    // The caller checked the current exact yaw state. Moving the source keeps
    // its existing arrays and avoids a copy or a resampling of its coordinates.
    fn install(self, geometry: &mut Geometry) {
        let placeholder = || Geometry::Box { size: Vec3::ONE };
        match self {
            Self::Wrapped(bits) => {
                let rotate = Modifier::Rotate {
                    degrees: Vec3::from_array(bits.map(f32::from_bits)),
                };
                if let Geometry::Modified { modifiers, .. } = geometry {
                    modifiers[0] = rotate;
                } else {
                    let source = std::mem::replace(geometry, placeholder());
                    *geometry = Geometry::Modified {
                        source: Box::new(source),
                        modifiers: vec![rotate],
                    };
                }
            }
            Self::Bare => {
                if matches!(geometry, Geometry::Modified { .. }) {
                    let Geometry::Modified { source, .. } =
                        std::mem::replace(geometry, placeholder())
                    else {
                        unreachable!("checked a yaw wrapper");
                    };
                    *geometry = *source;
                }
            }
        }
    }
}

fn yaw_error(index: usize, code: &'static str, message: impl Into<String>) -> SceneError {
    SceneError {
        code,
        path: format!("objects[{index}].geometry"),
        message: message.into(),
    }
}

const YAW_SCOPE: &str =
    "Yaw requires a direct untextured static mesh or its single Y-only rotation";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Field {
    X,
    Y,
    Z,
    Red,
    Green,
    Blue,
    Roughness,
    Metal,
    BendAngle,
    Yaw,
}

impl Field {
    pub(super) const ALL: [Self; 10] = [
        Self::X,
        Self::Y,
        Self::Z,
        Self::Red,
        Self::Green,
        Self::Blue,
        Self::Roughness,
        Self::Metal,
        Self::BendAngle,
        Self::Yaw,
    ];
    pub(super) fn confirms_on_enter(self) -> bool {
        matches!(self, Self::BendAngle | Self::Yaw)
    }
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::X => "X",
            Self::Y => "Y",
            Self::Z => "Z",
            Self::Red => "Red",
            Self::Green => "Green",
            Self::Blue => "Blue",
            Self::Roughness => "Roughness",
            Self::Metal => "Metallic",
            Self::BendAngle => "Bend (deg)",
            Self::Yaw => "Yaw (deg)",
        }
    }
    fn bounds(self) -> (f32, f32) {
        match self {
            Self::X | Self::Y | Self::Z => (-8192., 8192.),
            Self::BendAngle => PointBend::ANGLE_RANGE_DEG,
            Self::Yaw => Modifier::ROTATION_DEG_RANGE,
            _ => (0., 1.),
        }
    }
    pub(super) fn step(self, current: f32, sign: f32, fine: bool) -> f32 {
        let step = match self {
            Self::X | Self::Y | Self::Z => 0.25,
            Self::BendAngle | Self::Yaw => 1.,
            _ => 0.05,
        };
        let (min, max) = self.bounds();
        (current + sign * step * if fine { 0.1 } else { 1. }).clamp(min, max)
    }
    pub(super) fn get(self, o: &Object) -> Option<f32> {
        Some(match self {
            Self::X => o.position.x,
            Self::Y => o.position.y,
            Self::Z => o.position.z,
            Self::Red => o.material.base_color.x,
            Self::Green => o.material.base_color.y,
            Self::Blue => o.material.base_color.z,
            Self::Roughness => o.material.roughness,
            Self::Metal => o.material.metallic,
            Self::BendAngle => o.geometry.point_bend()?.angle_deg,
            Self::Yaw => YawState::of(o)?.degrees(),
        })
    }
    fn position_value_mut(self, p: &mut Vec3) -> Option<&mut f32> {
        Some(match self {
            Self::X => &mut p.x,
            Self::Y => &mut p.y,
            Self::Z => &mut p.z,
            _ => return None,
        })
    }

    fn material_value_mut(self, material: &mut Material) -> Option<&mut f32> {
        Some(match self {
            Self::Red => &mut material.base_color.x,
            Self::Green => &mut material.base_color.y,
            Self::Blue => &mut material.base_color.z,
            Self::Roughness => &mut material.roughness,
            Self::Metal => &mut material.metallic,
            _ => return None,
        })
    }

    fn value_mut(self, o: &mut Object) -> Option<&mut f32> {
        Some(match self {
            Self::X | Self::Y | Self::Z => return self.position_value_mut(&mut o.position),
            Self::Red | Self::Green | Self::Blue | Self::Roughness | Self::Metal => {
                return self.material_value_mut(&mut o.material)
            }
            Self::BendAngle => match &mut o.geometry {
                Geometry::Human {
                    point_bend: Some(bend),
                    ..
                } => &mut bend.angle_deg,
                _ => return None,
            },
            Self::Yaw => return None, // Applies via the typed wrapper delta instead.
        })
    }
}

pub(super) fn kind(o: &Object) -> &'static str {
    #[allow(unreachable_patterns)]
    match o.geometry {
        Geometry::Box { .. } => "Box",
        Geometry::Sphere { .. } => "Sphere",
        Geometry::Mesh { .. }
        | Geometry::MeshPacked { .. }
        | Geometry::MeshCompact { .. }
        | Geometry::MeshCompactUv { .. }
        | Geometry::MeshCompactRgb { .. } => "Mesh",
        Geometry::Island { .. } => "Island",
        Geometry::Water { .. } => "Water",
        Geometry::Sdf(_) => "Sdf",
        Geometry::Human { .. } => "Human",
        Geometry::Creature(_) => "Creature",
        Geometry::Terrain(_) => "Terrain",
        _ => "Procedural",
    }
}
fn stamp() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos()
}

struct StaticAnchorChange {
    object: usize,
    owner: String,
    controller: String,
    before: Vec3,
    after: Vec3,
}

struct StockTopTextureChange {
    actor: String,
    before: StockTopTexture,
    after: StockTopTexture,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct BaseColorStamp {
    document: (u64, u64),
    authored_epoch: u64,
    preview: u64,
}

pub(super) struct BaseColorReloadLease {
    nonce: Arc<()>,
    stamp: BaseColorStamp,
    path: PathBuf,
    row: usize,
    slot: usize,
    mesh: usize,
    alpha_bits: u32,
    owner: String,
    old: Image,
    compact: usize,
    table_len: usize,
}

struct BaseColorTarget<'a> {
    slot: usize,
    mesh: usize,
    alpha_bits: u32,
    image: &'a Image,
}

#[derive(Clone, Copy)]
enum BaseColorPlacement {
    Replace,
    Reuse(usize),
    Append,
}

impl BaseColorPlacement {
    fn slot(self, old_slot: usize, table_len: usize) -> usize {
        match self {
            Self::Replace => old_slot,
            Self::Reuse(slot) => slot,
            Self::Append => table_len,
        }
    }
}

pub(super) struct BaseColorReloadWork {
    nonce: Arc<()>,
    budget: texture::Budget,
    compact: usize,
    old_slot: usize,
    old: Image,
    // Only the shared path needs exact candidate-to-existing comparisons.
    // At most MAX_IMAGES strong handles; no encoded/decoded payload copies.
    shared_table: Option<Vec<Image>>,
}

pub(super) struct PreparedBaseColorReload {
    nonce: Arc<()>,
    compact: usize,
    edit: Option<(BaseColorPlacement, Image)>,
    shared_table: Option<Vec<Image>>,
}

fn base_reload_error(code: &'static str, why: &'static str) -> SceneError {
    crate::error(
        code,
        crate::stock_top_texture_command::BASE_COLOR_RELOAD_PNG_FLAG,
        why,
    )
}

fn base_reload_stale() -> SceneError {
    base_reload_error(
        "base_color_reload_stale",
        "the original project, selected owner or retained mesh changed",
    )
}

fn base_reload_texture_error(texture::Fault(code, why): texture::Fault) -> SceneError {
    base_reload_error(code, why)
}

fn base_color_encoded_len(image: &Image) -> usize {
    image.bytes().len().div_ceil(3) * 4
}

fn base_color_index_len(slot: usize) -> usize {
    slot.checked_ilog10().unwrap_or(0) as usize + 1
}

fn checked_compact_delta(before: usize, remove: usize, add: usize) -> crate::Result<usize> {
    before
        .checked_sub(remove)
        .and_then(|fixed| fixed.checked_add(add))
        .filter(|&n| n <= MAX_SCENE_BYTES)
        .ok_or_else(|| crate::error("budget_exceeded", "$", "compact project exceeds 2 MiB"))
}

fn compact_field_bytes(field: &impl serde::Serialize) -> serde_json::Result<usize> {
    #[derive(Default)]
    struct Count(usize);
    impl Write for Count {
        fn write(&mut self, data: &[u8]) -> io::Result<usize> {
            self.0 += data.len();
            Ok(data.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let mut out = Count::default();
    serde_json::to_writer(&mut out, field)?;
    Ok(out.0)
}

fn material_bits(material: Material) -> [u32; 5] {
    let [r, g, b] = material.base_color.to_array();
    [r, g, b, material.roughness, material.metallic].map(f32::to_bits)
}

struct AuthoredTranslation<'a> {
    positions: &'a [Vec3],
    normals: &'a [Vec3],
    indices: &'a [u32],
    uv: &'a [Vec2],
}

impl<'a> AuthoredTranslation<'a> {
    fn direct(geometry: &'a Geometry) -> Option<Self> {
        let (positions, normals, indices, uv) = match geometry {
            Geometry::Mesh {
                positions,
                normals,
                indices,
                uv,
            }
            | Geometry::MeshPacked {
                positions,
                normals,
                indices,
                uv,
            }
            | Geometry::MeshCompact {
                positions,
                normals,
                indices,
                uv,
            }
            | Geometry::MeshCompactUv {
                positions,
                normals,
                indices,
                uv,
            } => (
                positions.as_slice(),
                normals.as_slice(),
                indices.as_slice(),
                uv.as_slice(),
            ),
            Geometry::MeshCompactRgb {
                positions,
                normals,
                indices,
                ..
            } => (
                positions.as_slice(),
                normals.as_slice(),
                indices.as_slice(),
                &[][..],
            ),
            _ => return None,
        };
        (positions.len() >= 3
            && positions.len() <= crate::scene::MAX_VERTICES
            && normals.len() == positions.len()
            && !indices.is_empty()
            && indices.len().is_multiple_of(3))
        .then_some(Self {
            positions,
            normals,
            indices,
            uv,
        })
    }

    fn is_current(&self, origin: Vec3, mesh: &Mesh) -> bool {
        self.indices == mesh.indices
            && self
                .uv
                .iter()
                .map(|u| u.to_array().map(f32::to_bits))
                .eq(mesh.uv.iter().map(|u| u.to_array().map(f32::to_bits)))
            && mesh
                .vertices
                .iter()
                .zip(self.positions)
                .zip(self.normals)
                .all(|((current, &local), &normal)| {
                    local.is_finite()
                        && local.abs().max_element() <= 8192.
                        && normal.is_normalized()
                        && (origin + local).to_array().map(f32::to_bits)
                            == current.position.to_array().map(f32::to_bits)
                        && normal.to_array().map(f32::to_bits)
                            == current.normal.to_array().map(f32::to_bits)
                })
    }

    fn validates_rounded_topology(&self, origin: Vec3) -> Result<bool> {
        // Match Mesh::smooth_normals in its authored index order, even when
        // that method subsequently overwrites the sums with authored normals.
        // World f32 rounding can collapse a face or cancel a vertex sum.
        let mut sums = Vec::<Vec3>::new();
        sums.try_reserve_exact(self.positions.len())?;
        #[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
        material_edit_probe::observe_xyz_scratch(sums.capacity() * size_of::<Vec3>());
        sums.resize(self.positions.len(), Vec3::ZERO);
        for face in self.indices.as_chunks::<3>().0 {
            let [a, b, c] = face.map(|i| i as usize);
            let (Some(a_pos), Some(b_pos), Some(c_pos)) = (
                self.positions.get(a),
                self.positions.get(b),
                self.positions.get(c),
            ) else {
                return Ok(false);
            };
            let first = origin + *a_pos;
            let n = ((origin + *b_pos) - first).cross((origin + *c_pos) - first);
            if n.length_squared() < 1e-24 {
                return Ok(false);
            }
            sums[a] += n;
            sums[b] += n;
            sums[c] += n;
        }
        Ok(sums.iter().all(|n| n.try_normalize().is_some()))
    }
}

impl BaseColorReloadWork {
    pub(super) fn decode(mut self, next: Image) -> crate::Result<PreparedBaseColorReload> {
        let (compact, edit) = if self.old == next {
            // Exact current bytes take precedence over a duplicate table row.
            (self.compact, None)
        } else if let Some(table) = &self.shared_table {
            let digits = base_color_index_len(self.old_slot);
            if let Some((slot, image)) = table
                .iter()
                .enumerate()
                .find(|(_, image)| image.bytes() == next.bytes())
            {
                // Native open validated and inflated every row. Use the same
                // cached Arc, not the new snapshot's equivalent bytes.
                let size = checked_compact_delta(self.compact, digits, base_color_index_len(slot))?;
                (size, Some((BaseColorPlacement::Reuse(slot), image.clone())))
            } else {
                self.budget
                    .charge(next.bytes())
                    .map_err(base_reload_texture_error)?;
                // A comma and two quotes in the nonempty image table, plus
                // the one selected existing binding's decimal index width.
                let size = checked_compact_delta(
                    self.compact,
                    digits,
                    base_color_encoded_len(&next) + 3 + base_color_index_len(table.len()),
                )?;
                next.validate_role(false)
                    .map_err(base_reload_texture_error)?;
                (size, Some((BaseColorPlacement::Append, next)))
            }
        } else {
            self.budget
                .charge(next.bytes())
                .map_err(base_reload_texture_error)?;
            let size = checked_compact_delta(
                self.compact,
                base_color_encoded_len(&self.old),
                base_color_encoded_len(&next),
            )?;
            next.validate_role(false)
                .map_err(base_reload_texture_error)?;
            (size, Some((BaseColorPlacement::Replace, next)))
        };
        Ok(PreparedBaseColorReload {
            nonce: self.nonce,
            compact,
            edit,
            shared_table: self.shared_table,
        })
    }
}

struct BaseColorTextureChange {
    row: usize,
    before_slot: usize,
    before_table_len: usize,
    alpha_bits: u32,
    owner: String,
    before: Image,
    after: Image,
    placement: BaseColorPlacement,
    before_compact: usize,
    after_compact: usize,
}

pub(super) struct StockTopReloadLease {
    nonce: Arc<()>,
    document: (u64, u64),
    authored_epoch: u64,
    lifetime: u64,
    row: usize,
    actor: String,
    old: StockTopTexture,
}

pub(super) struct StockTopReloadWork {
    nonce: Arc<()>,
    budget: StockTopReloadBudget,
    old: StockTopTexture,
}

#[derive(Debug)]
pub(super) struct PreparedStockTopReload {
    nonce: Arc<()>,
    texture: Option<StockTopTexture>,
}

impl StockTopReloadWork {
    pub(super) fn decode(
        self,
        candidate: StockTopTexture,
    ) -> crate::Result<PreparedStockTopReload> {
        self.budget.authorize(&candidate)?;
        let texture = if self.old == candidate {
            None
        } else {
            candidate.decode_for_reload()?;
            Some(candidate)
        };
        Ok(PreparedStockTopReload {
            nonce: self.nonce,
            texture,
        })
    }
}

fn stale_stock_top_reload() -> SceneError {
    crate::error(
        "stock_top_reload_stale",
        "stock_athletic_top.texture",
        "the stock top owner, project or displayed pose changed",
    )
}

enum Change {
    LiveBatch(Box<live_batch::Snapshot>),
    Property {
        object: usize,
        field: Field,
        before: f32,
        after: f32,
    },
    BendAnchor {
        object: usize,
        controller: String,
        before: Vec3,
        after: Vec3,
    },
    StaticBendAnchor(Box<StaticAnchorChange>),
    ClearBend {
        object: usize,
        actor: String,
        before: Box<PointBend>,
    },
    ClearStaticBend {
        object: usize,
        actor: String,
        before: Box<PointBend>,
    },
    AddStaticBend {
        object: usize,
        actor: String,
        added: Box<PointBend>,
    },
    StockTopColor {
        actor: String,
        before: Vec3,
        after: Vec3,
    },
    StockTopTexture(Box<StockTopTextureChange>),
    BaseColorTexture(Box<BaseColorTextureChange>),
    BaseColorAttach(Box<BaseColorAttachChange>),
    BaseColorClear(Box<BaseColorClearChange>),
    StartupAssetMerge(Box<AssetSuffix>),
    Yaw {
        object: usize,
        before: YawState,
        after: YawState,
    },
    Item {
        index: usize,
        item: Box<Object>,
        added: bool,
    },
}

impl Change {
    fn heap_bytes(&self) -> usize {
        match self {
            Self::LiveBatch(c) => c.heap_bytes(),
            Self::Item { item, .. } => size_of::<Object>() + object_heap(item),
            Self::BendAnchor { controller, .. } => controller.capacity(),
            Self::StockTopColor { actor, .. } => actor.capacity(),
            Self::StockTopTexture(c) => {
                // Multiple deltas can share an image. Counting both handles
                // conservatively keeps retained PNG and decoded data bounded.
                size_of::<StockTopTextureChange>()
                    + c.actor.capacity()
                    + c.before.retained_heap_bytes()
                    + c.after.retained_heap_bytes()
            }
            Self::BaseColorTexture(c) => {
                size_of::<BaseColorTextureChange>()
                    + c.owner.capacity()
                    + c.before.retained_bytes()
                    + c.after.retained_bytes()
            }
            Self::BaseColorAttach(c) => c.heap_bytes(),
            Self::BaseColorClear(c) => c.heap_bytes(),
            Self::StartupAssetMerge(c) => c.heap_bytes(),
            Self::StaticBendAnchor(c) => {
                size_of::<StaticAnchorChange>() + c.owner.capacity() + c.controller.capacity()
            }
            Self::ClearBend { actor, before, .. }
            | Self::ClearStaticBend { actor, before, .. }
            | Self::AddStaticBend {
                actor,
                added: before,
                ..
            } => actor.capacity() + size_of::<PointBend>() + before.id.capacity(),

            _ => 0,
        }
    }
}

struct Delta {
    change: Change,
    before_revision: u64,
    after_revision: u64,
}

fn object_heap(o: &Object) -> usize {
    o.id.capacity()
        + geometry_heap(&o.geometry)
        + o.normal_texture.as_ref().map_or(0, |t| {
            size_of::<crate::texture::NormalBinding>() + std::mem::size_of_val(&*t.tangents)
        })
}

// Allocation payload only. The surrounding Object (or enclosing source Box)
// already accounts for the inline Geometry and its Vec headers.
fn geometry_heap(geometry: &Geometry) -> usize {
    fn reserved<T>(buffer: &Vec<T>) -> usize {
        buffer.capacity() * size_of::<T>()
    }
    match geometry {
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
        } => reserved(positions) + reserved(indices) + reserved(normals) + reserved(uv),
        Geometry::MeshCompactRgb {
            positions,
            indices,
            normals,
            rgb,
        } => {
            reserved(positions)
                + reserved(indices)
                + reserved(normals)
                + size_of::<Vec<Vec3>>()
                + reserved(rgb)
        }
        // Validation permits one modifier stack; accounting does not alter that limit.
        Geometry::Modified { source, modifiers } => {
            size_of::<Geometry>()
                + geometry_heap(source)
                + reserved(modifiers)
                + modifiers
                    .iter()
                    .map(|m| match m {
                        Modifier::LocalBend { controller } => {
                            size_of::<PointBend>() + controller.id.capacity()
                        }
                        _ => 0,
                    })
                    .sum::<usize>()
        }
        Geometry::Human { motion, .. } => motion
            .as_ref()
            .map_or(0, |l| size_of::<rozz_motion::Layer>() + l.heap_bytes()),
        Geometry::Creature(recipe) => recipe.retained_tree_bytes(),
        Geometry::Lathe { profile, .. } => reserved(profile),
        Geometry::Csg { operations, .. } => reserved(operations),
        Geometry::Sdf(spec) => spec.retained_bytes(),
        Geometry::Box { .. }
        | Geometry::Sphere { .. }
        | Geometry::Cylinder { .. }
        | Geometry::Cone { .. }
        | Geometry::Capsule { .. }
        | Geometry::Torus { .. }
        | Geometry::Island { .. }
        | Geometry::Water { .. }
        | Geometry::Terrain(_) => 0,
    }
}

/// `revision` identifies the authored content; `authored_epoch` identifies
/// this occurrence of it. Undo/Redo can revisit a revision, never an epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RecoveryStamp {
    pub(super) instance: u64,
    pub(super) authored_epoch: u64,
    pub(super) revision: u64,
}

/// One owned payload for the recovery store, not a save of the open project.
pub(super) struct RecoverySnapshot {
    pub(super) stamp: RecoveryStamp,
    pub(super) source: PathBuf,
    pub(super) bytes: Vec<u8>,
}

/// A scene-local, read-only suggestion. The monotonic epochs prevent an
/// edit/undo or a selection round trip from recovering an old approval.
pub(super) struct MaterialProposal {
    instance: u64,
    authored_epoch: u64,
    preview_generation: u64,
    selection_epoch: u64,
    row: usize,
    pub(super) object_id: String,
    pub(super) before: f32,
    pub(super) after: f32,
}

pub(super) struct Document {
    pub(super) scene: Scene,
    pub(super) world: Generated,
    pub(super) preview: Preview,
    path: Option<PathBuf>,
    baseline: Option<Vec<u8>>,
    // Only the native-open snapshot can authorize recovery. An explicit Save
    // Copy changes the active project and disarms that original source.
    recovery_native: bool,
    undo: VecDeque<Delta>,
    redo: Vec<Delta>,
    instance: u64,
    revision: u64,
    // Unlike the undoable revision, this never travels backward or repeats
    // when an Undo followed by Redo returns to the same committed scene.
    authored_epoch: u64,
    stock_top_compact_size: Option<usize>,
    known_compact_size: Option<usize>,
    saved_revision: Option<u64>,
    next_revision: u64,
    #[cfg(test)]
    pub(super) reject_next_prepared_preview: bool,
}

impl Document {
    pub(super) fn from_window_input(input: super::WindowInput) -> Result<Self> {
        match input {
            super::WindowInput::Loaded(crate::LoadedNativeProject {
                path,
                scene,
                baseline,
            }) => {
                let (world, preview) = Preview::prepare_loaded(&scene)?;
                let mut document = Self::initialize(
                    scene.into_scene(),
                    world,
                    preview,
                    Some(path),
                    Some(baseline),
                    false,
                );
                document.recovery_native = true;
                Ok(document)
            }
            super::WindowInput::AssetMerge(merge) => merge.open(),
            super::WindowInput::AssetPage { scene, .. } => Self::new(scene, None),
            super::WindowInput::Legacy { scene, project } => Self::new(scene, project),
        }
    }

    pub(super) fn new(scene: Scene, path: Option<PathBuf>) -> Result<Self> {
        let (world, preview) = Preview::prepare(&scene, false)?;
        // The original disk state can differ when --commands was also given.
        // Remember exact bytes to guard against overwriting later edits.
        let baseline = path.as_deref().and_then(|p| read_project(p).ok());
        let dirty = path.is_some()
            && !baseline
                .as_deref()
                .and_then(|bytes| std::str::from_utf8(bytes).ok())
                .and_then(|json| Scene::parse(json).ok())
                .is_some_and(|saved| saved == scene);
        Ok(Self::initialize(
            scene, world, preview, path, baseline, dirty,
        ))
    }

    fn initialize(
        scene: Scene,
        world: Generated,
        preview: Preview,
        path: Option<PathBuf>,
        baseline: Option<Vec<u8>>,
        dirty: bool,
    ) -> Self {
        static NEXT_INSTANCE: AtomicU64 = AtomicU64::new(1);
        let stock_top_compact_size = Self::measure_stock_top_compact_size(&scene);
        Self {
            scene,
            world,
            preview,
            path,
            baseline,
            recovery_native: false,
            undo: VecDeque::new(),
            redo: Vec::new(),
            instance: NEXT_INSTANCE.fetch_add(1, Ordering::Relaxed),
            revision: 0,
            authored_epoch: 0,
            stock_top_compact_size,
            known_compact_size: None,
            next_revision: 1,
            saved_revision: (!dirty).then_some(0),
            #[cfg(test)]
            reject_next_prepared_preview: false,
        }
    }

    pub(super) fn view_revision(&self) -> (u64, u64) {
        (self.instance, self.revision)
    }

    /// Includes the monotonic authored epoch, not the undoable view revision.
    pub(super) fn authored_stamp(&self) -> (u64, u64) {
        (self.instance, self.authored_epoch)
    }

    fn material_proposal_target(&self, row: usize) -> Option<&Object> {
        let object = self.scene.objects.get(row)?;
        if !object.is_plain_proposal_primitive() || !self.base_color_preview_ready() {
            return None;
        }
        let mesh = self
            .world
            .meshes
            .get(self.preview.proposal_primitive_mesh(row)?)?;
        ((0.0..=1.0).contains(&object.material.roughness)
            && material_bits(object.material) == material_bits(mesh.material)
            && object.double_sided == mesh.double_sided
            && mesh.paint.is_none()
            && mesh.normal_paint.is_none()
            && mesh.metallic_roughness.is_none()
            && mesh.vertex_rgb.is_none())
        .then_some(object)
    }

    pub(super) fn material_proposal(
        &self,
        row: usize,
        selection_epoch: u64,
    ) -> Option<MaterialProposal> {
        let object = self.material_proposal_target(row)?;
        let before = object.material.roughness;
        Some(MaterialProposal {
            instance: self.instance,
            authored_epoch: self.authored_epoch,
            preview_generation: self.preview.base_color_generation(),
            selection_epoch,
            row,
            object_id: object.id.clone(),
            before,
            after: if before == 0.75 { 0.35 } else { 0.75 },
        })
    }

    pub(super) fn material_proposal_is_current(
        &self,
        proposal: &MaterialProposal,
        row: usize,
        selection_epoch: u64,
    ) -> bool {
        proposal.instance == self.instance
            && proposal.authored_epoch == self.authored_epoch
            && proposal.preview_generation == self.preview.base_color_generation()
            && proposal.selection_epoch == selection_epoch
            && proposal.row == row
            && self.material_proposal_target(row).is_some_and(|object| {
                object.id == proposal.object_id
                    && object.material.roughness.to_bits() == proposal.before.to_bits()
            })
    }

    fn base_color_preview_ready(&self) -> bool {
        self.scene.stock_athletic_top.is_none()
            && !self.preview.is_live()
            && std::ptr::eq(self.preview.visible_world(&self.world), &self.world)
    }

    pub(super) fn base_color_stamp(&self) -> Option<BaseColorStamp> {
        self.recovery_source()?;
        self.base_color_preview_ready().then_some(BaseColorStamp {
            document: self.view_revision(),
            authored_epoch: self.authored_epoch,
            preview: self.preview.base_color_generation(),
        })
    }

    fn base_color_target(&self, row: usize) -> crate::Result<BaseColorTarget<'_>> {
        let target = || {
            base_reload_error("base_color_reload_profile",
            "select a direct static UV0 mesh with an existing OPAQUE base-color PNG; turn off Live Terrain")
        };
        if !self.base_color_preview_ready() {
            return Err(target());
        }
        let object = self.scene.objects.get(row).ok_or_else(target)?;
        let binding = object
            .base_color_texture
            .filter(|b| b.alpha_cutoff.is_none() && b.filter.is_nearest())
            .ok_or_else(target)?;
        if !matches!(&object.geometry,
            Geometry::Mesh { positions, uv, .. }
            | Geometry::MeshPacked { positions, uv, .. }
            | Geometry::MeshCompact { positions, uv, .. }
            | Geometry::MeshCompactUv { positions, uv, .. }
                if positions.len() >= 3 && uv.len() == positions.len())
        {
            return Err(target());
        }
        let slot = binding.image;
        let image = self.scene.images.get(slot).ok_or_else(base_reload_stale)?;
        let mesh = self
            .preview
            .base_color_mesh(row)
            .ok_or_else(base_reload_stale)?;
        let paint = self
            .world
            .meshes
            .get(mesh)
            .and_then(|mesh| mesh.paint.as_ref())
            .ok_or_else(base_reload_stale)?;
        if paint.alpha_cutoff.is_some()
            || !paint.filter.is_nearest()
            || paint.alpha_factor.to_bits() != binding.alpha_factor.to_bits()
            || !paint.image.same_storage(image)
        {
            return Err(base_reload_stale());
        }
        Ok(BaseColorTarget {
            slot,
            mesh,
            alpha_bits: binding.alpha_factor.to_bits(),
            image,
        })
    }

    /// Exclude only the selected base-color edge. The selected object's
    /// own normal and metallic-roughness slots protect an image too.
    fn base_color_other_users(&self, row: usize, slot: usize) -> bool {
        self.scene
            .objects
            .iter()
            .enumerate()
            .any(|(other, object)| {
                (other != row && object.base_color_texture.is_some_and(|b| b.image == slot))
                    || object
                        .normal_texture
                        .as_ref()
                        .is_some_and(|b| b.image == slot)
                    || object
                        .metallic_roughness_texture
                        .is_some_and(|b| b.image == slot)
            })
    }

    pub(super) fn begin_base_color_reload(
        &mut self,
        row: usize,
    ) -> crate::Result<(BaseColorReloadLease, BaseColorReloadWork)> {
        let stamp = self.base_color_stamp().ok_or_else(|| {
            base_reload_error(
                "base_color_reload_profile",
                "reopen the original native scene with Live Terrain off",
            )
        })?;
        let BaseColorTarget {
            slot,
            mesh,
            alpha_bits,
            image,
        } = self.base_color_target(row)?;
        let old = image.clone();
        let compact = match self.known_compact_size {
            Some(size) => size,
            None => self.scene.compact_save_size()?,
        };
        let shared = self.base_color_other_users(row, slot);
        let table_len = self.scene.images.len();
        let mut budget = texture::Budget::default();
        for (i, image) in self.scene.images.iter().enumerate() {
            if shared || i != slot {
                budget
                    .charge(image.bytes())
                    .map_err(base_reload_texture_error)?;
            }
        }
        // Attached stock was refused by the preview certificate. The shared
        // branch has reserved every existing row, even an orphan or alias.
        let shared_table = if shared {
            let mut table = Vec::new();
            table
                .try_reserve_exact(table_len)
                .map_err(|_| base_reload_texture_error(texture::BUDGET))?;
            table.extend(self.scene.images.iter().cloned());
            Some(table)
        } else {
            None
        };
        self.known_compact_size = Some(compact);
        let nonce = Arc::new(());
        Ok((
            BaseColorReloadLease {
                nonce: nonce.clone(),
                stamp,
                path: self
                    .recovery_source()
                    .ok_or_else(base_reload_stale)?
                    .to_path_buf(),
                row,
                slot,
                mesh,
                alpha_bits,
                owner: self.scene.objects[row].id.clone(),
                old: old.clone(),
                compact,
                table_len,
            },
            BaseColorReloadWork {
                nonce,
                budget,
                compact,
                old_slot: slot,
                old,
                shared_table,
            },
        ))
    }

    pub(super) fn base_color_reload_current(
        &self,
        row: usize,
        lease: &BaseColorReloadLease,
    ) -> bool {
        row == lease.row
            && self.base_color_stamp() == Some(lease.stamp)
            && self.recovery_source() == Some(lease.path.as_path())
            && self.preview.base_color_mesh(row) == Some(lease.mesh)
            && self.scene.images.len() == lease.table_len
            && self.scene.objects.get(row).is_some_and(|o| {
                o.id == lease.owner
                    && o.base_color_texture.is_some_and(|b| {
                        b.image == lease.slot
                            && b.filter.is_nearest()
                            && b.alpha_cutoff.is_none()
                            && b.alpha_factor.to_bits() == lease.alpha_bits
                    })
            })
            && self
                .scene
                .images
                .get(lease.slot)
                .is_some_and(|i| i.same_storage(&lease.old))
    }

    pub(super) fn finish_base_color_reload(
        &mut self,
        row: usize,
        lease: BaseColorReloadLease,
        ready: PreparedBaseColorReload,
    ) -> Result<bool> {
        if !Arc::ptr_eq(&lease.nonce, &ready.nonce) || !self.base_color_reload_current(row, &lease)
        {
            return Err(base_reload_stale().into());
        }
        if ready.shared_table.as_ref().is_some_and(|table| {
            table.len() != self.scene.images.len()
                || table
                    .iter()
                    .zip(&self.scene.images)
                    .any(|(a, b)| !a.same_storage(b))
        }) {
            return Err(base_reload_stale().into());
        }
        let Some((placement, image)) = ready.edit else {
            let target = self.base_color_target(row)?;
            if target.slot != lease.slot || !target.image.same_storage(&lease.old) {
                return Err(base_reload_stale().into());
            }
            return Ok(false);
        };
        let change = Change::BaseColorTexture(Box::new(BaseColorTextureChange {
            row,
            before_slot: lease.slot,
            before_table_len: lease.table_len,
            alpha_bits: lease.alpha_bits,
            owner: lease.owner,
            before: lease.old,
            after: image,
            placement,
            before_compact: lease.compact,
            after_compact: ready.compact,
        }));
        self.apply_change(&change, true)?;
        self.record(change);
        Ok(true)
    }

    fn apply_base_color_change(
        &mut self,
        change: &BaseColorTextureChange,
        forward: bool,
    ) -> Result<()> {
        let after_slot = change
            .placement
            .slot(change.before_slot, change.before_table_len);
        let (old_slot, next_slot, expected, next) = if forward {
            (
                change.before_slot,
                after_slot,
                &change.before,
                &change.after,
            )
        } else {
            (
                after_slot,
                change.before_slot,
                &change.after,
                &change.before,
            )
        };
        let appended = matches!(change.placement, BaseColorPlacement::Append);
        let expected_len = change.before_table_len + usize::from(appended && !forward);
        let target = self.base_color_target(change.row)?;
        if target.slot != old_slot
            || target.alpha_bits != change.alpha_bits
            || self.scene.objects[change.row].id != change.owner
            || !target.image.same_storage(expected)
            || self.scene.images.len() != expected_len
        {
            return Err(base_reload_stale().into());
        }
        let mesh = target.mesh;
        let next_matches = || {
            self.scene
                .images
                .get(next_slot)
                .is_some_and(|i| i.same_storage(next))
        };
        let mut pop_tail = false;
        match change.placement {
            BaseColorPlacement::Replace => {
                if self.base_color_other_users(change.row, old_slot) {
                    return Err(base_reload_stale().into());
                }
                self.scene.images[old_slot] = next.clone();
            }
            BaseColorPlacement::Reuse(_) => {
                if !next_matches() {
                    return Err(base_reload_stale().into());
                }
            }
            BaseColorPlacement::Append if forward => {
                if next_slot >= texture::MAX_IMAGES || next_slot != self.scene.images.len() {
                    return Err(base_reload_stale().into());
                }
                self.scene
                    .images
                    .try_reserve_exact(1)
                    .map_err(|_| base_reload_texture_error(texture::BUDGET))?;
                self.scene.images.push(next.clone());
            }
            BaseColorPlacement::Append => {
                // Undo may remove only the exact tail just verified above,
                // and only if no other base or data edge still owns it.
                if old_slot + 1 != expected_len
                    || !next_matches()
                    || self.base_color_other_users(change.row, old_slot)
                {
                    return Err(base_reload_stale().into());
                }
                pop_tail = true;
            }
        }
        // No fallible work after mutation. Leave all material factors, depth
        // coverage and unrelated paint/normal/MR as they already were.
        self.scene.objects[change.row]
            .base_color_texture
            .as_mut()
            .expect("checked OPAQUE base-color binding")
            .image = next_slot;
        self.world.meshes[mesh]
            .paint
            .as_mut()
            .expect("checked base-color paint")
            .image = next.clone();
        if pop_tail {
            self.scene.images.pop();
        }
        Ok(())
    }

    pub(super) fn dirty(&self) -> bool {
        self.saved_revision != Some(self.revision)
    }
    pub(super) fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }
    pub(super) fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }
    pub(super) fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// The original native-open path remains eligible while clean, but a
    /// legacy/preset start or a Save Copy is not a native open of that path.
    pub(super) fn recovery_source(&self) -> Option<&Path> {
        self.path().filter(|_| self.recovery_native)
    }

    pub(super) fn recovery_stamp(&self) -> Option<RecoveryStamp> {
        self.recovery_source()?;
        (self.authored_epoch != 0 && self.dirty()).then_some(RecoveryStamp {
            instance: self.instance,
            authored_epoch: self.authored_epoch,
            revision: self.revision,
        })
    }

    /// Serialize the current accepted edit as a normal native scene, without
    /// touching the original path, on-disk baseline, history or preview.
    pub(super) fn recovery_snapshot(
        &self,
        expected: RecoveryStamp,
    ) -> Result<Option<RecoverySnapshot>> {
        let Some(source) = self
            .recovery_source()
            .filter(|_| self.recovery_stamp() == Some(expected))
        else {
            return Ok(None);
        };
        self.scene.require_no_authored_rig_pose()?;
        self.scene.validate()?;
        let mut bytes = RecoveryBytes::default();
        serde_json::to_writer(&mut bytes, &self.scene)?;
        Ok(Some(RecoverySnapshot {
            stamp: expected,
            source: source.to_path_buf(),
            bytes: bytes.0,
        }))
    }

    fn static_material_resources_owned(&self, row: usize) -> bool {
        // Unlike the world/scene reference sharing for one owner, no authored
        // image may participate in another role or another object's binding.
        let mut used = [None::<&Image>; texture::MAX_IMAGES];
        let mut length = 0;
        for object in &self.scene.objects {
            for i in [
                object.base_color_texture.map(|b| b.image),
                object.normal_texture.as_ref().map(|b| b.image),
                object.metallic_roughness_texture.map(|b| b.image),
            ]
            .into_iter()
            .flatten()
            {
                let Some(image) = self.scene.images.get(i) else {
                    return false;
                };
                if length == used.len()
                    || used[..length]
                        .iter()
                        .flatten()
                        .any(|other| other.same_storage(image))
                {
                    return false;
                }
                used[length] = Some(image);
                length += 1;
            }
        }
        let target = &self.scene.objects[row];
        !self.scene.objects.iter().enumerate().any(|(i, other)| {
            if i == row {
                return false;
            }
            let shared_rgb = match (&target.geometry, &other.geometry) {
                (
                    Geometry::MeshCompactRgb { rgb: a, .. },
                    Geometry::MeshCompactRgb { rgb: b, .. },
                ) => Arc::ptr_eq(a, b),
                _ => false,
            };
            shared_rgb
                || target
                    .normal_texture
                    .as_ref()
                    .zip(other.normal_texture.as_ref())
                    .is_some_and(|(a, b)| Arc::ptr_eq(&a.tangents, &b.tangents))
        })
    }

    fn static_material_mesh_is_current(&self, o: &Object, mesh: &Mesh) -> bool {
        if material_bits(o.material) != material_bits(mesh.material)
            || o.double_sided != mesh.double_sided
            || o.geometry.static_material_shape()
                != Some((mesh.vertices.len(), mesh.indices.len(), mesh.uv.len()))
        {
            return false;
        }
        let matches_image = |i, image: &Image| {
            self.scene
                .images
                .get(i)
                .is_some_and(|old: &Image| old.same_storage(image))
        };
        let color = match (o.base_color_texture, mesh.paint.as_ref()) {
            (None, None) => true,
            (Some(authored), Some(drawn)) => {
                authored.alpha_cutoff.is_none()
                    && drawn.alpha_cutoff.is_none()
                    && authored.filter == drawn.filter
                    && authored.alpha_factor.to_bits() == drawn.alpha_factor.to_bits()
                    && matches_image(authored.image, &drawn.image)
            }
            _ => false,
        };
        let normal = match (o.normal_texture.as_deref(), mesh.normal_paint.as_deref()) {
            (None, None) => true,
            (Some(authored), Some(drawn)) => {
                matches_image(authored.image, &drawn.image)
                    && authored.scale.to_bits() == drawn.scale.value().to_bits()
                    && Arc::ptr_eq(&authored.tangents, &drawn.tangents)
            }
            _ => false,
        };
        let mr = match (
            o.metallic_roughness_texture,
            mesh.metallic_roughness.as_ref(),
        ) {
            (None, None) => true,
            (Some(authored), Some(drawn)) => matches_image(authored.image, drawn),
            _ => false,
        };
        let rgb = match (&o.geometry, mesh.vertex_rgb.as_ref()) {
            (Geometry::MeshCompactRgb { rgb, .. }, Some(drawn)) => Arc::ptr_eq(rgb, drawn),
            (Geometry::MeshCompactRgb { .. }, None) | (_, Some(_)) => false,
            (_, None) => true,
        };
        color && normal && mr && rgb
    }

    fn apply_static_material(&mut self, n: usize, field: Field, value: f32) -> Result<bool> {
        let object = self.scene.objects.get(n).ok_or("No object selected")?;
        let before = object.material;
        let mut after = before;
        let Some(next) = field.material_value_mut(&mut after) else {
            return Ok(false);
        };
        let Some(mesh) = self
            .preview
            .static_material_mesh(n)
            .filter(|_| self.base_color_preview_ready())
        else {
            return Ok(false);
        };
        if !self
            .world
            .meshes
            .get(mesh)
            .is_some_and(|drawn| self.static_material_mesh_is_current(object, drawn))
            || !self.static_material_resources_owned(n)
        {
            return Ok(false);
        }
        *next = value;
        object.validate_material(after, &format!("objects[{n}]"))?;
        let compact = {
            #[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
            let _material = material_edit_probe::span(2);
            let before_size = if let Some(size) = self.known_compact_size {
                size
            } else {
                #[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
                let _first = material_edit_probe::span(3);
                let Ok(size) = self.scene.compact_save_size() else {
                    // A legacy input can be over the compact limit while the
                    // prospective scene, checked by the old route, will fit.
                    return Ok(false);
                };
                size
            };
            checked_compact_delta(
                before_size,
                compact_field_bytes(&before)?,
                compact_field_bytes(&after)?,
            )?
        };
        // All fallible work precedes the in-place change. The same renderer
        // and normal frame/history/recovery publication path still run.
        self.scene.objects[n].material = after;
        self.world.meshes[mesh].material = after;
        self.known_compact_size = Some(compact);
        Ok(true)
    }

    fn apply_static_translation(&mut self, n: usize, field: Field, value: f32) -> Result<bool> {
        let object = self.scene.objects.get(n).ok_or("No object selected")?;
        let before = object.position;
        let mut after = before;
        let Some(next) = field.position_value_mut(&mut after) else {
            return Ok(false);
        };
        *next = value;
        let Some(slot) = self
            .preview
            .static_material_mesh(n)
            .filter(|_| self.base_color_preview_ready())
        else {
            return Ok(false);
        };
        let Some(authored) = AuthoredTranslation::direct(&object.geometry) else {
            return Ok(false);
        };
        if !after.is_finite()
            || after.abs().max_element() > 8192.
            || !self.world.meshes.get(slot).is_some_and(|mesh| {
                self.static_material_mesh_is_current(object, mesh)
                    && authored.is_current(before, mesh)
            })
            || !self.static_material_resources_owned(n)
        {
            return Ok(false);
        }
        // Run the same topology acceptance before compact-budget checking.
        // An invalid result goes through the legacy transaction, including
        // its exact first error and unchanged last-good world on refusal.
        if !authored.validates_rounded_topology(after)? {
            return Ok(false);
        }
        let before_size = if let Some(size) = self.known_compact_size {
            size
        } else {
            let Ok(size) = self.scene.compact_save_size() else {
                return Ok(false);
            };
            size
        };
        let size = checked_compact_delta(
            before_size,
            compact_field_bytes(&before)?,
            compact_field_bytes(&after)?,
        )?;
        // Everything fallible is complete. Use native placement from local
        // coordinates on every edit/undo, never add a delta to a rounded P.
        for (vertex, &local) in self.world.meshes[slot]
            .vertices
            .iter_mut()
            .zip(authored.positions)
        {
            vertex.position = after + local;
        }
        self.scene.objects[n].position = after;
        self.known_compact_size = Some(size);
        Ok(true)
    }

    fn apply(&mut self, n: usize, field: Field, value: f32) -> Result<()> {
        let applied = if matches!(field, Field::X | Field::Y | Field::Z) {
            self.apply_static_translation(n, field, value)?
        } else {
            self.apply_static_material(n, field, value)?
        };
        if applied {
            return Ok(());
        }
        let object = self.scene.objects.get_mut(n).ok_or("No object selected")?;
        let previous = std::mem::replace(field.value_mut(object).ok_or(NO_BEND)?, value);
        if let Err(error) = self.rebuild() {
            *field
                .value_mut(&mut self.scene.objects[n])
                .expect("validation does not remove the edited property") = previous;
            return Err(error);
        }
        self.known_compact_size = None;
        Ok(())
    }

    fn bend_anchor_mut(&mut self, n: usize, controller: &str) -> Option<&mut Vec3> {
        let Geometry::Human {
            point_bend: Some(b),
            ..
        } = &mut self.scene.objects.get_mut(n)?.geometry
        else {
            return None;
        };
        (b.id == controller).then_some(&mut b.anchor_m)
    }

    fn apply_bend_anchor(
        &mut self,
        n: usize,
        controller: &str,
        before: Vec3,
        after: Vec3,
    ) -> Result<()> {
        let anchor = self
            .bend_anchor_mut(n, controller)
            .ok_or("The named bend owner changed")?;
        if *anchor != before {
            return Err("The bend anchor changed".into());
        }
        *anchor = after;
        if let Err(error) = self.rebuild() {
            *self
                .bend_anchor_mut(n, controller)
                .expect("validation preserves the original controller") = before;
            return Err(error);
        }
        Ok(())
    }

    pub(super) fn edit_bend_anchor(
        &mut self,
        n: usize,
        actor: &str,
        expected: &PointBend,
        anchor: Vec3,
    ) -> Result<bool> {
        let object = self.scene.objects.get(n).ok_or("No object selected")?;
        if object.id != actor || object.geometry.point_bend() != Some(expected) {
            return Err("The named bend or its owner changed".into());
        }
        let before = expected.anchor_m;
        if before == anchor {
            return Ok(false);
        }
        let controller = expected.id.clone();
        self.apply_bend_anchor(n, &controller, before, anchor)?;
        self.record(Change::BendAnchor {
            object: n,
            controller,
            before,
            after: anchor,
        });
        Ok(true)
    }

    fn static_anchor_slot(&mut self, change: &StaticAnchorChange) -> Option<&mut Vec3> {
        self.scene
            .objects
            .get_mut(change.object)
            .filter(|o| o.id == change.owner)?
            .geometry
            .static_bend_anchor_mut(&change.controller)
    }

    fn apply_static_bend_anchor(
        &mut self,
        change: &StaticAnchorChange,
        forward: bool,
    ) -> Result<()> {
        let (before, after) = if forward {
            (change.before, change.after)
        } else {
            (change.after, change.before)
        };
        let anchor = self
            .static_anchor_slot(change)
            .ok_or("The static bend owner changed")?;
        if *anchor != before {
            return Err("The static bend anchor changed".into());
        }
        *anchor = after;
        if let Err(error) = self.rebuild() {
            *self
                .static_anchor_slot(change)
                .expect("validation preserves the original controller") = before;
            return Err(error);
        }
        Ok(())
    }

    pub(super) fn edit_static_bend_anchor(
        &mut self,
        object: usize,
        owner: &str,
        expected: &PointBend,
        anchor: Vec3,
    ) -> Result<bool> {
        let actual = self.scene.objects.get(object).ok_or("No object selected")?;
        if actual.id != owner || actual.geometry.static_point_bend() != Some(expected) {
            return Err("The static bend or its owner changed".into());
        }
        let before = expected.anchor_m;
        if before == anchor {
            return Ok(false);
        }
        let change = Box::new(StaticAnchorChange {
            object,
            owner: owner.to_owned(),
            controller: expected.id.clone(),
            before,
            after: anchor,
        });
        self.apply_static_bend_anchor(&change, true)?;
        self.record(Change::StaticBendAnchor(change));
        Ok(true)
    }

    fn authored_bend_slot(&mut self, n: usize, actor: &str) -> Option<&mut Option<PointBend>> {
        let object = self.scene.objects.get_mut(n).filter(|o| o.id == actor)?;
        let Geometry::Human { point_bend, .. } = &mut object.geometry else {
            return None;
        };
        Some(point_bend)
    }

    fn swap_authored_bend(
        &mut self,
        n: usize,
        actor: &str,
        expected: Option<&PointBend>,
        replacement: Option<PointBend>,
    ) -> Result<Option<PointBend>> {
        let slot = self
            .authored_bend_slot(n, actor)
            .ok_or("The named bend owner changed")?;
        if slot.as_ref() != expected {
            return Err("The named bend changed".into());
        }
        let previous = std::mem::replace(slot, replacement);
        if let Err(error) = self.rebuild() {
            *self
                .authored_bend_slot(n, actor)
                .expect("validation preserves the bend owner") = previous;
            return Err(error);
        }
        Ok(previous)
    }

    pub(super) fn clear_bend_controller(
        &mut self,
        n: usize,
        actor: &str,
        expected: &PointBend,
    ) -> Result<()> {
        let before = self
            .swap_authored_bend(n, actor, Some(expected), None)?
            .expect("an exact existing bend was required");
        self.record(Change::ClearBend {
            object: n,
            actor: actor.to_owned(),
            before: Box::new(before),
        });
        Ok(())
    }

    fn static_bend_owner(&mut self, n: usize, id: &str) -> Option<&mut Geometry> {
        self.scene
            .objects
            .get_mut(n)
            .filter(|object| object.id == id)
            .map(|object| &mut object.geometry)
    }

    fn swap_static_bend(
        &mut self,
        n: usize,
        owner: &str,
        expected: Option<&PointBend>,
        replacement: Option<PointBend>,
    ) -> Result<Option<PointBend>> {
        // Only clone the compact descriptor so a rejected rebuild can roll
        // back using the same checked append/pop; never snapshot source arrays.
        let installed = replacement.clone();
        let old = self
            .static_bend_owner(n, owner)
            .ok_or("The static bend owner changed")?
            .swap_static_point_bend(expected, replacement)?;
        if let Err(error) = self.rebuild() {
            self.static_bend_owner(n, owner)
                .expect("validation preserves the static owner")
                .swap_static_point_bend(installed.as_ref(), old)
                .expect("validation preserves the exact installed descriptor");
            return Err(error);
        }
        Ok(old)
    }

    pub(super) fn clear_static_bend_controller(
        &mut self,
        n: usize,
        owner: &str,
        expected: &PointBend,
    ) -> Result<()> {
        let before = self
            .swap_static_bend(n, owner, Some(expected), None)?
            .expect("an exact existing static bend was required");
        self.record(Change::ClearStaticBend {
            object: n,
            actor: owner.to_owned(),
            before: Box::new(before),
        });
        Ok(())
    }

    /// Validate the same complete before/after CPU worlds used by the window,
    /// keeping the visible world intact until the typed append has a real effect.
    pub(super) fn add_static_bend(
        &mut self,
        n: usize,
        owner: &str,
        proposed: PointBend,
    ) -> Result<()> {
        if !self
            .scene
            .objects
            .get(n)
            .is_some_and(|o| o.id == owner && o.can_add_static_bend())
        {
            return Err("The selected mesh no longer accepts a first bend".into());
        }
        let old_slot = self
            .preview
            .static_bend_mesh(n, &self.world)
            .ok_or("The static mesh no longer matches the viewport")?;
        self.static_bend_owner(n, owner)
            .ok_or("The static bend owner changed")?
            .swap_static_point_bend(None, Some(proposed.clone()))?;
        let next = (|| -> Result<_> {
            self.scene.validate_persistable()?;
            let (world, preview) =
                Preview::prepare_for(&self.scene, false, self.preview.active_actor())?;
            let new_slot = preview
                .static_bend_mesh(n, &world)
                .ok_or("The bent mesh no longer matches its source")?;
            let a = &self.world.meshes[old_slot];
            let b = &world.meshes[new_slot];
            if old_slot != new_slot
                || a.vertices.len() != b.vertices.len()
                || a.indices != b.indices
                || a.uv != b.uv
            {
                return Err("The bent mesh no longer matches its source".into());
            }
            if !a
                .vertices
                .iter()
                .zip(&b.vertices)
                .any(|(x, y)| x.position != y.position)
            {
                return Err("No vertex moves. Try another axis, angle or radius".into());
            }
            Ok((world, preview))
        })();
        match next {
            Ok((world, preview)) => {
                self.world = world;
                self.preview = preview;
                self.record(Change::AddStaticBend {
                    object: n,
                    actor: owner.to_owned(),
                    added: Box::new(proposed),
                });
                Ok(())
            }
            Err(error) => {
                self.static_bend_owner(n, owner)
                    .expect("validation preserves the static owner")
                    .swap_static_point_bend(Some(&proposed), None)
                    .expect("validation preserves the installed candidate");
                Err(error)
            }
        }
    }

    fn apply_yaw(&mut self, n: usize, before: YawState, after: YawState) -> Result<()> {
        let object = self
            .scene
            .objects
            .get_mut(n)
            .ok_or_else(|| yaw_error(n, "unsupported_yaw", YAW_SCOPE))?;
        let actual =
            YawState::of(object).ok_or_else(|| yaw_error(n, "unsupported_yaw", YAW_SCOPE))?;
        if actual != before {
            return Err(yaw_error(n, "stale_yaw", "mesh yaw changed before the edit").into());
        }
        after.install(&mut object.geometry);
        if let Err(error) = self.rebuild() {
            before.install(&mut self.scene.objects[n].geometry);
            return Err(error);
        }
        Ok(())
    }

    fn edit_yaw(&mut self, n: usize, value: f32) -> Result<bool> {
        let (min, max) = Modifier::ROTATION_DEG_RANGE;
        if !(min..=max).contains(&value) {
            return Err(yaw_error(
                n,
                "invalid_range",
                format!("yaw must be in {min}..={max} degrees"),
            )
            .into());
        }
        let before = self
            .scene
            .objects
            .get(n)
            .and_then(YawState::of)
            .ok_or_else(|| yaw_error(n, "unsupported_yaw", YAW_SCOPE))?;
        if before.degrees() == value {
            return Ok(false);
        }
        let after = before.changed_to(value);
        self.apply_yaw(n, before, after)?;
        self.record(Change::Yaw {
            object: n,
            before,
            after,
        });
        Ok(true)
    }

    pub(super) fn stock_top_controls(&self) -> Option<(usize, Vec3)> {
        let row = self.preview.stock_top_row(&self.scene)?;
        let object = self.scene.objects.get(row)?;
        let top = self
            .scene
            .stock_athletic_top
            .as_ref()
            .filter(|t| t.actor == object.id)?;
        Some((row, top.base_color))
    }

    pub(super) fn hold_stock_top(
        &mut self,
        row: usize,
        shown: StockTopView,
        pose: crate::rig::HeldStockTopPose,
    ) -> Result<bool> {
        Ok(self
            .preview
            .hold_stock_top(&self.scene, &mut self.world, row, shown, pose)?)
    }

    pub(super) fn stock_transport(
        &mut self,
        row: usize,
        shown: StockTopState,
        action: StockTransportAction,
        now: Instant,
    ) -> std::result::Result<bool, SceneError> {
        self.preview
            .stock_transport(&self.scene, row, shown, action, now)
    }

    pub(super) fn tick_stock(
        &mut self,
        row: usize,
        now: Instant,
    ) -> std::result::Result<Option<StockStep>, SceneError> {
        self.preview
            .tick_stock(&self.scene, &mut self.world, row, now)
    }

    pub(super) fn rollback_stock(
        &mut self,
        step: StockStep,
    ) -> std::result::Result<(), SceneError> {
        self.preview
            .rollback_stock(&self.scene, &mut self.world, step)
    }

    fn apply_stock_top_color(&mut self, actor: &str, before: Vec3, after: Vec3) -> Result<()> {
        let row = self
            .preview
            .stock_top_row(&self.scene)
            .filter(|&i| self.scene.objects.get(i).is_some_and(|o| o.id == actor))
            .ok_or("The stock top owner changed")?;
        let slot = self
            .preview
            .stock_top_mesh(&self.world, row)
            .filter(|&slot| self.world.meshes[slot].material.base_color == before)
            .ok_or("The retained stock top no longer matches the editable color")?;
        self.scene.swap_stock_top_color(actor, before, after)?;
        // The slot was checked above. A tint does not refresh preview geometry
        // or alter light/coverage; the existing renderer can reuse its shadows.
        self.world.meshes[slot].material.base_color = after;
        Ok(())
    }

    pub(super) fn edit_stock_top_color(&mut self, selected: usize, next: Vec3) -> Result<bool> {
        let (row, before) = self
            .stock_top_controls()
            .ok_or("No stock top for the selected owner")?;
        if row != selected {
            return Err("Select the stock top owner first".into());
        }
        if before == next {
            return Ok(false);
        }
        let actor = self.scene.objects[row].id.clone();
        self.apply_stock_top_color(&actor, before, next)?;
        self.record(Change::StockTopColor {
            actor,
            before,
            after: next,
        });
        Ok(true)
    }

    fn apply_stock_top_texture(
        &mut self,
        actor: &str,
        expected: &StockTopTexture,
        next: &StockTopTexture,
    ) -> Result<()> {
        let row = self
            .preview
            .stock_top_row(&self.scene)
            .filter(|&i| self.scene.objects.get(i).is_some_and(|o| o.id == actor))
            .ok_or("The stock top owner changed")?;
        self.preview.swap_stock_top_texture(
            &mut self.scene,
            &mut self.world,
            row,
            expected,
            next.clone(),
        )?;
        Ok(())
    }

    pub(super) fn begin_stock_top_reload(
        &self,
        selected: usize,
        displayed: StockTopView,
    ) -> crate::Result<(StockTopReloadLease, StockTopReloadWork)> {
        let state = self
            .preview
            .stock_top_state()
            .filter(|s| s.raster == displayed)
            .ok_or_else(stale_stock_top_reload)?;
        if self.preview.stock_top_row(&self.scene) != Some(selected)
            || self.preview.stock_top_mesh(&self.world, selected).is_none()
        {
            return Err(stale_stock_top_reload());
        }
        let top = self
            .scene
            .stock_athletic_top
            .as_ref()
            .ok_or_else(stale_stock_top_reload)?;
        let old = top.texture.as_ref().ok_or_else(|| {
            crate::error(
                "stock_top_texture_required",
                "stock_athletic_top.texture",
                "the selected stock top must own an embedded atlas PNG",
            )
        })?;
        let compact_size = self
            .stock_top_compact_size
            .ok_or_else(|| crate::error("budget_exceeded", "$", "compact project exceeds 2 MiB"))?;
        let budget = self.scene.stock_top_reload_budget(old, compact_size)?;
        let nonce = Arc::new(());
        let lease = StockTopReloadLease {
            nonce: nonce.clone(),
            document: self.view_revision(),
            authored_epoch: self.authored_epoch,
            lifetime: state.lifetime,
            row: selected,
            actor: top.actor.clone(),
            old: old.clone(),
        };
        let work = StockTopReloadWork {
            nonce,
            budget,
            old: old.clone(),
        };
        Ok((lease, work))
    }

    pub(super) fn stock_top_reload_current(
        &self,
        selected: usize,
        lease: &StockTopReloadLease,
    ) -> bool {
        selected == lease.row
            && self.view_revision() == lease.document
            && self.authored_epoch == lease.authored_epoch
            && self
                .preview
                .stock_top_state()
                .is_some_and(|s| s.lifetime == lease.lifetime)
            && self.preview.stock_top_row(&self.scene) == Some(selected)
            && self
                .scene
                .stock_athletic_top
                .as_ref()
                .filter(|top| top.actor == lease.actor)
                .and_then(|top| top.texture.as_ref())
                .is_some_and(|old| old.same_storage(&lease.old))
    }

    pub(super) fn finish_stock_top_reload(
        &mut self,
        selected: usize,
        displayed: StockTopView,
        lease: StockTopReloadLease,
        prepared: PreparedStockTopReload,
    ) -> Result<bool> {
        if !Arc::ptr_eq(&lease.nonce, &prepared.nonce)
            || !self.stock_top_reload_current(selected, &lease)
            || self.preview.stock_top_view() != Some(displayed)
            || self.preview.stock_top_mesh(&self.world, selected).is_none()
        {
            return Err(stale_stock_top_reload().into());
        }
        let Some(next) = prepared.texture else {
            return Ok(false);
        };
        // Only this sealed, strictly decoded allocation can reach the
        // commit. The ordinary edit independently rechecks size, budgets,
        // and the live painted mesh. Its decoder sees this same warm cache.
        self.edit_stock_top_texture(selected, next)
    }

    pub(super) fn edit_stock_top_texture(
        &mut self,
        selected: usize,
        next: StockTopTexture,
    ) -> Result<bool> {
        let row = self
            .preview
            .stock_top_row(&self.scene)
            .ok_or("No stock top for the selected owner")?;
        if row != selected {
            return Err("Select the stock top owner first".into());
        }
        let actor = self
            .scene
            .objects
            .get(row)
            .filter(|actor| crate::rig::HeldStockTop::supports(actor))
            .ok_or("The stock top owner changed")?;
        let before = self
            .scene
            .stock_athletic_top
            .as_ref()
            .and_then(|top| top.texture.as_ref())
            .ok_or("The selected stock top has no embedded texture to replace")?;
        if before == &next {
            // Equal authored bytes do not replace the proven image identity,
            // advance revision or erase an available redo.
            self.preview
                .stock_top_mesh(&self.world, row)
                .ok_or("The retained stock top no longer matches its texture")?;
            return Ok(false);
        }
        let change = Change::StockTopTexture(Box::new(StockTopTextureChange {
            actor: actor.id.clone(),
            before: before.clone(),
            after: next,
        }));
        self.apply_change(&change, true)?;
        self.record(change);
        Ok(true)
    }

    fn rebuild(&mut self) -> Result<()> {
        #[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
        let persist = material_edit_probe::span(0);
        self.scene.validate_persistable()?;
        #[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
        drop(persist);
        #[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
        let _preview = material_edit_probe::span(1);
        self.replace_preview(self.preview.is_live())
    }

    fn replace_preview(&mut self, live: bool) -> Result<()> {
        let (world, mut preview) =
            Preview::prepare_for(&self.scene, live, self.preview.active_actor())?;
        #[cfg(test)]
        if std::mem::take(&mut self.reject_next_prepared_preview) {
            return Err("injected prepared preview refusal".into());
        }
        let previous = std::mem::replace(&mut self.world, world);
        preview.retain_until_ready(&mut self.preview, previous);
        self.preview = preview;
        Ok(())
    }

    pub(super) fn select_preview_actor(&mut self, actor: &str) -> Result<bool> {
        Ok(self
            .preview
            .select_actor(&self.scene, &mut self.world, actor)?)
    }

    pub(super) fn toggle_streaming(&mut self) -> Result<()> {
        if self.preview.terrain_available {
            self.replace_preview(!self.preview.is_live())?;
        }
        Ok(())
    }

    fn apply_change(&mut self, change: &Change, forward: bool) -> Result<()> {
        match change {
            Change::LiveBatch(c) => c.apply(self, forward),
            Change::Property {
                object,
                field,
                before,
                after,
            } => self.apply(*object, *field, if forward { *after } else { *before }),
            Change::BendAnchor {
                object,
                controller,
                before,
                after,
            } => {
                let (current, next) = if forward {
                    (*before, *after)
                } else {
                    (*after, *before)
                };
                self.apply_bend_anchor(*object, controller, current, next)
            }
            Change::StaticBendAnchor(change) => self.apply_static_bend_anchor(change, forward),
            Change::ClearBend {
                object,
                actor,
                before,
            } => {
                let (expected, replacement) = if forward {
                    (Some(before.as_ref()), None)
                } else {
                    (None, Some(before.as_ref().clone()))
                };
                self.swap_authored_bend(*object, actor, expected, replacement)?;
                Ok(())
            }
            Change::ClearStaticBend {
                object,
                actor,
                before,
            } => {
                let (expected, replacement) = if forward {
                    (Some(before.as_ref()), None)
                } else {
                    (None, Some(before.as_ref().clone()))
                };
                self.swap_static_bend(*object, actor, expected, replacement)?;
                Ok(())
            }
            Change::AddStaticBend {
                object,
                actor,
                added,
            } => {
                let (expected, replacement) = if forward {
                    (None, Some(added.as_ref().clone()))
                } else {
                    (Some(added.as_ref()), None)
                };
                self.swap_static_bend(*object, actor, expected, replacement)?;
                Ok(())
            }
            Change::StockTopColor {
                actor,
                before,
                after,
            } => {
                let (expected, next) = if forward {
                    (*before, *after)
                } else {
                    (*after, *before)
                };
                self.apply_stock_top_color(actor, expected, next)
            }
            Change::StockTopTexture(c) => {
                let (expected, next) = if forward {
                    (&c.before, &c.after)
                } else {
                    (&c.after, &c.before)
                };
                self.apply_stock_top_texture(&c.actor, expected, next)
            }
            Change::BaseColorTexture(c) => self.apply_base_color_change(c, forward),
            Change::BaseColorAttach(c) => self.apply_base_color_attach(c, forward),
            Change::BaseColorClear(c) => self.apply_base_color_clear(c, forward),
            Change::StartupAssetMerge(c) => c.apply(self, forward),
            Change::Yaw {
                object,
                before,
                after,
            } => {
                let (current, next) = if forward {
                    (*before, *after)
                } else {
                    (*after, *before)
                };
                self.apply_yaw(*object, current, next)
            }
            Change::Item { index, item, added } => {
                let insert = *added == forward;
                if insert {
                    self.scene.objects.insert(*index, (**item).clone());
                    if let Err(e) = self.rebuild() {
                        self.scene.objects.remove(*index);
                        return Err(e);
                    }
                } else {
                    let old = self.scene.objects.remove(*index);
                    if let Err(e) = self.rebuild() {
                        self.scene.objects.insert(*index, old);
                        return Err(e);
                    }
                }
                Ok(())
            }
        }
    }

    fn measure_stock_top_compact_size(scene: &Scene) -> Option<usize> {
        scene.stock_athletic_top.as_ref()?.texture.as_ref()?;
        scene.compact_save_size().ok()
    }

    fn note_authored_edit(&mut self, change: &Change, forward: bool) {
        self.authored_epoch = self
            .authored_epoch
            .checked_add(1)
            .expect("editor authored epoch exhausted");
        self.known_compact_size = match change {
            Change::BaseColorTexture(change) => Some(if forward {
                change.after_compact
            } else {
                change.before_compact
            }),
            Change::BaseColorAttach(change) => Some(if forward {
                change.after_compact
            } else {
                change.before_compact
            }),
            Change::BaseColorClear(change) => {
                if forward {
                    change.after_compact
                } else {
                    change.before_compact
                }
            }
            // apply() either installed an exact scalar delta or invalidated
            // the prior cache after the ordinary reconstruction succeeded.
            Change::Property { .. } => self.known_compact_size,
            _ => None,
        };
        self.stock_top_compact_size = match (self.stock_top_compact_size, change) {
            (Some(size), Change::StockTopTexture(change)) => {
                let (old, next) = if forward {
                    (&change.before, &change.after)
                } else {
                    (&change.after, &change.before)
                };
                size.checked_sub(old.encoded_len())
                    .and_then(|fixed| fixed.checked_add(next.encoded_len()))
                    .filter(|&n| n <= MAX_SCENE_BYTES)
            }
            _ => Self::measure_stock_top_compact_size(&self.scene),
        };
    }

    fn record(&mut self, change: Change) {
        self.note_authored_edit(&change, true);
        self.undo.push_back(Delta {
            change,
            before_revision: self.revision,
            after_revision: self.next_revision,
        });
        self.revision = self.next_revision;
        self.next_revision += 1;
        self.redo.clear();
        while self.undo.len() > HISTORY
            || self
                .undo
                .iter()
                .map(|d| d.change.heap_bytes())
                .sum::<usize>()
                > HISTORY_HEAP_BYTES
        {
            self.undo.pop_front();
        }
    }

    pub(super) fn add_primitive(&mut self, selected: usize, sphere: bool) -> Result<usize> {
        use crate::scene::Material;
        use glam::Vec3;
        let kind = if sphere { "sphere" } else { "box" };
        let geometry = if sphere {
            Geometry::Sphere {
                radius: 0.65,
                segments: 32,
            }
        } else {
            Geometry::Box {
                size: Vec3::splat(1.15),
            }
        };
        let position = if self.scene.objects.is_empty() {
            self.scene.camera.target
        } else {
            self.scene
                .objects
                .get(selected)
                .ok_or("No object selected")?
                .position
                + Vec3::new(1.6, 0.75, 0.6)
        }
        .clamp(Vec3::splat(-8192.), Vec3::splat(8192.));
        let item = Object {
            double_sided: false,
            normal_texture: None,
            metallic_roughness_texture: None,
            base_color_texture: None,
            id: self.unique_id(kind),
            position,
            geometry,
            material: Material {
                base_color: Vec3::new(0.62, 0.21, 0.06),
                roughness: 0.4,
                metallic: 0.05,
            },
        };
        self.insert(item)
    }

    pub(super) fn insert_library_object(
        &mut self,
        asset: super::studio::Asset,
        ground: Vec3,
    ) -> Result<usize> {
        let (geometry, half_height) = asset.descriptor();
        let kind = asset.label().to_ascii_lowercase();
        let position = ground + Vec3::Y * half_height;
        self.insert(Object {
            double_sided: false,
            base_color_texture: None,
            metallic_roughness_texture: None,
            normal_texture: None,
            id: self.unique_id(&kind),
            position,
            geometry,
            material: Material {
                base_color: Vec3::new(0.52, 0.28, 0.12),
                roughness: 0.45,
                metallic: 0.05,
            },
        })
    }

    pub(super) fn duplicate(&mut self, selected: usize) -> Result<usize> {
        let mut object = self
            .scene
            .objects
            .get(selected)
            .ok_or("No object selected")?
            .clone();
        object.id = self.unique_id("copy");
        object.position.x = (object.position.x + 0.5).min(8192.);
        self.insert(object)
    }

    fn unique_id(&self, prefix: &str) -> String {
        for n in 1.. {
            let id = format!("{prefix}_{n}");
            if !self.scene.objects.iter().any(|obj| obj.id == id) {
                return id;
            }
        }
        unreachable!()
    }

    fn insert(&mut self, item: Object) -> Result<usize> {
        let index = self.scene.objects.len();
        let change = Change::Item {
            index,
            item: Box::new(item),
            added: true,
        };
        self.apply_change(&change, true)?;
        self.record(change);
        Ok(index)
    }

    pub(super) fn delete(&mut self, index: usize) -> Result<usize> {
        let item = self.scene.objects.get(index).ok_or("No object selected")?;
        if self.scene.objects.len() == 1 {
            return Err("The final object cannot be deleted".into());
        }
        let change = Change::Item {
            index,
            item: Box::new(item.clone()),
            added: false,
        };
        self.apply_change(&change, true)?;
        self.record(change);
        Ok(index.min(self.scene.objects.len() - 1))
    }

    pub(super) fn edit(&mut self, n: usize, field: Field, value: f32) -> Result<bool> {
        if field == Field::Yaw {
            return self.edit_yaw(n, value);
        }
        let (min, max) = field.bounds();
        if !(min..=max).contains(&value) {
            return Err(format!("{} must be in {min}..{max}", field.name()).into());
        }
        let before = field
            .get(self.scene.objects.get(n).ok_or("No object selected")?)
            .ok_or(NO_BEND)?;
        if before == value {
            return Ok(false);
        }
        self.apply(n, field, value)?;
        self.record(Change::Property {
            object: n,
            field,
            before,
            after: value,
        });
        Ok(true)
    }

    pub(super) fn next_history_paint_only(&self, undo: bool) -> bool {
        let next = if undo {
            self.undo.back()
        } else {
            self.redo.last()
        };
        next.is_some_and(|delta| {
            matches!(
                &delta.change,
                Change::BaseColorTexture(_)
                    | Change::BaseColorAttach(_)
                    | Change::BaseColorClear(_)
            )
        })
    }

    pub(super) fn undo(&mut self) -> Result<bool> {
        let Some(d) = self.undo.pop_back() else {
            return Ok(false);
        };
        if let Err(e) = self.apply_change(&d.change, false) {
            self.undo.push_back(d);
            return Err(e);
        }
        self.revision = d.before_revision;
        self.note_authored_edit(&d.change, false);
        self.redo.push(d);
        Ok(true)
    }

    pub(super) fn redo(&mut self) -> Result<bool> {
        let Some(d) = self.redo.pop() else {
            return Ok(false);
        };
        if let Err(e) = self.apply_change(&d.change, true) {
            self.redo.push(d);
            return Err(e);
        }
        self.revision = d.after_revision;
        self.note_authored_edit(&d.change, true);
        self.undo.push_back(d);
        Ok(true)
    }

    pub(super) fn save(&mut self) -> Result<PathBuf> {
        self.scene.validate_persistable()?;
        let mut bytes = serde_json::to_vec(&self.scene)?;
        if bytes.len() < MAX_SCENE_BYTES {
            bytes.push(b'\n');
        }
        let path = if let Some(path) = &self.path {
            if Some(read_project(path)?.as_slice()) != self.baseline.as_deref() {
                return Err(
                    "Project changed on disk. Use Save as copy to keep both versions.".into(),
                );
            }
            write_atomic(path, |file| Ok(file.write_all(&bytes)?))?;
            path.clone()
        } else {
            save_new(&bytes)?
        };
        self.path = Some(path.clone());
        self.baseline = Some(bytes);
        self.saved_revision = Some(self.revision);
        Ok(path)
    }

    pub(super) fn save_copy(&mut self) -> Result<PathBuf> {
        let old_path = self.path.take();
        match self.save() {
            Ok(path) => {
                self.recovery_native = false;
                Ok(path)
            }
            Err(e) => {
                self.path = old_path;
                Err(e)
            }
        }
    }

    pub(super) fn memory_bytes(&self) -> usize {
        self.world.memory_bytes()
            + self.preview.memory_bytes()
            + self.scene.objects.capacity() * size_of::<Object>()
            + self.scene.objects.iter().map(object_heap).sum::<usize>()
            + self
                .scene
                .stock_athletic_top
                .as_ref()
                .map_or(0, |t| t.actor.capacity())
            + self
                .undo
                .iter()
                .chain(self.redo.iter())
                .map(|d| d.change.heap_bytes())
                .sum::<usize>()
            + self.baseline.as_ref().map_or(0, Vec::capacity)
            + (self.undo.capacity() + self.redo.capacity()) * size_of::<Delta>()
    }
}

/// One serialization pass with an exact native file-size ceiling, including
/// a checkpoint whose compact representation is exactly 2 MiB.
#[derive(Default)]
struct RecoveryBytes(Vec<u8>);

impl Write for RecoveryBytes {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let len = self.0.len();
        if bytes.len() > MAX_SCENE_BYTES - len {
            return Err(io::Error::other("Recovery checkpoint exceeds 2 MiB"));
        }
        let required = len + bytes.len();
        let capacity = self.0.capacity();
        if required > capacity {
            let next = capacity
                .saturating_mul(2)
                .max(required)
                .clamp(128, MAX_SCENE_BYTES);
            self.0
                .try_reserve_exact(next - len)
                .map_err(io::Error::other)?;
        }
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn read_project(path: &Path) -> Result<Vec<u8>> {
    let meta = fs::metadata(path)?;
    if !meta.is_file() || meta.len() > MAX_SCENE_BYTES as u64 {
        return Err(
            "Project file is not a regular scene document or exceeds its size limit".into(),
        );
    }
    let mut bytes = Vec::with_capacity(meta.len() as usize);
    File::open(path)?
        .take(MAX_SCENE_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > MAX_SCENE_BYTES {
        return Err("Project file exceeds its size limit".into());
    }
    #[cfg(test)]
    crate::native_open_counts::completed_read(bytes.len());
    Ok(bytes)
}

fn save_new(bytes: &[u8]) -> Result<PathBuf> {
    let path = PathBuf::from(format!(
        "rozz-project-{}-{}.json",
        std::process::id(),
        stamp()
    ));
    // A new document must not replace anything, even on a filename collision.
    let mut options = File::options();
    options.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&path)?;
    let saved = file.write_all(bytes).and_then(|()| file.sync_all());
    drop(file);
    if let Err(e) = saved {
        let _ = fs::remove_file(&path);
        return Err(e.into());
    }
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::scene::{CsgStep, Modifier, Solid};
    use glam::{Vec2, Vec3};

    fn triangle(packed: bool, vector_capacity: usize) -> Geometry {
        let mut positions = Vec::with_capacity(vector_capacity);
        positions.extend([Vec3::ZERO, Vec3::X, Vec3::Y]);
        let mut normals = Vec::with_capacity(vector_capacity);
        normals.extend([Vec3::Z; 3]);
        let mut indices = Vec::with_capacity(7);
        indices.extend([0, 1, 2]);
        let mut uv = Vec::with_capacity(5);
        uv.extend([Vec2::ZERO, Vec2::X, Vec2::Y]);
        if packed {
            Geometry::MeshPacked {
                positions,
                indices,
                normals,
                uv,
            }
        } else {
            Geometry::Mesh {
                positions,
                indices,
                normals,
                uv,
            }
        }
    }

    fn with_modifier(source: Geometry) -> Geometry {
        let mut modifiers = Vec::with_capacity(4);
        modifiers.push(Modifier::Rotate {
            degrees: Vec3::ZERO,
        });
        Geometry::Modified {
            source: Box::new(source),
            modifiers,
        }
    }

    #[test]
    fn memory_counts_direct_and_modified_mesh_buffers_by_capacity() {
        let Geometry::MeshPacked {
            positions,
            indices,
            normals,
            uv,
        } = triangle(true, 11)
        else {
            unreachable!();
        };
        let compact = Geometry::MeshCompact {
            positions,
            indices,
            normals,
            uv,
        };
        for geometry in [triangle(false, 11), triangle(true, 11), compact] {
            let mut item = Scene::demo().objects.remove(0);
            item.geometry = geometry;
            let direct = item.id.capacity()
                + 22 * size_of::<Vec3>()
                + 7 * size_of::<u32>()
                + 5 * size_of::<Vec2>();
            assert_eq!(object_heap(&item), direct);
            item.geometry = with_modifier(item.geometry);
            assert_eq!(
                object_heap(&item),
                direct + size_of::<Geometry>() + 4 * size_of::<Modifier>()
            );
        }
    }

    #[test]
    fn memory_counts_modified_procedural_descriptors() {
        let mut profile = Vec::with_capacity(7);
        profile.extend([[0.5, 0.0], [0.75, 1.0]]);
        let base = Solid::Sphere {
            center: Vec3::ZERO,
            radius: 1.0,
        };
        for (geometry, buffer_bytes) in [
            (
                Geometry::Lathe {
                    profile,
                    segments: 16,
                },
                7 * size_of::<[f32; 2]>(),
            ),
            (
                Geometry::Csg {
                    base,
                    operations: Vec::with_capacity(3),
                    resolution: 16,
                },
                3 * size_of::<CsgStep>(),
            ),
        ] {
            let mut item = Scene::demo().objects.remove(0);
            item.geometry = with_modifier(geometry);
            assert_eq!(
                object_heap(&item),
                item.id.capacity()
                    + size_of::<Geometry>()
                    + 4 * size_of::<Modifier>()
                    + buffer_bytes
            );
        }
    }

    #[test]
    fn memory_budget_evicts_oldest_modified_mesh_from_undo() {
        let mut doc = Document::new(Scene::demo(), None).unwrap();
        let initial = doc.scene.objects.len();
        for (id, packed) in [("first", false), ("second", true)] {
            let mut item = doc.scene.objects[0].clone();
            item.id = id.into();
            // A legal three-vertex mesh; together its two spare Vec3 buffers
            // reserve 4.5 MiB. Two edits exceed the 8 MiB history budget.
            item.geometry = with_modifier(triangle(packed, 192 * 1024));
            doc.insert(item).unwrap();
        }
        assert!(doc.undo().unwrap());
        assert_eq!(doc.scene.objects.len(), initial + 1);
        assert_eq!(doc.scene.objects[initial].id, "first");
        assert!(
            !doc.undo().unwrap(),
            "the oldest mesh must have left history"
        );
        assert!(doc.redo().unwrap());
        assert_eq!(doc.scene.objects[initial + 1].id, "second");
    }

    #[test]
    fn change_rebuilds_scene_and_undo_returns_to_clean() {
        let mut doc = Document::new(Scene::demo(), None).unwrap();
        let base = doc.world.meshes[0].vertices[0].position;
        assert!(doc.edit(0, Field::X, 1.25).unwrap());
        assert!(doc.dirty());
        assert_eq!(doc.world.meshes[0].vertices[0].position.x, base.x + 1.25);
        assert!(doc.undo().unwrap());
        assert!(!doc.dirty());
        assert_eq!(doc.world.meshes[0].vertices[0].position, base);
        assert!(doc.redo().unwrap());
        assert!(doc.dirty());
    }

    #[test]
    fn rejected_edit_leaves_mesh_history_and_dirty_state_unchanged() {
        let mut doc = Document::new(Scene::demo(), None).unwrap();
        let base = doc.scene.objects[0].material;
        assert!(doc.edit(0, Field::Red, f32::NAN).is_err());
        assert!(doc.edit(0, Field::Red, 1.2).is_err());
        assert!(doc.edit(0, Field::Y, 9000.).is_err());
        assert!(!doc.edit(0, Field::Red, base.base_color.x).unwrap());
        assert_eq!(doc.scene.objects[0].material, base);
        assert!(!doc.dirty() && !doc.can_undo());
    }

    #[test]
    fn edits_after_undo_drop_the_redo_branch() {
        let mut doc = Document::new(Scene::demo(), None).unwrap();
        doc.edit(0, Field::Metal, 0.5).unwrap();
        doc.undo().unwrap();
        doc.edit(0, Field::Metal, 0.75).unwrap();
        assert!(!doc.can_redo());
    }

    struct OpenScratch(PathBuf);

    impl OpenScratch {
        fn new() -> Self {
            use std::sync::atomic::{AtomicUsize, Ordering};
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!(
                "rozz native open {} {} {}",
                std::process::id(),
                stamp(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }

        fn file(&self, name: &str) -> PathBuf {
            self.0.join(name)
        }
    }

    impl Drop for OpenScratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn window_args(path: &Path, append: &[&str]) -> Vec<String> {
        ["window", "--scene", path.to_str().unwrap()]
            .into_iter()
            .chain(append.iter().copied())
            .map(str::to_owned)
            .collect()
    }

    #[derive(Debug, PartialEq, Eq)]
    struct PreviewEvidence {
        rgb: Vec<u32>,
        depth_bits: Vec<u32>,
        png: Vec<u8>,
    }

    fn preview_evidence(document: &Document, path: &Path) -> PreviewEvidence {
        use crate::{output::write_png, render::Renderer};
        let (width, height) = (129, 73);
        let mut renderer = Renderer::new();
        renderer.enable_replay_phases();
        let rgb = renderer
            .render(&document.world, &document.world.camera, width, height)
            .unwrap()
            .to_vec();
        let (_, depth) = renderer.replay_frame();
        assert_eq!(rgb.len(), (width * height) as usize);
        assert_eq!(depth.len(), rgb.len());
        assert!(rgb.iter().any(|&pixel| pixel != rgb[0]));
        assert!(depth.iter().any(|&z| z.is_finite() && z > 0.0));
        let depth_bits = depth.iter().copied().map(f32::to_bits).collect();
        write_png(path, width, height, &rgb).unwrap();
        let png = fs::read(path).unwrap();
        let mut reader = png::Decoder::new(png.as_slice()).read_info().unwrap();
        let mut bytes = vec![0; reader.output_buffer_size()];
        let info = reader.next_frame(&mut bytes).unwrap();
        assert_eq!((info.width, info.height), (width, height));
        assert_eq!(info.color_type, png::ColorType::Rgb);
        assert_eq!(info.bit_depth, png::BitDepth::Eight);
        assert_eq!(info.buffer_size(), 3 * rgb.len());
        let (rgb_pixels, residue) = bytes[..info.buffer_size()].as_chunks::<3>();
        assert!(residue.is_empty());
        assert!(rgb_pixels
            .iter()
            .zip(&rgb)
            .all(|(png, packed)| png == &packed.to_be_bytes()[1..]));
        drop(reader);
        PreviewEvidence {
            rgb,
            depth_bits,
            png,
        }
    }

    fn same_open_preview(old: &Document, new: &Document) {
        assert_eq!(
            serde_json::to_vec(&old.scene).unwrap(),
            serde_json::to_vec(&new.scene).unwrap()
        );
        assert_eq!(old.world.camera, new.world.camera);
        assert_eq!(old.world.light, new.world.light);
        assert_eq!(old.world.meshes, new.world.meshes);
        // Mesh equality is numeric; explicitly retain exact position, normal,
        // and UV bit patterns (including any signed zero) and ordered indices.
        for (old, new) in old.world.meshes.iter().zip(&new.world.meshes) {
            let vertices = |v: &crate::scene::Vertex| {
                (
                    v.position.to_array().map(f32::to_bits),
                    v.normal.to_array().map(f32::to_bits),
                )
            };
            assert!(old
                .vertices
                .iter()
                .map(vertices)
                .eq(new.vertices.iter().map(vertices)));
            let uv_bits = |v: &glam::Vec2| v.to_array().map(f32::to_bits);
            assert!(old.uv.iter().map(uv_bits).eq(new.uv.iter().map(uv_bits)));
            assert_eq!(old.indices, new.indices);
        }
    }

    #[test]
    fn plain_native_open_reads_parses_and_validates_descriptors_once() {
        use crate::native_open_counts::{measure, Counts};
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let scratch = OpenScratch::new();
        for name in ["dense-forest.scene.json", "modeling.scene.json"] {
            let path = root.join("examples").join(name);
            let bytes = fs::metadata(&path).unwrap().len() as usize;
            let args = window_args(&path, &[]);
            let opts = crate::Options::parse(&args).unwrap();
            let (legacy, before) = measure(|| {
                let (scene, _) = crate::scene_input(&opts).unwrap();
                Document::new(scene, Some(path)).unwrap()
            });
            let (document, after) = measure(|| {
                Document::from_window_input(crate::window_input(&opts).unwrap()).unwrap()
            });
            assert_eq!(
                before,
                Counts {
                    files: 2,
                    bytes: 2 * bytes,
                    parses: 2,
                    descriptors: 3
                }
            );
            assert_eq!(
                after,
                Counts {
                    files: 1,
                    bytes,
                    parses: 1,
                    descriptors: 1
                }
            );
            assert!(!legacy.dirty() && !document.dirty());
            assert_eq!(legacy.baseline, document.baseline);
            same_open_preview(&legacy, &document);
            assert_eq!(
                preview_evidence(&legacy, &scratch.file(&format!("before-{name}.png"))),
                preview_evidence(&document, &scratch.file(&format!("after-{name}.png"))),
            );
            eprintln!("{name}: {before:?} -> {after:?}, identical scene/mesh/RGB/depth/PNG");
        }
    }

    #[test]
    fn native_open_of_painted_stock_top_checks_descriptors_once_and_shares_inflated_png() {
        use crate::native_open_counts::{measure, Counts};
        use crate::rig::HeldStockTopPose;

        let scratch = OpenScratch::new();
        let path = scratch.file("painted stock top.json");
        let raw_png = include_bytes!("../examples/stock-top-detail-256.png");
        let mut source =
            Scene::parse(include_str!("../examples/human-stock-top.scene.json")).unwrap();
        source
            .attach_stock_top_texture(StockTopTexture::from_png(raw_png.to_vec()).unwrap())
            .unwrap();
        let encoded = serde_json::to_string(&source).unwrap();
        fs::write(&path, encoded.as_bytes()).unwrap();
        let args = window_args(&path, &[]);
        let opts = crate::Options::parse(&args).unwrap();
        // Keep the public checked parse and preview route as the pixel oracle;
        // it deliberately still validates both steps and has no path to reread.
        let (legacy, control) =
            measure(|| Document::new(Scene::parse(&encoded).unwrap(), None).unwrap());
        let (native, optimized) =
            measure(|| Document::from_window_input(crate::window_input(&opts).unwrap()).unwrap());
        assert_eq!(
            control,
            Counts {
                files: 0,
                bytes: 0,
                parses: 1,
                descriptors: 2
            }
        );
        assert_eq!(
            optimized,
            Counts {
                files: 1,
                bytes: encoded.len(),
                parses: 1,
                descriptors: 1
            }
        );
        same_open_preview(&legacy, &native);
        assert_eq!(
            native.preview.stock_top_view().unwrap().sample.held(),
            Some(HeldStockTopPose::Bind)
        );
        assert!(!native.dirty() && !native.can_undo());
        assert_eq!(native.baseline.as_deref(), Some(encoded.as_bytes()));
        assert_eq!(fs::read(&path).unwrap(), encoded.as_bytes());

        let texture = native
            .scene
            .stock_athletic_top
            .as_ref()
            .unwrap()
            .texture
            .as_ref()
            .unwrap();
        let legacy_texture = legacy
            .scene
            .stock_athletic_top
            .as_ref()
            .unwrap()
            .texture
            .as_ref()
            .unwrap();
        // The established counter is inside the strict decoder's OnceLock
        // initializer, not on image() or pixels() cache lookups. The old route
        // already inflated once despite appearing in two validation passes.
        assert_eq!(texture.decode_entries(), 1);
        assert_eq!(legacy_texture.decode_entries(), 1);
        let owner = native.preview.stock_top_row(&native.scene).unwrap();
        let top = native.preview.stock_top_mesh(&native.world, owner).unwrap();
        let image = texture.image().unwrap();
        assert_eq!(image.bytes(), raw_png);
        assert!(native.world.meshes[top]
            .paint
            .as_ref()
            .unwrap()
            .image
            .same_storage(image));
        assert_eq!(
            preview_evidence(&legacy, &scratch.file("old painted.png")),
            preview_evidence(&native, &scratch.file("new painted.png")),
        );
        assert_eq!(texture.decode_entries(), 1);
        assert_eq!(legacy_texture.decode_entries(), 1);
    }

    #[test]
    fn native_open_keeps_exact_bom_crlf_and_rejects_changed_path_at_save() {
        let scratch = OpenScratch::new();
        let path = scratch.file("Исходный проект.json");
        let mut raw = vec![0xef, 0xbb, 0xbf];
        raw.extend_from_slice(
            include_str!("../examples/island.scene.json")
                .trim_end()
                .replace('\n', "\r\n")
                .as_bytes(),
        );
        raw.extend_from_slice(b"\r\n");
        fs::write(&path, &raw).unwrap();
        let args = window_args(&path, &[]);
        let opts = crate::Options::parse(&args).unwrap();
        let input = crate::window_input(&opts).unwrap();
        // The change is after the real snapshot read but before preview and
        // Document initialization. Do not adopt it as the new Save baseline.
        let external = b"external writer updated the project";
        fs::write(&path, external).unwrap();
        let mut document = Document::from_window_input(input).unwrap();
        assert!(!document.dirty());
        assert_eq!(document.baseline.as_deref(), Some(raw.as_slice()));
        assert_eq!(document.recovery_source(), Some(path.as_path()));
        assert!(document.recovery_stamp().is_none());
        document.edit(0, Field::X, 0.5).unwrap();
        assert!(document.dirty());
        let stamp = document.recovery_stamp().unwrap();
        let recovery = document.recovery_snapshot(stamp).unwrap().unwrap();
        assert_eq!(recovery.source, path);
        assert_eq!(recovery.bytes, serde_json::to_vec(&document.scene).unwrap());
        assert!(document
            .save()
            .unwrap_err()
            .to_string()
            .contains("Project changed on disk"));
        assert_eq!(fs::read(&path).unwrap(), external);
        fs::write(&path, raw).unwrap();
        assert_eq!(document.save().unwrap(), path);
        assert!(!document.dirty());
        assert!(document.recovery_stamp().is_none());
        assert!(document.recovery_snapshot(stamp).unwrap().is_none());
    }

    #[test]
    fn native_open_keeps_size_encoding_and_error_precedence() {
        use crate::native_open_counts::{measure, Counts};
        let scratch = OpenScratch::new();
        let path = scratch.file("project.json");
        let args = window_args(&path, &[]);
        let opts = crate::Options::parse(&args).unwrap();
        let mut wrong_camera: serde_json::Value =
            serde_json::from_str(include_str!("../examples/island.scene.json")).unwrap();
        wrong_camera["camera"]["target"] = wrong_camera["camera"]["eye"].clone();
        let descriptor_error = serde_json::to_vec(&wrong_camera).unwrap();
        for (invalid, code, parses, descriptors) in [
            (&[255_u8][..], "input_encoding", 0, 0),
            (b"{ broken", "invalid_json", 1, 0),
            (descriptor_error.as_slice(), "invalid_camera", 1, 1),
        ] {
            fs::write(&path, invalid).unwrap();
            let (attempt, count) = measure(|| crate::window_input(&opts));
            let error = attempt.err().expect("invalid startup rejected");
            let legacy = crate::scene_input(&opts).expect_err("legacy error");
            assert_eq!(error.code, code);
            assert_eq!(
                count,
                Counts {
                    files: 1,
                    bytes: invalid.len(),
                    parses,
                    descriptors
                }
            );
            assert_eq!(fs::read(&path).unwrap(), invalid);
            assert_eq!(
                serde_json::to_value(error).unwrap(),
                serde_json::to_value(legacy).unwrap()
            );
        }
        let mut exact = vec![0xef, 0xbb, 0xbf];
        exact.extend_from_slice(include_bytes!("../examples/island.scene.json"));
        exact.resize(MAX_SCENE_BYTES, b' ');
        fs::write(&path, &exact).unwrap();
        let (doc, count) =
            measure(|| Document::from_window_input(crate::window_input(&opts).unwrap()).unwrap());
        assert_eq!(doc.baseline.as_deref(), Some(exact.as_slice()));
        assert_eq!(
            count,
            Counts {
                files: 1,
                bytes: MAX_SCENE_BYTES,
                parses: 1,
                descriptors: 1
            }
        );
        exact.push(b' ');
        fs::write(&path, exact).unwrap();
        let (result, count) = measure(|| crate::window_input(&opts));
        assert_eq!(result.err().unwrap().code, "input_too_large");
        assert_eq!(count, Counts::default());

        fs::write(&path, b"{ broken").unwrap();
        for flag in ["--commands", "--script"] {
            let missing = scratch.file("absent");
            let args = window_args(&path, &[flag, missing.to_str().unwrap()]);
            let opts = crate::Options::parse(&args).unwrap();
            assert_eq!(
                crate::window_input(&opts).err().unwrap().code,
                "invalid_json"
            );
        }
    }

    #[test]
    fn native_open_keeps_edit_script_and_preset_legacy_paths() {
        use crate::native_open_counts::{measure, Counts};
        let scratch = OpenScratch::new();
        let path = scratch.file("base.json");
        let baseline = include_bytes!("../examples/island.scene.json");
        fs::write(&path, baseline).unwrap();
        let cases = [
            (
                "--commands",
                "set.json",
                r#"{"version":1,"commands":[{"op":"modify_object","id":"island","position":[0,1,0]}]}"#,
                1.0,
                true,
            ),
            (
                "--commands",
                "noop.json",
                r#"{"version":1,"commands":[{"op":"modify_object","id":"island","position":[0,0,0]}]}"#,
                0.0,
                false,
            ),
            (
                "--script",
                "move.rozz",
                r#"edit "island" { position: [0,2m,0] }"#,
                2.0,
                true,
            ),
        ];
        for (flag, label, body, y, is_dirty) in cases {
            let edit = scratch.file(label);
            fs::write(&edit, body).unwrap();
            let args = window_args(&path, &[flag, edit.to_str().unwrap()]);
            let opts = crate::Options::parse(&args).unwrap();
            let (document, count) = measure(|| {
                let input = crate::window_input(&opts).unwrap();
                assert!(matches!(&input, crate::desktop::WindowInput::Legacy { .. }));
                Document::from_window_input(input).unwrap()
            });
            assert_eq!(
                count,
                Counts {
                    files: 3,
                    bytes: 2 * baseline.len() + body.len(),
                    parses: 2,
                    descriptors: 5
                }
            );
            assert_eq!(document.scene.objects[0].position.y, y);
            assert_eq!(document.dirty(), is_dirty);
            assert_eq!(document.baseline.as_deref(), Some(baseline.as_slice()));
            assert_eq!(fs::read(&path).unwrap(), baseline);
        }
        let args = ["window", "--preset", "empty"].map(str::to_owned);
        let opts = crate::Options::parse(&args).unwrap();
        let (document, count) =
            measure(|| Document::from_window_input(crate::window_input(&opts).unwrap()).unwrap());
        assert_eq!(
            count,
            Counts {
                descriptors: 1,
                ..Counts::default()
            }
        );
        assert!(document.scene.objects.is_empty());
        assert!(document.baseline.is_none());
        assert!(!document.dirty());
    }

    #[test]
    fn explicit_save_passes_scene_parser_and_refuses_external_changes() {
        let path = std::env::temp_dir().join(format!(
            "rozz-doc-test-{}-{}.json",
            std::process::id(),
            stamp()
        ));
        fs::write(&path, serde_json::to_vec(&Scene::demo()).unwrap()).unwrap();
        let mut doc = Document::new(Scene::demo(), Some(path.clone())).unwrap();
        doc.edit(1, Field::Y, -0.5).unwrap();
        doc.save().unwrap();
        assert!(!doc.dirty());
        assert_eq!(
            Scene::parse(&fs::read_to_string(&path).unwrap())
                .unwrap()
                .objects[1]
                .position
                .y,
            -0.5
        );
        fs::write(&path, b"external edits").unwrap();
        assert!(doc.save().is_err());
        assert_eq!(fs::read(&path).unwrap(), b"external edits");
        fs::remove_file(path).unwrap();
    }
    #[test]
    fn primitive_clone_remove_and_history_restore_count_and_ids() {
        let mut doc = Document::new(Scene::demo(), None).unwrap();
        let original = doc.scene.clone();
        let n = doc.add_primitive(0, false).unwrap();
        assert_eq!(doc.scene.objects[n].id, "box_1");
        let s = doc.add_primitive(n, true).unwrap();
        assert_eq!(doc.scene.objects[s].id, "sphere_1");
        let c = doc.duplicate(s).unwrap();
        assert_eq!(doc.scene.objects[c].id, "copy_1");
        doc.delete(n).unwrap();
        assert_eq!(doc.scene.objects[n].id, "sphere_1");
        for _ in 0..4 {
            assert!(doc.undo().unwrap());
        }
        assert_eq!(doc.scene, original);
        assert!(!doc.dirty());
        for _ in 0..4 {
            assert!(doc.redo().unwrap());
        }
        assert_eq!(doc.scene.objects.len(), 4);
        assert_eq!(doc.scene.objects[3].id, "copy_1");
    }

    #[test]
    fn deleting_final_object_is_rejected_and_keeps_original() {
        let mut scene = Scene::demo();
        scene.objects.truncate(1);
        let mut doc = Document::new(scene.clone(), None).unwrap();
        assert!(doc.delete(0).is_err());
        assert_eq!(doc.scene, scene);
        assert!(!doc.can_undo() && !doc.dirty());
    }
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
#[path = "desktop_material_edit_probe.rs"]
mod material_edit_probe;

#[cfg(test)]
mod authored_creature_memory_tests {
    #[test]
    fn r148_undo_counts_stored_authored_skeleton_not_just_an_inline_creature_kind() {
        let scene =
            crate::scene::Scene::parse(include_str!("../examples/r148-tree-walker.scene.json"))
                .unwrap();
        let actor = &scene.objects[0];
        let heap = super::object_heap(actor) - actor.id.capacity();
        // 19 named joints contain coordinates, radius, parent and string headers
        // before any of the name byte contents. R147 returned zero.
        assert!(heap > 19 * (3 * size_of::<f32>() + size_of::<String>()));
        let mut src: serde_json::Value =
            serde_json::from_str(include_str!("../examples/r148-tree-walker.scene.json")).unwrap();
        let g = &mut src["objects"][0]["geometry"];
        g.as_object_mut().unwrap().remove("skeleton");
        g["family"] = serde_json::json!("dune_runner");
        let s = crate::scene::Scene::parse(&src.to_string()).unwrap();
        assert_eq!(super::geometry_heap(&s.objects[0].geometry), 0);
    }
}
