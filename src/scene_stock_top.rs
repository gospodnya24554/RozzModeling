//! One explicit stock-top attachment in a native project. No mesh is serialized.
use super::{color, error, Checked, Geometry, Object, Scene};
use crate::{rig::STOCK_HUMAN_SHAPE, stock_garment, texture};
use glam::Vec3;
use serde::{Deserialize, Serialize};

const ROOT: &str = "stock_athletic_top";
const TEXTURE: &str = "stock_athletic_top.texture";
const PNG: &str = "stock_athletic_top.texture.png";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum StockTopProfile {
    StockAthleticTopV1,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct StockTopAttachment {
    pub(crate) actor: String,
    pub(crate) profile: StockTopProfile,
    pub(crate) base_color: Vec3,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "super::patch"
    )]
    pub(crate) texture: Option<StockTopTexture>,
}

#[cfg(any(
    all(
        target_os = "linux",
        target_arch = "x86_64",
        target_pointer_width = "64"
    ),
    all(target_os = "windows", target_arch = "x86_64")
))]
impl StockTopAttachment {
    /// Stage a new private import scene's attachment before native validation.
    pub(crate) fn from_stock_import(actor: String, tint: Vec3, texture: StockTopTexture) -> Self {
        Self {
            actor,
            profile: StockTopProfile::StockAthleticTopV1,
            base_color: tint,
            texture: Some(texture),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
enum StockTopChart {
    #[serde(rename = "stock_athletic_top_uv_v1")]
    StockAthleticTopUvV1,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct StockTopTexture {
    chart: StockTopChart,
    png: texture::StockTopPng,
}

#[cfg(feature = "desktop")]
pub(crate) struct StockTopReloadBudget {
    generic: texture::Budget,
    png_chars: usize,
}

#[cfg(feature = "desktop")]
impl StockTopReloadBudget {
    pub(crate) fn authorize(mut self, next: &StockTopTexture) -> Checked<()> {
        if next.encoded_len() > self.png_chars {
            return Err(error(
                "budget_exceeded",
                "$",
                "compact project exceeds 2 MiB",
            ));
        }
        next.png
            .charge(&mut self.generic)
            .map_err(|e| error(e.0, PNG, e.1))
    }
}

impl StockTopTexture {
    #[cfg(any(
        test,
        all(
            target_os = "linux",
            target_arch = "x86_64",
            target_pointer_width = "64"
        ),
        all(target_os = "windows", target_arch = "x86_64")
    ))]
    pub(crate) const MAX_PNG_BYTES: usize = texture::StockTopPng::MAX_BYTES;

    #[cfg(any(
        all(
            target_os = "linux",
            target_arch = "x86_64",
            target_pointer_width = "64"
        ),
        all(target_os = "windows", target_arch = "x86_64")
    ))]
    pub(crate) fn source_png_byte_limit(bytes: &[u8]) -> usize {
        texture::StockTopPng::source_byte_limit(bytes)
    }

    /// Build a bounded candidate without inflation or a filesystem reference.
    #[cfg(any(
        test,
        all(
            target_os = "linux",
            target_arch = "x86_64",
            target_pointer_width = "64"
        ),
        all(target_os = "windows", target_arch = "x86_64")
    ))]
    pub(crate) fn from_png(bytes: Vec<u8>) -> Result<Self, texture::Fault> {
        Ok(Self {
            chart: StockTopChart::StockAthleticTopUvV1,
            png: texture::StockTopPng::from_bytes(bytes)?,
        })
    }

    pub(crate) fn image(&self) -> Result<&texture::Image, texture::Fault> {
        self.png.image()
    }

    /// Dimensions from strict preflight; this does not inflate the PNG.
    #[cfg(any(
        test,
        all(
            target_os = "linux",
            target_arch = "x86_64",
            target_pointer_width = "64"
        ),
        all(target_os = "windows", target_arch = "x86_64")
    ))]
    pub(crate) fn extent(&self) -> Result<[usize; 2], texture::Fault> {
        self.png.extent()
    }

    /// An ownership check, deliberately not a decoder or a preflight.
    #[cfg(feature = "desktop")]
    pub(crate) fn matches_image_identity(&self, id: &texture::ImageIdentity) -> bool {
        self.png.matches_image_identity(id)
    }

    #[cfg(feature = "desktop")]
    pub(crate) fn same_storage(&self, other: &Self) -> bool {
        self.chart == other.chart && self.png.same_storage(&other.png)
    }

    #[cfg(feature = "desktop")]
    pub(crate) fn encoded_len(&self) -> usize {
        self.png.encoded_len()
    }

    #[cfg(feature = "desktop")]
    pub(crate) fn decode_for_reload(&self) -> Checked<()> {
        self.image().map(|_| ()).map_err(|e| error(e.0, PNG, e.1))
    }

    #[cfg(feature = "desktop")]
    pub(crate) fn retained_heap_bytes(&self) -> usize {
        self.png.retained_heap_bytes()
    }

    #[cfg(test)]
    pub(crate) fn decode_entries(&self) -> usize {
        self.png.decode_entries()
    }
}

fn is_stock_human(object: &Object) -> bool {
    matches!(
        object.geometry,
        Geometry::Human {
            height, build, shoulder_width, age,
            point_bend: None, joint_pose: None, custom_joint: None, motion:None, ..
        } if [height, build, shoulder_width, age] == STOCK_HUMAN_SHAPE
    ) && object.geometry.facial_form().is_none()
        && object.position == Vec3::ZERO
        && object.base_color_texture.is_none()
        && object.normal_texture.is_none()
        && object.metallic_roughness_texture.is_none()
}

fn is_other_character_or_terrain(g: &Geometry) -> bool {
    match g {
        Geometry::Human { .. } | Geometry::Creature(_) | Geometry::Terrain(_) => true,
        Geometry::Modified { source, .. } => is_other_character_or_terrain(source),
        _ => false,
    }
}

impl Scene {
    /// Reserve exact compact save room and the shared image budget without
    /// touching any image cache or copying the scene into a worker.
    #[cfg(feature = "desktop")]
    pub(crate) fn stock_top_reload_budget(
        &self,
        old: &StockTopTexture,
        compact_size: usize,
    ) -> Checked<StockTopReloadBudget> {
        // Both descriptors serialize the same chart and PNG string field.
        // Only standard base64 characters change; JSON never escapes them.
        let png_chars = compact_size
            .checked_sub(old.encoded_len())
            .and_then(|fixed| super::MAX_SCENE_BYTES.checked_sub(fixed))
            .filter(|_| compact_size <= super::MAX_SCENE_BYTES)
            .ok_or_else(|| error("budget_exceeded", "$", "compact project exceeds 2 MiB"))?;
        Ok(StockTopReloadBudget {
            generic: self.generic_texture_budget()?,
            png_chars,
        })
    }

    pub(super) fn generic_texture_budget(&self) -> Checked<texture::Budget> {
        let mut budget = texture::Budget::for_table(&self.images);
        for image in &self.images {
            budget
                .charge(image.bytes())
                .map_err(|e| error(e.0, "images", e.1))?;
        }
        Ok(budget)
    }

    /// Only the exact saved owner may export this attachment. The bytes
    /// borrow its already validated image; no separate asset lookup.
    pub(crate) fn stock_top_for_textured_export(
        &self,
        actor_id: &str,
    ) -> Checked<(&Object, Vec3, &[u8], [usize; 2])> {
        let top = self.stock_athletic_top.as_ref().ok_or_else(|| {
            error(
                "stock_top_owner",
                ROOT,
                "expected a committed stock top attachment",
            )
        })?;
        let wrong_owner = || {
            error(
                "stock_top_owner",
                "stock_athletic_top.actor",
                "select the exact undeformed stock human that owns this top",
            )
        };
        if top.actor != actor_id {
            return Err(wrong_owner());
        }
        let actor = self
            .objects
            .iter()
            .find(|o| o.id == actor_id && is_stock_human(o))
            .ok_or_else(wrong_owner)?;
        let map = top.texture.as_ref().ok_or_else(|| {
            error(
                "stock_top_texture_required",
                TEXTURE,
                "the selected stock top must own an embedded atlas PNG",
            )
        })?;
        let png_error = |texture::Fault(code, why)| error(code, PNG, why);
        let image = map.image().map_err(png_error)?;
        let extent = image.pixels().map_err(png_error)?.extent();
        Ok((actor, top.base_color, image.bytes(), extent))
    }

    #[cfg(any(
        test,
        all(
            target_os = "linux",
            target_arch = "x86_64",
            target_pointer_width = "64"
        ),
        all(target_os = "windows", target_arch = "x86_64")
    ))]
    pub(crate) fn check_stock_top_texture_target(&self) -> Checked<()> {
        let top = self.stock_athletic_top.as_ref().ok_or_else(|| {
            error(
                "stock_top_owner",
                ROOT,
                "expected a committed stock top attachment",
            )
        })?;
        if top.texture.is_some() {
            return Err(error(
                "stock_top_texture_exists",
                TEXTURE,
                "this stock top already owns an embedded atlas PNG",
            ));
        }
        Ok(())
    }

    /// Install an immutable image only if the final document can be saved
    /// and is still the valid original stock owner/profile. No paths are read.
    #[cfg(any(
        test,
        all(
            target_os = "linux",
            target_arch = "x86_64",
            target_pointer_width = "64"
        ),
        all(target_os = "windows", target_arch = "x86_64")
    ))]
    pub(crate) fn attach_stock_top_texture(&mut self, candidate: StockTopTexture) -> Checked<()> {
        self.check_stock_top_texture_target()?;
        self.stock_athletic_top
            .as_mut()
            .expect("stock owner checked")
            .texture = Some(candidate);
        let checked = self.check_save_size().and_then(|()| self.validate());
        if checked.is_err() {
            self.stock_athletic_top
                .as_mut()
                .expect("validation doesn't remove the attachment")
                .texture = None;
        }
        checked
    }

    /// Swap only the already attached atlas of a previously validated desktop
    /// document. This does not validate unrelated scene state. Preview and
    /// history are the caller's responsibility. The expected descriptor must
    /// be the exact image instance, not just equivalent PNG bytes.
    #[cfg(feature = "desktop")]
    pub(crate) fn swap_stock_top_texture(
        &mut self,
        actor: &str,
        expected: &StockTopTexture,
        next: StockTopTexture,
    ) -> Checked<()> {
        let owner_error = || {
            error(
                "stock_top_owner",
                "stock_athletic_top.actor",
                "select the exact undeformed stock human that owns this top",
            )
        };
        let top = self
            .stock_athletic_top
            .as_mut()
            .filter(|top| top.actor == actor)
            .ok_or_else(owner_error)?;
        let mut owners = self.objects.iter().filter(|object| object.id == actor);
        if !owners.next().is_some_and(is_stock_human) || owners.next().is_some() {
            return Err(owner_error());
        }
        let slot = top.texture.as_mut().ok_or_else(|| {
            error(
                "stock_top_texture_required",
                TEXTURE,
                "the selected stock top must own an embedded atlas PNG",
            )
        })?;
        if !slot.same_storage(expected) {
            return Err(error(
                "stock_top_texture_owner",
                TEXTURE,
                "the current stock-top texture changed before the replacement",
            ));
        }
        let previous = std::mem::replace(slot, next);
        let checked = (|| {
            self.check_save_size()?;
            // Same generic-first image budget as validate_descriptors. Count
            // only the replacement in the private shirt slot, not the undo
            // handle. This painted-to-painted change keeps geometry, atlas
            // and texture roles unchanged; do not re-tessellate the scene.
            let mut budget = self.generic_texture_budget()?;
            self.charge_stock_top_texture(&mut budget)?;
            self.stock_athletic_top
                .as_ref()
                .and_then(|top| top.texture.as_ref())
                .expect("swap preserves the attached texture slot")
                .image()
                .map_err(|e| error(e.0, PNG, e.1))?;
            Ok(())
        })();
        if checked.is_err() {
            self.stock_athletic_top
                .as_mut()
                .expect("validation doesn't remove the attachment")
                .texture = Some(previous);
        }
        checked
    }

    pub(super) fn charge_stock_top_texture(&self, budget: &mut texture::Budget) -> Checked<()> {
        if let Some(map) = self
            .stock_athletic_top
            .as_ref()
            .and_then(|top| top.texture.as_ref())
        {
            map.png.charge(budget).map_err(|e| error(e.0, PNG, e.1))?;
        }
        Ok(())
    }

    pub(crate) fn require_no_stock_top(&self) -> Checked<()> {
        if self.stock_athletic_top.is_some() {
            return Err(error(
                "stock_top_editor_required",
                ROOT,
                "open this committed project in the native editor; this mode cannot preserve its stock top",
            ));
        }
        Ok(())
    }

    pub(super) fn validate_stock_top(&self, counts: (usize, usize, usize)) -> Checked<()> {
        let Some(top) = &self.stock_athletic_top else {
            return Ok(());
        };
        color(top.base_color, "stock_athletic_top.base_color")?;
        let (verts, tris, meshes) = counts;
        // Opt-in UV seams need 40 view rows but never change the 1118 source
        // rows, exact ordered triangles or single physical garment slot.
        let atlas_rows = if top.texture.is_some() { 40 } else { 0 };
        if verts + stock_garment::VERTICES + atlas_rows > super::MAX_VERTICES
            || tris + stock_garment::TRIANGLES > super::MAX_TRIANGLES
            || meshes + 1 > super::MAX_MESHES
        {
            return Err(error(
                "budget_exceeded",
                ROOT,
                "the stock top would exceed the scene geometry budget",
            ));
        }
        let Some(owner) = self.objects.iter().find(|o| o.id == top.actor) else {
            return Err(error(
                "stock_top_owner",
                "stock_athletic_top.actor",
                "the exact stock top owner must stay in the project",
            ));
        };
        if !is_stock_human(owner) {
            return Err(error(
                "stock_top_owner",
                "stock_athletic_top.actor",
                "expected the direct undeformed stock human at its origin, with no pose, bend or textures",
            ));
        }
        if self
            .objects
            .iter()
            .any(|o| o.id != top.actor && is_other_character_or_terrain(&o.geometry))
        {
            return Err(error(
                "stock_top_owner",
                "stock_athletic_top.actor",
                "the static stock top requires one human and no terrain",
            ));
        }
        if let Some(map) = &top.texture {
            // Inflate only after all image totals, geometry and owner fit.
            map.image().map_err(|e| error(e.0, PNG, e.1))?;
        }
        Ok(())
    }

    #[cfg(feature = "desktop")]
    pub(crate) fn swap_stock_top_color(
        &mut self,
        actor: &str,
        expected: Vec3,
        color_next: Vec3,
    ) -> Checked<()> {
        color(color_next, "stock_athletic_top.base_color")?;
        let current = self
            .stock_athletic_top
            .as_mut()
            .filter(|a| a.actor == actor && a.base_color == expected)
            .ok_or_else(|| {
                error(
                    "stock_top_owner",
                    ROOT,
                    "the attached top or its color changed",
                )
            })?;
        current.base_color = color_next;
        // Nothing else changed after full validation, so check only the
        // serialized budget here. Do not tessellate or re-read the garment.
        if let Err(e) = self.check_save_size() {
            self.stock_athletic_top
                .as_mut()
                .expect("recolor does not remove the attachment")
                .base_color = expected;
            return Err(e);
        }
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn textured_export_uses_only_the_named_attachment_and_its_checked_png() {
    let mut scene = Scene::parse(include_str!("../examples/human-stock-top.scene.json")).unwrap();
    let e = scene
        .stock_top_for_textured_export("adult_manikin")
        .unwrap_err();
    assert_eq!(
        (e.code, e.path.as_str()),
        ("stock_top_texture_required", TEXTURE)
    );

    let png = crate::texture::stock_top_png_tests::rgb_png();
    scene
        .attach_stock_top_texture(StockTopTexture::from_png(png.clone()).unwrap())
        .unwrap();
    let e = scene
        .stock_top_for_textured_export("studio_ground")
        .unwrap_err();
    assert_eq!(
        (e.code, e.path.as_str()),
        ("stock_top_owner", "stock_athletic_top.actor")
    );
    let (actor, tint, bytes, extent) = scene
        .stock_top_for_textured_export("adult_manikin")
        .unwrap();
    assert_eq!(actor.id, "adult_manikin");
    assert_eq!(tint, scene.stock_athletic_top.as_ref().unwrap().base_color);
    assert_eq!(bytes, png);
    assert_eq!(extent, [64, 64]);
}

#[cfg(all(test, feature = "desktop"))]
#[test]
fn checking_stock_atlas_identity_does_not_inflate_another_descriptor() {
    let authored = crate::texture::stock_top_png_tests::rgb_png();
    let original = StockTopTexture::from_png(authored.clone()).unwrap();
    let cold = StockTopTexture::from_png(authored).unwrap();
    assert_eq!(original.decode_entries(), 0);
    let witness = original.image().unwrap().identity();
    assert!(original.matches_image_identity(&witness));
    assert!(original.clone().matches_image_identity(&witness));
    assert_eq!(original.decode_entries(), 1);
    assert_eq!(original, cold, "same contents do not create owner identity");
    assert!(!cold.matches_image_identity(&witness));
    assert_eq!(cold.decode_entries(), 0);
}
