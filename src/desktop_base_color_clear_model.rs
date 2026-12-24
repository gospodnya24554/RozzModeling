//! Paint-only history for removing a single existing OPAQUE binding.
use super::{compact_field_bytes, AuthoredTranslation, BaseColorStamp, Change, Document, Result};
use crate::{
    error,
    scene::Object,
    texture::{self, Binding, ImageIdentity},
    SceneError,
};

pub(super) struct BaseColorClearChange {
    row: usize,
    owner: String,
    old: Binding,
    image: ImageIdentity,
    pub(super) before_compact: Option<usize>,
    pub(super) after_compact: Option<usize>,
}

impl BaseColorClearChange {
    pub(super) fn heap_bytes(&self) -> usize {
        // The table retains its PNG. A weak identity doesn't retain the
        // encoded/decoded payload or admit allocator address reuse.
        size_of::<Self>() + self.owner.capacity()
    }
}

fn stale() -> SceneError {
    error(
        "base_color_clear_stale",
        "base_color_texture",
        "the selected native mesh or its presented paint changed",
    )
}

fn geometry(object: &Object) -> Option<AuthoredTranslation<'_>> {
    let source = AuthoredTranslation::direct(&object.geometry)?;
    (!object.double_sided && source.uv.len() == source.positions.len()).then_some(source)
}

pub(in super::super) fn base_color_clear_candidate(object: &Object) -> bool {
    object.base_color_texture.is_some_and(|paint| {
        paint.alpha_cutoff.is_none() && texture::valid_alpha(paint.alpha_factor, None)
    }) && geometry(object).is_some()
}

impl Document {
    pub(in super::super) fn clear_base_color_png(
        &mut self,
        row: usize,
        expected: BaseColorStamp,
    ) -> Result<()> {
        if self.base_color_stamp() != Some(expected) {
            return Err(stale().into());
        }
        let object = self.scene.objects.get(row).ok_or_else(stale)?;
        if !base_color_clear_candidate(object) {
            return Err(stale().into());
        }
        let old = object.base_color_texture.ok_or_else(stale)?;
        let image = self
            .scene
            .images
            .get(old.image)
            .ok_or_else(stale)?
            .identity();
        let before_compact = self.known_compact_size;
        let after_compact = if let Some(size) = before_compact {
            let removed = b",\"base_color_texture\":".len() + compact_field_bytes(&old)?;
            Some(size.checked_sub(removed).ok_or_else(stale)?)
        } else {
            // Removing a single field cannot grow the project. Do not do a
            // full compact serialization just to initialize an empty cache.
            None
        };
        let change = Box::new(BaseColorClearChange {
            row,
            owner: object.id.clone(),
            old,
            image,
            before_compact,
            after_compact,
        });
        self.apply_base_color_clear(&change, true)?;
        self.record(Change::BaseColorClear(change));
        Ok(())
    }

    pub(super) fn apply_base_color_clear(
        &mut self,
        change: &BaseColorClearChange,
        forward: bool,
    ) -> Result<()> {
        let object = self.scene.objects.get(change.row).ok_or_else(stale)?;
        let old = change.old;
        if object.id != change.owner
            || !self.base_color_preview_ready()
            || old.alpha_cutoff.is_some()
            || !texture::valid_alpha(old.alpha_factor, None)
            || if forward {
                !object.base_color_texture.is_some_and(|current| {
                    current.image == old.image
                        && current.filter == old.filter
                        && current.alpha_factor.to_bits() == old.alpha_factor.to_bits()
                        && current.alpha_cutoff.is_none()
                })
            } else {
                object.base_color_texture.is_some()
            }
        {
            return Err(stale().into());
        }
        let image = self
            .scene
            .images
            .get(old.image)
            .filter(|i| change.image.matches(i))
            .ok_or_else(stale)?;
        let slot = self
            .preview
            .static_material_mesh(change.row)
            .ok_or_else(stale)?;
        let mesh = self.world.meshes.get(slot).ok_or_else(stale)?;
        let source = geometry(object).ok_or_else(stale)?;
        if !self.static_material_mesh_is_current(object, mesh)
            || !source.is_current(object.position, mesh)
        {
            return Err(stale().into());
        }
        // Every check precedes either mutation. There is no table operation,
        // new PNG decode, geometry reconstruction or change to N/MR/UV.
        let restored = (!forward).then(|| texture::Paint {
            filter: old.filter,
            image: image.clone(),
            alpha_factor: old.alpha_factor,
            alpha_cutoff: None,
        });
        self.scene.objects[change.row].base_color_texture = (!forward).then_some(old);
        self.world.meshes[slot].paint = restored;
        Ok(())
    }
}
