//! First-paint transaction for one already displayed native authored mesh.
use super::{
    base_color_encoded_len, checked_compact_delta, compact_field_bytes, Arc, AuthoredTranslation,
    BaseColorStamp, Change, Document, Image, PathBuf, Result, SceneError,
};
use crate::{error, stock_top_texture_command::BASE_COLOR_ATTACH_FLAG, texture};

pub(crate) struct BaseColorAttachLease {
    nonce: Arc<()>,
    stamp: BaseColorStamp,
    path: PathBuf,
    owner: String,
    row: usize,
    mesh: usize,
    origin: [u32; 3],
    before_compact: usize,
    table_len: usize,
}

pub(crate) struct BaseColorAttachWork {
    nonce: Arc<()>,
    compact: usize,
    budget: texture::Budget,
    table: Vec<Image>,
}

pub(crate) struct PreparedBaseColorAttach {
    nonce: Arc<()>,
    compact: usize,
    table: Vec<Image>,
    slot: usize,
    append: bool,
    image: Image,
}

pub(super) struct BaseColorAttachChange {
    row: usize,
    owner: String,
    slot: usize,
    before_table_len: usize,
    append: bool,
    image: Image,
    pub(super) before_compact: usize,
    pub(super) after_compact: usize,
}

impl BaseColorAttachChange {
    pub(super) fn heap_bytes(&self) -> usize {
        size_of::<Self>() + self.owner.capacity() + self.image.retained_bytes()
    }

    fn binding(&self) -> texture::Binding {
        binding(self.slot)
    }
}

fn binding(image: usize) -> texture::Binding {
    texture::Binding {
        filter: crate::texture::BaseColorFilter::Nearest,
        image,
        alpha_factor: 1.0,
        alpha_cutoff: None,
    }
}

fn stale() -> SceneError {
    error(
        "base_color_attach_stale",
        BASE_COLOR_ATTACH_FLAG,
        "the original project, selected owner or retained mesh changed",
    )
}

fn profile() -> SceneError {
    error(
        "base_color_attach_profile",
        BASE_COLOR_ATTACH_FLAG,
        "select an unpainted direct static mesh with authored UV0 and normals; turn off Live Terrain",
    )
}

fn png_error(texture::Fault(code, why): texture::Fault) -> SceneError {
    error(code, BASE_COLOR_ATTACH_FLAG, why)
}

impl BaseColorAttachWork {
    pub(crate) fn decode(mut self, next: Image) -> crate::Result<PreparedBaseColorAttach> {
        let reused = self
            .table
            .iter()
            .position(|old| old.bytes() == next.bytes());
        let slot = reused.unwrap_or(self.table.len());
        let binding_bytes = compact_field_bytes(&binding(slot))
            .map_err(|why| error("output_json", BASE_COLOR_ATTACH_FLAG, why))?;
        let mut added = b",\"base_color_texture\":".len() + binding_bytes;
        let (image, append) = if let Some(slot) = reused {
            // Every original row was already validated and decoded at native
            // open. Reuse the lowest exact byte-match, not its new snapshot.
            (self.table[slot].clone(), false)
        } else {
            // Charge the entire pre-existing table; there is no released slot.
            self.budget.charge(next.bytes()).map_err(png_error)?;
            added += base_color_encoded_len(&next)
                + if self.table.is_empty() {
                    // A previously omitted Scene.images field, including the
                    // separator before version and the first JSON string quotes.
                    b"\"images\":[\"\"],".len()
                } else {
                    b",\"\"".len()
                };
            (next, true)
        };
        let compact = checked_compact_delta(self.compact, 0, added)?;
        if append {
            image.validate_role(false).map_err(png_error)?;
        }
        Ok(PreparedBaseColorAttach {
            nonce: self.nonce,
            compact,
            table: self.table,
            slot,
            append,
            image,
        })
    }
}

impl Document {
    fn first_color_mesh(&self, row: usize, attached: bool) -> crate::Result<usize> {
        if !self.base_color_preview_ready() {
            return Err(profile());
        }
        let object = self.scene.objects.get(row).ok_or_else(profile)?;
        if object.double_sided
            || object.base_color_texture.is_some() != attached
            || object
                .base_color_texture
                .is_some_and(|b| b.alpha_cutoff.is_some())
        {
            return Err(profile());
        }
        let authored = AuthoredTranslation::direct(&object.geometry).ok_or_else(profile)?;
        if authored.uv.len() != authored.positions.len()
            || authored.uv.iter().any(|u| !u.is_finite())
        {
            return Err(profile());
        }
        let slot = self.preview.static_material_mesh(row).ok_or_else(profile)?;
        let current = self.world.meshes.get(slot).ok_or_else(stale)?;
        // This is the actual generated static owner, not the object ordinal.
        // Match placement/P/N/I/UV as well as all already-present role Arcs.
        if !self.static_material_mesh_is_current(object, current)
            || !authored.is_current(object.position, current)
        {
            return Err(stale());
        }
        Ok(slot)
    }

    pub(in super::super) fn begin_base_color_attach(
        &mut self,
        row: usize,
    ) -> crate::Result<(BaseColorAttachLease, BaseColorAttachWork)> {
        let stamp = self.base_color_stamp().ok_or_else(profile)?;
        let mesh = self.first_color_mesh(row, false)?;
        let compact = match self.known_compact_size {
            Some(size) => size,
            None => self.scene.compact_save_size()?,
        };
        let table_len = self.scene.images.len();
        let mut budget = texture::Budget::default();
        for image in &self.scene.images {
            budget.charge(image.bytes()).map_err(png_error)?;
        }
        let mut table = Vec::new();
        table
            .try_reserve_exact(table_len)
            .map_err(|_| png_error(texture::BUDGET))?;
        table.extend(self.scene.images.iter().cloned());
        self.known_compact_size = Some(compact);
        let nonce = Arc::new(());
        let object = &self.scene.objects[row];
        Ok((
            BaseColorAttachLease {
                nonce: nonce.clone(),
                stamp,
                path: self.recovery_source().ok_or_else(stale)?.to_path_buf(),
                owner: object.id.clone(),
                row,
                mesh,
                origin: object.position.to_array().map(f32::to_bits),
                before_compact: compact,
                table_len,
            },
            BaseColorAttachWork {
                nonce,
                compact,
                budget,
                table,
            },
        ))
    }

    pub(in super::super) fn base_color_attach_current(
        &self,
        row: usize,
        lease: &BaseColorAttachLease,
    ) -> bool {
        row == lease.row
            && self.base_color_stamp() == Some(lease.stamp)
            && self.recovery_source() == Some(lease.path.as_path())
            && self.preview.static_material_mesh(row) == Some(lease.mesh)
            && self.scene.images.len() == lease.table_len
            && self.scene.objects.get(row).is_some_and(|o| {
                o.id == lease.owner
                    && o.base_color_texture.is_none()
                    && o.position.to_array().map(f32::to_bits) == lease.origin
            })
            && self
                .world
                .meshes
                .get(lease.mesh)
                .is_some_and(|m| m.paint.is_none())
    }

    #[cfg(all(
        test,
        target_os = "linux",
        target_arch = "x86_64",
        target_pointer_width = "64"
    ))]
    pub(in super::super) fn finish_base_color_attach(
        &mut self,
        row: usize,
        lease: BaseColorAttachLease,
        ready: PreparedBaseColorAttach,
    ) -> Result<bool> {
        self.finish_base_color_attach_guarded(row, lease, ready, || Ok(()))
    }

    pub(in super::super) fn finish_base_color_attach_guarded(
        &mut self,
        row: usize,
        lease: BaseColorAttachLease,
        ready: PreparedBaseColorAttach,
        check_source: impl FnOnce() -> crate::Result<()>,
    ) -> Result<bool> {
        if !Arc::ptr_eq(&lease.nonce, &ready.nonce)
            || !self.base_color_attach_current(row, &lease)
            || ready.table.len() != self.scene.images.len()
            || ready
                .table
                .iter()
                .zip(&self.scene.images)
                .any(|(before, now)| !before.same_storage(now))
        {
            return Err(stale().into());
        }
        let change = Box::new(BaseColorAttachChange {
            row,
            owner: lease.owner,
            slot: ready.slot,
            before_table_len: lease.table_len,
            append: ready.append,
            image: ready.image,
            before_compact: lease.before_compact,
            after_compact: ready.compact,
        });
        self.apply_base_color_attach_guarded(&change, true, check_source)?;
        self.record(Change::BaseColorAttach(change));
        Ok(true)
    }

    pub(super) fn apply_base_color_attach(
        &mut self,
        change: &BaseColorAttachChange,
        forward: bool,
    ) -> Result<()> {
        self.apply_base_color_attach_guarded(change, forward, || Ok(()))
    }

    fn apply_base_color_attach_guarded(
        &mut self,
        change: &BaseColorAttachChange,
        forward: bool,
        check_source: impl FnOnce() -> crate::Result<()>,
    ) -> Result<()> {
        let mesh = self.first_color_mesh(change.row, !forward)?;
        let object = &self.scene.objects[change.row];
        let expected_len = change.before_table_len + usize::from(change.append && !forward);
        if object.id != change.owner || self.scene.images.len() != expected_len {
            return Err(stale().into());
        }
        let same_image = self
            .scene
            .images
            .get(change.slot)
            .is_some_and(|i| i.same_storage(&change.image));
        let binding = change.binding();
        if forward {
            let valid_slot = if change.append {
                change.slot == expected_len && change.slot < texture::MAX_IMAGES
            } else {
                same_image
            };
            if !valid_slot {
                return Err(stale().into());
            }
            // In-window verification may scan the exact authored UV/geometry.
            // Recheck the still-pinned local source after that work, before
            // allocating a table row or changing any published state.
            check_source()?;
            if change.append {
                self.scene
                    .images
                    .try_reserve_exact(1)
                    .map_err(|_| png_error(texture::BUDGET))?;
                self.scene.images.push(change.image.clone());
            }
            self.scene.objects[change.row].base_color_texture = Some(binding);
            self.world.meshes[mesh].paint = Some(texture::Paint {
                filter: binding.filter,
                image: change.image.clone(),
                alpha_factor: binding.alpha_factor,
                alpha_cutoff: binding.alpha_cutoff,
            });
        } else {
            if !same_image
                || object.base_color_texture != Some(binding)
                || (change.append
                    && (change.slot + 1 != expected_len
                        || self.base_color_other_users(change.row, change.slot)))
            {
                return Err(stale().into());
            }
            self.scene.objects[change.row].base_color_texture = None;
            self.world.meshes[mesh].paint = None;
            if change.append {
                self.scene.images.pop();
            }
        }
        Ok(())
    }
}
