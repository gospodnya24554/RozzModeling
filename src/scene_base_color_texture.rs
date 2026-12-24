//! Explicit OPAQUE color and data PNG bindings with stable native image slots.
use super::{
    error, BaseColorBindReport, BaseColorDisposition, Checked, Geometry, Object, Scene, SceneError,
};
use crate::texture::{self, Binding, Fault, Image, MetallicRoughnessBinding};

impl BaseColorDisposition {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Unchanged => "unchanged",
            Self::Reused => "reused",
            Self::Replaced => "replaced",
            Self::Appended => "appended",
        }
    }
}

fn png_error(Fault(code, why): Fault) -> SceneError {
    error(code, "--png", why)
}

fn table_budget() -> SceneError {
    let Fault(code, why) = texture::BUDGET;
    error(code, "images", why)
}

// The only modified fields are a single binding and either one table slot or
// a new tail entry. On append, retain the original table for exact rollback;
// the temporary table copies at most MAX_IMAGES Arc handles, no image data.
enum ImageUndo {
    None,
    Slot(Image),
    Table(Vec<Image>),
}

/// Identifies the single binding edge being edited and holds its old value.
/// All other edges still protect the existing slot, including on this object.
#[derive(Clone, Copy)]
enum PreviousBinding {
    BaseColor(Option<Binding>),
    MetallicRoughness(Option<MetallicRoughnessBinding>),
    Normal(usize),
}

impl PreviousBinding {
    fn image(self) -> Option<usize> {
        match self {
            Self::BaseColor(old) => old.map(|b| b.image),
            Self::MetallicRoughness(old) => old.map(|b| b.image),
            Self::Normal(old) => Some(old),
        }
    }

    fn install(self, target: &mut Object, image: usize) {
        match self {
            Self::BaseColor(old) => {
                target.base_color_texture = Some(Binding {
                    filter: old.map_or(texture::BaseColorFilter::Nearest, |binding| binding.filter),
                    image,
                    alpha_factor: old.map_or(1.0, |binding| binding.alpha_factor),
                    alpha_cutoff: None,
                });
            }
            Self::MetallicRoughness(_) => {
                target.metallic_roughness_texture = Some(MetallicRoughnessBinding { image });
            }
            Self::Normal(_) => {
                // This role is replace-only. Keep the existing Box, authored
                // tangent Arc and scale bits on both install and rollback.
                target
                    .normal_texture
                    .as_deref_mut()
                    .expect("checked existing normal binding")
                    .image = image;
            }
        }
    }

    fn restore(self, target: &mut Object) {
        match self {
            Self::BaseColor(old) => target.base_color_texture = old,
            Self::MetallicRoughness(old) => target.metallic_roughness_texture = old,
            Self::Normal(old) => self.install(target, old),
        }
    }
}

fn direct_uv0(geometry: &Geometry) -> bool {
    matches!(
        geometry,
        Geometry::Mesh { positions, uv, .. }
        | Geometry::MeshPacked { positions, uv, .. }
        | Geometry::MeshCompact { positions, uv, .. }
        | Geometry::MeshCompactUv { positions, uv, .. }
            if positions.len() >= 3
                && uv.len() == positions.len()
                && uv.iter().all(|pair| pair.is_finite())
    )
}

impl Scene {
    fn texture_target_object(
        &self,
        id: &str,
        target_error: &'static str,
    ) -> Checked<(usize, &Object)> {
        let mut matches = self.objects.iter().enumerate().filter(|(_, o)| o.id == id);
        let (row, object) = matches
            .next()
            .ok_or_else(|| error("unknown_id", "--object", "object not found"))?;
        if matches.next().is_some() {
            return Err(error(
                target_error,
                "--object",
                "expected one exact object ID",
            ));
        }
        Ok((row, object))
    }

    fn base_color_texture_target(&self, id: &str) -> Checked<(usize, Option<Binding>)> {
        let (row, object) = self.texture_target_object(id, "base_color_texture_target")?;
        if let Some(binding) = object.base_color_texture {
            if binding.alpha_cutoff.is_some() {
                return Err(error(
                    "base_color_texture_mask",
                    &format!("objects[{row}].base_color_texture.alpha_cutoff"),
                    "declared MASK is not an OPAQUE base-color target",
                ));
            }
            if binding.image >= self.images.len()
                || !texture::valid_alpha(binding.alpha_factor, None)
            {
                return Err(error(
                    "invalid_texture",
                    &format!("objects[{row}].base_color_texture"),
                    "invalid current base-color image or alpha factor",
                ));
            }
        }
        if !direct_uv0(&object.geometry) {
            return Err(error(
                "base_color_texture_target",
                &format!("objects[{row}].geometry"),
                "expected a direct static mesh with one finite authored UV0 per vertex",
            ));
        }
        Ok((row, object.base_color_texture))
    }

    pub(crate) fn check_base_color_texture_target(&self, id: &str) -> Checked<()> {
        self.base_color_texture_target(id).map(|_| ())
    }

    fn metallic_roughness_texture_target(
        &self,
        id: &str,
    ) -> Checked<(usize, Option<MetallicRoughnessBinding>)> {
        let (row, object) = self.texture_target_object(id, "metallic_roughness_texture_target")?;
        if object
            .base_color_texture
            .is_some_and(|b| b.alpha_cutoff.is_some())
        {
            return Err(error(
                "metallic_roughness_texture_mask",
                &format!("objects[{row}].base_color_texture.alpha_cutoff"),
                "declared MASK is not an OPAQUE metallic-roughness target",
            ));
        }
        if object
            .metallic_roughness_texture
            .is_some_and(|b| b.image >= self.images.len())
        {
            return Err(error(
                "invalid_texture",
                &format!("objects[{row}].metallic_roughness_texture"),
                "invalid current metallic-roughness image",
            ));
        }
        if !direct_uv0(&object.geometry) {
            return Err(error(
                "metallic_roughness_texture_target",
                &format!("objects[{row}].geometry"),
                "expected a direct static mesh with one finite authored UV0 per vertex",
            ));
        }
        Ok((row, object.metallic_roughness_texture))
    }

    pub(crate) fn check_metallic_roughness_texture_target(&self, id: &str) -> Checked<()> {
        self.metallic_roughness_texture_target(id).map(|_| ())
    }

    fn normal_texture_target(&self, id: &str) -> Checked<(usize, usize)> {
        let (row, object) = self.texture_target_object(id, "normal_texture_target")?;
        if object
            .base_color_texture
            .is_some_and(|b| b.alpha_cutoff.is_some())
        {
            return Err(error(
                "normal_texture_mask",
                &format!("objects[{row}].base_color_texture.alpha_cutoff"),
                "declared MASK is not an OPAQUE normal replacement target",
            ));
        }
        let binding = object.normal_texture.as_deref().ok_or_else(|| {
            error(
                "normal_texture_target",
                &format!("objects[{row}].normal_texture"),
                "expected an existing authored normal binding",
            )
        })?;
        if binding.image >= self.images.len() {
            return Err(error(
                "invalid_texture",
                &format!("objects[{row}].normal_texture"),
                "invalid current normal image",
            ));
        }
        let complete_frame = matches!(
            &object.geometry,
            Geometry::Mesh { positions, normals, .. }
                | Geometry::MeshPacked { positions, normals, .. }
                | Geometry::MeshCompact { positions, normals, .. }
                | Geometry::MeshCompactUv { positions, normals, .. }
                if normals.len() == positions.len() && binding.tangents.len() == positions.len()
        );
        if !complete_frame
            || !direct_uv0(&object.geometry)
            || crate::tangent_normal::Scale::new(binding.scale).is_err()
        {
            return Err(error(
                "normal_texture_target",
                &format!("objects[{row}].normal_texture"),
                "expected a direct static UV0 mesh with a complete authored normal frame",
            ));
        }
        Ok((row, binding.image))
    }

    pub(crate) fn check_normal_texture_target(&self, id: &str) -> Checked<()> {
        self.normal_texture_target(id).map(|_| ())
    }

    fn other_image_users(&self, target: usize, previous: PreviousBinding, image: usize) -> bool {
        self.objects.iter().enumerate().any(|(row, object)| {
            let skip = (row == target).then_some(previous);
            let skip_color = matches!(skip, Some(PreviousBinding::BaseColor(_)));
            let (skip_data, skip_normal) = (
                matches!(skip, Some(PreviousBinding::MetallicRoughness(_))),
                matches!(skip, Some(PreviousBinding::Normal(_))),
            );
            (!skip_color && object.base_color_texture.is_some_and(|b| b.image == image))
                || (!skip_normal
                    && object
                        .normal_texture
                        .as_ref()
                        .is_some_and(|b| b.image == image))
                || (!skip_data
                    && object
                        .metallic_roughness_texture
                        .is_some_and(|b| b.image == image))
        })
    }

    /// Bind exact encoded PNG bytes to a valid native target. A matching image
    /// can already serve a different role; adding this OPAQUE role never
    /// changes its decoded/raw data or any other binding.
    pub(crate) fn bind_base_color_png(
        &mut self,
        id: &str,
        bytes: Vec<u8>,
    ) -> Checked<BaseColorBindReport> {
        let (target, previous) = self.base_color_texture_target(id)?;
        self.bind_static_png(target, PreviousBinding::BaseColor(previous), bytes)
    }

    /// Keep the native data role and its scalar factors as-is; only its image
    /// edge changes. Encoding and sample interpretation stay with the renderer.
    pub(crate) fn bind_metallic_roughness_png(
        &mut self,
        id: &str,
        bytes: Vec<u8>,
    ) -> Checked<BaseColorBindReport> {
        let (target, previous) = self.metallic_roughness_texture_target(id)?;
        self.bind_static_png(target, PreviousBinding::MetallicRoughness(previous), bytes)
    }

    /// Replace the image edge in a validated native scene. The authored frame
    /// and strength are unchanged; this never creates a normal binding.
    pub(crate) fn replace_normal_png(
        &mut self,
        id: &str,
        bytes: Vec<u8>,
    ) -> Checked<BaseColorBindReport> {
        let (target, previous) = self.normal_texture_target(id)?;
        self.bind_static_png(target, PreviousBinding::Normal(previous), bytes)
    }

    fn bind_static_png(
        &mut self,
        target: usize,
        previous: PreviousBinding,
        bytes: Vec<u8>,
    ) -> Checked<BaseColorBindReport> {
        use BaseColorDisposition::{Appended, Replaced, Reused, Unchanged};
        let current = previous.image();
        let (image, disposition) = if let Some(old) =
            current.filter(|&old| self.images[old].bytes() == bytes.as_slice())
        {
            (old, Unchanged)
        } else if let Some(existing) = self
            .images
            .iter()
            .position(|i| i.bytes() == bytes.as_slice())
        {
            (existing, Reused)
        } else if let Some(old) =
            current.filter(|&old| !self.other_image_users(target, previous, old))
        {
            (old, Replaced)
        } else {
            (self.images.len(), Appended)
        };

        let undo = match disposition {
            Unchanged | Reused => ImageUndo::None,
            Replaced => {
                let next = Image::new(bytes).map_err(png_error)?;
                ImageUndo::Slot(std::mem::replace(&mut self.images[image], next))
            }
            Appended => {
                if image >= texture::MAX_IMAGES {
                    return Err(table_budget());
                }
                let next = Image::new(bytes).map_err(png_error)?;
                let mut table = Vec::new();
                table
                    .try_reserve_exact(image + 1)
                    .map_err(|_| table_budget())?;
                table.extend(self.images.iter().cloned());
                table.push(next);
                ImageUndo::Table(std::mem::replace(&mut self.images, table))
            }
        };
        previous.install(&mut self.objects[target], image);

        let result = (|| {
            // Charge the prospective table, not a simultaneous old/new pair.
            // Stock PNG storage is independent of the indices but contributes
            // to these cap totals. Neither this nor save-size counting inflates.
            let mut budget = self.generic_texture_budget()?;
            self.charge_stock_top_texture(&mut budget)?;
            let compact_save_bytes = self.compact_save_size()?;

            let selected = &self.images[image];
            if matches!(previous, PreviousBinding::Normal(_)) {
                // A raw-byte match may already be decoded as color or MR.
                // A cached PNG is not proof of forward normal data in RGB.
                selected.validate_normal_role().map_err(png_error)?;
            }
            // OPAQUE uses the generic decoder without MASK-specific alpha
            // restrictions. Any later semantic validation reuses this cache.
            let [width, height] = selected.pixels().map_err(png_error)?.extent();
            self.validate()?;
            Ok(BaseColorBindReport {
                image,
                disposition,
                width,
                height,
                embedded_bytes: selected.bytes().len(),
                compact_save_bytes,
            })
        })();
        if result.is_err() {
            previous.restore(&mut self.objects[target]);
            match undo {
                ImageUndo::None => {}
                ImageUndo::Slot(old) => self.images[image] = old,
                ImageUndo::Table(old) => self.images = old,
            }
        }
        result
    }
}
