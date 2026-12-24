//! One startup append using ordinary editor history, without source save rights.
use super::{object_heap, Change, Document, Image, Object, Result, Scene, HISTORY_HEAP_BYTES};

pub(crate) struct StartupAssetMerge {
    scene: Scene,
    suffix: Box<AssetSuffix>,
}

pub(super) struct AssetSuffix {
    first_object: usize,
    first_image: usize,
    objects: Vec<Object>,
    images: Vec<Image>,
}

fn state_mismatch() -> crate::scene::SceneError {
    crate::error(
        "asset_merge_state",
        "--asset",
        "the scene no longer matches this startup asset merge",
    )
}

fn history_budget() -> crate::scene::SceneError {
    crate::error(
        "asset_merge_history_budget",
        "--asset",
        "the asset merge would exceed the editor's undo history budget",
    )
}

impl StartupAssetMerge {
    pub(crate) fn checked(
        scene: Scene,
        first_object: usize,
        first_image: usize,
    ) -> crate::Result<Self> {
        let objects = scene
            .objects
            .get(first_object..)
            .filter(|tail| !tail.is_empty())
            .ok_or_else(state_mismatch)?;
        let images = scene.images.get(first_image..).ok_or_else(state_mismatch)?;
        // Fail before duplicating an unrecordable suffix. Imported PNGs
        // already passed role validation; clones share their decoded handles.
        if AssetSuffix::retained(objects, images, objects.len(), images.len()) > HISTORY_HEAP_BYTES
        {
            return Err(history_budget());
        }
        let suffix = Box::new(AssetSuffix {
            first_object,
            first_image,
            objects: objects.to_vec(),
            images: images.to_vec(),
        });
        if suffix.heap_bytes() > HISTORY_HEAP_BYTES {
            return Err(history_budget());
        }
        Ok(Self { scene, suffix })
    }

    pub(super) fn open(self) -> Result<Document> {
        // Prepare the merged world once. Initial revision zero represents
        // the unchanged native prefix; the appended suffix is one edit.
        let mut document = Document::new(self.scene, None)?;
        document.record(Change::StartupAssetMerge(self.suffix));
        Ok(document)
    }
}

impl AssetSuffix {
    fn retained(
        objects: &[Object],
        images: &[Image],
        object_capacity: usize,
        image_capacity: usize,
    ) -> usize {
        size_of::<Self>()
            + object_capacity * size_of::<Object>()
            + objects.iter().map(object_heap).sum::<usize>()
            + image_capacity * size_of::<Image>()
            + images.iter().map(Image::retained_bytes).sum::<usize>()
    }

    pub(super) fn heap_bytes(&self) -> usize {
        Self::retained(
            &self.objects,
            &self.images,
            self.objects.capacity(),
            self.images.capacity(),
        )
    }

    pub(super) fn apply(&self, document: &mut Document, forward: bool) -> Result<()> {
        if forward {
            if document.scene.objects.len() != self.first_object
                || document.scene.images.len() != self.first_image
            {
                return Err(state_mismatch().into());
            }
            document.scene.objects.extend_from_slice(&self.objects);
            document.scene.images.extend_from_slice(&self.images);
            if let Err(why) = document.rebuild() {
                document.scene.objects.truncate(self.first_object);
                document.scene.images.truncate(self.first_image);
                return Err(why);
            }
        } else {
            if document.scene.objects.get(self.first_object..) != Some(self.objects.as_slice())
                || document.scene.images.get(self.first_image..) != Some(self.images.as_slice())
            {
                return Err(state_mismatch().into());
            }
            let mut objects = document.scene.objects.split_off(self.first_object);
            let mut images = document.scene.images.split_off(self.first_image);
            if let Err(why) = document.rebuild() {
                document.scene.objects.append(&mut objects);
                document.scene.images.append(&mut images);
                return Err(why);
            }
        }
        Ok(())
    }
}
