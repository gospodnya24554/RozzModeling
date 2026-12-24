//! Opt-in recovery of the original stock-top chart and its embedded PNG.
use super::{
    character_scene, error, exact, glb_chunks, invalid, one, unsupported, Animator, ExactF32,
    GarmentReport, Hints, MaterialHint, Result, Verified,
};
use crate::{
    scene::{Material, StockTopAttachment, StockTopTexture},
    stock_garment::{self, TexturedTop},
    texture::Fault,
};
use glam::Vec3;
use serde::{
    de::{self, SeqAccess, Visitor},
    Deserialize, Deserializer,
};
use serde_json::value::RawValue;
use std::fmt;

// Largest canonical Walk BIN: 828,888 bare bytes, 1158*44 vertex,
// 2060*6 triangle and 1158*8 UV bytes, plus 272 KiB aligned PNG.
pub(super) const MAX_BIN_BYTES: usize = 1_179_992;
const MAX_VIEWS: usize = 64;
const PNG_PATH: &str = "stock_athletic_top.texture.png";

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct EmbedHints<'a> {
    #[serde(borrow)]
    buffers: Option<&'a RawValue>,
    #[serde(borrow)]
    images: Option<&'a RawValue>,
    buffer_views: ViewTail,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct BufferHint<'a> {
    byte_length: usize,
    #[serde(borrow)]
    uri: Option<&'a RawValue>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ImageHint<'a> {
    buffer_view: Option<usize>,
    #[serde(borrow)]
    mime_type: Option<&'a str>,
    #[serde(borrow)]
    uri: Option<&'a RawValue>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ViewHint {
    buffer: usize,
    byte_offset: usize,
    byte_length: usize,
}

struct ViewTail {
    count: usize,
    last: Option<ViewHint>,
}

impl<'de> Deserialize<'de> for ViewTail {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct Tail;
        impl<'de> Visitor<'de> for Tail {
            type Value = ViewTail;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a bounded stock buffer view array")
            }

            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<ViewTail, A::Error> {
                let mut tail = ViewTail {
                    count: 0,
                    last: None,
                };
                while let Some(view) = seq.next_element::<ViewHint>()? {
                    if tail.count == MAX_VIEWS {
                        return Err(de::Error::custom("stock buffer view count exceeds the cap"));
                    }
                    tail.count += 1;
                    tail.last = Some(view);
                }
                Ok(tail)
            }
        }
        d.deserialize_seq(Tail)
    }
}

fn embedded_png<'a>(meta: &[u8], bin: &'a [u8]) -> Result<&'a [u8]> {
    // This opt-in scan never changes which metadata the bare route parses.
    let hints: EmbedHints<'_> =
        serde_json::from_slice(meta).map_err(|_| invalid("invalid textured stock GLB metadata"))?;
    let buffer: BufferHint<'_> = one(hints.buffers, "expected one embedded stock buffer")?;
    let image: ImageHint<'_> = one(hints.images, "expected one embedded stock PNG")?;
    if buffer.uri.is_some() || image.uri.is_some() || image.mime_type != Some("image/png") {
        return Err(unsupported(
            "stock top needs an embedded PNG and buffer without URIs",
        ));
    }
    let view_index = image
        .buffer_view
        .ok_or_else(|| unsupported("expected an embedded stock PNG view"))?;
    if view_index >= hints.buffer_views.count {
        return Err(invalid("stock PNG view index is out of range"));
    }
    if view_index + 1 != hints.buffer_views.count {
        return Err(unsupported(
            "stock PNG must use the final stock buffer view",
        ));
    }
    let view = hints
        .buffer_views
        .last
        .ok_or_else(|| invalid("missing stock PNG view"))?;
    if buffer.byte_length != bin.len()
        || view.buffer != 0
        || !view.byte_offset.is_multiple_of(4)
        || view.byte_length == 0
    {
        return Err(invalid("invalid stock PNG buffer or view range"));
    }
    let end = view
        .byte_offset
        .checked_add(view.byte_length)
        .ok_or_else(|| invalid("overflowing stock PNG view range"))?;
    let png = bin
        .get(view.byte_offset..end)
        .ok_or_else(|| invalid("stock PNG view is outside the BIN chunk"))?;
    if end.checked_add((4 - end % 4) % 4) != Some(bin.len()) {
        return Err(invalid("stock PNG view does not end at BIN padding"));
    }
    if png.len() > StockTopTexture::source_png_byte_limit(png) {
        return Err(error(
            "texture_budget",
            PNG_PATH,
            "stock-top PNG exceeds its source or memory budget",
        ));
    }
    Ok(png)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct TopHint<'a> {
    #[serde(borrow)]
    alpha_mode: &'a str,
    pbr_metallic_roughness: TopPbr,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct TopPbr {
    base_color_factor: [ExactF32; 4],
}

fn materials(raw: Option<&RawValue>) -> Result<(Material, Vec3)> {
    let expected = "expected exactly one stock body material and one painted top material";
    let raw = raw.ok_or_else(|| unsupported(expected))?;
    if !raw.get().starts_with('[') {
        return Err(invalid("expected a stock materials array"));
    }
    let [body, top] =
        serde_json::from_str::<[&RawValue; 2]>(raw.get()).map_err(|_| unsupported(expected))?;
    let body: MaterialHint =
        serde_json::from_str(body.get()).map_err(|_| invalid("invalid stock body material"))?;
    let top: TopHint<'_> =
        serde_json::from_str(top.get()).map_err(|_| invalid("invalid stock top material"))?;
    let [r, g, b, alpha] = top.pbr_metallic_roughness.base_color_factor.map(|v| v.0);
    if top.alpha_mode != "OPAQUE" || alpha != 1.0 {
        return Err(unsupported("expected a fully opaque stock top material"));
    }
    Ok((body.body()?, Vec3::new(r, g, b)))
}

pub(super) fn verify(bytes: &[u8]) -> Result<Verified> {
    let (meta, bin) = glb_chunks(bytes, MAX_BIN_BYTES)?;
    let hints: Hints<'_> =
        serde_json::from_slice(meta).map_err(|_| invalid("invalid stock GLB metadata"))?;
    let clip = hints.clip()?;
    if hints.origin()? != Vec3::ZERO {
        return Err(unsupported(
            "textured stock Human must be at its original origin",
        ));
    }
    let (body, tint) = materials(hints.materials)?;
    let png = embedded_png(meta, bin)?;
    // Transfer only this bounded PNG into the new native scene. The native
    // compact/budget checks run before its strict cached decode.
    let attachment = StockTopTexture::from_png(png.to_vec())
        .map_err(|Fault(code, why)| error(code, PNG_PATH, why))?;
    let mut scene = character_scene();
    scene.objects.truncate(1);
    scene.objects[0].material = body;
    let owner = scene.objects[0].id.clone();
    scene.stock_athletic_top = Some(StockTopAttachment::from_stock_import(
        owner, tint, attachment,
    ));
    let compact = scene.compact_save_size()?;
    scene.validate()?;

    let (actor, tint, png, [width, height]) =
        scene.stock_top_for_textured_export(&scene.objects[0].id)?;
    let garment = GarmentReport {
        width,
        height,
        embedded_bytes: png.len(),
    };
    let top = stock_garment::stock().map_err(|why| error("stock_garment_asset", "--asset", why))?;
    let animator = Animator::new(actor)?;
    let reference = |why| error("stock_animation_reference", "--asset", why);
    let payload = TexturedTop::new(top, png, tint).map_err(reference)?;
    let prepared = animator
        .prepare_stock_textured_top_glb(clip, top, payload)
        .map_err(reference)?;
    // The matching writer, not any parsed hint, proves every bone, primitive,
    // atlas coordinate, material, PNG byte, container byte and animation key.
    exact(
        bytes,
        "file does not exactly match the textured stock 60 Hz sampling profile",
        |out| prepared.write(out),
    )?;
    Ok(Verified {
        scene,
        clip,
        joints: animator.joint_count(),
        compact,
        garment: Some(garment),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verified_textured_import_decodes_the_new_owner_png_once() {
        let preset = character_scene();
        let animator = Animator::new(&preset.objects[0]).unwrap();
        let top = stock_garment::stock().unwrap();
        let png = include_bytes!("../../../examples/stock-top-detail-256.png");
        let payload = TexturedTop::new(top, png, Vec3::new(0.25, 0.5, 0.75)).unwrap();
        let mut glb = Vec::new();
        animator
            .prepare_stock_textured_top_glb(crate::rig::Clip::Run, top, payload)
            .unwrap()
            .write(&mut glb)
            .unwrap();

        let verified = verify(&glb).unwrap();
        let top = verified.scene.stock_athletic_top.as_ref().unwrap();
        let texture = top.texture.as_ref().unwrap();
        // Observe the fresh per-image counter before inspecting its cache.
        assert_eq!(texture.decode_entries(), 1);
        let (_, _, bytes, extent) = verified
            .scene
            .stock_top_for_textured_export(&top.actor)
            .unwrap();
        assert_eq!(extent, [256, 256]);
        assert_eq!(bytes, png);
        assert!(std::ptr::eq(bytes, texture.image().unwrap().bytes()));
        assert_eq!(texture.decode_entries(), 1);
    }
}
