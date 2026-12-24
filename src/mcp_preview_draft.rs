//! Prospective visual feedback: one clone, one revision, two PNGs, no commit.

use super::{
    bad_arg, base64, encode_png_limited, geometry_stats, problem, visible, CachedWorld, Checked,
    Images, Limited, Object, Renderer, Session, MIN_PREVIEW,
};
use crate::{
    render::DraftWorkError,
    scene::{PickProfile, DRAFT_BATCH_BYTES, DRAFT_COMMANDS},
};
use serde_json::{json, Value};

pub(super) const PAINTED_SOURCE: &str = "painted_source";

const MAX_WIDTH: u32 = 192;
const MAX_HEIGHT: u32 = 128;
const DEFAULT_HEIGHT: u32 = 108;
const MAX_IMAGE_BYTES: usize = 96 * 1024;

pub(super) fn execute(
    session: &Session,
    id: &str,
    args: &Object,
    cache: &mut Option<CachedWorld>,
    renderer: &mut Renderer,
) -> Checked<(Value, Images)> {
    let owner = if let Some(source) = args.get(PAINTED_SOURCE) {
        let got = painted_owner(session, id, args, source, cache.as_ref(), renderer);
        // Verify first; then retire the previous receipt and generated world
        // before potentially cloning/generating a different draft world.
        *cache = None;
        Some(got?)
    } else {
        session.require_revision(args)?;
        None
    };
    let (width, height) = (dimension(args, "width")?, dimension(args, "height")?);
    let yaw = yaw_pair(args)?;
    let batch = args
        .get("batch")
        .filter(|v| v.is_object())
        .ok_or_else(|| bad_arg("batch", "expected a versioned command batch object"))?;
    let mut bytes = Limited::new(DRAFT_BATCH_BYTES);
    serde_json::to_writer(&mut bytes, batch).map_err(|_| {
        problem(
            "draft_budget",
            "batch",
            "compact draft batch exceeds 32 KiB",
        )
    })?;
    let text = std::str::from_utf8(&bytes.bytes)
        .map_err(|_| problem("encoding", "batch", "non-UTF-8 command serialization"))?;
    let draft = match owner.as_deref() {
        Some(owner) => session.scene.preview_painted_draft(text, owner)?,
        None => session.scene.preview_draft(text)?,
    };
    let changed = draft != session.scene;
    drop(bytes);
    // Support two pictures without keeping two generated worlds. The
    // committed project, revision and history never leave their Session.
    *cache = None;
    let world = draft.generate()?;
    drop(draft);
    let cameras = yaw.map(|angle| {
        let mut camera = world.camera;
        if angle != 0. {
            camera.eye = camera.target
                + glam::Quat::from_rotation_y(angle.to_radians()) * (camera.eye - camera.target);
        }
        camera
    });
    if cameras[0].eye == cameras[1].eye {
        return Err(bad_arg(
            "yaw_degrees",
            "the two angles produce the same camera",
        ));
    }
    renderer
        .check_draft_work(
            &world,
            &cameras,
            [width as usize, height as usize],
            owner.is_some(),
        )
        .map_err(|error| match error {
            DraftWorkError::CameraBudget => problem(
                "draft_work_budget",
                "views",
                "camera work exceeds the two-view draft budget",
            ),
            DraftWorkError::ShadowBudget => problem(
                "draft_work_budget",
                "shadow",
                "shadow work exceeds the draft budget",
            ),
            DraftWorkError::Render(e) => problem("render", "draft", e.to_string()),
        })?;

    let mut images: super::Images = Default::default();
    let mut views = Vec::with_capacity(2);
    for (i, image) in images[..2].iter_mut().enumerate() {
        let path = format!("views[{i}]");
        let rgb = renderer
            .render(&world, &cameras[i], width, height)
            .map_err(|e| problem("render", &path, e.to_string()))?;
        let png = encode_png_limited(width, height, rgb, MAX_IMAGE_BYTES)
            .map_err(|e| problem("image_budget", &path, e.to_string()))?;
        views.push(json!({
            "yaw_deg":yaw[i], "camera":cameras[i], "png_bytes":png.len(), "content_index":i + 1,
        }));
        *image = Some(base64(&png));
    }
    // If either render or encode returned an error, no image escapes.
    let mut data = session.status(id);
    data["proposed"] = json!(true);
    data["changed"] = json!(changed);
    data["width"] = json!(width);
    data["height"] = json!(height);
    data["views"] = json!(views);
    data["geometry"] = geometry_stats(&world);
    if let Some(owner) = owner {
        data["painted_owner"] = json!(owner);
    }
    Ok((data, images))
}

fn painted_owner(
    session: &Session,
    id: &str,
    args: &Object,
    source: &Value,
    cache: Option<&CachedWorld>,
    renderer: &Renderer,
) -> Checked<String> {
    session.require_revision(args)?;
    let source = source
        .as_object()
        .filter(|o| o.len() == 2 && o.contains_key("preview_receipt") && o.contains_key("pixel"))
        .ok_or_else(|| {
            bad_arg(
                PAINTED_SOURCE,
                "expected the committed painted sample receipt and its pixel",
            )
        })?;
    let token = source["preview_receipt"]
        .as_str()
        .filter(|s| s.len() == 40)
        .ok_or_else(|| {
            bad_arg(
                "painted_source.preview_receipt",
                "expected a committed painted sample receipt",
            )
        })?;
    let pixel = source["pixel"]
        .as_array()
        .filter(|p| p.len() == 2)
        .and_then(|p| Some([p[0].as_u64()?, p[1].as_u64()?]))
        .ok_or_else(|| {
            bad_arg(
                "painted_source.pixel",
                "expected two integer coordinates inside the original PNG",
            )
        })?;
    session.scene.validate_painted_draft_profile()?;
    let mut query = Object::new();
    query.insert(
        "expected_revision".into(),
        args["expected_revision"].clone(),
    );
    query.insert("preview_receipt".into(), json!(token));
    query.insert("pixel".into(), json!(pixel));
    let result = visible::locate(
        session,
        id,
        &query,
        cache,
        renderer,
        PickProfile::PaintedSample,
    )
    .map_err(|mut e| {
        if matches!(e.path.as_str(), "preview_receipt" | "pixel") {
            e.path = format!("{PAINTED_SOURCE}.{}", e.path);
        }
        e
    })?;
    let hit = &result["hit"];
    hit["object_id"]
        .as_str()
        .filter(|_| hit["base_color_texture"].is_object())
        .map(str::to_owned)
        .ok_or_else(|| {
            problem(
                "draft_owner",
                "painted_source.pixel",
                "pixel must show the exact painted owner, not sky or an occluder",
            )
        })
}

pub(super) fn painted_source_schema() -> Value {
    json!({"type":"object","additionalProperties":false,"required":["preview_receipt","pixel"],
        "description":"Use the current painted_sample_receipt and the same original PNG pixel as scene_locate_painted_sample; the visible painted owner must be the exact edit ID.",
        "properties":{"preview_receipt":{"type":"string","pattern":"^preview_[0-9a-f]{32}$"},
            "pixel":{"type":"array","minItems":2,"maxItems":2,"items":false,
                "prefixItems":[{"type":"integer","minimum":0,"maximum":191},{"type":"integer","minimum":0,"maximum":127}]}}})
}

pub(super) fn painted_batch_limits() -> Value {
    json!({"properties":{"batch":{"properties":{"commands":{"minItems":1,"maxItems":1,"items":{
        "type":"object","additionalProperties":false,"required":["op","id","material"],
        "properties":{"op":{"const":"modify_object"},"id":{"$ref":"#/$defs/id"},
            "material":{"$ref":"#/$defs/material","description":"Only change base_color. Preserve roughness and metallic exactly."}}
    }}}}}})
}

fn yaw_pair(args: &Object) -> Checked<[f32; 2]> {
    let bad = || {
        bad_arg(
            "yaw_degrees",
            "expected two distinct angles from -180 to 180",
        )
    };
    let values = args
        .get("yaw_degrees")
        .and_then(Value::as_array)
        .filter(|a| a.len() == 2)
        .ok_or_else(bad)?;
    let read = |i: usize| {
        values[i]
            .as_f64()
            .filter(|v| (-180. ..=180.).contains(v))
            .map(|n| n as f32)
            .ok_or_else(bad)
    };
    let yaw = [read(0)?, read(1)?];
    if yaw[0] == yaw[1] || (yaw[0].abs() == 180. && yaw[1].abs() == 180.) {
        return Err(bad());
    }
    Ok(yaw)
}

fn dimensions(key: &str) -> (u32, u32) {
    if key == "width" {
        (MAX_WIDTH, MAX_WIDTH)
    } else {
        (MAX_HEIGHT, DEFAULT_HEIGHT)
    }
}

fn dimension(args: &Object, key: &str) -> Checked<u32> {
    let (max, default) = dimensions(key);
    match args.get(key) {
        None => Ok(default),
        Some(value) => value
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .filter(|n| (MIN_PREVIEW..=max).contains(n))
            .ok_or_else(|| {
                problem(
                    "invalid_arguments",
                    key,
                    format!("expected an integer from {MIN_PREVIEW} to {max}"),
                )
            }),
    }
}

pub(super) fn dimension_schema(key: &str) -> Value {
    let (max, default) = dimensions(key);
    json!({"type":"integer","minimum":MIN_PREVIEW,"maximum":max,"default":default})
}

pub(super) fn batch_schema(batch: &Value) -> Value {
    let mut draft = batch.clone();
    let commands = &mut draft["properties"]["commands"];
    commands["maxItems"] = json!(DRAFT_COMMANDS);
    if let Some(variants) = commands["items"]["oneOf"].as_array_mut() {
        variants.retain(|schema| {
            matches!(
                schema["properties"]["op"]["const"].as_str(),
                Some(
                    "create_object"
                        | "modify_object"
                        | "delete_object"
                        | "duplicate_object"
                        | "set_point_bend"
                        | "clear_point_bend"
                        | "set_light"
                ),
            )
        });
    }
    draft
}
