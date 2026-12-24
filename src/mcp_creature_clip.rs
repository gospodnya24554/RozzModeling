//! One bounded, read-only view of a direct procedural creature's native clip.

use super::{
    bad_arg, base64, encode_png_limited, preview_camera, problem, CachedWorld, Checked, Images,
    Object, Renderer, Session, MAX_REVISION, MIN_PREVIEW,
};
use crate::{
    creature::{self, Motion},
    render::DraftWorkError,
    scene::SceneError,
};
use serde_json::{json, Value};

pub(super) const ARG: &str = "creature_clip";
const CLIP: &str = "creature_clip.clip";
const TIME: &str = "creature_clip.time_seconds";
const REVISION: &str = "creature_clip.expected_revision";
const SCOPE: &str = "creature_preview_scope";
const BUDGET: &str = "creature_preview_budget";
const MAX_WIDTH: u32 = 192;
const MAX_HEIGHT: u32 = 128;
const MAX_PNG: usize = 96 * 1024;

pub(super) fn schema() -> Value {
    json!({
        "type":"object",
        "additionalProperties":false,
        "required":["clip","time_seconds","expected_revision"],
        "description":"Sample one native direct creature clip at an exact committed revision, only in CPU preview.",
        "properties":{
            "clip":{"type":"string","enum":["Idle","Walk"]},
            "time_seconds":{"type":"number","minimum":0,
                "description":"Finite seconds within the selected creature's closed clip interval (inspect_rig reports its duration)."},
            "expected_revision":{"type":"integer","minimum":0,"maximum":MAX_REVISION}
        }
    })
}

pub(super) fn mode_limits() -> Value {
    json!({
        "required":["actor","width","height"],
        "properties":{"width":{"maximum":MAX_WIDTH},"height":{"maximum":MAX_HEIGHT}},
        "not":{"anyOf":[
            {"required":[super::custom_pose::ARG]},
            {"required":["saved_joint_pose"],"properties":{"saved_joint_pose":{"const":true}}},
            {"required":["pick_receipt"],"properties":{"pick_receipt":{"const":true}}},
            {"required":["painted_pick_receipt"],"properties":{"painted_pick_receipt":{"const":true}}},
            {"required":["painted_sample_receipt"],"properties":{"painted_sample_receipt":{"const":true}}}
        ]}
    })
}

pub(super) fn incompatible() -> SceneError {
    problem(
        SCOPE,
        ARG,
        "cannot combine creature clip preview with a saved pose, custom joint pose or committed pick receipt",
    )
}

struct Selector<'a> {
    fields: &'a Object,
    motion: Motion,
    name: &'static str,
    seconds: f32,
}

fn selector(args: &Object) -> Checked<Selector<'_>> {
    let fields = args
        .get(ARG)
        .and_then(Value::as_object)
        .filter(|s| {
            s.keys()
                .all(|key| matches!(key.as_str(), "clip" | "time_seconds" | "expected_revision"))
        })
        .ok_or_else(|| {
            bad_arg(
                ARG,
                "expected an object with clip, time_seconds and expected_revision only",
            )
        })?;
    let (motion, name) = match fields.get("clip").and_then(Value::as_str) {
        Some("Idle") => (Motion::Idle, "Idle"),
        Some("Walk") => (Motion::Walk, "Walk"),
        _ => {
            return Err(problem(
                "creature_clip",
                CLIP,
                "expected native Idle or Walk",
            ))
        }
    };
    let seconds = fields
        .get("time_seconds")
        .and_then(Value::as_f64)
        .filter(|n| (0.0..=f64::from(f32::MAX)).contains(n))
        .ok_or_else(|| bad_arg(TIME, "expected finite nonnegative seconds"))?
        as f32;
    Ok(Selector {
        fields,
        motion,
        name,
        seconds,
    })
}

pub(super) fn execute(
    session: &Session,
    id: &str,
    args: &Object,
    actor_id: Option<&str>,
    view: (u32, u32, f32),
    cache: &mut Option<CachedWorld>,
    renderer: &mut Renderer,
) -> Checked<(Value, Images)> {
    let request = selector(args)?;
    session
        .require_revision(request.fields)
        .map_err(|mut error| {
            error.path = REVISION.into();
            error
        })?;
    let actor_id =
        actor_id.ok_or_else(|| bad_arg("actor", "select the exact direct creature ID"))?;
    let (width, height, yaw) = view;
    if !args.contains_key("width")
        || !args.contains_key("height")
        || !(MIN_PREVIEW..=MAX_WIDTH).contains(&width)
        || !(MIN_PREVIEW..=MAX_HEIGHT).contains(&height)
    {
        return Err(problem(
            BUDGET,
            "preview",
            "request explicit dimensions: width 32..192 and height 32..128",
        ));
    }
    let actor = creature::selected(&session.scene, Some(actor_id))?.ok_or_else(|| {
        problem(
            SCOPE,
            "actor",
            "expected the ID of a direct procedural creature",
        )
    })?;
    // Do not silently drop a persisted pose on another actor in the view.
    session.scene.require_no_authored_rig_pose()?;

    // Preview has already conservatively invalidated the old pick receipt.
    // As with the held pose, hold no second cached world or pick owner table.
    *cache = None;
    let mesh = creature::pose(actor, request.motion, request.seconds).map_err(|mut error| {
        if error.code == "creature_time" {
            error.path = TIME.into();
        }
        error
    })?;
    let mut world = session.scene.generate_excluding(&[actor_id])?;
    world.meshes.push(mesh);
    if world.textured() {
        return Err(problem(
            SCOPE,
            ARG,
            "creature clip preview requires an untextured CPU scene",
        ));
    }
    let camera = preview_camera(world.camera, yaw);
    renderer
        .check_pick_work(&world, &camera, [width as usize, height as usize])
        .map_err(|error| match error {
            DraftWorkError::CameraBudget => problem(
                BUDGET,
                "camera",
                "camera exceeds the creature clip preview work limit",
            ),
            DraftWorkError::ShadowBudget => problem(
                BUDGET,
                "shadow",
                "cold shadow exceeds the creature clip preview work limit",
            ),
            DraftWorkError::Render(error) => problem("render", "preview", error.to_string()),
        })?;
    let pixels = renderer
        .render(&world, &camera, width, height)
        .map_err(|error| problem("render", "preview", error.to_string()))?;
    let png = encode_png_limited(width, height, pixels, MAX_PNG)
        .map_err(|error| problem("image_budget", "preview", error.to_string()))?;
    let mut data = session.status(id);
    data["actor"] = json!(actor_id);
    data["width"] = json!(width);
    data["height"] = json!(height);
    data["png_bytes"] = json!(png.len());
    data["camera"] = json!(camera);
    data["yaw_deg"] = json!(yaw);
    data[ARG] = json!({"clip":request.name,"time_seconds":request.seconds});
    Ok((data, [Some(base64(&png)), None, None, None]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creature_selector_is_exact_and_time_is_not_wrapped() {
        let at =
            json!({"creature_clip":{"clip":"Idle","expected_revision":0,"time_seconds":0.875}});
        let sample = selector(at.as_object().unwrap()).unwrap();
        assert_eq!(sample.name, "Idle");
        assert_eq!(sample.seconds.to_bits(), 0.875_f32.to_bits());
        for (fields, path) in [
            (
                json!({"clip":"idle","expected_revision":0,"time_seconds":0}),
                CLIP,
            ),
            (
                json!({"clip":"Walk","expected_revision":0,"time_seconds":-1e-50}),
                TIME,
            ),
            (
                json!({"clip":"Walk","expected_revision":0,"time_seconds":"0"}),
                TIME,
            ),
            (
                json!({"clip":"Walk","expected_revision":0,"time_seconds":1e100}),
                TIME,
            ),
            (
                json!({"clip":"Walk","expected_revision":0,"time_seconds":0,"file":"other"}),
                ARG,
            ),
        ] {
            let input = json!({"creature_clip":fields});
            assert_eq!(
                selector(input.as_object().unwrap()).err().unwrap().path,
                path
            );
        }
    }
}
