//! One explicit, read-only view of the pose already held by a named custom joint.

use super::{
    bad_arg, base64, encode_png_limited, preview_camera, problem, CachedWorld, Checked, Images,
    Object, Renderer, Session, MAX_REVISION, MIN_PREVIEW,
};
use crate::{
    render::DraftWorkError,
    rig::{direct_actor, CustomSkin},
};
use serde_json::{json, Value};

pub(super) const ARG: &str = "custom_joint_pose";
const JOINT_ID: &str = "custom_joint_pose.joint_id";
const REVISION: &str = "custom_joint_pose.expected_revision";
const BUDGET: &str = "custom_joint_preview_budget";
const MAX_WIDTH: u32 = 192;
const MAX_HEIGHT: u32 = 128;
const MAX_PNG: usize = 96 * 1024;

pub(super) fn schema() -> Value {
    json!({
        "type":"object",
        "additionalProperties":false,
        "required":["joint_id","expected_revision"],
        "description":"Show an exact custom joint already held at this committed scene revision. Provide actor, width and height; no edit, saved_joint_pose or committed pick receipt.",
        "properties":{
            "joint_id":{"type":"string","minLength":1,"maxLength":48,
                "not":{"pattern":"[^A-Za-z0-9_.-]"}},
            "expected_revision":{"type":"integer","minimum":0,"maximum":MAX_REVISION}
        }
    })
}

pub(super) fn mode_limits() -> Value {
    json!({
        "required":["actor","width","height"],
        "properties":{"width":{"maximum":MAX_WIDTH},"height":{"maximum":MAX_HEIGHT}},
        "not":{"anyOf":[
            {"required":["saved_joint_pose"],"properties":{"saved_joint_pose":{"const":true}}},
            {"required":["pick_receipt"],"properties":{"pick_receipt":{"const":true}}},
            {"required":["painted_pick_receipt"],"properties":{"painted_pick_receipt":{"const":true}}},
            {"required":["painted_sample_receipt"],"properties":{"painted_sample_receipt":{"const":true}}}
        ]}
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
    let request = args
        .get(ARG)
        .and_then(Value::as_object)
        .filter(|selector| {
            selector
                .keys()
                .all(|key| key == "joint_id" || key == "expected_revision")
        })
        .ok_or_else(|| {
            bad_arg(
                ARG,
                "expected an object with joint_id and expected_revision only",
            )
        })?;
    let joint = request
        .get("joint_id")
        .and_then(Value::as_str)
        .filter(|joint| {
            (1..=48).contains(&joint.len())
                && joint
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.' | b'-'))
        })
        .ok_or_else(|| bad_arg(JOINT_ID, "use 1..=48 ASCII letters, digits, _, . or -"))?;
    session.require_revision(request).map_err(|mut error| {
        error.path = REVISION.into();
        error
    })?;
    let actor_id =
        actor_id.ok_or_else(|| bad_arg("actor", "select the exact custom joint owner"))?;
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

    let actor = direct_actor(&session.scene, Some(actor_id))?;
    let skin = CustomSkin::named(actor, joint, JOINT_ID)?;
    session.scene.require_no_saved_joint_pose()?;
    session
        .scene
        .validate_custom_pose_preview_profile(actor_id)?;

    // Tool::Preview invalidated any receipt before reaching this branch. Do
    // not retain a bind world or install a pick-eligible world for this pose.
    *cache = None;
    let world = skin.preview(&session.scene, actor)?;
    let camera = preview_camera(world.camera, yaw);
    // Same one-camera work cap as the untextured receipt path, without
    // creating owner metadata or probing an authored pose by pixel.
    renderer
        .check_pick_work(&world, &camera, [width as usize, height as usize])
        .map_err(|error| match error {
            DraftWorkError::CameraBudget => problem(
                BUDGET,
                "camera",
                "camera exceeds the held-pose preview work limit",
            ),
            DraftWorkError::ShadowBudget => problem(
                BUDGET,
                "shadow",
                "cold shadow exceeds the held-pose preview work limit",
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
    data["custom_joint"] = json!(skin.report());
    Ok((data, [Some(base64(&png)), None, None, None]))
}
