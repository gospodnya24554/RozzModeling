use super::{json, Client, Value};

const ACTOR: &str = "adult_manikin";
const JOINT: &str = "nose_tip_demo";
const PREVIEW: &str = "scene_preview";
const LOCATE: &str = "scene_locate_static_bend_anchor";

fn open(c: &mut Client) -> Value {
    c.data("scene_open", json!({}), true)["scene_id"].clone()
}

fn apply(c: &mut Client, id: &Value, revision: u64, commands: Vec<Value>) -> Value {
    c.data(
        "scene_apply",
        json!({
            "scene_id":id,"expected_revision":revision,
            "batch":{"version":1,"commands":commands}
        }),
        true,
    )
}

fn hold_pose(c: &mut Client, id: &Value) {
    let held = apply(
        c,
        id,
        0,
        vec![
            json!({"op":"modify_object","id":ACTOR,"position":[1.25,0.375,-0.625]}),
            json!({"op":"set_camera","camera":{
                "eye":[1.3587131684,2.0051365347,-0.3269251037],
                "target":[1.2487131684,1.9831365347,-0.5719251037],"fov_y_deg":18
            }}),
            json!({"op":"set_light",
                "light":{"direction":[-0.7,0.85,0.45],"color":[1,0.91,0.82],"intensity":2.75}}),
            json!({"op":"add_custom_joint","id":ACTOR,"joint":{
                "id":JOINT,"profile":"stock_nose_v1","parent":"head","triangle_index":346,
                "barycentric":[1./3.,1./3.,1./3.],"radius_m":0.018,"axis":"x","angle_deg":10
            }}),
        ],
    );
    assert_eq!(held["revision"], 1);
    assert_eq!(held["geometry_scope"], "bind_only");
}

fn view(id: &Value) -> Value {
    json!({"scene_id":id,"width":176,"height":120})
}

fn named(id: &Value, revision: u64) -> Value {
    let mut args = view(id);
    args["actor"] = json!(ACTOR);
    args["custom_joint_pose"] = json!({"joint_id":JOINT,"expected_revision":revision});
    args
}

fn inspect(c: &mut Client, id: &Value) -> Value {
    c.data("scene_inspect", json!({"scene_id":id,"full":true}), true)
}

fn reject(c: &mut Client, tool: &str, args: Value, code: &str, path: &str) {
    let result = c.tool(tool, args, false);
    assert_eq!(
        result["structuredContent"]["error"]["code"], code,
        "{result}"
    );
    assert_eq!(
        result["structuredContent"]["error"]["path"], path,
        "{result}"
    );
    assert_eq!(result["content"].as_array().unwrap().len(), 1);
}

#[test]
fn named_pose_renders_both_held_angles_without_editing_or_issuing_a_receipt() {
    let mut c = Client::start_with(true, &["--preset", "human"]);
    let id = open(&mut c);
    hold_pose(&mut c, &id);
    let before = inspect(&mut c, &id);
    reject(
        &mut c,
        PREVIEW,
        view(&id),
        "custom_joint_pose_required",
        ACTOR,
    );
    let mut args = named(&id, 1);
    args["saved_joint_pose"] = json!(false);
    args["pick_receipt"] = json!(false);
    let positive = c.tool(PREVIEW, args, true);
    let status = &positive["structuredContent"];
    assert_eq!(status["actor"], ACTOR);
    assert_eq!(status["revision"], 1);
    assert_eq!(status["undo_depth"], 1);
    assert_eq!(status["redo_depth"], 0);
    assert_eq!(
        status["custom_joint"]["joint"]["angle_deg"].as_f64(),
        Some(10.)
    );
    assert_eq!(status["custom_joint"]["joint_index"], 163);
    assert_eq!(status["custom_joint"]["parent_index"], 103);
    assert_eq!(status["custom_joint"]["weighted_vertices"], 74);
    assert!(status.get("preview_receipt").is_none());
    assert!(status.get("joint_pose").is_none());
    assert_eq!(positive["content"].as_array().unwrap().len(), 2);
    assert_eq!(positive["content"][1]["mimeType"], "image/png");
    assert_eq!(inspect(&mut c, &id), before);

    apply(
        &mut c,
        &id,
        1,
        vec![json!({"op":"set_custom_joint_angle","id":ACTOR,"joint_id":JOINT,"angle_deg":-10})],
    );
    let now = inspect(&mut c, &id);
    reject(
        &mut c,
        PREVIEW,
        named(&id, 1),
        "revision_conflict",
        "custom_joint_pose.expected_revision",
    );
    let negative = c.tool(PREVIEW, named(&id, 2), true);
    assert_eq!(
        negative["structuredContent"]["custom_joint"]["joint"]["angle_deg"].as_f64(),
        Some(-10.)
    );
    assert_ne!(
        positive["content"][1]["data"],
        negative["content"][1]["data"]
    );
    assert_eq!(inspect(&mut c, &id), now);
    c.finish();
}

#[test]
fn named_pose_rejects_ambiguous_modes_and_bad_selectors_without_fallback() {
    let mut c = Client::start_with(true, &["--preset", "human"]);
    let id = open(&mut c);
    hold_pose(&mut c, &id);
    let before = inspect(&mut c, &id);
    for (field, value, code, path) in [
        (
            "saved_joint_pose",
            json!(true),
            "invalid_arguments",
            "custom_joint_pose",
        ),
        (
            "pick_receipt",
            json!(true),
            "invalid_arguments",
            "custom_joint_pose",
        ),
        ("actor", json!("no-such-human"), "not_human", "actor"),
        (
            "width",
            json!(193),
            "custom_joint_preview_budget",
            "preview",
        ),
    ] {
        let mut args = named(&id, 1);
        args[field] = value;
        reject(&mut c, PREVIEW, args, code, path);
    }
    let mut args = named(&id, 1);
    args.as_object_mut().unwrap().remove("actor");
    reject(&mut c, PREVIEW, args, "invalid_arguments", "actor");
    for (selector, code, path) in [
        (
            json!({"joint_id":"other","expected_revision":1}),
            "unknown_custom_joint",
            "custom_joint_pose.joint_id",
        ),
        (
            json!({"joint_id":JOINT,"expected_revision":1,"angle_deg":0}),
            "invalid_arguments",
            "custom_joint_pose",
        ),
        (
            json!({"joint_id":JOINT}),
            "invalid_arguments",
            "custom_joint_pose.expected_revision",
        ),
    ] {
        let mut args = named(&id, 1);
        args["custom_joint_pose"] = selector;
        reject(&mut c, PREVIEW, args, code, path);
    }
    assert_eq!(inspect(&mut c, &id), before);
    c.finish();
}

#[test]
fn a_held_pose_preview_retires_other_handles_static_lease_even_on_late_error() {
    let mut c = Client::start_with(true, &["--preset", "human"]);
    let posed = open(&mut c);
    let static_scene = open(&mut c);
    hold_pose(&mut c, &posed);
    apply(
        &mut c,
        &static_scene,
        0,
        vec![json!({"op":"delete_object","id":ACTOR})],
    );
    let mut pick = view(&static_scene);
    pick["pick_receipt"] = json!(true);
    let first = c.data(PREVIEW, pick.clone(), true);
    let lookup = |r: &Value| {
        json!({"scene_id":static_scene,"expected_revision":1,
            "preview_receipt":r["preview_receipt"],"pixel":[80,60]})
    };
    c.data(LOCATE, lookup(&first), true);
    c.tool(PREVIEW, named(&posed, 1), true);
    reject(
        &mut c,
        LOCATE,
        lookup(&first),
        "stale_preview",
        "preview_receipt",
    );

    // Top and bottom of sixteen coextensive slabs exceed 24 Mi visits
    // when shadow preflight runs. No partial posed PNG may escape.
    let mut commands = vec![json!({"op":"set_light",
        "light":{"direction":[0,1,0],"color":[1,1,1],"intensity":1}})];
    commands.extend((0..16).map(|i| {
        json!({"op":"create_object","object":{
            "id":format!("slab-{i}"),"position":[0,5.0+f64::from(i)*0.2,0],
            "geometry":{"kind":"box","size":[30,0.1,30]},
            "material":{"base_color":[0.3,0.4,0.5],"roughness":0.8,"metallic":0}
        }})
    }));
    apply(&mut c, &posed, 1, commands);
    let before = inspect(&mut c, &posed);
    let second = c.data(PREVIEW, pick, true);
    reject(
        &mut c,
        PREVIEW,
        named(&posed, 2),
        "custom_joint_preview_budget",
        "shadow",
    );
    reject(
        &mut c,
        LOCATE,
        lookup(&second),
        "stale_preview",
        "preview_receipt",
    );
    assert_eq!(inspect(&mut c, &posed), before);
    c.finish();
}
