use super::{json, Client, Value};

const LOCATE: &str = "scene_locate_static_bend_anchor";
const PIXEL: [u32; 2] = [55, 40];

struct Seed(std::path::PathBuf);

impl Seed {
    fn new(scene: &Value) -> Self {
        let tick = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("rz-mcp-pick-{}-{tick}.json", std::process::id()));
        std::fs::write(&path, serde_json::to_vec(scene).unwrap()).unwrap();
        Self(path)
    }

    fn client(&self) -> Client {
        Client::start_with(true, &["--scene", self.0.to_str().unwrap()])
    }
}

impl Drop for Seed {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn mat(rgb: [f32; 3]) -> Value {
    json!({"base_color":rgb, "roughness":0.8, "metallic":0})
}

fn panel(id: &str, z: f32, rgb: [f32; 3]) -> Value {
    json!({"id":id,"position":[0.35,-0.06,z],"material":mat(rgb),
        "geometry":{"kind":"modified","source":{"kind":"mesh",
            "positions":[[-1.1,-0.9,0],[1.4,-0.8,0],[-0.85,1.2,0]],
            "normals":[[0,0,1],[0,0,1],[0,0,1]],"indices":[0,1,2]},
            "modifiers":[{"kind":"scale","factors":[1.4,0.7,1]}]}})
}

fn ordinary_scene(objects: Vec<Value>, sun: Value) -> Value {
    json!({"version":1,"camera":{"eye":[0,0,5],"target":[0,0,0],"fov_y_deg":40},
        "light":sun,"objects":objects})
}

fn panel_scene() -> Value {
    ordinary_scene(
        vec![
            panel("far-blue-panel", -0.15, [0.025, 0.04, 0.95]),
            panel("edit-target-42", 1., [0.02, 0.78, 0.03]),
            json!({"id":"cover-orange","position":[0.188825,-0.11544,2.4],
                "geometry":{"kind":"box","size":[0.48,0.42,0.18]},
                "material":mat([0.88,0.030,0.015])}),
        ],
        json!({"direction":[0.25,0.6,0.71],"color":[1,1,1],"intensity":3}),
    )
}

fn view(id: &Value, opt: Option<bool>, yaw: i32) -> Value {
    let mut args = json!({"scene_id":id,"width":96,"height":72,"yaw_deg":yaw});
    if let Some(opt) = opt {
        args["pick_receipt"] = json!(opt);
    }
    args
}

fn lease(frame: &Value) -> &Value {
    let value = &frame["structuredContent"]["preview_receipt"];
    assert!(value.as_str().is_some_and(|s| s.starts_with("preview_")));
    value
}

fn lookup(id: &Value, revision: u64, token: &Value, pixel: [u32; 2]) -> Value {
    json!({"scene_id":id,"expected_revision":revision,"preview_receipt":token,"pixel":pixel})
}

fn rejected(c: &mut Client, args: Value, code: &str) {
    let r = c.tool(LOCATE, args, false);
    assert_eq!(r["structuredContent"]["error"]["code"], code);
    assert_eq!(r["content"].as_array().unwrap().len(), 1);
}

fn close(actual: &Value, ideal: [f64; 3]) {
    for (value, want) in actual.as_array().unwrap().iter().zip(ideal) {
        assert!((value.as_f64().unwrap() - want).abs() < 3e-6, "{actual}");
    }
}

fn pack(commands: impl IntoIterator<Item = Value>) -> Value {
    json!({"version":1,"commands":commands.into_iter().collect::<Vec<_>>()})
}

#[test]
fn opaque_receipt_identifies_only_the_visible_owner_and_the_unbent_space() {
    let seed = Seed::new(&panel_scene());
    let input = std::fs::read(&seed.0).unwrap();
    let mut c = seed.client();
    let id = c.data("scene_open", json!({}), true)["scene_id"].clone();
    let old = c.tool("scene_preview", view(&id, None, 0), true);
    assert_eq!(
        old,
        c.tool("scene_preview", view(&id, Some(false), 0), true)
    );
    let receipt = c.tool("scene_preview", view(&id, Some(true), 0), true);
    assert_eq!(old["content"][1], receipt["content"][1]);
    let blocked = c.data(LOCATE, lookup(&id, 0, lease(&receipt), PIXEL), true);
    assert_eq!(blocked["hit"]["object_id"], "cover-orange");
    assert!(blocked["hit"]["anchor"].is_null());
    let sky = c.data(LOCATE, lookup(&id, 0, lease(&receipt), [0, 0]), true);
    assert!(sky["hit"].is_null());
    let remove = pack([json!({"op":"delete_object","id":"cover-orange"})]);
    let rev = c.data(
        "scene_apply",
        json!({
            "scene_id":id,"expected_revision":0,"batch":remove
        }),
        true,
    );
    assert_eq!(rev["revision"], 1);
    rejected(
        &mut c,
        lookup(&id, 0, lease(&receipt), PIXEL),
        "revision_conflict",
    );
    rejected(
        &mut c,
        lookup(&id, 1, lease(&receipt), PIXEL),
        "stale_preview",
    );
    let actual = c.tool("scene_preview", view(&id, Some(true), 0), true);
    let open = c.data(LOCATE, lookup(&id, 1, lease(&actual), PIXEL), true);
    let hit = &open["hit"];
    assert_eq!(hit["object_id"], "edit-target-42");
    assert_eq!(hit["triangle_index"], 0);
    assert_eq!(hit["vertex_indices"], json!([0, 1, 2]));
    assert_eq!(hit["anchor"]["space"], "object_local_m");
    assert_eq!(hit["anchor"]["state"], "post_prefix_pre_local_bend");
    // Independent pinhole/triangle math: d=4m, tan(20°), original
    // 96x72 pixel centre (55.5,40.5), affine scale then translation.
    close(&hit["point_world_m"], [0.30330853, -0.18198512, 1.]);
    close(&hit["anchor"]["anchor_m"], [-0.04669147, -0.12198512, 0.]);
    close(&hit["barycentric"], [0.27919562, 0.39397682, 0.32682755]);
    assert_ne!(actual["content"][1], receipt["content"][1]);

    let bend_cmd = pack([json!({
        "op":"set_point_bend","id":"edit-target-42","controller":{
            "id":"shape","space":"object_local_m","anchor_m":hit["anchor"]["anchor_m"],
            "axis":[0,1,0],"radius_m":2.3,"angle_deg":38,"falloff":"quartic_sphere"
        }
    })]);
    c.data(
        "scene_apply",
        json!({"scene_id":id,"expected_revision":1,"batch":bend_cmd}),
        true,
    );
    let bent = c.tool("scene_preview", view(&id, Some(true), 0), true);
    let picked = c.data(LOCATE, lookup(&id, 2, lease(&bent), PIXEL), true);
    let hit = &picked["hit"];
    assert_eq!(hit["object_id"], "edit-target-42");
    let w = hit["barycentric"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_f64().unwrap())
        .collect::<Vec<_>>();
    // An independently scaled copy of the source triangle, not world minus
    // placement and not the already deformed displayed triangle.
    close(
        &hit["anchor"]["anchor_m"],
        [
            w[0] * (-1.54) + w[1] * 1.96 + w[2] * (-1.19),
            w[0] * (-0.63) + w[1] * (-0.56) + w[2] * 0.84,
            0.,
        ],
    );
    // Independent f64 ray-plane against three explicitly rotated vertices,
    // then interpolation of the pre-bend source triangle with those weights.
    close(&hit["point_world_m"], [0.29266878, -0.17560127, 1.14031580]);
    close(&hit["anchor"]["anchor_m"], [-0.07359451, -0.11560127, 0.]);
    let status = c.data("scene_inspect", json!({"scene_id":id,"full":true}), true);
    assert_eq!(status["revision"], 2);
    assert_eq!(status["undo_depth"], 2);
    assert_eq!(std::fs::read(&seed.0).unwrap(), input);
    c.finish();
}

#[test]
fn leases_bind_cache_handle_and_camera_even_when_pixels_are_identical() {
    let seed = Seed::new(&panel_scene());
    let mut c = seed.client();
    let a = c.data("scene_open", json!({}), true)["scene_id"].clone();
    let b = c.data("scene_open", json!({}), true)["scene_id"].clone();
    let one = c.tool("scene_preview", view(&a, Some(true), 0), true);
    c.data("scene_inspect", json!({"scene_id":a,"full":true}), true);
    assert_eq!(
        c.data(LOCATE, lookup(&a, 0, lease(&one), PIXEL), true)["hit"]["object_id"],
        "cover-orange"
    );
    rejected(&mut c, lookup(&b, 0, lease(&one), PIXEL), "stale_preview");
    let two = c.tool("scene_preview", view(&b, Some(true), 0), true);
    assert_eq!(one["content"][1], two["content"][1]);
    assert_ne!(lease(&one), lease(&two));
    rejected(&mut c, lookup(&a, 0, lease(&one), PIXEL), "stale_preview");
    rejected(
        &mut c,
        lookup(&b, 0, lease(&two), [96, 40]),
        "invalid_arguments",
    );
    let other = c.tool("scene_preview", view(&b, None, 21), true);
    assert_ne!(other["content"][1], two["content"][1]);
    rejected(&mut c, lookup(&b, 0, lease(&two), PIXEL), "stale_preview");
    let three = c.tool("scene_preview", view(&b, Some(true), 0), true);
    // Existing prospective validation evicts its world before its semantic error,
    // without changing renderer colour, camera or scene revision.
    c.data(
        "scene_validate",
        json!({"scene_id":b,"batch":pack([
            json!({"op":"modify_object","id":"missing","position":[0,0,0]})
        ])}),
        false,
    );
    rejected(&mut c, lookup(&b, 0, lease(&three), PIXEL), "stale_preview");

    let four = c.tool("scene_preview", view(&b, Some(true), 0), true);
    c.data("scene_close", json!({"scene_id":b}), true);
    rejected(&mut c, lookup(&b, 0, lease(&four), PIXEL), "unknown_scene");
    c.finish();
}

#[test]
fn a_failed_draft_work_pass_invalidates_the_preceding_receipt() {
    let slabs = (0u8..8)
        .map(|i| {
            json!({
                "id":format!("slab-{i}"),"position":[0,5.+f32::from(i)*0.2,0],
                "geometry":{"kind":"box","size":[30,0.1,30]},"material":mat([0.3,0.4,0.5])
            })
        })
        .collect();
    let scene = ordinary_scene(
        slabs,
        json!({"direction":[0,1,0],"color":[1,1,1],"intensity":1}),
    );
    let seed = Seed::new(&scene);
    let mut c = seed.client();
    let id = c.data("scene_open", json!({}), true)["scene_id"].clone();
    let first = c.tool("scene_preview", view(&id, Some(true), 0), true);
    let full = json!({"scene_id":id,"full":true});
    let before = c.data("scene_inspect", full.clone(), true);
    let copies = pack((0..8).map(|i| {
        json!({
            "op":"duplicate_object","id":"slab-0","new_id":format!("extra-slab-{i}")
        })
    }));
    // More than 24Mi shadow visits; the preflight touches renderer scratch.
    let fail = c.tool(
        "scene_preview_draft",
        json!({
            "scene_id":id,"expected_revision":0,"yaw_degrees":[0,-18],"batch":copies
        }),
        false,
    );
    assert_eq!(
        fail["structuredContent"]["error"]["code"],
        "draft_work_budget"
    );
    assert_eq!(fail["structuredContent"]["error"]["path"], "shadow");
    assert_eq!(fail["content"].as_array().unwrap().len(), 1);
    rejected(
        &mut c,
        lookup(&id, 0, lease(&first), PIXEL),
        "stale_preview",
    );
    assert_eq!(c.data("scene_inspect", full, true), before);
    let second = c.tool("scene_preview", view(&id, Some(true), 0), true);
    let same = pack([json!({"op":"modify_object","id":"slab-0","position":[0,5,0]})]);
    let draft = c.tool(
        "scene_preview_draft",
        json!({
            "scene_id":id,"expected_revision":0,"yaw_degrees":[0,-18],"batch":same,
            "width":96,"height":72
        }),
        true,
    );
    assert!(draft["structuredContent"]["preview_receipt"].is_null());
    assert_eq!(draft["content"][1], second["content"][1]);
    rejected(
        &mut c,
        lookup(&id, 0, lease(&second), PIXEL),
        "stale_preview",
    );
    c.finish();
}

#[test]
fn opt_in_scope_refuses_procedural_terrain_without_disabling_plain_preview() {
    let mut c = Client::start(true);
    let id = c.data("scene_open", json!({}), true)["scene_id"].clone();
    let old = c.tool("scene_preview", view(&id, None, 0), true);
    let denied = c.tool("scene_preview", view(&id, Some(true), 0), false);
    assert_eq!(denied["structuredContent"]["error"]["code"], "pick_scope");
    assert_eq!(denied["content"].as_array().unwrap().len(), 1);
    assert_eq!(c.tool("scene_preview", view(&id, None, 0), true), old);
    c.finish();
}

#[test]
fn authored_custom_joint_refuses_both_committed_preview_modes_at_the_same_revision() {
    let mut c = Client::start_with(true, &["--preset", "human"]);
    let id = c.data("scene_open", json!({}), true)["scene_id"].clone();
    let joint = json!({
        "id":"nose_tip_demo","profile":"stock_nose_v1","parent":"head","axis":"x",
        "triangle_index":346,"barycentric":[1./3.,1./3.,1./3.],"radius_m":0.018,"angle_deg":10
    });
    let add = pack([json!({"op":"add_custom_joint","id":"adult_manikin","joint":joint})]);
    let active = c.data(
        "scene_apply",
        json!({
            "scene_id":id,"expected_revision":0,"batch":add
        }),
        true,
    );
    assert_eq!(active["revision"], 1);
    assert_eq!(active["geometry_scope"], "bind_only");
    let full = json!({"scene_id":id,"full":true});
    let before = c.data("scene_inspect", full.clone(), true);
    for opt in [None, Some(true)] {
        let r = c.tool("scene_preview", view(&id, opt, 0), false);
        assert_eq!(
            r["structuredContent"]["error"]["code"],
            "custom_joint_pose_required"
        );
        assert_eq!(r["content"].as_array().unwrap().len(), 1);
    }
    assert_eq!(c.data("scene_inspect", full, true), before);
    c.finish();
}

#[test]
fn preparing_the_bare_visible_panel_enables_its_anchor_without_changing_the_image() {
    let mut object = panel("surface", 1., [0.02, 0.78, 0.03]);
    object["geometry"] = object["geometry"]["source"].take();
    let scene = ordinary_scene(
        vec![object],
        json!({"direction":[0.25,0.6,0.71],"color":[1.,1.,1.],"intensity":3.}),
    );
    let seed = Seed::new(&scene);
    let mut cli = seed.client();
    let tools = cli.request("tools/list", json!({}));
    let variants = tools["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "scene_apply")
        .unwrap()["inputSchema"]["properties"]["batch"]["properties"]["commands"]["items"]["oneOf"]
        .as_array()
        .unwrap();
    assert!(variants
        .iter()
        .any(|v| v["properties"]["op"]["const"] == "prepare_point_bend"));
    let id = cli.data("scene_open", json!({}), true)["scene_id"].clone();
    let before = cli.tool("scene_preview", view(&id, Some(true), 0), true);
    let hit = cli.data(LOCATE, lookup(&id, 0, lease(&before), PIXEL), true);
    assert_eq!(hit["hit"]["object_id"], "surface");
    assert!(hit["hit"]["anchor"].is_null());

    let batch = pack([json!({"op":"prepare_point_bend","id":"surface"})]);
    let valid = cli.data("scene_validate", json!({"scene_id":id,"batch":batch}), true);
    assert_eq!(valid["revision"], 0);
    let inspect = |cli: &mut Client| {
        cli.data("scene_inspect", json!({"scene_id":id,"full":true}), true)["scene"].clone()
    };
    let original = inspect(&mut cli);
    assert_eq!(original["objects"][0]["geometry"]["kind"], "mesh");
    let applied = cli.data(
        "scene_apply",
        json!({"scene_id":id,"expected_revision":0,"batch":batch}),
        true,
    );
    assert_eq!(applied["revision"], 1);
    let after = cli.tool("scene_preview", view(&id, Some(true), 0), true);
    assert_eq!(before["content"][1], after["content"][1]);
    let hit = cli.data(LOCATE, lookup(&id, 1, lease(&after), PIXEL), true);
    assert_eq!(hit["hit"]["object_id"], "surface");
    assert_eq!(hit["hit"]["anchor"]["state"], "post_prefix_pre_local_bend");
    let bend = pack([json!({"op":"set_point_bend","id":"surface","controller":{
        "id":"shape","space":"object_local_m",
        "anchor_m":hit["hit"]["anchor"]["anchor_m"],
        "axis":[0,1,0],"radius_m":2.3,"angle_deg":38,"falloff":"quartic_sphere"
    }})]);
    let bent = cli.data(
        "scene_apply",
        json!({"scene_id":id,"expected_revision":1,"batch":bend}),
        true,
    );
    assert_eq!(bent["revision"], 2);
    let changed = cli.tool("scene_preview", view(&id, None, 0), true);
    assert_ne!(before["content"][1], changed["content"][1]);
    for revision in [2, 3] {
        let undone = cli.data(
            "scene_undo",
            json!({"scene_id":id,"expected_revision":revision}),
            true,
        );
        assert_eq!(undone["revision"], revision + 1);
    }
    assert_eq!(inspect(&mut cli), original);
    cli.finish();
}

#[test]
fn returning_to_a_plain_mesh_restores_draft_preview_at_its_new_revision() {
    let mut object = panel("surface", 1., [0.02, 0.78, 0.03]);
    object["geometry"] = object["geometry"]["source"].take();
    let scene = ordinary_scene(
        vec![object],
        json!({"direction":[0.25,0.6,0.71],"color":[1.,1.,1.],"intensity":3.}),
    );
    let seed = Seed::new(&scene);
    let mut cli = seed.client();
    let id = cli.data("scene_open", json!({}), true)["scene_id"].clone();
    let inspect = |cli: &mut Client| {
        cli.data("scene_inspect", json!({"scene_id":id,"full":true}), true)["scene"].clone()
    };
    let original = inspect(&mut cli);
    let draft = |revision| {
        json!({"scene_id":id,"expected_revision":revision,
        "batch":pack([json!({"op":"modify_object","id":"surface","position":[0.3,-0.06,1]})]),
        "width":96,"height":72,"yaw_degrees":[0,-18]})
    };
    let prior = cli.tool("scene_preview_draft", draft(0), true);
    assert_eq!(prior["content"].as_array().unwrap().len(), 3);
    let prepare = pack([json!({"op":"prepare_point_bend","id":"surface"})]);
    let prepared = cli.data(
        "scene_apply",
        json!({"scene_id":id,"expected_revision":0,"batch":prepare}),
        true,
    );
    assert_eq!(prepared["revision"], 1);
    let refused = cli.tool("scene_preview_draft", draft(1), false);
    assert_eq!(refused["structuredContent"]["error"]["code"], "draft_scope");
    assert_eq!(refused["content"].as_array().unwrap().len(), 1);
    let current = inspect(&mut cli);
    assert_eq!(current["objects"][0]["geometry"]["kind"], "modified");
    let undo_preparation = pack([json!({"op":"unprepare_point_bend","id":"surface"})]);
    let valid = cli.data(
        "scene_validate",
        json!({"scene_id":id,"batch":undo_preparation}),
        true,
    );
    assert_eq!(valid["revision"], 1);
    assert_eq!(inspect(&mut cli), current);
    let restored = cli.data(
        "scene_apply",
        json!({"scene_id":id,"expected_revision":1,"batch":undo_preparation}),
        true,
    );
    assert_eq!(restored["revision"], 2);
    assert_eq!(inspect(&mut cli), original);
    let again = cli.tool("scene_preview_draft", draft(2), true);
    assert_eq!(again["structuredContent"]["revision"], 2);
    assert_eq!(prior["content"][1], again["content"][1]);
    assert_eq!(prior["content"][2], again["content"][2]);
    cli.finish();
}

#[test]
fn a_committed_painted_receipt_identifies_a_bound_rgb_png_slot_and_no_scalar_anchor() {
    use base64::{engine::general_purpose::STANDARD, Engine};
    let mut encoded = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut encoded, 2, 1);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut out = encoder.write_header().unwrap();
        out.write_image_data(&[201, 3, 109, 5, 71, 217]).unwrap();
        out.finish().unwrap();
    }
    let image = STANDARD.encode(encoded);
    let object = json!({"id":"painted","position":[0,0,1.],"material":mat([0.75,0.8,0.9]),
        "geometry":{"kind":"mesh","positions":[[-1.6,-1.2,0],[1.6,-1.2,0],[0,1.4,0]],
            "indices":[0,1,2],"uv":[[-1.25,2.25],[-1.25,2.25],[-1.25,2.25]]},
        "base_color_texture":{"image":1,"alpha_factor":0}});
    let mut scene = ordinary_scene(
        vec![object],
        json!({"direction":[0,0,1],"color":[1,1,1],"intensity":1}),
    );
    scene["images"] = json!([image, image]);
    let seed = Seed::new(&scene);
    let mut c = seed.client();
    let initial = std::fs::read(&seed.0).unwrap();
    let sid = c.data("scene_open", json!({}), true)["scene_id"].clone();
    let ordinary = view(&sid, None, 0);
    let png = c.tool("scene_preview", ordinary.clone(), true);
    let mut args = ordinary;
    args["painted_pick_receipt"] = json!(true);
    let frame = c.tool("scene_preview", args, true);
    assert_eq!(frame["content"][1], png["content"][1]);
    let call = lookup(&sid, 0, lease(&frame), PIXEL);
    let hit = &c.data("scene_locate_painted_texel", call.clone(), true)["hit"];
    assert_eq!(hit["object_id"], "painted");
    assert_eq!(hit["uv0"], json!([-1.25, 2.25]));
    assert_eq!(
        hit["base_color_texture"],
        json!({"image":1,"size":[2,1],"texel":[1,0],
        "rgba8":[5,71,217,255],"wrap":"repeat","filter":"nearest"})
    );
    assert!(hit.get("anchor").is_none());
    rejected(&mut c, call, "stale_preview");
    assert_eq!(std::fs::read(&seed.0).unwrap(), initial);
    c.finish();
}

#[test]
fn linear_sample_retains_exact_seam_taps_and_uses_the_committed_source_only() {
    use base64::{engine::general_purpose::STANDARD, Engine};
    let mut image = Vec::new();
    {
        let mut png = png::Encoder::new(&mut image, 3, 2);
        png.set_color(png::ColorType::Rgba);
        png.set_depth(png::BitDepth::Eight);
        let mut writer = png.write_header().unwrap();
        writer
            .write_image_data(&[
                248, 17, 36, 0, 12, 222, 51, 255, 3, 31, 245, 17, 235, 184, 9, 83, 19, 103, 166, 0,
                96, 57, 222, 211,
            ])
            .unwrap();
        writer.finish().unwrap();
    }
    let create = |id, xyz, sampler| {
        json!({"id":id,"position":xyz,"material":mat([0.75,0.8,0.9]),
        "geometry":{"kind":"mesh","positions":[[-1.6,-1.2,0],[1.6,-1.2,0],[0,1.4,0]],
            "indices":[0,1,2],"uv":[[-0.125,0.375],[-0.125,0.375],[-0.125,0.375]]},
        "base_color_texture":{"image":0,"alpha_factor":0,"filter":sampler}})
    };
    let mut scene = ordinary_scene(
        vec![
            create("linear-front", [0., 0., 1.], "linear"),
            create("nearest-sibling", [3.5, 0., 0.], "nearest"),
        ],
        json!({"direction":[0,0,1],"color":[1,1,1],"intensity":1}),
    );
    scene["images"] = json!([STANDARD.encode(image)]);
    let seed = Seed::new(&scene);
    let mut cli = seed.client();
    let id = cli.data("scene_open", json!({}), true)["scene_id"].clone();
    let args = view(&id, None, 0);
    let ordinary = cli.tool("scene_preview", args.clone(), true);
    assert_eq!(
        cli.data("scene_preview", view(&id, Some(true), 0), false)["error"]["code"],
        "pick_scope"
    );
    let mut with_sample = args;
    with_sample["painted_sample_receipt"] = json!(true);
    let frame = cli.tool("scene_preview", with_sample, true);
    assert_eq!(frame["content"][1], ordinary["content"][1]);
    let call = lookup(&id, 0, lease(&frame), PIXEL);
    let result = cli.data("scene_locate_painted_sample", call.clone(), true);
    let h = &result["hit"];
    assert_eq!(h["object_id"], "linear-front");
    assert_eq!(h["uv0"], json!([-0.125, 0.375]));
    let texture = &h["base_color_texture"];
    assert_eq!(texture["filter"], "linear");
    assert_eq!(texture["image"], 0);
    assert!(texture.get("texel").is_none());
    assert_eq!(
        texture["taps"],
        json!([
            {"texel":[2,0], "rgba8":[3,31,245,17], "weight":0.65625},
            {"texel":[0,0], "rgba8":[248,17,36,0], "weight":0.09375},
            {"texel":[2,1], "rgba8":[96,57,222,211], "weight":0.21875},
            {"texel":[0,1], "rgba8":[235,184,9,83], "weight":0.03125}
        ])
    );
    close(
        &texture["linear_rgb"],
        [0.1401482480, 0.0334464525, 0.7607485773],
    );
    assert_eq!(
        cli.data("scene_locate_painted_texel", call.clone(), false)["error"]["code"],
        "stale_preview"
    );

    // MCP owns the captured launch scene and does not reopen paths or sample
    // a replaced source file in a later query. Use only our test fixture.
    let replacement =
        json!({"version":1,"camera":scene["camera"],"light":scene["light"],"objects":[]});
    let replacement = serde_json::to_vec(&replacement).unwrap();
    std::fs::write(&seed.0, &replacement).unwrap();
    assert_eq!(cli.data("scene_locate_painted_sample", call, true), result);
    assert_eq!(std::fs::read(&seed.0).unwrap(), replacement);
    cli.finish();
}
