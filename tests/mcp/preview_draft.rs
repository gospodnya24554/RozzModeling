use super::{json, Client, Value};

fn studio() -> Client {
    Client::start_with(true, &["--scene", "examples/studio.scene.json"])
}

fn pack(commands: impl IntoIterator<Item = Value>) -> Value {
    json!({"version":1,"commands":commands.into_iter().collect::<Vec<_>>()})
}

fn request(id: &Value, revision: u64, batch: Value) -> Value {
    json!({"scene_id":id,"expected_revision":revision,"batch":batch,
        "width":192,"height":108,"yaw_degrees":[0,-18]})
}

fn change_material() -> Value {
    json!({"op":"modify_object","id":"satin-gold",
        "material":{"base_color":[0.015,0.84,0.52],"roughness":0.42,"metallic":0}})
}

#[test]
fn both_draft_views_match_explicit_control_without_updating_the_source() {
    let mut c = studio();
    let id = c.data("scene_open", json!({}), true)["scene_id"].clone();
    let control = c.data("scene_open", json!({}), true)["scene_id"].clone();
    let full = json!({"scene_id":id,"full":true});
    let before = c.data("scene_inspect", full.clone(), true);
    let batch = pack([change_material()]);
    let both = c.tool("scene_preview_draft", request(&id, 0, batch.clone()), true);
    assert_eq!(both["content"].as_array().unwrap().len(), 3);
    assert_eq!(both["structuredContent"]["revision"], 0);
    assert_eq!(both["structuredContent"]["changed"], true);
    assert_eq!(before, c.data("scene_inspect", full, true));
    let applied = c.data(
        "scene_apply",
        json!({
            "scene_id":control,"expected_revision":0,"batch":batch
        }),
        true,
    );
    assert_eq!(applied["geometry"], both["structuredContent"]["geometry"]);
    for (i, yaw) in [0, -18].into_iter().enumerate() {
        let args = |sid: &Value| json!({"scene_id":sid,"width":192,"height":108,"yaw_deg":yaw});
        let explicit = c.tool("scene_preview", args(&control), true);
        let unchanged = c.tool("scene_preview", args(&id), true);
        let view = &both["structuredContent"]["views"][i];
        assert_eq!(view["content_index"], i + 1);
        assert_eq!(view["yaw_deg"].as_f64(), Some(f64::from(yaw)));
        assert_eq!(view["camera"], explicit["structuredContent"]["camera"]);
        assert_eq!(both["content"][i + 1], explicit["content"][1]);
        assert_ne!(both["content"][i + 1], unchanged["content"][1]);
    }
    c.finish();
}

#[test]
fn refusals_publish_no_frames_and_no_partial_edit() {
    let mut c = studio();
    let id = c.data("scene_open", json!({}), true)["scene_id"].clone();
    let full = json!({"scene_id":id,"full":true});
    let before = c.data("scene_inspect", full.clone(), true);
    let good = pack([change_material()]);
    let second_bad = pack([
        change_material(),
        json!({"op":"modify_object","id":"unlisted-guid","position":[1,1,1]}),
    ]);
    let too_many = pack((0..9).map(|_| change_material()));
    let mut same_yaw = request(&id, 0, good.clone());
    same_yaw["yaw_degrees"] = json!([-180, 180]);
    for (args, code, path) in [
        (
            request(&id, 1, good),
            "revision_conflict",
            "expected_revision",
        ),
        (same_yaw, "invalid_arguments", "yaw_degrees"),
        (request(&id, 0, second_bad), "unknown_id", "commands[1].id"),
        (request(&id, 0, too_many), "invalid_count", "commands"),
    ] {
        let refused = c.tool("scene_preview_draft", args, false);
        assert_eq!(refused["structuredContent"]["error"]["code"], code);
        assert_eq!(refused["structuredContent"]["error"]["path"], path);
        assert_eq!(refused["content"].as_array().unwrap().len(), 1);
        assert_eq!(before, c.data("scene_inspect", full.clone(), true));
    }
    c.finish();
}

#[test]
fn cold_shadow_overdraw_fails_before_either_picture() {
    let mut c = studio();
    let id = c.data("scene_open", json!({}), true)["scene_id"].clone();
    let slabs = (0u8..16).map(|i| {
        json!({"op":"create_object","object":{
            "id":format!("overlap-{i}"),"position":[0,5.+f32::from(i)*0.2,0],
            "geometry":{"kind":"box","size":[30,0.1,30]},
            "material":{"base_color":[0.6,0.6,0.6],"roughness":0.5,"metallic":0}
        }})
    });
    let light =
        json!({"op":"set_light","light":{"direction":[0,1,0],"color":[1,1,1],"intensity":1}});
    // Each of the sixteen top+bottom pairs nearly fills the 1024²
    // shadow target. Counts and small image dimensions alone permit this.
    let batch = pack(slabs.chain([light]));
    let actual = c.data(
        "scene_apply",
        json!({"scene_id":id,"expected_revision":0,"batch":batch}),
        true,
    );
    assert_eq!(actual["revision"], 1);
    assert_eq!(actual["geometry"]["meshes"], 32);
    let full = json!({"scene_id":id,"full":true});
    let before = c.data("scene_inspect", full.clone(), true);
    let refused = c.tool(
        "scene_preview_draft",
        request(&id, 1, pack([change_material()])),
        false,
    );
    assert_eq!(
        refused["structuredContent"]["error"]["code"],
        "draft_work_budget"
    );
    assert_eq!(refused["structuredContent"]["error"]["path"], "shadow");
    assert_eq!(refused["content"].as_array().unwrap().len(), 1);
    assert_eq!(before, c.data("scene_inspect", full, true));
    c.finish();
}

#[test]
fn combined_camera_work_is_capped_across_two_views_not_per_image() {
    let mut c = studio();
    let id = c.data("scene_open", json!({}), true)["scene_id"].clone();
    let indices = [0, 1, 2, 0, 2, 3].repeat(96);
    let screen_filling = json!({"op":"create_object","object":{
        "id":"overlap-camera","position":[0,0,6],
        "geometry":{"kind":"mesh","positions":[[-4,0.3,0],[2,0.3,0],[2,3.8,0],[-4,3.8,0]],
            "indices":indices},
        "material":{"base_color":[0.6,0.6,0.6],"roughness":0.5,"metallic":0}
    }});
    let dark =
        json!({"op":"set_light","light":{"direction":[0,1,0],"color":[1,1,1],"intensity":0}});
    c.data(
        "scene_apply",
        json!({"scene_id":id,"expected_revision":0,
        "batch":pack([screen_filling,dark])}),
        true,
    );
    let mut payload = request(&id, 1, pack([change_material()]));
    payload["height"] = json!(128);
    // The repeated rectangles cover ~2.36M camera pixels per view,
    // <4 Mi separately but >4 Mi in the single atomic response.
    let refused = c.tool("scene_preview_draft", payload.clone(), false);
    assert_eq!(
        refused["structuredContent"]["error"]["code"],
        "draft_work_budget"
    );
    assert_eq!(refused["structuredContent"]["error"]["path"], "views");
    assert_eq!(refused["content"].as_array().unwrap().len(), 1);
    // From 180° the same patch is distant. Either original near-full
    // image fits the same real product budget when paired with that view.
    for near in [0, -18] {
        let mut control = payload.clone();
        control["yaw_degrees"] = json!([near, 180]);
        let one_near = c.tool("scene_preview_draft", control, true);
        assert_eq!(one_near["content"].as_array().unwrap().len(), 3);
    }
    payload["width"] = json!(96);
    payload["height"] = json!(64);
    let low = c.tool("scene_preview_draft", payload, true);
    assert_eq!(low["content"].as_array().unwrap().len(), 3);
    assert_eq!(low["structuredContent"]["revision"], 1);
    c.finish();
}

#[test]
fn custom_joint_cannot_leak_into_committed_or_prospective_draft_or_quality() {
    let joint = json!({
        "id":"nose_tip_demo","profile":"stock_nose_v1","parent":"head","axis":"x",
        "triangle_index":346,"barycentric":[1./3.,1./3.,1./3.],"radius_m":0.018,"angle_deg":10
    });
    let add = pack([json!({"op":"add_custom_joint","id":"adult_manikin","joint":joint})]);
    let replace = pack([
        json!({"op":"modify_object","id":"adult_manikin","geometry":{
            "kind":"human","height":1.76,"build":0.12,"shoulder_width":0.16,"age":38.0,
            "custom_joint":joint
        }}),
    ]);
    // Keep both transaction phases below the production 96-token budget
    // even with zero refills, so the checks never depend on elapsed time.
    let mut pre = Client::start_with(true, &["--preset", "human"]);
    let pre_id = pre.data("scene_open", json!({}), true)["scene_id"].clone();
    let pre_inspect = json!({"scene_id":pre_id,"full":true});
    let pre_stock = pre.data("scene_inspect", pre_inspect.clone(), true);
    let refused = pre.tool("scene_preview_draft", request(&pre_id, 0, replace), false);
    assert_eq!(refused["structuredContent"]["error"]["code"], "draft_scope");
    assert_eq!(
        refused["structuredContent"]["error"]["path"],
        "commands[0].objects[0].geometry.custom_joint"
    );
    assert_eq!(refused["content"].as_array().unwrap().len(), 1);
    let assess_proposed = pre.data(
        "scene_validate",
        json!({"scene_id":pre_id,"batch":add,"quality":true}),
        false,
    );
    assert_eq!(
        assess_proposed["error"]["code"],
        "custom_joint_pose_required"
    );
    assert_eq!(pre.data("scene_inspect", pre_inspect, true), pre_stock);
    pre.finish();
    let mut c = Client::start_with(true, &["--preset", "human"]);
    let id = c.data("scene_open", json!({}), true)["scene_id"].clone();
    let ordinary = pack([json!({"op":"modify_object","id":"adult_manikin","position":[0.1,0,0]})]);
    let draft = |revision, batch| {
        let mut args = request(&id, revision, batch);
        args["width"] = json!(96);
        args["height"] = json!(64);
        args
    };
    let inspect = json!({"scene_id":id,"full":true});
    let stock = c.data("scene_inspect", inspect.clone(), true);
    let refused = c.tool("scene_preview_draft", draft(0, add.clone()), false);
    assert_eq!(refused["structuredContent"]["error"]["code"], "draft_scope");
    assert_eq!(
        refused["structuredContent"]["error"]["path"],
        "commands[0].op"
    );
    assert_eq!(refused["content"].as_array().unwrap().len(), 1);
    assert_eq!(c.data("scene_inspect", inspect.clone(), true), stock);
    let applied = c.data(
        "scene_apply",
        json!({"scene_id":id,"expected_revision":0,"batch":add}),
        true,
    );
    assert_eq!(applied["revision"], 1);
    assert_eq!(applied["geometry_scope"], "bind_only");
    let posed = c.data("scene_inspect", inspect.clone(), true);
    let refused = c.tool("scene_preview_draft", draft(1, ordinary.clone()), false);
    assert_eq!(refused["structuredContent"]["error"]["code"], "draft_scope");
    assert_eq!(
        refused["structuredContent"]["error"]["path"],
        "objects[0].geometry.custom_joint"
    );
    assert_eq!(refused["content"].as_array().unwrap().len(), 1);
    let plain = c.tool(
        "scene_preview",
        json!({"scene_id":id,"width":96,"height":64}),
        false,
    );
    assert_eq!(
        plain["structuredContent"]["error"]["code"],
        "custom_joint_pose_required"
    );
    assert_eq!(plain["content"].as_array().unwrap().len(), 1);
    let assess = c.data(
        "scene_validate",
        json!({"scene_id":id,"quality":true}),
        false,
    );
    assert_eq!(assess["error"]["code"], "custom_joint_pose_required");
    let describe = c.data("scene_validate", json!({"scene_id":id}), true);
    assert_eq!(describe["geometry_scope"], "bind_only");
    assert_eq!(c.data("scene_inspect", inspect, true), posed);
    let clear =
        pack([json!({"op":"clear_custom_joint","id":"adult_manikin","joint_id":"nose_tip_demo"})]);
    assert_eq!(
        c.data(
            "scene_apply",
            json!({"scene_id":id,"expected_revision":1,"batch":clear}),
            true
        )["revision"],
        2
    );
    let old = c.tool("scene_preview_draft", draft(2, ordinary), true);
    assert_eq!(old["content"].as_array().unwrap().len(), 3);
    c.finish();
}

#[test]
fn a_painted_draft_must_match_the_visible_named_owner_and_never_commit_either_view() {
    use base64::{engine::general_purpose::STANDARD, Engine};
    struct TestScene(std::path::PathBuf);
    impl Drop for TestScene {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let mut encoded = Vec::new();
    {
        let mut png = png::Encoder::new(&mut encoded, 2, 1);
        png.set_color(png::ColorType::Rgba);
        png.set_depth(png::BitDepth::Eight);
        let mut writer = png.write_header().unwrap();
        writer
            .write_image_data(&[211, 38, 6, 0, 17, 214, 237, 191])
            .unwrap();
        writer.finish().unwrap();
    }
    let panel = |id, x, filter| {
        json!({"id":id,"position":[x,0,0],
        "geometry":{"kind":"mesh","positions":[[-0.7,-0.83,0],[0.7,-0.83,0],[0.7,0.83,0],[-0.7,0.83,0]],
            "normals":[[0,0,1],[0,0,1],[0,0,1],[0,0,1]],"uv":[[-0.25,1.], [1.25,1.], [1.25,0.],[-0.25,0.]],"indices":[0,1,2,0,2,3]},
        "material":{"base_color":[0.84,0.47,0.41],"roughness":0.625,"metallic":0.125},
        "base_color_texture":{"image":0,"alpha_factor":0,"filter":filter}})
    };
    let native = json!({"version":1,"images":[STANDARD.encode(encoded)],
        "camera":{"eye":[0,0,5],"target":[0,0,0],"fov_y_deg":48},
        "light":{"direction":[0,0,1],"color":[1,1,1],"intensity":1},
        "objects":[panel("visible",-0.93,"linear"),panel("other",0.93,"nearest")]});
    let wire = serde_json::to_vec(&native).unwrap();
    let dt = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let seed = TestScene(
        std::env::temp_dir().join(format!("rz-painted-draft-{}-{dt}.json", std::process::id())),
    );
    std::fs::write(&seed.0, &wire).unwrap();
    let mut c = Client::start_with(true, &["--scene", seed.0.to_str().unwrap()]);
    let id = c.data("scene_open", json!({}), true)["scene_id"].clone();
    let control = c.data("scene_open", json!({}), true)["scene_id"].clone();
    let full = json!({"scene_id":id,"full":true});
    let before = c.data("scene_inspect", full.clone(), true);
    let capture = |c: &mut Client| {
        let frame = c.data(
            "scene_preview",
            json!({"scene_id":id,"width":192,"height":108,
            "painted_sample_receipt":true}),
            true,
        );
        json!({"preview_receipt":frame["preview_receipt"],"pixel":[69,40]})
    };
    let edit = |owner| {
        pack([json!({"op":"modify_object","id":owner,
        "material":{"base_color":[0.08,0.72,0.91],"roughness":0.625,"metallic":0.125}})])
    };
    let args = |source, owner| {
        let mut a = request(&id, 0, edit(owner));
        a["painted_source"] = source;
        a
    };
    let sel = capture(&mut c);
    let refused = c.tool("scene_preview_draft", args(sel.clone(), "other"), false);
    assert_eq!(refused["structuredContent"]["error"]["code"], "draft_owner");
    assert_eq!(
        refused["structuredContent"]["error"]["path"],
        "commands[0].id"
    );
    assert_eq!(refused["content"].as_array().unwrap().len(), 1);
    let stale = c.data(
        "scene_locate_painted_sample",
        json!({"scene_id":id,"expected_revision":0,
        "preview_receipt":sel["preview_receipt"],"pixel":sel["pixel"]}),
        false,
    );
    assert_eq!(stale["error"]["code"], "stale_preview");
    let sel = capture(&mut c);
    let draft = c.tool("scene_preview_draft", args(sel, "visible"), true);
    assert_eq!(draft["structuredContent"]["painted_owner"], "visible");
    assert_eq!(draft["content"].as_array().unwrap().len(), 3);
    assert_eq!(c.data("scene_inspect", full, true), before);
    c.data(
        "scene_apply",
        json!({"scene_id":control,"expected_revision":0,"batch":edit("visible")}),
        true,
    );
    for (i, yaw) in [0, -18].iter().enumerate() {
        let actual = c.tool(
            "scene_preview",
            json!({"scene_id":control,"width":192,"height":108,"yaw_deg":yaw}),
            true,
        );
        assert_eq!(draft["content"][i + 1], actual["content"][1]);
    }
    assert_eq!(std::fs::read(&seed.0).unwrap(), wire);
    c.finish();
}
