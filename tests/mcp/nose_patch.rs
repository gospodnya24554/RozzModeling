//! Native nearest-hit receipts drive explicit project edits, not a new picker.
use super::{json, Client, Value};

fn pick(c: &mut Client, scene: &Value, x: f64, y: f64) -> Value {
    c.data(
        "scene_pick_rig_surface",
        json!({"scene_id":scene,"actor":"adult_manikin",
            "origin_local_m":[x,y,0.2],"direction_local":[0,0,-1]}),
        true,
    )
}

fn batch(hit: &Value, profile: &str, radius: f64) -> Value {
    json!({"version":1,"commands":[{"op":"add_custom_joint","id":"adult_manikin","joint":{
        "id":"nose_patch_choice","profile":profile,"parent":"head","axis":"x",
        "triangle_index":hit["triangle_index"],"barycentric":hit["barycentric"],
        "radius_m":radius,"angle_deg":10
    }}]})
}

#[test]
fn nose_patch_accepts_two_native_rays_without_relaxing_nearest_hit_or_old_profile() {
    let mut c = Client::start_with(true, &["--preset", "human"]);
    let patch = "stock_nose_patch_v1";
    for (triangle, x, y, support) in [
        (347, -0.002591429123, 1.606847484907, 76),
        (9051, -0.001286831529, 1.610607345899, 67),
    ] {
        let scene = c.data("scene_open", json!({}), true)["scene_id"].clone();
        let selected = pick(&mut c, &scene, x, y);
        assert_eq!(selected["revision"], 0);
        assert_eq!(selected["surface"]["actor"], "adult_manikin");
        assert_eq!(selected["surface"]["state"], "unbent_morphed_bind");
        let hit = &selected["surface"]["hit"];
        assert_eq!(hit["triangle_index"], triangle);
        let outside = pick(&mut c, &scene, 0.05019663, 1.59123516);
        let outside = &outside["surface"]["hit"];
        assert_eq!(outside["triangle_index"], 23291);
        // The same nose projection from behind must hit the skull first,
        // not pass through it to one of the whitelisted faces.
        let rear = c.data(
            "scene_pick_rig_surface",
            json!({"scene_id":scene,"actor":"adult_manikin",
                "origin_local_m":[-0.002591429123,1.606847484907,-0.25],
                "direction_local":[0,0,1]}),
            true,
        );
        let rear = &rear["surface"]["hit"];
        assert_eq!(rear["triangle_index"], 1435);
        for (bad, field) in [
            (batch(hit, "stock_nose_v1", 0.018), "triangle_index"),
            (batch(outside, patch, 0.018), "triangle_index"),
            (batch(rear, patch, 0.018), "triangle_index"),
            (batch(hit, patch, 0.022), "radius_m"),
        ] {
            let error = c.data(
                "scene_apply",
                json!({"scene_id":scene,"expected_revision":0,"batch":bad}),
                false,
            );
            assert_eq!(error["error"]["code"], "invalid_custom_joint");
            assert_eq!(
                error["error"]["path"],
                format!("commands[0].objects[0].geometry.custom_joint.{field}")
            );
        }
        let apply = batch(hit, patch, 0.018);
        let receipt = c.data(
            "scene_apply",
            json!({"scene_id":scene,"expected_revision":selected["revision"],"batch":apply}),
            true,
        );
        assert_eq!(receipt["revision"], 1);
        let stale = c.data(
            "scene_apply",
            json!({"scene_id":scene,"expected_revision":selected["revision"],"batch":apply}),
            false,
        );
        assert_eq!(stale["error"]["code"], "revision_conflict");
        let info = c.data("scene_inspect_rig", json!({"scene_id":scene}), true);
        assert_eq!(info["rig"]["joint_count"], 164);
        let custom = &info["rig"]["custom_joint"];
        assert_eq!(custom["joint"]["triangle_index"], triangle);
        assert_eq!(custom["joint"]["profile"], patch);
        assert_eq!(custom["weighted_vertices"], support);
        assert_eq!(custom["anchor_m"], hit["anchor_m"]);
    }
    c.finish();
}
