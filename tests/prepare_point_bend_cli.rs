use serde_json::{json, Value};
use std::path::PathBuf;
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

struct Room(PathBuf);
impl Drop for Room {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn batch(commands: Vec<Value>) -> String {
    json!({"version":1,"commands":commands}).to_string()
}

fn run(room: &Room, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
        .current_dir(&room.0)
        .args(args)
        .output()
        .unwrap()
}

fn ok(out: Output) {
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn prepare_is_exact_then_real_local_bend_changes_only_the_copy() {
    let path = std::env::temp_dir().join(format!(
        "rozz-bend-prepare-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&path).unwrap();
    let room = Room(path);
    let mut scene: Value =
        serde_json::from_str(include_str!("../examples/human.scene.json")).unwrap();
    let source = json!({
        "kind":"mesh",
        "positions":[[-0.4,0.7,0.0],[0.4,0.7,0.0],[-0.4,1.4,0.0],[0.4,1.4,0.0]],
        "indices":[0,1,2,1,3,2],
        "normals":[[0.0,0.0,1.0],[0.0,0.0,1.0],[0.0,0.0,1.0],[0.0,0.0,1.0]],
        "uv":[[0.0,0.0],[1.0,0.0],[0.0,1.0],[1.0,1.0]]
    });
    let template = scene["objects"][0].clone();
    scene["objects"] = json!([{
        "id":"surface",
        "position":[0.125,0,0],
        "material":template["material"],
        "geometry":source
    }]);
    let input = scene.to_string();
    std::fs::write(room.0.join("original.json"), &input).unwrap();
    let prepare = json!({"op":"prepare_point_bend","id":"surface"});
    let bend = json!({"op":"set_point_bend","id":"surface","controller":{
        "id":"edge","space":"object_local_m","anchor_m":[-0.1,0.9,0.0],"axis":[0,1,0],
        "radius_m":0.65,"angle_deg":35,"falloff":"quartic_sphere"
    }});
    std::fs::write(room.0.join("prepare.json"), batch(vec![prepare.clone()])).unwrap();
    std::fs::write(room.0.join("both.json"), batch(vec![prepare.clone(), bend])).unwrap();
    ok(run(
        &room,
        &[
            "apply",
            "--scene",
            "original.json",
            "--commands",
            "prepare.json",
            "--out",
            "prepared.json",
        ],
    ));
    let prepared = std::fs::read(room.0.join("prepared.json")).unwrap();
    let parsed: Value = serde_json::from_slice(&prepared).unwrap();
    let wrap = &parsed["objects"][0]["geometry"];
    assert_eq!(wrap["kind"], "modified");
    assert_eq!(wrap["source"], scene["objects"][0]["geometry"]);
    assert_eq!(wrap["modifiers"][0]["kind"], "rotate");
    assert!(wrap["modifiers"][0]["degrees"]
        .as_array()
        .unwrap()
        .iter()
        .all(|n| n.as_f64() == Some(0.0)));
    ok(run(
        &room,
        &[
            "apply",
            "--scene",
            "original.json",
            "--commands",
            "both.json",
            "--out",
            "bent.json",
        ],
    ));
    for (name, image) in [
        ("original.json", "original.png"),
        ("prepared.json", "prepared.png"),
        ("bent.json", "bent.png"),
    ] {
        ok(run(
            &room,
            &[
                "render", "--scene", name, "--width", "128", "--height", "96", "--out", image,
            ],
        ));
    }
    let bytes = |name| std::fs::read(room.0.join(name)).unwrap();
    assert_eq!(bytes("original.png"), bytes("prepared.png"));
    assert_ne!(bytes("prepared.png"), bytes("bent.png"));
    assert_eq!(bytes("original.json"), input.as_bytes());

    let result = run(
        &room,
        &[
            "apply",
            "--scene",
            "prepared.json",
            "--commands",
            "prepare.json",
            "--out",
            "rejected.json",
        ],
    );
    assert!(!result.status.success());
    let error: Value = serde_json::from_slice(&result.stderr).unwrap();
    assert_eq!(error["error"]["code"], "point_bend_prepare_scope");
    assert!(!room.0.join("rejected.json").exists());
    assert_eq!(bytes("prepared.json"), prepared);

    // Rotating an authored -0 normal component through the current affine
    // path changes its bits. A rejected second command may not publish the
    // first object's edit or overwrite a prior output.
    let mut signed = scene.clone();
    let mut second = signed["objects"][0].clone();
    second["id"] = json!("signed");
    second["geometry"]["normals"][0][0] = json!(-0.0);
    signed["objects"].as_array_mut().unwrap().push(second);
    let signed_input = signed.to_string();
    std::fs::write(room.0.join("signed.json"), &signed_input).unwrap();
    let mixed = batch(vec![
        prepare,
        json!({"op":"prepare_point_bend","id":"signed"}),
    ]);
    std::fs::write(room.0.join("mixed.json"), mixed).unwrap();
    std::fs::write(room.0.join("kept.json"), b"keep existing").unwrap();
    let rejected = run(
        &room,
        &[
            "apply",
            "--scene",
            "signed.json",
            "--commands",
            "mixed.json",
            "--out",
            "kept.json",
        ],
    );
    assert!(!rejected.status.success());
    let error: Value = serde_json::from_slice(&rejected.stderr).unwrap();
    assert_eq!(error["error"]["code"], "point_bend_prepare_changed");
    assert_eq!(error["error"]["path"], "commands[1].geometry");
    assert_eq!(bytes("kept.json"), b"keep existing");
    assert_eq!(bytes("signed.json"), signed_input.as_bytes());

    // World translation rounds away a tiny x tangent. Both triangles
    // are valid and world positions agree, but generated normals differ.
    let mut shifted = scene;
    let place = &mut shifted["objects"][0];
    place["position"] = json!([4096, 0, 0]);
    place["geometry"] = json!({
        "kind":"mesh",
        "positions":[[0,0,0],[0.0001220703125,1,0],[0,0,1]],
        "indices":[0,1,2]
    });
    let precise_input = shifted.to_string();
    std::fs::write(room.0.join("precision.json"), &precise_input).unwrap();
    let result = run(
        &room,
        &[
            "apply",
            "--scene",
            "precision.json",
            "--commands",
            "prepare.json",
            "--out",
            "rejected.json",
        ],
    );
    assert!(!result.status.success());
    let error: Value = serde_json::from_slice(&result.stderr).unwrap();
    assert_eq!(error["error"]["code"], "point_bend_prepare_changed");
    assert!(!room.0.join("rejected.json").exists());
    assert_eq!(bytes("precision.json"), precise_input.as_bytes());

    let unprepare = json!({"op":"unprepare_point_bend","id":"surface"});
    std::fs::write(
        room.0.join("unprepare.json"),
        batch(vec![unprepare.clone()]),
    )
    .unwrap();
    let blocked = run(
        &room,
        &[
            "apply",
            "--scene",
            "bent.json",
            "--commands",
            "unprepare.json",
            "--out",
            "rejected.json",
        ],
    );
    assert!(!blocked.status.success());
    let error: Value = serde_json::from_slice(&blocked.stderr).unwrap();
    assert_eq!(error["error"]["code"], "point_bend_unprepare_scope");
    assert!(!room.0.join("rejected.json").exists());

    let mut neutral_controller: Value = serde_json::from_slice(&bytes("bent.json")).unwrap();
    neutral_controller["objects"][0]["geometry"]["modifiers"][1]["controller"]["angle_deg"] =
        json!(0);
    std::fs::write(
        room.0.join("zero-bend.json"),
        neutral_controller.to_string(),
    )
    .unwrap();
    let mut turned = parsed.clone();
    turned["objects"][0]["geometry"]["modifiers"][0]["degrees"][1] = json!(5);
    std::fs::write(room.0.join("turned.json"), turned.to_string()).unwrap();
    for input in ["zero-bend.json", "turned.json"] {
        let blocked = run(
            &room,
            &[
                "apply",
                "--scene",
                input,
                "--commands",
                "unprepare.json",
                "--out",
                "rejected.json",
            ],
        );
        assert!(!blocked.status.success());
        let error: Value = serde_json::from_slice(&blocked.stderr).unwrap();
        assert_eq!(error["error"]["code"], "point_bend_unprepare_scope");
        assert!(!room.0.join("rejected.json").exists());
    }
    // Reopen a previously saved bend, clear the explicitly named controller
    // and remove nothing but the remaining neutral preparation.
    let clear = json!({"op":"clear_point_bend","id":"surface","controller_id":"edge"});
    std::fs::write(
        room.0.join("restore.json"),
        batch(vec![clear, unprepare.clone()]),
    )
    .unwrap();
    ok(run(
        &room,
        &[
            "apply",
            "--scene",
            "bent.json",
            "--commands",
            "restore.json",
            "--out",
            "ordinary.json",
        ],
    ));
    let ordinary: Value = serde_json::from_slice(&bytes("ordinary.json")).unwrap();
    assert_eq!(
        ordinary["objects"][0]["geometry"],
        parsed["objects"][0]["geometry"]["source"]
    );
    ok(run(
        &room,
        &[
            "render",
            "--scene",
            "ordinary.json",
            "--width",
            "128",
            "--height",
            "96",
            "--out",
            "ordinary.png",
        ],
    ));
    assert_eq!(bytes("ordinary.png"), bytes("original.png"));

    // It may be exact at original placement and not after a later move.
    let prep_at_origin = json!({"op":"prepare_point_bend","id":"surface"});
    let moved = json!({"op":"modify_object","id":"surface","position":[4096,0,0]});
    let reset_position = json!({"op":"modify_object","id":"surface","position":[0,0,0]});
    let tilted = json!({"op":"modify_object","id":"surface","geometry":{
        "kind":"mesh",
        "positions":[[1,1,1],[1.0001220703125,2,2],[2,3,4]],
        "indices":[0,1,2]
    }});
    std::fs::write(
        room.0.join("move-then-restore.json"),
        batch(vec![
            reset_position,
            tilted,
            prep_at_origin,
            moved,
            unprepare,
        ]),
    )
    .unwrap();
    let rejected = run(
        &room,
        &[
            "apply",
            "--scene",
            "precision.json",
            "--commands",
            "move-then-restore.json",
            "--out",
            "kept.json",
        ],
    );
    assert!(!rejected.status.success());
    let error: Value = serde_json::from_slice(&rejected.stderr).unwrap();
    assert_eq!(error["error"]["code"], "point_bend_unprepare_changed");
    assert_eq!(error["error"]["path"], "commands[4].geometry");
    assert_eq!(bytes("kept.json"), b"keep existing");
}
