//! Exercise the actual binary over a streaming MCP connection.
use serde_json::{json, Value};
use std::{
    io::{BufRead, BufReader, Write},
    process::{Child, ChildStdin, Command, Stdio},
    sync::mpsc::{self, Receiver},
    thread,
    time::Duration,
};

#[path = "mcp/custom_pose_preview.rs"]
mod custom_pose_preview;
#[path = "mcp/nose_patch.rs"]
mod nose_patch;
#[path = "mcp/preview_draft.rs"]
mod preview_draft;
#[path = "mcp/triangle_crossings.rs"]
mod triangle_crossings;
#[path = "mcp/visible_receipt.rs"]
mod visible_receipt;

const MODERN: &str = "2026-07-28";

struct Client {
    child: Child,
    stdin: Option<ChildStdin>,
    lines: Receiver<String>,
    id: usize,
    modern: bool,
}

impl Client {
    fn start(modern: bool) -> Self {
        Self::start_with(modern, &[])
    }

    fn start_with(modern: bool, args: &[&str]) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
            .arg("mcp")
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let stdin = child.stdin.take();
        let stdout = child.stdout.take().unwrap();
        let (tx, lines) = mpsc::sync_channel(8);
        thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                if tx.send(line.unwrap()).is_err() {
                    break;
                }
            }
        });
        Self {
            child,
            stdin,
            lines,
            id: 0,
            modern,
        }
    }

    fn write(&mut self, bytes: &[u8]) {
        self.stdin.as_mut().unwrap().write_all(bytes).unwrap();
    }

    fn notify(&mut self, method: &str, params: Value) {
        let message = json!({"jsonrpc":"2.0","method":method,"params":params});
        self.write(format!("{message}\r\n").as_bytes());
    }

    fn line(&self) -> Value {
        let text = self.lines.recv_timeout(Duration::from_secs(10)).unwrap();
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("Non-JSON stdout: {e}: {text}"))
    }

    fn request(&mut self, method: &str, mut params: Value) -> Value {
        if self.modern && params.get("_meta").is_none() {
            params["_meta"] = json!({
                "io.modelcontextprotocol/protocolVersion": MODERN,
                "io.modelcontextprotocol/clientCapabilities": {}
            });
        }
        self.id += 1;
        let message = json!({"jsonrpc":"2.0","id":self.id,"method":method,"params":params});
        self.write(format!("{message}\n").as_bytes());
        let response = self.line();
        assert_eq!(response["jsonrpc"], "2.0");
        assert_eq!(response["id"], self.id, "{response}");
        if self.modern && response.get("result").is_some() {
            assert_eq!(response["result"]["resultType"], "complete");
        }
        response
    }

    fn tool(&mut self, name: &str, arguments: Value, ok: bool) -> Value {
        let response = self.request("tools/call", json!({"name":name,"arguments":arguments}));
        let result = response["result"].clone();
        assert_eq!(result["isError"], !ok, "{response}");
        let data = &result["structuredContent"];
        assert!(data.is_object(), "{response}");
        if !ok {
            for key in ["code", "path", "message"] {
                assert!(data["error"][key].is_string(), "{response}");
            }
        }
        result
    }

    fn data(&mut self, name: &str, args: Value, ok: bool) -> Value {
        self.tool(name, args, ok)["structuredContent"].take()
    }

    fn finish(mut self) {
        drop(self.stdin.take());
        assert!(
            matches!(
                self.lines.recv_timeout(Duration::from_secs(10)),
                Err(mpsc::RecvTimeoutError::Disconnected)
            ),
            "extra stdout or server did not exit at EOF"
        );
        assert!(self.child.wait().unwrap().success());
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        drop(self.stdin.take());
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn move_island(y: f32) -> Value {
    json!({"version":1,"commands":[{"op":"modify_object","id":"island","position":[0,y,0]}]})
}

#[test]
fn modern_discovery_stateless_metadata_and_legacy_initialize() {
    let mut modern = Client::start(true);
    let discover = modern.request("server/discover", json!({}));
    assert_eq!(discover["result"]["supportedVersions"][0], MODERN);
    assert!(discover["result"]["capabilities"]["tools"].is_object());
    let bad = modern.request(
        "ping",
        json!({"_meta":{
            "io.modelcontextprotocol/protocolVersion":"2099-01-01",
            "io.modelcontextprotocol/clientCapabilities":{}
        }}),
    );
    assert_eq!(bad["error"]["code"], -32022);
    assert_eq!(bad["error"]["data"]["supported"][0], MODERN);
    let missing = modern.request(
        "ping",
        json!({"_meta":{
            "io.modelcontextprotocol/protocolVersion":MODERN
        }}),
    );
    assert_eq!(missing["error"]["code"], -32602);
    let tools = modern.request("tools/list", json!({}));
    let tools = tools["result"]["tools"].as_array().unwrap();
    assert!(tools
        .iter()
        .any(|t| t["name"] == "scene_apply" && t["inputSchema"]["$defs"]["geometry"].is_object()));
    assert!(tools.iter().any(|t| t["name"] == "scene_preview"
        && t["inputSchema"]["properties"]["width"]["maximum"] == 512));
    assert!(modern.request("ping", json!({}))["result"].is_object());
    modern.finish();

    let mut legacy = Client::start(false);
    let init = legacy.request(
        "initialize",
        json!({
            "protocolVersion":"2025-11-25","capabilities":{},
            "clientInfo":{"name":"integration-test","version":"1.0.0"}
        }),
    );
    assert_eq!(init["result"]["protocolVersion"], "2025-11-25");
    let mixed = legacy.request(
        "server/discover",
        json!({"_meta": {
            "io.modelcontextprotocol/protocolVersion":MODERN,
            "io.modelcontextprotocol/clientCapabilities":{}
        }}),
    );
    assert_eq!(mixed["error"]["code"], -32602);
    assert!(init["result"]["capabilities"]["tools"].is_object());
    legacy.notify("notifications/initialized", json!("malformed"));
    assert_eq!(
        legacy.request("tools/list", json!({}))["error"]["code"],
        -32602
    );
    legacy.notify("notifications/initialized", json!({}));
    assert!(legacy.request("tools/list", json!({}))["result"]["tools"].is_array());
    assert_eq!(
        legacy.request("tools/call", json!({"name":"unknown"}))["error"]["code"],
        -32602
    );
    assert_eq!(
        legacy.request("unknown", json!({}))["error"]["code"],
        -32601
    );
    legacy.finish();
}

#[test]
fn edit_transactions_validate_rollback_undo_and_redo() {
    let mut client = Client::start(true);
    let opened = client.data("scene_open", json!({}), true);
    let sid = &opened["scene_id"];
    assert_eq!(opened["revision"], 0);
    let initial = client.data("scene_inspect", json!({"scene_id":sid,"full":true}), true);
    let prospective = client.data(
        "scene_validate",
        json!({"scene_id":sid,"batch":move_island(0.5)}),
        true,
    );
    assert_eq!(prospective["valid"], true);
    assert!(prospective["geometry"]["triangles"].as_u64().unwrap() > 0);
    assert!(prospective["geometry"]["bounds"]["min"].is_array());
    let invalid = client.data(
        "scene_apply",
        json!({"scene_id":sid,"expected_revision":0,"batch":{
            "version":1,"commands":[{"op":"modify_object","id":"island","position":[0,1,0]},
                {"op":"delete_object","id":"missing"}]
        }}),
        false,
    );
    assert_eq!(invalid["error"]["path"], "commands[1].id");
    assert_eq!(
        client.data("scene_inspect", json!({"scene_id":sid,"full":true}), true),
        initial
    );

    let applied = client.data(
        "scene_apply",
        json!({"scene_id":sid,"expected_revision":0,"batch":move_island(0.5)}),
        true,
    );
    assert_eq!(applied["revision"], 1);
    let changed = client.data("scene_inspect", json!({"scene_id":sid}), true);
    assert_eq!(changed["scene"]["objects"][0]["position"][1], 0.5);
    let stale = client.data(
        "scene_undo",
        json!({"scene_id":sid,"expected_revision":0}),
        false,
    );
    assert_eq!(stale["error"]["code"], "revision_conflict");
    assert_eq!(
        client.data(
            "scene_undo",
            json!({"scene_id":sid,"expected_revision":1}),
            true
        )["revision"],
        2
    );
    assert_eq!(
        client.data("scene_inspect", json!({"scene_id":sid}), true)["scene"],
        initial["scene"]
    );
    assert_eq!(
        client.data(
            "scene_redo",
            json!({"scene_id":sid,"expected_revision":2}),
            true
        )["revision"],
        3
    );
    let redone = client.data("scene_inspect", json!({"scene_id":sid}), true);
    assert_eq!(redone["scene"], changed["scene"]);
    client.data(
        "scene_undo",
        json!({"scene_id":sid,"expected_revision":3}),
        true,
    );
    client.data(
        "scene_apply",
        json!({"scene_id":sid,"expected_revision":4,"batch":move_island(1.0)}),
        true,
    );
    assert_eq!(
        client.data(
            "scene_redo",
            json!({"scene_id":sid,"expected_revision":5}),
            false
        )["error"]["code"],
        "no_redo"
    );
    client.finish();
}

#[test]
fn bounded_frames_image_and_application_handles() {
    let mut c = Client::start(true);
    c.write(&vec![b'x'; 512 * 1024]);
    c.write(b"\n");
    let oversized = c.line();
    assert_eq!(oversized["error"]["code"], -32600);
    c.write(b"{nope}\n");
    assert_eq!(c.line()["error"]["code"], -32700);
    c.notify("tools/call", json!({"name":"scene_open","arguments":{}}));
    let mut ids = Vec::new();
    for _ in 0..4 {
        let id = c.data("scene_open", json!({}), true)["scene_id"].take();
        assert!(!ids.contains(&id));
        ids.push(id);
    }
    assert_eq!(
        c.data("scene_open", json!({}), false)["error"]["code"],
        "scene_limit"
    );
    let sid = &ids[0];
    let preview = c.tool(
        "scene_preview",
        json!({"scene_id":sid,"width":96,"height":64}),
        true,
    );
    let blocks = preview["content"].as_array().unwrap();
    let image = blocks
        .iter()
        .find(|block| block["type"] == "image")
        .unwrap();
    assert_eq!(image["mimeType"], "image/png");
    let data = image["data"].as_str().unwrap();
    assert!(data.starts_with("iVBORw0KGgo"));
    assert!(data.len() < 1_100_000);
    assert_eq!(preview["structuredContent"]["width"], 96);
    for args in [
        json!({"scene_id":sid,"width":999999}),
        json!({"scene_id":sid,"path":"private.txt"}),
    ] {
        assert_eq!(
            c.data("scene_preview", args, false)["error"]["code"],
            "invalid_arguments"
        );
    }
    c.data("scene_close", json!({"scene_id":sid}), true);
    assert_eq!(
        c.data("scene_inspect", json!({"scene_id":sid}), false)["error"]["code"],
        "unknown_scene"
    );
    assert_ne!(c.data("scene_open", json!({}), true)["scene_id"], *sid);
    c.finish();
}

#[test]
fn oldest_undo_steps_are_evicted() {
    let mut c = Client::start(true);
    let opened = c.data("scene_open", json!({}), true);
    for n in 0..14 {
        let res = c.data("scene_apply",json!({
            "scene_id":opened["scene_id"],"expected_revision":n,"batch":move_island(n as f32 + 1.)
        }),true);
        assert_eq!(res["undo_depth"], (n + 1).min(12));
    }
    c.finish();
}

#[test]
fn startup_file_is_a_read_only_seed() {
    let root = std::env::temp_dir().join(format!(
        "rozz-mcp-seed-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&root).unwrap();
    let path = root.join("scene seed.json");
    let initialized = Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
        .args(["demo", "--out", path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(initialized.status.success(), "{initialized:?}");
    let mut original = serde_json::from_slice::<Value>(&std::fs::read(&path).unwrap()).unwrap();
    original["objects"][0]["position"][1] = json!(0.375);
    let seed = serde_json::to_vec(&original).unwrap();
    std::fs::write(&path, &seed).unwrap();
    let mut m = Client::start_with(true, &["--scene", path.to_str().unwrap()]);
    let first = m.data("scene_open", json!({}), true);
    let sid = &first["scene_id"];
    assert_eq!(
        m.data("scene_inspect", json!({"scene_id":sid,"full":true}), true)["scene"],
        original
    );
    m.data(
        "scene_apply",
        json!({"scene_id":sid,"expected_revision":0,"batch":move_island(1.25)}),
        true,
    );
    assert_eq!(
        m.data("scene_inspect", json!({"scene_id":sid}), true)["scene"]["objects"][0]["position"]
            [1],
        1.25
    );
    let second = m.data("scene_open", json!({}), true);
    assert_eq!(
        m.data(
            "scene_inspect",
            json!({"scene_id":second["scene_id"],"full":true}),
            true
        )["scene"],
        original
    );
    m.finish();
    assert_eq!(std::fs::read(&path).unwrap(), seed);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn validate_can_return_quality_without_changing_the_project() {
    let mut client = Client::start(true);
    let open = client.data("scene_open", json!({}), true);
    let id = open["scene_id"].as_str().unwrap();
    let result = client.data(
        "scene_validate",
        json!({"scene_id":id,"quality":true,"batch":move_island(0.25)}),
        true,
    );
    assert_eq!(result["proposed"], true);
    assert_eq!(result["revision"], open["revision"]);
    assert!(result["assessment"].is_object());
    let cheap = client.data("scene_validate", json!({"scene_id":id}), true);
    assert_eq!(cheap["revision"], open["revision"]);
    assert!(cheap.get("assessment").is_none());
    client.finish();
}

#[test]
fn preview_orbits_without_editing_the_camera() {
    let mut c = Client::start(true);
    let open = c.data("scene_open", json!({}), true);
    let id = &open["scene_id"];
    let a = c.tool(
        "scene_preview",
        json!({"scene_id":id,"width":96,"height":64}),
        true,
    );
    let b = c.tool(
        "scene_preview",
        json!({"scene_id":id,"width":96,"height":64,"yaw_deg":90}),
        true,
    );
    let before = &a["structuredContent"];
    let after = &b["structuredContent"];
    assert!(before["camera"]["eye"].is_array());
    assert_eq!(before["camera"]["target"], after["camera"]["target"]);
    assert_ne!(before["camera"]["eye"], after["camera"]["eye"]);
    assert_eq!(before["revision"], after["revision"]);
    assert_ne!(
        a["content"]
            .as_array()
            .unwrap()
            .iter()
            .find(|x| x["type"] == "image")
            .unwrap()["data"],
        b["content"]
            .as_array()
            .unwrap()
            .iter()
            .find(|x| x["type"] == "image")
            .unwrap()["data"]
    );
    assert_eq!(
        c.data("scene_preview", json!({"scene_id":id,"yaw_deg":181}), false)["error"]["path"],
        "yaw_deg"
    );
    c.finish();
}

#[test]
fn actual_point_bend_commands_are_discoverable_and_undoable() {
    let mut cli = Client::start_with(true, &["--scene", "examples/human.scene.json"]);
    let tools = cli.request("tools/list", json!({}));
    let apply = tools["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "scene_apply")
        .unwrap();
    let schema = &apply["inputSchema"];
    assert_eq!(
        schema["$defs"]["point_bend"]["properties"]["space"]["const"],
        "object_local_m"
    );
    let advertised = schema["properties"]["batch"]["properties"]["commands"]["items"]["oneOf"]
        .as_array()
        .unwrap();
    for op in ["set_point_bend", "clear_point_bend"] {
        assert!(advertised
            .iter()
            .any(|item| item["properties"]["op"]["const"] == op));
    }
    let opened = cli.data("scene_open", json!({}), true);
    let sid = &opened["scene_id"];
    let inspect = |cli: &mut Client| {
        cli.data("scene_inspect", json!({"scene_id":sid,"full":true}), true)["scene"].clone()
    };
    let old = inspect(&mut cli);
    let batch: Value =
        serde_json::from_str(include_str!("../examples/human-nose.commands.json")).unwrap();
    let valid = cli.data(
        "scene_validate",
        json!({"scene_id":sid,"batch":batch}),
        true,
    );
    assert_eq!(valid["revision"], 0);
    assert_eq!(old, inspect(&mut cli));
    let changed = cli.data(
        "scene_apply",
        json!({"scene_id":sid,"expected_revision":0,"batch":batch}),
        true,
    );
    assert_eq!(changed["revision"], 1);
    let updated = inspect(&mut cli);
    assert_eq!(
        updated["objects"][0]["geometry"]["point_bend"]["id"],
        "nose"
    );
    cli.data(
        "scene_undo",
        json!({"scene_id":sid,"expected_revision":1}),
        true,
    );
    assert_eq!(old, inspect(&mut cli));
    cli.data(
        "scene_redo",
        json!({"scene_id":sid,"expected_revision":2}),
        true,
    );
    assert_eq!(updated, inspect(&mut cli));
    cli.finish();
}

#[test]
fn rig_inspection_tool_is_discovered_and_never_changes_revision_or_history() {
    let mut cli = Client::start_with(true, &["--preset", "human"]);
    let listing = cli.request("tools/list", json!({}));
    let tool = listing["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "scene_inspect_rig")
        .unwrap();
    assert_eq!(tool["annotations"]["readOnlyHint"], true);
    assert_eq!(tool["inputSchema"]["required"], json!(["scene_id"]));
    assert_eq!(tool["inputSchema"]["properties"]["actor"]["type"], "string");
    let opened = cli.data("scene_open", json!({}), true);
    let sid = &opened["scene_id"];
    let params = json!({"scene_id":sid,"actor":"adult_manikin"});
    let a = cli.data("scene_inspect_rig", params.clone(), true);
    assert_eq!(a["revision"], 0);
    assert_eq!(a["rig"]["joint_count"], 163);
    assert!(a["rig"]["point_bend"]["controller"].is_null());
    let from_cli = Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
        .args([
            "inspect-rig",
            "--preset",
            "human",
            "--actor",
            "adult_manikin",
        ])
        .output()
        .unwrap();
    assert!(from_cli.status.success() && from_cli.stderr.is_empty());
    let from_cli: Value = serde_json::from_slice(&from_cli.stdout).unwrap();
    assert_eq!(a["rig"], from_cli["rig"]);
    let samples = &a["rig"]["point_bend"]["surface_placement"];
    assert_eq!(samples["samples"][0]["id"], "nose_demo");
    assert_eq!(samples["samples"][1]["id"], "cheek_demo");
    let batch: Value =
        serde_json::from_str(include_str!("../examples/human-nose.commands.json")).unwrap();
    cli.data(
        "scene_apply",
        json!({"scene_id":sid,"expected_revision":0,"batch":batch}),
        true,
    );
    let b = cli.data("scene_inspect_rig", params.clone(), true);
    assert_eq!(b["revision"], 1);
    assert_eq!(b["rig"]["joints"], a["rig"]["joints"]);
    assert_eq!(b["rig"]["point_bend"]["controller"]["id"], "nose");
    assert_eq!(&b["rig"]["point_bend"]["surface_placement"], samples);
    for bad in [json!(null), json!(42), json!(""), json!("x".repeat(65))] {
        assert_eq!(
            cli.data(
                "scene_inspect_rig",
                json!({"scene_id":sid,"actor":bad}),
                false
            )["error"]["path"],
            "actor"
        );
    }
    assert_eq!(cli.data("scene_inspect_rig", params.clone(), true), b);
    cli.data(
        "scene_undo",
        json!({"scene_id":sid,"expected_revision":1}),
        true,
    );
    let undone = cli.data("scene_inspect_rig", params, true);
    assert_eq!(undone["revision"], 2);
    assert_eq!(undone["rig"], a["rig"]);
    cli.finish();
}

#[test]
fn empty_launch_scene_supports_preview_edit_and_recovery_over_stdio() {
    let mut client = Client::start_with(true, &["--preset", "empty"]);
    let opened = client.data("scene_open", json!({}), true);
    let sid = opened["scene_id"].as_str().unwrap();
    let zero = || json!({"scene_id":sid,"quality":true});
    let empty = client.data("scene_validate", zero(), true);
    assert_eq!(empty["geometry"]["triangles"], 0);
    assert_eq!(empty["assessment"]["mesh_count"], 0);
    assert!(empty["assessment"]["rating"]["percent"].is_null());
    let preview = client.tool(
        "scene_preview",
        json!({"scene_id":sid,"width":64,"height":48}),
        true,
    );
    assert!(preview["content"]
        .as_array()
        .unwrap()
        .iter()
        .any(|item| item["type"] == "image" && item["mimeType"] == "image/png"));

    let changed = client.data(
        "scene_apply",
        json!({
            "scene_id":sid,"expected_revision":0,"batch":{"version":1,"commands":[{
                "op":"create_object","object":{
                    "id":"first","position":[0,0,0],"geometry":{"kind":"box","size":[1,1,1]},
                    "material":{"base_color":[0.5,0.5,0.5],"roughness":0.5,"metallic":0}
                }
            }]}
        }),
        true,
    );
    assert_eq!(changed["revision"], 1);
    assert_eq!(
        client.data("scene_validate", zero(), true)["geometry"]["triangles"],
        12
    );
    let rejected = client.data(
        "scene_apply",
        json!({"scene_id":sid,"expected_revision":1,
               "batch":{"version":1,"commands":[{"op":"delete_object","id":"first"}]}}),
        false,
    );
    assert_eq!(rejected["error"]["code"], "invalid_count");
    client.data(
        "scene_undo",
        json!({"scene_id":sid,"expected_revision":1}),
        true,
    );
    assert_eq!(
        client.data("scene_validate", zero(), true)["geometry"]["triangles"],
        0
    );
    client.data(
        "scene_redo",
        json!({"scene_id":sid,"expected_revision":2}),
        true,
    );
    assert_eq!(
        client.data("scene_validate", zero(), true)["geometry"]["triangles"],
        12
    );
    client.finish();
}

#[test]
fn surface_ray_reports_revision_and_only_explicit_apply_edits_the_chosen_human() {
    let mut cli = Client::start_with(true, &["--preset", "human"]);
    let listing = cli.request("tools/list", json!({}));
    let tool = listing["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "scene_pick_rig_surface")
        .unwrap();
    assert_eq!(tool["annotations"]["readOnlyHint"], true);
    let schema = &tool["inputSchema"];
    assert_eq!(schema["additionalProperties"], false);
    for field in ["origin_local_m", "direction_local"] {
        assert_eq!(schema["properties"][field]["maxItems"], 3);
        assert!(schema["required"]
            .as_array()
            .unwrap()
            .contains(&json!(field)));
    }
    let open = cli.data("scene_open", json!({}), true);
    let id = &open["scene_id"];
    let inspect =
        |c: &mut Client| c.data("scene_inspect", json!({"scene_id":id,"full":true}), true);
    let original = inspect(&mut cli);
    let params = json!({"scene_id":id, "actor":"adult_manikin",
                         "origin_local_m":[0.083,1.02,0.5],"direction_local":[0,0,-1]});
    let query = |c: &mut Client, p: Value, ok| c.data("scene_pick_rig_surface", p, ok);
    let stock = query(&mut cli, params.clone(), true);
    assert_eq!(stock["scene_id"], *id);
    assert_eq!(stock["revision"], 0);
    assert_eq!(stock["undo_depth"], 0);
    assert_eq!(stock["surface"]["hit"]["triangle_index"], 21472);
    assert_eq!(inspect(&mut cli), original);
    let from_cli = Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
        .args([
            "pick-rig-surface",
            "--origin",
            "0.083,1.02,0.5",
            "--direction",
            "0,0,-1",
            "--actor",
            "adult_manikin",
        ])
        .output()
        .unwrap();
    assert!(from_cli.status.success());
    assert_eq!(
        serde_json::from_slice::<Value>(&from_cli.stdout).unwrap()["surface"],
        stock["surface"]
    );

    for (field, bad) in [
        ("origin_local_m", json!([0, 0, 0, 0])),
        ("origin_local_m", json!(["0", 1, 0])),
        ("origin_local_m", json!([9, 1, 0])),
        ("origin_local_m", json!(null)),
        ("direction_local", json!([0, 0, 0])),
        ("direction_local", json!([1, 1, 0])),
    ] {
        let mut arg = params.clone();
        arg[field] = bad;
        let e = query(&mut cli, arg, false);
        assert_eq!(e["error"]["code"], "invalid_surface_ray", "{e}");
        assert_eq!(e["error"]["path"], field);
    }
    let mut miss = params.clone();
    miss["direction_local"] = json!([0, 0, 1]);
    let empty = query(&mut cli, miss, true);
    assert_eq!(empty["revision"], 0);
    assert!(empty["surface"]["hit"].is_null());
    assert_eq!(inspect(&mut cli), original);

    let apply = |cli: &mut Client, rev: &Value, batch: Value, ok| {
        cli.data(
            "scene_apply",
            json!({"scene_id":id,"expected_revision":rev,"batch":batch}),
            ok,
        )
    };
    let prep = json!({"version":1,"commands":[
      {"op":"duplicate_object","id":"adult_manikin","new_id":"alternate","position":[2.1,0.12,-0.4]},
      {"op":"modify_object","id":"alternate","geometry":{
        "kind":"human","height":2.05,"build":0.8,"shoulder_width":-0.55,"age":64.
      }}
    ]});
    assert_eq!(apply(&mut cli, &json!(0), prep, true)["revision"], 1);
    let pre_edit = inspect(&mut cli);
    let mut unspecified = params.clone();
    unspecified.as_object_mut().unwrap().remove("actor");
    assert_eq!(
        query(&mut cli, unspecified, false)["error"]["code"],
        "ambiguous_actor"
    );
    let mut wrong = params.clone();
    wrong["actor"] = json!("studio_ground");
    assert_eq!(query(&mut cli, wrong, false)["error"]["code"], "not_human");
    let mut chosen = params;
    chosen["actor"] = json!("alternate");
    let placed = query(&mut cli, chosen.clone(), true);
    assert_eq!(placed["revision"], 1);
    assert_eq!(placed["surface"]["hit"]["triangle_index"], 21393);
    assert_eq!(inspect(&mut cli), pre_edit);
    let mut bend = json!({"version":1,"commands":[{
        "op":"set_point_bend", "id":placed["surface"]["actor"],
        "controller":{"id":"torso","space":"object_local_m",
            "anchor_m":placed["surface"]["hit"]["anchor_m"], "axis":[0.0,1.0,0.0],
            "radius_m":0.04,"angle_deg":25.0,"falloff":"quartic_sphere"}
    }]});
    assert_eq!(
        apply(&mut cli, &stock["revision"], bend.clone(), false)["error"]["code"],
        "revision_conflict"
    );
    let mut bad_owner = bend.clone();
    bad_owner["commands"][0]["id"] = json!("studio_ground");
    assert_eq!(
        apply(&mut cli, &placed["revision"], bad_owner, false)["error"]["code"],
        "not_human"
    );
    assert_eq!(inspect(&mut cli), pre_edit);

    let used = apply(&mut cli, &placed["revision"], bend.clone(), true);
    assert_eq!(used["revision"], 2);
    let post = inspect(&mut cli);
    let mut expected = pre_edit["scene"].clone();
    let actual_controller = &post["scene"]["objects"][2]["geometry"]["point_bend"];
    // Short scene-wire decimals can differ from the query's widened f32;
    // both parse to exactly the same stored f32 anchor.
    let mut controller = bend["commands"][0]["controller"].take();
    for (actual, picked) in actual_controller["anchor_m"]
        .as_array()
        .unwrap()
        .iter()
        .zip(controller["anchor_m"].as_array().unwrap())
    {
        assert_eq!(
            actual.as_f64().unwrap() as f32,
            picked.as_f64().unwrap() as f32
        );
    }
    controller["anchor_m"] = actual_controller["anchor_m"].clone();
    assert_eq!(actual_controller, &controller);
    expected["objects"][2]["geometry"]["point_bend"] = controller;
    assert_eq!(post["scene"], expected);
    let now = query(&mut cli, chosen, true);
    assert_eq!(now["revision"], 2);
    assert_eq!(now["surface"], placed["surface"]);
    cli.finish();
}

#[test]
fn static_local_bend_mcp_clear_and_undo_keep_prefix_source_and_preview() {
    struct Scratch(std::path::PathBuf);
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let time = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = Scratch(
        std::env::temp_dir().join(format!("rz-static-bend-{time}-{}.json", std::process::id())),
    );
    let mut raw: Value =
        serde_json::from_str(include_str!("../examples/human.scene.json")).unwrap();
    raw["objects"][0]["position"] = json!([0.17, 0.94, -0.32]);
    raw["objects"][0]["geometry"] = json!({"kind":"modified","source":{
        "kind":"mesh","positions":[[0,0,0],[0.26,0,0],[0,0.37,0],[0.26,0.37,0]],
        "normals":[[0,0,1],[0,0,1],[0,0,1],[0,0,1]],"uv":[[0,0],[1,0],[0,1],[1,1]],
        "indices":[0,1,2,1,3,2]},
        "modifiers":[{"kind":"rotate","degrees":[18,19,9]}]});
    let saved = serde_json::to_vec(&raw).unwrap();
    std::fs::write(&path.0, &saved).unwrap();
    let mut cli = Client::start_with(true, &["--scene", path.0.to_str().unwrap()]);
    let discovered = cli.request("tools/list", json!({}));
    let defs = &discovered["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["name"] == "scene_apply")
        .unwrap()["inputSchema"]["$defs"];
    assert!(defs["modifier"]["oneOf"]
        .as_array()
        .unwrap()
        .iter()
        .any(|v| v["properties"]["kind"]["const"] == "local_bend"
            && v["properties"]["controller"]["$ref"] == "#/$defs/point_bend"));
    let session = cli.data("scene_open", json!({}), true);
    let id = &session["scene_id"];
    let inspect = |c: &mut Client| {
        c.data("scene_inspect", json!({"scene_id":id,"full":true}), true)["scene"].clone()
    };
    let image = |c: &mut Client| {
        c.tool(
            "scene_preview",
            json!({"scene_id":id,"width":112,"height":96}),
            true,
        )["content"][1]["data"]
            .clone()
    };
    let stock = inspect(&mut cli);
    let stock_png = image(&mut cli);
    let act = |c: &mut Client, rev, command, ok| {
        c.data(
            "scene_apply",
            json!({"scene_id":id,"expected_revision":rev,
        "batch":{"version":1,"commands":[command]}}),
            ok,
        )
    };
    let set = json!({"op":"set_point_bend","id":"adult_manikin","controller":{
        "id":"bend","space":"object_local_m","anchor_m":[0,0.12,0],"axis":[0,1,0],
        "radius_m":0.32,"angle_deg":-35,"falloff":"quartic_sphere"}});
    assert_eq!(act(&mut cli, 0, set, true)["revision"], 1);
    let after = inspect(&mut cli);
    let after_png = image(&mut cli);
    assert!(after_png.is_string());
    assert_ne!(after_png, stock_png);
    let mut expected = stock.clone();
    let terminal = after["objects"][0]["geometry"]["modifiers"][1].clone();
    assert_eq!(terminal["kind"], "local_bend");
    expected["objects"][0]["geometry"]["modifiers"]
        .as_array_mut()
        .unwrap()
        .push(terminal);
    assert_eq!(after, expected);
    let clear = json!({"op":"clear_point_bend","id":"adult_manikin","controller_id":"bend"});
    assert_eq!(
        act(&mut cli, 0, clear.clone(), false)["error"]["code"],
        "revision_conflict"
    );
    assert_eq!(act(&mut cli, 1, clear, true)["revision"], 2);
    assert_eq!(inspect(&mut cli), stock);
    assert_eq!(image(&mut cli), stock_png);
    assert_eq!(
        cli.data(
            "scene_undo",
            json!({"scene_id":id,"expected_revision":2}),
            true
        )["revision"],
        3
    );
    assert_eq!(inspect(&mut cli), after);
    assert_eq!(image(&mut cli), after_png);
    assert_eq!(std::fs::read(&path.0).unwrap(), saved);
    cli.finish();
}

#[test]
fn ai_presets_and_script_apply_tools_work_atomically() {
    let mut cli = Client::start_with(true, &["--preset", "empty"]);
    let tools = cli.request("tools/list", json!({}));
    let list = tools["result"]["tools"].as_array().unwrap();
    assert!(list
        .iter()
        .any(|t| t["name"] == "scene_list_presets" && t["annotations"]["readOnlyHint"] == true));
    assert!(list.iter().any(|t| t["name"] == "scene_apply_script"
        && t["inputSchema"]["required"] == json!(["scene_id", "expected_revision", "script"])));

    let catalog = cli.data("scene_list_presets", json!({}), true);
    assert!(catalog["materials"]
        .as_array()
        .unwrap()
        .contains(&json!("gold")));
    assert!(catalog["light_moods"]
        .as_array()
        .unwrap()
        .contains(&json!("golden_hour")));
    assert!(catalog["human"]["eye_colors"]
        .as_array()
        .unwrap()
        .contains(&json!("blue")));

    let opened = cli.data("scene_open", json!({}), true);
    let sid = &opened["scene_id"];
    let bad = cli.data(
        "scene_apply_script",
        json!({"scene_id": sid, "expected_revision": 0, "script": r#"sphere "Bad" { radius: 0.5 material: kryptonite }"#}),
        false,
    );
    assert_eq!(bad["error"]["code"], "invalid_script");

    let applied = cli.data(
        "scene_apply_script",
        json!({
            "scene_id": sid,
            "expected_revision": 0,
            "script": include_str!("../examples/ai-studio.rozz")
        }),
        true,
    );
    assert_eq!(applied["revision"], 1);
    assert_eq!(applied["changed"], true);
    assert_eq!(applied["geometry"]["meshes"], 7);
    let scene = cli.data("scene_inspect", json!({"scene_id": sid}), true)["scene"].clone();
    assert_eq!(scene["objects"].as_array().unwrap().len(), 7);
    cli.finish();
}

#[test]
fn multi_angle_preview_returns_four_views_without_mutating_scene() {
    let mut cli = Client::start_with(true, &["--preset", "studio"]);
    let tools = cli.request("tools/list", json!({}));
    assert!(tools["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .any(|t| t["name"] == "scene_preview_angles" && t["annotations"]["readOnlyHint"] == true));
    let opened = cli.data("scene_open", json!({}), true);
    let sid = &opened["scene_id"];
    let resp = cli.request(
        "tools/call",
        json!({
            "name": "scene_preview_angles",
            "arguments": { "scene_id": sid, "width": 160, "height": 90 }
        }),
    );
    let result = &resp["result"];
    assert_eq!(result["isError"], false, "{resp}");
    let content = result["content"].as_array().unwrap();
    let img_count = content.iter().filter(|b| b["type"] == "image").count();
    assert_eq!(img_count, 4);
    assert_eq!(result["structuredContent"]["revision"], 0);
    assert_eq!(
        result["structuredContent"]["views"]
            .as_array()
            .unwrap()
            .len(),
        4
    );
    assert!(result["structuredContent"]["geometry_health"]["clean"].is_boolean());
    assert!(result["structuredContent"]["views"][0]["diagnostics"]["mean_luma"].is_number());
    assert!(result["structuredContent"]["views"][0]["diagnostics"]["warnings"].is_array());
    assert_ne!(content[1]["data"], content[2]["data"]);
    cli.finish();
}
