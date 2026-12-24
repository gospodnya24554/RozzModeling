use super::{json, Client, Value};

const QUERY: &str = "scene_check_triangle_crossings";
const POINTS: [[f32; 3]; 6] = [
    [-1., -1., 0.],
    [1., -1., 0.],
    [0., 1., 0.],
    [0., -0.5, -1.],
    [0., -0.5, 1.],
    [0., 0.5, 0.],
];

struct Seed(std::path::PathBuf);

impl Seed {
    fn new(project: &Value) -> Self {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "rz-mcp-triangle-crossings-{}-{stamp}.json",
            std::process::id()
        ));
        std::fs::write(&path, serde_json::to_vec(project).unwrap()).unwrap();
        Self(path)
    }

    fn client(&self, modern: bool) -> Client {
        Client::start_with(modern, &["--scene", self.0.to_str().unwrap()])
    }
}

impl Drop for Seed {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn material() -> Value {
    json!({"base_color":[0.45,0.65,0.91],"roughness":0.8,"metallic":0})
}

fn project(positions: impl serde::Serialize, indices: impl serde::Serialize) -> Value {
    json!({"version":1,"camera":{"eye":[0,0,5],"target":[0,0,0],"fov_y_deg":40},
        "light":{"direction":[0.25,1,0.75],"color":[1,1,1],"intensity":2},
        "objects":[{"id":"specimen","position":[0,0,0],"material":material(),
            "geometry":{"kind":"mesh","positions":positions,"indices":indices}}]})
}

fn args(id: &Value, revision: u64, object_id: &str) -> Value {
    json!({"scene_id":id,"expected_revision":revision,"object_id":object_id})
}

fn open(c: &mut Client) -> Value {
    c.data("scene_open", json!({}), true)["scene_id"].clone()
}

fn result(c: &mut Client, id: &Value) -> Value {
    let r = c.tool(QUERY, args(id, 0, "specimen"), true);
    assert_eq!(r["content"].as_array().unwrap().len(), 1);
    assert_eq!(r["content"][0]["type"], "text");
    r["structuredContent"]["triangle_crossings"].clone()
}

#[test]
fn triangle_crossings_exact_serialized_result_modern_and_old_legacy() {
    let seed = Seed::new(&project(POINTS, [0, 1, 2, 3, 4, 5]));
    let mut m = seed.client(true);
    let list = m.request("tools/list", json!({}));
    let entry = list["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == QUERY)
        .expect("crossing query listed");
    assert_eq!(entry["annotations"]["readOnlyHint"], true);
    assert_eq!(entry["annotations"]["openWorldHint"], false);
    assert_eq!(entry["inputSchema"]["additionalProperties"], false);
    assert_eq!(
        entry["inputSchema"]["required"],
        json!(["scene_id", "expected_revision", "object_id"])
    );
    let id = open(&mut m);
    // The true intersection is the open segment {x=z=0, -.5<y<.5}.
    let satisfied = result(&mut m, &id);
    assert_eq!(satisfied["status"], "proper_crossing_found");
    assert_eq!(satisfied["scope"], "authored_object_local_triangles");
    assert_eq!(satisfied["proper_crossing_pairs"], 1);
    assert_eq!(satisfied["total_face_pairs"], 1);
    assert_eq!(satisfied["examples"], json!([[0, 1]]));
    assert_eq!(satisfied["ambiguous_pairs"], 0);
    assert_eq!(
        m.data(
            "scene_validate",
            json!({"scene_id":id,"quality":true}),
            true
        )["assessment"]["status"],
        "clean"
    );
    for (a, code) in [
        (args(&id, 0, "nonexistent"), "unknown_object"),
        (
            args(
                &json!("scene_ffffffffffffffffffffffffffffffff"),
                0,
                "specimen",
            ),
            "unknown_scene",
        ),
        (
            args(&json!("not-a-handle"), 0, "specimen"),
            "invalid_arguments",
        ),
    ] {
        assert_eq!(m.data(QUERY, a, false)["error"]["code"], code);
    }
    m.finish();
    let mut l = seed.client(false);
    let response = l.request("initialize",json!({"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"crossing-test","version":"1"}}));
    assert_eq!(response["result"]["protocolVersion"], "2024-11-05");
    l.notify("notifications/initialized", json!({}));
    let opened = l.request("tools/call", json!({"name":"scene_open","arguments":{}}));
    let d: Value =
        serde_json::from_str(opened["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    let actual = l.request(
        "tools/call",
        json!({"name":QUERY,"arguments":args(&d["scene_id"],0,"specimen")}),
    );
    assert_eq!(actual["result"]["isError"], false);
    assert!(actual["result"].get("structuredContent").is_none());
    let decoded: Value =
        serde_json::from_str(actual["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(decoded["triangle_crossings"], satisfied);
    l.finish();
}

#[test]
fn triangle_crossings_true_shared_vertex_and_boundary_only_are_distinct() {
    for (sy, want) in [(1., 1), (-1., 0)] {
        // Both contain vertex 0. The sections are [0,1] and [0,sy] along Y.
        let p = [
            [0., 0., 0.],
            [-1., 1., 0.],
            [1., 1., 0.],
            [0., sy, -1.],
            [0., sy, 1.],
        ];
        let source = Seed::new(&project(p, [0, 1, 2, 0, 3, 4]));
        let mut c = source.client(true);
        let id = open(&mut c);
        let r = result(&mut c, &id);
        assert_eq!(r["proper_crossing_pairs"], want);
        assert_eq!(r["ambiguous_pairs"], 0);
        c.finish();
    }
    let source = Seed::new(&project(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [0, 1, 2, 0, 1, 3],
    ));
    let mut c = source.client(true);
    let id = open(&mut c);
    let r = result(&mut c, &id);
    assert_eq!(r["proper_crossing_pairs"], 0);
    assert_eq!(r["ambiguous_pairs"], 0);
    c.finish();
}

#[test]
fn triangle_crossings_capped_examples_and_bounds_without_clean_claim() {
    let mut p = Vec::new();
    let mut ix = Vec::new();
    for i in 0..20u32 {
        p.extend(POINTS.map(|[x, y, z]| [x + 3. * i as f32, y, z]));
        ix.extend((0..6).map(|k| k + 6 * i));
    }
    let source = Seed::new(&project(p, ix));
    let mut c = source.client(true);
    let id = open(&mut c);
    let r = result(&mut c, &id);
    assert_eq!(r["proper_crossing_pairs"], 20);
    assert_eq!(
        r["examples"],
        json!((0..16).map(|i| [2 * i, 2 * i + 1]).collect::<Vec<_>>())
    );
    assert_eq!(r["examples_truncated"], true);
    c.finish();

    let p = POINTS[..3].repeat(512);
    let source = Seed::new(&project(p, (0..1536).collect::<Vec<u32>>()));
    let mut c = source.client(true);
    let id = open(&mut c);
    let r = result(&mut c, &id);
    assert_eq!(r["face_count"], 512);
    assert_eq!(r["position_count"], 1536);
    assert_eq!(r["total_face_pairs"], 130_816);
    assert_eq!(r["aabb_candidate_pairs"], 130_816);
    assert_eq!(r["coplanar_candidate_pairs"], 130_816);
    assert_eq!(r["proper_crossing_pairs"], 0);
    assert_eq!(r["status"], "inconclusive");
    assert!(!r.to_string().contains("clean"));
    c.finish();

    let mut extra = POINTS[..3].repeat(512);
    extra.push(POINTS[0]);
    let mut with_face = (0..1536).collect::<Vec<u32>>();
    with_face.extend([1536, 1, 2]);
    // Every position must be referenced to load a native scene; the
    // independent geometry unit test isolates positions-only rejection.
    for p in [
        project(extra, with_face),
        project(POINTS[0..3].to_vec(), [0, 1, 2].repeat(513)),
    ] {
        let seed = Seed::new(&p);
        let mut c = seed.client(true);
        let id = open(&mut c);
        let d = c.data(QUERY, args(&id, 0, "specimen"), false);
        assert_eq!(d["error"]["code"], "triangle_crossing_budget");
        assert!(d.get("triangle_crossings").is_none());
        c.finish();
    }
}

#[test]
fn triangle_crossings_receipt_and_full_scene_redo_remain_unchanged() {
    let mut s = project(POINTS, [0, 1, 2, 3, 4, 5]);
    s["objects"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id":"foreground","position":[0,0,1.9],
        "geometry":{"kind":"box","size":[0.8,0.8,0.3]},"material":material()}));
    let seed = Seed::new(&s);
    let input = std::fs::read(&seed.0).unwrap();
    let mut c = seed.client(true);
    let id = open(&mut c);
    c.data("scene_apply",json!({"scene_id":id,"expected_revision":0,"batch":{"version":1,"commands":[{"op":"modify_object","id":"specimen","position":[0.125,0,0]}]}}),true);
    c.data(
        "scene_undo",
        json!({"scene_id":id,"expected_revision":1}),
        true,
    );
    let inspect = json!({"scene_id":id,"full":true});
    let old = c.data("scene_inspect", inspect.clone(), true);
    assert_eq!(old["redo_depth"], 1);
    assert_eq!(old["revision"], 2);
    let view = c.data(
        "scene_preview",
        json!({"scene_id":id,"width":96,"height":72,"pick_receipt":true}),
        true,
    );
    let pick = json!({"scene_id":id,"expected_revision":2,"preview_receipt":view["preview_receipt"],"pixel":[47,35]});
    let hit = c.data("scene_locate_static_bend_anchor", pick.clone(), true);
    assert_eq!(hit["hit"]["object_id"], "foreground");
    assert_eq!(
        c.data(QUERY, args(&id, 2, "specimen"), true)["triangle_crossings"]
            ["proper_crossing_pairs"],
        1
    );
    for (a, code) in [
        (args(&id, 1, "nonexistent"), "revision_conflict"),
        (args(&id, 2, "foreground"), "triangle_crossing_scope"),
        (
            json!({"scene_id":id,"expected_revision":2,"object_id":42}),
            "invalid_arguments",
        ),
        (
            json!({"scene_id":id,"expected_revision":2,"object_id":"specimen","file":"absent.json"}),
            "invalid_arguments",
        ),
    ] {
        let d = c.data(QUERY, a, false);
        assert_eq!(d["error"]["code"], code);
        assert!(d.get("triangle_crossings").is_none());
    }
    assert_eq!(c.data("scene_inspect", inspect, true), old);
    assert_eq!(c.data("scene_locate_static_bend_anchor", pick, true), hit);
    assert_eq!(std::fs::read(&seed.0).unwrap(), input);
    c.finish();
}
