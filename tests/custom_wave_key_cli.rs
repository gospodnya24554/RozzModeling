use serde_json::{json, Value};
use std::{
    path::PathBuf,
    process::{Command, Output},
};

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        let time = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("rozz-wave-key-{}-{time}", std::process::id()));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
    fn write(&self, name: &str, data: &Value) {
        std::fs::write(self.file(name), data.to_string()).unwrap();
    }
    fn bytes(&self, name: &str) -> Vec<u8> {
        std::fs::read(self.file(name)).unwrap()
    }
    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
            .current_dir(&self.0)
            .args(args)
            .output()
            .unwrap()
    }
    fn ok(&self, args: &[&str]) -> Value {
        let r = self.run(args);
        assert!(
            r.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&r.stderr)
        );
        serde_json::from_slice(&r.stdout).unwrap()
    }
    fn refuse(&self, args: &[&str], output: &str, code: &str, path: &str) {
        std::fs::write(self.file(output), b"keep prior output").unwrap();
        let args = [args, &["--out", output]].concat();
        let r = self.run(&args);
        assert!(!r.status.success() && r.stdout.is_empty(), "{args:?}");
        let err: Value = serde_json::from_slice(&r.stderr).unwrap();
        assert_eq!(err["error"]["code"], code, "{args:?}: {err}");
        assert_eq!(err["error"]["path"], path, "{args:?}: {err}");
        assert_eq!(self.bytes(output), b"keep prior output");
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn png(b: &[u8]) -> (u32, u32, Vec<u8>) {
    let mut reader = png::Decoder::new(b).read_info().unwrap();
    let mut data = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut data).unwrap();
    data.truncate(info.buffer_size());
    (info.width, info.height, data)
}

const ACTOR: &str = "adult_manikin";
const JOINT: &str = "demo_forearm_leaf";

fn request<'a>(scene: &'a str, actor: &'a str, joint: &'a str, step: &'a str) -> [&'a str; 13] {
    [
        "render",
        "--scene",
        scene,
        "--actor",
        actor,
        "--custom-joint-pose",
        joint,
        "--custom-wave-key",
        step,
        "--width",
        "96",
        "--height",
        "64",
    ]
}

#[test]
fn explicit_single_wave_key_neutral_pixels_match_stock_and_rejects_unbounded_routes() {
    let tmp = Scratch::new();
    let mut plain: Value =
        serde_json::from_str(include_str!("../examples/human.scene.json")).unwrap();
    plain["objects"][0]["position"] = json!([1.25, 0.375, -0.625]);
    tmp.write("plain.json", &plain);
    let mut held = plain.clone();
    let leaf = json!({"id":JOINT,"profile":"stock_weighted_leaf_v1","parent":"lowerarm02.R",
        "triangle_index":7217,"barycentric":[0.48152469947719395,0.2611103980192575,0.2573649025035485],
        "radius_m":0.028,"axis":"x","angle_deg":0});
    held["objects"][0]["geometry"]["custom_joint"] = leaf.clone();
    tmp.write("neutral.json", &held);
    held["objects"][0]["geometry"]["custom_joint"]["angle_deg"] = json!(10);
    tmp.write("positive.json", &held);
    let prior_positive = tmp.bytes("positive.json");
    tmp.ok(&[
        "render",
        "--scene",
        "plain.json",
        "--actor",
        ACTOR,
        "--clip",
        "wave",
        "--time",
        "0.6333333253860474",
        "--width",
        "96",
        "--height",
        "64",
        "--out",
        "stock.png",
    ]);
    let prefs = request("neutral.json", ACTOR, JOINT, "19");
    let r = tmp.ok(&[&prefs[..], &["--out", "neutral.png"]].concat());
    assert_eq!(r["wave_key"]["scope"], "cpu_single_wave_key");
    assert_eq!(r["wave_key"]["key"], 19);
    assert_eq!(r["wave_key"]["fps"], 30);
    assert_eq!(
        r["wave_key"]["time_s"].as_f64().unwrap() as f32,
        0.633_333_3
    );
    assert_eq!(tmp.bytes("neutral.png"), tmp.bytes("stock.png"));
    let signed = request("positive.json", ACTOR, JOINT, "19");
    let r = tmp.ok(&[&signed[..], &["--out", "positive.png"]].concat());
    assert_eq!(r["custom_joint"]["weighted_vertices"], 24);
    let (w, h, data) = png(&tmp.bytes("positive.png"));
    assert_eq!((w, h), (96, 64));
    let (pixels, tail) = data.as_chunks::<3>();
    assert!(tail.is_empty() && pixels.iter().skip(1).any(|p| *p != pixels[0]));
    for key in ["-1", "19.5", "78", "1000"] {
        tmp.refuse(
            &request("positive.json", ACTOR, JOINT, key),
            "prior.png",
            "usage",
            "--custom-wave-key",
        );
    }
    tmp.refuse(
        &request("positive.json", ACTOR, "unknown", "19"),
        "prior.png",
        "unknown_custom_joint",
        "--custom-joint-pose",
    );
    tmp.refuse(
        &request("positive.json", "studio_ground", JOINT, "19"),
        "prior.png",
        "not_human",
        "actor",
    );
    tmp.refuse(
        &[&signed[..9], &["--width", "193", "--height", "64"]].concat(),
        "prior.png",
        "custom_wave_preview_budget",
        "--width/--height",
    );
    tmp.refuse(
        &signed[..9],
        "prior.png",
        "custom_wave_preview_budget",
        "--width/--height",
    );
    tmp.refuse(
        &[&signed[..], &["--clip", "wave"]].concat(),
        "prior.png",
        "usage",
        "--custom-joint-pose",
    );
    tmp.refuse(
        &[
            "render",
            "--scene",
            "positive.json",
            "--actor",
            ACTOR,
            "--clip",
            "wave",
        ],
        "prior.png",
        "custom_joint_pose_required",
        ACTOR,
    );
    tmp.refuse(
        &[&signed[..], &["--backend", "gpu"]].concat(),
        "prior.png",
        "usage",
        "--custom-joint-pose",
    );
    tmp.refuse(&signed, "prior.jpg", "output_format", "--out");
    tmp.refuse(
        &[
            "render",
            "--scene",
            "positive.json",
            "--actor",
            ACTOR,
            "--custom-wave-key",
            "19",
            "--width",
            "96",
            "--height",
            "64",
        ],
        "prior.png",
        "usage",
        "--custom-wave-key",
    );
    let mut bad = held.clone();
    bad["objects"][0]["geometry"]["age"] = json!(42);
    tmp.write("bad-shape.json", &bad);
    tmp.refuse(
        &request("bad-shape.json", ACTOR, JOINT, "19"),
        "prior.png",
        "custom_joint_conflict",
        "objects[0].geometry.custom_joint",
    );
    bad = held.clone();
    bad["objects"][0]["geometry"]["custom_joint"]["angle_deg"] = json!(10.01);
    tmp.write("bad-pose.json", &bad);
    tmp.refuse(
        &request("bad-pose.json", ACTOR, JOINT, "19"),
        "prior.png",
        "invalid_custom_joint",
        "objects[0].geometry.custom_joint.angle_deg",
    );
    bad["objects"][0]["geometry"]["custom_joint"] = json!({"id":JOINT,"profile":"stock_nose_v1",
        "parent":"head","triangle_index":346,"barycentric":[1./3.,1./3.,1./3.],"radius_m":0.018,"axis":"x","angle_deg":10});
    tmp.write("legacy-nose.json", &bad);
    tmp.refuse(
        &request("legacy-nose.json", ACTOR, JOINT, "19"),
        "prior.png",
        "custom_wave_preview_scope",
        "--custom-wave-key",
    );
    tmp.refuse(
        &[
            "export-animation",
            "--scene",
            "positive.json",
            "--actor",
            ACTOR,
            "--custom-joint-pose",
            JOINT,
            "--custom-wave-key",
            "19",
        ],
        "prior.glb",
        "usage",
        "--custom-wave-key",
    );
    assert_eq!(tmp.bytes("positive.json"), prior_positive);

    let mut raster = held;
    raster["light"] = json!({"direction":[0,1,0],"color":[1,1,1],"intensity":1});
    let additional = (0u8..16).map(|i| {
        json!({"id":format!("overlap-{i}"),
        "position":[0,5.+f32::from(i)*0.2,0],
        "geometry":{"kind":"box","size":[30,0.1,30]},
        "material":{"base_color":[0.6,0.6,0.6],"roughness":0.5,"metallic":0}})
    });
    raster["objects"].as_array_mut().unwrap().extend(additional);
    tmp.write("work-limit.json", &raster);
    tmp.refuse(
        &request("work-limit.json", ACTOR, JOINT, "19"),
        "prior.png",
        "custom_wave_preview_budget",
        "shadow",
    );
}
