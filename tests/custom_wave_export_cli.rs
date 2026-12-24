use serde_json::{json, Value};
use std::{
    path::PathBuf,
    process::{Command, Output},
};

const ACTOR: &str = "adult_manikin";
const JOINT: &str = "demo_forearm_leaf";

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "rozz-wave-leaf-export-{}-{now}",
            std::process::id()
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn bytes(&self, name: &str) -> Vec<u8> {
        std::fs::read(self.0.join(name)).unwrap()
    }
    fn put(&self, name: &str, value: &Value) {
        std::fs::write(self.0.join(name), value.to_string()).unwrap();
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
    fn failure(&self, args: &[&str], code: &str, path: &str) {
        let r = self.run(args);
        assert!(!r.status.success() && r.stdout.is_empty(), "{args:?}");
        let v: Value = serde_json::from_slice(&r.stderr).unwrap();
        assert_eq!(v["error"]["code"], code, "{args:?}: {v}");
        assert_eq!(v["error"]["path"], path, "{args:?}: {v}");
    }
    fn refuse(&self, opts: &[&str], out: &str, code: &str, path: &str) {
        std::fs::write(self.0.join(out), b"keep previous output").unwrap();
        self.failure(&[opts, &["--out", out]].concat(), code, path);
        assert_eq!(self.bytes(out), b"keep previous output");
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn export<'a>(scene: &'a str, actor: &'a str, joint: &'a str) -> [&'a str; 7] {
    [
        "export-animation",
        "--scene",
        scene,
        "--actor",
        actor,
        "--custom-wave-export",
        joint,
    ]
}

fn document(tmp: &Scratch, file: &str) -> Value {
    let raw = tmp.bytes(file);
    assert_eq!(&raw[..4], b"glTF");
    let length = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
    serde_json::from_slice(&raw[20..20 + length]).unwrap()
}

#[test]
fn full_wave_leaf_export_is_explicit_and_preserves_all_native_wave_tracks() {
    let tmp = Scratch::new();
    let mut scene: Value =
        serde_json::from_str(include_str!("../examples/human.scene.json")).unwrap();
    scene["objects"][0]["position"] = json!([1.25, 0.375, -0.625]);
    tmp.put("stock.json", &scene);
    let leaf = json!({"id":JOINT,"profile":"stock_weighted_leaf_v1","parent":"lowerarm02.R",
        "triangle_index":7217,"barycentric":[0.48152469947719395,0.2611103980192575,0.2573649025035485],
        "radius_m":0.028,"axis":"x","angle_deg":0});
    scene["objects"][0]["geometry"]["custom_joint"] = leaf;
    tmp.put("neutral.json", &scene);
    scene["objects"][0]["geometry"]["custom_joint"]["angle_deg"] = json!(10);
    tmp.put("signed.json", &scene);
    let intact = tmp.bytes("signed.json");
    tmp.ok(&[
        "export-animation",
        "--scene",
        "stock.json",
        "--actor",
        ACTOR,
        "--clip",
        "wave",
        "--out",
        "stock.glb",
    ]);
    let ordinary = document(&tmp, "stock.glb");
    for (source, path, has_leaf) in [
        ("neutral.json", "neutral.glb", false),
        ("signed.json", "signed.glb", true),
    ] {
        let args = export(source, ACTOR, JOINT);
        let r = tmp.ok(&[&args[..], &["--out", path]].concat());
        assert_eq!(r["clip"], "WaveWithCustomLeaf");
        assert_eq!(r["scope"], "stock_wave_constant_weighted_leaf");
        assert_eq!(r["fps"], 30);
        assert_eq!(r["keys"], 79);
        assert_eq!(r["joints"], 164);
        assert_eq!(r["custom_joint"]["weighted_vertices"], 24);
        let got = document(&tmp, path);
        let sk = got["skins"][0]["joints"].as_array().unwrap();
        let stock = ordinary["skins"][0]["joints"].as_array().unwrap();
        assert_eq!(&sk[..163], stock);
        let id = sk[163].as_u64().unwrap() as usize;
        assert_eq!(got["nodes"][id]["name"], JOINT);
        assert_eq!(got["nodes"][id]["rotation"], json!([0., 0., 0., 1.]));
        assert_eq!(
            got["nodes"][sk[79].as_u64().unwrap() as usize]["children"]
                .as_array()
                .unwrap()
                .last()
                .unwrap(),
            &json!(id)
        );
        let old_channels = ordinary["animations"][0]["channels"].as_array().unwrap();
        let new_channels = got["animations"][0]["channels"].as_array().unwrap();
        assert_eq!(old_channels.len(), 8);
        assert_eq!(&new_channels[..8], old_channels);
        assert_eq!(new_channels.len(), 8 + usize::from(has_leaf));
        if has_leaf {
            assert_eq!(
                new_channels[8]["target"],
                json!({"node":id,"path":"rotation"})
            );
        }
        let time = got["animations"][0]["samplers"][0]["input"]
            .as_u64()
            .unwrap() as usize;
        assert_eq!(got["accessors"][time]["count"], 79);
    }

    let new = export("signed.json", ACTOR, JOINT);
    for extra in [
        &["--fps", "30"][..],
        &["--clip", "wave"],
        &["--saved-joint-pose"],
        &["--custom-joint-pose", JOINT],
        &["--bake-point-bend", "nose"],
        &["--wave-arm-mode", "forearm"],
    ] {
        tmp.refuse(
            &[&new[..], extra].concat(),
            "prior.glb",
            "usage",
            "--custom-wave-export",
        );
    }
    tmp.refuse(
        &[
            "export-animation",
            "--actor",
            ACTOR,
            "--custom-wave-export",
            JOINT,
        ],
        "prior.glb",
        "usage",
        "--custom-wave-export",
    );
    tmp.refuse(
        &export("signed.json", ACTOR, "wrong"),
        "prior.glb",
        "unknown_custom_joint",
        "--custom-wave-export",
    );
    tmp.refuse(
        &export("signed.json", "studio_ground", JOINT),
        "prior.glb",
        "not_human",
        "actor",
    );
    tmp.refuse(&new, "prior.png", "output_format", "--out");
    tmp.refuse(&new, "extensionless", "output_format", "--out");
    tmp.refuse(
        &[
            "export-animation",
            "--scene",
            "signed.json",
            "--actor",
            ACTOR,
            "--custom-joint-pose",
            JOINT,
            "--clip",
            "wave",
        ],
        "prior.glb",
        "usage",
        "--custom-joint-pose",
    );
    tmp.refuse(
        &[
            "export-animation",
            "--scene",
            "signed.json",
            "--actor",
            ACTOR,
            "--clip",
            "wave",
        ],
        "prior.glb",
        "custom_joint_pose_required",
        ACTOR,
    );

    let mut bad = scene.clone();
    bad["objects"][0]["geometry"]["custom_joint"]["radius_m"] = json!(0.012);
    tmp.put("bad-geometry.json", &bad);
    tmp.refuse(
        &export("bad-geometry.json", ACTOR, JOINT),
        "prior.glb",
        "custom_joint_support",
        "objects[0].geometry.custom_joint.radius_m",
    );
    bad["objects"][0]["geometry"]["custom_joint"] = json!({"id":JOINT,"profile":"stock_nose_v1",
        "parent":"head","triangle_index":346,"barycentric":[1./3.,1./3.,1./3.],
        "radius_m":0.018,"axis":"x","angle_deg":10});
    tmp.put("old-profile.json", &bad);
    tmp.refuse(
        &export("old-profile.json", ACTOR, JOINT),
        "prior.glb",
        "custom_wave_export_scope",
        "--custom-wave-export",
    );

    tmp.put("alias.glb", &scene);
    let prior = tmp.bytes("alias.glb");
    tmp.failure(
        &[
            &export("alias.glb", ACTOR, JOINT)[..],
            &["--out", "alias.glb"],
        ]
        .concat(),
        "output_conflict",
        "alias.glb",
    );
    assert_eq!(tmp.bytes("alias.glb"), prior);
    assert_eq!(tmp.bytes("signed.json"), intact);
}
