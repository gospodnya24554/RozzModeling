use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    time::{SystemTime, UNIX_EPOCH},
};

const ID: &str = "adult_manikin";
const FLAG: &str = "--stock-athletic-top";
const SENTINEL: &[u8] = b"existing verified export";

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("rozz-stock-top-{}-{stamp}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn put(&self, name: &str, scene: &Value) {
        fs::write(self.0.join(name), scene.to_string()).unwrap();
    }

    fn bytes(&self, name: &str) -> Vec<u8> {
        fs::read(self.0.join(name)).unwrap()
    }

    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
            .current_dir(&self.0)
            .args(args)
            .output()
            .unwrap()
    }

    fn ok(&self, args: &[&str]) -> Value {
        let out = self.run(args);
        assert!(
            out.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    }

    fn refuse_atomic(&self, args: &[&str], ext: &str, code: &str, path: &str) {
        let older = format!("sentinel{ext}");
        let absent = format!("absent{ext}");
        fs::write(self.0.join(&older), SENTINEL).unwrap();
        for name in [&older, &absent] {
            let rr = self.run(&[args, &["--out", name]].concat());
            assert!(
                !rr.status.success() && rr.stdout.is_empty(),
                "{args:?}: {rr:?}"
            );
            let value: Value = serde_json::from_slice(&rr.stderr).unwrap();
            assert_eq!(value["error"]["code"], code, "{args:?}: {value}");
            assert_eq!(value["error"]["path"], path, "{args:?}: {value}");
            assert_eq!(self.bytes(&older), SENTINEL);
            assert!(!self.0.join(&absent).exists());
            assert!(fs::read_dir(&self.0).unwrap().all(|e| {
                !e.unwrap()
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".rozz-")
            }));
        }
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn scene() -> Value {
    serde_json::from_str(include_str!("../examples/human.scene.json")).unwrap()
}

fn args<'a>(scene: &'a str, actor: &'a str, clip: &'a str) -> [&'a str; 10] {
    [
        "export-animation",
        "--scene",
        scene,
        "--actor",
        actor,
        "--clip",
        clip,
        "--fps",
        "60",
        FLAG,
    ]
}

fn glb(bytes: &[u8]) -> (Value, &[u8]) {
    fn u32_at(bytes: &[u8], at: usize) -> usize {
        u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize
    }
    assert_eq!(&bytes[..4], b"glTF");
    assert_eq!(u32_at(bytes, 4), 2);
    assert_eq!(u32_at(bytes, 8), bytes.len());
    let j = u32_at(bytes, 12);
    assert_eq!(&bytes[16..20], b"JSON");
    assert_eq!(&bytes[24 + j..28 + j], b"BIN\0");
    assert_eq!(u32_at(bytes, 20 + j), bytes.len() - 28 - j);
    (
        serde_json::from_slice(&bytes[20..20 + j]).unwrap(),
        &bytes[28 + j..],
    )
}

#[test]
fn explicit_stock_top_uses_the_same_skin_and_appends_the_frozen_payload() {
    let x = Scratch::new();
    x.put("stock.json", &scene());
    let source = x.bytes("stock.json");
    for (clip, keys) in [("walk", 70), ("run", 47)] {
        let options = args("stock.json", ID, clip);
        let old = x.ok(&[&options[..9], &["--out", "bare.glb"]].concat());
        assert!(old.get("garment").is_none());
        let dressed = x.ok(&[&options[..], &["--out", "dressed.GLB"]].concat());
        assert_eq!(dressed["scope"], "stock_athletic_top_glb");
        assert_eq!(dressed["keys"], keys);
        assert_eq!(dressed["joints"], 163);
        assert_eq!(dressed["fps"], 60);
        assert_eq!(dressed["garment"]["vertices"], 1118);
        assert_eq!(dressed["garment"]["triangles"], 2060);
        let bare = x.bytes("bare.glb");
        let top = x.bytes("dressed.GLB");
        let (old, old_bin) = glb(&bare);
        let (d, new_bin) = glb(&top);
        for key in ["nodes", "skins", "animations", "scenes"] {
            assert_eq!(d[key], old[key]);
        }
        assert_eq!(old["meshes"][0]["primitives"].as_array().unwrap().len(), 1);
        let materials = d["materials"].as_array().unwrap();
        let ps = d["meshes"][0]["primitives"].as_array().unwrap();
        assert_eq!(ps.len(), 2);
        assert_eq!(ps[0], old["meshes"][0]["primitives"][0]);
        assert_eq!(materials[0], old["materials"][0]);
        assert_eq!(materials[1]["alphaMode"], "OPAQUE");
        assert_eq!(
            materials[1]["pbrMetallicRoughness"]["baseColorFactor"][3],
            1.
        );
        assert_eq!(ps[1]["mode"], 4);
        assert_eq!(ps[1]["material"], 1);
        assert!(ps[1]["attributes"].get("TEXCOORD_0").is_none());
        assert!(d.get("images").is_none() && d.get("textures").is_none());
        assert_eq!(&new_bin[..old_bin.len()], old_bin);
        assert_eq!(
            &new_bin[old_bin.len()..],
            &include_bytes!("../assets/stock-athletic-top.rzv")[16..]
        );
        for key in ["accessors", "bufferViews"] {
            let old = old[key].as_array().unwrap();
            let new = d[key].as_array().unwrap();
            assert_eq!(&new[..old.len()], old);
        }
    }
    assert_eq!(x.bytes("stock.json"), source);
}

#[test]
fn garment_refuses_wrong_profiles_and_sources_before_replacing_or_creating_files() {
    let x = Scratch::new();
    x.put("stock.json", &scene());
    let source = x.bytes("stock.json");
    let ok = args("stock.json", ID, "walk");
    for ix in [1, 3, 5, 7] {
        let mut f = ok.to_vec();
        f.drain(ix..ix + 2);
        x.refuse_atomic(&f, ".glb", "stock_garment_profile", FLAG);
    }
    for i in ["walk", "run"] {
        for fps in ["30", "59", "61"] {
            let mut bad = args("stock.json", ID, i);
            bad[8] = fps;
            x.refuse_atomic(&bad, ".glb", "stock_garment_profile", FLAG);
        }
    }
    for clip in ["idle", "wave", "jaw"] {
        x.refuse_atomic(
            &args("stock.json", ID, clip),
            ".glb",
            "stock_garment_profile",
            FLAG,
        );
    }
    for wrong_actor in ["Adult_manikin", "studio_ground"] {
        x.refuse_atomic(
            &args("stock.json", wrong_actor, "walk"),
            ".glb",
            "not_human",
            "actor",
        );
    }
    for invalid in ["", ".gltf", ".png", ".OBJ"] {
        x.refuse_atomic(&ok, invalid, "output_format", "--out");
    }
    for extra in [
        &["--commands", "edit.json"][..],
        &["--script", "edit.rozz"],
        &["--preset", "human"],
        &["--saved-joint-pose"],
        &["--custom-joint-pose", "nose"],
        &["--custom-wave-export", "nose"],
        &["--wave-arm-mode", "forearm"],
        &["--bake-point-bend", "nose"],
    ] {
        x.refuse_atomic(
            &[&ok[..], extra].concat(),
            ".glb",
            "stock_garment_profile",
            FLAG,
        );
    }
    let mut other = ok;
    other[0] = "render";
    other[7] = FLAG;
    x.refuse_atomic(&other[..8], ".png", "usage", FLAG);
    let mut morph = scene();
    morph["objects"][0]["geometry"]["build"] = json!(0.12000002);
    x.put("morph.json", &morph);
    let mut translate = scene();
    translate["objects"][0]["position"] = json!([0., 0.0000001, 0.]);
    x.put("moved.json", &translate);
    let mut bend = scene();
    bend["objects"][0]["geometry"]["point_bend"] = json!({"id":"nose","space":"object_local_m",
        "anchor_m":[0.,1.643,0.033],"axis":[0.,1.,0.],"radius_m":0.04,
        "angle_deg":0.,"falloff":"quartic_sphere"});
    x.put("bent.json", &bend);
    let mut saved = scene();
    saved["objects"][0]["geometry"]["joint_pose"] = json!({"joint":"lowerarm01.R","axis":[0,0,1],
        "angle_deg":0.,"base_clip":"walk","base_seconds":0.3});
    x.put("saved.json", &saved);
    let mut custom = scene();
    custom["objects"][0]["geometry"]["custom_joint"] = json!({
        "id":"demo_forearm_leaf","profile":"stock_weighted_leaf_v1","parent":"lowerarm02.R",
        "triangle_index":7217,"barycentric":[0.48152469947719395,0.2611103980192575,0.2573649025035485],
        "radius_m":0.028,"axis":"x","angle_deg":0});
    x.put("custom.json", &custom);
    for files in [
        "morph.json",
        "moved.json",
        "bent.json",
        "saved.json",
        "custom.json",
    ] {
        x.refuse_atomic(
            &args(files, ID, "walk"),
            ".glb",
            "stock_garment_profile",
            ID,
        );
    }
    assert_eq!(x.bytes("stock.json"), source);
}
