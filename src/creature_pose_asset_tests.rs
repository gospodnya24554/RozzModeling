use super::*;
use crate::{render::Renderer, scene::Mesh};
use serde_json::Value;
use std::path::PathBuf;

struct Room(PathBuf);

impl Room {
    fn new() -> Self {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let unique = std::env::temp_dir().join(format!(
            "rozz-creature-static-pose-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir(&unique).unwrap();
        Self(unique)
    }
    fn at(&self, leaf: &str) -> PathBuf {
        self.0.join(leaf)
    }
}

impl Drop for Room {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn scene() -> Scene {
    Scene::parse(
        &json!({
            "version":1,
            "camera":{"eye":[2.45,1.42,3.8],"target":[0,0.56,-0.1],"fov_y_deg":42},
            "light":{"direction":[-0.55,0.9,0.42],"color":[1.,0.93,0.84],"intensity":3.3},
            "objects":[
                {"id":"ground","position":[0.,-0.08,0.],"geometry":{"kind":"box","size":[12.,0.16,12.]},
                 "material":{"base_color":[0.24,0.26,0.30],"roughness":0.81,"metallic":0.}},
                {"id":"runner","position":[-0.237,0.113,0.194],"geometry":{
                    "kind":"creature","family":"dune_runner","seed":48291,"length":2.4,
                    "build":0.,"limb_span":1.,"tail_ratio":1.},
                 "material":{"base_color":[0.29,0.43,0.36],"roughness":0.69,"metallic":0.04}},
                {"id":"stalker","position":[-0.103,0.134,0.201],"geometry":{
                    "kind":"creature","family":"ridge_stalker","seed":81537,"length":2.4,
                    "build":0.,"limb_span":1.,"tail_ratio":1.},
                 "material":{"base_color":[0.38,0.29,0.43],"roughness":0.69,"metallic":0.04}},
            ]
        })
        .to_string(),
    )
    .unwrap()
}

fn run(args: &[&str]) -> Result<String> {
    let owned = args.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
    crate::execute(&Options::parse(&owned)?)
}

fn args<'a>(
    input: &'a Path,
    id: &'a str,
    clip: &'a str,
    seconds: &'a str,
    out: &'a Path,
) -> [&'a str; 11] {
    [
        "export",
        "--scene",
        input.to_str().unwrap(),
        "--actor",
        id,
        "--clip",
        clip,
        "--time",
        seconds,
        "--out",
        out.to_str().unwrap(),
    ]
}

fn word_rows(mesh: &Mesh) -> Vec<[u32; 6]> {
    mesh.vertices
        .iter()
        .map(|v| {
            let [x, y, z] = v.position.to_array().map(f32::to_bits);
            let [a, b, c] = v.normal.to_array().map(f32::to_bits);
            [x, y, z, a, b, c]
        })
        .collect()
}

fn glb_mesh_words(glb: &[u8], expect: &Mesh) {
    let word = |bytes: &[u8]| u32::from_le_bytes(bytes.try_into().unwrap());
    assert_eq!(
        &glb[..12],
        &[
            b"glTF".as_slice(),
            &2_u32.to_le_bytes(),
            &(glb.len() as u32).to_le_bytes()
        ]
        .concat()
    );
    let json_end = 20 + word(&glb[12..16]) as usize;
    assert_eq!(&glb[16..20], b"JSON");
    assert_eq!(&glb[json_end + 4..json_end + 8], b"BIN\0");
    let bin = &glb[json_end + 8..];
    assert_eq!(word(&glb[json_end..json_end + 4]) as usize, bin.len());
    let doc: Value = serde_json::from_slice(&glb[20..json_end]).unwrap();
    let [mesh] = doc["meshes"].as_array().unwrap().as_slice() else {
        panic!("one mesh required")
    };
    let [primitive] = mesh["primitives"].as_array().unwrap().as_slice() else {
        panic!("one triangle primitive required")
    };
    assert_eq!(primitive["attributes"].as_object().unwrap().len(), 2);
    assert_eq!(doc["nodes"].as_array().unwrap().len(), 1);
    for kind in ["skins", "animations", "cameras", "images", "textures"] {
        assert!(doc.get(kind).is_none());
    }
    let integer = |v: &Value| v.as_u64().unwrap() as usize;
    let read = |key: &Value, bytes: usize| {
        let a = &doc["accessors"][integer(key)];
        let view = &doc["bufferViews"][integer(&a["bufferView"])];
        let start =
            integer(&view["byteOffset"]) + a["byteOffset"].as_u64().unwrap_or_default() as usize;
        let stride = view["byteStride"].as_u64().map_or(bytes, |v| v as usize);
        (a, start, stride)
    };
    let expected_rows = word_rows(expect);
    for (attribute, component) in [("POSITION", 0), ("NORMAL", 3)] {
        let (a, start, stride) = read(&primitive["attributes"][attribute], 12);
        assert_eq!(a["componentType"], 5126);
        assert_eq!(a["count"], expected_rows.len());
        for (i, ref_words) in expected_rows.iter().enumerate() {
            let from = start + i * stride;
            let xyz = bin[from..from + 12]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| word(b))
                .collect::<Vec<_>>();
            assert_eq!(xyz, ref_words[component..component + 3]);
        }
    }
    let (a, start, stride) = read(&primitive["indices"], 2);
    assert_eq!(a["componentType"], 5123);
    assert_eq!(a["count"], expect.indices.len());
    for (i, &ref_index) in expect.indices.iter().enumerate() {
        let from = start + i * stride;
        let index = u32::from(u16::from_le_bytes(bin[from..from + 2].try_into().unwrap()));
        assert_eq!(index, ref_index);
    }
    let m = &doc["materials"][0]["pbrMetallicRoughness"];
    let as_f32 = |v: &Value| v.as_f64().unwrap() as f32;
    assert_eq!(
        m["baseColorFactor"]
            .as_array()
            .unwrap()
            .iter()
            .map(as_f32)
            .collect::<Vec<_>>(),
        [
            expect.material.base_color.x,
            expect.material.base_color.y,
            expect.material.base_color.z,
            1.0
        ]
    );
    assert_eq!(
        as_f32(&m["roughnessFactor"]).to_bits(),
        expect.material.roughness.to_bits()
    );
    assert_eq!(
        as_f32(&m["metallicFactor"]).to_bits(),
        expect.material.metallic.to_bits()
    );
}

#[cfg(feature = "desktop")]
#[test]
fn creature_static_glb_pose_matches_native_skin_and_reopen_raw_cpu_color_and_depth() {
    let room = Room::new();
    let source = room.at("multi-actor.json");
    let scene = scene();
    let original = serde_json::to_vec(&scene).unwrap();
    fs::write(&source, &original).unwrap();
    let view = room.at("same-camera-and-light.json");
    let mut empty = scene.clone();
    empty.objects.clear();
    fs::write(&view, serde_json::to_vec(&empty).unwrap()).unwrap();
    for (index, label, clock, motion, t) in [
        (1, "runner", "Idle", Motion::Idle, "0.875"),
        (2, "stalker", "Walk", Motion::Walk, "1.4"),
        (1, "runner", "Walk", Motion::Walk, "0"),
    ] {
        let out = room.at("new.GLB");
        let value: Value =
            serde_json::from_str(&run(&args(&source, label, clock, t, &out)).unwrap()).unwrap();
        assert_eq!(value["scope"], "procedural_creature_pose_asset_v1");
        assert_eq!(value["clip"], clock);
        assert_eq!(value["seconds"], t.parse::<f32>().unwrap());
        assert_eq!(value["geometry"]["meshes"], 1);
        assert_eq!(value["rig"], false);
        assert_eq!(value["animation"], false);
        let exact = creature::pose(&scene.objects[index], motion, t.parse().unwrap()).unwrap();
        glb_mesh_words(&fs::read(&out).unwrap(), &exact);
        assert_eq!(fs::read(&source).unwrap(), original);

        let flat = room.at("editable.json");
        run(&[
            "import",
            "--scene",
            view.to_str().unwrap(),
            "--asset",
            out.to_str().unwrap(),
            "--out",
            flat.to_str().unwrap(),
        ])
        .unwrap();
        let reopened = Scene::parse(&fs::read_to_string(&flat).unwrap())
            .unwrap()
            .generate()
            .unwrap();
        let [mesh] = reopened.meshes.as_slice() else {
            panic!("roundtrip must contain one object")
        };
        assert_eq!(mesh.indices, exact.indices);
        assert_eq!(mesh.material, exact.material);
        assert_eq!(word_rows(mesh), word_rows(&exact));
        let mut reference = empty.generate().unwrap();
        reference.meshes.push(exact);
        let mut renderer = Renderer::new();
        renderer.enable_replay_phases();
        let rgb = renderer
            .render(&reference, &reference.camera, 209, 137)
            .unwrap()
            .to_vec();
        let depth = renderer
            .replay_frame()
            .1
            .iter()
            .map(|z| z.to_bits())
            .collect::<Vec<_>>();
        assert!(depth.iter().filter(|&&d| f32::from_bits(d) > 0.).count() > 200);
        assert_eq!(
            renderer
                .render(&reopened, &reopened.camera, 209, 137)
                .unwrap(),
            rgb
        );
        assert_eq!(
            renderer
                .replay_frame()
                .1
                .iter()
                .map(|z| z.to_bits())
                .collect::<Vec<_>>(),
            depth
        );
        fs::remove_file(out).unwrap();
        fs::remove_file(flat).unwrap();
    }
}

#[test]
fn creature_static_pose_flags_source_and_output_guards_are_non_mutating() {
    let room = Room::new();
    let source = room.at("actor.json");
    let original = serde_json::to_vec(&scene()).unwrap();
    fs::write(&source, &original).unwrap();
    let out = room.at("out.glb");
    let args0 = args(&source, "runner", "Idle", "0", &out);
    let err = |a: &[&str], code| assert_eq!(run(a).unwrap_err().code, code);
    for bad in ["runner_", "Runner", "ground", "missing"] {
        let mut a = args0;
        a[4] = bad;
        err(&a, "not_creature");
    }
    for bad in ["Run", "Wave", "Jaw"] {
        let mut a = args0;
        a[6] = bad;
        err(&a, "creature_clip");
    }
    for bad in ["NaN", "-0.1", "inf"] {
        let mut a = args0;
        a[8] = bad;
        err(&a, "usage");
    }
    let mut a = args0;
    a[8] = "2.500001";
    err(&a, "creature_time");
    for cut in [1, 3, 5, 7] {
        let mut a = args0.to_vec();
        a.drain(cut..cut + 2);
        err(&a, "usage");
    }
    for pair in [
        ["--commands", "never-read"],
        ["--script", "never-read"],
        ["--preset", "empty"],
        ["--bake-point-bend", "nose"],
        ["--fps", "30"],
        ["--clip", "Walk"],
    ] {
        let mut a = args0.to_vec();
        a.extend(pair);
        err(&a, "usage");
    }
    for extension in ["x", "obj", "gltf", "usda", "stl", "png"] {
        let other = room.at(extension).with_extension(extension);
        err(
            &args(&source, "runner", "Idle", "0", &other),
            "output_format",
        );
        assert!(!other.exists());
    }
    assert!(!out.exists());
    fs::write(&out, b"other writer").unwrap();
    err(&args0, "output_conflict");
    assert_eq!(fs::read(&out).unwrap(), b"other writer");
    fs::remove_file(&out).unwrap();
    fs::hard_link(&source, &out).unwrap();
    err(&args0, "output_conflict");
    assert_eq!(fs::read(&source).unwrap(), original);
    fs::remove_file(&out).unwrap();
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(room.at("absent"), &out).unwrap();
        err(&args0, "output_conflict");
        assert!(fs::symlink_metadata(&out).unwrap().is_symlink());
        assert!(!room.at("absent").exists());
    }
}

#[test]
fn static_pose_before_publish_preserves_concurrent_outputs_and_rechecks_source_bytes() {
    let room = Room::new();
    let source = room.at("source.json");
    let out = room.at("new.glb");
    let before = serde_json::to_vec(&scene()).unwrap();
    fs::write(&source, &before).unwrap();
    let make = |hook: &mut dyn FnMut() -> Result<()>| {
        run_with(&source, "runner", Clip::Idle, 0.875, &out, hook)
    };
    let late = make(&mut || {
        assert!(!out.exists());
        fs::write(&out, b"race writer").unwrap();
        Ok(())
    })
    .unwrap_err();
    assert_eq!(late.code, "output_conflict");
    assert_eq!(fs::read(&out).unwrap(), b"race writer");
    assert_eq!(fs::read(&source).unwrap(), before);
    fs::remove_file(&out).unwrap();
    let late = make(&mut || {
        assert!(!out.exists());
        let mut relative = before.clone();
        let end = relative.len() - 1;
        relative[end] = b' ';
        fs::write(&source, relative).unwrap();
        Ok(())
    })
    .unwrap_err();
    assert_eq!(late.code, "input_changed");
    assert!(!out.exists());
    assert_eq!(fs::read_dir(&room.0).unwrap().count(), 1);
}
