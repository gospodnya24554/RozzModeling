#![cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
//! Export both real clips via the public CLI, starting from a committed PNG import.
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

const PNG: &[u8] = include_bytes!("../examples/stock-top-detail-256.png");
const SOURCE: &[u8] = include_bytes!("../examples/human-stock-top.scene.json");
const ATLAS: &[u8] = include_bytes!("../assets/stock-athletic-top.rzu");
const CANONICAL: &[u8] = include_bytes!("../assets/stock-athletic-top.rzv");
const INPUT: &str = "painted.scene.json";
const ACTOR: &str = "adult_manikin";
const FLAG: &str = "--stock-top-textured";
const OLD_FLAG: &str = "--stock-athletic-top";
const TINT: [f32; 3] = [0.3125, 0.53125, 0.6875];
const ROWS: usize = 1158;
const CANONICAL_ROWS: usize = 1118;
const CORNERS: usize = 2060 * 3;
const UV_START: usize = 24;
const ALIAS_START: usize = UV_START + 8 * ROWS;
const INDEX_START: usize = ALIAS_START + 2 * (ROWS - CANONICAL_ROWS);

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let room = std::env::temp_dir().join(format!(
            "rozz-textured-glb-{}-{stamp}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&room).unwrap();
        Self(room)
    }

    fn write(&self, name: &str, data: impl AsRef<[u8]>) {
        fs::write(self.0.join(name), data).unwrap();
    }

    fn bytes(&self, name: &str) -> Vec<u8> {
        fs::read(self.0.join(name)).unwrap()
    }

    fn run(&self, args: &[&str], out: &str) -> Output {
        Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
            .current_dir(&self.0)
            .env_remove("DISPLAY")
            .env_remove("WAYLAND_DISPLAY")
            .env_remove("WAYLAND_SOCKET")
            .args(args)
            .args(["--out", out])
            .output()
            .unwrap()
    }

    fn ok(&self, args: &[&str], out: &str) -> Value {
        let result = self.run(args, out);
        assert!(
            result.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        let report: Value = serde_json::from_slice(&result.stdout).unwrap();
        assert_eq!(report["ok"], true);
        report
    }

    fn refuses(&self, args: &[&str], suffix: &str, code: &str, path: Option<&str>) {
        let prior = format!("prior{suffix}");
        let absent = format!("absent{suffix}");
        let sentinel = b"verified earlier GLB";
        self.write(&prior, sentinel);
        let file_count = fs::read_dir(&self.0).unwrap().count();
        for out in [&prior, &absent] {
            let result = self.run(args, out);
            assert_eq!(result.status.code(), Some(1), "{args:?}: {result:?}");
            assert!(result.stdout.is_empty(), "{args:?}: {result:?}");
            let reply: Value = serde_json::from_slice(&result.stderr).unwrap();
            assert_eq!(reply["ok"], false);
            assert_eq!(reply["error"]["code"], code, "{args:?}: {reply}");
            if let Some(path) = path {
                assert_eq!(reply["error"]["path"], path, "{args:?}: {reply}");
            }
            assert_eq!(self.bytes(&prior), sentinel);
            assert!(!self.0.join(&absent).exists());
            assert_eq!(fs::read_dir(&self.0).unwrap().count(), file_count);
        }
        fs::remove_file(self.0.join(prior)).unwrap();
    }

    fn import_top(&self) {
        let mut scene: Value = serde_json::from_slice(SOURCE).unwrap();
        // Force a non-default tint so a writer that hardcodes the legacy
        // garment color cannot pass merely by loading the example as-is.
        scene["stock_athletic_top"]["base_color"] = json!(TINT);
        self.write("top-only.json", scene.to_string());
        scene.as_object_mut().unwrap().remove("stock_athletic_top");
        self.write("bare.json", scene.to_string());
        self.write("atlas.png", PNG);
        let report = self.ok(
            &[
                "stock-top-texture",
                "--scene",
                "top-only.json",
                "--png",
                "atlas.png",
            ],
            INPUT,
        );
        assert_eq!(report["width"], 256);
        assert_eq!(report["height"], 256);
        assert_eq!(self.bytes("atlas.png"), PNG);
        fs::remove_file(self.0.join("atlas.png")).unwrap();
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn args<'a>(scene: &'a str, actor: &'a str, clip: &'a str) -> [&'a str; 9] {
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
    ]
}

fn glb(bytes: &[u8]) -> (Value, &[u8]) {
    let word = |at| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
    assert_eq!(&bytes[..4], b"glTF");
    assert_eq!(word(4), 2);
    assert_eq!(word(8), bytes.len());
    let json_end = 20 + word(12);
    assert_eq!(&bytes[16..20], b"JSON");
    assert_eq!(&bytes[json_end + 4..json_end + 8], b"BIN\0");
    let bin = &bytes[json_end + 8..];
    assert_eq!(word(json_end), bin.len());
    assert_eq!(bin.len() % 4, 0);
    let doc: Value = serde_json::from_slice(&bytes[20..json_end]).unwrap();
    let buffers = doc["buffers"].as_array().unwrap();
    assert_eq!(buffers.len(), 1);
    assert!(buffers[0].get("uri").is_none());
    assert!(bin.len() - number(&buffers[0]["byteLength"]) < 4);
    (doc, bin)
}

fn number(x: &Value) -> usize {
    usize::try_from(x.as_u64().unwrap()).unwrap()
}

fn view_bytes<'a>(view: &Value, bin: &'a [u8]) -> &'a [u8] {
    assert_eq!(view["buffer"], 0);
    let offset = view.get("byteOffset").map_or(0, number);
    assert_eq!(offset % 4, 0);
    &bin[offset..offset + number(&view["byteLength"])]
}

fn accessor_row<'a>(
    doc: &Value,
    bin: &'a [u8],
    accessor: &Value,
    row: usize,
    width: usize,
) -> &'a [u8] {
    assert!(row < number(&accessor["count"]));
    let view = &doc["bufferViews"][number(&accessor["bufferView"])];
    let offset = accessor.get("byteOffset").map_or(0, number);
    let stride = view.get("byteStride").map_or(width, number);
    let start = offset + stride * row;
    &view_bytes(view, bin)[start..start + width]
}

#[test]
fn textured_walk_and_run_are_self_contained_and_share_the_unchanged_body_skin_and_keys() {
    let x = Scratch::new();
    x.import_top();
    let committed = x.bytes(INPUT);
    let bare_source = x.bytes("bare.json");
    let top_source = x.bytes("top-only.json");
    for (clip, name, keys, seconds) in [("walk", "Walk", 70, 1.14f32), ("run", "Run", 47, 0.76f32)]
    {
        let source = args("bare.json", ACTOR, clip);
        x.ok(&source, "ordinary.glb");
        let old = x.ok(&[source.as_slice(), &[OLD_FLAG]].concat(), "solid-top.glb");
        assert_eq!(old["scope"], "stock_athletic_top_glb");
        assert_eq!(old["garment"]["vertices"], CANONICAL_ROWS);
        let source = args(INPUT, ACTOR, clip);
        let report = x.ok(&[source.as_slice(), &[FLAG]].concat(), "textured.glb");
        for (field, expected) in [("keys", keys), ("fps", 60), ("joints", 163)] {
            assert_eq!(report[field], expected);
        }
        assert_eq!(report["scope"], "stock_athletic_top_textured_glb");
        assert_eq!(report["clip"], name);
        assert_eq!(report["actor"], ACTOR);
        assert_eq!(report["garment"]["vertices"], ROWS);
        assert_eq!(report["garment"]["triangles"], 2060);
        assert_eq!(report["garment"]["alpha_mode"], "OPAQUE");
        let map = &report["garment"]["texture"];
        assert_eq!(map["chart"], "stock_athletic_top_uv_v1");
        assert_eq!(map["width"], 256);
        assert_eq!(map["height"], 256);
        assert_eq!(map["embedded_bytes"], PNG.len());

        let bare = x.bytes("ordinary.glb");
        let old = x.bytes("solid-top.glb");
        let new = x.bytes("textured.glb");
        let (bare, bare_bin) = glb(&bare);
        let (old, old_bin) = glb(&old);
        let (d, bin) = glb(&new);
        for key in ["scenes", "nodes", "skins", "animations"] {
            assert_eq!(d[key], bare[key]);
            assert_eq!(old[key], bare[key]);
        }
        for key in ["accessors", "bufferViews"] {
            let legacy = bare[key].as_array().unwrap();
            assert_eq!(&d[key].as_array().unwrap()[..legacy.len()], legacy);
        }
        assert_eq!(&old_bin[..bare_bin.len()], bare_bin);
        assert_eq!(&old_bin[bare_bin.len()..], &CANONICAL[16..]);
        assert_eq!(&bin[..bare_bin.len()], bare_bin);
        for key in ["images", "textures", "samplers"] {
            assert!(old.get(key).is_none());
            assert_eq!(d[key].as_array().unwrap().len(), 1);
        }
        assert!(old["meshes"][0]["primitives"][1]["attributes"]
            .get("TEXCOORD_0")
            .is_none());

        assert_eq!(d["skins"].as_array().unwrap().len(), 1);
        assert_eq!(d["skins"][0]["joints"].as_array().unwrap().len(), 163);
        assert_eq!(d["nodes"][0]["skin"], 0);
        assert_eq!(d["nodes"][0]["mesh"], 0);
        let tracks = d["animations"][0]["samplers"].as_array().unwrap();
        assert!(!tracks.is_empty());
        let time = &tracks[0]["input"];
        for s in tracks {
            assert_eq!(&s["input"], time);
            assert_eq!(d["accessors"][number(&s["output"])]["count"], keys);
        }
        let time = &d["accessors"][number(time)];
        assert_eq!(time["count"], keys);
        let t = |i| f32::from_le_bytes(accessor_row(&d, bin, time, i, 4).try_into().unwrap());
        assert_eq!(t(0), 0.);
        assert_eq!(t(keys - 1), seconds);
        assert!((1..keys).all(|i| t(i - 1) < t(i)));

        assert_eq!(d["meshes"].as_array().unwrap().len(), 1);
        let parts = d["meshes"][0]["primitives"].as_array().unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0], bare["meshes"][0]["primitives"][0]);
        assert!(parts[0]["attributes"].get("TEXCOORD_0").is_none());
        assert_eq!(d["materials"].as_array().unwrap().len(), 2);
        assert_eq!(d["materials"][0], bare["materials"][0]);
        assert!(d["materials"][0]["pbrMetallicRoughness"]
            .get("baseColorTexture")
            .is_none());
        assert_eq!(parts[1]["mode"], 4);
        assert_eq!(parts[1]["material"], 1);
        let m = &d["materials"][1];
        assert_eq!(m["alphaMode"], "OPAQUE");
        assert!(m.get("alphaCutoff").is_none());
        let pbr = &m["pbrMetallicRoughness"];
        assert_eq!(
            pbr["baseColorFactor"],
            json!([TINT[0], TINT[1], TINT[2], 1.])
        );
        let binding = &pbr["baseColorTexture"];
        assert_eq!(binding["index"], 0);
        assert_eq!(binding.get("texCoord").map_or(0, number), 0);
        assert_eq!(d["textures"][0]["source"], 0);
        assert_eq!(d["textures"][0]["sampler"], 0);
        let s = &d["samplers"][0];
        for key in ["minFilter", "magFilter"] {
            assert_eq!(s[key], 9728); // NEAREST, no mip sampling
        }
        for key in ["wrapS", "wrapT"] {
            assert_eq!(s[key], 10497); // REPEAT, not an implicit/clamp default
        }
        let image = &d["images"][0];
        assert!(image.get("uri").is_none());
        assert_eq!(image["mimeType"], "image/png");
        let image_view = &d["bufferViews"][number(&image["bufferView"])];
        assert_eq!(view_bytes(image_view, bin), PNG);

        let attr = |name| &d["accessors"][number(&parts[1]["attributes"][name])];
        let uv = attr("TEXCOORD_0");
        assert_eq!(uv["count"], ROWS);
        assert_eq!(uv["componentType"], 5126);
        assert_eq!(uv["type"], "VEC2");
        for (i, expected) in ATLAS[UV_START..ALIAS_START]
            .as_chunks::<8>()
            .0
            .iter()
            .enumerate()
        {
            assert_eq!(accessor_row(&d, bin, uv, i, 8), expected, "UV row {i}");
        }
        for (field, width) in [
            ("POSITION", 12),
            ("NORMAL", 12),
            ("JOINTS_0", 4),
            ("WEIGHTS_0", 16),
        ] {
            let a = attr(field);
            assert_eq!(a["count"], ROWS);
            for (i, alias) in ATLAS[ALIAS_START..INDEX_START]
                .as_chunks::<2>()
                .0
                .iter()
                .enumerate()
            {
                let canonical = u16::from_le_bytes(*alias) as usize;
                assert_eq!(
                    accessor_row(&d, bin, a, CANONICAL_ROWS + i, width),
                    accessor_row(&d, bin, a, canonical, width)
                );
            }
        }
        let indices = &d["accessors"][number(&parts[1]["indices"])];
        assert_eq!(indices["count"], CORNERS);
        assert_eq!(indices["componentType"], 5123);
        for (i, corner) in ATLAS[INDEX_START..].as_chunks::<2>().0.iter().enumerate() {
            assert_eq!(accessor_row(&d, bin, indices, i, 2), corner);
        }
    }
    assert_eq!(x.bytes(INPUT), committed);
    assert_eq!(x.bytes("bare.json"), bare_source);
    assert_eq!(x.bytes("top-only.json"), top_source);
    assert_eq!(fs::read_dir(&x.0).unwrap().count(), 6);
}

#[test]
fn invalid_textured_profiles_and_legacy_routes_leave_destinations_untouched() {
    let x = Scratch::new();
    x.import_top();
    let committed = x.bytes(INPUT);
    let mut broken: Value = serde_json::from_slice(&committed).unwrap();
    let mut corrupt = PNG.to_vec();
    *corrupt.last_mut().unwrap() ^= 1;
    broken["stock_athletic_top"]["texture"]["png"] = json!(STANDARD.encode(corrupt));
    x.write("bad-png.json", broken.to_string());
    let bad = x.bytes("bad-png.json");
    for (source, actor, code, path) in [
        ("bare.json", ACTOR, "stock_top_owner", "stock_athletic_top"),
        (
            "top-only.json",
            ACTOR,
            "stock_top_texture_required",
            "stock_athletic_top.texture",
        ),
        (
            INPUT,
            "studio_ground",
            "stock_top_owner",
            "stock_athletic_top.actor",
        ),
        (
            "bad-png.json",
            ACTOR,
            "invalid_stock_top_texture",
            "stock_athletic_top.texture.png",
        ),
    ] {
        x.refuses(
            &[args(source, actor, "walk").as_slice(), &[FLAG]].concat(),
            ".glb",
            code,
            Some(path),
        );
    }
    let source = args(INPUT, ACTOR, "walk");
    let mut fps = source;
    fps[8] = "59";
    for options in [
        [fps.as_slice(), &[FLAG]].concat(),
        [args(INPUT, ACTOR, "wave").as_slice(), &[FLAG]].concat(),
        [&source[..3], &source[5..], &[FLAG]].concat(),
    ] {
        x.refuses(&options, ".glb", "stock_garment_profile", Some(FLAG));
    }
    x.refuses(
        &[source.as_slice(), &[FLAG, OLD_FLAG]].concat(),
        ".glb",
        "stock_garment_profile",
        None,
    );
    x.refuses(
        &[source.as_slice(), &[FLAG]].concat(),
        ".gltf",
        "output_format",
        Some("--out"),
    );
    for legacy in [source.to_vec(), [source.as_slice(), &[OLD_FLAG]].concat()] {
        x.refuses(
            &legacy,
            ".glb",
            "stock_top_editor_required",
            Some("stock_athletic_top"),
        );
    }
    assert_eq!(x.bytes(INPUT), committed);
    assert_eq!(x.bytes("bad-png.json"), bad);
}
