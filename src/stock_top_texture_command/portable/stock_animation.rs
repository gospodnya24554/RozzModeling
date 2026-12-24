//! Recover only a completely verified stock skeletal GLB as a native actor.
#[path = "stock_animation_textured.rs"]
mod textured;

use super::{checked_descriptors, direct_path, has_literal_suffix, usage, LocalLeaf, PinnedInput};
use crate::{
    character_scene, error,
    rig::{Animator, Clip},
    scene::{Material, Scene, MAX_SCENE_BYTES},
    Result, SceneError,
};
use glam::Vec3;
use serde::{
    de::{self, Error as _, SeqAccess, Visitor},
    Deserialize, Deserializer,
};
use serde_json::{json, value::RawValue};
use std::{
    fmt,
    io::{self, BufWriter, Write},
    path::Path,
};

const COMMAND: &str = "import-stock-animation";
const TEXTURED_FLAG: &str = "--stock-top-textured";
const MAX_INPUT_BYTES: usize = 1024 * 1024;
const MAX_JSON_BYTES: usize = 64 * 1024;
const MAX_NODE_HINTS: usize = 256;
const STOCK_SAMPLE_RATE: u32 = 60;

#[derive(Clone, Copy)]
enum Profile {
    Bare,
    Textured,
}

impl Profile {
    fn max_input(self) -> usize {
        match self {
            Self::Bare => MAX_INPUT_BYTES,
            Self::Textured => 28 + MAX_JSON_BYTES + textured::MAX_BIN_BYTES,
        }
    }
}

fn invalid(why: &'static str) -> SceneError {
    error("invalid_stock_glb", "--asset", why)
}

fn unsupported(why: &'static str) -> SceneError {
    error("unsupported_stock_animation", "--asset", why)
}

struct Args<'a> {
    asset: &'a Path,
    out: &'a Path,
    profile: Profile,
}

impl<'a> Args<'a> {
    fn parse(args: &'a [String]) -> Result<Self> {
        // Only a standalone opt-in is consumed; a flag-like filename in the
        // original four arguments retains the original bare error path.
        let (args, profile) = match args {
            [a, b, c, d] => ([a, b, c, d], Profile::Bare),
            [flag, a, b, c, d] if flag == TEXTURED_FLAG => ([a, b, c, d], Profile::Textured),
            [a, b, flag, c, d] if flag == TEXTURED_FLAG => ([a, b, c, d], Profile::Textured),
            [a, b, c, d, flag] if flag == TEXTURED_FLAG => ([a, b, c, d], Profile::Textured),
            _ => {
                return Err(usage(
                    COMMAND,
                    "expected --asset FILE.glb and --out NEW.scene.json",
                ));
            }
        };
        let (mut asset, mut out) = (None, None);
        for [flag, value] in args.as_chunks::<2>().0 {
            let (slot, name, suffix) = match flag.as_str() {
                "--asset" => (&mut asset, "--asset", ".glb"),
                "--out" => (&mut out, "--out", ".scene.json"),
                _ => return Err(usage(COMMAND, "expected only --asset and --out")),
            };
            if slot.is_some() {
                return Err(usage(name, "duplicate option"));
            }
            let path = direct_path(value, name)?;
            if value.starts_with("--") || !has_literal_suffix(path, value, suffix) {
                return Err(usage(
                    name,
                    "expected a direct local path with the required suffix",
                ));
            }
            *slot = Some(path);
        }
        Ok(Self {
            asset: asset.ok_or_else(|| usage("--asset", "provide the local .glb"))?,
            out: out.ok_or_else(|| usage("--out", "provide a new .scene.json"))?,
            profile,
        })
    }
}

fn chunk<'a>(input: &'a [u8], tag: &[u8; 4], max: usize) -> Result<(&'a [u8], &'a [u8])> {
    let (header, bytes) = input
        .split_at_checked(8)
        .ok_or_else(|| invalid("truncated GLB chunk header"))?;
    let len = u32::from_le_bytes(header[..4].try_into().unwrap()) as usize;
    if &header[4..] != tag || len == 0 || !len.is_multiple_of(4) || len > max {
        return Err(invalid("expected bounded aligned JSON then BIN chunks"));
    }
    bytes
        .split_at_checked(len)
        .ok_or_else(|| invalid("truncated GLB chunk"))
}

fn glb_chunks(bytes: &[u8], max_bin: usize) -> Result<(&[u8], &[u8])> {
    let (header, rest) = bytes
        .split_at_checked(12)
        .ok_or_else(|| invalid("truncated GLB header"))?;
    if &header[..8] != b"glTF\x02\0\0\0"
        || u32::from_le_bytes(header[8..].try_into().unwrap()) as usize != bytes.len()
    {
        return Err(invalid("expected a complete binary glTF 2.0 container"));
    }
    let (meta, bin_chunk) = chunk(rest, b"JSON", MAX_JSON_BYTES)?;
    let (bin, tail) = chunk(bin_chunk, b"BIN\0", max_bin)?;
    if !tail.is_empty() {
        return Err(invalid(
            "expected exactly two GLB chunks and no trailing data",
        ));
    }
    Ok((meta, bin))
}

// Read the GLB exporter's decimal lexeme directly, not through an approximate
// intermediate number. Standard f32 parsing preserves signed zero and tiny
// valid material components. Neither this nor any hint authenticates content.
#[derive(Clone, Copy)]
struct ExactF32(f32);

impl<'de> Deserialize<'de> for ExactF32 {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let raw: &RawValue = Deserialize::deserialize(d)?;
        let text = raw.get();
        if text.len() > 32 {
            return Err(D::Error::custom("oversized stock f32 value"));
        }
        let value: f32 = text.parse().map_err(D::Error::custom)?;
        if !value.is_finite() {
            return Err(D::Error::custom("stock f32 value must be finite"));
        }
        Ok(Self(value))
    }
}

#[derive(Deserialize)]
struct Hints<'a> {
    #[serde(borrow)]
    animations: Option<&'a RawValue>,
    #[serde(borrow)]
    materials: Option<&'a RawValue>,
    #[serde(borrow)]
    scenes: Option<&'a RawValue>,
    #[serde(borrow)]
    skins: Option<&'a RawValue>,
    nodes: NodeTail,
}

#[derive(Deserialize)]
struct AnimationHint<'a> {
    #[serde(borrow)]
    name: &'a str,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct MaterialHint {
    pbr_metallic_roughness: PbrHint,
}

impl MaterialHint {
    fn body(self) -> Result<Material> {
        let pbr = self.pbr_metallic_roughness;
        let [r, g, b, alpha] = pbr.base_color_factor.map(|v| v.0);
        if alpha != 1.0 {
            return Err(unsupported("expected a fully opaque bare body material"));
        }
        Ok(Material {
            base_color: Vec3::new(r, g, b),
            roughness: pbr.roughness_factor.0,
            metallic: pbr.metallic_factor.0,
        })
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PbrHint {
    base_color_factor: [ExactF32; 4],
    roughness_factor: ExactF32,
    metallic_factor: ExactF32,
}

#[derive(Deserialize)]
struct SceneHint {
    nodes: [usize; 2],
}

#[derive(Deserialize)]
struct SkinHint {
    skeleton: usize,
}

#[derive(Deserialize)]
struct NodeHint {
    translation: Option<[ExactF32; 3]>,
}

struct NodeTail {
    count: usize,
    translation: Option<[ExactF32; 3]>,
}

impl<'de> Deserialize<'de> for NodeTail {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct Tail;
        impl<'de> Visitor<'de> for Tail {
            type Value = NodeTail;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a bounded stock node array")
            }

            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<NodeTail, A::Error> {
                let mut tail = NodeTail {
                    count: 0,
                    translation: None,
                };
                while let Some(node) = seq.next_element::<NodeHint>()? {
                    if tail.count == MAX_NODE_HINTS {
                        return Err(de::Error::custom("stock node count exceeds the cap"));
                    }
                    tail.count += 1;
                    tail.translation = node.translation;
                }
                Ok(tail)
            }
        }
        d.deserialize_seq(Tail)
    }
}

fn one<'a, T: Deserialize<'a>>(raw: Option<&'a RawValue>, expected: &'static str) -> Result<T> {
    let raw = raw.ok_or_else(|| unsupported(expected))?;
    if !raw.get().starts_with('[') {
        return Err(invalid("expected a stock metadata array"));
    }
    let [member] =
        serde_json::from_str::<[&RawValue; 1]>(raw.get()).map_err(|_| unsupported(expected))?;
    serde_json::from_str(member.get()).map_err(|_| invalid("invalid stock metadata entry"))
}

impl Hints<'_> {
    fn clip(&self) -> Result<Clip> {
        let hint: AnimationHint<'_> = one(self.animations, "expected exactly one stock animation")?;
        match hint.name {
            "Walk" => Ok(Clip::Walk),
            "Run" => Ok(Clip::Run),
            _ => Err(unsupported("only stock Walk and Run are eligible")),
        }
    }

    fn material(&self) -> Result<Material> {
        let hint: MaterialHint = one(self.materials, "expected exactly one bare body material")?;
        hint.body()
    }

    fn origin(&self) -> Result<Vec3> {
        let scene: SceneHint = one(self.scenes, "expected exactly one stock scene")?;
        let skin: SkinHint = one(self.skins, "expected exactly one stock skin")?;
        let [mesh, skeleton] = scene.nodes;
        if mesh != 0 || skeleton != skin.skeleton || skeleton >= self.nodes.count {
            return Err(unsupported("unexpected stock scene and skin roots"));
        }
        if skeleton == 1 {
            // The canonical origin has no placement node. No signed-zero
            // components are recorded in the GLB for this omitted value.
            return Ok(Vec3::ZERO);
        }
        if skeleton != 0 && skeleton == self.nodes.count - 1 {
            let v = self
                .nodes
                .translation
                .ok_or_else(|| invalid("missing placement translation"))?;
            let origin = Vec3::from_array(v.map(|x| x.0));
            if origin != Vec3::ZERO {
                return Ok(origin);
            }
        }
        Err(unsupported("expected the canonical stock placement node"))
    }
}

struct Exact<'a> {
    rest: &'a [u8],
    mismatch: bool,
}

impl Write for Exact<'_> {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if !self.mismatch {
            if let Some(rest) = self.rest.strip_prefix(data) {
                self.rest = rest;
                return Ok(data.len());
            }
            self.mismatch = true;
        }
        Err(io::Error::from(io::ErrorKind::InvalidData))
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct Verified {
    scene: Scene,
    clip: Clip,
    joints: usize,
    compact: usize,
    garment: Option<GarmentReport>,
}

struct GarmentReport {
    width: usize,
    height: usize,
    embedded_bytes: usize,
}

fn exact(
    input: &[u8],
    mismatch: &'static str,
    write: impl FnOnce(&mut Exact<'_>) -> io::Result<()>,
) -> Result<()> {
    let mut comparator = Exact {
        rest: input,
        mismatch: false,
    };
    let written = write(&mut comparator);
    if comparator.mismatch {
        return Err(unsupported(mismatch));
    }
    written.map_err(|why| error("stock_animation_reference", "--asset", why))?;
    if !comparator.rest.is_empty() {
        return Err(unsupported(mismatch));
    }
    Ok(())
}

fn verify(bytes: &[u8]) -> Result<Verified> {
    let (meta, _) = glb_chunks(bytes, MAX_INPUT_BYTES)?;
    let hints: Hints<'_> =
        serde_json::from_slice(meta).map_err(|_| invalid("invalid stock GLB metadata"))?;
    let clip = hints.clip()?;
    let origin = hints.origin()?;
    let material = hints.material()?;

    // No original camera, light, actor ID or surrounding scene is in this
    // package. Reuse the canonical bare actor and studio framing, not a floor.
    let mut scene = character_scene();
    scene.objects.truncate(1);
    scene.objects[0].position = origin;
    scene.objects[0].material = material;
    // Validate the actual imported values before deriving a camera from them.
    scene.validate()?;
    scene.camera.eye += origin;
    scene.camera.target += origin;
    scene.validate()?;
    let compact = scene.compact_save_size()?;

    let animator = Animator::new(&scene.objects[0])?;
    exact(
        bytes,
        "file does not exactly match the bare stock 60 Hz sampling profile",
        |out| animator.write_clip_glb(clip, STOCK_SAMPLE_RATE, out),
    )?;
    Ok(Verified {
        scene,
        clip,
        joints: animator.joint_count(),
        compact,
        garment: None,
    })
}

pub(super) fn run(args: &[String]) -> Result<String> {
    run_with(args, || Ok(()))
}

fn run_with(args: &[String], before_link: impl FnOnce() -> Result<()>) -> Result<String> {
    let args = Args::parse(args)?;
    let destination = LocalLeaf::pin(args.out, "--out")?;
    destination.check_new()?;
    let descriptors = checked_descriptors("stock_animation_descriptor_support", COMMAND)?;
    let source = LocalLeaf::pin(args.asset, "--asset")?;
    let PinnedInput { bytes, file, stamp } =
        source.read_pinned(&descriptors, args.profile.max_input())?;
    let input_bytes = bytes.len();
    let Verified {
        scene,
        clip,
        joints,
        compact,
        garment,
    } = match args.profile {
        Profile::Bare => verify(&bytes)?,
        Profile::Textured => textured::verify(&bytes)?,
    };
    drop(bytes);

    let newline = compact < MAX_SCENE_BYTES;
    let output_bytes = compact + usize::from(newline);
    destination.publish_with(
        &descriptors,
        |staged| {
            let mut writer = BufWriter::new(staged);
            serde_json::to_writer(&mut writer, &scene).map_err(|why| {
                let code = if why.is_io() {
                    "output_io"
                } else {
                    "output_json"
                };
                error(code, "--out", why)
            })?;
            let io = |why| error("output_io", "--out", why);
            if newline {
                writer.write_all(b"\n").map_err(io)?;
            }
            writer.flush().map_err(io)?;
            Ok(output_bytes)
        },
        || {
            before_link()?;
            source
                .verify_snapshot(&file, stamp, input_bytes)
                .map_err(|_| source.changed())
        },
    )?;
    let mut receipt = json!({
        "ok": true, "command": COMMAND, "scope": "canonical_stock_human",
        "actor": scene.objects[0].id, "clip": clip.name(),
        "matches_stock_60_profile": true, "sampled_tracks_saved": false,
        "joints": joints, "key_count": clip.key_count(STOCK_SAMPLE_RATE),
        "out": args.out, "output_bytes": output_bytes,
    });
    if let Some(garment) = garment {
        receipt["scope"] = json!("canonical_stock_human_textured_top");
        receipt["garment"] = json!({
            "profile": "stock_athletic_top_v1",
            "vertices": crate::stock_garment::TEXTURED_VERTICES,
            "triangles": crate::stock_garment::TRIANGLES,
            "alpha_mode": "OPAQUE",
            "texture": {
                "chart": "stock_athletic_top_uv_v1",
                "width": garment.width, "height": garment.height,
                "embedded_bytes": garment.embedded_bytes,
            },
        });
    }
    Ok(receipt.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        fs,
        path::PathBuf,
        time::{SystemTime, UNIX_EPOCH},
    };

    struct Scratch(PathBuf);
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn stock_animation_publication_rechecks_source_and_keeps_late_destination() {
        check_publication(Profile::Bare);
        check_publication(Profile::Textured);
    }

    fn check_publication(profile: Profile) {
        let tag = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let scratch = Scratch(
            std::env::temp_dir().join(format!("rozz-import-stock-{}-{tag}", std::process::id())),
        );
        fs::create_dir(&scratch.0).unwrap();
        let asset = scratch.0.join("source.glb");
        let out = scratch.0.join("restored.scene.json");
        let mut args = [
            "--asset",
            asset.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
        ]
        .map(str::to_owned)
        .to_vec();
        let preset = character_scene();
        let animator = Animator::new(&preset.objects[0]).unwrap();
        let mut glb = Vec::new();
        match profile {
            Profile::Bare => animator.write_clip_glb(Clip::Walk, 60, &mut glb).unwrap(),
            Profile::Textured => {
                args.push(TEXTURED_FLAG.to_owned());
                let top = crate::stock_garment::stock().unwrap();
                let png = include_bytes!("../../../examples/stock-top-pattern-64.png");
                let payload =
                    crate::stock_garment::TexturedTop::new(top, png, Vec3::new(0.25, 0.5, -0.0))
                        .unwrap();
                animator
                    .prepare_stock_textured_top_glb(Clip::Walk, top, payload)
                    .unwrap()
                    .write(&mut glb)
                    .unwrap();
            }
        }
        fs::write(&asset, &glb).unwrap();

        let competing = b"private fixture changed by another writer";
        #[cfg(target_os = "linux")]
        {
            let why = run_with(&args, || {
                fs::write(&asset, competing).unwrap();
                Ok(())
            })
            .unwrap_err();
            assert_eq!((why.code, why.path.as_str()), ("input_changed", "--asset"));
            assert_eq!(fs::read(&asset).unwrap(), competing);
            assert!(!out.exists());
            assert_eq!(fs::read_dir(&scratch.0).unwrap().count(), 1);
        }

        #[cfg(target_os = "windows")]
        {
            let why = run_with(&args, || {
                // A genuine source handle is still live at this point; no
                // pathname writer or deleter can change its held snapshot.
                let denied = fs::OpenOptions::new().write(true).open(&asset).unwrap_err();
                assert_eq!(denied.raw_os_error(), Some(32)); // ERROR_SHARING_VIOLATION.
                assert!(fs::remove_file(&asset).is_err());
                // Force this attempt to stop before the new-only rename.
                Err(error(
                    "test_only_stop",
                    "--out",
                    "stop just before publication",
                ))
            })
            .unwrap_err();
            assert_eq!(why.code, "test_only_stop");
            assert_eq!(fs::read(&asset).unwrap(), glb);
            assert!(!out.exists());
            assert_eq!(fs::read_dir(&scratch.0).unwrap().count(), 1);
        }

        fs::write(&asset, &glb).unwrap();
        let why = run_with(&args, || {
            fs::write(&out, competing).unwrap();
            Ok(())
        })
        .unwrap_err();
        assert_eq!(why.code, "output_conflict");
        assert_eq!(fs::read(&asset).unwrap(), glb);
        assert_eq!(fs::read(&out).unwrap(), competing);
        assert_eq!(fs::read_dir(&scratch.0).unwrap().count(), 2);
    }
}
