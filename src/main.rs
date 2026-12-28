mod ai_bridge;
mod asset_project;
mod character;
mod character_generator;
mod creature;
mod creature_pose_asset;
mod custom_joint_cli;
mod decal_overlay;
mod dense_io;
mod dense_sculpt;
#[cfg(all(
    feature = "desktop",
    feature = "gpu",
    any(windows, target_os = "linux")
))]
mod dense_window;
#[cfg(feature = "desktop")]
mod desktop;
mod detail_cli;
mod env_hdri;
mod geo_pack;
mod glb;
mod glb_anim;
#[cfg(feature = "gpu")]
mod gpu;
#[cfg(feature = "gpu")]
mod gpu_entry;
mod gpu_mega_cull;
mod gpu_surface_command;
mod height_atlas;
mod import;
mod indexed_tiles;
mod ktx2;
mod ktx2_embedded;
mod mcp;
#[cfg(all(feature = "desktop", test))]
mod native_open_counts;
mod obj;
mod output;
mod pbr_cli;
mod physics_cli;
mod planar_uv0;
mod ply;
mod ply_pieces;
mod quality;
#[cfg(feature = "gpu")]
mod radiance;
mod remesh_cli;
mod render;
mod rig;
#[cfg(feature = "gpu")]
mod rt_driver;
mod runtime_cli;
mod scene;
mod scene_versions;
mod script;
mod sculpt_bake;
mod splash;
mod stl;
mod stock_garment;
mod stock_garment_route;
mod stock_top_texture_command;
#[cfg(any(feature = "desktop", test))]
mod stream;
mod tangent_normal;
mod tex_pack;
mod texture;
#[cfg(all(
    test,
    feature = "desktop",
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
mod texture_base_color_depth_tests;
mod texture_convert;
#[cfg(all(
    test,
    feature = "desktop",
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
mod texture_metallic_roughness_depth_tests;
#[cfg(all(
    test,
    feature = "desktop",
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
mod texture_normal_depth_tests;
mod texture_png;
mod trace;
mod trace_authored_normals_command;
mod trace_medium;
#[cfg(test)]
mod trace_owner_tests;
mod trace_progressive_command;
mod usda;
mod virtual_geo;
mod world_chunk_edit;

use glam::Vec3;
use scene::{Generated, Scene, SceneError, MAX_COMMAND_BYTES, MAX_SCENE_BYTES};
use serde_json::{json, Value};
use std::{
    collections::BTreeSet,
    env,
    fmt::Display,
    fs::{self, File},
    io::{self, BufWriter, Read, Write},
    path::Path,
    process::ExitCode,
    time::{Duration, Instant},
};

const RECOVERY_DIR_FLAG: &str = "--recovery-dir";

const HELP: &str = r#"RozzModeling | 3D modeling, editing and rendering

  rozzmodeling [window] [INPUT]                     Open the scene editor
      GPU-capable builds try the native Surface in this window; otherwise use CPU.
  rozzmodeling window --scene FILE.json --editor-bridge [--editor-loopback] [--editor-project-copy SIBLING.json]
  rozzmodeling window --scene FILE.rzassets --asset-page N --editor-bridge
      Private local MCP; optional authenticated loopback REST/WebSocket.
  rozzmodeling window --asset FILE.glb              Open one supported static GLB as an unsaved project
  rozzmodeling window --scene FILE.json --asset FILE.glb
                                                   Merge one static GLB as an undoable edit in an unsaved copy
  rozzmodeling window-gpu --scene FILE.json [SIZE]  Read-only native GPU viewport (Windows/Linux X11)
       Optional --frames N --warmup N: report native queue-present timing, not physical scanout
  rozzmodeling window --rig-asset FILE.glb --clip NAME
                                                   Read-only Linux X11 authored clip viewer
  rozzmodeling window --scene FILE --recovery-dir EXISTING_LOCAL_DIR
                                                   Write a separate recovery copy of accepted edits while idle
  rozzmodeling window --scene FILE --stock-top-reload-png FILE.png
                                                   F8: reload this PNG onto the selected textured stock top
                                                   (64-bit Linux x86_64 X11; save the edit separately)
  rozzmodeling window --scene FILE --base-color-reload-png FILE.png
                                                   F8: reload one PNG on the selected static OPAQUE mesh
                                                   (64-bit Linux x86_64 X11; save the edit separately)
  rozzmodeling window --scene FILE --base-color-reload-map FILE.json
                                                   F8: read only the selected static OPAQUE mesh's mapped PNG
                                                   (64-bit Linux x86_64 X11; save the edit separately)
  Add --base-color-attach to either base-color F8 mode to attach only a first OPAQUE PNG
                                                   to an unpainted static mesh with authored UV0/normals
  rozzmodeling demo [--preset island|studio|human|empty] --out FILE
  rozzmodeling inspect [INPUT]                      Inspect scene and geometry
  rozzmodeling inspect-rig [--scene FILE | --preset human] [--actor ID]
                                                    Read joint bind metadata, no writes
  rozzmodeling pick-rig-surface [--scene FILE | --preset human] [--actor ID]
                     --origin X,Y,Z --direction X,Y,Z  Locate one unbent local surface point
  rozzmodeling apply [INPUT] --out FILE             Save JSON/script edits
  rozzmodeling compile --script FILE --out FILE     Compile .rozz to JSON commands
  rozzmodeling export-ktx2 --in FILE.png --out NEW.ktx2 [--linear]
                                                   Export RGBA8 Khronos KTX 2.0 texture
  rozzmodeling import-ktx2 --in FILE.ktx2 --out NEW.png
                                                   Decode uncompressed RGBA8 KTX 2.0 to PNG
  rozzmodeling gen-pbr --preset brick|stone|oak|sand|brushed_bronze|scales [--size 64..=1024] [--seed N] [--ktx2] --out-dir DIR
                                                   Generate seamless procedural PBR albedo, normal, and glTF ORM maps
  rozzmodeling apply-decal --scene IN.json --object ID --decal PNG [--u 0.5] [--v 0.5] [--scale 0.25] [--rot 0] [--opacity 0.9] [--blend multiply|normal|screen] [--tint R,G,B] [--roughness-shift S] [--white-to-alpha] --out OUT.json
                                                   Composite a tattoo/scar/emblem PNG overlay onto an object base-color map (preserves normal maps)
  rozzmodeling inspect-glb --asset FILE.glb
                                                   Inspect skeleton, joints, animations, morph targets, and materials inside a .glb
  rozzmodeling rt-info                             Enumerate DX12 and Vulkan ray query support
  rozzmodeling trace-gi [--scene FILE.json] [--backend auto|vulkan|dx12|software] [--samples N] --out NEW.png
  rozzmodeling window-gi [--scene FILE.json] [--backend auto|vulkan|dx12|software] [--out NEW.png]
  rozzmodeling sculpt|sculpt-batch [--mesh FILE.ply|FILE.obj | --sphere 8..2048 | --scene FILE.json [--object ID]] [--subdiv 0..8] [--strokes FILE.json] --out NEW.ply
  rozzmodeling render-detail [--mesh FILE.ply | --store FILE.rzvg | --sphere N] --out NEW.png
  rozzmodeling pack-virtual [--mesh FILE.ply|FILE.obj | --sphere N | --scene FILE.json [--object ID]] --out NEW.rzvg
  rozzmodeling inspect-virtual|window-virtual --store FILE.rzvg [--cache-mib 64] [--error-px 2]
  rozzmodeling remesh --scene FILE.json --object ID [--smooth 0..=16] [--subdiv 0..=2] --out NEW.json
                                                   Apply Loop subdivision + Taubin fairing to one object
  rozzmodeling snapshot --scene FILE.json --dir DIR [--label NAME]
                                                   Save immutable versioned project snapshot + versions.json
  rozzmodeling chunk-edit --log FILE.json [--cx X --cz Z --height H] [--material TAG] [--undo]
                                                   Edit/undo non-destructive RZWORLD1 chunk overlay log
  rozzmodeling random-human [--seed N] [--count 1..=8] [--id PREFIX] --out NEW.scene.json
                                                   Generate distinct procedural humans with unique skulls/faces/bodies
  rozzmodeling add-joint --scene FILE.json --object ID --id JOINT --point X,Y,Z [--parent auto|BONE] [--radius M] [--axis x|y|z] [--angle DEG] --out NEW.json
                                                   Attach a universal weighted custom joint at any local point on a human
  rozzmodeling project-planar-uv0 --scene FILE.json --object ID --out NEW.scene.json
                                                   Project UV0 for one unpainted direct planar mesh
  rozzmodeling auto-uv0 --scene FILE.json --object ID --out NEW.scene.json
                                                   Build an atlas for one direct static mesh
  rozzmodeling asset-project build-world (--scene ISLAND.json | --heightfield GRID.json) --out NEW.rzworld
  rozzmodeling window --scene LAND.rzworld           Camera-centered adjacent chunk streaming (WASD)
  rozzmodeling asset-project stream-world --store LAND.rzworld --at X,Z [--at X,Z ...] [--edits EDITS.json]
  rozzmodeling asset-project (pack | info | probe | extract | replace) ...
                                                   External seekable asset project; see docs/asset-project.md
  render, trace, inspect, window --scene FILE.rzassets [--asset-page N]
                                                   Work on one bounded page (default 0); existing render pipeline
  rozzmodeling import --asset FILE [INPUT] --out FILE   GLB, self-contained glTF, OBJ, PLY, ASCII/binary STL or geometry-only .usda → scene JSON
  rozzmodeling import --asset FILE.glb --preserve-vertex-colors --out NEW.scene.json
                                                   Preserve indexed static FLOAT RGB; CPU raster, no textures
  rozzmodeling import --asset FILE.glb --preserve-double-sided --out NEW.scene.json
                                                   Preserve doubleSided:true scalar OPAQUE or one OPAQUE/MASK UV0 base PNG for CPU raster;
                                                   also pass --preserve-vertex-colors if COLOR_0 exists
  rozzmodeling import --asset FILE.glb|FILE.gltf --preserve-linear-base-color --out NEW.json  (OPAQUE UV0 LINEAR/REPEAT)
  rozzmodeling import --asset FILE.glb --bake-base-color-uv-transform [INPUT] --out FILE
                                                       Flatten a supported base-color UV0 transform into scene UVs
  rozzmodeling import-stock-animation --asset FILE.glb --out NEW.scene.json
                                                   Reopen an exact bare stock Human Walk/Run package as
                                                   a native actor (Linux x86_64 or Windows x64 local NTFS)
  rozzmodeling import-stock-animation --asset FILE.glb --out NEW.scene.json --stock-top-textured
                                                   Reopen an exact stock Human with its embedded shirt PNG
                                                   at the origin (Linux x86_64 or Windows x64 local NTFS)
  rozzmodeling import-skeletal-snapshot --asset FILE.glb --key N --out NEW.scene.json
                                                   Save one authored rigid-skin key as a static mesh
                                                   (Linux x86_64 or Windows x64 local NTFS; no saved rig/animation)
  rozzmodeling import-skeletal-snapshot --blend-two-weights --asset FILE.glb --key N --out NEW.scene.json
                                                   Allow up to two normalized influences per vertex
                                                   with the same static snapshot bounds
  rozzmodeling import-external-rig --asset FILE.glb [--blend-four-weights] --out NEW.rig.scene.json
                                                   Preserve an admitted external rig and one or two authored clips
                                                   Explicitly allow three or four authored weights
  rozzmodeling place-external-actor (--asset FILE.glb | --actor-project FILE.rzactor) --translate X,Y,Z --out NEW.rzactor
                                                   Set one embedded Walk/Run actor world translation (Linux x86_64)
  rozzmodeling extract-external-actor --actor-project FILE.rzactor --out NEW.glb
                                                   Extract unchanged GLB; world translation is not baked
  rozzmodeling pose-external-actor --actor-project FILE.rzactor --clip Walk|Run --key N
                     --joint-z NAME=ANGLE [--joint-z NAME=ANGLE] [--replace-selection] --out NEW.rzactor
                                                   Save one exact authored arm pose, not animation
                     Legacy single-joint form: --joint NAME --local-z-deg ANGLE
  rozzmodeling pose-external-actor --actor-project FILE.rzactor --clear --out NEW.rzactor
  rozzmodeling render-external-actor-pose --actor-project FILE.rzactor --clip Walk|Run --key N --width W --height H --out NEW.png
  rozzmodeling sample-external-rig --scene FILE.rig.scene.json [--clip NAME] (--key N | --time T) --out NEW.scene.json
                                                   Save an editable static sample from that project
  rozzmodeling export-external-rig --scene FILE.rig.scene.json --out NEW.glb
                                                   Extract the original embedded GLB without its source file
                                                   These three rig project commands use new output files; Windows x64 requires fixed local NTFS.
  rozzmodeling play-external-rig --scene FILE.rig.scene.json [--clip NAME] --fps N --width W --height H --out NEW.png
  rozzmodeling play-external-rig --asset FILE.glb --clip NAME --fps N --width W --height H --out NEW.png
  rozzmodeling play-external-rig --actor-project FILE.rzactor --clip Walk|Run --fps N --width W --height H --out NEW.png
                                                   Render one bounded animated PNG (Linux x86_64)
                                                   Direct --asset also supports Windows x64 local NTFS
                                                   Use the exact clip name for --asset
  rozzmodeling render-person-place --asset BO_TRAVEL.glb --scene SHOT.json --height-atlas MAP.rzhf --out NEW.png
                                                   Render the bounded Bo Walk shot at 24 fps (Linux x86_64)
  rozzmodeling render-person-place --asset BO_TRAVEL.glb --interior-shot ROOMSHOT.json --out NEW.png
                                                   Render the bounded indoor Bo Walk without a height atlas
  rozzmodeling texture-convert --asset FILE.ktx2 --out FILE.png [--mip N]
                                                   Extract one authored RGBA8 sRGB mip
  rozzmodeling texture-convert --asset FILE.png --out FILE.ktx2
                                                   Pack one sRGB RGB8/RGBA8 PNG level
  rozzmodeling stock-top-texture --scene FILE --png FILE --out NEW.scene.json
                                                   Embed one opaque sRGB stock top PNG (64x64, 128x128 or 256x256)
                                                   in a new project (Linux x64; Windows x64 direct local NTFS)
  rozzmodeling texture-base-color --scene FILE.json --object ID --png FILE.png --out NEW.json
                                                   Embed one opaque base-color PNG for a static UV0 mesh
                                                   into a new project (Linux x64; Windows x64 on direct local NTFS)
  rozzmodeling texture-metallic-roughness --scene FILE.json --object ID --png FILE.png --out NEW.json
                                                   Embed one linear G/B material data PNG for an opaque
                                                   static UV0 mesh (Linux x64; Windows x64 on direct local NTFS)
  rozzmodeling texture-normal --scene FILE.json --object ID --png FILE.png --out NEW.json
                                                   Replace one authored OPAQUE normal-map PNG (linear RGB)
                                                   in a new project (Linux x64; Windows x64 on direct local NTFS)
  rozzmodeling export-animation [INPUT] [--clip idle|walk|run|wave|jaw] --out FILE
  rozzmodeling quality [INPUT]                       Inspect geometry and export readiness
  rozzmodeling quality --reference A.png --candidate B.png
  rozzmodeling export [INPUT] --out FILE             Export static GLB, self-contained glTF, OBJ, USDA, PLY or binary STL
  rozzmodeling export --scene FILE.json --preserve-usda-materials --out NEW.usda  (static opaque scalar materials only)
  rozzmodeling export --scene FILE.json --preserve-usda-vertex-colors --out NEW.usda  (one neutral direct vertex-RGB mesh)
  rozzmodeling render [INPUT] [SIZE] --out FILE      Rasterized PNG or CPU JPEG (.jpg/.jpeg)
       --backend gpu --gpu-png-strip-readback: limit GPU PNG mapped staging to 1 MiB
  rozzmodeling trace [INPUT] [SIZE] --samples N [--denoise] [--hdr | --exr] --out FILE
      Native color, metallic-roughness, tangent normals and binary MASK compose automatically.
      --linear-base-color remains a legacy alias; --authored-normal-map --scene FILE keeps guarded file output.
          Guarded alias: new PNG/HDR/EXR on Linux x86_64 or Windows x64 fixed local NTFS.
  rozzmodeling bench [INPUT] [SIZE] [--frames N] [--warmup N] [--uncached-shadows]
                     [--phase-timings]    Report scene input and requested edits before generation
  rozzmodeling mcp [INPUT]                           Local stdio model control

  INPUT: [--scene FILE | --preset island|studio|human|empty] [--commands FILE | --script FILE]
         Defaults to the built-in island. Use empty to start without objects.
         Projects are UTF-8 JSON.
  SIZE:  [--width W] [--height H] | [--res 720p|1080p|1440p|4k|8k]. Each edge 1..8192, area <= 8192*4320.
         Optional [--exposure EV] (-4.0..4.0) for GPU HDR photographic exposure.
         Raster/bench default 1280x720. Optional --backend cpu|gpu.
         Path trace defaults to 960x540, 24 samples, seed 0; --seed N is optional.
  Motion: --clip idle|walk|run|wave|jaw --time SECONDS for render/trace, --actor ID optional.
  Direct procedural creatures: idle or walk; export-animation still defaults to walk.
  Bake just one direct creature's existing CPU pose as a new, ordinary static GLB:
      export --scene FILE --actor ID --clip idle|walk --time T --out NEW.glb
      No other objects, rig, animation or scene edits.
  One-off CPU joint preview (not saved or exported): render --actor ID --clip NAME
      --pose-joint NAME --pose-axis X,Y,Z --pose-angle-deg D --out FILE
  Optional stock-human Wave arm: --clip wave --actor ID --wave-arm-mode forearm|wrist
      CPU render to .png or explicit skeletal export-animation to .glb.
  Preview or export one saved existing-bone pose (no clip/time/bake/FPS override):
      render --scene FILE --actor ID --saved-joint-pose --out FILE.png
      export-animation --scene FILE --actor ID --saved-joint-pose --out FILE.glb
  Explicit authored weighted stock-nose joint (not a surface bend):
      render --scene FILE --actor ID --custom-joint-pose NAME --out FILE.png
      export-animation --scene FILE --actor ID --custom-joint-pose NAME --out FILE.glb
  Explicit stock Wave plus one saved weighted leaf, fixed 30 fps, GLB only:
      export-animation --scene FILE --actor ID --custom-wave-export NAME --out FILE.glb
  Single stock Wave key with one saved stock weighted leaf, CPU PNG only:
      render --scene FILE --actor ID --custom-joint-pose NAME --custom-wave-key 0..77
             --width 32..192 --height 32..128 --out FILE.png
  Bake a named local bend as static geometry (explicit .glb, no rig or clip):
      export --scene FILE --actor ID --bake-point-bend NAME --out FILE.glb
  Export animation: one rigged human in a GLB with editable joints and clip, --fps N.
  Explicit stock-athletic-top GLB export, original stock Human at origin, 60 fps:
      export-animation --scene FILE --actor ID --clip walk|run --fps 60 --stock-athletic-top --out FILE.glb
  Export the original stock Human with its committed opaque stock-top PNG:
      export-animation --scene FILE --actor ID --clip walk|run --fps 60 --stock-top-textured --out FILE.glb
  Optional frozen bind bend for Wave or Jaw (no editable bend in the GLB):
      export-animation --scene FILE --actor ID --clip wave|jaw --bake-point-bend NAME --out FILE.glb
  Trace: --adaptive-error E --lens-radius M --focus-distance M --exposure EV
         --sun-angle DEG --sky-strength F. Default: tone-mapped PNG.
         --water-optics ID: finite clear surface, above-water pinhole only.
         --shore-foam ISLAND_ID: static shoreline proxy for the chosen water.
         --hdr: linear Radiance RGBE. --exr: linear RGB float32, requires .exr.
         Neither linear output accepts --exposure.
  Trace-progressive --scene FILE --out FINAL.png [--preview-dir NEW] [--denoise]
         --width N --height N --seed N: same CPU shading, fixed 32 pinhole samples.
         Optional real 4/8/16-spp PNGs; create CANCEL in NEW to stop before commit.
  GPU render: --shadow-angle DEG (0=fixed kernel; 0..5).
  CPU PNG render: --height-atlas FILE.rzhf with one saved finite terrain.
  Linux x86_64 or Windows x64 (fixed local NTFS atlas and a new PNG).
  Linux X11 window --scene FILE.json --height-atlas FILE.rzhf
      Read-only finite full-detail terrain (8/16 cells); arrows pan the camera,
      Home restores the saved camera. At most 2x2 authored tiles per frame.
  CPU render-indexed --atlas FILE.rzim --route FILE.json --out FILE.png
      Fixed 640x360, bounded static RZIMT1 tiles; Linux x86_64 or Windows x64.
      Windows: synchronous only, direct fixed local NTFS paths and a new PNG.
      Linux only: optional --prefetch, --cancel-file FILE or --context STATIC.json (sync only).
  Linux X11 window --indexed-atlas FILE.rzim --indexed-route FILE.json [--indexed-orbit]
      Read-only 640x360 CPU view. Previous/Next browse authored visits.
      With --indexed-orbit: A/D orbit the current tiles ±15° per step (up to ±60°);
      R restores the authored camera. No extra tiles are loaded for orbit.
      With --indexed-orbit, optional --indexed-capture-route NEW.route.json
      arms one Capture route click. Saves the shown camera/light/tiles, not the atlas.
      Optional --indexed-playback starts paused; Space plays/pauses authored visits.
      One second of dwell after each submitted frame; no loop or interpolation.
      Optional --indexed-context STATIC.json shows the same pinned static structures.
      Context can orbit/play, but cannot be captured in a v1 indexed route.
  rozzmodeling pack-indexed --scene FILE.json [--height-atlas FILE.rzhf] --out NEW.rzim
      Pack finite untextured static meshes and terrain into a new RZIMT1 file.
      Height atlas: one direct full-detail Terrain (8 or 16 cells), baked geometry only.
  rozzmodeling extract-indexed --atlas FILE.rzim --route FILE.json --visit N --out NEW.scene.json
      Both commands use new outputs; Windows x64 requires direct fixed local NTFS paths.
  place-on-terrain --scene FILE.json --terrain ID --object ID --x X --z Z
      [--clearance METRES] --out NEW.scene.json (axis-aligned Box bottom-center).
      Linux x64; Windows x64 requires a direct fixed local NTFS drive.
  Explicit binary PLY sRGB8, fresh output, no alpha or material loss:
      import --asset FILE.ply --preserve-ply-vertex-colors --out NEW.json
      export --scene FILE.json --preserve-ply-vertex-colors --out NEW.ply
  export-ply-pieces --scene FILE.json --out NEW.ply.zip  (direct static geometry only)
      Save one zero-based authored visit as editable untextured native meshes.
  Editor: use T for character playback; L for live terrain; H for controls.
  MCP uses JSON-RPC on stdin/stdout with bounded in-process scene state.
  Other success output is JSON. Errors go to stderr and return a nonzero exit code.
  Use --help or --version."#;

// Keep CLI, I/O and scene diagnostics in the same machine-readable envelope.
type Result<T> = std::result::Result<T, SceneError>;

fn error(code: &'static str, path: impl Display, message: impl Display) -> SceneError {
    SceneError {
        code,
        path: path.to_string(),
        message: message.to_string(),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TraceFormat {
    Png,
    Hdr,
    Exr,
}

impl TraceFormat {
    fn output(self) -> (&'static str, &'static str) {
        match self {
            Self::Png => ("png", "PNG"),
            Self::Hdr => ("hdr", "Radiance HDR"),
            Self::Exr => ("exr", "OpenEXR"),
        }
    }
}

struct Options<'a> {
    command: &'a str,
    scene: Option<&'a Path>,
    asset_page: Option<usize>,
    commands: Option<&'a Path>,
    script: Option<&'a Path>,
    asset: Option<&'a Path>,
    bake_base_color_uv_transform: bool,
    preserve_linear_base_color: bool,
    preserve_vertex_colors: bool,
    preserve_double_sided: bool,
    preserve_usda_materials: bool,
    preserve_ply_vertex_colors: bool,
    preserve_usda_vertex_rgb: bool,
    height_atlas: Option<&'a Path>,
    reference: Option<&'a Path>,
    candidate: Option<&'a Path>,
    preset: &'a str,
    out: Option<&'a Path>,
    width: u32,
    height: u32,
    samples: u32,
    denoise: bool,
    trace_linear_base_color: bool,
    trace_authored_normal_map: bool,
    trace_format: TraceFormat,
    trace_settings: trace::TraceOptions,
    water_optics: Option<&'a str>,
    shore_foam: Option<&'a str>,
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    shadow_angle: Option<f32>,
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    exposure_ev: f32,
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    sim_time: f32,
    clip: Option<rig::Clip>,
    pose_time: f32,
    actor: Option<&'a str>,
    manual_pose: Option<rig::ManualPose<'a>>,
    saved_joint_pose: bool,
    custom_joint_pose: Option<&'a str>,
    custom_wave_export: Option<&'a str>,
    stock_athletic_top: bool,
    stock_top_textured: bool,
    stock_top_reload_png: Option<&'a str>,
    base_color_reload_png: Option<&'a str>,
    base_color_reload_map: Option<&'a str>,
    base_color_attach: bool,
    recovery_dir: Option<&'a Path>,
    custom_wave_key: Option<u32>,
    wave_arm_mode: Option<rig::WaveArmMode>,
    bake_point_bend: Option<&'a str>,
    anim_fps: u32,
    seed: u64,
    frames: u32,
    warmup: u32,
    uncached_shadows: bool,
    phase_timings: bool,
    use_gpu: bool,
    gpu_png_strip_readback: bool,
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    env_hdr: Option<&'a Path>,
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    gi_cascade: bool,
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    taa_samples: u32,
    smoke_frames: Option<u32>,
}

impl<'a> Options<'a> {
    fn base_color_reload_argument(&self) -> Option<(&'static str, &'a str)> {
        use stock_top_texture_command::{BASE_COLOR_RELOAD_MAP_FLAG, BASE_COLOR_RELOAD_PNG_FLAG};
        self.base_color_reload_png
            .map(|path| (BASE_COLOR_RELOAD_PNG_FLAG, path))
            .or_else(|| {
                self.base_color_reload_map
                    .map(|path| (BASE_COLOR_RELOAD_MAP_FLAG, path))
            })
    }

    fn parse(args: &'a [String]) -> Result<Self> {
        let explicit_window = args.first().is_some_and(|arg| arg == "window");
        let mut args = args.iter().map(String::as_str).peekable();
        let command = args.next_if(|s| !s.starts_with('-')).unwrap_or("window");
        if !matches!(
            command,
            "window"
                | "inspect"
                | "inspect-rig"
                | "demo"
                | "apply"
                | "render"
                | "bench"
                | "export"
                | "trace"
                | "mcp"
                | "import"
                | "compile"
                | "export-animation"
                | "quality"
        ) {
            return Err(error("usage", command, "unknown command; see --help"));
        }
        let mut opts = Self {
            command,
            scene: None,
            asset_page: None,
            commands: None,
            script: None,
            asset: None,
            bake_base_color_uv_transform: false,
            preserve_linear_base_color: false,
            preserve_vertex_colors: false,
            preserve_double_sided: false,
            preserve_usda_materials: false,
            preserve_ply_vertex_colors: false,
            preserve_usda_vertex_rgb: false,
            height_atlas: None,
            reference: None,
            candidate: None,
            preset: if matches!(command, "export-animation" | "inspect-rig") {
                "human"
            } else {
                "island"
            },
            out: None,
            width: if command == "trace" { 960 } else { 1280 },
            height: if command == "trace" { 540 } else { 720 },
            samples: 24,
            denoise: false,
            trace_linear_base_color: false,
            trace_authored_normal_map: false,
            trace_format: TraceFormat::Png,
            trace_settings: trace::TraceOptions::default(),
            water_optics: None,
            shore_foam: None,
            shadow_angle: None,
            exposure_ev: 0.0,
            sim_time: 0.0,
            clip: None,
            pose_time: 0.0,
            actor: None,
            manual_pose: None,
            saved_joint_pose: false,
            custom_joint_pose: None,
            custom_wave_export: None,
            stock_athletic_top: false,
            stock_top_textured: false,
            stock_top_reload_png: None,
            base_color_reload_png: None,
            base_color_reload_map: None,
            base_color_attach: false,
            recovery_dir: None,
            custom_wave_key: None,
            wave_arm_mode: None,
            bake_point_bend: None,
            anim_fps: 30,
            seed: 0,
            frames: 60,
            warmup: 5,
            uncached_shadows: false,
            phase_timings: false,
            use_gpu: false,
            gpu_png_strip_readback: false,
            env_hdr: None,
            gi_cascade: false,
            taa_samples: 1,
            smoke_frames: None,
        };
        let mut seen = BTreeSet::new();
        let (mut pose_joint, mut pose_axis, mut pose_angle) = (None, None, None);
        while let Some(flag) = args.next() {
            if !seen.insert(flag) {
                return Err(error("usage", flag, "duplicate option"));
            }
            if command == "trace" && matches!(flag, "--hdr" | "--exr") {
                if opts.trace_format != TraceFormat::Png {
                    return Err(error("usage", flag, "choose --hdr or --exr, not both"));
                }
                opts.trace_format = if flag == "--hdr" {
                    TraceFormat::Hdr
                } else {
                    TraceFormat::Exr
                };
                continue;
            }
            if command == "trace" && flag == "--denoise" {
                opts.denoise = true;
                continue;
            }
            if command == "trace" && flag == trace::authored_normals::FLAG {
                opts.trace_authored_normal_map = true;
                continue;
            }
            if command == "trace" && flag == trace::LINEAR_BASE_COLOR_FLAG {
                opts.trace_linear_base_color = true;
                continue;
            }
            if command == "bench" && flag == "--uncached-shadows" {
                opts.uncached_shadows = true;
                continue;
            }
            if command == "bench" && flag == "--phase-timings" {
                opts.phase_timings = true;
                continue;
            }
            let mut value = || {
                args.next()
                    .filter(|s| !s.is_empty() && !s.starts_with("--"))
                    .ok_or_else(|| error("usage", flag, "expected a value"))
            };
            let mut number = |min, max| {
                value()?
                    .parse::<u32>()
                    .ok()
                    .filter(|x| (min..=max).contains(x))
                    .ok_or_else(|| {
                        error(
                            "usage",
                            flag,
                            format!("expected an integer in {min}..={max}"),
                        )
                    })
            };
            match (command, flag) {
                (_, "--scene") if !matches!(command, "demo" | "compile") => {
                    opts.scene = Some(Path::new(value()?))
                }
                ("inspect" | "render" | "trace" | "window", "--asset-page") => {
                    let token = value()?;
                    if !token.bytes().all(|c| c.is_ascii_digit()) || token.is_empty() {
                        return Err(error("usage", flag, "expected a zero-based integer page"));
                    }
                    opts.asset_page = Some(
                        token
                            .parse::<usize>()
                            .map_err(|why| error("usage", flag, why))?,
                    );
                }
                (_, "--commands") if !matches!(command, "compile" | "inspect-rig") => {
                    opts.commands = Some(Path::new(value()?))
                }
                (_, "--script") if command != "inspect-rig" => {
                    opts.script = Some(Path::new(value()?))
                }
                (_, "--preset") if !matches!(command, "compile" | "import") => {
                    opts.preset = value()?;
                    if !matches!(opts.preset, "island" | "studio" | "human" | "empty") {
                        return Err(error(
                            "usage",
                            flag,
                            "expected island, studio, human, or empty",
                        ));
                    }
                }
                ("import" | "window", "--asset") if command == "import" || explicit_window => {
                    opts.asset = Some(Path::new(value()?))
                }
                ("import", import::BAKE_BASE_COLOR_UV_TRANSFORM) => {
                    opts.bake_base_color_uv_transform = true;
                }
                ("import", import::PRESERVE_LINEAR_BASE_COLOR) => {
                    opts.preserve_linear_base_color = true;
                }
                ("import", import::PRESERVE_VERTEX_COLORS) => {
                    opts.preserve_vertex_colors = true;
                }
                ("import", import::PRESERVE_DOUBLE_SIDED) => {
                    opts.preserve_double_sided = true;
                }
                ("import" | "export", ply::COLOR_FLAG) => {
                    opts.preserve_ply_vertex_colors = true;
                }
                ("export", usda::PRESERVE_MATERIALS) => {
                    opts.preserve_usda_materials = true;
                }
                ("export", usda::PRESERVE_VERTEX_RGB) => {
                    opts.preserve_usda_vertex_rgb = true;
                }
                ("render", "--height-atlas") => opts.height_atlas = Some(Path::new(value()?)),
                (
                    "demo" | "apply" | "render" | "export" | "trace" | "import" | "compile"
                    | "export-animation",
                    "--out",
                ) => opts.out = Some(Path::new(value()?)),
                ("render", "--gpu-png-strip-readback") => opts.gpu_png_strip_readback = true,
                ("render", "--env-hdr") => opts.env_hdr = Some(Path::new(value()?)),
                ("render", "--gi-cascade") => opts.gi_cascade = true,
                ("render", "--taa-samples") => opts.taa_samples = number(1, 16)?,
                ("render" | "bench", "--backend") => {
                    opts.use_gpu = match value()? {
                        "cpu" => false,
                        "gpu" => true,
                        _ => return Err(error("usage", flag, "expected cpu or gpu")),
                    };
                }
                ("render" | "bench" | "trace", "--width") => opts.width = number(1, 8192)?,
                ("render" | "bench" | "trace", "--height") => opts.height = number(1, 8192)?,
                ("render" | "bench" | "trace", "--res") => {
                    let (w, h) = match value()?.to_ascii_lowercase().as_str() {
                        "720p" | "hd" => (1280, 720),
                        "1080p" | "fhd" => (1920, 1080),
                        "1440p" | "2k" | "qhd" => (2560, 1440),
                        "2160p" | "4k" | "uhd" => (3840, 2160),
                        "4320p" | "8k" | "uhd8k" => (7680, 4320),
                        _ => {
                            return Err(error(
                                "usage",
                                flag,
                                "expected 720p, 1080p, 1440p, 4k, or 8k",
                            ))
                        }
                    };
                    opts.width = w;
                    opts.height = h;
                }
                ("render", "--exposure") => {
                    let ev: f32 = value()?
                        .parse()
                        .map_err(|_| error("usage", flag, "expected finite EV in -4.0..=4.0"))?;
                    if !ev.is_finite() || !(-4.0..=4.0).contains(&ev) {
                        return Err(error("usage", flag, "expected EV in -4.0..=4.0"));
                    }
                    opts.exposure_ev = ev;
                }
                ("render", "--sim-time") => {
                    opts.sim_time = bounded_float(value()?, flag, 0.0, 86400.0)?.max(0.0);
                }
                ("quality", "--reference") => opts.reference = Some(Path::new(value()?)),
                ("quality", "--candidate") => opts.candidate = Some(Path::new(value()?)),
                ("render" | "trace" | "export-animation" | "export", "--clip") => {
                    opts.clip = Some(rig::Clip::named(value()?).ok_or_else(|| {
                        error("usage", flag, "expected idle, walk, run, wave, or jaw")
                    })?);
                }
                ("render" | "trace" | "inspect-rig" | "export-animation" | "export", "--actor") => {
                    opts.actor = Some(value()?);
                }
                ("render" | "export-animation", "--wave-arm-mode") => {
                    opts.wave_arm_mode = Some(
                        rig::WaveArmMode::named(value()?)
                            .ok_or_else(|| error("usage", flag, "expected forearm or wrist"))?,
                    );
                }
                ("render" | "export-animation", "--custom-joint-pose") => {
                    opts.custom_joint_pose = Some(value()?);
                }
                ("export-animation", "--stock-athletic-top") => opts.stock_athletic_top = true,
                ("export-animation", stock_garment_route::TEXTURED_FLAG) => {
                    opts.stock_top_textured = true;
                }
                ("export-animation", "--custom-wave-export") => {
                    opts.custom_wave_export = Some(value()?);
                }
                ("render", "--custom-wave-key") => {
                    opts.custom_wave_key = Some(number(0, rig::WaveKeyPreview::last_index())?);
                }
                ("render" | "export-animation", "--saved-joint-pose") => {
                    opts.saved_joint_pose = true;
                }
                ("render", "--pose-joint") => pose_joint = Some(value()?),
                ("render", "--pose-axis") => pose_axis = Some(value()?),
                ("render", "--pose-angle-deg") => pose_angle = Some(value()?),
                ("export" | "export-animation", "--bake-point-bend") => {
                    opts.bake_point_bend = Some(value()?);
                }
                ("export-animation", "--fps") => opts.anim_fps = number(1, 120)?,
                ("render" | "trace" | "export", "--time") => {
                    opts.pose_time = bounded_float(value()?, flag, 0.0, 86400.0)?
                }
                ("render", "--shadow-angle") => {
                    opts.shadow_angle = Some(bounded_float(value()?, flag, 0.0, 5.0)?)
                }
                ("trace", "--water-optics") => opts.water_optics = Some(value()?),
                ("trace", "--shore-foam") => opts.shore_foam = Some(value()?),
                ("trace", "--adaptive-error") => {
                    opts.trace_settings.adaptive_error =
                        Some(bounded_float(value()?, flag, 0.005, 0.25)?)
                }
                ("trace", "--lens-radius") => {
                    opts.trace_settings.lens_radius = bounded_float(value()?, flag, 0.0, 10.0)?
                }
                ("trace", "--focus-distance") => {
                    opts.trace_settings.focus_distance =
                        Some(bounded_float(value()?, flag, 0.020001, 65536.0)?)
                }
                ("trace", "--exposure") => {
                    opts.trace_settings.exposure_ev = bounded_float(value()?, flag, -12.0, 12.0)?
                }
                ("trace", "--sun-angle") => {
                    opts.trace_settings.sun_angle_deg = bounded_float(value()?, flag, 0.1, 20.0)?
                }
                ("trace", "--sky-strength") => {
                    opts.trace_settings.sky_strength = bounded_float(value()?, flag, 0.0, 8.0)?
                }
                ("trace", "--samples") => opts.samples = number(1, trace::MAX_SAMPLES)?,
                ("trace", "--seed") => {
                    opts.seed = value()?
                        .parse::<u64>()
                        .map_err(|_| error("usage", flag, "expected an unsigned 64-bit integer"))?
                }
                ("bench", "--frames") => opts.frames = number(1, 10_000)?,
                ("bench", "--warmup") => opts.warmup = number(0, 1_000)?,
                ("window", "--smoke-frames") => opts.smoke_frames = Some(number(1, 10_000)?),
                ("window", RECOVERY_DIR_FLAG) => opts.recovery_dir = Some(Path::new(value()?)),
                ("window", stock_top_texture_command::RELOAD_PNG_FLAG) => {
                    opts.stock_top_reload_png = Some(value()?);
                }
                ("window", stock_top_texture_command::BASE_COLOR_RELOAD_PNG_FLAG) => {
                    opts.base_color_reload_png = Some(value()?);
                }
                ("window", stock_top_texture_command::BASE_COLOR_RELOAD_MAP_FLAG) => {
                    opts.base_color_reload_map = Some(value()?);
                }
                ("window", stock_top_texture_command::BASE_COLOR_ATTACH_FLAG) => {
                    opts.base_color_attach = true;
                }
                _ => {
                    return Err(error(
                        "usage",
                        flag,
                        format!("invalid option for {command}; see --help"),
                    ))
                }
            }
        }
        if let Some(asset) = opts.asset.filter(|_| command == "window") {
            if seen
                .iter()
                .any(|&flag| !matches!(flag, "--asset" | "--scene" | "--smoke-frames"))
            {
                return Err(error(
                    "usage",
                    "--asset",
                    if opts.scene.is_some() {
                        "merge one static .glb into one native .json without other window or edit options"
                    } else {
                        "open one static .glb without other window modes or scene/edit options"
                    },
                ));
            }
            if !asset
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("glb"))
            {
                return Err(error(
                    "asset_format",
                    asset.display(),
                    "direct editor open requires a static .glb",
                ));
            }
            if let Some(scene) = opts.scene.filter(|path| {
                !path
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
            }) {
                return Err(error(
                    "asset_format",
                    scene.display(),
                    "direct editor asset merge requires a native .json scene",
                ));
            }
        }
        if opts.gpu_png_strip_readback && !opts.use_gpu {
            return Err(error(
                "usage",
                "--gpu-png-strip-readback",
                "this option requires render --backend gpu with PNG output",
            ));
        }
        if opts.recovery_dir.is_some()
            && (opts.scene.is_none()
                || opts.commands.is_some()
                || opts.script.is_some()
                || seen.contains("--preset")
                || opts.smoke_frames.is_some())
        {
            return Err(error(
                "usage",
                RECOVERY_DIR_FLAG,
                "open an exact saved --scene, without --commands, --script, --preset or --smoke-frames",
            ));
        }
        #[cfg(not(feature = "desktop"))]
        if opts.recovery_dir.is_some() {
            return Err(error(
                "desktop_disabled",
                RECOVERY_DIR_FLAG,
                "project recovery requires the desktop feature",
            ));
        }
        if opts.base_color_attach && opts.base_color_reload_argument().is_none() {
            return Err(error(
                "usage", stock_top_texture_command::BASE_COLOR_ATTACH_FLAG,
                "first base-color attachment needs exactly one --base-color-reload-png or --base-color-reload-map",
            ));
        }
        if let Some((flag, path)) = opts.base_color_reload_argument() {
            if opts.stock_top_reload_png.is_some()
                || (opts.base_color_reload_png.is_some() && opts.base_color_reload_map.is_some())
            {
                return Err(error("usage", flag, "choose only one F8 reload mode"));
            }
            if opts.scene.is_none()
                || opts.commands.is_some()
                || opts.script.is_some()
                || seen.contains("--preset")
                || opts.smoke_frames.is_some()
            {
                return Err(error("usage", flag,
                    "open an exact saved --scene, without --commands, --script, --preset or --smoke-frames"));
            }
            let conflict = if flag == stock_top_texture_command::BASE_COLOR_RELOAD_MAP_FLAG {
                stock_top_texture_command::check_base_color_reload_map_path(path)?;
                "the project and its reload map must be different files"
            } else {
                stock_top_texture_command::check_base_color_reload_png_path(path)?;
                "the project and its reload PNG must be different files"
            };
            if opts.scene == Some(Path::new(path)) {
                return Err(error("input_conflict", flag, conflict));
            }
        }
        if let Some(path) = opts.stock_top_reload_png {
            if opts.scene.is_none()
                || opts.commands.is_some()
                || opts.script.is_some()
                || seen.contains("--preset")
            {
                return Err(error(
                    "usage",
                    stock_top_texture_command::RELOAD_PNG_FLAG,
                    "open an exact saved --scene, without --commands, --script or --preset",
                ));
            }
            stock_top_texture_command::check_reload_png_path(path)?;
            if opts.scene == Some(Path::new(path)) {
                return Err(error(
                    "input_conflict",
                    stock_top_texture_command::RELOAD_PNG_FLAG,
                    "the project and its reload PNG must be different files",
                ));
            }
        }
        if opts.trace_authored_normal_map {
            trace_authored_normals_command::check_flags(&opts, &seen)?;
        }
        if opts.stock_athletic_top || opts.stock_top_textured {
            stock_garment_route::check_flags(&opts, &seen)?;
        }
        if opts.custom_wave_export.is_some()
            && (opts.scene.is_none()
                || opts.actor.is_none()
                || opts.clip.is_some()
                || opts.custom_joint_pose.is_some()
                || opts.saved_joint_pose
                || opts.wave_arm_mode.is_some()
                || opts.bake_point_bend.is_some()
                || opts.commands.is_some()
                || opts.script.is_some()
                || seen.contains("--fps"))
        {
            return Err(error(
                "usage", "--custom-wave-export",
                "supply a saved --scene and explicit --actor; no clip, FPS, edit, other pose, variant or bake",
            ));
        }
        if opts.custom_joint_pose.is_some() && opts.wave_arm_mode.is_some() {
            return Err(error(
                "usage",
                "--custom-joint-pose",
                "cannot combine a held custom joint with --wave-arm-mode",
            ));
        }
        if opts.custom_joint_pose.is_some()
            && (opts.actor.is_none()
                || opts.scene.is_none()
                || opts.clip.is_some()
                || opts.saved_joint_pose
                || opts.bake_point_bend.is_some()
                || opts.commands.is_some()
                || opts.script.is_some()
                || opts.height_atlas.is_some()
                || opts.use_gpu
                || [
                    "--time",
                    "--fps",
                    "--pose-joint",
                    "--pose-axis",
                    "--pose-angle-deg",
                ]
                .into_iter()
                .any(|flag| seen.contains(flag)))
        {
            return Err(error(
                "usage", "--custom-joint-pose",
                "supply a saved --scene and explicit --actor; no clip, time, FPS, edit, bake, saved or manual pose, GPU or atlas",
            ));
        }
        if opts.custom_wave_key.is_some() {
            if opts.custom_joint_pose.is_none() {
                return Err(error(
                    "usage",
                    "--custom-wave-key",
                    "supply an explicit --custom-joint-pose NAME",
                ));
            }
            if !seen.contains("--width")
                || !seen.contains("--height")
                || !(32..=192).contains(&opts.width)
                || !(32..=128).contains(&opts.height)
            {
                return Err(error(
                    "custom_wave_preview_budget",
                    "--width/--height",
                    "request explicit dimensions: width 32..192 and height 32..128",
                ));
            }
        }
        if opts.wave_arm_mode.is_some()
            && (opts.actor.is_none()
                || opts.clip != Some(rig::Clip::Wave)
                || opts.saved_joint_pose
                || opts.bake_point_bend.is_some()
                || opts.commands.is_some()
                || opts.script.is_some()
                || opts.height_atlas.is_some()
                || opts.use_gpu
                || pose_joint.is_some()
                || pose_axis.is_some()
                || pose_angle.is_some())
        {
            return Err(error(
                "usage",
                "--wave-arm-mode",
                "supply an explicit --actor and --clip wave; no edit, bend bake, saved pose, manual pose, GPU or atlas",
            ));
        }
        if opts.saved_joint_pose
            && (opts.scene.is_none()
                || opts.actor.is_none()
                || opts.clip.is_some()
                || opts.use_gpu
                || opts.commands.is_some()
                || opts.script.is_some()
                || opts.bake_point_bend.is_some()
                || opts.height_atlas.is_some()
                || [
                    "--time",
                    "--fps",
                    "--pose-joint",
                    "--pose-axis",
                    "--pose-angle-deg",
                ]
                .into_iter()
                .any(|flag| seen.contains(flag)))
        {
            return Err(error(
                "usage",
                "--saved-joint-pose",
                "supply a saved --scene and explicit --actor; CPU only, without pose, clip, edit, bake, atlas or FPS overrides",
            ));
        }
        if pose_joint.is_some() || pose_axis.is_some() || pose_angle.is_some() {
            let (Some(joint), Some(axis), Some(angle)) = (pose_joint, pose_axis, pose_angle) else {
                return Err(error(
                    "usage",
                    "--pose-joint",
                    "supply --pose-joint, --pose-axis and --pose-angle-deg together",
                ));
            };
            if opts.actor.is_none()
                || opts.clip.is_none()
                || opts.commands.is_some()
                || opts.script.is_some()
            {
                return Err(error(
                    "usage",
                    "--pose-joint",
                    "supply an explicit --actor and --clip; no edit batch",
                ));
            }
            if opts.use_gpu {
                return Err(error(
                    "unsupported_joint_pose_backend",
                    "--backend",
                    "manual joint preview requires CPU rendering",
                ));
            }
            opts.manual_pose = Some(rig::ManualPose::parse(joint, axis, angle)?);
        }
        if opts.height_atlas.is_some()
            && (opts.use_gpu
                || opts.scene.is_none()
                || opts.commands.is_some()
                || opts.script.is_some()
                || opts.clip.is_some()
                || opts.actor.is_some()
                || opts.out.is_some_and(output::is_jpeg_path))
        {
            return Err(error(
                "unsupported_atlas_mode",
                "--height-atlas",
                "use a saved finite terrain with CPU PNG render, no edit batch or animation",
            ));
        }
        if opts.shore_foam.is_some() && opts.water_optics.is_none() {
            return Err(error(
                "unsupported_shore_foam",
                "--shore-foam",
                "select a direct water object with --water-optics",
            ));
        }
        if opts.water_optics.is_some()
            && (opts.denoise || opts.trace_settings.lens_radius != 0.0 || opts.clip.is_some())
        {
            return Err(error(
                "unsupported_water_optics",
                "--water-optics",
                "finite water optics require a pinhole trace without denoising or a posed clip",
            ));
        }
        if opts.shadow_angle.is_some() && !opts.use_gpu {
            return Err(error(
                "usage",
                "--shadow-angle",
                "this option requires --backend gpu",
            ));
        }
        let static_clip_export =
            command == "export" && (opts.clip.is_some() || seen.contains("--time"));
        if static_clip_export {
            creature_pose_asset::check_flags(&opts, &seen)?;
        }
        if (command == "export"
            && !static_clip_export
            && opts.actor.is_some()
            && opts.bake_point_bend.is_none())
            || (opts.bake_point_bend.is_some()
                && (opts.actor.is_none()
                    || opts.scene.is_none()
                    || opts.commands.is_some()
                    || opts.script.is_some()))
        {
            return Err(error(
                "usage",
                "--bake-point-bend",
                "supply --actor ID, --bake-point-bend NAME and a saved --scene; no edit batch",
            ));
        }
        if command == "export-animation"
            && opts.bake_point_bend.is_some()
            && opts
                .clip
                .and_then(rig::Clip::point_bend_bake_mode)
                .is_none()
        {
            return Err(error(
                "usage",
                "--clip",
                "animated point-bend baking requires explicit --clip wave or jaw",
            ));
        }
        if (seen.contains("--time")
            || (opts.actor.is_some() && matches!(command, "render" | "trace")))
            && opts.clip.is_none()
            && !opts.saved_joint_pose
            && opts.custom_joint_pose.is_none()
        {
            return Err(error(
                "usage",
                "--clip",
                "choose a clip when posing a character",
            ));
        }
        if opts.reference.is_some() != opts.candidate.is_some() {
            return Err(error(
                "usage",
                "quality",
                "supply both --reference and --candidate",
            ));
        }
        if opts.reference.is_some()
            && seen
                .iter()
                .any(|f| *f != "--reference" && *f != "--candidate")
        {
            return Err(error(
                "usage",
                "quality",
                "compare two PNGs without scene flags",
            ));
        }
        if opts.trace_settings.adaptive_error.is_some() && opts.samples < 16 {
            return Err(error(
                "usage",
                "--adaptive-error",
                "adaptive rendering requires at least 16 samples",
            ));
        }
        if opts.trace_format != TraceFormat::Png && seen.contains("--exposure") {
            return Err(error(
                "usage",
                "--exposure",
                "SDR exposure does not apply to linear HDR output",
            ));
        }
        if u64::from(opts.width) * u64::from(opts.height) > 8192 * 4320 {
            return Err(error(
                "usage",
                "--width/--height",
                "area exceeds 8192 x 4320 pixels",
            ));
        }
        if opts.scene.is_some() && seen.contains("--preset") {
            return Err(error(
                "usage",
                "--scene",
                "choose --scene or --preset, not both",
            ));
        }
        if opts.commands.is_some() && opts.script.is_some() {
            return Err(error(
                "usage",
                "--script",
                "choose --commands or --script, not both",
            ));
        }
        if command == "apply" && opts.commands.is_none() && opts.script.is_none() {
            return Err(error(
                "usage",
                "--commands",
                "apply requires --commands or --script",
            ));
        }
        if command == "compile" && opts.script.is_none() {
            return Err(error("usage", "--script", "compile requires a script file"));
        }
        if command == "import" && opts.asset.is_none() {
            return Err(error(
                "usage",
                "--asset",
                "import requires a GLB, self-contained glTF, OBJ, PLY, ASCII/binary STL or geometry-only .usda file",
            ));
        }
        if opts.preserve_ply_vertex_colors {
            let (source_flag, source_ext, output_ext) = if command == "import" {
                ("--asset", "ply", "json")
            } else {
                ("--scene", "json", "ply")
            };
            let source = if command == "import" {
                opts.asset
            } else {
                opts.scene
            };
            if seen
                .iter()
                .any(|&flag| flag != source_flag && flag != "--out" && flag != ply::COLOR_FLAG)
                || !source
                    .and_then(Path::extension)
                    .is_some_and(|ext| ext.eq_ignore_ascii_case(source_ext))
            {
                return Err(error("usage", ply::COLOR_FLAG,
                    "choose one .ply asset or one saved .json scene, with no other profile or edit options"));
            }
            if !opts
                .destination()?
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case(output_ext))
            {
                return Err(error(
                    "output_format",
                    "--out",
                    format!("expected a new .{output_ext} file"),
                ));
            }
        }
        if opts.preserve_usda_materials || opts.preserve_usda_vertex_rgb {
            let profile = if opts.preserve_usda_vertex_rgb {
                usda::PRESERVE_VERTEX_RGB
            } else {
                usda::PRESERVE_MATERIALS
            };
            if seen
                .iter()
                .any(|&flag| !matches!(flag, "--scene" | "--out") && flag != profile)
            {
                return Err(error(
                    "usage",
                    profile,
                    "choose one saved native scene and no other export options",
                ));
            }
            if !opts
                .scene
                .and_then(Path::extension)
                .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
            {
                return Err(error("usage", "--scene", "expected a native .json scene"));
            }
            if !opts
                .destination()?
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("usda"))
            {
                return Err(error("output_format", "--out", "expected a new .usda file"));
            }
        }
        if opts.preserve_linear_base_color
            && (opts.preserve_vertex_colors
                || opts.preserve_double_sided
                || seen.iter().any(|&f| {
                    !matches!(f, "--asset" | "--out" | import::PRESERVE_LINEAR_BASE_COLOR)
                }))
        {
            return Err(error(
                "usage",
                import::PRESERVE_LINEAR_BASE_COLOR,
                "expected one static embedded GLB or self-contained glTF and a new native JSON destination",
            ));
        }
        if opts.fresh_static_profile() && !opts.preserve_ply_vertex_colors {
            let asset_ok = opts.asset.is_some_and(|path| {
                path.extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("glb"))
                    || (opts.preserve_linear_base_color && glb::is_gltf_path(path))
            });
            if opts.scene.is_some()
                || opts.commands.is_some()
                || opts.script.is_some()
                || opts.bake_base_color_uv_transform
                || !asset_ok
            {
                if opts.preserve_linear_base_color {
                    return Err(error("usage", import::PRESERVE_LINEAR_BASE_COLOR, "LINEAR base-color import requires an embedded static .glb or self-contained .gltf and a fresh native output"));
                }
                if opts.preserve_double_sided {
                    return Err(error("usage", import::PRESERVE_DOUBLE_SIDED,
                        "double-sided materials require only an embedded static .glb asset and a fresh native output"));
                }
                return Err(error("usage", import::PRESERVE_VERTEX_COLORS,
                    "vertex colors require only an embedded static .glb asset and a fresh native output"));
            }
            if !opts
                .destination()?
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
            {
                return Err(error(
                    "output_format",
                    "--out",
                    if opts.preserve_linear_base_color {
                        "LINEAR import requires a new .json file"
                    } else if opts.preserve_double_sided {
                        "double-sided import requires an explicit .json suffix"
                    } else {
                        "vertex RGB import requires an explicit .json suffix"
                    },
                ));
            }
        }
        if opts.bake_base_color_uv_transform
            && !opts
                .asset
                .and_then(Path::extension)
                .is_some_and(|ext| ext.eq_ignore_ascii_case("glb"))
        {
            return Err(error(
                "usage",
                import::BAKE_BASE_COLOR_UV_TRANSFORM,
                "texture transform baking requires a binary .glb asset",
            ));
        }
        if matches!(
            command,
            "apply"
                | "demo"
                | "render"
                | "export"
                | "trace"
                | "import"
                | "compile"
                | "export-animation"
        ) {
            let destination = opts.destination()?;
            let inputs = [
                opts.commands,
                opts.script,
                opts.asset,
                opts.height_atlas,
                if command == "apply" { None } else { opts.scene },
            ];
            for input in inputs.into_iter().flatten() {
                if output::same_file(input, destination)
                    .map_err(|why| error("output_io", destination.display(), why))?
                {
                    return Err(error(
                        "output_conflict",
                        destination.display(),
                        "output would replace an input",
                    ));
                }
            }
        }
        if opts.bake_point_bend.is_some()
            && !opts
                .destination()?
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("glb"))
        {
            return Err(error(
                "output_format",
                "--out",
                "a point-bend bake requires an explicit .glb suffix",
            ));
        }
        if (opts.stock_athletic_top || opts.stock_top_textured)
            && !opts
                .destination()?
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("glb"))
        {
            return Err(error(
                "output_format",
                "--out",
                "stock athletic top export requires an explicit .glb suffix",
            ));
        }
        if opts.custom_wave_export.is_some()
            && !opts
                .destination()?
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("glb"))
        {
            return Err(error(
                "output_format",
                "--out",
                "explicit stock Wave with a weighted leaf requires .glb",
            ));
        }
        if opts.saved_joint_pose {
            let suffix = if command == "render" { "png" } else { "glb" };
            if !opts
                .destination()?
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case(suffix))
            {
                return Err(error(
                    "output_format",
                    "--out",
                    format!("an explicit saved joint pose in {command} requires .{suffix}"),
                ));
            }
        }
        if opts.wave_arm_mode.is_some() {
            let suffix = if command == "render" { "png" } else { "glb" };
            if !opts
                .destination()?
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case(suffix))
            {
                return Err(error(
                    "output_format",
                    "--out",
                    format!("an explicit Wave arm mode in {command} requires .{suffix}"),
                ));
            }
        }
        if opts.custom_joint_pose.is_some() {
            let suffix = if command == "render" { "png" } else { "glb" };
            if !opts
                .destination()?
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case(suffix))
            {
                return Err(error(
                    "output_format",
                    "--out",
                    format!("an explicit custom joint in {command} requires .{suffix}"),
                ));
            }
        }
        // Explicit suffixes must describe the bytes written. Keep the
        // historic per-command default for extensionless destinations. The
        // opt-in EXR mode is new and always requires an explicit .exr suffix.
        let format = match command {
            "apply" | "demo" | "import" | "compile" => Some(("json", "JSON")),
            "export" if opts.out.is_some_and(glb::is_gltf_path) => {
                Some(("gltf", "self-contained glTF"))
            }
            "export" if opts.out.is_some_and(obj::is_obj_path) => Some(("obj", "Wavefront OBJ")),
            "export" if opts.out.is_some_and(stl::is_stl_path) => Some(("stl", "binary STL")),
            "export" | "export-animation" => Some(("glb", "binary glTF")),
            "render" if !opts.use_gpu && opts.out.is_some_and(output::is_jpeg_path) => None,
            "render" => Some(("png", "PNG")),
            "trace" => Some(opts.trace_format.output()),
            _ => None,
        };
        if let Some((suffix, label)) = format {
            let destination = opts.destination()?;
            let valid = match destination.extension() {
                Some(ext) => {
                    ext.eq_ignore_ascii_case(suffix)
                        || (command == "export"
                            && (ext.eq_ignore_ascii_case("usda")
                                || ext.eq_ignore_ascii_case("ply")))
                }
                None => opts.trace_format != TraceFormat::Exr,
            };
            if !valid {
                let message = if command == "export" {
                    "export writes static geometry; use .glb, .gltf, .obj, .usda, .ply or .stl"
                        .to_owned()
                } else {
                    format!("{command} writes {label}; use .{suffix}")
                };
                return Err(error("output_format", "--out", message));
            }
        }
        let asset_scene = opts.scene.is_some_and(asset_project::is_store);
        if opts.asset_page.is_some() && opts.scene.is_some_and(asset_project::is_world) {
            return Err(error(
                "usage",
                "--asset-page",
                "not a page-addressed project; move the camera in .rzworld instead",
            ));
        }
        if opts.asset_page.is_some() && !asset_scene {
            return Err(error("usage", "--asset-page", "requires a .rzassets scene"));
        }
        if asset_scene {
            if !matches!(command, "inspect" | "render" | "trace" | "window")
                || opts.asset.is_some()
                || opts.commands.is_some()
                || opts.script.is_some()
                || opts.height_atlas.is_some()
                || opts.recovery_dir.is_some()
                || opts.stock_top_reload_png.is_some()
                || opts.base_color_reload_argument().is_some()
                || opts.trace_authored_normal_map
                || seen.contains("--preset")
            {
                return Err(error(
                    "asset_project_profile",
                    "--scene",
                    "use inspect, render, trace or an unsaved window on one .rzassets page without source edits",
                ));
            }
            if let Some(out) = opts.out {
                asset_project::guard_out(opts.scene.expect("asset scene"), out)?;
            }
        }
        Ok(opts)
    }

    fn asset_output_new(&self) -> bool {
        self.scene.is_some_and(asset_project::is_store)
    }

    fn fresh_static_profile(&self) -> bool {
        self.preserve_vertex_colors
            || self.preserve_double_sided
            || self.preserve_linear_base_color
            || self.command == "import" && self.preserve_ply_vertex_colors
    }

    fn destination(&self) -> Result<&Path> {
        self.out
            .ok_or_else(|| error("usage", "--out", "expected an output filename"))
    }
}

fn bounded_float(value: &str, flag: &str, lo: f32, hi: f32) -> Result<f32> {
    value
        .parse::<f32>()
        .ok()
        .filter(|x| (lo..=hi).contains(x))
        .ok_or_else(|| error("usage", flag, format!("expected a number in {lo}..={hi}")))
}

fn read_bytes(path: &Path, limit: usize) -> Result<Vec<u8>> {
    let failed = |e| error("input_io", path.display(), e);
    let oversized = || {
        error(
            "input_too_large",
            path.display(),
            format!("maximum {limit} bytes"),
        )
    };
    let meta = fs::metadata(path).map_err(failed)?;
    if !meta.is_file() {
        return Err(error("input_io", path.display(), "expected a regular file"));
    }
    if meta.len() > limit as u64 {
        return Err(oversized());
    }
    // Do not rely solely on metadata: the file may grow between checks.
    let mut bytes = Vec::with_capacity(meta.len() as usize);
    File::open(path)
        .map_err(failed)?
        .take(limit as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(failed)?;
    if bytes.len() > limit {
        return Err(oversized());
    }
    #[cfg(all(feature = "desktop", test))]
    native_open_counts::completed_read(bytes.len());
    Ok(bytes)
}

fn read_json(path: &Path, limit: usize) -> Result<String> {
    let mut text = String::from_utf8(read_bytes(path, limit)?)
        .map_err(|e| error("input_encoding", path.display(), e))?;
    if text.starts_with('\u{feff}') {
        text.remove(0); // Windows editors may write a UTF-8 BOM.
    }
    Ok(text)
}

// Keep the report on the stack until serialization; trace drops its source
// before rendering. Field order matches the original JSON object's key order.
#[derive(serde::Serialize)]
struct GeometryReport {
    buffer_bytes: usize,
    meshes: usize,
    triangles: usize,
    vertices: usize,
}

fn geometry(generated: &Generated) -> GeometryReport {
    let mut vertices = 0;
    let mut triangles = 0;
    for mesh in &generated.meshes {
        vertices += mesh.vertices.len();
        triangles += mesh.indices.len() / 3;
    }
    GeometryReport {
        buffer_bytes: generated.memory_bytes(),
        meshes: generated.meshes.len(),
        triangles,
        vertices,
    }
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1_000.0
}

// Timing is deliberately outside scene generation, image encoding and file I/O.
// A sample measures a complete frame, not just the rate of submitting work.
fn benchmark(
    opts: &Options<'_>,
    world: &Generated,
    renderer: &mut render::Renderer,
) -> Result<Value> {
    let draw = |renderer: &mut render::Renderer| -> Result<()> {
        if opts.uncached_shadows {
            renderer.invalidate_shadows();
        }
        let pixels = renderer
            .render(world, &world.camera, opts.width, opts.height)
            .map_err(|e| error("render", "frame", e))?;
        std::hint::black_box(pixels);
        Ok(())
    };
    let mut samples = Vec::with_capacity(opts.frames as usize);
    let warm = Instant::now();
    for _ in 0..opts.warmup {
        draw(renderer)?;
    }
    let warmup_ms = ms(warm.elapsed());
    let rss_before = output::rss_bytes();
    let renderer_before = renderer.memory_bytes();
    let start = Instant::now();
    for _ in 0..opts.frames {
        let frame = Instant::now();
        draw(renderer)?;
        samples.push(frame.elapsed());
    }
    let elapsed = start.elapsed();
    let rss_after = output::rss_bytes();
    samples.sort_unstable();
    // Nearest-rank percentiles. At least one sample is required by the parser.
    let percentile = |p: usize| ms(samples[(samples.len() * p).div_ceil(100) - 1]);
    let total: Duration = samples.iter().sum();
    let fps = f64::from(opts.frames) / elapsed.as_secs_f64();
    Ok(json!({
        "warmup": opts.warmup, "warmup_ms": warmup_ms,
        "frames": opts.frames, "uncached_shadows": opts.uncached_shadows,
        "elapsed_ms": ms(elapsed), "fps": fps,
        "min_ms": ms(samples[0]), "max_ms": ms(samples[samples.len()-1]),
        "mean_ms": ms(total) / f64::from(opts.frames),
        "p50_ms": percentile(50), "p95_ms": percentile(95),
        "renderer_bytes_after_warmup": renderer_before,
        "rss_bytes_after_warmup": rss_before, "rss_bytes": rss_after,
        "executable_bytes": env::current_exe().and_then(fs::metadata).ok().map(|m| m.len()),
        "debug_assertions": cfg!(debug_assertions),
    }))
}

fn render_or_bench(
    opts: &Options<'_>,
    world: &Generated,
    #[cfg(feature = "gpu")] media: (&Scene, Option<&[usize]>),
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))] atlas: Option<
        &height_atlas::AtlasPin<'_>,
    >,
) -> Result<Value> {
    if opts.use_gpu {
        if world.has_double_sided() {
            return Err(error(
                "unsupported_double_sided_backend",
                "--backend",
                scene::DOUBLE_SIDED_BACKEND,
            ));
        }
        if world.has_vertex_rgb() {
            return Err(error(
                "unsupported_vertex_color_backend",
                "--backend",
                scene::packed_rgb::BACKEND,
            ));
        }
        #[cfg(feature = "gpu")]
        {
            let filtered_world = if !media.0.glass.is_empty() {
                let hidden: std::collections::BTreeSet<&str> =
                    media.0.glass.iter().map(|g| g.object.as_str()).collect();
                let mut opaque_scene = media.0.clone();
                opaque_scene
                    .objects
                    .retain(|o| !hidden.contains(o.id.as_str()));
                opaque_scene.glass.clear();
                opaque_scene.instances.clear();
                Some(opaque_scene.generate()?)
            } else {
                None
            };
            let active_world = filtered_world.as_ref().unwrap_or(world);
            let prepared = if media.0.trace_media.is_some() {
                let rows = media.1.ok_or_else(|| {
                    error(
                        "gpu_media_scope",
                        "trace_media",
                        "GPU media require matching native emitted mesh owners",
                    )
                })?;
                gpu::Prepared::authored(active_world, media.0, |row| {
                    rows.iter().position(|&i| i == row)
                })
            } else {
                gpu::Prepared::new(active_world)
            }
            .map_err(|e| error("unsupported_texture_backend", "--backend", e))?
            .with_point_lights(&media.0.point_lights)
            .with_scene_extras(media.0);
            let mut result = gpu_entry::run(opts, prepared)?;
            if let Some(authored) = &media.0.trace_media {
                result["authored_media_preview"] = json!({"finite_fog":authored.fog.is_some(),"subsurface_owners":authored.subsurface.as_ref().map_or(0,Vec::len),"transport":"analytic raster approximation; use CPU trace for final lighting"});
            }
            return Ok(result);
        }
        #[cfg(not(feature = "gpu"))]
        {
            if world.has_metallic_roughness() {
                return Err(error(
                    "unsupported_texture_backend",
                    "--backend",
                    texture::METALLIC_ROUGHNESS_GPU,
                ));
            }
            if world.has_normal_maps() {
                return Err(error(
                    "unsupported_texture_backend",
                    "--backend",
                    texture::NORMAL_GPU,
                ));
            }
            if world.textured() {
                return Err(error(
                    "unsupported_texture_backend",
                    "--backend",
                    texture::BACKEND,
                ));
            }
            return Err(error(
                "gpu_disabled",
                "--backend",
                "build with --features gpu or use --backend cpu",
            ));
        }
    }
    let mut renderer = render::Renderer::new();
    let mut report = if opts.command == "bench" {
        benchmark(opts, world, &mut renderer)?
    } else {
        if opts.custom_wave_key.is_some() {
            renderer
                .check_pick_work(
                    world,
                    &world.camera,
                    [opts.width as usize, opts.height as usize],
                )
                .map_err(|e| match e {
                    render::DraftWorkError::CameraBudget => error(
                        "custom_wave_preview_budget",
                        "camera",
                        "camera exceeds the single Wave preview work limit",
                    ),
                    render::DraftWorkError::ShadowBudget => error(
                        "custom_wave_preview_budget",
                        "shadow",
                        "cold shadow exceeds the single Wave preview work limit",
                    ),
                    render::DraftWorkError::Render(e) => error("render", "frame", e),
                })?;
        }
        let path = opts.destination()?;
        let start = Instant::now();
        let pixels = renderer
            .render(world, &world.camera, opts.width, opts.height)
            .map_err(|e| error("render", "frame", e))?;
        let render_ms = ms(start.elapsed());
        let encode = Instant::now();
        if output::is_jpeg_path(path) {
            output::write_jpeg(
                path,
                opts.width,
                opts.height,
                pixels,
                opts.asset_output_new(),
            )
            .map_err(|e| error("output_io", path.display(), e))?;
            json!({"render_ms": render_ms, "format": "jpeg", "jpeg_ms": ms(encode.elapsed()), "rss_bytes": output::rss_bytes()})
        } else {
            let write = || {
                output::write_png_guarded(
                    path,
                    opts.width,
                    opts.height,
                    pixels,
                    opts.asset_output_new(),
                    || Ok(()),
                )
                .map_err(|e| error("output_io", path.display(), e))
            };
            #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
            if let Some(atlas) = atlas {
                atlas.write_png(path, opts.width, opts.height, pixels)?;
            } else {
                write()?;
            }
            #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
            write()?;
            json!({"render_ms": render_ms, "png_ms": ms(encode.elapsed()), "rss_bytes": output::rss_bytes()})
        }
    };
    report["backend"] = json!("software");
    report["renderer_bytes"] = json!(renderer.memory_bytes());
    report["width"] = json!(opts.width);
    report["height"] = json!(opts.height);
    Ok(report)
}

// Serialize scenes directly as f32 so inspect matches a saved scene. A trip
// through Value would widen every component to f64 and inflate mesh JSON.
#[derive(serde::Serialize)]
struct HeadlessReport<'a> {
    ok: bool,
    command: &'a str,
    generation_ms: f64,
    geometry: GeometryReport,
    #[serde(skip_serializing_if = "Option::is_none")]
    scene: Option<&'a Scene>,
    #[serde(flatten)]
    details: Value,
}

fn character_scene() -> Scene {
    use scene::{Camera, Geometry, Light, Material, Object};
    let matte = |r, g, b| Material {
        base_color: Vec3::new(r, g, b),
        roughness: 0.72,
        metallic: 0.,
    };
    Scene {
        images: Vec::new(),
        stock_athletic_top: None,
        trace_media: None,
        point_lights: Vec::new(),
        glass: Vec::new(),
        instances: Vec::new(),
        version: 1,
        camera: Camera {
            eye: Vec3::new(2.5, 1.39, 4.4),
            target: Vec3::new(0.0, 0.87, 0.0),
            fov_y_deg: 28.0,
        },
        light: Light {
            direction: Vec3::new(-0.7, 0.85, 0.45),
            color: Vec3::new(1.0, 0.91, 0.82),
            intensity: 2.75,
        },
        objects: vec![
            Object {
                double_sided: false,
                normal_texture: None,
                metallic_roughness_texture: None,
                base_color_texture: None,
                id: "adult_manikin".into(),
                position: Vec3::ZERO,
                geometry: Geometry::Human {
                    height: rig::STOCK_HUMAN_SHAPE[0],
                    build: rig::STOCK_HUMAN_SHAPE[1],
                    shoulder_width: rig::STOCK_HUMAN_SHAPE[2],
                    age: rig::STOCK_HUMAN_SHAPE[3],
                    point_bend: None,
                    joint_pose: None,
                    custom_joint: None,
                    motion: None,
                    facial_form: Default::default(),
                },
                material: matte(0.48, 0.29, 0.18),
            },
            Object {
                double_sided: false,
                normal_texture: None,
                metallic_roughness_texture: None,
                base_color_texture: None,
                id: "studio_ground".into(),
                position: Vec3::new(0., -0.10, 0.),
                geometry: Geometry::Box {
                    size: Vec3::new(24.0, 0.20, 24.0),
                },
                material: matte(0.12, 0.18, 0.23),
            },
        ],
    }
}

fn frame_import(scene: &mut Scene, report: &import::ImportReport) {
    let lo = Vec3::from_array(report.min);
    let hi = Vec3::from_array(report.max);
    let center = (hi + lo) * 0.5;
    if center.abs().max_element() > 8190.0 {
        return; // Preserve a valid camera for assets beyond the editable camera range.
    }
    let radius = (hi - lo).length() * 0.5;
    let inward = |c: f32| if c <= 0.0 { 1.0 } else { -1.0 };
    let desired = (radius * 2.6).max(0.10);
    let framing = |rise| {
        let axis = Vec3::new(0.5 * inward(center.x), rise, inward(center.z)).normalize();
        let limit = center
            .to_array()
            .into_iter()
            .zip(axis.to_array())
            .map(|(c, d)| ((if d > 0.0 { 8190.0 } else { -8190.0 }) - c) / d)
            .fold(f32::INFINITY, f32::min);
        (axis, desired.min(limit))
    };
    // Prefer an elevated preview. Near the world ceiling, fall back to the
    // inward direction only when elevation cannot fit the bounding sphere.
    let (up_axis, up_dist) = framing(0.57);
    let (down_axis, down_dist) = framing(-0.57);
    let (axis, distance) = if up_dist < radius * 1.3 && down_dist > up_dist {
        (down_axis, down_dist)
    } else {
        (up_axis, up_dist)
    };
    if distance.is_finite() && distance > 0.01 {
        scene.camera.eye = center + axis * distance;
        scene.camera.target = center;
        scene.camera.fov_y_deg = (2.0 * (radius * 1.05 / distance).clamp(0.0, 1.0).asin())
            .to_degrees()
            .clamp(36.0, 135.0);
    }
}

fn scene_input(opts: &Options<'_>) -> Result<(Scene, Option<import::ImportReport>)> {
    let mut scene = match opts.scene {
        Some(path) if asset_project::is_store(path) => asset_project::load_scene(
            path,
            opts.asset_page.unwrap_or(0),
            opts.width as f32 / opts.height.max(1) as f32,
        )?,
        Some(path) => {
            let text = read_json(path, MAX_SCENE_BYTES)?;
            let geo_primary = path.with_extension("rzgeo");
            let geo_alt = path
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(|n| n.strip_suffix(".scene.json"))
                .map(|stem| path.with_file_name(format!("{stem}.rzgeo")));
            let geo_sidecar = if geo_primary.is_file() {
                Some(geo_primary)
            } else {
                geo_alt.filter(|p| p.is_file())
            };
            let sidecar_primary = path.with_extension("rzimg");
            let sidecar_alt = path
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(|n| n.strip_suffix(".scene.json"))
                .map(|stem| path.with_file_name(format!("{stem}.rzimg")));
            let sidecar = if sidecar_primary.is_file() {
                Some(sidecar_primary)
            } else {
                sidecar_alt.filter(|p| p.is_file())
            };
            let mut s: Scene = if geo_sidecar.is_some() {
                let mut val: Value = serde_json::from_str(&text)
                    .map_err(|e| error("invalid_json", path.display(), e.to_string()))?;
                geo_pack::prepare_missing_tangents(&mut val);
                serde_json::from_value(val)
                    .map_err(|e| error("invalid_json", path.display(), e.to_string()))?
            } else if sidecar.is_some() {
                serde_json::from_str(&text)
                    .map_err(|e| error("invalid_json", path.display(), e.to_string()))?
            } else {
                Scene::parse(&text)?
            };
            let has_img_sidecar = sidecar.is_some();
            if s.images.is_empty() {
                if let Some(p) = sidecar {
                    s.images = tex_pack::read_pack(&p)
                        .map_err(|e| error("invalid_tex_pack", p.display(), e))?;
                }
            }
            if let Some(gp) = geo_sidecar {
                geo_pack::read_pack_into(&gp, &mut s)
                    .map_err(|e| error("invalid_geo_pack", gp.display(), e))?;
                s.validate()?;
            } else if has_img_sidecar {
                s.validate()?;
            }
            s
        }
        None => match opts.preset {
            "studio" => trace::studio_scene(),
            "human" => character_scene(),
            "empty" => Scene::empty(),
            _ => Scene::demo(),
        },
    };
    // Generic routes cannot preserve a stock top. The native window and
    // explicit textured export each load a committed project separately.
    scene.require_no_stock_top()?;
    let imported = if let Some(path) = opts.asset {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default();
        let kind = if opts.preserve_ply_vertex_colors {
            import::ImportKind::PlyVertexRgb
        } else if opts.preserve_linear_base_color {
            if glb::is_gltf_path(path) {
                import::ImportKind::GltfLinearBaseColor
            } else {
                import::ImportKind::GlbLinearBaseColor
            }
        } else if opts.preserve_double_sided {
            import::ImportKind::GlbDoubleSided {
                vertex_rgb: opts.preserve_vertex_colors,
            }
        } else if opts.preserve_vertex_colors {
            import::ImportKind::GlbVertexRgb
        } else if opts.bake_base_color_uv_transform {
            import::ImportKind::GlbBakeBaseColorUvTransform
        } else if ext.eq_ignore_ascii_case("glb") {
            import::ImportKind::Glb
        } else if glb::is_gltf_path(path) {
            import::ImportKind::Gltf
        } else if ext.eq_ignore_ascii_case("obj") {
            import::ImportKind::Obj
        } else if stl::is_stl_path(path) {
            import::ImportKind::Stl
        } else if ext.eq_ignore_ascii_case("ply") {
            import::ImportKind::Ply
        } else if ext.eq_ignore_ascii_case("usda") {
            import::ImportKind::Usda
        } else {
            return Err(error(
                "asset_format",
                path.display(),
                "expected .glb, self-contained .gltf, .obj, .ply, ASCII or binary .stl or geometry-only .usda",
            ));
        };
        if opts.scene.is_none() {
            scene.objects.clear();
        }
        let bytes = read_bytes(path, import::MAX_IMPORT_BYTES)?;
        let report = match kind {
            import::ImportKind::Gltf | import::ImportKind::GltfLinearBaseColor => {
                import::into_scene_owned_gltf(bytes, kind, &mut scene)
            }
            _ => import::into_scene(&bytes, kind, &mut scene),
        }
        .map_err(|e| error(e.code, e.path, e.message))?;
        if opts.scene.is_none() {
            frame_import(&mut scene, &report);
            import::fit_framed_project(&mut scene).map_err(|e| error(e.code, e.path, e.message))?;
        }
        Some(report)
    } else {
        None
    };
    if let Some(path) = opts.commands {
        scene.apply_json(&read_json(path, MAX_COMMAND_BYTES)?)?;
    }
    if let Some(path) = opts.script {
        let commands = script::compile(&read_json(path, MAX_COMMAND_BYTES)?)?;
        scene.apply_json(&commands)?;
    }
    Ok((scene, imported))
}

#[cfg(feature = "desktop")]
pub(crate) struct LoadedNativeProject {
    path: std::path::PathBuf,
    scene: scene::NativePreviewScene,
    baseline: Vec<u8>,
}

#[cfg(feature = "desktop")]
fn base_color_reload_config(
    opts: &Options<'_>,
) -> Result<Option<stock_top_texture_command::BaseColorReloadConfig>> {
    use stock_top_texture_command::BaseColorReloadConfig;
    if let Some(path) = opts.base_color_reload_map {
        BaseColorReloadConfig::mapped(path).map(Some)
    } else {
        Ok(opts
            .base_color_reload_png
            .map(|path| BaseColorReloadConfig::Single(path.to_owned())))
    }
}

#[cfg(feature = "desktop")]
fn check_window_asset_warnings(asset: &Path, report: &import::ImportReport) -> Result<()> {
    if let Some(first) = report.warnings.first() {
        return Err(error(
            "asset_requires_review",
            asset.display(),
            format!(
                "{first} Use import --asset FILE.glb --out reviewed.json to review the import before opening it."
            ),
        ));
    }
    Ok(())
}

#[cfg(feature = "desktop")]
fn window_input(opts: &Options<'_>) -> Result<desktop::WindowInput> {
    if let Some(path) = opts.scene.filter(|path| asset_project::is_store(path)) {
        let index = opts.asset_page.unwrap_or(0);
        let (pager, scene) = asset_project::Pager::open(path, index)?;
        scene.require_no_authored_rig_pose()?;
        scene.require_no_facial_form_for_desktop()?;
        return Ok(desktop::WindowInput::AssetPage {
            scene,
            pager,
            index,
        });
    }
    if let Some(path) = opts
        .scene
        .filter(|_| opts.commands.is_none() && opts.script.is_none())
    {
        if let Some(asset) = opts.asset {
            if output::same_file(path, asset)
                .map_err(|why| error("input_io", path.display(), why))?
            {
                return Err(error(
                    "input_conflict",
                    "--asset",
                    "the native scene and GLB must be different files",
                ));
            }
        }
        let baseline = read_bytes(path, MAX_SCENE_BYTES)?;
        let json = std::str::from_utf8(&baseline)
            .map_err(|e| error("input_encoding", path.display(), e))?;
        let scene =
            scene::NativePreviewScene::parse(json.strip_prefix('\u{feff}').unwrap_or(json))?;
        let saved = scene.scene();
        saved.require_no_authored_rig_pose()?;
        saved.require_no_facial_form_for_desktop()?;
        if let Some(asset) = opts.asset {
            saved.require_no_stock_top()?;
            let first_object = saved.objects.len();
            let first_image = saved.images.len();
            let mut merged = scene.into_scene();
            let bytes = read_bytes(asset, import::MAX_IMPORT_BYTES)?;
            let report = import::into_scene(&bytes, import::ImportKind::Glb, &mut merged)
                .map_err(|why| error(why.code, why.path, why.message))?;
            check_window_asset_warnings(asset, &report)?;
            // Importing into a verified scene appends only. Do not frame the
            // asset or pass either input path to the merged document.
            return desktop::WindowInput::merged_asset(merged, first_object, first_image);
        }
        if let Some((flag, _)) = opts
            .base_color_reload_argument()
            .filter(|_| saved.stock_athletic_top.is_some())
        {
            return Err(error(
                "base_color_reload_profile",
                flag,
                "base-color PNG reload does not support a project with an attached stock top",
            ));
        }
        if opts.stock_top_reload_png.is_some()
            && !saved
                .stock_athletic_top
                .as_ref()
                .is_some_and(|top| top.texture.is_some())
        {
            return Err(error(
                "stock_top_texture_owner",
                stock_top_texture_command::RELOAD_PNG_FLAG,
                "open a stock top project with an embedded PNG; use stock-top-texture to attach the first one",
            ));
        }
        // Compare Save against the bytes actually parsed, not a later file.
        return Ok(desktop::WindowInput::Loaded(LoadedNativeProject {
            path: path.to_path_buf(),
            scene,
            baseline,
        }));
    }
    let (scene, imported) = scene_input(opts)?;
    scene.require_no_authored_rig_pose()?;
    scene.require_no_facial_form_for_desktop()?;
    if let Some(report) = imported {
        let asset = opts.asset.expect("static import has an asset path");
        check_window_asset_warnings(asset, &report)?;
        // A GLB is never the editor's project/save path. Use the ordinary
        // new-project flow so explicit Save creates a separate native copy.
        return Ok(desktop::WindowInput::Legacy {
            scene,
            project: None,
        });
    }
    Ok(desktop::WindowInput::Legacy {
        scene,
        project: opts.scene.map(Path::to_path_buf),
    })
}

fn trace_options(opts: &Options<'_>) -> trace::TraceOptions {
    trace::TraceOptions {
        width: opts.width,
        height: opts.height,
        samples: opts.samples,
        seed: opts.seed,
        denoise: opts.denoise,
        ..opts.trace_settings
    }
}

fn mask_trace_error(e: trace::TraceError) -> SceneError {
    match e {
        trace::TraceError::MaskFrame => error("trace_mask_frame_limit", "frame", e),
        trace::TraceError::MaskGeometry => error("trace_mask_geometry_limit", "geometry", e),
        trace::TraceError::MaskWork => error("trace_mask_work_limit", "frame", e),
        _ => error("unsupported_texture_backend", "geometry", e),
    }
}

fn trace_image(
    opts: &Options<'_>,
    scene: Generated,
    water_mesh: Option<usize>,
    shore_foam: Option<scene::ShoreFoam>,
    media: Option<(&Scene, &[usize])>,
) -> Result<(Value, GeometryReport)> {
    let path = opts.destination()?;
    let settings = trace_options(opts);
    if opts.denoise && scene.textured() {
        settings
            .check_mapped_denoise()
            .map_err(|e| error("unsupported_texture_backend", "--denoise", e))?;
    }
    let build = Instant::now();
    let tracer = match (water_mesh, shore_foam) {
        (Some(i), Some(foam)) => trace::Tracer::new_with_shore_foam(&scene, i, foam),
        (Some(i), None) => trace::Tracer::new_with_water_optics(&scene, i),
        (None, None) if media.is_some() => {
            let (source, owners) = media.expect("validated trace media");
            trace::Tracer::new_system(&scene, source, owners)
        }
        (None, None) => trace::Tracer::new(&scene),
        (None, Some(_)) => {
            return Err(error(
                "unsupported_shore_foam",
                "--shore-foam",
                "no selected water mesh",
            ))
        }
    }
    .map_err(|e| match e {
        trace::TraceError::DoubleSided => error("unsupported_double_sided_backend", "geometry", e),
        trace::TraceError::VertexColor => error("unsupported_vertex_color_backend", "geometry", e),
        trace::TraceError::Texture | trace::TraceError::LinearBaseColor => {
            error("unsupported_texture_backend", "geometry", e)
        }
        trace::TraceError::TextureInvalid => error("invalid_texture", "geometry", e),
        trace::TraceError::TextureBudget => error("texture_budget", "geometry", e),
        trace::TraceError::AuthoredNormalScope
        | trace::TraceError::AuthoredNormalFrame
        | trace::TraceError::AuthoredNormalLimit => {
            trace_authored_normals_command::trace_error(e, false)
        }
        trace::TraceError::WaterCamera => error("water_camera", "camera.eye", e),
        trace::TraceError::MaskScope | trace::TraceError::MaskGeometry => mask_trace_error(e),
        _ => error("trace_scene", "geometry", e),
    })?;
    let bvh_ms = ms(build.elapsed());
    // Paints::new may have populated the PNG cache. Preserve the post-decode
    // geometry report before releasing the meshes; the accelerator owns its data.
    let geometry_report = geometry(&scene);
    let camera = scene.camera;
    drop(scene);
    let tracer_bytes = tracer.memory_bytes();
    let frame_error = |e| match e {
        trace::TraceError::Texture | trace::TraceError::LinearBaseColor => {
            error("unsupported_texture_backend", "geometry", e)
        }
        trace::TraceError::DenoiseArea | trace::TraceError::DenoiseProfile => {
            error("unsupported_texture_backend", "--denoise", e)
        }
        trace::TraceError::AuthoredNormalLimit => {
            trace_authored_normals_command::trace_error(e, true)
        }
        trace::TraceError::WaterCamera => error("water_camera", "camera.eye", e),
        trace::TraceError::MaskScope
        | trace::TraceError::MaskFrame
        | trace::TraceError::MaskWork => mask_trace_error(e),
        _ => error("trace_image", "frame", e),
    };
    let start = Instant::now();
    let (traced_samples, render_ms, encode_ms, mask_bvh_visits) =
        if opts.trace_format != TraceFormat::Png {
            let frame = tracer.render_hdr(&camera, settings).map_err(frame_error)?;
            let render_ms = ms(start.elapsed());
            drop(tracer);
            let encode = Instant::now();
            let write = if opts.trace_format == TraceFormat::Exr {
                trace::write_exr
            } else {
                trace::write_hdr
            };
            if opts.asset_output_new() {
                output::write_new_atomic(
                    path,
                    |f| {
                        if opts.trace_format == TraceFormat::Exr {
                            trace::exr_writer(opts.width, opts.height, &frame.pixels)?(f)
                        } else {
                            trace::hdr_writer(opts.width, opts.height, &frame.pixels)?(f)
                        }
                    },
                    || Ok(()),
                )
            } else {
                write(path, opts.width, opts.height, &frame.pixels)
            }
            .map_err(|e| error("output_io", path.display(), e))?;
            (
                frame.traced_samples,
                render_ms,
                ms(encode.elapsed()),
                frame.mask_bvh_visits,
            )
        } else {
            let frame = tracer.render_with(&camera, settings).map_err(frame_error)?;
            let render_ms = ms(start.elapsed());
            drop(tracer);
            let encode = Instant::now();
            output::write_png_guarded(
                path,
                opts.width,
                opts.height,
                &frame.pixels,
                opts.asset_output_new(),
                || Ok(()),
            )
            .map_err(|e| error("output_io", path.display(), e))?;
            (
                frame.traced_samples,
                render_ms,
                ms(encode.elapsed()),
                frame.mask_bvh_visits,
            )
        };
    let mut report = json!({"backend":"path_trace_cpu","trace_pipeline":"unified_cpu","width":opts.width,"height":opts.height,
        "samples":opts.samples,"denoise":opts.denoise,"seed":opts.seed,
        "format":opts.trace_format.output().0, "traced_samples":traced_samples,
        "bvh_build_ms":bvh_ms,"render_ms":render_ms,"encode_ms":encode_ms,
        "tracer_bytes":tracer_bytes,"rss_bytes":output::rss_bytes()});
    if let Some(visits) = mask_bvh_visits {
        report["mask_bvh_visits"] = json!(visits);
    }
    if opts.trace_linear_base_color {
        report["trace_profile"] = json!(trace::LINEAR_BASE_COLOR_PROFILE);
    }
    Ok((report, geometry_report))
}

fn find_actor<'a>(scene: &'a Scene, name: Option<&str>) -> Result<&'a scene::Object> {
    scene
        .objects
        .iter()
        .find(|o| {
            matches!(o.geometry, scene::Geometry::Human { .. })
                && name.is_none_or(|name| name == o.id)
        })
        .ok_or_else(|| {
            error(
                "not_human",
                "--actor",
                "scene needs a direct human object; use --preset human",
            )
        })
}

fn execute(opts: &Options<'_>) -> Result<String> {
    if opts.trace_authored_normal_map {
        return trace_authored_normals_command::run(opts);
    }
    if let Some(clip) = opts.clip.filter(|_| opts.command == "export") {
        return creature_pose_asset::run(opts, clip);
    }
    if opts.command == "compile" {
        let input = opts
            .script
            .ok_or_else(|| error("usage", "--script", "expected a script file"))?;
        let commands = script::compile(&read_json(input, MAX_COMMAND_BYTES)?)?;
        let path = opts.destination()?;
        output::write_atomic(path, |file| {
            file.write_all(commands.as_bytes())?;
            Ok(())
        })
        .map_err(|e| error("output_io", path.display(), e))?;
        return Ok(
            json!({"ok":true,"command":"compile","out":path,"output_bytes":commands.len()})
                .to_string(),
        );
    }
    if let (Some(reference), Some(candidate)) = (opts.reference, opts.candidate) {
        let metrics = quality::compare_png(reference, candidate)?;
        return Ok(json!({"ok":true,"command":"quality","comparison":metrics}).to_string());
    }
    if opts.stock_top_textured {
        return stock_garment_route::run_textured(opts);
    }
    #[cfg(feature = "desktop")]
    if opts.command == "window" {
        let input = window_input(opts)?;
        let recovery = opts
            .recovery_dir
            .map(desktop::ProjectRecovery::new)
            .transpose()
            .map_err(|why| error("recovery_dir", RECOVERY_DIR_FLAG, why))?;
        desktop::run_input(
            input,
            opts.smoke_frames,
            opts.stock_top_reload_png,
            base_color_reload_config(opts)?,
            opts.base_color_attach,
            recovery,
            None,
        )
        .map_err(|e| error("desktop", "window", e))?;
        return Ok(
            json!({"ok": true, "command": "window", "smoke_frames": opts.smoke_frames}).to_string(),
        );
    }
    #[cfg(not(feature = "desktop"))]
    if opts.command == "window" && opts.asset.is_some() {
        return Err(error(
            "desktop_disabled",
            "window",
            "build with the desktop feature, or import the asset to a native scene file",
        ));
    }
    let input_start = opts.phase_timings.then(Instant::now);
    let (scene, imported) = scene_input(opts)?;
    let scene_input_ms = input_start.map(|start| ms(start.elapsed()));
    if opts.command == "inspect-rig" {
        if let Some(actor) = creature::selected(&scene, opts.actor)? {
            let rig = creature::inspect(actor)?;
            return Ok(json!({"ok":true,"command":"inspect-rig","rig":rig}).to_string());
        }
        let rig = rig::inspect_scene(&scene, opts.actor)?;
        return Ok(json!({"ok":true,"command":"inspect-rig","rig":rig}).to_string());
    }
    if opts.stock_athletic_top {
        return stock_garment_route::run(&scene, opts);
    }
    if let Some(name) = opts.custom_wave_export {
        let actor = rig::direct_actor(&scene, opts.actor)?;
        let skin = rig::CustomSkin::named(actor, name, "--custom-wave-export")?;
        // Every signed sample passes the authored Wave face/normal guard
        // before opening a temporary or replacing a destination.
        let prepared = skin.prepare_wave_export(&scene, actor)?;
        let path = opts.destination()?;
        output::write_atomic(path, |file| {
            prepared.write(file)?;
            Ok(())
        })
        .map_err(|e| error("output_io", path.display(), e))?;
        let size = fs::metadata(path)
            .map_err(|e| error("output_io", path.display(), e))?
            .len();
        let joint = skin.report();
        return Ok(
            json!({"ok":true,"command":"export-animation","actor":actor.id,
                "scope":"stock_wave_constant_weighted_leaf","clip":prepared.clip_name(),
                "seconds":rig::Clip::Wave.duration(),"keys":prepared.key_count(),"fps":prepared.fps(),
                "joints":joint.joint_index+1,"custom_joint":joint,"out":path,"output_bytes":size})
            .to_string(),
        );
    }
    let wave_arm = opts
        .wave_arm_mode
        .map(|mode| {
            let actor = rig::direct_actor(&scene, opts.actor)?;
            Ok::<_, SceneError>((actor, mode, rig::WaveArm::new(actor, mode)?))
        })
        .transpose()?;
    if let Some((actor, mode, profile)) = wave_arm
        .as_ref()
        .filter(|_| opts.command == "export-animation")
    {
        let path = opts.destination()?;
        output::write_atomic(path, |file| {
            profile.write_glb(opts.anim_fps, file)?;
            Ok(())
        })
        .map_err(|e| error("output_io", path.display(), e))?;
        let size = fs::metadata(path)
            .map_err(|e| error("output_io", path.display(), e))?
            .len();
        let clip = rig::Clip::Wave;
        return Ok(
            json!({"ok":true,"command":"export-animation","actor":actor.id,
                "clip":mode.clip_name(),"seconds":clip.duration(),"fps":opts.anim_fps,
                "keys":clip.key_count(opts.anim_fps),"joints":profile.joint_count(),
                "rig_owned_bytes":profile.rig_owned_bytes(),"out":path,"output_bytes":size,
                "wave_arm":profile.report(None)})
            .to_string(),
        );
    }
    let custom = opts
        .custom_joint_pose
        .map(|name| {
            let actor = rig::direct_actor(&scene, opts.actor)?;
            rig::CustomSkin::named(actor, name, "--custom-joint-pose").map(|skin| (actor, skin))
        })
        .transpose()?;
    if let Some((actor, skin)) = custom
        .as_ref()
        .filter(|_| opts.command == "export-animation")
    {
        let path = opts.destination()?;
        output::write_atomic(path, |file| {
            skin.export_glb(actor, file)?;
            Ok(())
        })
        .map_err(|e| error("output_io", path.display(), e))?;
        let size = fs::metadata(path)
            .map_err(|e| error("output_io", path.display(), e))?
            .len();
        let joint = skin.report();
        return Ok(
            json!({"ok":true,"command":"export-animation","actor":actor.id,
            "clip":skin.clip_name(),"seconds":1.0,"keys":2,
            "joints":joint.joint_index+1,"custom_joint":joint,
            "out":path,"output_bytes":size})
            .to_string(),
        );
    }
    if !opts.saved_joint_pose
        && opts.custom_joint_pose.is_none()
        && matches!(
            opts.command,
            "export" | "render" | "trace" | "bench" | "quality" | "window"
        )
    {
        scene.require_no_authored_rig_pose()?;
    }
    // Generic geometry writers do not preserve controller metadata. Reject before a
    // destination is opened, including a neutral-but-still-authored controller.
    let check_plain_export = |actor: &scene::Object| -> Result<()> {
        if let Some(b) = actor.geometry.point_bend() {
            return Err(error("point_bend_export",&actor.id,format!("active point bend '{}'; clear it before export (explicit baking not supported)",b.id)));
        }
        if let Some(b) = actor.geometry.static_point_bend() {
            return Err(error(
                "point_bend_export",
                &actor.id,
                format!(
                    "active static bend '{}'; use a named GLB bake or clear it before export",
                    b.id
                ),
            ));
        }
        Ok(())
    };
    // Human exports use the existing CPU bind deformation. Static modifier
    // bakes select the same post-affine local deformation as scene preview.
    let bake = opts
        .bake_point_bend
        .map(|name| {
            let static_owner = if opts.command == "export" {
                opts.actor
                    .and_then(|id| scene.objects.iter().find(|o| o.id == id))
                    .filter(|o| o.geometry.accepts_static_point_bend())
            } else {
                None
            };
            let actor = match static_owner {
                Some(object) => object,
                None => find_actor(&scene, opts.actor)?,
            };
            let bend = actor
                .geometry
                .point_bend()
                .or_else(|| static_owner.and_then(|o| o.geometry.static_point_bend()))
                .filter(|b| b.id == name)
                .ok_or_else(|| {
                    error(
                        "unknown_point_bend",
                        "--bake-point-bend",
                        "the selected actor does not own that point bend",
                    )
                })?;
            Ok((actor, bend))
        })
        .transpose()?;
    let bake_report = |mode: &str, animated: bool| {
        bake.map(|(actor, bend)| {
            json!({
                "actor": actor.id, "controller_id": bend.id,
                "mode": mode,
                "editable_controller": false, "rig": animated, "animation": animated,
            })
        })
    };
    if opts.command == "export" {
        // Static export writes the entire scene. Refuse implicit baking of
        // any additional controller. Animated export writes just one actor.
        for actor in &scene.objects {
            if bake.is_none_or(|(selected, _)| actor.id != selected.id) {
                check_plain_export(actor)?;
            }
        }
    }
    if opts.command == "export-animation" {
        if let Some(actor) = creature::selected(&scene, opts.actor)? {
            let supported = creature::Motion::from_clip(opts.clip.unwrap_or(rig::Clip::Walk));
            let Some(motion) = supported
                .filter(|_| !opts.saved_joint_pose && opts.manual_pose.is_none() && bake.is_none())
            else {
                return Err(error("creature_clip", &actor.id,
                    "procedural creature exports only its own Idle or Walk without a saved/manual pose or bend"));
            };
            return Ok(
                creature::export(actor, motion, opts.anim_fps, opts.destination()?)?.to_string(),
            );
        }
        let actor = if let Some((selected, _)) = bake {
            selected
        } else {
            let actor = find_actor(&scene, opts.actor)?;
            check_plain_export(actor)?;
            actor
        };
        actor.require_no_custom_joint()?;
        if !opts.saved_joint_pose {
            actor.require_no_saved_joint_pose()?;
        }
        let clip = opts.clip.unwrap_or(rig::Clip::Walk);
        rig::require_facial_clip(actor, clip, false)?;
        let animator = rig::Animator::new(actor)?;
        let path = opts.destination()?;
        if opts.saved_joint_pose {
            let pose = animator.evaluate_saved_pose(actor)?;
            output::write_atomic(path, |file| {
                animator.write_held_pose_glb(&pose, file)?;
                Ok(())
            })
            .map_err(|e| error("output_io", path.display(), e))?;
            let size = fs::metadata(path)
                .map_err(|e| error("output_io", path.display(), e))?
                .len();
            let report = json!({"ok":true,"command":"export-animation","actor":actor.id,
                "clip":"EditorialPose","seconds":1.0,"keys":2,"joint_pose":pose.report,
                "rig_owned_bytes":animator.memory_bytes(),"joints":animator.joint_count(),
                "out":path,"output_bytes":size});
            return Ok(report.to_string());
        }
        output::write_atomic(path, |file| {
            if bake.is_some() {
                animator.write_baked_point_bend_glb(clip, opts.anim_fps, file)?;
            } else {
                animator.write_clip_glb(clip, opts.anim_fps, file)?;
            }
            Ok(())
        })
        .map_err(|e| error("output_io", path.display(), e))?;
        let size = fs::metadata(path)
            .map_err(|e| error("output_io", path.display(), e))?
            .len();
        let mut report = json!({"ok":true,"command":"export-animation","actor":actor.id,
            "clip":clip.name(),"seconds":clip.duration(),"fps":opts.anim_fps,
            "keys":clip.key_count(opts.anim_fps), "rig_owned_bytes":animator.memory_bytes(),
            "joints":animator.joint_count(),"out":path,"output_bytes":size});
        if let Some(bake) = clip
            .point_bend_bake_mode()
            .and_then(|mode| bake_report(mode, true))
        {
            report["point_bend_bake"] = bake;
        }
        return Ok(report.to_string());
    }
    #[cfg(not(feature = "desktop"))]
    if opts.command == "window" {
        return Err(error(
            "desktop_disabled",
            "window",
            "build with the desktop feature, or use render --out image.png",
        ));
    }

    if opts.command == "trace" {
        if scene.trace_media.is_some()
            && (opts.clip.is_some()
                || opts.water_optics.is_some()
                || opts.shore_foam.is_some()
                || opts.height_atlas.is_some()
                || opts.saved_joint_pose
                || opts.custom_joint_pose.is_some()
                || opts.wave_arm_mode.is_some())
        {
            return Err(error(
                "trace_media_scope", "trace_media", "authored media require unposed native geometry without optical water or a separate atlas",
            ));
        }
        if scene.objects.iter().any(|o| o.normal_texture.is_some()) {
            trace::authored_normals::check_scene(&scene)
                .map_err(|e| trace_authored_normals_command::trace_error(e, false))?;
        }
        trace::masked::preflight(
            &scene,
            &trace_options(opts),
            opts.clip.is_some() || opts.water_optics.is_some() || opts.shore_foam.is_some(),
        )
        .map_err(mask_trace_error)?;
    }

    let start = Instant::now();
    let mut height_atlas_stats = None;
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    let mut height_atlas_pin = None;
    let mut joint_pose_report = None;
    let mut wave_key_report = None;
    let mut water_mesh = None;
    let mut shore_foam = None;
    let mut trace_media_owners = None;
    let world = if let Some(id) = opts.water_optics {
        let (world, i) = scene.generate_for_water_trace(id)?;
        if let Some(island_id) = opts.shore_foam {
            shore_foam = Some(scene::ShoreFoam::from_scene(
                &scene,
                id,
                island_id,
                &world.meshes[i],
            )?);
        }
        water_mesh = Some(i);
        world
    } else if let Some(path) = opts.height_atlas {
        #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
        let (world, stats) = height_atlas::render_world(&scene, path, opts.destination()?)?;
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        let (world, stats) = {
            let (world, stats, pin) = height_atlas::render_world_pinned(&scene, path)?;
            height_atlas_pin = Some(pin);
            (world, stats)
        };
        height_atlas_stats = Some(stats);
        world
    } else if let Some((actor, _, profile)) = &wave_arm {
        let mut world = scene.generate_excluding(&[actor.id.as_str()])?;
        world.meshes.push(profile.preview(opts.pose_time));
        world
    } else if let Some((actor, skin)) = &custom {
        if let Some(key) = opts.custom_wave_key {
            let (world, sample) = skin.preview_wave_key(&scene, actor, key)?;
            wave_key_report = Some(sample);
            world
        } else {
            skin.preview(&scene, actor)?
        }
    } else if opts.saved_joint_pose {
        let actor = rig::direct_actor(&scene, opts.actor)?;
        let (world, report) = rig::saved_pose_world(&scene, actor)?;
        joint_pose_report = Some(report);
        world
    } else if let Some(clip) = opts.clip {
        if let Some(actor) = creature::selected(&scene, opts.actor)? {
            let Some(motion) =
                creature::Motion::from_clip(clip).filter(|_| opts.manual_pose.is_none())
            else {
                return Err(error(
                    "creature_clip",
                    &actor.id,
                    "procedural creature uses its own Idle or Walk without a manual joint override",
                ));
            };
            let mesh = creature::pose(actor, motion, opts.pose_time)?;
            let mut world = scene.generate_excluding(&[actor.id.as_str()])?;
            world.meshes.push(mesh);
            world
        } else {
            let actor = find_actor(&scene, opts.actor)?;
            rig::require_facial_clip(actor, clip, opts.manual_pose.is_some())?;
            let animator = rig::Animator::new(actor)?;
            let posed = opts
                .manual_pose
                .map(|p| animator.mesh_at_manual_pose(&actor.id, clip, opts.pose_time, p))
                .transpose()?;
            let mut world = scene.generate_excluding(&[actor.id.as_str()])?;
            if let Some((mesh, report)) = posed {
                world.meshes.push(mesh);
                joint_pose_report = Some(report);
            } else {
                animator.append_clip_meshes(clip, opts.pose_time, &mut world.meshes);
            }
            world
        }
    } else if (opts.command == "trace"
        || opts.use_gpu && matches!(opts.command, "render" | "bench"))
        && scene.trace_media.is_some()
    {
        let (world, owners) = scene.generate_for_system_trace()?;
        trace_media_owners = Some(owners);
        world
    } else {
        scene.generate()?
    };
    let generation_ms = ms(start.elapsed());
    let with_geometry = |details| (details, geometry(&world));
    let (mut report, geometry_report) = match opts.command {
        "inspect" if scene.saved_pose_owner().is_some() || scene.custom_joint_owner().is_some() => {
            with_geometry(json!({"geometry_scope":"bind_only"}))
        }
        "inspect" => with_geometry(json!({})),
        "demo" | "apply" | "export" | "import" => {
            let path = opts.destination()?;
            if opts.command == "export" && world.meshes.is_empty() {
                return Err(error(
                    "empty_geometry",
                    "--out",
                    "empty project has no geometry to export; save native JSON instead",
                ));
            }
            let is_usda = opts.command == "export"
                && path
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("usda"));
            let is_stl = opts.command == "export" && stl::is_stl_path(path);
            let is_gltf = opts.command == "export" && glb::is_gltf_path(path);
            let is_obj = opts.command == "export" && obj::is_obj_path(path);
            let is_ply = opts.command == "export"
                && path
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("ply"));
            if (is_usda || is_stl || is_ply || is_obj) && world.has_double_sided() {
                return Err(error(
                    "unsupported_double_sided_backend",
                    "--out",
                    scene::DOUBLE_SIDED_BACKEND,
                ));
            }
            if (is_usda || is_stl || is_ply || is_obj) && world.has_vertex_rgb() {
                return Err(error(
                    "unsupported_vertex_color_backend",
                    "--out",
                    scene::packed_rgb::BACKEND,
                ));
            }
            if (is_usda || is_stl || is_ply || is_obj) && world.textured() {
                return Err(error(
                    "unsupported_texture_backend",
                    "--out",
                    if is_stl {
                        stl::NO_TEXTURE
                    } else if is_ply {
                        ply::NO_TEXTURE
                    } else if is_obj {
                        obj::NO_TEXTURE
                    } else {
                        usda::NO_TEXTURE
                    },
                ));
            }
            let ply = is_ply.then(|| ply::prepare(&scene, &world)).transpose()?;
            let result = if opts.fresh_static_profile() {
                output::write_new_atomic(
                    path,
                    |file| {
                        let mut out = BufWriter::new(file);
                        serde_json::to_writer(&mut out, &scene)?;
                        out.flush()?;
                        Ok(())
                    },
                    || Ok(()),
                )
            } else if is_stl {
                stl::write_file(path, &world)
            } else if is_gltf {
                glb::write_gltf_file(path, &world)
            } else if is_obj {
                obj::write_file(path, &world)
            } else {
                output::write_atomic(path, |file| {
                    if let Some(ply) = &ply {
                        ply.write(file)?;
                    } else if is_usda {
                        usda::write_usda(&world, file)?;
                    } else if opts.command == "export" {
                        glb::write_glb(&world, file)?;
                    } else {
                        let mut out = BufWriter::new(file);
                        serde_json::to_writer(&mut out, &scene)?;
                        out.flush()?;
                    }
                    Ok(())
                })
            };
            result.map_err(|e| {
                let code = if opts.fresh_static_profile()
                    && e.downcast_ref::<io::Error>()
                        .is_some_and(|e| e.kind() == io::ErrorKind::AlreadyExists)
                {
                    "output_conflict"
                } else {
                    "output_io"
                };
                error(code, path.display(), e)
            })?;
            let details = if opts.preserve_ply_vertex_colors {
                let rows = world
                    .meshes
                    .iter()
                    .filter_map(|m| m.vertex_rgb.as_ref())
                    .map(|rgb| rgb.len())
                    .sum::<usize>();
                json!({"import":imported,"format":"ply","scope":ply::COLOR_SCOPE,"color_encoding":ply::COLOR_DECLARATION,"vertex_color_rows":rows})
            } else if opts.preserve_linear_base_color {
                let linear = world
                    .meshes
                    .iter()
                    .filter(|m| m.paint.as_ref().is_some_and(|p| !p.filter.is_nearest()))
                    .count();
                json!({"import":imported,"scope":"opaque_linear_base_color","linear_objects":linear})
            } else if opts.preserve_double_sided {
                let sides = world.meshes.iter().filter(|m| m.double_sided).count();
                let rows = world
                    .meshes
                    .iter()
                    .filter_map(|m| m.vertex_rgb.as_ref())
                    .map(|rgb| rgb.len())
                    .sum::<usize>();
                json!({"import":imported,"scope":"static_double_sided","double_sided_objects":sides,"vertex_color_rows":rows})
            } else if opts.preserve_vertex_colors {
                let rows = world
                    .meshes
                    .iter()
                    .filter_map(|m| m.vertex_rgb.as_ref())
                    .map(|rgb| rgb.len())
                    .sum::<usize>();
                json!({"import":imported,"scope":"static_vertex_rgb","vertex_color_rows":rows})
            } else if is_stl {
                json!({"format":"stl", "scope":"geometry_only", "import":imported})
            } else if is_gltf {
                json!({"format":"gltf", "scope":"static_self_contained", "import":imported})
            } else if is_obj {
                json!({"format":"obj", "scope":"geometry_only", "import":imported})
            } else if is_usda {
                json!({"format":"usda", "scope":"geometry_only", "import":imported})
            } else if ply.is_some() {
                json!({"format":"ply", "scope":"geometry_only", "warnings":[ply::WARNING], "import":imported})
            } else {
                json!({"import":imported})
            };
            with_geometry(details)
        }
        "trace" => trace_image(
            opts,
            world,
            water_mesh,
            shore_foam,
            trace_media_owners.as_deref().map(|owners| (&scene, owners)),
        )?,
        "quality" => with_geometry(json!({"assessment":quality::report(&world)?})),
        "render" | "bench" => with_geometry(render_or_bench(
            opts,
            &world,
            #[cfg(feature = "gpu")]
            (&scene, trace_media_owners.as_deref()),
            #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
            height_atlas_pin.as_ref(),
        )?),
        _ => return Err(error("usage", opts.command, "unknown command")),
    };
    if let Some(scene_input_ms) = scene_input_ms {
        report["phase_timings"] = json!({"version":1, "scene_input_ms":scene_input_ms});
    }
    if let Some(stats) = height_atlas_stats {
        report["height_atlas"] = json!(stats);
    }
    if let Some(object) = opts.water_optics {
        report["water_optics"] = json!({"object": object, "profile": "finite_clear_interface"});
    }
    if let Some(island) = opts.shore_foam {
        report["shore_foam"] = json!({"island": island, "scope": "static_primary_shoreline_proxy"});
    }
    if let Some(joint_pose) = joint_pose_report {
        report["joint_pose"] = json!(joint_pose);
    }
    if let Some((_, _, profile)) = &wave_arm {
        report["wave_arm"] = json!(profile.report(Some(opts.pose_time)));
    }
    if let Some((_, skin)) = &custom {
        report["custom_joint"] = json!(skin.report());
    }
    if let Some(sample) = wave_key_report {
        report["wave_key"] = json!(sample);
    }
    let static_mode =
        if bake.is_some_and(|(object, _)| object.geometry.static_point_bend().is_some()) {
            "static_modifier"
        } else {
            "static_bind"
        };
    if let Some(bake) = bake_report(static_mode, false) {
        report["point_bend_bake"] = bake;
    }
    if let Some(path) = opts.out {
        let meta = fs::metadata(path).map_err(|e| error("output_io", path.display(), e))?;
        report["out"] = json!(path);
        report["output_bytes"] = json!(meta.len());
    }
    if opts.asset_output_new() {
        report["asset_project"] = if opts.scene.is_some_and(asset_project::is_world) {
            json!({"format":"RZWORLD1","view":"spatial_camera_window"})
        } else {
            json!({"active_page": opts.asset_page.unwrap_or(0)})
        };
    }
    serde_json::to_string(&HeadlessReport {
        ok: true,
        command: opts.command,
        generation_ms,
        geometry: geometry_report,
        scene: (opts.command == "inspect" && !opts.asset_output_new()).then_some(&scene),
        details: report,
    })
    .map_err(|e| error("output_json", "stdout", e))
}

fn valid_editor_copy_name(name: &str) -> bool {
    let head = name.split('.').next().unwrap_or("").to_ascii_uppercase();
    (6..=96).contains(&name.len())
        && name.to_ascii_lowercase().ends_with(".json")
        && name.as_bytes()[0].is_ascii_alphanumeric()
        && name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-'))
        && !matches!(head.as_str(), "CON" | "NUL" | "AUX" | "PRN")
        && !(head.len() == 4
            && (head.starts_with("COM") || head.starts_with("LPT"))
            && (b'1'..=b'9').contains(&head.as_bytes()[3]))
}

fn run_editor_bridge(args: &[String]) -> Result<Option<String>> {
    let mut scene = None;
    let mut copy = None;
    let mut asset_page = None;
    let (mut bridge, mut loopback) = (false, false);
    let mut options = args.iter().map(String::as_str);
    while let Some(flag) = options.next() {
        match flag {
            "--editor-bridge" if !bridge => bridge = true,
            "--editor-loopback" if !loopback => loopback = true,
            "--editor-project-copy" if copy.is_none() => {
                let name = options.next().ok_or_else(|| error("usage",flag,"expected a sibling checkpoint filename"))?;
                if !valid_editor_copy_name(name) {return Err(error("usage",flag,"use one portable sibling filename ending in .json")); }
                copy=Some(name);
            }
            "--asset-page" if asset_page.is_none() => {
                let page = options.next().ok_or_else(||error("usage",flag,"expected a zero-based asset page"))?;
                if page.is_empty() || !page.bytes().all(|c|c.is_ascii_digit()) || page.parse::<usize>().is_err() {
                    return Err(error("usage",flag,"expected a zero-based asset page"));
                }
                asset_page=Some(page);
            }
            "--scene" if scene.is_none() => {
                let value = options.next().ok_or_else(|| {
                    error("usage", flag, "expected a direct local .json scene or .rzassets project")
                })?;
                let local_name = !value.starts_with("--")
                    && !value.starts_with("//")
                    && !value.starts_with("\\")
                    && !value.contains("://")
                    && Path::new(value)
                        .extension()
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("json") || ext.eq_ignore_ascii_case("rzassets"));
                if !local_name {
                    return Err(error("usage", flag, "expected a direct local .json scene or .rzassets project"));
                }
                scene = Some(value);
            }
            _ => {
                return Err(error(
                    "usage",
                    flag,
                    "expected --scene, --editor-bridge and optional --asset-page N, --editor-loopback, --editor-project-copy SIBLING.json",
                ))
            }
        }
    }
    if !bridge {
        return Err(error(
            "usage",
            if loopback {
                "--editor-loopback"
            } else {
                "--editor-project-copy"
            },
            "requires --editor-bridge",
        ));
    }
    let scene = scene.ok_or_else(|| {
        error(
            "usage",
            "--scene",
            "expected a native .json scene or a .rzassets project",
        )
    })?;
    if asset_page.is_some()
        && !Path::new(scene)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("rzassets"))
    {
        return Err(error(
            "usage",
            "--asset-page",
            "requires a .rzassets project",
        ));
    }
    if copy.is_some_and(|name| {
        Path::new(scene)
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case(name))
    }) {
        return Err(error(
            "usage",
            "--editor-project-copy",
            "choose a checkpoint distinct from the original project",
        ));
    }
    #[cfg(not(feature = "desktop"))]
    {
        let _ = (scene, loopback);
        Err(error(
            "desktop_disabled",
            "--editor-bridge",
            "build with the desktop feature for the local live editor",
        ))
    }
    #[cfg(feature = "desktop")]
    {
        let checkpoint = copy.map(|name| Path::new(scene).with_file_name(name));
        let config = mcp::EditorBridgeConfig::new(loopback, checkpoint.as_deref())?;
        let mut ordinary = vec!["window".to_owned(), "--scene".to_owned(), scene.to_owned()];
        if let Some(page) = asset_page {
            ordinary.extend(["--asset-page".to_owned(), page.to_owned()]);
        }
        let opts = Options::parse(&ordinary)?;
        desktop::run_input(
            window_input(&opts)?,
            None,
            None,
            None,
            false,
            None,
            Some(config),
        )
        .map_err(|e| error("desktop", "window", e))?;
        // So long as this invocation owns editor stdio, only MCP frames go to stdout.
        Ok(None)
    }
}

fn run() -> Result<Option<String>> {
    let args: Vec<String> = env::args_os()
        .skip(1)
        .map(|arg| {
            arg.into_string()
                .map_err(|_| error("usage", "argv", "expected UTF-8 arguments"))
        })
        .collect::<Result<_>>()?;
    // On these routes the exact object ID is a value, including "-h" and
    // "--help". Keep single-operand help and all legacy dispatch unchanged.
    if !matches!(args.get(1..), Some([v]) if v == "-h" || v == "--help") {
        match args.first().map(String::as_str) {
            Some("project-planar-uv0") => {
                return planar_uv0::run(&args[1..]).map(Some);
            }
            Some("auto-uv0") => {
                return planar_uv0::run_auto(&args[1..]).map(Some);
            }
            Some("texture-base-color") => {
                return stock_top_texture_command::run_base_color(&args[1..]).map(Some);
            }
            Some("texture-metallic-roughness") => {
                return stock_top_texture_command::run_metallic_roughness(&args[1..]).map(Some);
            }
            Some("texture-normal") => {
                return stock_top_texture_command::run_normal(&args[1..]).map(Some);
            }
            Some(command @ ("pose-external-actor" | "render-external-actor-pose")) => {
                return stock_top_texture_command::run_external_rig(command, &args[1..]).map(Some);
            }
            Some("place-on-terrain") => {
                return stock_top_texture_command::run_terrain_placement(&args[1..]).map(Some);
            }
            _ => {}
        }
    }
    if args
        .iter()
        .any(|arg| matches!(arg.as_str(), "-h" | "--help"))
    {
        return Ok(Some(HELP.to_owned()));
    }
    if matches!(args.as_slice(), [v] if v == "--version" || v == "-V") {
        return Ok(Some(format!("rozzmodeling {}", env!("CARGO_PKG_VERSION"))));
    }
    if args.first().is_some_and(|a| a == "asset-project") {
        return asset_project::run(&args[1..]).map(Some);
    }
    if args.first().is_some_and(|a| a == "texture-convert") {
        return texture_convert::run(&args[1..]).map(Some);
    }
    if let Some(result) = ktx2::run_cli(&args) {
        return result.map(Some);
    }
    if let Some(result) = detail_cli::dispatch(&args) {
        return result.map(Some);
    }
    if let Some(result) = pbr_cli::run_cli(&args) {
        return result.map(Some);
    }
    if let Some(result) = decal_overlay::run_cli(&args) {
        return result.map(Some);
    }
    if let Some(result) = ai_bridge::run_cli_inspect_glb(&args) {
        return result.map(Some);
    }
    if let Some(result) = remesh_cli::run_cli(&args) {
        return result.map(Some);
    }
    if let Some(result) = scene_versions::run_cli(&args) {
        return result.map(Some);
    }
    if let Some(result) = world_chunk_edit::run_cli(&args) {
        return result.map(Some);
    }
    if let Some(result) = character_generator::run_cli(&args) {
        return result.map(Some);
    }
    if let Some(result) = custom_joint_cli::run_cli(&args) {
        return result.map(Some);
    }
    if args.first().is_some_and(|a| a == "stock-top-texture") {
        return stock_top_texture_command::run(&args[1..]).map(Some);
    }
    if args.first().is_some_and(|a| a == "import-stock-animation") {
        return stock_top_texture_command::run_stock_animation(&args[1..]).map(Some);
    }
    if args
        .first()
        .is_some_and(|a| a == "import-skeletal-snapshot")
    {
        return stock_top_texture_command::run_skeletal_snapshot(&args[1..]).map(Some);
    }
    if let Some(
        command @ ("place-external-actor"
        | "extract-external-actor"
        | "import-external-rig"
        | "sample-external-rig"
        | "export-external-rig"
        | "play-external-rig"
        | "render-person-place"),
    ) = args.first().map(String::as_str)
    {
        return stock_top_texture_command::run_external_rig(command, &args[1..]).map(Some);
    }
    if args.first().is_some_and(|a| a == "window-gpu") {
        return gpu_surface_command::run(&args[1..]).map(Some);
    }
    if args.first().is_some_and(|a| a == "trace-progressive") {
        return trace_progressive_command::run(&args[1..]).map(Some);
    }
    if args.first().is_some_and(|a| a == "pick-rig-surface") {
        return rig::surface::run_cli(&args[1..]).map(Some);
    }
    if args.first().is_some_and(|a| a == "render-indexed") {
        return indexed_tiles::run(&args[1..]).map(Some);
    }
    if args.first().is_some_and(|a| a == "pack-indexed") {
        return indexed_tiles::pack(&args[1..]).map(Some);
    }
    if args.first().is_some_and(|a| a == "extract-indexed") {
        return indexed_tiles::extract(&args[1..]).map(Some);
    }
    if args.first().is_some_and(|a| a == "export-ply-pieces") {
        return ply_pieces::run(&args[1..]).map(Some);
    }
    if args.first().is_some_and(|a| a == "window")
        && args[1..].iter().any(|a| {
            matches!(
                a.as_str(),
                "--editor-bridge" | "--editor-loopback" | "--editor-project-copy"
            )
        })
    {
        return run_editor_bridge(&args[1..]);
    }
    // A direct GLB never falls into a specialized viewer when given a
    // conflicting option. Check this explicit form through the editor parser.
    if args.first().is_some_and(|a| a == "window") && args[1..].iter().any(|a| a == "--asset") {
        return execute(&Options::parse(&args)?).map(Some);
    }
    if args.first().is_some_and(|a| a == "window")
        && args[1..]
            .iter()
            .any(|a| a == stock_top_texture_command::RIG_VIEW_ASSET_FLAG)
    {
        return stock_top_texture_command::run_external_rig_view(&args[1..]).map(Some);
    }
    if args.first().is_some_and(|a| a == "window")
        && args[1..].iter().any(|a| a == "--height-atlas")
    {
        return height_atlas::window(&args[1..]).map(Some);
    }
    if args.first().is_some_and(|a| a == "window")
        && args[1..].iter().any(|a| {
            matches!(
                a.as_str(),
                "--indexed-atlas" | "--indexed-route" | indexed_tiles::CONTEXT_WINDOW_FLAG
            )
        })
    {
        return indexed_tiles::window(&args[1..]).map(Some);
    }
    let opts = Options::parse(&args)?;
    if opts.command == "export" && opts.preserve_ply_vertex_colors {
        return ply::run_vertex_rgb_export(
            opts.scene.expect("validated vertex-RGB PLY scene"),
            opts.destination()?,
        )
        .map(Some);
    }
    if opts.preserve_usda_vertex_rgb {
        return usda::run_vertex_rgb_export(
            opts.scene.expect("validated vertex-RGB USDA scene"),
            opts.destination()?,
        )
        .map(Some);
    }
    if opts.preserve_usda_materials {
        return usda::run_material_export(
            opts.scene.expect("validated material USDA scene"),
            opts.destination()?,
        )
        .map(Some);
    }
    if opts.command == "mcp" {
        let (scene, _) = scene_input(&opts)?;
        mcp::serve(scene).map_err(|e| error("mcp_io", "stdio", e))?;
        return Ok(None);
    }
    execute(&opts).map(Some)
}

fn try_pack_scene_cli() -> Option<Result<String>> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.first().map(String::as_str) != Some("pack-scene") {
        return None;
    }
    Some((|| {
        let mut src: Option<&str> = None;
        let mut out: Option<&str> = None;
        let mut pack: Option<&str> = None;
        let mut i = 1usize;
        while i < args.len() {
            match args[i].as_str() {
                "--scene" if i + 1 < args.len() => {
                    src = Some(&args[i + 1]);
                    i += 2;
                }
                "--out" if i + 1 < args.len() => {
                    out = Some(&args[i + 1]);
                    i += 2;
                }
                "--pack" if i + 1 < args.len() => {
                    pack = Some(&args[i + 1]);
                    i += 2;
                }
                other => return Err(error("usage", other, "expected --scene, --out, [--pack]")),
            }
        }
        let src_p = Path::new(src.ok_or_else(|| error("usage", "--scene", "required"))?);
        let out_p = Path::new(out.ok_or_else(|| error("usage", "--out", "required"))?);
        let pack_p = pack
            .map(|p| Path::new(p).to_path_buf())
            .unwrap_or_else(|| out_p.with_extension("rzimg"));
        let raw = read_json(src_p, MAX_SCENE_BYTES)?;
        let json_bytes_in = raw.len() as u64;
        let mut s = Scene::parse(&raw)?;
        let img_count = s.images.len();
        let pack_bytes = tex_pack::write_pack(&pack_p, &s.images)
            .map_err(|e| error("tex_pack", pack_p.display(), e))?;
        s.images.clear();
        let geo_p = pack_p.with_extension("rzgeo");
        let (geo_meshes, geo_bytes) = geo_pack::write_and_strip_pack(&geo_p, &mut s)
            .map_err(|e| error("geo_pack", geo_p.display(), e))?;
        let mut val = serde_json::to_value(&s)
            .map_err(|e| error("serialize", out_p.display(), e.to_string()))?;
        geo_pack::strip_tangent_placeholders(&mut val);
        let out_json = serde_json::to_string(&val)
            .map_err(|e| error("serialize", out_p.display(), e.to_string()))?;
        let json_bytes_out = out_json.len() as u64;
        fs::write(out_p, out_json).map_err(|e| error("io", out_p.display(), e.to_string()))?;
        Ok(json!({
            "ok": true,
            "images": img_count,
            "geo_meshes": geo_meshes,
            "input_json_bytes": json_bytes_in,
            "output_json_bytes": json_bytes_out,
            "pack_bytes": pack_bytes,
            "geo_pack_bytes": geo_bytes,
            "pack_path": pack_p.display().to_string(),
            "geo_path": geo_p.display().to_string(),
            "saved_bytes": json_bytes_in.saturating_sub(json_bytes_out + pack_bytes + geo_bytes),
        })
        .to_string())
    })())
}

fn main() -> ExitCode {
    {
        let raw_args: Vec<String> = env::args().skip(1).collect();
        if raw_args.first().map(String::as_str) == Some("simulate-physics") {
            return match physics_cli::run_cli(&raw_args) {
                Ok(text) if writeln!(io::stdout().lock(), "{text}").is_ok() => ExitCode::SUCCESS,
                Ok(_) => ExitCode::FAILURE,
                Err(msg) => {
                    let _ = writeln!(
                        io::stderr().lock(),
                        "{}",
                        json!({"ok": false, "error": msg})
                    );
                    ExitCode::FAILURE
                }
            };
        }
        if raw_args.first().map(String::as_str) == Some("play-sim") {
            return match runtime_cli::run_cli(&raw_args) {
                Ok(text) if writeln!(io::stdout().lock(), "{text}").is_ok() => ExitCode::SUCCESS,
                Ok(_) => ExitCode::FAILURE,
                Err(msg) => {
                    let _ = writeln!(
                        io::stderr().lock(),
                        "{}",
                        json!({"ok": false, "error": msg})
                    );
                    ExitCode::FAILURE
                }
            };
        }
    }
    if let Some(res) = try_pack_scene_cli() {
        return match res {
            Ok(text) if writeln!(io::stdout().lock(), "{text}").is_ok() => ExitCode::SUCCESS,
            Ok(_) => ExitCode::FAILURE,
            Err(problem) => {
                let _ = writeln!(
                    io::stderr().lock(),
                    "{}",
                    json!({"ok": false, "error": problem})
                );
                ExitCode::FAILURE
            }
        };
    }
    match run() {
        Ok(None) => ExitCode::SUCCESS,
        Ok(Some(text)) if writeln!(io::stdout().lock(), "{text}").is_ok() => ExitCode::SUCCESS,
        Ok(_) => ExitCode::FAILURE,
        Err(problem) => {
            let response = json!({"ok": false, "error": problem});
            let _ = writeln!(io::stderr().lock(), "{response}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod recovery_options_tests {
    use super::*;

    #[test]
    fn recovery_refuses_non_native_or_automated_launches() {
        for flags in [
            &[][..],
            &["--scene", "project.json", "--commands", "edits.json"],
            &["--scene", "project.json", "--script", "edits.rozz"],
            &["--scene", "project.json", "--preset", "studio"],
            &["--scene", "project.json", "--smoke-frames", "1"],
        ] {
            let args = ["window", RECOVERY_DIR_FLAG, "recovery files"]
                .into_iter()
                .chain(flags.iter().copied())
                .map(str::to_owned)
                .collect::<Vec<_>>();
            let why = Options::parse(&args).err().unwrap();
            assert_eq!(why.code, "usage");
            assert_eq!(why.path, RECOVERY_DIR_FLAG);
        }
        for command in ["inspect", "render", "mcp", "import"] {
            let args = [command, RECOVERY_DIR_FLAG, "recovery files"].map(str::to_owned);
            let why = Options::parse(&args).err().unwrap();
            assert_eq!(why.code, "usage");
            assert_eq!(why.path, RECOVERY_DIR_FLAG);
        }
    }

    #[test]
    fn recovery_option_requires_the_native_feature() {
        let args = [
            "window",
            "--scene",
            "project.json",
            RECOVERY_DIR_FLAG,
            "recovery files",
        ]
        .map(str::to_owned);
        #[cfg(feature = "desktop")]
        {
            let parsed = Options::parse(&args).unwrap();
            assert_eq!(parsed.scene, Some(Path::new("project.json")));
            assert_eq!(parsed.recovery_dir, Some(Path::new("recovery files")));
        }
        #[cfg(not(feature = "desktop"))]
        {
            let why = Options::parse(&args).err().unwrap();
            assert_eq!(why.code, "desktop_disabled");
            assert_eq!(why.path, RECOVERY_DIR_FLAG);
        }
    }
}

#[cfg(all(
    test,
    feature = "desktop",
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
mod stock_reload_options_tests {
    use super::*;

    #[test]
    fn stock_reload_option_requires_a_direct_png_and_an_unedited_window_scene() {
        let parse_error = |flags: &[&str]| {
            let args = flags
                .iter()
                .map(|flag| (*flag).to_owned())
                .collect::<Vec<_>>();
            Options::parse(&args).err().unwrap().code
        };
        for flags in [
            &["window", "--stock-top-reload-png", "shirt.png"][..],
            &[
                "window",
                "--scene",
                "s.json",
                "--script",
                "edit.rozz",
                "--stock-top-reload-png",
                "shirt.png",
            ],
            &[
                "window",
                "--scene",
                "s.json",
                "--commands",
                "edit.json",
                "--stock-top-reload-png",
                "shirt.png",
            ],
            &[
                "render",
                "--scene",
                "s.json",
                "--stock-top-reload-png",
                "shirt.png",
            ],
            &[
                "window",
                "--scene",
                "s.json",
                "--stock-top-reload-png",
                "../shirt.png",
            ],
            &[
                "window",
                "--scene",
                "s.json",
                "--stock-top-reload-png",
                "https://example.com/shirt.png",
            ],
            &[
                "window",
                "--scene",
                "s.json",
                "--stock-top-reload-png",
                "shirt.jpg",
            ],
        ] {
            assert_eq!(parse_error(flags), "usage", "{flags:?}");
        }
        let args = [
            "window",
            "--scene",
            "s.json",
            "--stock-top-reload-png",
            "цвет ткани.PNG",
        ]
        .map(str::to_owned);
        let opts = Options::parse(&args).expect("a direct path needs no file or display at parse");
        assert_eq!(opts.stock_top_reload_png, Some("цвет ткани.PNG"));
        assert_eq!(
            parse_error(&[
                "window",
                "--scene",
                "a.png",
                "--stock-top-reload-png",
                "a.png"
            ]),
            "input_conflict"
        );
    }
}

#[cfg(all(
    test,
    feature = "desktop",
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
mod indexed_window_tests;

#[cfg(all(test, feature = "desktop"))]
mod compact_uv_depth_tests;

#[cfg(all(
    test,
    feature = "desktop",
    any(target_os = "linux", windows),
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
mod skeletal_snapshot_depth_tests;
