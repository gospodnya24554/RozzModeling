//! Local, newline-framed MCP bridge.
//!
//! Modern MCP 2026-07-28 is request-scoped. Earlier MCP clients use
//! initialize/initialized. In either era, a scene is an explicit bounded
//! application handle, never an implicit conversation or a filesystem path.

#[path = "mcp_creature_clip.rs"]
mod creature_clip;
#[path = "mcp_triangle_crossings.rs"]
mod crossings;
#[path = "mcp_custom_pose_preview.rs"]
mod custom_pose;
#[path = "mcp_preview_draft.rs"]
mod draft;
#[path = "mcp_multi_view.rs"]
mod multi_view;
#[path = "mcp_visible_receipt.rs"]
mod visible;

#[cfg(feature = "desktop")]
#[path = "mcp_editor_live.rs"]
mod editor_live;
#[cfg(feature = "desktop")]
pub(crate) use editor_live::EditorBridgeConfig;

use crate::{
    render::Renderer,
    rig::surface::{self, SurfaceRay, DIRECTION_ARG, ORIGIN_ARG},
    scene::{
        Generated, Geometry, PickProfile, Scene, SceneError, MAX_COMMAND_BYTES, MAX_SCENE_BYTES,
    },
};
use serde::{ser::SerializeMap, Serialize, Serializer};
use serde_json::{json, Map, Value};
use std::{
    collections::{hash_map::RandomState, HashMap, VecDeque},
    error::Error,
    hash::BuildHasher,
    io::{self, BufRead, BufWriter, Write},
    time::{Duration, Instant},
};

const MODERN: &str = "2026-07-28";
const LEGACY: &[&str] = &["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];
const PROTOCOL: &str = "io.modelcontextprotocol/protocolVersion";
const CLIENT_CAPABILITIES: &str = "io.modelcontextprotocol/clientCapabilities";
const SERVER_INFO: &str = "io.modelcontextprotocol/serverInfo";
const INSTRUCTIONS: &str = "Open a scene, keep its scene_id, inspect or validate, then apply changes using its current revision. Preview is an in-memory image. All edits are temporary; inspect with full=true to retrieve the project JSON.";
const MAX_FRAME: usize = 384 * 1024;
const MAX_SCENES: usize = 4;
const MAX_HISTORY: usize = 12;
const HISTORY_BYTES: usize = 2 * MAX_SCENE_BYTES;
const SCENE_IDLE: Duration = Duration::from_secs(3600);
const MAX_REVISION: u64 = (1 << 53) - 1;
const MIN_PREVIEW: u32 = 32;
const MAX_PREVIEW: u32 = 512;
const DEFAULT_WIDTH: u32 = 480;
const DEFAULT_HEIGHT: u32 = 270;
const MAX_PNG_BYTES: usize = 800 * 1024;
const MAX_TOOL_TOKENS: f64 = 96.;
const TOOL_TOKENS_PER_SECOND: f64 = 24.;

type Object = Map<String, Value>;
type Checked<T> = Result<T, SceneError>;
type Rpc<T> = Result<T, RpcError>;
type Images = [Option<String>; 4];

pub fn serve(scene: Scene) -> Result<(), Box<dyn Error>> {
    serve_io(
        scene,
        io::stdin().lock(),
        BufWriter::new(io::stdout().lock()),
    )
}

/// Service starts with caller-provided data, doesn't reopen it, and writes only
/// protocol messages to the supplied output. EOF is a successful shutdown.
pub(crate) fn serve_io(
    scene: Scene,
    mut input: impl BufRead,
    mut output: impl Write,
) -> Result<(), Box<dyn Error>> {
    let mut service = Service::new(scene)?;
    let mut frame = Vec::with_capacity(8 * 1024);
    loop {
        let response = match read_frame(&mut input, &mut frame)? {
            Frame::End => return Ok(()),
            Frame::Oversize => Some(
                RpcError::new(-32600, "message exceeds the 384 KiB stdio frame limit")
                    .response(None),
            ),
            Frame::Unterminated => {
                Some(RpcError::new(-32700, "unterminated stdio frame").response(None))
            }
            Frame::Complete if frame.iter().all(u8::is_ascii_whitespace) => continue,
            Frame::Complete => match serde_json::from_slice::<Value>(&frame) {
                Ok(message) => service.message(&message),
                Err(_) => Some(RpcError::new(-32700, "invalid JSON").response(None)),
            },
        };
        if let Some(response) = response {
            serde_json::to_writer(&mut output, &response)?;
            output.write_all(b"\n")?;
            output.flush()?;
        }
    }
}

enum Frame {
    End,
    Complete,
    Oversize,
    Unterminated,
}

fn read_frame(input: &mut impl BufRead, out: &mut Vec<u8>) -> io::Result<Frame> {
    out.clear();
    let mut too_big = false;
    loop {
        let next = match input.fill_buf() {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            other => other?,
        };
        if next.is_empty() {
            return Ok(if too_big {
                Frame::Oversize
            } else if out.is_empty() {
                Frame::End
            } else {
                Frame::Unterminated
            });
        }
        let newline = next.iter().position(|&b| b == b'\n');
        let len = newline.unwrap_or(next.len());
        if !too_big {
            if out.len() + len > MAX_FRAME {
                // Discard without growing the input buffer; resynchronize at LF.
                too_big = true;
            } else {
                out.extend_from_slice(&next[..len]);
            }
        }
        input.consume(len + usize::from(newline.is_some()));
        if newline.is_some() {
            return Ok(if too_big {
                Frame::Oversize
            } else {
                Frame::Complete
            });
        }
    }
}

struct RpcError {
    code: i32,
    message: &'static str,
    data: Option<Value>,
}

impl RpcError {
    fn new(code: i32, message: &'static str) -> Self {
        Self {
            code,
            message,
            data: None,
        }
    }

    fn params(message: &'static str) -> Self {
        Self::new(-32602, message)
    }

    fn response(self, id: Option<&Value>) -> Value {
        let mut response = json!({
            "jsonrpc":"2.0",
            "error":{"code":self.code,"message":self.message}
        });
        if let Some(id) = id {
            response["id"] = id.clone();
        }
        if let Some(data) = self.data {
            response["error"]["data"] = data;
        }
        response
    }
}

fn problem(code: &'static str, path: &str, message: impl Into<String>) -> SceneError {
    SceneError {
        code,
        path: path.to_owned(),
        message: message.into(),
    }
}

fn bad_arg(path: &str, message: &'static str) -> SceneError {
    problem("invalid_arguments", path, message)
}

#[derive(Clone, Copy)]
enum Era {
    Unselected,
    Modern,
    Legacy { version: &'static str, ready: bool },
}

#[derive(Default)]
struct GpuCache {
    #[cfg(feature = "gpu")]
    renderer: Option<crate::gpu::GpuRenderer>,
    #[cfg(feature = "gpu")]
    uploaded: Option<(String, u64)>,
}

struct GpuFrame {
    pixels: Vec<u32>,
    meta: Value,
}

impl GpuCache {
    #[cfg(feature = "gpu")]
    #[allow(clippy::too_many_arguments)]
    fn render(
        &mut self,
        session_id: &str,
        revision: u64,
        world: &Generated,
        camera: &crate::scene::Camera,
        width: u32,
        height: u32,
        path: &str,
    ) -> Checked<GpuFrame> {
        if self.renderer.is_none() {
            let mut gpu = crate::gpu::GpuRenderer::new()
                .map_err(|e| problem("gpu_unavailable", path, e.to_string()))?;
            let _ = gpu.set_shadow_angle_degrees(1.5);
            self.renderer = Some(gpu);
        }
        let gpu = self.renderer.as_mut().unwrap();
        let key = (session_id.to_owned(), revision);
        let upload_ms = if self.uploaded.as_ref() != Some(&key) {
            let t0 = Instant::now();
            let prepared = crate::gpu::Prepared::new(world)
                .map_err(|e| problem("render", path, e.to_string()))?;
            let _ = gpu.solve_and_upload_gi(world, 32, 12);
            gpu.upload_prepared(prepared)
                .map_err(|e| problem("render", path, e.to_string()))?;
            self.uploaded = Some(key);
            t0.elapsed().as_secs_f64() * 1000.0
        } else {
            0.0
        };
        let t_render = Instant::now();
        let pixels = gpu
            .with_rgba(camera, &world.light, width, height, |data, pitch| {
                let mut out = Vec::with_capacity((width as usize) * (height as usize));
                for row in data.chunks_exact(pitch).take(height as usize) {
                    for px in row[..width as usize * 4].as_chunks::<4>().0 {
                        out.push(u32::from_be_bytes([0, px[0], px[1], px[2]]));
                    }
                }
                out
            })
            .map_err(|e| problem("render", path, e.to_string()))?;
        let render_ms = t_render.elapsed().as_secs_f64() * 1000.0;
        let meta = json!({
            "backend": "gpu",
            "adapter": gpu.adapter_name(),
            "adapter_is_software": gpu.is_software(),
            "samples_per_pixel": gpu.sample_count(),
            "upload_ms": (upload_ms * 100.0).round() / 100.0,
            "render_ms": (render_ms * 100.0).round() / 100.0,
            "renderer_bytes": gpu.allocated_bytes(),
        });
        Ok(GpuFrame { pixels, meta })
    }

    #[cfg(not(feature = "gpu"))]
    #[allow(clippy::too_many_arguments)]
    fn render(
        &mut self,
        _session_id: &str,
        _revision: u64,
        _world: &Generated,
        _camera: &crate::scene::Camera,
        _width: u32,
        _height: u32,
        path: &str,
    ) -> Checked<GpuFrame> {
        Err(problem(
            "gpu_unavailable",
            path,
            "this build was compiled without the gpu feature",
        ))
    }
}

fn backend_arg(args: &Object) -> Checked<bool> {
    match args.get("backend") {
        None => Ok(false),
        Some(v) => match v.as_str() {
            Some("cpu") => Ok(false),
            Some("gpu") => Ok(true),
            _ => Err(bad_arg("backend", "expected \"cpu\" or \"gpu\"")),
        },
    }
}

struct Service {
    initial: Scene,
    era: Era,
    tools: Value,
    sessions: HashMap<String, Session>,
    handles: RandomState,
    serial: u64,
    pick_serial: u64,
    cached: Option<CachedWorld>,
    renderer: Renderer,
    gpu: GpuCache,
    tool_tokens: f64,
    tool_clock: Instant,
}

impl Service {
    fn new(initial: Scene) -> Result<Self, Box<dyn Error>> {
        initial.validate_persistable()?;
        Ok(Self {
            initial,
            era: Era::Unselected,
            tools: tool_list()?,
            sessions: HashMap::new(),
            handles: RandomState::new(),
            serial: 0,
            pick_serial: 0,
            cached: None,
            renderer: Renderer::new(),
            gpu: GpuCache::default(),
            tool_tokens: MAX_TOOL_TOKENS,
            tool_clock: Instant::now(),
        })
    }

    fn message(&mut self, message: &Value) -> Option<Value> {
        let id = message.get("id");
        let valid_id = id.filter(|i| i.is_string() || i.is_i64() || i.is_u64());
        let Some(method) = message["method"].as_str().filter(|m| !m.is_empty()) else {
            return Some(RpcError::new(-32600, "expected a JSON-RPC request").response(valid_id));
        };
        if message["jsonrpc"] != "2.0" || id.is_some() != valid_id.is_some() {
            return Some(
                RpcError::new(-32600, "invalid JSON-RPC version or ID").response(valid_id),
            );
        }
        // Notifications cannot invoke methods that modify scene state.
        if id.is_none() {
            let params_ok = message.get("params").is_none_or(|p| {
                p.as_object()
                    .is_some_and(|args| rpc_keys(args, &[]).is_ok())
            });
            if let ("notifications/initialized", Era::Legacy { ready, .. }, true) =
                (method, &mut self.era, params_ok)
            {
                *ready = true;
            }
            return None;
        }
        let id = valid_id.expect("a request ID passed validation");
        let empty = Object::new();
        let result = match message.get("params") {
            None => self.request(method, &empty),
            Some(Value::Object(params)) => self.request(method, params),
            _ => Err(RpcError::params("params must be an object")),
        };
        Some(match result {
            Ok(result) => {
                let mut response = json!({"jsonrpc":"2.0","id":id});
                response["result"] = result;
                response
            }
            Err(error) => error.response(Some(id)),
        })
    }

    fn request(&mut self, method: &str, params: &Object) -> Rpc<Value> {
        let version = params.get("_meta").and_then(|m| m.get(PROTOCOL));
        let modern =
            method == "server/discover" || version.is_some() || matches!(self.era, Era::Modern);
        if modern {
            if matches!(self.era, Era::Legacy { .. }) {
                return Err(RpcError::params(
                    "legacy protocol already negotiated on this pipe",
                ));
            }
            let version = version.and_then(Value::as_str).ok_or_else(|| {
                RpcError::params("params._meta must include the MCP protocol version")
            })?;
            if version != MODERN {
                return Err(RpcError {
                    code: -32022,
                    message: "Unsupported protocol version",
                    data: Some(json!({"supported":[MODERN],"requested":version})),
                });
            }
            if !params["_meta"][CLIENT_CAPABILITIES].is_object() {
                return Err(RpcError::params(
                    "params._meta must include client capabilities",
                ));
            }
            self.era = Era::Modern;
        } else if method == "initialize" {
            return self.initialize(params);
        } else if method != "ping" && !matches!(self.era, Era::Legacy { ready: true, .. }) {
            return Err(RpcError::params(
                "initialize and send notifications/initialized, or supply modern MCP metadata",
            ));
        }
        let mut result = match method {
            "server/discover" => {
                rpc_keys(params, &[])?;
                json!({
                    "supportedVersions":[MODERN],
                    "capabilities":{"tools":{}},
                    "instructions":INSTRUCTIONS,
                    "ttlMs":3600000,
                    "cacheScope":"public"
                })
            }
            "ping" => {
                rpc_keys(params, &[])?;
                json!({})
            }
            "tools/list" => {
                // This fixed catalog fits on one page, so there are no valid cursors.
                rpc_keys(params, &["cursor"])?;
                if params.contains_key("cursor") {
                    return Err(RpcError::params("unknown tools/list cursor"));
                }
                let mut result = json!({"tools":self.tools});
                if modern {
                    result["ttlMs"] = json!(3_600_000);
                    result["cacheScope"] = json!("public");
                }
                result
            }
            "tools/call" => self.call(params)?,
            _ => return Err(RpcError::new(-32601, "method not found")),
        };
        if modern {
            result["resultType"] = json!("complete");
            result["_meta"] = json!({SERVER_INFO:implementation()});
        } else if matches!(self.era, Era::Legacy { version, .. } if LEGACY[2..].contains(&version))
        {
            result.as_object_mut().unwrap().remove("structuredContent");
        }
        Ok(result)
    }

    fn initialize(&mut self, params: &Object) -> Rpc<Value> {
        if !matches!(self.era, Era::Unselected) {
            return Err(RpcError::new(-32600, "MCP connection already initialized"));
        }
        let requested = params
            .get("protocolVersion")
            .and_then(Value::as_str)
            .ok_or_else(|| RpcError::params("initialize requires protocolVersion"))?;
        if !params.get("capabilities").is_some_and(Value::is_object)
            || !params
                .get("clientInfo")
                .is_some_and(|i| i["name"].is_string() && i["version"].is_string())
        {
            return Err(RpcError::params(
                "initialize requires capabilities and clientInfo",
            ));
        }
        let version = LEGACY
            .iter()
            .copied()
            .find(|v| *v == requested)
            .unwrap_or(LEGACY[0]);
        self.era = Era::Legacy {
            version,
            ready: false,
        };
        Ok(json!({
            "protocolVersion":version,
            "capabilities":{"tools":{}},
            "serverInfo":implementation(),
            "instructions":INSTRUCTIONS
        }))
    }

    fn call(&mut self, params: &Object) -> Rpc<Value> {
        rpc_keys(params, &["name", "arguments"])?;
        let name = params
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| RpcError::params("tools/call requires a tool name"))?;
        let tool = Tool::parse(name).ok_or_else(|| RpcError::params("unknown tool"))?;
        let empty = Object::new();
        let args = match params.get("arguments") {
            None => &empty,
            Some(Value::Object(args)) => args,
            _ => return Err(RpcError::params("arguments must be an object")),
        };
        let result = self.execute(tool, args);
        Ok(match result {
            Ok((data, image)) => tool_result(data, image, false),
            Err(e) => tool_result(json!({"error":e}), Default::default(), true),
        })
    }

    fn execute(&mut self, tool: Tool, args: &Object) -> Checked<(Value, Images)> {
        let now = Instant::now();
        let fee = match tool {
            Tool::PreviewDraft | Tool::PreviewAngles => 18.,
            Tool::LocatePaintedTexel | Tool::LocatePaintedSample => 8.,
            Tool::PickRigSurface => 2.,
            Tool::LocateStaticAnchor => 4.,
            Tool::Preview
                if args.contains_key(custom_pose::ARG)
                    || args.contains_key(creature_clip::ARG)
                    || args.get("pick_receipt") == Some(&Value::Bool(true))
                    || args.get("painted_pick_receipt") == Some(&Value::Bool(true))
                    || args.get("painted_sample_receipt") == Some(&Value::Bool(true)) =>
            {
                10.
            }
            Tool::Preview => 6.,
            Tool::Validate if args.get("quality") == Some(&Value::Bool(true)) => 12.,
            Tool::CheckTriangleCrossings => 12.,
            Tool::Apply | Tool::ApplyScript | Tool::Validate => 3.,
            _ => 1.,
        };
        self.tool_tokens = (self.tool_tokens
            + now.duration_since(self.tool_clock).as_secs_f64() * TOOL_TOKENS_PER_SECOND)
            .min(MAX_TOOL_TOKENS);
        self.tool_clock = now;
        if self.tool_tokens < fee {
            return Err(problem(
                "rate_limited",
                "tool",
                "too many tool calls; retry shortly",
            ));
        }
        self.tool_tokens -= fee;
        self.sessions
            .retain(|_, s| now.duration_since(s.touched) < SCENE_IDLE);
        if self
            .cached
            .as_ref()
            .is_some_and(|c| !self.sessions.contains_key(&c.id))
        {
            self.cached = None;
        }

        if args.keys().any(|key| !tool.args().contains(&key.as_str())) {
            return Err(bad_arg(
                "arguments",
                "unexpected argument field; see tools/list for accepted fields",
            ));
        }
        // Both render entry points get mutable scratch, including a failing
        // draft preflight. A handle/write attempt is conservatively a new
        // activity too. Cache-only evictions drop their resident lease.
        // The painted draft verifies its lease read-only before its own
        // invalidation. All the older tool/invalidation paths stay the same.
        if (tool == Tool::PreviewDraft && !args.contains_key(draft::PAINTED_SOURCE))
            || matches!(
                tool,
                Tool::Preview
                    | Tool::PreviewAngles
                    | Tool::Apply
                    | Tool::ApplyScript
                    | Tool::Undo
                    | Tool::Redo
                    | Tool::Open
                    | Tool::Close
            )
        {
            visible::invalidate(&mut self.cached);
        }
        if tool == Tool::ListPresets {
            return Ok((crate::script::preset_catalog(), Default::default()));
        }
        if tool == Tool::RtInfo {
            #[cfg(feature = "gpu")]
            let adapters = crate::rt_driver::adapters();
            #[cfg(not(feature = "gpu"))]
            let adapters = json!([]);
            return Ok((
                json!({
                    "gpu_feature": cfg!(feature = "gpu"),
                    "hardware_clas": false,
                    "cluster_lod_backend": "cluster_dag_portable",
                    "hdr_pipeline": "rgba16f_linear_hdr",
                    "tonemapper": "agx_punchy_hdr_single_pass",
                    "ao_mode": "xegtao_horizon_normal_multibounce",
                    "max_texture_edge": 8192,
                    "max_render_edge": 8192,
                    "max_import_bytes": crate::import::MAX_IMPORT_BYTES,
                    "skin_sss": "wrap_hemoglobin_backlit_dual_lobe_textured_and_procedural",
                    "adapters": adapters,
                }),
                Default::default(),
            ));
        }
        if tool == Tool::AiBridge {
            let action = args
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("status");
            match action {
                "status" => return Ok((crate::ai_bridge::provider_status(), Default::default())),
                "list_assets" => {
                    return Ok((crate::ai_bridge::list_dropin_assets(), Default::default()))
                }
                "inspect_glb" => {
                    use base64::{engine::general_purpose::STANDARD, Engine};
                    let glb_bytes = if let Some(b64) = args.get("glb_base64").and_then(Value::as_str) {
                        STANDARD
                            .decode(b64)
                            .map_err(|e| problem("invalid_glb", "glb_base64", e.to_string()))?
                    } else if let Some(raw_path) = args.get("path").and_then(Value::as_str) {
                        let resolved = crate::ai_bridge::resolve_glb_path(raw_path)
                            .map_err(|e| problem("invalid_glb", "path", e))?;
                        std::fs::read(&resolved)
                            .map_err(|e| problem("io", "path", e.to_string()))?
                    } else {
                        return Err(bad_arg("path", "provide either 'path' or 'glb_base64'"));
                    };
                    let rig = crate::ai_bridge::inspect_glb_rig(&glb_bytes)
                        .map_err(|e| problem("invalid_glb", "inspect_glb", e))?;
                    return Ok((json!({"ok": true, "bytes": glb_bytes.len(), "rig": rig.to_json()}), Default::default()));
                }
                "generate_3d" | "generate_human_mpfb" => {
                    // Handled below with session mutation when scene_id is supplied.
                }
                _ => {
                    return Err(bad_arg(
                        "action",
                        "expected 'status', 'list_assets', 'inspect_glb', 'generate_3d', or 'generate_human_mpfb'",
                    ))
                }
            }
        }
        if tool == Tool::Open {
            if self.sessions.len() >= MAX_SCENES {
                return Err(problem(
                    "scene_limit",
                    "scene_id",
                    "four scenes are open; close one first",
                ));
            }
            // RandomState seeds hashing from the OS. The random-looking IDs
            // namespace short-lived handles on this private stdio process.
            let id = loop {
                self.serial = self.serial.wrapping_add(1);
                let a = self.handles.hash_one((self.serial, 0_u8));
                let b = self.handles.hash_one((self.serial, 1_u8));
                let candidate = format!("scene_{a:016x}{b:016x}");
                if !self.sessions.contains_key(&candidate) {
                    break candidate;
                }
            };
            let session = Session::new(self.initial.clone(), now);
            let data = session.status(&id);
            self.sessions.insert(id, session);
            return Ok((data, Default::default()));
        }
        let id = args
            .get("scene_id")
            .and_then(Value::as_str)
            .filter(|s| {
                s.len() == 38
                    && s.starts_with("scene_")
                    && s.as_bytes()[6..].iter().all(u8::is_ascii_hexdigit)
            })
            .ok_or_else(|| bad_arg("scene_id", "expected a handle returned by scene_open"))?;
        if tool == Tool::Close {
            self.sessions.remove(id).ok_or_else(unknown_scene)?;
            if self.cached.as_ref().is_some_and(|c| c.id == id) {
                self.cached = None;
            }
            return Ok((json!({"scene_id":id,"closed":true}), Default::default()));
        }
        let session = self.sessions.get_mut(id).ok_or_else(unknown_scene)?;
        session.touched = now;
        let mut images: Images = Default::default();
        let data = match tool {
            Tool::Inspect => {
                let full = match args.get("full") {
                    Some(v) => v
                        .as_bool()
                        .ok_or_else(|| bad_arg("full", "expected a boolean"))?,
                    None => false,
                };
                let mut data = session.status(id);
                data["scene"] = describe(&session.scene, full)?;
                data["complete_project"] = json!(
                    full || !session
                        .scene
                        .objects
                        .iter()
                        .any(|obj| has_mesh(&obj.geometry))
                );
                data
            }
            Tool::InspectRig => {
                if args.contains_key("expected_revision") {
                    session.require_revision(args)?;
                }
                let actor = actor_argument(args)?;
                let creature = match actor {
                    Some(id) => crate::creature::selected(&session.scene, Some(id))?,
                    None => None,
                };
                let mut data = session.status(id);
                data["rig"] = if let Some(creature) = creature {
                    crate::creature::inspect(creature)?
                } else {
                    let rig = crate::rig::inspect_scene(&session.scene, actor)?;
                    serde_json::to_value(rig)
                        .map_err(|e| problem("encoding", "rig", e.to_string()))?
                };
                data
            }
            Tool::PickRigSurface => {
                let actor = actor_argument(args)?;
                let ray = SurfaceRay::new(
                    surface_triple(args, ORIGIN_ARG)?,
                    surface_triple(args, DIRECTION_ARG)?,
                )?;
                let point = surface::lookup(&session.scene, actor, ray)?;
                let mut data = session.status(id);
                data["surface"] = serde_json::to_value(point)
                    .map_err(|e| problem("encoding", "surface", e.to_string()))?;
                data
            }
            Tool::Apply | Tool::ApplyScript => {
                let revision = session.next_revision(args)?;
                let draft = if tool == Tool::ApplyScript {
                    let text = args.get("script").and_then(Value::as_str).ok_or_else(|| {
                        bad_arg("script", "expected a RozzModeling script string")
                    })?;
                    let compiled = crate::script::compile(text)?;
                    let mut next = session.scene.clone();
                    next.apply_json(&compiled)?;
                    next
                } else {
                    let command = args
                        .get("batch")
                        .ok_or_else(|| bad_arg("batch", "expected a command batch"))?;
                    edit(&session.scene, command)?
                };
                let changed = draft != session.scene;
                if changed {
                    self.cached = None; // Do not hold two generated worlds.
                    let world = draft.generate()?;
                    session.install(revision, draft)?;
                    self.cached = Some(CachedWorld {
                        id: id.to_owned(),
                        revision,
                        world,
                        visible: None,
                    });
                }
                let mut data = session.status(id);
                data["changed"] = json!(changed);
                data["geometry"] = geometry_stats(cached_world(&mut self.cached, session, id)?);
                if session.scene.saved_pose_owner().is_some()
                    || session.scene.custom_joint_owner().is_some()
                {
                    data["geometry_scope"] = json!("bind_only");
                }
                data
            }
            Tool::Undo | Tool::Redo => {
                let revision = session.next_revision(args)?;
                session.travel(revision, tool == Tool::Undo)?;
                session.status(id)
            }
            Tool::Validate => {
                let mut data = session.status(id);
                data["valid"] = json!(true);
                data["proposed"] = json!(args.contains_key("batch"));
                let with_quality = args
                    .get("quality")
                    .map(|v| {
                        v.as_bool()
                            .ok_or_else(|| bad_arg("quality", "expected a boolean"))
                    })
                    .transpose()?
                    .unwrap_or(false);
                let proposed_world;
                let (world, bind_only) = if let Some(batch) = args.get("batch") {
                    self.cached = None;
                    let draft = edit(&session.scene, batch)?;
                    let custom = draft.custom_joint_owner();
                    if let Some(actor) = custom.filter(|_| with_quality) {
                        actor.require_no_custom_joint()?;
                    }
                    let posed = draft.saved_pose_owner().is_some() || custom.is_some();
                    proposed_world = draft.generate()?;
                    (&proposed_world, posed)
                } else {
                    let custom = session.scene.custom_joint_owner();
                    if let Some(actor) = custom.filter(|_| with_quality) {
                        actor.require_no_custom_joint()?;
                    }
                    (
                        cached_world(&mut self.cached, session, id)?,
                        session.scene.saved_pose_owner().is_some() || custom.is_some(),
                    )
                };
                data["geometry"] = geometry_stats(world);
                data["health"] = multi_view::geometry_health(world);
                if bind_only {
                    data["geometry_scope"] = json!("bind_only");
                }
                if with_quality {
                    data["assessment"] = crate::quality::report(world)?;
                }
                data
            }
            Tool::LocateStaticAnchor | Tool::LocatePaintedTexel | Tool::LocatePaintedSample => {
                let profile = match tool {
                    Tool::LocateStaticAnchor => PickProfile::StaticAnchor,
                    Tool::LocatePaintedTexel => PickProfile::NearestTexel,
                    _ => PickProfile::PaintedSample,
                };
                visible::locate(
                    session,
                    id,
                    args,
                    self.cached.as_ref(),
                    &self.renderer,
                    profile,
                )?
            }
            Tool::CheckTriangleCrossings => crossings::check(session, id, args)?,
            Tool::PreviewDraft => {
                return draft::execute(session, id, args, &mut self.cached, &mut self.renderer);
            }
            Tool::Preview => {
                let use_gpu = backend_arg(args)?;
                let width = dimension(args, "width", DEFAULT_WIDTH)?;
                let height = dimension(args, "height", DEFAULT_HEIGHT)?;
                let yaw = match args.get("yaw_deg") {
                    None => 0.0,
                    Some(v) => v
                        .as_f64()
                        .filter(|n| (-180.0..=180.0).contains(n))
                        .ok_or_else(|| bad_arg("yaw_deg", "expected a number from -180 to 180"))?
                        as f32,
                };
                let saved = args
                    .get("saved_joint_pose")
                    .map(|v| {
                        v.as_bool()
                            .ok_or_else(|| bad_arg("saved_joint_pose", "expected a boolean"))
                    })
                    .transpose()?
                    .unwrap_or(false);
                let requested_actor = actor_argument(args)?;
                let profile = visible::requested_profile(args)?;
                if use_gpu
                    && (saved
                        || profile.is_some()
                        || args.contains_key(creature_clip::ARG)
                        || args.contains_key(custom_pose::ARG))
                {
                    return Err(bad_arg(
                        "backend",
                        "gpu preview cannot combine with saved_joint_pose, custom/creature poses, or pick receipts",
                    ));
                }
                if args.contains_key(creature_clip::ARG) {
                    if saved || profile.is_some() || args.contains_key(custom_pose::ARG) {
                        return Err(creature_clip::incompatible());
                    }
                    return creature_clip::execute(
                        session,
                        id,
                        args,
                        requested_actor,
                        (width, height, yaw),
                        &mut self.cached,
                        &mut self.renderer,
                    );
                }
                if args.contains_key(custom_pose::ARG) {
                    if saved || profile.is_some() {
                        return Err(bad_arg(
                            custom_pose::ARG,
                            "cannot combine the named custom pose with saved_joint_pose:true or a committed pick receipt",
                        ));
                    }
                    return custom_pose::execute(
                        session,
                        id,
                        args,
                        requested_actor,
                        (width, height, yaw),
                        &mut self.cached,
                        &mut self.renderer,
                    );
                }
                if let Some(profile) = profile {
                    if saved || requested_actor.is_some() {
                        return Err(problem("pick_scope", "preview",
                            "a visible receipt is only available for the committed static CPU preview"));
                    }
                    // Reuse the published authored-pose guard too: an opt-in
                    // must not silently omit a saved pose or weighted joint.
                    session.scene.require_no_authored_rig_pose()?;
                    return visible::capture(
                        session,
                        id,
                        visible::PickView {
                            width,
                            height,
                            yaw,
                            profile,
                        },
                        &mut self.cached,
                        &mut self.renderer,
                        (&self.handles, &mut self.pick_serial),
                    );
                }
                let held_world;
                let mut held_report = None;
                let world = if saved {
                    let explicit = requested_actor.ok_or_else(|| {
                        bad_arg("actor", "select the actor with the saved joint pose")
                    })?;
                    let actor = crate::rig::direct_actor(&session.scene, Some(explicit))?;
                    self.cached = None;
                    let (built, report) = crate::rig::saved_pose_world(&session.scene, actor)?;
                    held_world = built;
                    held_report = Some(report);
                    &held_world
                } else {
                    if requested_actor.is_some() {
                        return Err(bad_arg("actor", "actor requires saved_joint_pose:true"));
                    }
                    session.scene.require_no_authored_rig_pose()?;
                    cached_world(&mut self.cached, session, id)?
                };
                let camera = preview_camera(world.camera, yaw);
                let (png, gpu_meta) = if use_gpu {
                    let frame = self.gpu.render(
                        id,
                        session.revision,
                        world,
                        &camera,
                        width,
                        height,
                        "preview",
                    )?;
                    let png = encode_png(width, height, &frame.pixels)
                        .map_err(|e| problem("image_budget", "preview", e.to_string()))?;
                    (png, Some(frame.meta))
                } else {
                    let pixels = self
                        .renderer
                        .render(world, &camera, width, height)
                        .map_err(|e| problem("render", "preview", e.to_string()))?;
                    let png = encode_png(width, height, pixels)
                        .map_err(|e| problem("image_budget", "preview", e.to_string()))?;
                    (png, None)
                };
                let mut data = session.status(id);
                data["width"] = json!(width);
                data["height"] = json!(height);
                data["png_bytes"] = json!(png.len());
                data["camera"] = json!(camera);
                data["yaw_deg"] = json!(yaw);
                data["backend"] = json!(if use_gpu { "gpu" } else { "cpu" });
                if let Some(meta) = gpu_meta {
                    data["gpu"] = meta;
                }
                if let Some(report) = held_report {
                    data["joint_pose"] = json!(report);
                }
                images[0] = Some(base64(&png));
                data
            }
            Tool::PreviewAngles => {
                let use_gpu = backend_arg(args)?;
                return multi_view::render(
                    session,
                    id,
                    args,
                    &mut self.cached,
                    &mut self.renderer,
                    use_gpu.then_some(&mut self.gpu),
                );
            }
            Tool::MegaGeoStats => {
                let error_px = match args.get("error_px") {
                    None => 2.0f32,
                    Some(v) => v
                        .as_f64()
                        .filter(|n| n.is_finite() && (0.0..=64.0).contains(n))
                        .ok_or_else(|| bad_arg("error_px", "expected a number in 0..=64"))?
                        as f32,
                };
                let tri_budget = match args.get("tri_budget") {
                    None => 0usize,
                    Some(v) => v.as_u64().filter(|&n| n <= 10_000_000).ok_or_else(|| {
                        bad_arg("tri_budget", "expected an integer in 0..=10000000")
                    })? as usize,
                };
                let width = dimension(args, "width", DEFAULT_WIDTH)?;
                let height = dimension(args, "height", DEFAULT_HEIGHT)?;
                let yaw = match args.get("yaw_deg") {
                    None => 0.0f32,
                    Some(v) => v
                        .as_f64()
                        .filter(|n| n.is_finite() && (-180.0..=180.0).contains(n))
                        .ok_or_else(|| bad_arg("yaw_deg", "expected a number from -180 to 180"))?
                        as f32,
                };
                let world = cached_world(&mut self.cached, session, id)?;
                let mut pos = Vec::new();
                let mut ix = Vec::new();
                for mesh in &world.meshes {
                    let base = pos.len() as u32;
                    for v in &mesh.vertices {
                        pos.push(v.position.to_array());
                    }
                    for &idx in &mesh.indices {
                        ix.push(base + idx);
                    }
                }
                let dag = rozz_mega_geo::ClusterDag::build(&pos, &ix)
                    .map_err(|e| problem("mega_geo", "mega_geo_stats", e))?;
                let camera = preview_camera(world.camera, yaw);
                let view = rozz_mega_geo::CameraView {
                    eye: camera.eye.to_array(),
                    target: camera.target.to_array(),
                    up: [0.0, 1.0, 0.0],
                    fov_y_deg: camera.fov_y_deg,
                    aspect: width as f32 / height as f32,
                    height_px: height,
                    near: 0.05,
                    far: 500.0,
                };
                let stats = dag.select_cut(&view, error_px, tri_budget);
                let mut data = session.status(id);
                data["mega_geo"] = json!({
                    "backend": "cluster_dag_portable",
                    "hardware_clas": stats.hardware_clas,
                    "levels": dag.levels,
                    "build_ms": (dag.build_ms * 100.0).round() / 100.0,
                    "select_ms": (stats.select_ms * 1000.0).round() / 1000.0,
                    "total_clusters": stats.total_clusters,
                    "active_clusters": stats.active_clusters,
                    "culled_frustum": stats.culled_frustum,
                    "culled_backface": stats.culled_backface,
                    "lod_collapsed": stats.lod_collapsed,
                    "source_triangles": stats.source_triangles,
                    "active_triangles": stats.active_triangles,
                    "reduction_ratio": stats.reduction_ratio,
                    "blas_unique": stats.blas_unique,
                    "blas_reused_shared": stats.blas_reused_shared,
                    "clas_bytes": stats.clas_bytes,
                    "active_clas_bytes": stats.active_clas_bytes,
                    "flat_bvh_bytes": stats.flat_bvh_bytes,
                    "memory_saved_pct": stats.memory_saved_pct,
                    "error_px": stats.error_px,
                    "tri_budget": stats.tri_budget,
                });
                data
            }
            Tool::GiCascade => {
                let grid_dim = match args.get("grid_dim") {
                    None => 20usize,
                    Some(v) => v
                        .as_u64()
                        .filter(|&n| (8..=36).contains(&n))
                        .ok_or_else(|| bad_arg("grid_dim", "expected an integer in 8..=36"))?
                        as usize,
                };
                let levels = match args.get("levels") {
                    None => 3usize,
                    Some(v) => v
                        .as_u64()
                        .filter(|&n| (1..=4).contains(&n))
                        .ok_or_else(|| bad_arg("levels", "expected an integer in 1..=4"))?
                        as usize,
                };
                let world = cached_world(&mut self.cached, session, id)?;
                let mut pos = Vec::new();
                let mut ix = Vec::new();
                let mut tri_colors = Vec::new();
                for mesh in &world.meshes {
                    let base = pos.len() as u32;
                    for v in &mesh.vertices {
                        pos.push(v.position.to_array());
                    }
                    let col = mesh.material.base_color.to_array();
                    for tri in mesh.indices.as_chunks::<3>().0 {
                        ix.extend_from_slice(&[base + tri[0], base + tri[1], base + tri[2]]);
                        tri_colors.push(col);
                    }
                }
                let cfg = rozz_gi_cascade::CascadeConfig {
                    grid_dim,
                    levels,
                    base_rays: 16,
                    sun_dir: world.light.direction.to_array(),
                    sun_color: world.light.color.to_array(),
                    sun_intensity: world.light.intensity,
                    ..Default::default()
                };
                let field = rozz_gi_cascade::solve_cascades(&pos, &ix, &tri_colors, &cfg)
                    .map_err(|e| problem("gi_cascade", "gi_cascade", e))?;
                let r = field.report;
                let mut data = session.status(id);
                data["gi_cascade"] = json!({
                    "backend": "radiance_cascades_3d_voxel",
                    "requires_rt_cores": false,
                    "grid_dim": r.grid_dim,
                    "levels": r.levels,
                    "voxels_total": r.voxels_total,
                    "voxels_occupied": r.voxels_occupied,
                    "probes_total": r.probes_total,
                    "rays_traced": r.rays_traced,
                    "voxelize_ms": r.voxelize_ms,
                    "trace_ms": r.trace_ms,
                    "merge_ms": r.merge_ms,
                    "total_ms": r.total_ms,
                    "mean_bounce_luma": r.mean_bounce_luma,
                    "max_bounce_luma": r.max_bounce_luma,
                    "memory_bytes": r.memory_bytes,
                });
                data
            }
            Tool::ImportGlb => {
                use base64::{engine::general_purpose::STANDARD, Engine};
                let revision = session.next_revision(args)?;
                let glb_bytes = if let Some(b64) = args.get("glb_base64").and_then(Value::as_str) {
                    STANDARD
                        .decode(b64)
                        .map_err(|e| problem("invalid_glb", "glb_base64", e.to_string()))?
                } else if let Some(raw_path) = args.get("path").and_then(Value::as_str) {
                    let resolved = crate::ai_bridge::resolve_glb_path(raw_path)
                        .map_err(|e| problem("invalid_glb", "path", e))?;
                    std::fs::read(&resolved).map_err(|e| problem("io", "path", e.to_string()))?
                } else {
                    return Err(bad_arg("path", "provide either 'path' or 'glb_base64'"));
                };
                let opts = glb_import_opts_from_args(args)?;
                let mut draft = session.scene.clone();
                let report = crate::ai_bridge::import_glb_into_scene(&glb_bytes, &mut draft, &opts)
                    .map_err(|e| problem("invalid_glb", "glb", e))?;
                self.cached = None;
                let world = draft.generate()?;
                session.install(revision, draft)?;
                self.cached = Some(CachedWorld {
                    id: id.to_owned(),
                    revision,
                    world,
                    visible: None,
                });
                let mut data = session.status(id);
                data["import"] = json!({
                    "objects_added": report.objects_added,
                    "images_added": report.images_added,
                    "vertices": report.vertices,
                    "triangles": report.triangles,
                    "scale_applied": report.scale_applied,
                    "min": report.min,
                    "max": report.max,
                    "object_ids": report.object_ids,
                    "warnings": report.warnings,
                    "rig": report.rig.to_json(),
                });
                data
            }
            Tool::ApplyDecal => {
                use base64::{engine::general_purpose::STANDARD, Engine};
                let revision = session.next_revision(args)?;
                let decal_bytes =
                    if let Some(b64) = args.get("decal_base64").and_then(Value::as_str) {
                        STANDARD
                            .decode(b64)
                            .map_err(|e| problem("decal_overlay", "decal_base64", e.to_string()))?
                    } else if let Some(raw_path) = args.get("decal_path").and_then(Value::as_str) {
                        let resolved = crate::ai_bridge::resolve_png_path(raw_path)
                            .map_err(|e| problem("decal_overlay", "decal_path", e))?;
                        std::fs::read(&resolved)
                            .map_err(|e| problem("io", "decal_path", e.to_string()))?
                    } else {
                        return Err(bad_arg(
                            "decal_path",
                            "provide either 'decal_path' or 'decal_base64'",
                        ));
                    };
                let opts = decal_opts_from_args(args)?;
                let mut draft = session.scene.clone();
                let report =
                    crate::decal_overlay::apply_decal_to_scene(&mut draft, &opts, &decal_bytes)
                        .map_err(|e| problem("decal_overlay", "decal", e))?;
                self.cached = None;
                let world = draft.generate()?;
                session.install(revision, draft)?;
                self.cached = Some(CachedWorld {
                    id: id.to_owned(),
                    revision,
                    world,
                    visible: None,
                });
                let mut data = session.status(id);
                data["decal"] = report.to_json();
                data
            }
            Tool::AiBridge => {
                let action = args
                    .get("action")
                    .and_then(Value::as_str)
                    .unwrap_or("generate_3d");
                let revision = session.next_revision(args)?;
                let (source_label, glb_bytes) = if action == "generate_human_mpfb" {
                    let params = args
                        .get("human_params")
                        .cloned()
                        .unwrap_or_else(|| json!({}));
                    let bytes = crate::ai_bridge::generate_human_mpfb(&params)
                        .map_err(|e| problem("blender_not_available", "mpfb2", e))?;
                    ("blender_mpfb2".to_owned(), bytes)
                } else {
                    let endpoint = std::env::var("ROZZ_AI_3D_ENDPOINT")
                        .ok()
                        .filter(|v| !v.trim().is_empty())
                        .ok_or_else(|| {
                            problem(
                                "provider_not_configured",
                                "ROZZ_AI_3D_ENDPOINT",
                                "Set ROZZ_AI_3D_ENDPOINT (see tools/ai_3d_server_example.py) or drop a .glb into ROZZ_AI_ASSET_DIR and call scene_import_glb.",
                            )
                        })?;
                    let mut payload = Map::new();
                    if let Some(p) = args.get("prompt").and_then(Value::as_str) {
                        payload.insert("prompt".into(), json!(p));
                    }
                    if let Some(img) = args.get("image_base64").and_then(Value::as_str) {
                        payload.insert("image_base64".into(), json!(img));
                    }
                    payload.insert("format".into(), json!("glb"));
                    let bytes = crate::ai_bridge::fetch_glb_from_endpoint(
                        &endpoint,
                        &Value::Object(payload),
                    )
                    .map_err(|e| problem("ai_bridge", "endpoint", e))?;
                    (endpoint, bytes)
                };
                let opts = glb_import_opts_from_args(args)?;
                let mut draft = session.scene.clone();
                let report = crate::ai_bridge::import_glb_into_scene(&glb_bytes, &mut draft, &opts)
                    .map_err(|e| problem("invalid_glb", "ai_bridge", e))?;
                self.cached = None;
                let world = draft.generate()?;
                session.install(revision, draft)?;
                self.cached = Some(CachedWorld {
                    id: id.to_owned(),
                    revision,
                    world,
                    visible: None,
                });
                let mut data = session.status(id);
                data["ai_import"] = json!({
                    "source": source_label,
                    "objects_added": report.objects_added,
                    "images_added": report.images_added,
                    "vertices": report.vertices,
                    "triangles": report.triangles,
                    "scale_applied": report.scale_applied,
                    "min": report.min,
                    "max": report.max,
                    "object_ids": report.object_ids,
                    "warnings": report.warnings,
                    "rig": report.rig.to_json(),
                });
                data
            }
            Tool::Open | Tool::Close | Tool::ListPresets | Tool::RtInfo => {
                unreachable!("handled before session lookup")
            }
        };
        Ok((data, images))
    }
}

fn decal_opts_from_args(args: &Object) -> Checked<crate::decal_overlay::DecalOpts> {
    let mut opts = crate::decal_overlay::DecalOpts {
        object_id: args
            .get("object_id")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty() && s.len() <= 64)
            .ok_or_else(|| bad_arg("object_id", "expected exact object ID (1..=64 bytes)"))?
            .to_owned(),
        ..Default::default()
    };
    let num = |key: &str, lo: f64, hi: f64, default: f32| -> Checked<f32> {
        match args.get(key) {
            None => Ok(default),
            Some(v) => v
                .as_f64()
                .filter(|n| n.is_finite() && (*n >= lo && *n <= hi))
                .map(|n| n as f32)
                .ok_or_else(|| bad_arg(key, "number out of allowed range")),
        }
    };
    opts.u = num("u", 0.0, 1.0, opts.u)?;
    opts.v = num("v", 0.0, 1.0, opts.v)?;
    opts.scale = num("scale", 0.005, 4.0, opts.scale)?;
    opts.rotation_deg = num("rotation_deg", -180.0, 180.0, opts.rotation_deg)?;
    opts.opacity = num("opacity", 0.0, 1.0, opts.opacity)?;
    opts.roughness_shift = num("roughness_shift", -0.5, 0.5, opts.roughness_shift)?;
    opts.white_threshold = num("white_threshold", 0.1, 0.99, opts.white_threshold)?;
    if let Some(b) = args.get("blend").and_then(Value::as_str) {
        opts.blend = crate::decal_overlay::BlendMode::parse(b)
            .map_err(|e| problem("invalid_arguments", "blend", e))?;
    }
    if let Some(arr) = args.get("tint") {
        let vals = arr
            .as_array()
            .filter(|a| a.len() == 3)
            .ok_or_else(|| bad_arg("tint", "expected [r, g, b]"))?;
        for (dst, item) in opts.tint.iter_mut().zip(vals) {
            let n = item
                .as_f64()
                .filter(|n| n.is_finite() && (0.0..=2.0).contains(n))
                .ok_or_else(|| bad_arg("tint", "tint values must be in 0..=2"))?;
            *dst = n as f32;
        }
    }
    if let Some(v) = args.get("white_to_alpha") {
        opts.white_to_alpha = v
            .as_bool()
            .ok_or_else(|| bad_arg("white_to_alpha", "expected boolean"))?;
    }
    Ok(opts)
}

fn glb_import_opts_from_args(args: &Object) -> Checked<crate::ai_bridge::GlbImportOpts> {
    let id_prefix = match args.get("id_prefix") {
        None => None,
        Some(v) => Some(
            v.as_str()
                .filter(|s| !s.is_empty() && s.len() <= 32)
                .ok_or_else(|| bad_arg("id_prefix", "expected a string of 1..=32 bytes"))?
                .to_owned(),
        ),
    };
    let target_height_m = match args.get("target_height_m") {
        None => None,
        Some(v) => Some(
            v.as_f64()
                .filter(|n| n.is_finite() && (0.01..=500.0).contains(n))
                .ok_or_else(|| bad_arg("target_height_m", "expected a number in 0.01..=500"))?
                as f32,
        ),
    };
    let ground = match args.get("ground") {
        None => true,
        Some(v) => v
            .as_bool()
            .ok_or_else(|| bad_arg("ground", "expected a boolean"))?,
    };
    let center_xz = match args.get("center_xz") {
        None => true,
        Some(v) => v
            .as_bool()
            .ok_or_else(|| bad_arg("center_xz", "expected a boolean"))?,
    };
    let position = match args.get("position") {
        None => [0.0, 0.0, 0.0],
        Some(v) => {
            let arr = v
                .as_array()
                .filter(|a| a.len() == 3)
                .ok_or_else(|| bad_arg("position", "expected [x, y, z]"))?;
            let mut out = [0.0f32; 3];
            for (dst, item) in out.iter_mut().zip(arr) {
                let n = item
                    .as_f64()
                    .filter(|n| n.is_finite() && n.abs() <= 8000.0)
                    .ok_or_else(|| bad_arg("position", "expected finite coordinates"))?;
                *dst = n as f32;
            }
            out
        }
    };
    let yaw_deg = match args.get("yaw_deg") {
        None => 0.0,
        Some(v) => v
            .as_f64()
            .filter(|n| n.is_finite() && (-180.0..=180.0).contains(n))
            .ok_or_else(|| bad_arg("yaw_deg", "expected a number in -180..=180"))?
            as f32,
    };
    Ok(crate::ai_bridge::GlbImportOpts {
        id_prefix,
        target_height_m,
        ground,
        center_xz,
        position,
        yaw_deg,
    })
}

fn preview_camera(mut camera: crate::scene::Camera, yaw: f32) -> crate::scene::Camera {
    if yaw != 0.0 {
        camera.eye = camera.target
            + glam::Quat::from_rotation_y(yaw.to_radians()) * (camera.eye - camera.target);
    }
    camera
}

fn implementation() -> Value {
    json!({"name":"rozzmodeling","version":env!("CARGO_PKG_VERSION")})
}

fn rpc_keys(params: &Object, keys: &[&str]) -> Rpc<()> {
    if params
        .keys()
        .any(|key| key != "_meta" && !keys.contains(&key.as_str()))
        || params.get("_meta").is_some_and(|v| !v.is_object())
    {
        return Err(RpcError::params(
            "unexpected or malformed request parameter",
        ));
    }
    Ok(())
}

fn tool_result(data: Value, images: Images, failed: bool) -> Value {
    let mut result = json!({
        "content":[{"type":"text","text":data.to_string()}],
        "isError":failed
    });
    result["structuredContent"] = data;
    for image in images.into_iter().flatten() {
        let mut block = json!({"type":"image","mimeType":"image/png"});
        block["data"] = Value::String(image);
        result["content"].as_array_mut().unwrap().push(block);
    }
    result
}

fn actor_argument(args: &Object) -> Checked<Option<&str>> {
    args.get("actor")
        .map(|v| {
            v.as_str()
                .filter(|name| (1..=64).contains(&name.len()))
                .ok_or_else(|| bad_arg("actor", "expected an object ID of 1..=64 UTF-8 bytes"))
        })
        .transpose()
}

fn surface_triple(args: &Object, path: &str) -> Checked<[f64; 3]> {
    let vector = args
        .get(path)
        .and_then(Value::as_array)
        .filter(|p| p.len() == 3)
        .ok_or_else(|| surface::argument(path))?;
    let mut result = [0.; 3];
    for (to, from) in result.iter_mut().zip(vector) {
        *to = from.as_f64().ok_or_else(|| surface::argument(path))?;
    }
    Ok(result)
}

fn unknown_scene() -> SceneError {
    problem(
        "unknown_scene",
        "scene_id",
        "unknown or expired handle; call scene_open",
    )
}

struct Session {
    scene: Scene,
    revision: u64,
    undo: VecDeque<Box<str>>,
    redo: VecDeque<Box<str>>,
    touched: Instant,
}

impl Session {
    fn new(scene: Scene, now: Instant) -> Self {
        Self {
            scene,
            revision: 0,
            undo: VecDeque::new(),
            redo: VecDeque::new(),
            touched: now,
        }
    }

    fn status(&self, id: &str) -> Value {
        json!({
            "scene_id":id,
            "revision":self.revision,
            "undo_depth":self.undo.len(),
            "redo_depth":self.redo.len()
        })
    }

    fn require_revision(&self, args: &Object) -> Checked<()> {
        let expected = args
            .get("expected_revision")
            .and_then(Value::as_u64)
            .filter(|&v| v <= MAX_REVISION)
            .ok_or_else(|| {
                bad_arg(
                    "expected_revision",
                    "expected the current integer scene revision",
                )
            })?;
        if self.revision != expected {
            return Err(problem(
                "revision_conflict",
                "expected_revision",
                format!(
                    "current revision is {}; inspect the scene before retrying",
                    self.revision
                ),
            ));
        }
        Ok(())
    }

    fn next_revision(&self, args: &Object) -> Checked<u64> {
        self.require_revision(args)?;
        self.revision
            .checked_add(1)
            .filter(|&v| v <= MAX_REVISION)
            .ok_or_else(|| problem("revision_limit", "expected_revision", "open a new scene"))
    }

    fn install(&mut self, revision: u64, next: Scene) -> Checked<()> {
        self.undo.push_back(snapshot(&self.scene)?);
        self.redo.clear();
        self.scene = next;
        self.revision = revision;
        self.trim();
        Ok(())
    }

    fn travel(&mut self, revision: u64, undo: bool) -> Checked<()> {
        let (from, to) = if undo {
            (&mut self.undo, &mut self.redo)
        } else {
            (&mut self.redo, &mut self.undo)
        };
        let prior = from.back().ok_or_else(|| {
            problem(
                if undo { "no_undo" } else { "no_redo" },
                "scene_id",
                "no history in that direction",
            )
        })?;
        let next = Scene::parse(prior)?;
        let current = snapshot(&self.scene)?;
        from.pop_back();
        to.push_back(current);
        self.scene = next;
        self.revision = revision;
        self.trim();
        Ok(())
    }

    fn trim(&mut self) {
        while self.undo.len() + self.redo.len() > MAX_HISTORY
            || self
                .undo
                .iter()
                .chain(&self.redo)
                .map(|s| s.len())
                .sum::<usize>()
                > HISTORY_BYTES
        {
            // Preserve the next step in both directions. Each individual
            // snapshot fits MAX_SCENE_BYTES, so at most two always fit.
            if self.undo.len() >= self.redo.len() {
                self.undo.pop_front();
            } else {
                self.redo.pop_front();
            }
        }
    }
}

fn snapshot(scene: &Scene) -> Checked<Box<str>> {
    let mut bytes = Limited::new(MAX_SCENE_BYTES);
    serde_json::to_writer(&mut bytes, scene)
        .map_err(|_| problem("scene_budget", "scene", "project JSON exceeds 48 MiB"))?;
    String::from_utf8(bytes.bytes)
        .map(String::into_boxed_str)
        .map_err(|_| problem("encoding", "scene", "non-UTF-8 scene serialization"))
}

fn has_mesh(geometry: &Geometry) -> bool {
    match geometry {
        Geometry::Mesh { .. }
        | Geometry::MeshPacked { .. }
        | Geometry::MeshCompact { .. }
        | Geometry::MeshCompactUv { .. }
        | Geometry::MeshCompactRgb { .. } => true,
        Geometry::Modified { source, .. } => has_mesh(source),
        _ => false,
    }
}

// Avoid copying a large static mesh into a Value just to redact its arrays.
// Keep short f32 serialization for ordinary values, matching the project.
struct GeometrySummary<'a>(&'a Geometry);
impl Serialize for GeometrySummary<'_> {
    fn serialize<S: Serializer>(&self, out: S) -> Result<S::Ok, S::Error> {
        match self.0 {
            Geometry::Mesh {
                positions, indices, ..
            }
            | Geometry::MeshPacked {
                positions, indices, ..
            }
            | Geometry::MeshCompact {
                positions, indices, ..
            }
            | Geometry::MeshCompactUv {
                positions, indices, ..
            } => {
                let mut map = out.serialize_map(Some(4))?;
                map.serialize_entry("kind", "mesh")?;
                map.serialize_entry("vertex_count", &positions.len())?;
                map.serialize_entry("triangle_count", &(indices.len() / 3))?;
                map.serialize_entry("omitted_mesh_arrays", &true)?;
                map.end()
            }
            Geometry::MeshCompactRgb {
                positions,
                indices,
                rgb,
                ..
            } => {
                let mut map = out.serialize_map(Some(5))?;
                map.serialize_entry("kind", "mesh")?;
                map.serialize_entry("vertex_count", &positions.len())?;
                map.serialize_entry("triangle_count", &(indices.len() / 3))?;
                map.serialize_entry("vertex_color_rows", &rgb.len())?;
                map.serialize_entry("omitted_mesh_arrays", &true)?;
                map.end()
            }
            Geometry::Modified { source, modifiers } => {
                let mut map = out.serialize_map(Some(3))?;
                map.serialize_entry("kind", "modified")?;
                map.serialize_entry("source", &GeometrySummary(source))?;
                map.serialize_entry("modifiers", modifiers)?;
                map.end()
            }
            other => other.serialize(out),
        }
    }
}

fn describe(scene: &Scene, full: bool) -> Checked<Value> {
    use crate::scene::{Camera, Light, Material};
    #[derive(Serialize)]
    struct ObjectSummary<'a> {
        #[serde(skip_serializing_if = "std::ops::Not::not")]
        double_sided: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        base_color_texture: Option<crate::texture::Binding>,
        #[serde(skip_serializing_if = "Option::is_none")]
        normal_texture: Option<Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        metallic_roughness_texture: Option<crate::texture::MetallicRoughnessBinding>,
        id: &'a str,
        position: glam::Vec3,
        material: Material,
        geometry: GeometrySummary<'a>,
    }

    #[derive(Serialize)]
    struct SceneSummary<'a> {
        #[serde(skip_serializing_if = "Option::is_none")]
        image_count: Option<usize>,
        version: u32,
        camera: Camera,
        light: Light,
        objects: Vec<ObjectSummary<'a>>,
    }

    let mut bytes = Limited::new(MAX_SCENE_BYTES);
    if full {
        serde_json::to_writer(&mut bytes, scene)
    } else {
        serde_json::to_writer(
            &mut bytes,
            &SceneSummary {
                image_count: (!scene.images.is_empty()).then_some(scene.images.len()),
                version: scene.version,
                camera: scene.camera,
                light: scene.light,
                objects: scene
                    .objects
                    .iter()
                    .map(|o| ObjectSummary {
                        double_sided: o.double_sided,
                        base_color_texture: o.base_color_texture,
                        metallic_roughness_texture: o.metallic_roughness_texture,
                        normal_texture: o.normal_texture.as_ref().map(|n| {
                            json!({
                                "image":n.image,"scale":n.scale,"tangent_count":n.tangents.len()
                            })
                        }),
                        id: &o.id,
                        position: o.position,
                        material: o.material,
                        geometry: GeometrySummary(&o.geometry),
                    })
                    .collect(),
            },
        )
    }
    .map_err(|_| {
        problem(
            "scene_budget",
            "scene",
            "project description exceeds 48 MiB",
        )
    })?;
    serde_json::from_slice(&bytes.bytes)
        .map_err(|_| problem("encoding", "scene", "could not read scene description"))
}

fn edit(scene: &Scene, batch: &Value) -> Checked<Scene> {
    if !batch.is_object() {
        return Err(bad_arg(
            "batch",
            "expected a versioned command batch object",
        ));
    }
    let mut bytes = Limited::new(MAX_COMMAND_BYTES);
    serde_json::to_writer(&mut bytes, batch)
        .map_err(|_| problem("budget_exceeded", "batch", "compact batch exceeds 256 KiB"))?;
    let text = std::str::from_utf8(&bytes.bytes)
        .map_err(|_| problem("encoding", "batch", "non-UTF-8 command serialization"))?;
    let mut next = scene.clone();
    next.apply_json(text)?;
    Ok(next)
}

struct CachedWorld {
    id: String,
    revision: u64,
    world: Generated,
    visible: Option<visible::PickCache>,
}

fn cached_world<'a>(
    cache: &'a mut Option<CachedWorld>,
    session: &Session,
    id: &str,
) -> Checked<&'a Generated> {
    if !cache
        .as_ref()
        .is_some_and(|c| c.id == id && c.revision == session.revision)
    {
        *cache = None; // Release older mesh storage before generating.
        *cache = Some(CachedWorld {
            id: id.to_owned(),
            revision: session.revision,
            world: session.scene.generate()?,
            visible: None,
        });
    }
    Ok(&cache.as_ref().unwrap().world)
}

fn geometry_stats(world: &Generated) -> Value {
    let mut min = glam::Vec3::splat(f32::INFINITY);
    let mut max = glam::Vec3::splat(f32::NEG_INFINITY);
    let mut vertices = 0;
    let mut triangles = 0;
    for mesh in &world.meshes {
        triangles += mesh.indices.len() / 3;
        vertices += mesh.vertices.len();
        for vertex in &mesh.vertices {
            min = min.min(vertex.position);
            max = max.max(vertex.position);
        }
    }
    json!({
        "meshes":world.meshes.len(),"vertices":vertices,"triangles":triangles,
        "buffer_bytes":world.memory_bytes(),
        "bounds":(vertices != 0).then(||json!({"min":min,"max":max}))
    })
}

fn dimension(args: &Object, key: &str, default: u32) -> Checked<u32> {
    match args.get(key) {
        None => Ok(default),
        Some(v) => v
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .filter(|n| (MIN_PREVIEW..=MAX_PREVIEW).contains(n))
            .ok_or_else(|| bad_arg(key, "expected an integer from 32 to 512")),
    }
}

struct Limited {
    bytes: Vec<u8>,
    limit: usize,
}

impl Limited {
    fn new(limit: usize) -> Self {
        Self {
            bytes: Vec::new(),
            limit,
        }
    }
}

impl Write for Limited {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > self.limit - self.bytes.len() {
            return Err(io::Error::other("encoded output exceeds its byte budget"));
        }
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn encode_png(width: u32, height: u32, pixels: &[u32]) -> Result<Vec<u8>, png::EncodingError> {
    encode_png_limited(width, height, pixels, MAX_PNG_BYTES)
}

fn encode_png_limited(
    width: u32,
    height: u32,
    pixels: &[u32],
    max_bytes: usize,
) -> Result<Vec<u8>, png::EncodingError> {
    let mut out = Limited::new(max_bytes);
    let mut png = png::Encoder::new(&mut out, width, height);
    png.set_color(png::ColorType::Rgb);
    png.set_depth(png::BitDepth::Eight);
    png.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    let mut writer = png.write_header()?;
    let mut stream = writer.stream_writer()?;
    let mut rgb = vec![0; width as usize * 3];
    for row in pixels.chunks_exact(width as usize) {
        for (rgb, pixel) in rgb.as_chunks_mut::<3>().0.iter_mut().zip(row) {
            rgb.copy_from_slice(&pixel.to_be_bytes()[1..]);
        }
        stream.write_all(&rgb)?;
    }
    stream.finish()?;
    writer.finish()?;
    Ok(out.bytes)
}

fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    let (triples, tail) = bytes.as_chunks::<3>();
    let mut encode = |b: [u8; 3], len: usize| {
        let [a, b, c] = b;
        out.push(ALPHABET[(a >> 2) as usize] as char);
        out.push(ALPHABET[((a & 3) << 4 | b >> 4) as usize] as char);
        out.push(if len >= 2 {
            ALPHABET[((b & 15) << 2 | c >> 6) as usize] as char
        } else {
            '='
        });
        out.push(if len == 3 {
            ALPHABET[(c & 63) as usize] as char
        } else {
            '='
        });
    };
    for &triple in triples {
        encode(triple, 3);
    }
    if !tail.is_empty() {
        encode([tail[0], tail.get(1).copied().unwrap_or(0), 0], tail.len());
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tool {
    AiBridge,
    ApplyDecal,
    CheckTriangleCrossings,
    Open,
    Close,
    ImportGlb,
    Inspect,
    InspectRig,
    PickRigSurface,
    LocateStaticAnchor,
    LocatePaintedSample,
    LocatePaintedTexel,
    Apply,
    ApplyScript,
    ListPresets,
    Validate,
    Undo,
    Redo,
    Preview,
    PreviewAngles,
    PreviewDraft,
    MegaGeoStats,
    RtInfo,
    GiCascade,
}

impl Tool {
    const ALL: [Self; 24] = [
        Self::AiBridge,
        Self::Apply,
        Self::ApplyDecal,
        Self::ApplyScript,
        Self::CheckTriangleCrossings,
        Self::Close,
        Self::GiCascade,
        Self::ImportGlb,
        Self::Inspect,
        Self::InspectRig,
        Self::ListPresets,
        Self::LocatePaintedSample,
        Self::LocatePaintedTexel,
        Self::LocateStaticAnchor,
        Self::MegaGeoStats,
        Self::Open,
        Self::PickRigSurface,
        Self::Preview,
        Self::PreviewAngles,
        Self::PreviewDraft,
        Self::Redo,
        Self::RtInfo,
        Self::Undo,
        Self::Validate,
    ];

    fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|t| t.name() == name)
    }

    fn name(self) -> &'static str {
        match self {
            Self::AiBridge => "scene_ai_bridge",
            Self::ApplyDecal => "scene_apply_decal",
            Self::CheckTriangleCrossings => "scene_check_triangle_crossings",
            Self::ImportGlb => "scene_import_glb",
            Self::Open => "scene_open",
            Self::Close => "scene_close",
            Self::Inspect => "scene_inspect",
            Self::InspectRig => "scene_inspect_rig",
            Self::PickRigSurface => "scene_pick_rig_surface",
            Self::LocateStaticAnchor => "scene_locate_static_bend_anchor",
            Self::LocatePaintedSample => "scene_locate_painted_sample",
            Self::LocatePaintedTexel => "scene_locate_painted_texel",
            Self::Apply => "scene_apply",
            Self::ApplyScript => "scene_apply_script",
            Self::ListPresets => "scene_list_presets",
            Self::Validate => "scene_validate",
            Self::Undo => "scene_undo",
            Self::Redo => "scene_redo",
            Self::Preview => "scene_preview",
            Self::PreviewAngles => "scene_preview_angles",
            Self::PreviewDraft => "scene_preview_draft",
            Self::MegaGeoStats => "scene_mega_geo_stats",
            Self::RtInfo => "scene_rt_info",
            Self::GiCascade => "scene_gi_cascade",
        }
    }

    fn args(self) -> &'static [&'static str] {
        match self {
            Self::AiBridge => &[
                "action",
                "scene_id",
                "expected_revision",
                "path",
                "glb_base64",
                "prompt",
                "image_base64",
                "human_params",
                "id_prefix",
                "target_height_m",
                "ground",
                "center_xz",
                "position",
                "yaw_deg",
            ],
            Self::ApplyDecal => &[
                "scene_id",
                "expected_revision",
                "object_id",
                "decal_path",
                "decal_base64",
                "u",
                "v",
                "scale",
                "rotation_deg",
                "opacity",
                "blend",
                "tint",
                "roughness_shift",
                "white_to_alpha",
                "white_threshold",
            ],
            Self::ImportGlb => &[
                "scene_id",
                "expected_revision",
                "path",
                "glb_base64",
                "id_prefix",
                "target_height_m",
                "ground",
                "center_xz",
                "position",
                "yaw_deg",
            ],
            Self::CheckTriangleCrossings => &["scene_id", "expected_revision", "object_id"],
            Self::Open => &[],
            Self::Close => &["scene_id"],
            Self::Inspect => &["scene_id", "full"],
            Self::InspectRig => &["scene_id", "actor", "expected_revision"],
            Self::PickRigSurface => &["scene_id", "actor", ORIGIN_ARG, DIRECTION_ARG],
            Self::LocateStaticAnchor | Self::LocatePaintedTexel | Self::LocatePaintedSample => {
                &["scene_id", "expected_revision", "preview_receipt", "pixel"]
            }
            Self::Apply => &["scene_id", "expected_revision", "batch"],
            Self::ApplyScript => &["scene_id", "expected_revision", "script"],
            Self::ListPresets => &[],
            Self::RtInfo => &[],
            Self::Validate => &["scene_id", "batch", "quality"],
            Self::Undo | Self::Redo => &["scene_id", "expected_revision"],
            Self::PreviewAngles => &["scene_id", "width", "height", "yaw_degrees", "backend"],
            Self::MegaGeoStats => &[
                "scene_id",
                "error_px",
                "tri_budget",
                "width",
                "height",
                "yaw_deg",
            ],
            Self::GiCascade => &["scene_id", "grid_dim", "levels"],
            Self::PreviewDraft => &[
                "scene_id",
                "expected_revision",
                "batch",
                "width",
                "height",
                "yaw_degrees",
                draft::PAINTED_SOURCE,
            ],
            Self::Preview => &[
                "scene_id",
                "width",
                "height",
                "yaw_deg",
                "backend",
                "saved_joint_pose",
                "actor",
                "pick_receipt",
                "painted_pick_receipt",
                "painted_sample_receipt",
                custom_pose::ARG,
                creature_clip::ARG,
            ],
        }
    }

    fn description(self) -> &'static str {
        match self {
            Self::AiBridge => "Discover pluggable AI 3D/PBR/Blender-MPFB2 providers (never echoes secrets), list drop-in assets, inspect .glb skeleton/rig/animation metadata, generate_3d via ROZZ_AI_3D_ENDPOINT, or generate_human_mpfb via Blender 4.2+ and MPFB2.",
            Self::ApplyDecal => "Composite a transparent tattoo, scar, makeup, dirt, or emblem PNG decal (or ink-on-white flash sheet with white_to_alpha:true) onto an object's base_color_texture and optional ORM roughness map while preserving tangent-space normal maps intact.",
            Self::ImportGlb => "Normalize and merge a real-world or AI-generated .glb (up to 64 MiB, embedded 4K PBR PNGs) into the active scene with optional target height scaling, XZ centering, grounding, yaw rotation, world placement, and full rig/skeleton metadata reporting.",
            Self::CheckTriangleCrossings => "Read one direct indexed mesh at the supplied revision. Count certified noncoplanar interior crossings, report inconclusive/coplanar candidates, and list the first 16 pairs of original face indices. No edits, rendered visibility or mesh clearance claim.",
            Self::Open => "Open a temporary copy of the launch scene. Keep its scene_id and revision. Up to four scenes; a handle expires after one hour idle or on process exit.",
            Self::Close => "Release a temporary scene and its undo/redo history. No files are touched.",
            Self::Inspect => "Read the current scene revision and project properties. Use full=true to include exact static-mesh arrays for saving via your host.",
            Self::InspectRig => "Read a direct canonical human rig, or supply the exact direct creature actor for its native bind joints and Idle/Walk clips. An omitted actor keeps human selection; optional expected_revision guards the read. No edits or files.",
            Self::PickRigSurface => "Cast an actor-local ray onto the selected direct human before bending and skinning. Return the nearest original face and an anchor_m for set_point_bend, or a null hit, at the current revision. Does not query the viewport or other objects and does not edit or write files.",
            Self::LocatePaintedSample => "Read the visible owner and UV0 from a committed PNG with painted_sample_receipt:true. Returns four ordered source texels and untinted linear RGB for LINEAR, a single texel for NEAREST, or no texture for a scalar owner. Does not report lit pixel RGB, edit or render a new frame.",
            Self::LocatePaintedTexel => "Identify the unambiguous owner, UV0 and nearest/repeat source texel from one pixel of the last committed PNG with painted_pick_receipt:true. Does not select through an opaque occluder, approximate a filtered result, edit or render a new frame.",
            Self::LocateStaticAnchor => "Locate the opaque surface actually shown at one pixel in the last eligible committed preview. Supply its receipt and revision; the nearest visible object is reported, with a post-affine pre-bend anchor only for a supported static owner. No edits.",
            Self::Apply => "Atomically apply a version-1 batch to the current revision and validate generated geometry. Changes are in memory only; undo can restore up to 12 recent steps subject to a 4 MiB history budget.",
            Self::ApplyScript => "Compile a compact declarative RozzModeling script (.rozz, including named material presets, lighting moods, human presets, and primitive defaults) and apply it atomically to the current revision.",
            Self::ListPresets => "Return the complete catalog of named PBR material presets, cinematic lighting moods, human semantic presets, and primitive defaults accepted by scene_apply_script.",
            Self::Validate => "Generate and check the current scene or a prospective edit batch without committing it. Return indexed mesh counts, bounds and storage. Set quality=true for an optional objective geometry assessment.",
            Self::Undo => "Restore the last scene snapshot, creating a fresh revision. Supply the current revision.",
            Self::Redo => "Reapply the most recent undone edit, creating a fresh revision. Supply the current revision.",
            Self::PreviewAngles => "Render 2 to 4 orbit views of the current revision in one read-only call (default [0, 90, 180, -90] degrees). Shares the total 800 KiB PNG budget and never modifies scene state.",
            Self::PreviewDraft => "Render two explicit orbit views of one proposed batch on a temporary clone at the required revision. Untextured by default. Explicit painted_source instead admits one base_color edit to its current visible textured owner. Returns both sRGB PNGs or one error, without applying, saving or ranking the edit.",
            Self::Preview => "Render the current revision as a bounded sRGB PNG. Supply saved_joint_pose:true and its actor to view a saved joint pose, or creature_clip and exact actor for one native direct creature pose. Use yaw_deg to orbit without changing state. No filesystem output.",
            Self::MegaGeoStats => "Build a portable Cluster-LOD hierarchy (RTX Mega Geometry-inspired Morton clusters, normal cones, frustum/backface culling, BLAS sharing) over the current revision and report active cut statistics without mutating state.",
            Self::RtInfo => "Report live GPU/RT adapter capabilities, hardware CLAS availability, active tonemapper (AgX Punchy), AO model (XeGTAO multi-bounce), and portable Cluster-LOD backend.",
            Self::GiCascade => "Solve a multi-scale 3D Radiance Cascades voxel GI field (no RT cores required) over the current revision and report bounce irradiance, probe counts, memory, and timing.",
        }
    }

    fn schema(self, batch: &Value, defs: &Value) -> Value {
        let mut properties = Object::new();
        let mut required = Vec::new();
        for &key in self.args() {
            let schema = match key {
                "scene_id" => {
                    if self != Self::AiBridge {
                        required.push(key);
                    }
                    json!({"type":"string","pattern":"^scene_[0-9a-f]{32}$","description":"Opaque handle returned by scene_open"})
                }
                "expected_revision" => {
                    if !matches!(self, Self::InspectRig | Self::AiBridge) {
                        required.push(key);
                    }
                    json!({"type":"integer","minimum":0,"maximum":MAX_REVISION})
                }
                "action" => {
                    json!({"type":"string","enum":["status","list_assets","inspect_glb","generate_3d","generate_human_mpfb"],"description":"AI bridge action (default: status)."})
                }
                "human_params" => {
                    json!({"type":"object","description":"JSON phenotype/rig/tattoo parameters forwarded to tools/mpfb2_generate_human.py when action='generate_human_mpfb'."})
                }
                "decal_path" => {
                    json!({"type":"string","minLength":1,"maxLength":512,"description":"Path to a local .png decal/tattoo file (or filename inside ROZZ_AI_ASSET_DIR)."})
                }
                "decal_base64" => {
                    json!({"type":"string","minLength":1,"description":"Inline base64-encoded PNG decal/tattoo overlay."})
                }
                "u" => {
                    json!({"type":"number","minimum":0.0,"maximum":1.0,"default":0.5,"description":"Horizontal UV center coordinate on the target base-color texture."})
                }
                "v" => {
                    json!({"type":"number","minimum":0.0,"maximum":1.0,"default":0.5,"description":"Vertical UV center coordinate (0=top, 1=bottom, glTF convention)."})
                }
                "scale" => {
                    json!({"type":"number","minimum":0.005,"maximum":4.0,"default":0.25,"description":"Decal width as a fraction of the target texture width."})
                }
                "rotation_deg" => {
                    json!({"type":"number","minimum":-180.0,"maximum":180.0,"default":0.0,"description":"Clockwise rotation in degrees around the decal center."})
                }
                "opacity" => {
                    json!({"type":"number","minimum":0.0,"maximum":1.0,"default":0.9,"description":"Overlay opacity multiplier."})
                }
                "blend" => {
                    json!({"type":"string","enum":["normal","multiply","screen"],"default":"multiply","description":"Blend mode: multiply (realistic ink under skin), normal (opaque decal/paint), or screen (glow/scars)."})
                }
                "tint" => {
                    json!({"type":"array","items":{"type":"number","minimum":0.0,"maximum":2.0},"minItems":3,"maxItems":3,"description":"Optional [r, g, b] color multiplier for ink tinting."})
                }
                "roughness_shift" => {
                    json!({"type":"number","minimum":-0.5,"maximum":0.5,"default":0.0,"description":"Optional shift applied to ORM green roughness channel where decal lands."})
                }
                "white_to_alpha" => {
                    json!({"type":"boolean","default":false,"description":"Automatically convert white/pale paper backgrounds to transparent alpha (for ink-on-white tattoo flash sheets)."})
                }
                "white_threshold" => {
                    json!({"type":"number","minimum":0.1,"maximum":0.99,"default":0.85,"description":"Luminance cutoff used when white_to_alpha=true."})
                }
                "path" => {
                    json!({"type":"string","minLength":1,"maxLength":512,"description":"Path to a local .glb file (or filename inside ROZZ_AI_ASSET_DIR)."})
                }
                "glb_base64" => {
                    json!({"type":"string","minLength":1,"description":"Inline base64-encoded binary glTF 2.0 (.glb)."})
                }
                "prompt" => {
                    json!({"type":"string","maxLength":2048,"description":"Text prompt forwarded to ROZZ_AI_3D_ENDPOINT."})
                }
                "image_base64" => {
                    json!({"type":"string","description":"Base64 reference image forwarded to ROZZ_AI_3D_ENDPOINT."})
                }
                "id_prefix" => {
                    json!({"type":"string","maxLength":32,"description":"Optional object ID prefix for merged GLB parts."})
                }
                "target_height_m" => {
                    json!({"type":"number","minimum":0.01,"maximum":500.0,"description":"Uniformly scale imported GLB to this height in meters."})
                }
                "ground" => {
                    json!({"type":"boolean","description":"Shift imported GLB so min.y rests cleanly at y=0."})
                }
                "center_xz" => {
                    json!({"type":"boolean","description":"Center imported GLB horizontally around x=0, z=0."})
                }
                "position" => {
                    json!({"type":"array","items":{"type":"number"},"minItems":3,"maxItems":3,"description":"World [x, y, z] placement offset in meters."})
                }
                "yaw_deg" => {
                    json!({"type":"number","minimum":-180.0,"maximum":180.0,"description":"Y-axis rotation in degrees."})
                }
                "object_id" => {
                    required.push(key);
                    json!({"type":"string","minLength":1,"maxLength":64,
                        "description":"Exact direct mesh object ID (at most 64 UTF-8 bytes), never a file path."})
                }
                "script" => {
                    required.push(key);
                    json!({"type":"string","minLength":1,"maxLength":MAX_COMMAND_BYTES,
                        "description":"Declarative RozzModeling script (.rozz) using named materials, lighting moods, human presets, and default primitive segments."})
                }
                "batch" => {
                    if matches!(self, Self::Apply | Self::PreviewDraft) {
                        required.push(key);
                    }
                    if self == Self::PreviewDraft {
                        draft::batch_schema(batch)
                    } else {
                        batch.clone()
                    }
                }
                "actor" if matches!(self, Self::InspectRig | Self::Preview) => {
                    json!({"type":"string","minLength":1,"maxLength":64,
                    "description":"Exact direct object ID (at most 64 UTF-8 bytes), never a path. Explicitly select a direct creature for its inspection or creature_clip preview."})
                }
                "actor" => json!({"type":"string","minLength":1,"maxLength":64,
                    "description":"Exact direct human object ID (at most 64 UTF-8 bytes); required when several humans are present."}),
                ORIGIN_ARG | DIRECTION_ARG => {
                    required.push(key);
                    let limit = if key == ORIGIN_ARG {
                        surface::MAX_ORIGIN_M
                    } else {
                        surface::MAX_DIRECTION_COMPONENT
                    };
                    let description = if key == ORIGIN_ARG {
                        "Origin in actor-local metres."
                    } else {
                        "Unit direction in actor-local space; squared norm must be within 0.0001 of 1."
                    };
                    json!({"type":"array","minItems":3,"maxItems":3,
                        "items":{"type":"number","minimum":-limit,"maximum":limit},
                        "description":description})
                }
                "full" | "quality" => json!({"type":"boolean","default":false}),
                custom_pose::ARG => custom_pose::schema(),
                creature_clip::ARG => creature_clip::schema(),
                "saved_joint_pose" => json!({"type":"boolean","default":false,
                    "description":"Explicitly view the saved pose of actor instead of the bind geometry."}),
                "painted_sample_receipt" => json!({"type":"boolean","default":false,
                    "description":"Capture the committed CPU frame for scene_locate_painted_sample (static OPAQUE nearest or linear/repeat UV0 base color or scalar occluders; same dimensions as pick_receipt)."}),
                "painted_pick_receipt" => json!({"type":"boolean","default":false,
                    "description":"Capture the committed CPU frame for scene_locate_painted_texel (static OPAQUE nearest/repeat UV0 base color or scalar occluders; same dimensions as pick_receipt)."}),
                "pick_receipt" => json!({"type":"boolean","default":false,
                    "description":"Capture the committed CPU frame for read-only pixel picking (static untextured; width 32..192, height 32..128)."}),
                "preview_receipt" => {
                    required.push(key);
                    json!({"type":"string","pattern":"^preview_[0-9a-f]{32}$",
                        "description":"Opaque receipt from the most recent eligible committed PNG."})
                }
                "pixel" => {
                    required.push(key);
                    json!({"type":"array","minItems":2,"maxItems":2,
                        "prefixItems":[{"type":"integer","minimum":0,"maximum":191},
                            {"type":"integer","minimum":0,"maximum":127}],
                        "items":false,
                        "description":"Integer [x,y] in the original PNG, origin at its top-left."})
                }
                "error_px" => json!({"type":"number","minimum":0,"maximum":64,"default":2.0,
                    "description":"Screen-space Cluster-LOD error tolerance in pixels."}),
                "tri_budget" => json!({"type":"integer","minimum":0,"maximum":10000000,"default":0,
                    "description":"Optional triangle cap for Cluster-LOD cut selection (0 = uncapped)."}),
                "grid_dim" => json!({"type":"integer","minimum":8,"maximum":36,"default":20,
                    "description":"3D voxel grid edge resolution for Radiance Cascades GI."}),
                "levels" => json!({"type":"integer","minimum":1,"maximum":4,"default":3,
                    "description":"Number of multi-scale Radiance Cascade levels (finer near, wider far)."}),
                "backend" => json!({"type":"string","enum":["cpu","gpu"],"default":"cpu",
                    "description":"Use \"gpu\" for real-time Vulkan/DX12/Metal rendering (4x MSAA, 16x anisotropic PBR mipmaps, contact-hardening shadows, IBL) with live timing and memory metrics."}),
                draft::PAINTED_SOURCE => draft::painted_source_schema(),
                "yaw_degrees" if self == Self::PreviewAngles => multi_view::angle_schema(),
                "yaw_degrees" => {
                    required.push(key);
                    json!({"type":"array","minItems":2,"maxItems":2,"uniqueItems":true,
                        "items":{"type":"number","minimum":-180,"maximum":180},
                        "description":"Two distinct ordered yaw angles around the unchanged camera target. -180 and 180 are the same angle."})
                }
                "width" | "height" if self == Self::PreviewAngles => {
                    multi_view::dimension_schema(key)
                }
                "width" | "height" if self == Self::PreviewDraft => draft::dimension_schema(key),
                "width" | "height" => json!({
                    "type":"integer","minimum":MIN_PREVIEW,"maximum":MAX_PREVIEW,
                    "default":if key=="width"{DEFAULT_WIDTH}else{DEFAULT_HEIGHT}
                }),
                _ => unreachable!("recognized tool arguments"),
            };
            properties.insert(key.to_owned(), schema);
        }
        let mut schema = json!({
            "type":"object","additionalProperties":false,"properties":properties
        });
        if !required.is_empty() {
            schema["required"] = json!(required);
        }
        if self.args().contains(&"batch") {
            schema["$defs"] = defs.clone();
        }
        if self == Self::PreviewDraft {
            schema["if"] = json!({"required":[draft::PAINTED_SOURCE]});
            schema["then"] = draft::painted_batch_limits();
        }
        if self == Self::Preview {
            let modes = [
                "pick_receipt",
                "painted_pick_receipt",
                "painted_sample_receipt",
            ];
            let incompatible = [(0, 1), (0, 2), (1, 2)].map(|(i, j)| {
                let (a, b) = (modes[i], modes[j]);
                json!({"required":[a,b],"properties":{(a):{"const":true},(b):{"const":true}}})
            });
            schema["not"] = json!({"anyOf":incompatible});
            schema["if"] = json!({"required":[custom_pose::ARG]});
            schema["then"] = custom_pose::mode_limits();
            schema["allOf"] = json!([{
                "if":{"required":[creature_clip::ARG]},"then":creature_clip::mode_limits()
            }]);
        }
        schema
    }
}

fn tool_list() -> serde_json::Result<Value> {
    // Preserve the shipped schema as the one source of truth. Fragment refs
    // in the nested batch resolve against the containing tool's inputSchema.
    let mut batch: Value = serde_json::from_str(include_str!("../schemas/commands.schema.json"))?;
    let defs = batch["$defs"].take();
    let root = batch
        .as_object_mut()
        .expect("bundled command schema is an object");
    root.remove("$defs");
    root.remove("$schema");
    let tools: Vec<_> = Tool::ALL
        .into_iter()
        .map(|tool| {
            json!({
                "name":tool.name(),
                "description":tool.description(),
                "inputSchema":tool.schema(&batch,&defs),
                "annotations":{
                    "readOnlyHint":matches!(tool, Tool::Inspect|Tool::InspectRig|Tool::ListPresets|Tool::RtInfo|Tool::GiCascade|Tool::PickRigSurface|Tool::LocateStaticAnchor|Tool::Validate|Tool::Preview|Tool::PreviewAngles|Tool::PreviewDraft|Tool::CheckTriangleCrossings|Tool::MegaGeoStats),
                    "destructiveHint":matches!(tool, Tool::Apply | Tool::ApplyDecal | Tool::ApplyScript | Tool::ImportGlb | Tool::AiBridge | Tool::Close),
                    "idempotentHint":false,
                    "openWorldHint":false
                }
            })
        })
        .collect();
    Ok(json!(tools))
}
