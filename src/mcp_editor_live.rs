//! Exclusive MCP subset on the explicitly connected editor pipes.
//! Only typed scene commands travel here, never system paths or providers.
use super::{tool_result, RpcError};
use rozzmodeling_live::{Auth, Batch, Edit, Live, Peer, Request, State};
use serde::Deserialize;
use serde_json::{json, value::RawValue, Value};
use std::io::{self, BufRead, Write};
use std::sync::mpsc::{self, SyncSender};
use std::thread;

const PROTOCOL: &str = "2025-11-25";
const MAX_LINE: usize = rozzmodeling_live::MAX_BATCH_BYTES + 1024;
const TOKEN_ENV: &str = "ROZZ_EDITOR_BRIDGE_TOKEN";

pub(crate) struct EditorBridgeConfig<'p> {
    pub(crate) checkpoint: Option<crate::stock_top_texture_command::ProjectSlot<'p>>,
    socket_auth: Option<Auth>,
}

impl<'p> EditorBridgeConfig<'p> {
    pub(crate) fn new(
        loopback: bool,
        checkpoint: Option<&'p std::path::Path>,
    ) -> crate::Result<Self> {
        let socket_auth = if loopback {
            Some(
                std::env::var(TOKEN_ENV)
                    .ok()
                    .as_deref()
                    .and_then(Auth::parse)
                    .ok_or_else(|| {
                        crate::error(
                            "editor_loopback_auth",
                            "--editor-loopback",
                            "launch from a trusted local client with a fresh private editor bearer",
                        )
                    })?,
            )
        } else {
            None
        };
        Ok(Self {
            socket_auth,
            checkpoint: checkpoint
                .map(crate::stock_top_texture_command::ProjectSlot::pin)
                .transpose()?,
        })
    }

    pub(super) fn start_stdio(self, initial: State) -> io::Result<Live> {
        let live = Live::start(initial, self.socket_auth)?;
        let peer = live.peer();
        let (tx, rx) = mpsc::sync_channel(2);
        let source = peer.clone();
        thread::Builder::new()
            .name("rozz-editor-mcp-input".into())
            .spawn(move || {
                let input = io::stdin();
                let mut input = input.lock();
                let _ = lines(&mut input, tx, &source);
                // Even while output is blocked, independent input closure
                // retires the bridge and all socket workers.
                source.stop();
            })?;
        thread::Builder::new()
            .name("rozz-editor-mcp-output".into())
            .spawn(move || {
                let stdout = io::stdout();
                let mut stdout = stdout.lock();
                let mut rpc = Session {
                    phase: Phase::New,
                    legacy_sdk: false,
                };
                for line in rx {
                    if !peer.active() {
                        break;
                    }
                    if let Some(response) = rpc.handle(&line, &peer) {
                        if !peer.active() {
                            break;
                        }
                        if writeln!(stdout, "{response}").is_err() || stdout.flush().is_err() {
                            break;
                        }
                    }
                }
                // Owner never joins either worker, and the window is not a
                // child that the broker can shut down.
                peer.stop();
            })?;
        Ok(live)
    }
}

fn lines<R: BufRead>(input: &mut R, out: SyncSender<Vec<u8>>, peer: &Peer) -> io::Result<()> {
    let mut line = Vec::with_capacity(MAX_LINE);
    while peer.active() {
        let input_bytes = input.fill_buf()?;
        if input_bytes.is_empty() {
            break;
        }
        let end = input_bytes.iter().position(|&b| b == b'\n');
        let used = end.unwrap_or(input_bytes.len());
        if line.len() + used > MAX_LINE {
            break;
        }
        line.extend_from_slice(&input_bytes[..used]);
        input.consume(used + usize::from(end.is_some()));
        if end.is_some() {
            if line.is_empty() || out.try_send(line).is_err() {
                break;
            }
            line = Vec::with_capacity(MAX_LINE);
        }
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Packet<'a> {
    jsonrpc: &'a str,
    method: &'a str,
    #[serde(default, deserialize_with = "present_id")]
    id: Option<u32>,
    #[serde(default, borrow, deserialize_with = "present_params")]
    params: Option<&'a RawValue>,
}

fn present_id<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<u32>, D::Error> {
    u32::deserialize(d).map(Some)
}

fn present_params<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Option<&'de RawValue>, D::Error> {
    <&RawValue>::deserialize(d).map(Some)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Initialize<'a> {
    protocol_version: &'a str,
    capabilities: serde_json::Map<String, Value>,
    client_info: ClientInfo<'a>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ClientInfo<'a> {
    name: &'a str,
    version: &'a str,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Tool<'a> {
    name: &'a str,
    #[serde(borrow)]
    arguments: &'a RawValue,
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct Empty {}

enum Phase {
    New,
    AwaitingReady,
    Ready,
}

struct Session {
    phase: Phase,
    legacy_sdk: bool,
}

impl Session {
    fn handle(&mut self, line: &[u8], peer: &Peer) -> Option<Value> {
        let packet = match serde_json::from_slice::<Packet<'_>>(line) {
            Ok(p) if p.jsonrpc == "2.0" && p.id.is_none_or(|id| id > 0) => p,
            _ => {
                return Some(RpcError::new(-32600, "invalid editor bridge request").response(None))
            }
        };
        if packet.id.is_none() {
            if packet.method == "notifications/initialized"
                && matches!(self.phase, Phase::AwaitingReady)
                && empty(packet.params).is_ok()
            {
                self.phase = Phase::Ready;
            }
            return None;
        }
        let id = packet.id.map(|id| json!(id));
        Some(match self.request(packet, peer) {
            Ok(result) => json!({"jsonrpc":"2.0", "id":id, "result":result}),
            Err(why) => why.response(id.as_ref()),
        })
    }

    fn request(&mut self, packet: Packet<'_>, peer: &Peer) -> Result<Value, RpcError> {
        if packet.method == "initialize" && matches!(self.phase, Phase::New) {
            let init: Initialize<'_> = params(packet.params)?;
            if init.protocol_version != PROTOCOL
                || !init.capabilities.is_empty()
                || !(1..=64).contains(&init.client_info.name.len())
                || !(1..=64).contains(&init.client_info.version.len())
            {
                return Err(RpcError::params("expected local MCP 2025-11-25"));
            }
            // R146's released SDK deliberately requires exactly two discovery
            // entries. Keep that caller functional instead of merely keeping
            // the old roughness route on a server it can no longer initialize.
            self.legacy_sdk = init.client_info.name == "rozzmodeling-live-sdk"
                && init.client_info.version == "1.0";
            self.phase = Phase::AwaitingReady;
            return Ok(json!({
                "protocolVersion":PROTOCOL,
                "capabilities":{"tools":{}},
                "serverInfo":{"name":"rozzmodeling","version":env!("CARGO_PKG_VERSION")},
                "instructions":"Use editor_commands for one revision-bound atomic scene transaction. No arbitrary paths. Full contract: distributed schemas/editor-batch.schema.json.",
            }));
        }
        if !matches!(self.phase, Phase::Ready) {
            return Err(RpcError::params("initialize the editor bridge first"));
        }
        match packet.method {
            "tools/list" => {
                empty(packet.params)?;
                let mut tools = vec![
                    json!({"name":"editor_state","description":"Read the shallow live editor state and active loopback port.",
                     "inputSchema":{"type":"object","properties":{},"additionalProperties":false},
                     "annotations":{"readOnlyHint":true,"destructiveHint":false,"idempotentHint":true,"openWorldHint":false}}),
                    json!({"name":"editor_set_roughness","description":"Set one revision-bound material roughness in the open window.",
                     "inputSchema":{"type":"object","additionalProperties":false,"required":["revision","object_id","roughness"],
                       "properties":{"revision":{"type":"string","pattern":"^[1-9][0-9]{0,19}$"},
                                     "object_id":{"type":"string","minLength":1,"maxLength":64},
                                     "roughness":{"type":"number","minimum":0.04,"maximum":1}}},
                     "annotations":{"readOnlyHint":false,"destructiveHint":false,"idempotentHint":true,"openWorldHint":false}}),
                ];
                if !self.legacy_sdk {
                    static SCHEMA: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
                    let schema = SCHEMA.get_or_init(|| {
                        serde_json::from_str(include_str!("../schemas/editor-batch.schema.json"))
                            .expect("checked packaged live schema")
                    });
                    tools.push(json!({"name":"editor_commands","description":"Apply one revision-bound native transaction; no arbitrary paths. Optional first load and last save use only the authorized checkpoint.",
                      "inputSchema":schema,
                      "annotations":{"readOnlyHint":false,"destructiveHint":true,"idempotentHint":false,"openWorldHint":false}}));
                }
                Ok(json!({"tools": tools}))
            }
            "tools/call" => {
                let call: Tool<'_> = params(packet.params)?;
                if call.name == "editor_state" {
                    empty(Some(call.arguments))?;
                    Ok(tool_result(
                        json!({"state":peer.state(),"port":peer.port()}),
                        [None, None, None, None],
                        false,
                    ))
                } else if matches!(call.name, "editor_set_roughness" | "editor_commands") {
                    let bytes = call.arguments.get().as_bytes();
                    let req = if call.name == "editor_commands" {
                        Batch::parse(bytes).map(Request::Commands)
                    } else {
                        Edit::parse(bytes).map(Request::Roughness)
                    };
                    match req.and_then(|req| peer.apply_request(req)) {
                        Ok(state) => Ok(tool_result(
                            json!({"state":state}),
                            [None, None, None, None],
                            false,
                        )),
                        Err(why) => Ok(tool_result(
                            json!({"error":{"code":why.code()}}),
                            [None, None, None, None],
                            true,
                        )),
                    }
                } else {
                    Err(RpcError::params("unknown local editor tool"))
                }
            }
            _ => Err(RpcError::new(-32601, "no such editor bridge method")),
        }
    }
}

fn empty(raw: Option<&RawValue>) -> Result<Empty, RpcError> {
    raw.map_or(Ok(Empty::default()), |value| params(Some(value)))
}

fn params<'a, T: Deserialize<'a>>(raw: Option<&'a RawValue>) -> Result<T, RpcError> {
    raw.and_then(|raw| serde_json::from_str::<T>(raw.get()).ok())
        .ok_or_else(|| RpcError::params("invalid editor bridge params"))
}

impl EditorBridgeConfig<'_> {
    pub(crate) fn start(self, initial: State) -> io::Result<Live> {
        self.start_stdio(initial)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn actual_r146_sdk_still_discovers_exactly_its_two_tools() {
        let io = Live::start(
            State {
                revision: 1,
                dirty: false,
                editable: true,
                objects: vec![],
            },
            None,
        )
        .unwrap();
        for (ver, modern) in [("1.0", false), ("2.0", true)] {
            let mut session = Session {
                phase: Phase::New,
                legacy_sdk: false,
            };
            let hello = json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":PROTOCOL,"capabilities":{},"clientInfo":{"name":"rozzmodeling-live-sdk","version":ver}}});
            let result = session
                .handle(hello.to_string().as_bytes(), &io.peer())
                .unwrap();
            assert_eq!(result["result"]["protocolVersion"], PROTOCOL);
            let _ = session.handle(
                br#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
                &io.peer(),
            );
            let tools = session
                .handle(
                    br#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}"#,
                    &io.peer(),
                )
                .unwrap();
            let listed = tools["result"]["tools"].as_array().unwrap();
            assert_eq!(listed.len(), if modern { 3 } else { 2 });
            for tool in listed {
                let ann = &tool["annotations"];
                for key in [
                    "readOnlyHint",
                    "destructiveHint",
                    "idempotentHint",
                    "openWorldHint",
                ] {
                    assert!(
                        ann[key].is_boolean(),
                        "missing boolean {key} on {}",
                        tool["name"]
                    );
                }
            }
            if modern {
                let schema = &tools["result"]["tools"][2]["inputSchema"];
                assert_eq!(schema["properties"]["commands"]["maxItems"], 32);
                assert_eq!(schema["$defs"]["camera"]["type"], "object");
                assert!(tools.to_string().len() < 64 * 1024);
            } else {
                assert!(tools.to_string().len() < 16 * 1024);
            }
        }
    }
}
