//! Transport-neutral, bounded editor transactions. Preserve command JSON verbatim
//! until the native scene decoder sees it (including duplicate member names).
use super::{revision, Reject};
use serde::Deserialize;
use serde_json::value::RawValue;

pub const MAX_BATCH_BYTES: usize = 16 * 1024;
pub const MAX_COMMANDS: usize = 32;

#[derive(Clone, Debug, PartialEq)]
pub struct Batch {
    pub revision: u64,
    pub load: bool,
    pub save: bool,
    /// Native scene batch (no project commands), or None for a project-only request.
    pub scene: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Envelope<'a> {
    revision: String,
    #[serde(borrow)]
    commands: Vec<&'a RawValue>,
}
#[derive(Deserialize)]
struct Operation<'a> {
    op: &'a str,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProjectOperation<'a> {
    op: &'a str,
}

pub fn object(bytes: &[u8]) -> bool {
    bytes.iter().find(|c| !c.is_ascii_whitespace()) == Some(&b'{')
}

fn parts(commands: &[&RawValue], disk: bool) -> Result<(bool, bool, Option<String>), Reject> {
    if commands.is_empty() || commands.len() > MAX_COMMANDS {
        return Err(Reject::Invalid);
    }
    let mut scene = Vec::new();
    let (mut load, mut save) = (false, false);
    for (i, cmd) in commands.iter().enumerate() {
        let raw = cmd.get();
        if !object(raw.as_bytes()) {
            return Err(Reject::Invalid);
        }
        match serde_json::from_str::<Operation<'_>>(raw)
            .map_err(|_| Reject::Invalid)?
            .op
        {
            "create_object" | "modify_object" | "delete_object" | "set_camera" | "set_light"
            | "sculpt_mesh" | "simplify_mesh" | "unwrap_mesh" => scene.push(raw),
            "load_project" | "save_project" if disk => {
                match serde_json::from_str::<ProjectOperation<'_>>(raw)
                    .map_err(|_| Reject::Invalid)?
                    .op
                {
                    "load_project" if i == 0 => load = true,
                    "save_project" if i + 1 == commands.len() => save = true,
                    _ => return Err(Reject::Invalid),
                }
            }
            _ => return Err(Reject::Invalid),
        }
    }
    let content =
        (!scene.is_empty()).then(|| format!(r#"{{"version":1,"commands":[{}]}}"#, scene.join(",")));
    Ok((load, save, content))
}

impl Batch {
    pub fn parse(bytes: &[u8]) -> Result<Self, Reject> {
        if bytes.len() > MAX_BATCH_BYTES || !object(bytes) {
            return Err(Reject::Invalid);
        }
        let env: Envelope<'_> = serde_json::from_slice(bytes).map_err(|_| Reject::Invalid)?;
        let revision = revision(&env.revision)?;
        let (load, save, scene) = parts(&env.commands, true)?;
        Ok(Self {
            revision,
            load,
            save,
            scene,
        })
    }
}

/// Identical command allow-list for the local typed console. The scene engine
/// still validates command fields, IDs, numeric ranges and geometry budgets.
pub fn validate_console(json: &str) -> Result<(), Reject> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Native<'a> {
        version: u32,
        #[serde(borrow)]
        commands: Vec<&'a RawValue>,
    }
    if json.len() > MAX_BATCH_BYTES || !object(json.as_bytes()) {
        return Err(Reject::Invalid);
    }
    let n: Native<'_> = serde_json::from_str(json).map_err(|_| Reject::Invalid)?;
    if n.version != 1 {
        return Err(Reject::Invalid);
    }
    parts(&n.commands, false).map(|_| ())
}
