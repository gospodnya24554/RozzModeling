//! CLI adapter for `rozzmodeling snapshot`, backed by `rozz-versions` (§13).
use crate::scene::SceneError;
use std::path::Path;

fn err(code: &'static str, path: &str, message: impl ToString) -> SceneError {
    SceneError {
        code,
        path: path.to_owned(),
        message: message.to_string(),
    }
}

pub fn run_cli(args: &[String]) -> Option<Result<String, SceneError>> {
    if args.first()?.as_str() != "snapshot" {
        return None;
    }
    let mut scene: Option<&str> = None;
    let mut dir: Option<&str> = None;
    let mut label = "checkpoint";
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--scene" if i + 1 < args.len() => {
                scene = Some(&args[i + 1]);
                i += 2;
            }
            "--dir" if i + 1 < args.len() => {
                dir = Some(&args[i + 1]);
                i += 2;
            }
            "--label" if i + 1 < args.len() => {
                label = &args[i + 1];
                i += 2;
            }
            other => {
                return Some(Err(err(
                    "usage",
                    other,
                    "expected --scene FILE --dir DIR [--label NAME]",
                )));
            }
        }
    }
    let (Some(scene), Some(dir)) = (scene, dir) else {
        return Some(Err(err(
            "usage",
            "snapshot",
            "both --scene and --dir are required",
        )));
    };
    match rozz_versions::create_snapshot(Path::new(scene), Path::new(dir), label) {
        Ok((entry, file)) => Some(Ok(serde_json::json!({
            "ok": true,
            "command": "snapshot",
            "index": entry.index,
            "label": entry.label,
            "file": file,
            "bytes": entry.bytes,
            "crc32": format!("{:08x}", entry.crc32),
        })
        .to_string())),
        Err(e) => Some(Err(SceneError {
            code: e.code,
            path: e.path,
            message: e.message,
        })),
    }
}
