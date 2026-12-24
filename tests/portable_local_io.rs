//! The real CLI in a local directory with Windows-compatible Unicode names.
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
    sync::atomic::{AtomicU64, Ordering},
};

const STUDIO: &str = include_str!("../examples/studio.scene.json");
const MODERN: &str = "2026-07-28";

struct Sandbox(PathBuf);
impl Sandbox {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("Раздел 2 Room {}-{n}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }

    fn at(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn command(&self, name: &str) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_rozzmodeling"));
        command.arg(name).current_dir(&self.0);
        command
    }
}
impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn render(s: &Sandbox, from: &Path, to: &Path) -> Output {
    s.command("render")
        .arg("--scene")
        .arg(from)
        .args([
            "--backend",
            "cpu",
            "--width",
            "17",
            "--height",
            "11",
            "--out",
        ])
        .arg(to)
        .output()
        .unwrap()
}

fn json_ok(out: Output) -> Value {
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.stderr.is_empty());
    let result: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(result["ok"], true);
    result
}

fn refusal(out: Output, code: &str) {
    assert!(
        !out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stdout)
    );
    assert!(out.stdout.is_empty());
    let got: Value = serde_json::from_slice(&out.stderr).unwrap();
    assert_eq!(got["ok"], false);
    assert_eq!(got["error"]["code"], code, "{got}");
}

#[test]
fn utf8_bom_and_relative_paths_reach_the_same_local_cpu_renderer() {
    let s = Sandbox::new();
    let source = s.at("Проект 01.scene.json");
    let with_bom = format!("\u{feff}{}", STUDIO.replace('\n', "\r\n"));
    fs::write(&source, &with_bom).unwrap();
    fs::write(s.at("control.scene.json"), STUDIO).unwrap();
    fs::write(s.at("Кадр 画.PNG"), b"previous frame").unwrap();

    json_ok(render(&s, &source, Path::new("Кадр 画.PNG")));
    json_ok(render(
        &s,
        Path::new("control.scene.json"),
        Path::new("контроль.png"),
    ));
    let result = fs::read(s.at("Кадр 画.PNG")).unwrap();
    assert_eq!(&result[..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(&result[16..24], &[0, 0, 0, 17, 0, 0, 0, 11]);
    assert_eq!(result, fs::read(s.at("контроль.png")).unwrap());
    assert_eq!(fs::read_to_string(source).unwrap(), with_bom);
}

#[test]
fn local_stdio_reads_the_named_bom_scene_and_shuts_down_after_crlf() {
    let s = Sandbox::new();
    let mut scene: Value = serde_json::from_str(STUDIO).unwrap();
    let objects = scene["objects"].as_array_mut().unwrap();
    objects.truncate(1);
    objects[0]["id"] = json!("Примета");
    let named = "Сцена 画.json";
    fs::write(s.at(named), format!("\u{feff}{scene}\r\n")).unwrap();
    let mut mcp = s
        .command("mcp")
        .args(["--scene", named])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut pipe = mcp.stdin.take().unwrap();
    let mut replies = BufReader::new(mcp.stdout.take().unwrap());
    let meta = json!({"io.modelcontextprotocol/protocolVersion":MODERN,"io.modelcontextprotocol/clientCapabilities":{}});
    let mut rpc = |id, method, params| {
        let frame = json!({"jsonrpc":"2.0","id":id,"method":method,"params":params});
        pipe.write_all(format!("{frame}\r\n").as_bytes()).unwrap();
        let mut line = String::new();
        replies.read_line(&mut line).unwrap();
        assert!(line.ends_with('\n'));
        let row: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(row["id"], id);
        row
    };
    let discover = rpc(1, "server/discover", json!({"_meta":meta}));
    assert_eq!(discover["result"]["supportedVersions"][0], MODERN);
    let opened = rpc(
        2,
        "tools/call",
        json!({"_meta":meta,"name":"scene_open","arguments":{}}),
    );
    assert_eq!(opened["result"]["isError"], false, "{opened}");
    let id = &opened["result"]["structuredContent"]["scene_id"];
    let inspected = rpc(
        3,
        "tools/call",
        json!({"_meta":meta,"name":"scene_inspect","arguments":{"scene_id":id,"full":true}}),
    );
    assert_eq!(inspected["result"]["isError"], false, "{inspected}");
    let data = &inspected["result"]["structuredContent"];
    assert_eq!(data["revision"], 0);
    let contents = data["scene"]["objects"].as_array().unwrap();
    assert_eq!(contents.len(), 1);
    assert_eq!(contents[0]["id"], "Примета");
    drop(pipe);
    assert_eq!(replies.read_line(&mut String::new()).unwrap(), 0);
    let result = mcp.wait_with_output().unwrap();
    assert!(result.status.success());
    assert!(result.stderr.is_empty());
}

#[cfg(any(unix, windows))]
#[test]
fn destination_hard_link_to_input_is_rejected_without_alias_replacement() {
    let s = Sandbox::new();
    let source = s.at("Проект.scene.json");
    let dest = s.at("Кадр.PNG");
    fs::write(&source, STUDIO).unwrap();
    fs::hard_link(&source, &dest).unwrap();
    refusal(render(&s, &source, &dest), "output_conflict");
    assert_eq!(fs::read(&source).unwrap(), STUDIO.as_bytes());
    assert_eq!(fs::read(&dest).unwrap(), STUDIO.as_bytes());
    assert_eq!(fs::read_dir(&s.0).unwrap().count(), 2);
}

#[test]
fn explicit_in_place_apply_still_stages_and_saves_the_real_scene() {
    let s = Sandbox::new();
    let name = "Исходная сцена.json";
    fs::write(s.at(name), STUDIO).unwrap();
    let commands = json!({"version":1,"commands":[{"op":"modify_object",
        "id":"limestone-floor", "position":[0,-0.175,0.8]}]});
    fs::write(s.at("Изменения.json"), commands.to_string()).unwrap();
    json_ok(
        s.command("apply")
            .args([
                "--scene",
                name,
                "--commands",
                "Изменения.json",
                "--out",
                name,
            ])
            .output()
            .unwrap(),
    );
    let actual: Value = serde_json::from_slice(&fs::read(s.at(name)).unwrap()).unwrap();
    assert_eq!(actual["objects"][0]["position"], json!([0.0, -0.175, 0.8]));
    assert_eq!(fs::read_dir(&s.0).unwrap().count(), 2);
}
