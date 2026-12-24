//! The native opt-in rejects conflicting editor modes before any I/O.
use std::process::Command;

fn run(args: &[&str]) -> (std::process::ExitStatus, Vec<u8>, serde_json::Value) {
    let output = Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
        .args(args)
        .env_remove("ROZZ_EDITOR_BRIDGE_TOKEN")
        .output()
        .unwrap();
    let err = serde_json::from_slice(&output.stderr).unwrap();
    (output.status, output.stdout, err)
}

#[test]
fn editor_bridge_does_not_dispatch_conflicting_or_unbound_modes() {
    for (args, path) in [
        (
            &["window", "--scene", "missing.json", "--editor-loopback"][..],
            "--editor-loopback",
        ),
        (
            &["window", "--editor-bridge", "--asset", "missing.glb"][..],
            "--asset",
        ),
        (
            &[
                "window",
                "--editor-bridge",
                "--scene",
                "missing.json",
                "--indexed-atlas",
                "m.rzim",
            ][..],
            "--indexed-atlas",
        ),
        (
            &[
                "window",
                "--editor-bridge",
                "--scene",
                "//remote/share/input.json",
            ][..],
            "--scene",
        ),
        (
            &[
                "window",
                "--editor-bridge",
                "--scene",
                "a.json",
                "--scene",
                "b.json",
            ][..],
            "--scene",
        ),
    ] {
        let (status, stdout, err) = run(args);
        assert!(!status.success());
        assert!(stdout.is_empty());
        assert_eq!(err["error"]["code"], "usage");
        assert_eq!(err["error"]["path"], path);
    }
}

#[test]
fn editor_bridge_checks_build_and_loopback_before_opening_scene() {
    let (status, stdout, err) = run(&[
        "window",
        "--editor-loopback",
        "--scene",
        "explicitly-absent-scene.json",
        "--editor-bridge",
    ]);
    assert!(!status.success());
    assert!(stdout.is_empty());
    assert_eq!(
        err["error"]["code"],
        if cfg!(feature = "desktop") {
            "editor_loopback_auth"
        } else {
            "desktop_disabled"
        }
    );
}
