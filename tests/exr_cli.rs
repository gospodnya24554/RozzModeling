use serde_json::Value;
use std::{
    fs,
    path::Path,
    process::{Command, Output},
};

fn in_scratch(tag: &str, run: impl FnOnce(&Path)) {
    let tmp = std::env::temp_dir().join(format!("rozz-exr-{}-{tag}", std::process::id()));
    fs::create_dir(&tmp).unwrap();
    struct Cleanup<'a>(&'a Path);
    impl Drop for Cleanup<'_> {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(self.0);
        }
    }
    let _cleanup = Cleanup(&tmp);
    run(&tmp);
}

fn trace(tmp: &Path, flags: &[&str], out: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
        .current_dir(tmp)
        .args([
            "trace",
            "--preset",
            "studio",
            "--samples",
            "2",
            "--width",
            "7",
            "--height",
            "5",
            "--seed",
            "5",
        ])
        .args(flags)
        .args(["--out", out])
        .output()
        .unwrap()
}

#[test]
fn trace_exr_is_explicit_and_preserves_both_existing_modes() {
    in_scratch("formats", |tmp| {
        for (flags, filename, format, magic) in [
            (
                &["--exr"][..],
                "frame.ExR",
                "exr",
                &b"\x76\x2f\x31\x01\x02\0\0\0"[..],
            ),
            (&["--hdr"][..], "frame.HdR", "hdr", &b"#?RADIANCE\n"[..]),
            (&["--hdr"][..], "hdr-no-suffix", "hdr", &b"#?RADIANCE\n"[..]),
            (&[][..], "frame.PnG", "png", &b"\x89PNG\r\n\x1a\n"[..]),
            (&[][..], "png-no-suffix", "png", &b"\x89PNG\r\n\x1a\n"[..]),
        ] {
            let got = trace(tmp, flags, filename);
            assert!(
                got.status.success(),
                "{}",
                String::from_utf8_lossy(&got.stderr)
            );
            let report: Value = serde_json::from_slice(&got.stdout).unwrap();
            assert_eq!(report["format"], format);
            assert_eq!(report["backend"], "path_trace_cpu");
            assert_eq!(report["traced_samples"], 7 * 5 * 2);
            assert!(fs::read(tmp.join(filename)).unwrap().starts_with(magic));
        }
        assert_eq!(
            fs::read(tmp.join("frame.HdR")).unwrap(),
            fs::read(tmp.join("hdr-no-suffix")).unwrap()
        );
        assert_eq!(
            fs::read(tmp.join("frame.PnG")).unwrap(),
            fs::read(tmp.join("png-no-suffix")).unwrap()
        );
    });
}

#[test]
fn invalid_exr_combinations_never_create_or_replace_output() {
    in_scratch("conflicts", |tmp| {
        for (flags, name, error_code) in [
            (&["--exr", "--hdr"][..], "guard.exr", "usage"),
            (&["--hdr", "--exr"][..], "guard.exr", "usage"),
            (&["--exr", "--exr"][..], "guard.exr", "usage"),
            (&["--exr", "--exposure", "0"][..], "guard.exr", "usage"),
            (&[][..], "guard.exr", "output_format"),
            (&["--hdr"][..], "guard.exr", "output_format"),
            (&["--exr"][..], "guard.png", "output_format"),
            (&["--exr"][..], "guard.hdr", "output_format"),
            (&["--exr"][..], "guard.", "output_format"),
            (&["--exr"][..], "guard", "output_format"),
        ] {
            let path = tmp.join(name);
            for exists in [false, true] {
                if exists {
                    fs::write(&path, b"keep previous image").unwrap();
                }
                let got = trace(tmp, flags, name);
                assert!(!got.status.success(), "{flags:?} {name}");
                let error: Value = serde_json::from_slice(&got.stderr).unwrap();
                assert_eq!(error["error"]["code"], error_code, "{flags:?} {name}");
                assert_eq!(fs::read_dir(tmp).unwrap().count(), usize::from(exists));
                if exists {
                    assert_eq!(fs::read(&path).unwrap(), b"keep previous image");
                    fs::remove_file(&path).unwrap();
                }
            }
        }
    });
}
