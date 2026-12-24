//! Exercise the real offline command on the shipped, self-contained sample.
//! Windows x64 needs a local fixed NTFS temporary directory.
#![cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
use serde_json::Value;
use std::{
    fs,
    io::Cursor,
    path::{Path, PathBuf},
    process::{Command, Output},
};

const SCENE: &[u8] = include_bytes!("../examples/trace-normal-relief.scene.json");
struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn trace(dir: &Path, scene: &str, name: &str, mapped: bool) -> Output {
    let mut run = Command::new(env!("CARGO_BIN_EXE_rozzmodeling"));
    run.current_dir(dir).args([
        "trace",
        "--scene",
        scene,
        "--width",
        "49",
        "--height",
        "37",
        "--samples",
        "4",
        "--seed",
        "23",
        "--out",
        name,
    ]);
    if mapped {
        run.arg("--authored-normal-map");
    }
    run.output().unwrap()
}

fn rgb(file: &[u8]) -> Vec<u8> {
    let mut decoder = png::Decoder::new(Cursor::new(file)).read_info().unwrap();
    let mut pixels = vec![0; decoder.output_buffer_size()];
    let info = decoder.next_frame(&mut pixels).unwrap();
    assert_eq!(
        (info.width, info.height, info.color_type, info.bit_depth),
        (49, 37, png::ColorType::Rgb, png::BitDepth::Eight)
    );
    pixels
}

#[test]
fn embossed_sample_changes_visible_shading_but_zero_strength_matches_plain_trace() {
    let dir =
        Scratch(std::env::temp_dir().join(format!("rozz-normal-picture-{}", std::process::id())));
    fs::create_dir(&dir.0).unwrap();
    fs::write(dir.0.join("relief.json"), SCENE).unwrap();
    let mut zero: Value = serde_json::from_slice(SCENE).unwrap();
    zero["objects"][0]["normal_texture"]["scale"] = 0.into();
    fs::write(dir.0.join("zero.json"), serde_json::to_vec(&zero).unwrap()).unwrap();
    zero["objects"][0]
        .as_object_mut()
        .unwrap()
        .remove("normal_texture");
    zero.as_object_mut().unwrap().remove("images");
    fs::write(dir.0.join("plain.json"), serde_json::to_vec(&zero).unwrap()).unwrap();

    let render = |src: &str, name: &str, mapped| {
        let out = trace(&dir.0, src, name, mapped);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let report: Value = serde_json::from_slice(&out.stdout).unwrap();
        let data = fs::read(dir.0.join(name)).unwrap();
        assert_eq!(report["traced_samples"], 49 * 37 * 4);
        assert_eq!(report["output_bytes"], data.len());
        assert_eq!(
            report["trace_profile"].as_str(),
            mapped.then_some("opaque_authored_normal_map")
        );
        data
    };
    let a = render("relief.json", "mapped.png", true);
    let b = render("zero.json", "zero.png", true);
    let c = render("plain.json", "plain.png", false);
    assert_eq!(b, c);
    let (a_rgb, b_rgb) = (rgb(&a), rgb(&b));
    assert!(
        a_rgb
            .as_chunks::<3>()
            .0
            .iter()
            .zip(b_rgb.as_chunks::<3>().0)
            .filter(|(on, off)| on != off)
            .count()
            > 64
    );
    // Both entry points now shade the same material. Only the legacy alias
    // explicitly requests the guarded new-file publication contract.
    assert_eq!(render("relief.json", "noflag.png", false), a);
    assert_eq!(render("plain.json", "guarded-plain.png", true), c);
    let refused = trace(&dir.0, "relief.json", "mapped.png", true);
    assert!(!refused.status.success());
    let error: Value = serde_json::from_slice(&refused.stderr).unwrap();
    assert_eq!(error["error"]["code"], "output_conflict");
    assert_eq!(fs::read(dir.0.join("mapped.png")).unwrap(), a);
    assert_eq!(fs::read(dir.0.join("relief.json")).unwrap(), SCENE);
}
