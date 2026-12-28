//! The ordinary renderer reads the selected externally backed page, not a
//! substitute image or a synthetic view of the catalog.
use serde_json::{json, Value};
use std::{fs, path::PathBuf, process::Command};

#[test]
fn external_project_has_lazy_catalog_native_page_parity_and_preserving_replacement() {
    let root = std::env::temp_dir().join(format!("rozz-asset-project-{}", std::process::id()));
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    fs::create_dir(&root).unwrap();
    let _cleanup = Cleanup(root.clone());
    let bin = env!("CARGO_BIN_EXE_rozzmodeling");
    let run = |args: &[&str], ok: bool| {
        let output = Command::new(bin)
            .current_dir(&root)
            .args(args)
            .output()
            .unwrap();
        assert_eq!(
            output.status.success(),
            ok,
            "{:?}: {} {}",
            args,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice::<Value>(if ok { &output.stdout } else { &output.stderr }).unwrap()
    };
    let native: Value =
        serde_json::from_str(include_str!("../examples/trace-composed-media.scene.json")).unwrap();
    let mut second = native.clone();
    second["light"]["color"] = json!([0.02, 0.65, 0.21]);
    for (name, doc) in [("a.json", &native), ("b.json", &second)] {
        fs::write(root.join(name), serde_json::to_vec(doc).unwrap()).unwrap();
    }
    run(
        &[
            "asset-project",
            "pack",
            "--out",
            "set.rzassets",
            "--scene",
            "a.json",
            "--scene",
            "b.json",
        ],
        true,
    );
    let old = fs::read(root.join("set.rzassets")).unwrap();
    let info = run(&["asset-project", "info", "--store", "set.rzassets"], true);
    assert_eq!(info["pages"], 2);
    assert_eq!(
        info["image_refs"],
        native["images"].as_array().unwrap().len() * 2
    );
    assert_eq!(info["payload_bytes_read"], 0);
    let render = |src: &str, out: &str, page: Option<&str>| {
        let mut a = vec![
            "render", "--scene", src, "--width", "96", "--height", "64", "--out", out,
        ];
        if let Some(p) = page {
            a.extend(["--asset-page", p]);
        }
        run(&a, true);
        fs::read(root.join(out)).unwrap()
    };
    let a = render("a.json", "ca.png", None);
    let b = render("b.json", "cb.png", None);
    assert_ne!(a, b);
    assert_eq!(render("set.rzassets", "a.png", None), a);
    assert_eq!(render("set.rzassets", "b.png", Some("1")), b);
    let denied = run(
        &[
            "render",
            "--scene",
            "set.rzassets",
            "--asset-page",
            "2",
            "--out",
            "absent.png",
        ],
        false,
    );
    assert_eq!(denied["error"]["code"], "asset_page");
    assert!(!root.join("absent.png").exists());
    run(
        &[
            "asset-project",
            "replace",
            "--store",
            "set.rzassets",
            "--page",
            "0",
            "--scene",
            "b.json",
            "--out",
            "new.rzassets",
        ],
        true,
    );
    assert_eq!(fs::read(root.join("set.rzassets")).unwrap(), old);
    assert_eq!(render("new.rzassets", "replaced.png", None), b);
    assert_eq!(render("new.rzassets", "retained.png", Some("1")), b);
    run(
        &[
            "asset-project",
            "extract",
            "--store",
            "set.rzassets",
            "--page",
            "1",
            "--out",
            "again.json",
        ],
        true,
    );
    assert_eq!(render("again.json", "round.png", None), b);
    // The content is small on disk, but its decoded 655360 texels exceed the
    // old per-image cap. Both normal raster and CPU trace must use the same
    // external provenance when rechecking generated material budgets.
    fn solid(w: u32, h: u32) -> Vec<u8> {
        let mut png = Vec::new();
        {
            let mut e = png::Encoder::new(&mut png, w, h);
            e.set_color(png::ColorType::Rgb);
            e.set_depth(png::BitDepth::Eight);
            e.write_header()
                .unwrap()
                .write_image_data(&[77, 141, 219].repeat((w * h) as usize))
                .unwrap();
        }
        png
    }
    use base64::{engine::general_purpose::STANDARD, Engine};
    let mut body = native.clone();
    body.as_object_mut().unwrap().remove("images");
    for ob in body["objects"].as_array_mut().unwrap() {
        let o = ob.as_object_mut().unwrap();
        for name in [
            "base_color_texture",
            "normal_texture",
            "metallic_roughness_texture",
        ] {
            o.remove(name);
        }
    }
    body["objects"][0]["base_color_texture"] = json!({"image":0,"alpha_factor":1});
    fs::write(root.join("body.json"), serde_json::to_vec(&body).unwrap()).unwrap();
    let big = solid(1024, 640);
    fs::write(root.join("wide.png"), &big).unwrap();
    // Use an 8193x1 PNG so the legacy inline scene genuinely exceeds the 8K per-edge cap.
    let too_wide = solid(8193, 1);
    body["images"] = json!([STANDARD.encode(&too_wide)]);
    fs::write(
        root.join("legacy-too-large.json"),
        serde_json::to_vec(&body).unwrap(),
    )
    .unwrap();
    run(
        &[
            "render",
            "--scene",
            "legacy-too-large.json",
            "--out",
            "legacy-invalid.png",
        ],
        false,
    );
    body["images"] = json!([STANDARD.encode(solid(1, 1))]);
    fs::write(root.join("flat.json"), serde_json::to_vec(&body).unwrap()).unwrap();
    run(
        &[
            "asset-project",
            "pack",
            "--out",
            "wide.rzassets",
            "--scene",
            "body.json",
            "--png",
            "wide.png",
        ],
        true,
    );
    assert_eq!(
        render("wide.rzassets", "wide-raster.png", None),
        render("flat.json", "control-raster.png", None)
    );
    for (scene, out) in [
        ("wide.rzassets", "wide-trace.png"),
        ("flat.json", "control-trace.png"),
    ] {
        run(
            &[
                "trace",
                "--scene",
                scene,
                "--out",
                out,
                "--samples",
                "2",
                "--seed",
                "7",
                "--width",
                "96",
                "--height",
                "64",
            ],
            true,
        );
    }
    assert_eq!(
        fs::read(root.join("wide-trace.png")).unwrap(),
        fs::read(root.join("control-trace.png")).unwrap()
    );
}
