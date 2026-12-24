use serde_json::{json, Value};
use std::{
    fs,
    path::Path,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
fn run(dir: &Path, args: &[&str], ok: bool) -> Value {
    let o = Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap();
    assert_eq!(
        o.status.success(),
        ok,
        "{:?}: stdout {} stderr {}",
        args,
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
    serde_json::from_slice(if ok { &o.stdout } else { &o.stderr }).unwrap()
}
fn directory() -> std::path::PathBuf {
    static ID: AtomicUsize = AtomicUsize::new(0);
    let p = std::env::temp_dir().join(format!(
        "rozz-r148-world-{}-{}",
        std::process::id(),
        ID.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&p).unwrap();
    p
}
#[test]
fn camera_motion_reads_local_mesh_chunks_returns_on_cache_hits_and_survives_without_field() {
    let dir = directory();
    let side = 81;
    let heights: Vec<_> = (0..side * side)
        .map(|p| {
            let (x, z) = (p % side, p / side);
            if (34..=42).contains(&x) && (34..=42).contains(&z) {
                if x == 34 || x == 42 || z == 34 || z == 42 {
                    if x == 38 && z == 42 {
                        3.
                    } else {
                        6.
                    }
                } else {
                    1.
                }
            } else {
                (side - z) as f32 * 0.04 + 0.02 * (x as f32 - 38.).abs()
            }
        })
        .collect();
    fs::write(dir.join("field.json"),json!({"version":1,"intervals":80,"origin_xz":[0,0],"cell_m":1,"heights":heights,"river_cells":7,"cache_kib":64,
            "camera":{"eye":[38,24,53],"target":[38,1,38],"fov_y_deg":54}}).to_string()).unwrap();
    let b = run(
        &dir,
        &[
            "asset-project",
            "build-world",
            "--heightfield",
            "field.json",
            "--out",
            "map.rzworld",
        ],
        true,
    );
    assert_eq!(b["chunks"], 100);
    assert!(b["lake_triangles"].as_u64().unwrap() > 0);
    assert!(b["river_triangles"].as_u64().unwrap() > 0);
    fs::rename(dir.join("field.json"), dir.join("hidden")).unwrap();
    let v = run(
        &dir,
        &[
            "asset-project",
            "stream-world",
            "--store",
            "map.rzworld",
            "--at",
            "6,5",
            "--at",
            "6.1,5",
            "--at",
            "64,65",
            "--at",
            "38,38",
            "--at",
            "6,5",
        ],
        true,
    );
    let steps = v["frames"].as_array().unwrap();
    let f = &steps[0];
    assert!(f["visible_chunks"].as_u64().unwrap() > 1);
    assert!(f["high"].as_u64().unwrap() > 0);
    assert!(f["low"].as_u64().unwrap() > 0);
    assert!(f["source_payload_bytes_read"].as_u64().unwrap() < b["file_bytes"].as_u64().unwrap());
    assert_eq!(f["active_ids"], steps[4]["active_ids"]);
    assert_ne!(f["active_ids"], steps[2]["active_ids"]);
    assert!(steps[1]["cache_hits"].as_u64().unwrap() > 0);
    assert!(steps[4]["evictions"].as_u64().unwrap() > 0);
    for f in steps {
        assert!(
            f["retained_payload_bytes"].as_u64().unwrap()
                <= v["cache_budget_bytes"].as_u64().unwrap()
        );
        assert!(f["active_mesh_bytes"].as_u64().unwrap() > 0);
    }
    let r = run(
        &dir,
        &[
            "render",
            "--scene",
            "map.rzworld",
            "--width",
            "160",
            "--height",
            "100",
            "--out",
            "map.png",
        ],
        true,
    );
    assert!(r["ok"].as_bool().unwrap());
    assert!(dir.join("map.png").metadata().unwrap().len() > 300);
    fs::remove_dir_all(dir).unwrap();
}
