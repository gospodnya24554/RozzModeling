#![cfg(all(target_os = "windows", target_arch = "x86_64"))]

use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

const FIXTURE: &[u8] = include_bytes!("../examples/finite-landmarks.scene.json");
const SOURCE: &str = "Рельеф и порог.scene.json";

struct Work(PathBuf);
impl Work {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("Раздел 2 Terrain {}-{n}", std::process::id()));
        fs::create_dir(&path).unwrap();
        fs::write(path.join(SOURCE), FIXTURE).unwrap();
        Self(path)
    }

    fn place(&self, source: &Path, out: &Path, x: &str, z: &str) -> Output {
        Command::new(env!("CARGO_BIN_EXE_rozzmodeling"))
            .current_dir(&self.0)
            .args(["place-on-terrain", "--scene"])
            .arg(source)
            .args([
                "--terrain",
                "authored",
                "--object",
                "red-threshold",
                "--x",
                x,
                "--z",
                z,
                "--clearance",
                "0.0625",
                "--out",
            ])
            .arg(out)
            .output()
            .unwrap()
    }
}
impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn failure(process: Output, code: &str) {
    assert!(
        !process.status.success(),
        "{}",
        String::from_utf8_lossy(&process.stdout)
    );
    assert!(process.stdout.is_empty());
    let response: Value = serde_json::from_slice(&process.stderr).unwrap();
    assert_eq!(response["error"]["code"], code, "{response}");
}

#[test]
fn relative_and_drive_absolute_names_use_existing_box_grounding() {
    let work = Work::new();
    let cases = [
        ("-1.28", "-0.45", [3215185674, 1065536802, 3202770534], 439),
        ("-0.32", "0.22", [3198408458, 1065601124, 1046562734], 243),
        (
            "-2.1000001430511475",
            "-0.35",
            [3221644903, 1065513182, 3199415091],
            480,
        ),
    ];
    for (i, (x, z, want, face)) in cases.into_iter().enumerate() {
        let name = format!("результат {i}.scene.json");
        let path = work.0.join(&name);
        let from = if i == 1 {
            work.0.join(SOURCE)
        } else {
            PathBuf::from(SOURCE)
        };
        let to = if i == 1 {
            path.clone()
        } else {
            PathBuf::from(&name)
        };
        let p = work.place(&from, &to, x, z);
        assert!(p.status.success(), "{}", String::from_utf8_lossy(&p.stderr));
        assert!(p.stderr.is_empty());
        let r: Value = serde_json::from_slice(&p.stdout).unwrap();
        assert_eq!(r["ok"], true);
        assert_eq!(r["surface"]["triangle"], face);
        let saved: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
        for value in [&r["position"], &saved["objects"][0]["position"]] {
            let words: Vec<u32> = value
                .as_array()
                .unwrap()
                .iter()
                .map(|w| (w.as_f64().unwrap() as f32).to_bits())
                .collect();
            assert_eq!(words, want);
        }
    }
    assert_eq!(fs::read(work.0.join(SOURCE)).unwrap(), FIXTURE);
    assert_eq!(fs::read_dir(&work.0).unwrap().count(), 4);
}

#[test]
fn leaves_are_not_clobbered_or_created_on_rejected_scope() {
    let work = Work::new();
    let root = Path::new(SOURCE);
    let out = Path::new("новый.scene.json");
    failure(
        work.place(root, out, "-2.1000003814697266", "-0.35"),
        "terrain_placement_outside",
    );
    assert!(!work.0.join(out).exists());
    fs::write(work.0.join(out), b"already occupied").unwrap();
    failure(work.place(root, out, "-0.32", "0.22"), "output_conflict");
    assert_eq!(fs::read(work.0.join(out)).unwrap(), b"already occupied");
    let alias = Path::new("та же сцена.json");
    fs::hard_link(work.0.join(root), work.0.join(alias)).unwrap();
    failure(
        work.place(alias, Path::new("другой.scene.json"), "-0.32", "0.22"),
        "input_file_type",
    );
    failure(
        work.place(root, Path::new("выход:поток.scene.json"), "-0.32", "0.22"),
        "usage",
    );
    assert!(!work.0.join("другой.scene.json").exists());
    assert_eq!(fs::read(work.0.join(root)).unwrap(), FIXTURE);
    assert_eq!(fs::read_dir(&work.0).unwrap().count(), 3);
}
