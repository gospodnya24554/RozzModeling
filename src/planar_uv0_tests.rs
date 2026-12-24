use super::*;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(0);

struct Room(PathBuf);

impl Room {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "rozz-planar-uv0-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn source(&self) -> PathBuf {
        let path = self.0.join("source.json");
        fs::write(
            &path,
            serde_json::to_vec(&json!({
                "version":1,
                "camera":{"eye":[2,2,7],"target":[0,0,0],"fov_y_deg":49},
                "light":{"direction":[0.27,0.55,0.79],"color":[1.,0.95,0.89],"intensity":2.4},
                "objects":[{
                    "id":"surface","position":[0.125,-0.25,0.5],
                    "geometry":{
                        "kind":"mesh",
                        "positions":[[-2,-1,0],[2,-1,0],[1,1,0],[-1.5,1,0]],
                        "indices":[0,1,2,0,2,3]
                    },
                    "material":{"base_color":[1.,1.,1.],"roughness":0.86,"metallic":0.}
                }]
            }))
            .unwrap(),
        )
        .unwrap();
        path
    }

    fn check_clean(&self) {
        assert!(fs::read_dir(&self.0).unwrap().all(|e| !e
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".rozz-")));
    }
}

impl Drop for Room {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn args(source: &Path, out: &Path) -> Vec<String> {
    [
        "--scene",
        source.to_str().unwrap(),
        "--object",
        "surface",
        "--out",
        out.to_str().unwrap(),
    ]
    .map(str::to_owned)
    .to_vec()
}

#[test]
fn refreshed_source_at_real_publish_barrier_discards_encoded_projection() {
    let room = Room::new();
    let source = room.source();
    let out = room.0.join("projected.json");
    let mut changed = fs::read(&source).unwrap();
    changed.push(b'\n');
    let err = run_with(&args(&source, &out), || {
        // This is the real shared publisher callback after complete JSON
        // serialization and file sync, not a time-sensitive external race.
        fs::write(&source, &changed).unwrap();
        Ok(())
    })
    .unwrap_err();
    assert_eq!(err.code, "input_changed");
    assert_eq!(fs::read(&source).unwrap(), changed);
    assert!(!out.exists());
    room.check_clean();
}

#[test]
fn competing_destination_at_real_publish_barrier_stays_exact() {
    let room = Room::new();
    let source = room.source();
    let prior = fs::read(&source).unwrap();
    let out = room.0.join("projected.json");
    let sentinel = b"a different complete output\n";
    let err = run_with(&args(&source, &out), || {
        fs::write(&out, sentinel).unwrap();
        Ok(())
    })
    .unwrap_err();
    assert_eq!(err.code, "output_conflict");
    assert_eq!(fs::read(&source).unwrap(), prior);
    assert_eq!(fs::read(&out).unwrap(), sentinel);
    room.check_clean();
}
