use super::*;
use std::{
    fs::{self, OpenOptions},
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

const PROJECT: &[u8] = br#"{"version":1,"camera":{"eye":[0,1,5],"target":[0,0,0],"fov_y_deg":45},"light":{"direction":[0,0,1],"color":[1,1,1],"intensity":1},"objects":[{"id":"target","position":[0,0,0],"geometry":{"kind":"mesh","positions":[[0,0,0],[1,0,0],[0,1,0]],"indices":[0,1,2],"uv":[[0,0],[1,0],[0,1]]},"material":{"base_color":[1,1,1],"roughness":0.6,"metallic":0}}]}"#;

struct Work(PathBuf);
impl Work {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("Краска guard {}-{n}", std::process::id()));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
}
impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn both_live_sources_deny_writes_and_a_late_destination_wins() {
    for role in [Role::BaseColor, Role::MetallicRoughness, Role::Normal] {
        check_publication_guards(role);
    }
}

fn check_publication_guards(role: Role) {
    let w = Work::new();
    let source = w.0.join("Исходный проект.json");
    let png = w.0.join("Авторская карта.png");
    let out = w.0.join("Новый проект.json");
    let texture = crate::texture::make_test_image(1, 1, 3, &[17, 91, 233]);
    let project = if matches!(role, Role::Normal) {
        let mut scene = Scene::parse(std::str::from_utf8(PROJECT).unwrap()).unwrap();
        let target = &mut scene.objects[0];
        let crate::scene::Geometry::Mesh { normals, .. } = &mut target.geometry else {
            unreachable!("direct mesh fixture");
        };
        normals.extend([glam::Vec3::Z; 3]);
        target.normal_texture = Some(Box::new(crate::texture::NormalBinding {
            image: 0,
            scale: 0.625,
            tangents: [glam::Vec4::new(1.0, -0.0, 0.0, -1.0); 3].into(),
        }));
        scene
            .images
            .push(crate::texture::make_test_image(1, 1, 3, &[128, 128, 255]));
        serde_json::to_vec(&scene).unwrap()
    } else {
        PROJECT.to_vec()
    };
    fs::write(&source, &project).unwrap();
    fs::write(&png, texture.bytes()).unwrap();
    let args = [
        "--scene",
        source.to_str().unwrap(),
        "--object",
        "target",
        "--png",
        png.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
    ]
    .map(str::to_owned);
    let got = run_with(role, &args, || {
        for path in [&source, &png] {
            assert_eq!(
                OpenOptions::new()
                    .write(true)
                    .open(path)
                    .unwrap_err()
                    .raw_os_error(),
                Some(32)
            );
        }
        fs::write(&out, b"other writer").unwrap();
        Ok(())
    })
    .unwrap_err();
    assert_eq!(got.code, "output_conflict");
    assert_eq!(fs::read(out).unwrap(), b"other writer");
    assert_eq!(fs::read(source).unwrap(), project);
    assert_eq!(fs::read(png).unwrap(), texture.bytes());
    assert_eq!(fs::read_dir(&w.0).unwrap().count(), 3);
}
