use super::{run, run_with};
use crate::{
    indexed_tiles,
    render::Renderer,
    scene::{Camera, Generated, Geometry, Light, Material, Mesh, Object, Scene},
};
use glam::Vec3;
use serde_json::{json, Value};
use std::{
    fs,
    os::unix::fs::symlink,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

const TILE_BYTES: usize = 120;
const DIR_END: usize = 256;

fn bounds() -> Camera {
    Camera {
        eye: Vec3::new(0.5, 1.9, 6.4),
        target: Vec3::new(0.08, 0.43, 0.0),
        fov_y_deg: 37.,
    }
}

fn lamp() -> Light {
    Light {
        direction: Vec3::new(-0.2, 0.74, 0.55),
        color: Vec3::new(0.91, 0.82, 0.75),
        intensity: 3.25,
    }
}

fn authored() -> Scene {
    let tiles = (0..3)
        .map(|n| Object {
            id: format!("authored-{n}"),
            double_sided: false,
            // Authored world positions must survive RZIMT1's native
            // zero translation exactly; keep the signed-zero witness in N.
            position: Vec3::new((n as f32 - 1.) * 0.84, 0.12, 0.0 - n as f32 * 0.0625),
            geometry: Geometry::Mesh {
                positions: vec![
                    Vec3::new(-0.375, -0.5, 0.0),
                    Vec3::new(0.375, -0.5, 0.0),
                    Vec3::new(0.375, 0.625, 0.0),
                    Vec3::new(-0.375, 0.625, 0.0),
                ],
                normals: vec![
                    Vec3::new(-0.0, 0.0, 1.0),
                    Vec3::new(0.0, 0.6, 0.8),
                    Vec3::Z,
                    Vec3::Z,
                ],
                indices: vec![2, 0, 1, 3, 0, 2],
                uv: Vec::new(),
            },
            material: Material {
                base_color: Vec3::new(0.15 + n as f32 * 0.3, 0.52, 0.84 - n as f32 * 0.2),
                roughness: 0.48 + n as f32 * 0.17,
                metallic: n as f32 * 0.2,
            },
            base_color_texture: None,
            normal_texture: None,
            metallic_roughness_texture: None,
        })
        .collect();
    Scene {
        version: 1,
        stock_athletic_top: None,
        trace_media: None,
        images: Vec::new(),
        camera: Camera {
            eye: Vec3::new(-3.2, 2.5, 5.2),
            ..bounds()
        },
        light: Light {
            intensity: 2.0,
            ..lamp()
        },
        point_lights: Vec::new(),
        glass: Vec::new(),
        instances: Vec::new(),
        objects: tiles,
    }
}

struct Sample {
    root: PathBuf,
    atlas: PathBuf,
    route: PathBuf,
    native: PathBuf,
    out: PathBuf,
}
impl Drop for Sample {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}
impl Sample {
    fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "rozz-indexed-extraction-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir(&root).unwrap();
        let source = Self {
            atlas: root.join("archive terrain.rzim"),
            route: root.join("authored visits.json"),
            native: root.join("editable source.scene.json"),
            out: root.join("fresh output.scene.json"),
            root,
        };
        fs::write(&source.native, serde_json::to_vec(&authored()).unwrap()).unwrap();
        indexed_tiles::pack(
            &[
                "--scene",
                source.native.to_str().unwrap(),
                "--out",
                source.atlas.to_str().unwrap(),
            ]
            .map(str::to_owned),
        )
        .unwrap();
        assert_eq!(
            fs::metadata(&source.atlas).unwrap().len(),
            (DIR_END + 3 * TILE_BYTES) as u64
        );
        fs::write(
            &source.route,
            serde_json::to_vec(&json!({"version":1,"light":lamp(),"visits":[
                {"camera": authored().camera, "tiles":[1]},
                {"camera": bounds(), "tiles":[0,2]},
            ]}))
            .unwrap(),
        )
        .unwrap();
        source
    }
    fn args(&self, visit: &str, path: &Path) -> Vec<String> {
        [
            "--atlas",
            self.atlas.to_str().unwrap(),
            "--route",
            self.route.to_str().unwrap(),
            "--visit",
            visit,
            "--out",
            path.to_str().unwrap(),
        ]
        .into_iter()
        .map(str::to_owned)
        .collect()
    }
    fn overwrite_payload(&self, tile: usize) {
        let mut bytes = fs::read(&self.atlas).unwrap();
        bytes[DIR_END + tile * TILE_BYTES + 7] ^= 0x80;
        fs::write(&self.atlas, bytes).unwrap();
    }
}

fn mesh_words(a: &Mesh, b: &Mesh) {
    let words = |v: &crate::scene::Vertex| {
        (
            v.position.to_array().map(f32::to_bits),
            v.normal.to_array().map(f32::to_bits),
        )
    };
    assert!(a
        .vertices
        .iter()
        .map(words)
        .eq(b.vertices.iter().map(words)));
    assert_eq!(a.indices, b.indices);
    assert_eq!(
        a.material.base_color.to_array().map(f32::to_bits),
        b.material.base_color.to_array().map(f32::to_bits)
    );
    assert_eq!(
        a.material.roughness.to_bits(),
        b.material.roughness.to_bits()
    );
    assert_eq!(a.material.metallic.to_bits(), b.material.metallic.to_bits());
    assert!(
        b.uv.is_empty()
            && b.paint.is_none()
            && b.normal_paint.is_none()
            && b.metallic_roughness.is_none()
    );
}

fn frame(world: &Generated) -> (Vec<u32>, Vec<u32>) {
    let mut r = Renderer::new();
    r.enable_replay_phases();
    let rgb = r.render(world, &world.camera, 640, 360).unwrap().to_vec();
    let depth = r.replay_frame().1;
    assert!(depth.iter().any(|d| d.is_finite() && *d > 0.0));
    (rgb, depth.iter().map(|d| d.to_bits()).collect())
}

#[test]
fn one_authored_visit_preserves_pni_material_camera_light_rgb_and_every_f32_depth_word() {
    let sample = Sample::new();
    // Deliberately break another visit's payload. Its directory and route
    // must still parse, but that unselected extent must never be fetched.
    sample.overwrite_payload(1);
    let archived = fs::read(&sample.atlas).unwrap();
    let route = fs::read(&sample.route).unwrap();
    let receipt: Value =
        serde_json::from_str(&run(&sample.args("1", &sample.out)).unwrap()).unwrap();
    assert_eq!(receipt["tiles"], json!([0, 2]));
    assert_eq!(receipt["vertices"], 8);
    assert_eq!(receipt["triangles"], 4);
    assert_eq!(
        receipt["atlas"]["read_ranges"],
        json!([[0, 64], [64, 192], [256, 120], [496, 120]])
    );
    assert_eq!(receipt["atlas"]["positioned_bytes"], 496);
    assert_eq!(receipt["route"]["read_ranges"], json!([[0, route.len()]]));
    assert_eq!(receipt["payload_staging_bytes"], TILE_BYTES);
    assert_eq!(receipt["selected_payload_bytes"], 2 * TILE_BYTES);
    assert_eq!(receipt["output_buffer_bytes"], 8192);
    assert_eq!(
        receipt["output_bytes"].as_u64().unwrap(),
        fs::metadata(&sample.out).unwrap().len()
    );
    assert_eq!(fs::read(&sample.atlas).unwrap(), archived);
    assert_eq!(fs::read(&sample.route).unwrap(), route);

    let scene = Scene::parse(&fs::read_to_string(&sample.out).unwrap()).unwrap();
    assert_eq!(
        scene
            .objects
            .iter()
            .map(|o| o.id.as_str())
            .collect::<Vec<_>>(),
        ["t0000", "t0002"]
    );
    assert!(scene.images.is_empty() && scene.stock_athletic_top.is_none());
    for o in &scene.objects {
        assert_eq!(o.position.to_array().map(f32::to_bits), [0; 3]);
        let Geometry::Mesh { normals, .. } = &o.geometry else {
            panic!("expected direct editable mesh");
        };
        assert_eq!(normals[0].x.to_bits(), (-0.0_f32).to_bits());
    }
    let actual = scene.generate().unwrap();
    let mut control = authored();
    control.objects.remove(1);
    control.camera = bounds();
    control.light = lamp();
    let expected = control.generate().unwrap();
    let camera = |c: Camera| {
        (
            c.eye.to_array().map(f32::to_bits),
            c.target.to_array().map(f32::to_bits),
            c.fov_y_deg.to_bits(),
        )
    };
    let light = |l: Light| {
        (
            l.direction.to_array().map(f32::to_bits),
            l.color.to_array().map(f32::to_bits),
            l.intensity.to_bits(),
        )
    };
    // Serialization must preserve the authored nonunit light. The ordinary
    // renderer receives the normalized direction once, at native generation.
    let authored_light = lamp();
    let normalized = Light {
        direction: authored_light.direction.normalize(),
        ..authored_light
    };
    assert_eq!(camera(scene.camera), camera(bounds()));
    assert_eq!(light(scene.light), light(authored_light));
    assert_ne!(light(scene.light).0, light(normalized).0);
    assert_eq!(camera(actual.camera), camera(expected.camera));
    assert_eq!(light(actual.light), light(normalized));
    assert_eq!(light(actual.light), light(expected.light));
    assert_eq!(actual.meshes.len(), expected.meshes.len());
    for (a, b) in expected.meshes.iter().zip(&actual.meshes) {
        mesh_words(a, b);
    }
    assert_eq!(frame(&actual), frame(&expected));
}

#[test]
fn selected_crc_or_native_geometry_and_outside_route_visit_never_create_a_scene() {
    let sample = Sample::new();
    let archived = fs::read(&sample.atlas).unwrap();
    assert_eq!(
        run(&sample.args("2", &sample.out)).unwrap_err().code,
        "indexed_route"
    );
    assert_eq!(
        run(&sample.args("-1", &sample.out)).unwrap_err().code,
        "usage"
    );
    assert!(!sample.out.exists());
    sample.overwrite_payload(2); // Last selected extent, not the first.
    assert_eq!(
        run(&sample.args("1", &sample.out)).unwrap_err().code,
        "indexed_checksum"
    );
    assert!(!sample.out.exists());

    // Roughness zero is legal as metadata in the current wire catalog, but
    // not in a native untextured mesh. Valid CRCs cannot make it editable.
    let mut raw = archived;
    let at = 64 + 2 * 64 + 44;
    raw[at..at + 4].copy_from_slice(&0.0_f32.to_le_bytes());
    let crc = crc32fast::hash(&raw[64..DIR_END]);
    raw[40..44].copy_from_slice(&crc.to_le_bytes());
    let crc = crc32fast::hash(&raw[..60]);
    raw[60..64].copy_from_slice(&crc.to_le_bytes());
    fs::write(&sample.atlas, raw).unwrap();
    assert_eq!(
        run(&sample.args("1", &sample.out)).unwrap_err().code,
        "indexed_geometry"
    );
    assert!(!sample.out.exists());
}

#[test]
fn both_held_source_stamps_and_no_clobber_survive_the_commit_boundary() {
    for case in ["atlas", "route", "other writer"] {
        let sample = Sample::new();
        let problem = run_with(&sample.args("1", &sample.out), || {
            // Actual output bytes have already been written and synced to
            // our stage; the user-named leaf must not yet exist.
            assert!(!sample.out.exists());
            assert!(fs::read_dir(&sample.root).unwrap().any(|r| r
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".rozz-")));
            let path = match case {
                "atlas" => &sample.atlas,
                "route" => &sample.route,
                _ => {
                    fs::write(&sample.out, b"other writer").unwrap();
                    return Ok(());
                }
            };
            let other = sample.root.join("same bytes different inode");
            fs::write(&other, fs::read(path).unwrap()).unwrap();
            fs::rename(other, path).unwrap();
            Ok(())
        })
        .unwrap_err();
        if case == "other writer" {
            assert_eq!(problem.code, "output_conflict");
            assert_eq!(fs::read(&sample.out).unwrap(), b"other writer");
        } else {
            assert_eq!(problem.code, "indexed_changed", "{case}");
            assert!(!sample.out.exists());
        }
        assert!(fs::read_dir(&sample.root).unwrap().all(|r| !r
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".rozz-")));
    }
    let sample = Sample::new();
    symlink(&sample.native, &sample.out).unwrap();
    let original = fs::read(&sample.native).unwrap();
    assert_eq!(
        run(&sample.args("1", &sample.out)).unwrap_err().code,
        "output_conflict"
    );
    assert!(fs::symlink_metadata(&sample.out).unwrap().is_symlink());
    assert_eq!(fs::read(&sample.native).unwrap(), original);
}

#[test]
#[ignore = "requires the isolated issued archive extract/reopen receipts"]
fn issued_1024_and_full_payload_pair_keep_exact_native_f32_depth() {
    let root = PathBuf::from(
        std::env::var_os("ROZZ_R118_EXTRACT_ORACLE")
            .expect("prepared actual CLI fixture directory"),
    );
    for (name, counts) in [("mixed", (370, 640)), ("max-pair", (2048, 4096))] {
        let folder = root.join(name);
        let open = |p| {
            Scene::parse(&fs::read_to_string(folder.join(p)).unwrap())
                .unwrap()
                .generate()
                .unwrap()
        };
        let oracle = open("independent wire native.scene.json");
        let actual = open("relocated native only/openable.scene.json");
        assert_eq!(actual.meshes.len(), 2);
        assert_eq!(oracle.meshes.len(), 2);
        assert_eq!(
            (
                actual
                    .meshes
                    .iter()
                    .map(|m| m.vertices.len())
                    .sum::<usize>(),
                actual
                    .meshes
                    .iter()
                    .map(|m| m.indices.len() / 3)
                    .sum::<usize>()
            ),
            counts
        );
        for (reference, result) in oracle.meshes.iter().zip(&actual.meshes) {
            mesh_words(reference, result);
        }
        assert_eq!(
            frame(&actual),
            frame(&oracle),
            "native CPU RGB/f32 depth for {name}"
        );
    }
}
