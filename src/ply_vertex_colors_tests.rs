use super::*;
use crate::import::{into_scene, ImportKind};
#[cfg(feature = "desktop")]
use crate::render::Renderer;
use std::path::PathBuf;

const CODES: [[u8; 3]; 3] = [[0, 9, 10], [11, 128, 255], [255, 0, 11]];

fn fixture(points: [[f32; 3]; 3]) -> Vec<u8> {
    let mut raw = b"ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty uchar green\nproperty float y\nproperty float nz\nproperty uchar blue\nproperty float x\nproperty float ny\nproperty float nx\nproperty uchar red\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n".to_vec();
    for ([x, y, z], [r, g, b]) in points.into_iter().zip(CODES) {
        raw.push(g);
        raw.extend(y.to_le_bytes());
        raw.extend(1.0_f32.to_le_bytes());
        raw.push(b);
        raw.extend(x.to_le_bytes());
        raw.extend((-0.0_f32).to_le_bytes());
        raw.extend(0.0_f32.to_le_bytes());
        raw.push(r);
        raw.extend(z.to_le_bytes());
    }
    raw.push(3);
    for v in [0_u32, 1, 2] {
        raw.extend(v.to_le_bytes());
    }
    raw
}

fn imported() -> Scene {
    let mut scene = Scene::empty();
    let raw = fixture([[-1., -1., -0.], [1., -1., 0.], [0., 1., 0.]]);
    into_scene(&raw, ImportKind::PlyVertexRgb, &mut scene).unwrap();
    scene
}

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p = std::env::temp_dir().join(format!("rozz-r134-ply-{}-{nanos}", std::process::id()));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn srgb8_lookup_covers_every_code_and_refuses_every_distinct_nonmember() {
    for k in 0..=u8::MAX {
        let x = f64::from(k) / 255.0;
        let linear = if x <= 0.04045 {
            x / 12.92
        } else {
            ((x + 0.055) / 1.055).powf(2.4)
        };
        let row = decode_color([k; 3]);
        assert_eq!(row.x.to_bits(), (linear as f32).to_bits(), "code {k}");
        assert_eq!(encode_color(row), Some([k; 3]));
        assert_eq!(
            encode_color(Vec3::splat(f32::from_bits(row.x.to_bits() + 1))),
            None
        );
    }
    assert_eq!(encode_color(Vec3::new(-0.0, 0.0, 1.0)), None);
    assert_eq!(encode_color(Vec3::splat(0.5)), None);
}

#[test]
fn authored_srgb8_ply_roundtrip_preserves_xyz_normal_index_rgb_words_and_signs() {
    let room = Scratch::new();
    let a = imported();
    let native = room.0.join("native.json");
    fs::write(&native, serde_json::to_vec(&a).unwrap()).unwrap();
    let out = room.0.join("kept.ply");
    run_vertex_rgb_export(&native, &out).unwrap();
    let mut b = Scene::empty();
    let bytes = fs::read(&out).unwrap();
    into_scene(&bytes, ImportKind::PlyVertexRgb, &mut b).unwrap();
    assert_eq!(
        serde_json::to_vec(&a).unwrap(),
        serde_json::to_vec(&b).unwrap()
    );
    let generated = b.generate().unwrap();
    let m = &generated.meshes[0];
    assert_eq!(m.vertices[0].position.z.to_bits(), (-0.0_f32).to_bits());
    assert_eq!(m.vertices[1].position.z.to_bits(), 0);
    assert_eq!(m.vertices[0].normal.y.to_bits(), (-0.0_f32).to_bits());
    assert_eq!(
        m.vertex_rgb.as_ref().unwrap()[0]
            .to_array()
            .map(f32::to_bits),
        [0, 0x3b33070a, 0x3b46eb61]
    );
    assert_eq!(m.indices, vec![0, 1, 2]);
    assert_eq!(
        into_scene(&bytes, ImportKind::Ply, &mut Scene::empty())
            .unwrap_err()
            .code,
        "unsupported_ply"
    );

    let big = [[8192.25, 0., -0.], [8193., 0., 0.], [8192.75, 1., 0.]];
    let mut c = Scene::empty();
    into_scene(&fixture(big), ImportKind::PlyVertexRgb, &mut c).unwrap();
    let world = c.generate().unwrap();
    for (v, wanted) in world.meshes[0].vertices.iter().zip(big) {
        assert_eq!(
            v.position.to_array().map(f32::to_bits),
            wanted.map(f32::to_bits)
        );
    }
}

#[test]
fn s_rgb8_export_refuses_negative_zero_and_off_grid_before_creating_a_file() {
    let room = Scratch::new();
    let source = room.0.join("native.json");
    let out = room.0.join("new.ply");
    for red in [-0.0, 0.5] {
        let mut scene = imported();
        let Geometry::MeshCompactRgb { rgb, .. } = &mut scene.objects[0].geometry else {
            unreachable!()
        };
        std::sync::Arc::make_mut(rgb)[0].x = red;
        fs::write(&source, serde_json::to_vec(&scene).unwrap()).unwrap();
        let e = run_vertex_rgb_export(&source, &out).unwrap_err();
        assert_eq!(e.code, "nonrepresentable_ply_vertex_color");
        assert_eq!(e.path, "objects[0].geometry.rgb_f32le[0]");
        assert!(!out.exists());
    }
}

#[test]
fn s_rgb8_new_file_does_not_replace_a_racing_writer() {
    let room = Scratch::new();
    let source = room.0.join("native.json");
    let out = room.0.join("new.ply");
    let original = serde_json::to_vec(&imported()).unwrap();
    fs::write(&source, &original).unwrap();
    let occupied = b"racing writer must keep these bytes";
    let e = run_rgb_export_with(&source, &out, || fs::write(&out, occupied)).unwrap_err();
    assert_eq!(e.code, "output_conflict");
    assert_eq!(fs::read(&out).unwrap(), occupied);
    assert_eq!(fs::read(&source).unwrap(), original);
    assert_eq!(fs::read_dir(&room.0).unwrap().count(), 2);
}

#[test]
#[cfg(feature = "desktop")]
fn s_rgb8_issued_chart_matches_actual_cli_reopened_rgb_and_raw_depth() {
    let issued = std::env::var_os("ROZZ_R134_PLY_ISSUED_CHARTS");
    let candidate = std::env::var_os("ROZZ_R134_PLY_CANDIDATE_CHARTS");
    let (a, b) = match (issued, candidate) {
        (None, None) => return,
        (Some(a), Some(b)) => (PathBuf::from(a), PathBuf::from(b)),
        _ => panic!("configure both actual-entry PLY fixture directories"),
    };
    for i in [0, 1] {
        let native = |dir: &Path, name: String| {
            Scene::parse(&fs::read_to_string(dir.join(name)).unwrap()).unwrap()
        };
        let expected = native(&a, format!("oracle-{i}.json"));
        let got = native(&b, format!("reopened-{i}.json"));
        let render = |s: &Scene| {
            let world = s.generate().unwrap();
            let mut r = Renderer::new();
            r.enable_replay_phases();
            let rgb = r.render(&world, &s.camera, 193, 149).unwrap().to_vec();
            let z: Vec<_> = r.replay_frame().1.iter().map(|d| d.to_bits()).collect();
            assert!(z
                .iter()
                .any(|&v| f32::from_bits(v).is_finite() && f32::from_bits(v) > 0.));
            (rgb, z)
        };
        let a = render(&expected);
        let b = render(&got);
        assert_eq!(a, b, "actual CLI result vs independent native view {i}");
        println!(
            "view {i}: {} exact CPU RGB and raw reciprocal f32 depth words",
            a.1.len()
        );
    }
}
