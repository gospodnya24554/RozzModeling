use super::*;
use crate::import::{self, ImportKind};
use glam::Vec3;
use std::{path::PathBuf, time::SystemTime};

// Independently authored stage, not a byte form manufactured by the new
// producer. The tiny positive, negative zero and distinct rows stay f32.
const SOURCE: &[u8] = br#"#usda 1.0
(
    defaultPrim = "RozzModeling"
    upAxis = "Y"
    metersPerUnit = 1
)
def Xform "RozzModeling" {
    def Mesh "Mesh_0" {
        uniform token subdivisionScheme = "none"
        uniform token orientation = "rightHanded"
        point3f[] points = [(-1, -0.75, 0), (1, -0.5, 0.125), (0.25, 1, 0.375), (-0.75, 0.5, 0.25)]
        normal3f[] normals = [(0, -0.0, 1), (0, 0, 1), (0, 0.6, 0.8), (-0.0, 0, 1)] (
            interpolation = "vertex"
        )
        color3f[] primvars:displayColor = [(-0.0, 0.3125, 1), (0.875, 1.40129846e-45, 0.3125), (0.125, 0.875, 0.125), (1, 0.25, 0.625)] (
            interpolation = "vertex"
        )
        int[] faceVertexCounts = [3, 3]
        int[] faceVertexIndices = [2, 0, 1, 2, 3, 0]
    }
}
"#;

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let out = std::env::temp_dir().join(format!("rz-usda-rgb-{}-{nonce}", std::process::id()));
        fs::create_dir(&out).unwrap();
        Self(out)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn from_wire(bytes: &[u8]) -> Scene {
    let mut scene = Scene::empty();
    import::into_scene(bytes, ImportKind::Usda, &mut scene).unwrap();
    scene
}

fn write_source(room: &Scratch) -> PathBuf {
    let path = room.0.join("native-scene.json");
    fs::write(&path, serde_json::to_vec(&from_wire(SOURCE)).unwrap()).unwrap();
    path
}

#[test]
fn static_rgb_writer_reopens_all_exact_position_normal_index_and_rgb_words() {
    let room = Scratch::new();
    let input = write_source(&room);
    let dest = room.0.join("color.UsDa");
    let stats: serde_json::Value =
        serde_json::from_str(&run_vertex_rgb_export(&input, &dest).unwrap()).unwrap();
    assert_eq!(stats["scope"], "static_usda_vertex_rgb");
    assert_eq!(stats["vertex_color_rows"], 4);
    let emitted = fs::read(&dest).unwrap();
    let text = std::str::from_utf8(&emitted).unwrap();
    assert_eq!(text.matches("primvars:displayColor").count(), 1);
    for wrong in [
        "Looks",
        "material:binding",
        "primvars:st",
        "displayOpacity",
        "doubleSided",
    ] {
        assert!(!text.contains(wrong));
    }
    assert!(text.contains("-0e0") && text.contains("1e-45"));
    let old = from_wire(SOURCE).generate().unwrap();
    let back = from_wire(&emitted).generate().unwrap();
    let serial = |world: &Generated| {
        let mesh = &world.meshes[0];
        let bits = |xyz: Vec3| xyz.to_array().map(f32::to_bits);
        let p: Vec<_> = mesh.vertices.iter().map(|v| bits(v.position)).collect();
        let n: Vec<_> = mesh.vertices.iter().map(|v| bits(v.normal)).collect();
        let rgb: Vec<_> = mesh
            .vertex_rgb
            .as_ref()
            .unwrap()
            .iter()
            .copied()
            .map(bits)
            .collect();
        assert_eq!(rgb[0][0], 0x8000_0000);
        assert_eq!(rgb[1][1], 1);
        (p, n, mesh.indices.clone(), rgb)
    };
    assert_eq!(serial(&old), serial(&back));
    #[cfg(feature = "desktop")]
    for offset in [Vec3::new(0.125, 0.0, 0.0), Vec3::new(-1.125, 0.375, 0.625)] {
        let mut camera = old.camera;
        camera.eye = Vec3::new(0.0, 0.25, 3.5) + offset;
        camera.target = Vec3::ZERO;
        camera.fov_y_deg = 38.0;
        let frame = |world: &Generated| {
            let mut r = crate::render::Renderer::new();
            r.enable_replay_phases();
            let rgb = r.render(world, &camera, 131, 93).unwrap().to_vec();
            let depth: Vec<_> = r.replay_frame().1.iter().map(|z| z.to_bits()).collect();
            assert!(depth.iter().any(|d| *d != 0));
            (rgb, depth)
        };
        assert_eq!(frame(&old), frame(&back));
    }
}

#[test]
fn rgb_publication_caps_bytes_and_does_not_replace_a_racing_writer() {
    let room = Scratch::new();
    let input = write_source(&room);
    let dest = room.0.join("escaped.usda");
    let original = fs::read(&input).unwrap();
    assert_eq!(
        run_with(&input, &dest, 32, || Ok(())).unwrap_err().code,
        "usda_output_limit"
    );
    assert!(!dest.exists());
    assert_eq!(fs::read_dir(&room.0).unwrap().count(), 1);
    let old = b"racing writer must keep these bytes";
    let race = run_with(&input, &dest, MAX_IMPORT_BYTES, || fs::write(&dest, old)).unwrap_err();
    assert_eq!(race.code, "output_conflict");
    assert_eq!(fs::read(&dest).unwrap(), old);
    assert_eq!(fs::read_dir(&room.0).unwrap().count(), 2);
    assert_eq!(fs::read(input).unwrap(), original);
}
