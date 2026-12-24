//! Independent exact-key calculation and actual CPU raster/depth after native reopen.
use crate::{render::Renderer, scene::Scene, stock_top_texture_command::run_skeletal_snapshot};
use glam::Vec3;
use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

const REST: [[f32; 3]; 8] = [
    [-0.875, -0.3125, 0.1875],
    [-0.1875, -0.375, 0.1875],
    [-0.0625, 0.125, 0.1875],
    [-0.75, 0.25, 0.1875],
    [0.625, 0.0625, 0.375],
    [1.3125, 0.1875, 0.375],
    [1.1875, 0.6875, 0.375],
    [0.5625, 0.5625, 0.375],
];
const INDICES: [u16; 12] = [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
const N: [f32; 3] = [0.0, 0.0, 1.0];
const N_SLANTED: [f32; 3] = [
    f32::from_bits(0x3e5f7483),
    f32::from_bits(0x3edf7483),
    f32::from_bits(0x3f5f7483),
];
const ROOT_FRACTIONS: [f32; 8] = [1., 0.875, 0.625, 0.375, 0.25, 0.125, 0.0625, 0.];
const T0: [f32; 3] = [0.25, 0.125, -0.0625];
const T1: [f32; 3] = [0.5, 0.3125, -0.125];
const CHILD: [f32; 3] = [0.625, 0.25, 0.125];

#[derive(Default)]
struct Glb {
    bytes: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
}
impl Glb {
    fn add(&mut self, data: Vec<u8>, count: usize, shape: &str, component: u32) -> usize {
        self.bytes.resize(self.bytes.len().next_multiple_of(4), 0);
        let at = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": self.views.len(), "componentType": component, "count": count, "type": shape,
        }));
        self.views
            .push(json!({"buffer":0, "byteOffset":self.bytes.len(), "byteLength":data.len()}));
        self.bytes.extend_from_slice(&data);
        at
    }

    fn floats<const N: usize>(&mut self, rows: &[[f32; N]], shape: &str) -> usize {
        self.add(
            rows.iter()
                .flatten()
                .flat_map(|x| x.to_le_bytes())
                .collect(),
            rows.len(),
            shape,
            5126,
        )
    }

    fn finish(mut self, mut doc: Value) -> Vec<u8> {
        self.bytes.resize(self.bytes.len().next_multiple_of(4), 0);
        doc["buffers"] = json!([{"byteLength": self.bytes.len()}]);
        doc["bufferViews"] = json!(self.views);
        doc["accessors"] = json!(self.accessors);
        let mut meta = serde_json::to_vec(&doc).unwrap();
        meta.resize(meta.len().next_multiple_of(4), b' ');
        let mut out = b"glTF".to_vec();
        out.extend(2_u32.to_le_bytes());
        out.extend((28 + meta.len() as u32 + self.bytes.len() as u32).to_le_bytes());
        out.extend((meta.len() as u32).to_le_bytes());
        out.extend(b"JSON");
        out.extend(meta);
        out.extend((self.bytes.len() as u32).to_le_bytes());
        out.extend(b"BIN\0");
        out.extend(self.bytes);
        out
    }
}

fn material() -> Value {
    json!({"baseColorFactor":[0.1875,0.625,0.375,1.0], "roughnessFactor":0.5625, "metallicFactor":0.125})
}

pub(crate) fn fixture() -> Vec<u8> {
    panel_fixture(false)
}

pub(crate) fn weighted_fixture() -> Vec<u8> {
    panel_fixture(true)
}

fn panel_fixture(weighted: bool) -> Vec<u8> {
    let mut g = Glb::default();
    let p = g.floats(&REST, "VEC3");
    g.accessors[p]["min"] = json!([-0.875, -0.375, 0.1875]);
    g.accessors[p]["max"] = json!([1.3125, 0.6875, 0.375]);
    let n = g.floats(&[if weighted { N_SLANTED } else { N }; 8], "VEC3");
    let i = g.add(
        INDICES.into_iter().flat_map(u16::to_le_bytes).collect(),
        12,
        "SCALAR",
        5123,
    );
    let joints: Vec<u8> = (0..8)
        .flat_map(|vertex| {
            let root = if weighted {
                ROOT_FRACTIONS[vertex] > 0.
            } else {
                vertex < 4
            };
            [0, u8::from(root), 0, 0]
        })
        .collect();
    let j = g.add(joints, 8, "VEC4", 5121);
    let weight_rows = if weighted {
        ROOT_FRACTIONS.map(|w| [0., w, 0., 1. - w])
    } else {
        [[0., 1., 0., 0.]; 8]
    };
    let w = g.floats(&weight_rows, "VEC4");
    let ib = |p: [f32; 3]| {
        [
            1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., -p[0], -p[1], -p[2], 1.,
        ]
    };
    // Joint order [child, root], so the active WEIGHTS_0 lane is deliberately
    // slot 1 and the inverse bind rows are opposite the tree order.
    let m = g.floats(&[ib([0.875, 0.375, 0.0625]), ib(T0)], "MAT4");
    let k = g.floats(&[[0.0], [0.5]], "SCALAR");
    g.accessors[k]["min"] = json!([0.0]);
    g.accessors[k]["max"] = json!([0.5]);
    let t = g.floats(&[T0, T1], "VEC3");
    let r = g.floats(&[[0., 0., 0., 1.], [0.5, 0.5, 0.5, 0.5]], "VEC4");
    g.finish(json!({
        "asset":{"version":"2.0","generator":"independently authored two-panel control"},
        "scene":0, "scenes":[{"nodes":[0,1]}],
        "nodes":[{"mesh":0,"skin":0,"name":"two_rigid_panels"},
                 {"translation":T0,"children":[2],"name":"root_pivot"},
                 {"translation":CHILD,"name":"hinge_pivot"}],
        "skins":[{"skeleton":1,"joints":[2,1],"inverseBindMatrices":m}],
        "animations":[{"name":"TwoPanelQuarter",
            "samplers":[{"input":k,"output":t,"interpolation":"LINEAR"},{"input":k,"output":r,"interpolation":"LINEAR"}],
            "channels":[{"sampler":0,"target":{"node":1,"path":"translation"}},
                        {"sampler":1,"target":{"node":2,"path":"rotation"}}]}],
        "meshes":[{"primitives":[{"indices":i,"material":0,"mode":4,
            "attributes":{"POSITION":p,"NORMAL":n,"JOINTS_0":j,"WEIGHTS_0":w}}]}],
        "materials":[{"alphaMode":"OPAQUE","pbrMetallicRoughness":material()}],
    }))
}

struct Cleanup(PathBuf);
impl Drop for Cleanup {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn actual_external_skeletal_snapshot_native_reopen_has_exact_mathematical_cpu_depth_and_rgb() {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let room = Cleanup(std::env::temp_dir().join(format!(
        "rozz-external-snapshot-depth-{}-{nonce}",
        std::process::id()
    )));
    fs::create_dir(&room.0).unwrap();
    let source = room.0.join("authored external.glb");
    let out = room.0.join("pose.scene.json");
    let raw = fixture();
    fs::write(&source, &raw).unwrap();
    let args = [
        "--asset",
        source.to_str().unwrap(),
        "--key",
        "1",
        "--out",
        out.to_str().unwrap(),
    ]
    .map(str::to_owned);
    let receipt: Value = serde_json::from_str(&run_skeletal_snapshot(&args).unwrap()).unwrap();
    assert_eq!(receipt["scope"], "static_skeletal_key");
    assert_eq!(receipt["time_seconds"], 0.5);
    assert_eq!(receipt["key"], 1);
    assert_eq!(receipt["joints"], 2);
    assert_eq!(fs::read(&source).unwrap(), raw);

    let portable = room.0.join("portable");
    fs::create_dir(&portable).unwrap();
    let moved = portable.join("only.scene.json");
    fs::rename(out, &moved).unwrap();
    fs::remove_file(source).unwrap();
    let actual = Scene::parse(&fs::read_to_string(moved).unwrap()).unwrap();
    assert_eq!(actual.objects.len(), 1);
    let geometry = |transformed: bool| {
        let mut p = REST;
        let mut n = [N; 8];
        if transformed {
            for (i, [x, y, z]) in REST.into_iter().enumerate() {
                p[i] = if i < 4 {
                    [x + 0.25, y + 0.1875, z - 0.0625]
                } else {
                    // Inverse bind subtracts (0.875, 0.375, 0.0625);
                    // q=[1/2,1/2,1/2,1/2] maps (x,y,z) to (z,x,y);
                    // keyed joint translation adds (1.125,0.5625,0).
                    n[i] = [1.0, 0.0, 0.0];
                    [z + 1.0625, x - 0.3125, y - 0.375]
                };
            }
        }
        let doc = json!({
            "version":1,"camera":actual.camera,"light":actual.light,
            "objects":[{"id":"independent_panel","position":[0.,0.,0.],
                "geometry":{"kind":"mesh","positions":p,"normals":n,"indices":INDICES},
                "material":{"base_color":[0.1875,0.625,0.375],"roughness":0.5625,"metallic":0.125}}],
        });
        Scene::parse(&doc.to_string()).unwrap().generate().unwrap()
    };
    let expected = geometry(true);
    let rest = geometry(false);
    let world = actual.generate().unwrap();
    let words = |v: &crate::scene::Vertex| {
        let exact = |u: [f32; 3]| u.map(|x| if x == 0.0 { 0 } else { x.to_bits() });
        (exact(v.position.to_array()), exact(v.normal.to_array()))
    };
    assert!(expected.meshes[0]
        .vertices
        .iter()
        .map(words)
        .eq(world.meshes[0].vertices.iter().map(words)));
    assert_eq!(expected.meshes[0].indices, world.meshes[0].indices);

    assert_exact_raster_and_depth(&world, &expected, &rest);
    assert_eq!(fs::read_dir(portable).unwrap().count(), 1);
}

fn assert_exact_raster_and_depth(
    actual: &crate::scene::Generated,
    expected: &crate::scene::Generated,
    rest: &crate::scene::Generated,
) {
    let mut renderer = Renderer::new();
    renderer.enable_replay_phases();
    let mut image = |world: &crate::scene::Generated, eye: Vec3| {
        let cam = crate::scene::Camera {
            eye,
            target: Vec3::new(0.375, 0.375, 0.125),
            fov_y_deg: 40.0,
        };
        let rgb = renderer.render(world, &cam, 177, 141).unwrap().to_vec();
        let depth = renderer
            .replay_frame()
            .1
            .iter()
            .map(|d| d.to_bits())
            .collect::<Vec<_>>();
        assert_eq!(rgb.len(), depth.len());
        assert!(depth
            .iter()
            .any(|&v| f32::from_bits(v).is_finite() && f32::from_bits(v) > 0.0));
        (rgb, depth)
    };
    for eye in [Vec3::new(2.75, 2.4, 4.0), Vec3::new(-2.2, 1.9, 3.8)] {
        let observed = image(actual, eye);
        assert_eq!(observed, image(expected, eye));
        let unchanged = image(rest, eye);
        assert_ne!(observed.0, unchanged.0, "key actually changes RGB");
        assert_ne!(observed.1, unchanged.1, "key actually changes f32 depth");
    }
}

#[test]
fn actual_weighted_snapshot_relocated_has_exact_scalar_lbs_rgb_and_raw_depth() {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let room = Cleanup(std::env::temp_dir().join(format!(
        "rozz-weighted-snapshot-depth-{}-{nonce}",
        std::process::id()
    )));
    fs::create_dir(&room.0).unwrap();
    let source = room.0.join("authored weighted GLB.glb");
    let out = room.0.join("weighted pose.scene.json");
    let raw = weighted_fixture();
    fs::write(&source, &raw).unwrap();
    let args = [
        "--asset",
        source.to_str().unwrap(),
        "--blend-two-weights",
        "--key",
        "1",
        "--out",
        out.to_str().unwrap(),
    ]
    .map(str::to_owned);
    let receipt: Value = serde_json::from_str(&run_skeletal_snapshot(&args).unwrap()).unwrap();
    assert_eq!(receipt["scope"], "static_skeletal_key_blend_two_weights");
    assert_eq!(receipt["blended_vertices"], 6);
    assert_eq!(receipt["rig_saved"], false);
    assert_eq!(receipt["animation_saved"], false);
    assert_eq!(fs::read(&source).unwrap(), raw);

    let portable = room.0.join("only native");
    fs::create_dir(&portable).unwrap();
    let moved = portable.join("packed weighted pose.scene.json");
    fs::rename(out, &moved).unwrap();
    fs::remove_file(source).unwrap();
    let actual = Scene::parse(&fs::read_to_string(moved).unwrap()).unwrap();
    let scene_for = |p: [[f32; 3]; 8], n: [[f32; 3]; 8]| {
        let doc = json!({
            "version":1,"camera":actual.camera,"light":actual.light,
            "objects":[{"id":"scalar_control","position":[0.,0.,0.],
                "geometry":{"kind":"mesh","positions":p,"normals":n,"indices":INDICES},
                "material":{"base_color":[0.1875,0.625,0.375],"roughness":0.5625,"metallic":0.125}}],
        });
        Scene::parse(&doc.to_string()).unwrap().generate().unwrap()
    };
    let mut p = REST;
    let mut n = [N_SLANTED; 8];
    let [nx, ny, nz] = N_SLANTED.map(f64::from);
    for (i, [x, y, z]) in REST.into_iter().enumerate() {
        let w = f64::from(ROOT_FRACTIONS[i]);
        let lerp = |root, child| root * w + child * (1. - w);
        // Algebra of the authored inverse binds and the cyclic child
        // rotation, derived without the importer or a skinning library.
        p[i] = [
            lerp(f64::from(x) + 0.25, f64::from(z) + 1.0625) as f32,
            lerp(f64::from(y) + 0.1875, f64::from(x) - 0.3125) as f32,
            lerp(f64::from(z) - 0.0625, f64::from(y) - 0.375) as f32,
        ];
        let direction = [lerp(nx, nz), lerp(ny, nx), lerp(nz, ny)];
        let magnitude = direction.iter().map(|d| d * d).sum::<f64>().sqrt();
        n[i] = direction.map(|d| (d / magnitude) as f32);
    }
    assert!((n[2][1] - N_SLANTED[1]).abs() > 0.03);
    let expected = scene_for(p, n);
    let rest = scene_for(REST, [N_SLANTED; 8]);
    let generated = actual.generate().unwrap();
    let words = |v: &crate::scene::Vertex| {
        let exact = |u: [f32; 3]| u.map(|x| if x == 0.0 { 0 } else { x.to_bits() });
        (exact(v.position.to_array()), exact(v.normal.to_array()))
    };
    assert!(expected.meshes[0]
        .vertices
        .iter()
        .map(words)
        .eq(generated.meshes[0].vertices.iter().map(words)));
    assert_eq!(expected.meshes[0].indices, generated.meshes[0].indices);
    assert_exact_raster_and_depth(&generated, &expected, &rest);
    assert_eq!(fs::read_dir(portable).unwrap().count(), 1);
}
