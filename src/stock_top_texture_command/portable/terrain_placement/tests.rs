use super::*;
use crate::{
    render::Renderer,
    scene::{Mesh, Vertex},
};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

const SOURCE: &str = r#"{"version":1,"camera":{"eye":[14.4,14.2,17.4],"target":[-0.3,2.0,-0.8],"fov_y_deg":49},"light":{"direction":[-0.4,0.95,0.3],"color":[1,0.92,0.79],"intensity":3.35},"objects":[{"id":"authored-field","position":[0.3125,-0.75,0.1875],"geometry":{"kind":"terrain","seed":4799,"min_chunk":[-1,-1],"chunks":[2,2],"chunk_size":12.5,"height":6,"resolution":16,"lod_pixels":2},"material":{"base_color":[0.23,0.33,0.13],"roughness":0.89,"metallic":0.02}},{"id":"move-this-box","position":[2.5,8,2.25],"geometry":{"kind":"box","size":[1.25,1.6875,1.5]},"material":{"base_color":[0.71,0.16,0.09],"roughness":0.52,"metallic":0.2}},{"id":"fixed-reference","position":[4,3.8,1],"geometry":{"kind":"box","size":[0.95,2.3,0.95]},"material":{"base_color":[0.07,0.22,0.59],"roughness":0.38,"metallic":0.15}},{"id":"unaltered-distant-terrain","position":[48,-4,40],"geometry":{"kind":"terrain","seed":982,"min_chunk":[0,0],"chunks":[1,1],"chunk_size":12.5,"height":6,"resolution":8,"lod_pixels":2},"material":{"base_color":[0.23,0.33,0.13],"roughness":0.89,"metallic":0.02}}]}"#;

struct Room(PathBuf);
impl Room {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "rozz-terrain-anchor-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        Self(root)
    }
}
impl Drop for Room {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn argv(source: &Path, out: &Path, x: f32, z: f32, clearance: f32) -> Vec<String> {
    [
        "--scene".into(),
        source.to_str().unwrap().into(),
        "--out".into(),
        out.to_str().unwrap().into(),
        "--terrain".into(),
        "authored-field".into(),
        "--object".into(),
        "move-this-box".into(),
        "--x".into(),
        x.to_string(),
        "--z".into(),
        z.to_string(),
        "--clearance".into(),
        clearance.to_string(),
    ]
    .into()
}

#[derive(Clone, Copy)]
struct Case {
    position_bits: [u32; 3],
    coarse_y_bits: u32,
    clearance: f32,
    triangles: [usize; 2],
    hits: [usize; 2],
}

// Independent Fraction arithmetic on issued R125 exported terrain triangles,
// not measurements from this command's own sampler. Both saved-camera meshes
// give different true interior/near-edge positions.
const CASES: [Case; 5] = [
    Case {
        position_bits: [3225937563, 1078999276, 3233546240],
        coarse_y_bits: 1078966896,
        clearance: 0.,
        triangles: [278, 61],
        hits: [1, 1],
    },
    Case {
        position_bits: [1050673152, 1078227728, 3232792576],
        coarse_y_bits: 1078227728,
        clearance: 0.125,
        triangles: [287, 68],
        hits: [2, 2],
    },
    Case {
        position_bits: [1050673152, 1076142634, 1044381696],
        coarse_y_bits: 1076142634,
        clearance: 0.,
        triangles: [511, 98],
        hits: [6, 8],
    },
    Case {
        position_bits: [3242393600, 1079822434, 3232792576],
        coarse_y_bits: 1079822434,
        clearance: 0.0625,
        triangles: [256, 52],
        hits: [1, 1],
    },
    Case {
        position_bits: [3242393599, 1079560290, 3232792576],
        coarse_y_bits: 1079560289,
        clearance: 0.,
        triangles: [256, 52],
        hits: [1, 1],
    },
];

fn mesh_words(geometry: &Mesh) -> Vec<[u32; 6]> {
    geometry
        .vertices
        .iter()
        .map(|v| {
            let [x, y, z] = v.position.to_array().map(f32::to_bits);
            let [a, b, c] = v.normal.to_array().map(f32::to_bits);
            [x, y, z, a, b, c]
        })
        .collect()
}

fn draw(renderer: &mut Renderer, world: &crate::scene::Generated) -> (Vec<u32>, Vec<u32>) {
    let rgb = renderer
        .render(world, &world.camera, 384, 256)
        .unwrap()
        .to_vec();
    let depth = renderer
        .replay_frame()
        .1
        .iter()
        .map(|f| f.to_bits())
        .collect::<Vec<_>>();
    assert_eq!(rgb.len(), depth.len());
    assert!(depth.iter().any(|d| f32::from_bits(*d) > 0.));
    (rgb, depth)
}

#[test]
fn terrain_placement_exact_full_and_coarse_surface_reopens_with_identical_cpu_and_f32_depth() {
    let room = Room::new();
    for coarse in [false, true] {
        let mode = usize::from(coarse);
        let mut authored = Scene::parse(SOURCE).unwrap();
        if coarse {
            let Geometry::Terrain(terrain) = &mut authored.objects[0].geometry else {
                unreachable!()
            };
            terrain.lod_pixels = 16.;
        }
        let current = authored.generate().unwrap();
        assert_eq!(current.meshes.len(), 7);
        let triangles = current.meshes[..4]
            .iter()
            .map(|m| m.indices.len() / 3)
            .collect::<Vec<_>>();
        assert_eq!(
            triangles,
            if coarse {
                [104, 104, 104, 216]
            } else {
                [512; 4]
            }
        );

        let paths = room.0.join(format!("mode-{mode}"));
        let portable = paths.join("no original source");
        fs::create_dir_all(&portable).unwrap();
        let source = paths.join("input.scene.json");
        let raw = serde_json::to_vec(&authored).unwrap();
        fs::write(&source, &raw).unwrap();
        let mut outputs = Vec::new();
        for (i, case) in CASES.into_iter().enumerate() {
            let mut expected = case.position_bits;
            if coarse {
                expected[1] = case.coarse_y_bits;
            }
            let [x, _, z] = expected.map(f32::from_bits);
            let final_path = paths.join(format!("output-{i}.scene.json"));
            let report: serde_json::Value = serde_json::from_str(
                &run(&argv(&source, &final_path, x, z, case.clearance)).unwrap(),
            )
            .unwrap();
            assert_eq!(report["surface"]["mesh"], 0);
            assert_eq!(report["surface"]["triangle"], case.triangles[mode]);
            assert_eq!(report["surface"]["matches"], case.hits[mode]);
            assert_eq!(report["requested_clearance"], case.clearance);
            let base = report["actual_base_y"].as_f64().unwrap() as f32;
            assert_eq!(fs::read(&source).unwrap(), raw);
            let moved = portable.join(format!("only-{i}.scene.json"));
            fs::rename(final_path, &moved).unwrap();
            outputs.push((expected, base, moved));
        }
        // Exactly the first f32 point beyond the original generated left edge.
        let outside = paths.join("must-not-exist.scene.json");
        let err = run(&argv(
            &source,
            &outside,
            f32::from_bits(3242393601),
            -5.515625,
            0.,
        ))
        .unwrap_err();
        assert_eq!(err.code, "terrain_placement_outside");
        assert!(!outside.exists());
        fs::remove_file(&source).unwrap();

        let mut renderer = Renderer::new();
        renderer.enable_replay_phases();
        let prior = draw(&mut renderer, &current);
        for (expected, base, relocated) in outputs {
            let scene = Scene::parse(&fs::read_to_string(relocated).unwrap()).unwrap();
            assert_eq!(
                scene.objects[1].position.to_array().map(f32::to_bits),
                expected
            );
            let mut manual = authored.clone();
            manual.objects[1].position = Vec3::from_array(expected.map(f32::from_bits));
            assert_eq!(
                serde_json::to_vec(&scene).unwrap(),
                serde_json::to_vec(&manual).unwrap()
            );
            let actual = scene.generate().unwrap();
            for (slot, (a, b)) in current.meshes.iter().zip(&actual.meshes).enumerate() {
                if slot != 4 {
                    assert_eq!(mesh_words(a), mesh_words(b));
                } else {
                    assert_eq!(
                        mesh_words(a)
                            .iter()
                            .map(|v| [v[3], v[4], v[5]])
                            .collect::<Vec<_>>(),
                        mesh_words(b)
                            .iter()
                            .map(|v| [v[3], v[4], v[5]])
                            .collect::<Vec<_>>(),
                    );
                }
                assert_eq!(a.material, b.material);
                assert_eq!(a.indices, b.indices);
            }
            let lowest = actual.meshes[4]
                .vertices
                .iter()
                .map(|p| p.position.y)
                .reduce(f32::min)
                .unwrap();
            assert_eq!(lowest.to_bits(), base.to_bits());
            let frame = draw(&mut renderer, &actual);
            assert_eq!(draw(&mut renderer, &manual.generate().unwrap()), frame);
            assert_ne!(frame.0, prior.0);
            assert_ne!(frame.1, prior.1);
        }
    }
}

fn triangle(points: [[f32; 3]; 3]) -> Mesh {
    Mesh {
        double_sided: false,
        vertex_rgb: None,
        paint: None,
        normal_paint: None,
        metallic_roughness: None,
        uv: vec![],
        vertices: points
            .map(|p| Vertex {
                position: Vec3::from_array(p),
                normal: Vec3::Y,
            })
            .into(),
        indices: vec![0, 1, 2],
        material: crate::scene::Material {
            base_color: Vec3::splat(0.5),
            roughness: 0.7,
            metallic: 0.,
        },
    }
}

#[test]
fn terrain_placement_exact_sign_rejects_a_subnormal_past_the_diagonal() {
    let world = [triangle([[1., 3., 1.], [-1., 3., -1.], [-1., 3., 1.]])];
    let one = f32::from_bits(1);
    // This point remains within the XZ bounding box, but an ordinary
    // (point minus vertex) f64 formula rounds off the one subnormal.
    assert_eq!(1. - f64::from(one), 1.);
    assert_eq!(
        contact::find(&world, one, 0.).err().unwrap().code,
        "terrain_placement_outside"
    );
    let along = contact::find(&world, 0., 0.).unwrap();
    assert_eq!(along.weights, [0.5, 0.5, 0.]);
    let inside = contact::find(&world, -one, 0.).unwrap();
    assert!(inside.weights[2] > 0.);
    assert_eq!(inside.y, 3.);
}

#[test]
fn terrain_placement_requires_a_genuine_shared_seam_not_an_overlap_or_bad_winding() {
    let mut world = [
        triangle([[0., 2., -1.], [-1., 4., 0.], [0., 3., 1.]]),
        triangle([[0., 2., -1.], [0., 3., 1.], [1., 0.5, 0.]]),
    ];
    let joined = contact::find(&world, 0., 0.375).unwrap();
    assert_eq!(joined.matches, 2);
    assert_eq!(joined.y, 2.6875);
    world[1].vertices[0].position.y += 1.;
    assert_eq!(
        contact::find(&world, 0., 0.375).err().unwrap().code,
        "terrain_placement_ambiguous"
    );
    world[0].indices.swap(1, 2);
    assert_eq!(
        contact::find(&world[..1], -0.5, 0.).err().unwrap().code,
        "terrain_placement_ambiguous"
    );

    let overlap = [
        triangle([[0., 2., -1.], [-1., 4., 0.], [0., 3., 1.]]),
        triangle([[0., 2., -1.], [-1., 4., 0.], [0., 3., 1.]]),
    ];
    assert_eq!(
        contact::find(&overlap, -0.5, 0.).err().unwrap().code,
        "terrain_placement_ambiguous"
    );
}

#[test]
fn terrain_placement_late_source_replacement_and_competing_final_publish_nothing_new() {
    for replace_input in [true, false] {
        let room = Room::new();
        let source = room.0.join("original.scene.json");
        let rival = room.0.join("new inode.scene.json");
        let out = room.0.join("destination.scene.json");
        fs::write(&source, SOURCE).unwrap();
        let args = argv(&source, &out, -3.12345, -5.875, 0.);
        let error = run_with(&args, || {
            // No named prepared output is visible at this already-staged
            // boundary. Replacement source has the same exact input bytes.
            assert!(!out.exists());
            if replace_input {
                fs::write(&rival, SOURCE).unwrap();
                fs::rename(&rival, &source).unwrap();
            } else {
                fs::write(&out, b"competing final").unwrap();
            }
            Ok(())
        })
        .unwrap_err();
        assert_eq!(fs::read_to_string(&source).unwrap(), SOURCE);
        if replace_input {
            assert_eq!(
                (error.code, error.path.as_str()),
                ("input_changed", "--scene")
            );
            assert!(!out.exists());
        } else {
            assert_eq!(
                (error.code, error.path.as_str()),
                ("output_conflict", "--out")
            );
            assert_eq!(fs::read(&out).unwrap(), b"competing final");
        }
        assert_eq!(
            fs::read_dir(&room.0).unwrap().count(),
            if replace_input { 1 } else { 2 }
        );
    }
}
