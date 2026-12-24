use super::*;
use crate::scene::{Camera, Light, Material, Scene, Vertex};
use glam::Vec3;

fn mesh(positions: &[[f32; 3]], indices: &[u32]) -> Mesh {
    Mesh {
        double_sided: false,
        vertex_rgb: None,
        normal_paint: None,
        metallic_roughness: None,
        paint: None,
        uv: Vec::new(),
        vertices: positions
            .iter()
            .map(|p| Vertex {
                position: Vec3::from(*p),
                normal: Vec3::Z,
            })
            .collect(),
        indices: indices.to_vec(),
        material: Material {
            base_color: Vec3::ONE,
            roughness: 0.5,
            metallic: 0.,
        },
    }
}

fn world(mesh: Mesh) -> Generated {
    Generated {
        camera: Camera {
            eye: Vec3::Z * 4.,
            target: Vec3::ZERO,
            fov_y_deg: 40.,
        },
        light: Light {
            direction: Vec3::ONE.normalize(),
            color: Vec3::ONE,
            intensity: 2.,
        },
        meshes: vec![mesh],
    }
}

const TETRA: [[f32; 3]; 4] = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
const TETRA_FACES: [u32; 12] = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3];

#[test]
fn split_hard_normal_seams_close_without_merging_nearby_geometry() {
    let mut scene = Scene::demo();
    scene.objects.truncate(1);
    scene.objects[0].geometry = crate::scene::Geometry::Box { size: Vec3::ONE };
    let generated = scene.generate().unwrap();
    let r = report(&generated).unwrap();
    let cube = &r["meshes"][0];
    assert_eq!(r["status"], "clean");
    assert_eq!(cube["vertices"], 24);
    assert_eq!(cube["exact_unique_positions"], 8);
    assert_eq!(cube["indexed_topology"]["boundary_edges"], 24);
    assert_eq!(cube["indexed_topology"]["face_components"], 6);
    assert_eq!(cube["welded_topology"]["boundary_edges"], 0);
    assert_eq!(cube["welded_topology"]["face_components"], 1);
    assert_eq!(cube["welded_topology"]["closed_consistently_wound"], true);
}

#[test]
fn intentional_open_surface_is_not_an_error() {
    let w = world(mesh(&TETRA[..3], &[0, 1, 2]));
    let r = report(&w).unwrap();
    assert_eq!(r["status"], "clean");
    let r = &r["meshes"][0];
    assert_eq!(r["welded_topology"]["boundary_edges"], 3);
    assert_eq!(r["welded_topology"]["closed_consistently_wound"], false);
    assert!(r["triangle_shape"]["min"].as_f64().unwrap() > 0.85);
}

#[test]
fn malformed_faces_and_invalid_attributes_are_reported_not_indexed() {
    let mut m = mesh(&TETRA, &[0, 1, 999, 0, 1, 1, 0, 1, 2, 3]);
    m.vertices[1].normal = Vec3::ZERO;
    m.vertices[3].position.x = f32::NAN;
    m.material.metallic = 3.;
    let r = report(&world(m)).unwrap();
    assert_eq!(r["status"], "invalid");
    let r = &r["meshes"][0];
    assert_eq!(r["faces"]["outside_vertex_array"], 1);
    assert_eq!(r["faces"]["degenerate"], 1);
    assert_eq!(r["faces"]["valid"], 1);
    assert_eq!(r["faces"]["trailing_indices"], 1);
    assert_eq!(r["non_finite_positions"], 1);
    assert_eq!(r["bad_normals"], 1);
    assert_eq!(r["zero_normals"], 1);
    assert_eq!(r["invalid_material_fields"][0], "metallic");
    assert_eq!(r["material_valid"], false);
}

#[test]
fn coincident_faces_and_winding_conflicts_are_separate_metrics() {
    let r = report(&world(mesh(&TETRA[..3], &[0, 1, 2, 0, 1, 2, 0, 2, 1]))).unwrap();
    assert_eq!(r["status"], "review");
    let t = &r["meshes"][0]["welded_topology"];
    assert_eq!(t["duplicate_faces"], 2);
    assert_eq!(t["nonmanifold_edges"], 3);
    let r = report(&world(mesh(&TETRA, &[0, 1, 2, 0, 1, 3]))).unwrap();
    assert_eq!(
        r["meshes"][0]["welded_topology"]["inconsistent_winding_edges"],
        1
    );
}

#[test]
fn closed_edge_sets_that_touch_only_at_a_vertex_are_not_manifold() {
    let mut p = TETRA.to_vec();
    p.extend([[0., 0., 0.], [-1., 0., 0.], [0., -1., 0.], [0., 0., -1.]]);
    let mut f = TETRA_FACES.to_vec();
    f.extend(
        TETRA_FACES
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|t| [t[0] + 4, t[2] + 4, t[1] + 4]),
    );
    let r = report(&world(mesh(&p, &f))).unwrap();
    let t = &r["meshes"][0]["welded_topology"];
    assert_eq!(t["boundary_edges"], 0);
    assert_eq!(t["face_components"], 2);
    assert_eq!(t["split_vertex_fans"], 1);
    assert_eq!(t["closed_consistently_wound"], false);
}

#[test]
fn signed_zero_seams_weld_but_distinct_representable_positions_do_not() {
    let mut p = TETRA.to_vec();
    p.extend([[-0., -0., -0.], [f32::EPSILON, 0., 0.]]);
    let r = report(&world(mesh(&p, &TETRA_FACES))).unwrap();
    assert_eq!(r["meshes"][0]["exact_unique_positions"], 5);
    assert_eq!(r["meshes"][0]["unreferenced_vertices"], 2);
}

#[test]
fn detects_slivers_and_preserves_equilateral_quality_reference() {
    let r = report(&world(mesh(
        &[[0., 0., 0.], [1., 0., 0.], [0.5, 0.8660254, 0.]],
        &[0, 1, 2],
    )))
    .unwrap();
    assert!((r["meshes"][0]["triangle_shape"]["min"].as_f64().unwrap() - 1.).abs() < 1e-12);
    let r = report(&world(mesh(
        &[[0., 0., 0.], [1., 0., 0.], [0.5, 0.0001, 0.]],
        &[0, 1, 2],
    )))
    .unwrap();
    assert_eq!(r["status"], "review");
    assert_eq!(r["meshes"][0]["faces"]["slivers"], 1);
    assert_eq!(r["meshes"][0]["faces"]["degenerate"], 0);
}

#[test]
fn rating_counts_failed_triangles_once_and_weights_meshes_by_triangle_count() {
    let mut scene = world(mesh(&TETRA[..3], &[0, 1, 2]));
    // One out-of-range face, plus two opposite, coincident faces. The
    // reversed one also trips the normal check; it must not count twice.
    scene
        .meshes
        .push(mesh(&TETRA[..3], &[0, 1, 3, 0, 1, 2, 0, 2, 1]));
    let r = report(&scene).unwrap();
    assert_eq!(r["rating"]["passed_triangles"], 1);
    assert_eq!(r["rating"]["failed_triangles"], 3);
    assert_eq!(r["rating"]["percent"], 25.0);
    assert_eq!(r["meshes"][0]["rating"]["percent"], 100.0);
    assert_eq!(r["meshes"][1]["rating"]["percent"], 0.0);
}

#[test]
fn rating_marks_only_faces_incident_to_a_split_fan() {
    let mut p = TETRA[..3].to_vec();
    p.extend([[-1., 0., 0.], [0., -1., 0.], [0., 0., 0.]]);
    p.extend([[2., 0., 0.], [3., 0., 0.], [2., 1., 0.]]);
    // A split fan at the origin becomes visible only after welding.
    let r = report(&world(mesh(&p, &[0, 1, 2, 5, 3, 4, 6, 7, 8]))).unwrap();
    assert_eq!(r["rating"]["passed_triangles"], 1);
    assert_eq!(r["rating"]["failed_triangles"], 2);
    assert_eq!(r["meshes"][0]["welded_topology"]["split_vertex_fans"], 1);
}

#[test]
fn rating_distinguishes_bad_normals_slivers_invalid_material_and_empty_meshes() {
    let mut m = mesh(&TETRA[..3], &[0, 1, 2]);
    m.vertices[0].normal = Vec3::ZERO;
    let mut scene = world(m);
    let mut invalid_material = mesh(&TETRA[..3], &[0, 1, 2]);
    invalid_material.material.roughness = -0.1;
    scene.meshes.push(invalid_material);
    scene.meshes.push(mesh(
        &[[0., 0., 0.], [1., 0., 0.], [0.5, 0.0001, 0.]],
        &[0, 1, 2],
    ));
    let rating = &report(&scene).unwrap()["rating"];
    assert_eq!(rating["passed_triangles"], 0);
    assert_eq!(rating["failed_triangles"], 3);
    assert_eq!(rating["percent"], 0.0);
    let empty = report(&world(mesh(&[], &[]))).unwrap();
    assert_eq!(empty["rating"]["passed_triangles"], 0);
    assert_eq!(empty["rating"]["failed_triangles"], 0);
    assert!(empty["rating"]["percent"].is_null());
}
