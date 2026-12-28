//! Deterministic geometry diagnostics; not an aesthetic score or a CAD audit.
//! Indexed and exact-position-welded topology are deliberately separate:
//! authored normal seams may duplicate vertices, and open surfaces are lawful.

#[path = "quality_png.rs"]
mod png_comparison;
pub use png_comparison::compare_png;

use crate::scene::{Generated, Mesh, SceneError, MAX_MESHES, MAX_TRIANGLES, MAX_VERTICES};
use glam::Vec3;
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::HashMap;

type Checked<T> = Result<T, SceneError>;

const VERTEX_BITS: u32 = 18;
const FACE_BITS: u32 = 19;
const EDGE_TAIL_BITS: u32 = FACE_BITS + 3;
const FACE_MASK: u64 = (1 << FACE_BITS) - 1;
const SLIVER_THRESHOLD: f64 = 0.01;
const _: () = assert!(MAX_VERTICES <= 1 << VERTEX_BITS && MAX_TRIANGLES <= 1 << FACE_BITS);

fn issue(code: &'static str, path: &str, message: &str) -> SceneError {
    SceneError {
        code,
        path: path.to_owned(),
        message: message.to_owned(),
    }
}

fn scratch<T>(len: usize) -> Checked<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| {
        issue(
            "quality_allocation",
            "geometry",
            "could not reserve bounded topology scratch",
        )
    })?;
    Ok(v)
}

#[derive(Clone, Copy)]
struct Bounds {
    min: Vec3,
    max: Vec3,
}

impl Default for Bounds {
    fn default() -> Self {
        Self {
            min: Vec3::splat(f32::INFINITY),
            max: Vec3::splat(f32::NEG_INFINITY),
        }
    }
}

impl Bounds {
    fn push(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }
    fn value(self) -> Value {
        if self.min.is_finite() && self.max.is_finite() {
            json!({"min":self.min.to_array(),"max":self.max.to_array()})
        } else {
            Value::Null
        }
    }
}

#[derive(Clone, Copy, Default, Serialize)]
struct Topology {
    unique_edges: usize,
    boundary_edges: usize,
    nonmanifold_edges: usize,
    inconsistent_winding_edges: usize,
    face_components: usize,
    split_vertex_fans: usize,
    duplicate_faces: usize,
    closed_consistently_wound: bool,
}

impl Topology {
    fn review(&self) -> bool {
        self.nonmanifold_edges != 0
            || self.inconsistent_winding_edges != 0
            || self.split_vertex_fans != 0
            || self.duplicate_faces != 0
    }
}

#[derive(Default, Serialize)]
struct FaceStats {
    valid: usize,
    trailing_indices: usize,
    outside_vertex_array: usize,
    non_finite: usize,
    degenerate: usize,
    slivers: usize,
    fully_reversed_normals: usize,
    first_invalid_face: Option<usize>,
}

impl FaceStats {
    fn invalid(&self) -> bool {
        self.valid == 0
            || self.trailing_indices != 0
            || self.outside_vertex_array != 0
            || self.non_finite != 0
            || self.degenerate != 0
    }
}

#[derive(Serialize)]
struct Rating {
    passed_triangles: usize,
    failed_triangles: usize,
    percent: Option<f64>,
}

impl Rating {
    fn new(passed: usize, total: usize) -> Self {
        Self {
            passed_triangles: passed,
            failed_triangles: total - passed,
            percent: (total != 0).then_some(100. * passed as f64 / total as f64),
        }
    }
}

#[derive(Serialize)]
struct MeshReport {
    index: usize,
    vertices: usize,
    triangles: usize,
    exact_unique_positions: usize,
    unreferenced_vertices: usize,
    non_finite_positions: usize,
    bad_normals: usize,
    non_finite_normals: usize,
    zero_normals: usize,
    non_unit_normals: usize,
    material_valid: bool,
    invalid_material_fields: Vec<&'static str>,
    bounds: Value,
    faces: FaceStats,
    triangle_shape: Value,
    indexed_topology: Topology,
    welded_topology: Topology,
    rating: Rating,
    status: &'static str,
}

/// Analyze only engine-budget-sized data. A returned report never repairs,
/// merges or writes the source scene. Face and mesh indices are zero-based.
pub fn report(scene: &Generated) -> Checked<Value> {
    if scene.meshes.len() > MAX_MESHES {
        return Err(issue(
            "quality_budget",
            "meshes",
            "mesh count exceeds engine limit",
        ));
    }
    let mut vertices = 0usize;
    let mut triangles = 0usize;
    for mesh in &scene.meshes {
        vertices = vertices.saturating_add(mesh.vertices.len());
        triangles = triangles.saturating_add(mesh.indices.len() / 3);
        if vertices > MAX_VERTICES || triangles > MAX_TRIANGLES {
            return Err(issue(
                "quality_budget",
                "geometry",
                "geometry exceeds engine vertex or triangle limits",
            ));
        }
    }

    let mut meshes = scratch(scene.meshes.len())?;
    let mut bounds = Bounds::default();
    let mut summary = Summary::default();
    for (i, mesh) in scene.meshes.iter().enumerate() {
        let (metrics, mesh_bounds) = measure(mesh, i)?;
        if mesh_bounds.min.is_finite() && mesh_bounds.max.is_finite() {
            bounds.push(mesh_bounds.min);
            bounds.push(mesh_bounds.max);
        }
        summary.record(&metrics);
        meshes.push(metrics);
    }
    let status = if meshes.is_empty() || summary.invalid_meshes != 0 {
        "invalid"
    } else if summary.review_meshes != 0 {
        "review"
    } else {
        "clean"
    };
    let passed = meshes.iter().map(|m| m.rating.passed_triangles).sum();
    Ok(json!({
        "version":1,
        "status":status,
        "rating":Rating::new(passed,triangles),
        "mesh_count":scene.meshes.len(),
        "vertices":vertices,
        "triangles":triangles,
        "bounds":bounds.value(),
        "generated_buffer_bytes":scene.memory_bytes(),
        "limits":{"meshes":MAX_MESHES,"vertices":MAX_VERTICES,"triangles":MAX_TRIANGLES},
        "summary":summary,
        "method":{
            "rating":"Percentage of triangles passing geometry, referenced normal and PBR checks, with no sliver, fully reversed normals, duplicate, welded winding conflict, nonmanifold edge or split fan. Each triangle counts once. Open boundaries are allowed. Null for no triangles. Check status separately for trailing indices, empty meshes and unused vertex defects. Not an aesthetic score.",
            "weld":"Exact finite f32 position, signed zero normalized, within each mesh; no tolerance and no cross-material merge.",
            "components":"Faces linked by shared edges, not by point contacts.",
            "topology":"Computed on valid faces. Closed means no boundary or nonmanifold edges, no split vertex fans, no winding disagreements or duplicate faces. Does not test self-intersections or outward orientation.",
            "triangle_shape":"4*sqrt(3)*area / sum of squared edge lengths; 0 is flat, 1 is equilateral.",
            "sliver_threshold":SLIVER_THRESHOLD,
            "status":"Invalid: unusable indices, faces, positions, normals, empty mesh or invalid PBR factors. Review: slivers, reversed normals, duplicates, split fans, nonmanifold edges or winding conflicts. Open surfaces and multiple components alone are not defects. Exact touching shells can produce split fans. No visual rating."
        },
        "meshes":meshes
    }))
}

#[derive(Default, Serialize)]
struct Summary {
    invalid_meshes: usize,
    review_meshes: usize,
    closed_welded_meshes: usize,
    valid_faces: usize,
    degenerate_faces: usize,
    sliver_faces: usize,
    duplicate_welded_faces: usize,
    indexed_boundary_edges: usize,
    welded_boundary_edges: usize,
    welded_nonmanifold_edges: usize,
    welded_inconsistent_winding_edges: usize,
    welded_split_vertex_fans: usize,
    welded_face_components: usize,
}
impl Summary {
    fn record(&mut self, data: &MeshReport) {
        self.invalid_meshes += usize::from(data.status == "invalid");
        self.review_meshes += usize::from(data.status == "review");
        self.closed_welded_meshes += usize::from(data.welded_topology.closed_consistently_wound);
        self.valid_faces += data.faces.valid;
        self.degenerate_faces += data.faces.degenerate;
        self.sliver_faces += data.faces.slivers;
        self.duplicate_welded_faces += data.welded_topology.duplicate_faces;
        self.indexed_boundary_edges += data.indexed_topology.boundary_edges;
        self.welded_boundary_edges += data.welded_topology.boundary_edges;
        self.welded_nonmanifold_edges += data.welded_topology.nonmanifold_edges;
        self.welded_inconsistent_winding_edges += data.welded_topology.inconsistent_winding_edges;
        self.welded_split_vertex_fans += data.welded_topology.split_vertex_fans;
        self.welded_face_components += data.welded_topology.face_components;
    }
}

fn measure(mesh: &Mesh, index: usize) -> Checked<(MeshReport, Bounds)> {
    let nv = mesh.vertices.len();
    let mut bounds = Bounds::default();
    let mut non_finite_positions = 0;
    let mut non_finite_normals = 0;
    let mut zero_normals = 0;
    let mut non_unit_normals = 0;
    let mut welded = scratch(nv)?;
    let mut used = scratch(nv)?;
    used.resize(nv, false);
    let mut positions = HashMap::new();
    positions.try_reserve(nv).map_err(|_| {
        issue(
            "quality_allocation",
            "vertices",
            "could not reserve exact position map",
        )
    })?;
    for v in &mesh.vertices {
        if !v.normal.is_finite() {
            non_finite_normals += 1;
        } else if v.normal == Vec3::ZERO {
            zero_normals += 1;
        } else if !v.normal.is_normalized() {
            non_unit_normals += 1;
        }
        if v.position.is_finite() {
            bounds.push(v.position);
            let key = v
                .position
                .to_array()
                .map(|f| if f == 0. { 0 } else { f.to_bits() });
            let proposed = positions.len() as u32;
            welded.push(*positions.entry(key).or_insert(proposed));
        } else {
            non_finite_positions += 1;
            welded.push(u32::MAX);
        }
    }
    let exact_unique_positions = positions.len();
    drop(positions);
    let (triangles, trailing) = mesh.indices.as_chunks::<3>();
    let mut faces = FaceStats {
        trailing_indices: trailing.len(),
        ..FaceStats::default()
    };
    let mut valid = scratch(triangles.len())?;
    let mut passing = scratch(triangles.len())?;
    let mut shape_min = 1.0_f64;
    let mut shape_sum = 0.0;
    for (i, &f) in triangles.iter().enumerate() {
        if f.iter().any(|&v| v as usize >= nv) {
            faces.outside_vertex_array += 1;
            faces.first_invalid_face.get_or_insert(i);
            continue;
        }
        for v in f {
            used[v as usize] = true;
        }
        let [a, b, c] = f.map(|v| mesh.vertices[v as usize].position);
        if !a.is_finite() || !b.is_finite() || !c.is_finite() {
            faces.non_finite += 1;
            faces.first_invalid_face.get_or_insert(i);
            continue;
        }
        // Match exporter validity in f32, but evaluate sliver shape precisely in f64.
        let n = (b - a).cross(c - a);
        if n == Vec3::ZERO || !n.is_finite() {
            faces.degenerate += 1;
            faces.first_invalid_face.get_or_insert(i);
            continue;
        }
        let d1 = b.as_dvec3() - a.as_dvec3();
        let d2 = c.as_dvec3() - a.as_dvec3();
        let cross = d1.cross(d2);
        let q = (2. * 3.0_f64.sqrt() * cross.length()
            / (d1.length_squared() + d2.length_squared() + (d2 - d1).length_squared()))
        .clamp(0., 1.);
        shape_min = shape_min.min(q);
        shape_sum += q;
        faces.slivers += usize::from(q < SLIVER_THRESHOLD);
        let normals = f.map(|v| mesh.vertices[v as usize].normal);
        let normals_ok = normals.iter().all(|n| n.is_normalized());
        let reversed = normals_ok
            && cross
                .try_normalize()
                .is_some_and(|normal| normals.iter().all(|n| n.as_dvec3().dot(normal) < -0.2));
        faces.fully_reversed_normals += usize::from(reversed);
        passing.push(q >= SLIVER_THRESHOLD && normals_ok && !reversed);
        valid.push(f);
    }
    faces.valid = valid.len();
    let mut edges = scratch(valid.len() * 3)?;
    let mut duplicate_keys = scratch(valid.len())?;
    let unique = exact_unique_positions + non_finite_positions == nv;
    let indexed_topology = topology(
        &valid,
        nv,
        !faces.invalid(),
        &mut edges,
        &mut duplicate_keys,
        unique.then_some(passing.as_mut_slice()),
    )?;
    let welded_topology = if unique {
        // The identity may be compressed near invalid positions, but no merge occurs.
        indexed_topology
    } else {
        for f in &mut valid {
            *f = f.map(|i| welded[i as usize]);
        }
        topology(
            &valid,
            exact_unique_positions,
            !faces.invalid(),
            &mut edges,
            &mut duplicate_keys,
            Some(&mut passing),
        )?
    };
    let material = mesh.material;
    let invalid_material_fields = [
        (
            "base_color",
            material
                .base_color
                .to_array()
                .into_iter()
                .all(|v| (0. ..=1.).contains(&v)),
        ),
        ("roughness", (0. ..=1.).contains(&material.roughness)),
        ("metallic", (0. ..=1.).contains(&material.metallic)),
    ]
    .into_iter()
    .filter_map(|(name, valid)| (!valid).then_some(name))
    .collect::<Vec<_>>();
    let material_valid = invalid_material_fields.is_empty();
    let passed = if material_valid {
        passing.iter().filter(|&&pass| pass).count()
    } else {
        0
    };
    let bad_normals = non_finite_normals + zero_normals + non_unit_normals;
    let status = if !material_valid
        || faces.invalid()
        || non_finite_positions != 0
        || bad_normals != 0
    {
        "invalid"
    } else if welded_topology.review() || faces.slivers != 0 || faces.fully_reversed_normals != 0 {
        "review"
    } else {
        "clean"
    };
    let triangle_shape = if faces.valid == 0 {
        Value::Null
    } else {
        json!({"min":shape_min,"mean":shape_sum/faces.valid as f64})
    };
    Ok((
        MeshReport {
            index,
            vertices: nv,
            triangles: triangles.len(),
            exact_unique_positions,
            unreferenced_vertices: used.iter().filter(|&&b| !b).count(),
            non_finite_positions,
            bad_normals,
            non_finite_normals,
            zero_normals,
            non_unit_normals,
            material_valid,
            invalid_material_fields,
            bounds: bounds.value(),
            faces,
            triangle_shape,
            indexed_topology,
            welded_topology,
            rating: Rating::new(passed, triangles.len()),
            status,
        },
        bounds,
    ))
}

fn edge(a: u32, b: u32, face: usize, local: u32) -> u64 {
    let (lo, hi) = (a.min(b) as u64, b.max(a) as u64);
    ((lo << VERTEX_BITS | hi) << EDGE_TAIL_BITS)
        | ((face as u64) << 3)
        | (u64::from(local) << 1)
        | u64::from(a > b)
}

fn endpoints(edge: u64) -> [u32; 2] {
    let face = ((edge >> 3) & FACE_MASK) as u32;
    let local = ((edge >> 1) & 3) as u32;
    let p = face * 3 + local;
    let q = face * 3 + (local + 1) % 3;
    if edge & 1 == 0 {
        [p, q]
    } else {
        [q, p]
    }
}

fn topology(
    faces: &[[u32; 3]],
    nv: usize,
    complete: bool,
    edges: &mut Vec<u64>,
    keys: &mut Vec<u64>,
    mut passing: Option<&mut [bool]>,
) -> Checked<Topology> {
    edges.clear();
    keys.clear();
    for (i, &[a, b, c]) in faces.iter().enumerate() {
        edges.extend([edge(a, b, i, 0), edge(b, c, i, 1), edge(c, a, i, 2)]);
        let mut sorted = [a, b, c];
        sorted.sort_unstable();
        let [a, b, c] = sorted.map(u64::from);
        keys.push(a << (2 * VERTEX_BITS) | b << VERTEX_BITS | c);
    }
    edges.sort_unstable();
    keys.sort_unstable();
    let mut out = Topology {
        duplicate_faces: keys.windows(2).filter(|w| w[0] == w[1]).count(),
        face_components: faces.len(),
        ..Topology::default()
    };
    let mut components = Union::new(faces.len())?;
    let mut corner_fans = Union::new(faces.len() * 3)?;
    for group in edges.chunk_by(|a, b| a >> EDGE_TAIL_BITS == b >> EDGE_TAIL_BITS) {
        out.unique_edges += 1;
        let bad_edge = match group {
            [_] => {
                out.boundary_edges += 1;
                false
            }
            [a, b] => {
                let conflict = (a ^ b) & 1 == 0;
                out.inconsistent_winding_edges += usize::from(conflict);
                // Opposite coincident faces can have perfect edge winding.
                // A pair sharing this edge is coincident iff its third vertex matches.
                let opposite = |e: u64| {
                    let face = ((e >> 3) & FACE_MASK) as usize;
                    let local = ((e >> 1) & 3) as usize;
                    faces[face][(local + 2) % 3]
                };
                conflict || (out.duplicate_faces != 0 && opposite(*a) == opposite(*b))
            }
            _ => {
                out.nonmanifold_edges += 1;
                true
            }
        };
        if let (true, Some(flags)) = (bad_edge, passing.as_deref_mut()) {
            for &e in group {
                flags[((e >> 3) & FACE_MASK) as usize] = false;
            }
        }
        let [first_lo, first_hi] = endpoints(group[0]);
        for &e in &group[1..] {
            let [lo, hi] = endpoints(e);
            out.face_components -= usize::from(components.link(first_lo / 3, lo / 3));
            corner_fans.link(first_lo, lo);
            corner_fans.link(first_hi, hi);
        }
    }
    let mut links = scratch(nv)?;
    links.resize(nv, u32::MAX);
    for (corner, &v) in faces.iter().flatten().enumerate() {
        let last = &mut links[v as usize];
        let root = corner_fans.root(corner as u32);
        if *last == u32::MAX {
            *last = root;
        } else if *last != root && *last != u32::MAX - 1 {
            out.split_vertex_fans += 1;
            *last = u32::MAX - 1;
        }
    }
    if let (true, Some(flags)) = (out.split_vertex_fans != 0, passing) {
        for (flag, face) in flags.iter_mut().zip(faces) {
            if face.iter().any(|&v| links[v as usize] == u32::MAX - 1) {
                *flag = false;
            }
        }
    }
    out.closed_consistently_wound =
        complete && !faces.is_empty() && out.boundary_edges == 0 && !out.review();
    Ok(out)
}

/// Disjoint set, union by size with path shortening. Negative is root size;
/// the root itself has no parent index. Max nodes preserve i32 safety.
struct Union(Vec<i32>);
impl Union {
    fn new(n: usize) -> Checked<Self> {
        let mut nodes = scratch(n)?;
        nodes.resize(n, -1);
        Ok(Self(nodes))
    }
    fn root(&mut self, mut x: u32) -> u32 {
        while self.0[x as usize] >= 0 {
            let next = self.0[x as usize] as u32;
            if self.0[next as usize] >= 0 {
                self.0[x as usize] = self.0[next as usize];
            }
            x = next;
        }
        x
    }
    fn link(&mut self, a: u32, b: u32) -> bool {
        let mut a = self.root(a) as usize;
        let mut b = self.root(b) as usize;
        if a == b {
            return false;
        }
        if self.0[a] > self.0[b] {
            std::mem::swap(&mut a, &mut b);
        }
        self.0[a] += self.0[b];
        self.0[b] = a as i32;
        true
    }
}

#[path = "quality_tests.rs"]
#[cfg(test)]
mod tests;
