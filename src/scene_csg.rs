//! Capped analytic signed distance solids and deterministic marching tetrahedra.
//! A globally consistent six-tetrahedra cube split and one vertex per
//! intersected lattice edge produce closed indexed surfaces. Thin features
//! below the chosen grid spacing can disappear; this is not exact solid CAD.
use super::{coords, count, error, range, Checked, Mesh, Placement};
use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Solid {
    Sphere {
        center: Vec3,
        radius: f32,
    },
    Box {
        center: Vec3,
        size: Vec3,
    },
    Cylinder {
        center: Vec3,
        radius: f32,
        height: f32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CsgOp {
    Union,
    Subtract,
    Intersect,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CsgStep {
    pub op: CsgOp,
    pub solid: Solid,
}

#[derive(Clone, Copy)]
struct Bounds(Vec3, Vec3);

impl Solid {
    fn bounds(self, path: &str) -> Checked<Bounds> {
        let (center, extent) = match self {
            Self::Sphere { center, radius } => {
                range(radius, 0.01, 4096., &format!("{path}.radius"))?;
                (center, Vec3::splat(radius))
            }
            Self::Box { center, size } => {
                for value in size.to_array() {
                    range(value, 0.01, 8192., &format!("{path}.size"))?;
                }
                (center, size * 0.5)
            }
            Self::Cylinder {
                center,
                radius,
                height,
            } => {
                range(radius, 0.01, 4096., &format!("{path}.radius"))?;
                range(height, 0.02, 8192., &format!("{path}.height"))?;
                (center, Vec3::new(radius, height * 0.5, radius))
            }
        };
        coords(center, &format!("{path}.center"))?;
        Ok(Bounds(center - extent, center + extent))
    }

    fn field(self, p: Vec3) -> f32 {
        match self {
            Self::Sphere { center, radius } => (p - center).length() - radius,
            Self::Box { center, size } => {
                let q = (p - center).abs() - size * 0.5;
                q.max(Vec3::ZERO).length() + q.max_element().min(0.)
            }
            Self::Cylinder {
                center,
                radius,
                height,
            } => {
                let p = p - center;
                let q = Vec2::new(p.x.hypot(p.z) - radius, p.y.abs() - height * 0.5);
                q.max(Vec2::ZERO).length() + q.max_element().min(0.)
            }
        }
    }
}

// Isotropic sampling, padded by at least one cell around the analytic bounds.
pub(super) struct Grid<'a> {
    base: Solid,
    operations: &'a [CsgStep],
    origin: Vec3,
    dims: [usize; 3],
    step: f32,
    epsilon: f32,
}

impl<'a> Grid<'a> {
    pub(super) fn new(
        o: &Placement,
        base: Solid,
        operations: &'a [CsgStep],
        resolution: u32,
        path: &str,
    ) -> Checked<Self> {
        let n = count(resolution, 8, 32, &format!("{path}.resolution"))?;
        if operations.len() > 8 {
            return Err(error(
                "invalid_count",
                &format!("{path}.operations"),
                "expected at most 8 Boolean operations",
            ));
        }
        let mut bounds = Some(base.bounds(&format!("{path}.base"))?);
        for (i, op) in operations.iter().enumerate() {
            let b = op.solid.bounds(&format!("{path}.operations[{i}].solid"))?;
            bounds = match (bounds, op.op) {
                (Some(a), CsgOp::Union) => Some(Bounds(a.0.min(b.0), a.1.max(b.1))),
                (None, CsgOp::Union) => Some(b),
                (Some(a), CsgOp::Intersect) => {
                    let x = Bounds(a.0.max(b.0), a.1.min(b.1));
                    (x.0.cmplt(x.1).all()).then_some(x)
                }
                (a, _) => a,
            };
        }
        let Bounds(lo, hi) =
            bounds.ok_or_else(|| error("empty_csg", path, "Boolean bounds have no volume"))?;
        let size = hi - lo;
        let step = size.max_element() / (n - 2) as f32;
        let dims = size
            .to_array()
            .map(|v| ((v / step).ceil() as usize).min(n - 2) + 3);
        let covered = Vec3::from_array(dims.map(|d| (d - 1) as f32 * step));
        let origin = (hi + lo - covered) * 0.5;
        let max_coord = (o.position + origin)
            .abs()
            .max((o.position + origin + covered).abs())
            .max_element();
        let epsilon = (step * 0.001).max(8. * max_coord * f32::EPSILON);
        if !epsilon.is_finite() || epsilon > 0.05 * step {
            return Err(error(
                "insufficient_precision",
                path,
                "Boolean grid cells are too small at this position",
            ));
        }
        Ok(Self {
            base,
            operations,
            origin,
            dims,
            step,
            epsilon,
        })
    }

    // Each cell has six tetrahedra and at most two triangles per tetrahedron.
    // Lattice edges only extend in the seven positive xyz axis/subset directions.
    pub(super) fn budget(&self) -> (usize, usize) {
        let [x, y, z] = self.dims;
        (7 * x * y * z, 12 * (x - 1) * (y - 1) * (z - 1))
    }

    fn distance(&self, p: Vec3) -> f32 {
        let mut d = self.base.field(p);
        for op in self.operations {
            let f = op.solid.field(p);
            d = match op.op {
                CsgOp::Union => d.min(f),
                CsgOp::Subtract => d.max(-f),
                CsgOp::Intersect => d.max(f),
            };
        }
        d
    }

    pub(super) fn mesh(&self, o: &Placement, path: &str) -> Checked<Mesh> {
        let [nx, ny, nz] = self.dims;
        let cap = nx * ny * nz;
        let mut positions = Vec::with_capacity(cap);
        let mut values = Vec::with_capacity(cap);
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let p = self.origin + Vec3::new(x as f32, y as f32, z as f32) * self.step;
                    let d = self.distance(p);
                    positions.push(p);
                    // Put exact isovalue samples on the outside and keep intersections
                    // off lattice vertices. Neighbouring tetrahedra see the same sign.
                    values.push(
                        d.abs()
                            .max(self.epsilon)
                            .copysign(if d == 0. { 1. } else { d }),
                    );
                }
            }
        }
        let strides = [1, nx, nx * ny];
        let offsets: [usize; 8] = std::array::from_fn(|i| {
            (i & 1) * strides[0] + ((i >> 1) & 1) * strides[1] + ((i >> 2) & 1) * strides[2]
        });
        let mut cell = Cells {
            mesh: Mesh::with_capacity(o.material, nx * ny * 3, nx * ny * 6),
            cache: vec![[u32::MAX; 7]; cap],
            positions: &positions,
            values: &values,
            world: o.position,
        };
        for z in 0..nz - 1 {
            for y in 0..ny - 1 {
                for x in 0..nx - 1 {
                    let base = z * strides[2] + y * strides[1] + x;
                    let ids = offsets.map(|a| base + a);
                    let inside = ids.map(|i| values[i] < 0.);
                    if inside.iter().all(|&b| b) || inside.iter().all(|&b| !b) {
                        continue;
                    }
                    for tet in [
                        [0, 1, 3, 7],
                        [0, 1, 5, 7],
                        [0, 2, 3, 7],
                        [0, 2, 6, 7],
                        [0, 4, 5, 7],
                        [0, 4, 6, 7],
                    ] {
                        cell.tet(tet, ids, inside);
                    }
                }
            }
        }
        if cell.mesh.indices.is_empty() {
            return Err(error(
                "empty_csg",
                path,
                "Boolean has no resolved surface at this resolution",
            ));
        }
        cell.mesh.smooth_normals(path)?;
        let h = (self.step * 0.003).max(1e-5);
        for v in &mut cell.mesh.vertices {
            let p = v.position - o.position;
            let grad = Vec3::from_array(
                [Vec3::X, Vec3::Y, Vec3::Z]
                    .map(|ax| self.distance(p + ax * h) - self.distance(p - ax * h)),
            );
            // The analytical gradient can be undefined on a Boolean seam;
            // retain geometric normals if it strongly disagrees with the
            // extracted piecewise-linear boundary.
            if let Some(n) = grad.try_normalize().filter(|n| n.dot(v.normal) > 0.25) {
                v.normal = n;
            }
        }
        Ok(cell.mesh)
    }
}

struct Cells<'a> {
    mesh: Mesh,
    cache: Vec<[u32; 7]>,
    positions: &'a [Vec3],
    values: &'a [f32],
    world: Vec3,
}

impl Cells<'_> {
    fn vertex(&mut self, ids: [usize; 8], a: usize, b: usize) -> u32 {
        let lo = ids[a].min(ids[b]);
        let hi = ids[a].max(ids[b]);
        let slot = &mut self.cache[lo][(a ^ b) - 1];
        if *slot == u32::MAX {
            let (da, db) = (self.values[lo], self.values[hi]);
            let p = self.positions[lo].lerp(self.positions[hi], da / (da - db));
            *slot = self.mesh.push(self.world + p, Vec3::ZERO);
        }
        *slot
    }

    fn face(&mut self, mut f: [u32; 3], out: Vec3) {
        let [a, b, c] = f.map(|i| self.mesh.vertices[i as usize].position);
        if (b - a).cross(c - a).dot(out) < 0. {
            f.swap(1, 2);
        }
        self.mesh.indices.extend_from_slice(&f);
    }

    fn tet(&mut self, tet: [usize; 4], ids: [usize; 8], inside: [bool; 8]) {
        let (mut neg, mut pos) = ([0; 4], [0; 4]);
        let (mut n, mut p) = (0, 0);
        let (mut a, mut b) = (Vec3::ZERO, Vec3::ZERO);
        for v in tet {
            let at = self.positions[ids[v]];
            if inside[v] {
                neg[n] = v;
                n += 1;
                a += at;
            } else {
                pos[p] = v;
                p += 1;
                b += at;
            }
        }
        if n == 0 || n == 4 {
            return;
        }
        let out = b / p as f32 - a / n as f32;
        match n {
            1 => {
                let f = [pos[0], pos[1], pos[2]].map(|k| self.vertex(ids, neg[0], k));
                self.face(f, out);
            }
            2 => {
                let [a, b, c, d] = [
                    (neg[0], pos[0]),
                    (neg[0], pos[1]),
                    (neg[1], pos[1]),
                    (neg[1], pos[0]),
                ]
                .map(|(a, b)| self.vertex(ids, a, b));
                self.face([a, b, c], out);
                self.face([a, c, d], out);
            }
            3 => {
                let f = [neg[0], neg[1], neg[2]].map(|k| self.vertex(ids, pos[0], k));
                self.face(f, out);
            }
            _ => unreachable!(),
        }
    }
}
