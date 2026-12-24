//! Bounded authored-geometry query. No generation, transform, rendering, or cache access.

use super::{bad_arg, problem, Checked, Object, Session};
use crate::scene::Geometry;
use glam::Vec3;
use serde::Serialize;
use serde_json::{json, Value};

const MAX_FACES: usize = 512;
const MAX_POSITIONS: usize = 1_536;
const MAX_EXAMPLES: usize = 16;
const MAX_SCRATCH_BYTES: usize = 128 * 1024;
// Even certifiable intersections are out of scope below this sine-squared
// threshold. This is a declared uncertainty policy, not a weld tolerance.
const MIN_SINE2: f64 = 1.0 / (1_u64 << 40) as f64;

pub(super) fn check(session: &Session, scene_id: &str, args: &Object) -> Checked<Value> {
    session.require_revision(args)?;
    let object_id = args
        .get("object_id")
        .and_then(Value::as_str)
        .filter(|s| {
            !s.is_empty()
                && s.len() <= 64
                && s.chars()
                    .all(|c| c.is_alphanumeric() || matches!(c, '_' | '.' | '-'))
        })
        .ok_or_else(|| {
            bad_arg(
                "object_id",
                "expected the exact 1..=64 UTF-8 byte object ID",
            )
        })?;
    let object = session
        .scene
        .objects
        .iter()
        .find(|obj| obj.id == object_id)
        .ok_or_else(|| problem("unknown_object", "object_id", "no object has that ID"))?;
    let (positions, indices) = match &object.geometry {
        Geometry::Mesh {
            positions, indices, ..
        }
        | Geometry::MeshCompactRgb {
            positions, indices, ..
        } => (positions.as_slice(), indices.as_slice()),
        _ => {
            return Err(problem(
                "triangle_crossing_scope",
                "object_id",
                "expected one direct mesh or mesh_compact_rgb; modifiers and other geometry are not evaluated",
            ));
        }
    };
    let report = triangle_crossings(positions, indices)?;
    let mut result = session.status(scene_id);
    result["object_id"] = json!(object_id);
    result["triangle_crossings"] = json!(report);
    Ok(result)
}

#[derive(Serialize)]
struct Report {
    scope: &'static str,
    status: &'static str,
    position_count: usize,
    face_count: usize,
    total_face_pairs: usize,
    aabb_candidate_pairs: usize,
    proper_crossing_pairs: usize,
    coplanar_candidate_pairs: usize,
    ambiguous_pairs: usize,
    unresolved_faces: usize,
    examples: Vec<[u16; 2]>,
    examples_truncated: bool,
}

fn budget() -> crate::scene::SceneError {
    problem(
        "triangle_crossing_budget",
        "object_id",
        "diagnostic is limited to 512 faces, 1536 positions and 128 KiB of geometric scratch",
    )
}

fn unusable_geometry() -> crate::scene::SceneError {
    problem(
        "triangle_crossing_geometry",
        "object_id",
        "expected finite positions and complete in-range indexed triangles",
    )
}

fn triangle_crossings(positions: &[Vec3], indices: &[u32]) -> Checked<Report> {
    if positions.len() > MAX_POSITIONS || indices.len() > 3 * MAX_FACES {
        return Err(budget());
    }
    if positions.len() < 3
        || indices.is_empty()
        || !indices.len().is_multiple_of(3)
        || positions.iter().any(|point| !point.is_finite())
        || indices.iter().any(|&i| i as usize >= positions.len())
    {
        return Err(unusable_geometry());
    }
    let n = indices.len() / 3;
    let mut triangles = Vec::new();
    triangles.try_reserve_exact(n).map_err(|_| budget())?;
    let mut examples = Vec::new();
    examples
        .try_reserve_exact(MAX_EXAMPLES)
        .map_err(|_| budget())?;
    if triangles.capacity() * std::mem::size_of::<Triangle>()
        + examples.capacity() * std::mem::size_of::<[u16; 2]>()
        + 4 * 1024
        > MAX_SCRATCH_BYTES
    {
        return Err(budget());
    }
    for &face in indices.as_chunks::<3>().0 {
        triangles.push(Triangle::new(
            face.map(|i| positions[i as usize].to_array().map(f64::from)),
        ));
    }
    let mut report = Report {
        scope: "authored_object_local_triangles",
        status: "no_proper_crossing_detected",
        position_count: positions.len(),
        face_count: n,
        total_face_pairs: n * (n - 1) / 2,
        aabb_candidate_pairs: 0,
        proper_crossing_pairs: 0,
        coplanar_candidate_pairs: 0,
        ambiguous_pairs: 0,
        unresolved_faces: triangles.iter().filter(|t| !t.resolved()).count(),
        examples,
        examples_truncated: false,
    };
    for (i, a) in triangles.iter().enumerate() {
        for (j, b) in triangles.iter().enumerate().skip(i + 1) {
            if !aabb_candidate(a, b) {
                continue;
            }
            report.aabb_candidate_pairs += 1;
            match classify(a, b) {
                Pair::SeparateOrTouching => {}
                Pair::Coplanar => report.coplanar_candidate_pairs += 1,
                Pair::Ambiguous => report.ambiguous_pairs += 1,
                Pair::Proper => {
                    report.proper_crossing_pairs += 1;
                    if report.examples.len() < MAX_EXAMPLES {
                        report.examples.push([i as u16, j as u16]);
                    }
                }
            }
        }
    }
    report.examples_truncated = report.proper_crossing_pairs > report.examples.len();
    report.status = if report.proper_crossing_pairs != 0 {
        "proper_crossing_found"
    } else if report.coplanar_candidate_pairs != 0
        || report.ambiguous_pairs != 0
        || report.unresolved_faces != 0
    {
        "inconclusive"
    } else {
        "no_proper_crossing_detected"
    };
    Ok(report)
}

// Closed floating-point enclosures. Addition uses TwoSum to distinguish exact
// results (including zero). For a product of two binary64 words, there are
// at most 106 significand bits; when the product is at least 1e-270 its exact
// residual is in binary64's normal exponent range. Fused multiply-add then
// gives the side of the rounded product exactly. For smaller products and
// all nontrivial divisions, enclose by both adjacent words instead. Scene
// inputs are exact f32 words converted to f64; all squared norms, signed
// determinants and interval bounds here stay below f64's overflow range.
#[derive(Clone, Copy)]
struct I {
    lo: f64,
    hi: f64,
}

impl I {
    const ZERO: Self = Self::point(0.);
    const UNRESOLVED: Self = Self {
        lo: f64::NEG_INFINITY,
        hi: f64::INFINITY,
    };

    const fn point(x: f64) -> Self {
        Self { lo: x, hi: x }
    }

    fn finite(self) -> bool {
        self.lo.is_finite() && self.hi.is_finite() && self.lo <= self.hi
    }

    fn add(self, b: Self) -> Self {
        fn enclose(a: f64, b: f64) -> I {
            let sum = a + b;
            let b0 = sum - a;
            let error = (a - (sum - b0)) + (b - b0);
            around(sum, error)
        }
        Self {
            lo: enclose(self.lo, b.lo).lo,
            hi: enclose(self.hi, b.hi).hi,
        }
    }

    fn sub(self, b: Self) -> Self {
        self.add(Self {
            lo: -b.hi,
            hi: -b.lo,
        })
    }

    fn mul(self, b: Self) -> Self {
        self.combine(b, |a, b| {
            let value = a * b;
            if a == 0. || b == 0. || a.abs() == 1. || b.abs() == 1. {
                Self::point(value)
            } else if value.abs() >= 1e-270 {
                around(value, a.mul_add(b, -value))
            } else {
                Self {
                    lo: value.next_down(),
                    hi: value.next_up(),
                }
            }
        })
    }

    fn div(self, b: Self) -> Self {
        if b.lo <= 0. && b.hi >= 0. {
            return Self::UNRESOLVED;
        }
        self.combine(b, |a, b| {
            let value = a / b;
            if a == 0. || b.abs() == 1. {
                Self::point(value)
            } else {
                Self {
                    lo: value.next_down(),
                    hi: value.next_up(),
                }
            }
        })
    }

    fn combine(self, b: Self, operation: impl Fn(f64, f64) -> Self) -> Self {
        if !self.finite() || !b.finite() {
            return Self::UNRESOLVED;
        }
        let values = [
            operation(self.lo, b.lo),
            operation(self.lo, b.hi),
            operation(self.hi, b.lo),
            operation(self.hi, b.hi),
        ];
        if values.iter().any(|v| !v.finite()) {
            return Self::UNRESOLVED;
        }
        Self {
            lo: values.iter().map(|x| x.lo).fold(f64::INFINITY, f64::min),
            hi: values
                .iter()
                .map(|x| x.hi)
                .fold(f64::NEG_INFINITY, f64::max),
        }
    }

    fn squared(self) -> Self {
        let lower = self.abs_lower();
        let upper = self.lo.abs().max(self.hi.abs());
        Self {
            lo: lower,
            hi: upper,
        }
        .mul(Self {
            lo: lower,
            hi: upper,
        })
    }

    fn abs_lower(self) -> f64 {
        self.lo.max(-self.hi).max(0.)
    }

    fn min(self, b: Self) -> Self {
        Self {
            lo: self.lo.min(b.lo),
            hi: self.hi.min(b.hi),
        }
    }

    fn max(self, b: Self) -> Self {
        Self {
            lo: self.lo.max(b.lo),
            hi: self.hi.max(b.hi),
        }
    }

    fn side(self) -> Side {
        if !self.finite() {
            Side::Unknown
        } else if self.lo > 0. {
            Side::Positive
        } else if self.hi < 0. {
            Side::Negative
        } else if self.lo == 0. && self.hi == 0. {
            Side::Zero
        } else {
            Side::Unknown
        }
    }
}

fn around(value: f64, error: f64) -> I {
    if !value.is_finite() || !error.is_finite() {
        return I::UNRESOLVED;
    }
    I {
        lo: if error < 0. { value.next_down() } else { value },
        hi: if error > 0. { value.next_up() } else { value },
    }
}

fn difference(a: [f64; 3], b: [f64; 3]) -> [I; 3] {
    std::array::from_fn(|i| I::point(a[i]).sub(I::point(b[i])))
}

fn cross(a: [I; 3], b: [I; 3]) -> [I; 3] {
    std::array::from_fn(|i| {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        a[j].mul(b[k]).sub(a[k].mul(b[j]))
    })
}

fn dot(a: [I; 3], b: [I; 3]) -> I {
    a.into_iter()
        .zip(b)
        .fold(I::ZERO, |s, (u, v)| s.add(u.mul(v)))
}

fn length2(a: [I; 3]) -> I {
    a.into_iter().fold(I::ZERO, |s, n| s.add(n.squared()))
}

struct Triangle {
    p: [[f64; 3]; 3],
    min: [f64; 3],
    max: [f64; 3],
    normal: [I; 3],
    normal2: I,
}

const _: () = assert!(
    std::mem::size_of::<Triangle>() * MAX_FACES
        + std::mem::size_of::<[u16; 2]>() * MAX_EXAMPLES
        + 4 * 1024
        <= MAX_SCRATCH_BYTES
);

impl Triangle {
    fn new(p: [[f64; 3]; 3]) -> Self {
        let normal = cross(difference(p[1], p[0]), difference(p[2], p[0]));
        Self {
            min: std::array::from_fn(|i| p[0][i].min(p[1][i]).min(p[2][i])),
            max: std::array::from_fn(|i| p[0][i].max(p[1][i]).max(p[2][i])),
            p,
            normal,
            normal2: length2(normal),
        }
    }

    fn resolved(&self) -> bool {
        self.normal2.finite() && self.normal2.lo > 0.
    }

    fn distances_from_plane(&self, other: &Self) -> [I; 3] {
        self.p.map(|p| dot(other.normal, difference(p, other.p[0])))
    }
}

fn aabb_candidate(a: &Triangle, b: &Triangle) -> bool {
    (0..3).all(|k| a.max[k] >= b.min[k] && b.max[k] >= a.min[k])
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
    Negative,
    Zero,
    Positive,
    Unknown,
}

fn does_not_straddle(sides: &[Side; 3]) -> bool {
    (sides.contains(&Side::Positive)
        && sides
            .iter()
            .all(|s| matches!(s, Side::Zero | Side::Positive)))
        || (sides.contains(&Side::Negative)
            && sides
                .iter()
                .all(|s| matches!(s, Side::Zero | Side::Negative)))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pair {
    SeparateOrTouching,
    Coplanar,
    Ambiguous,
    Proper,
}

fn classify(a: &Triangle, b: &Triangle) -> Pair {
    if !a.resolved() || !b.resolved() {
        return Pair::Ambiguous;
    }
    let da = a.distances_from_plane(b);
    let sa = da.map(I::side);
    let db = b.distances_from_plane(a);
    let sb = db.map(I::side);
    if sa == [Side::Zero; 3] || sb == [Side::Zero; 3] {
        // Both normals already enclose nonzero squared lengths. Three
        // exactly in-plane noncollinear corners prove the planes coincide.
        return Pair::Coplanar;
    }
    if does_not_straddle(&sa) || does_not_straddle(&sb) {
        return Pair::SeparateOrTouching;
    }
    if sa.contains(&Side::Unknown) || sb.contains(&Side::Unknown) {
        return Pair::Ambiguous;
    }

    let line = cross(a.normal, b.normal);
    let length2 = length2(line);
    let limit = a.normal2.mul(b.normal2).mul(I::point(MIN_SINE2));
    if !length2.finite() || !limit.finite() || length2.lo <= limit.hi {
        return Pair::Ambiguous;
    }
    let axis = (0..3)
        .max_by(|&i, &j| line[i].abs_lower().total_cmp(&line[j].abs_lower()))
        .expect("three projection axes");
    if line[axis].abs_lower() == 0. {
        return Pair::Ambiguous;
    }
    let (Some(a_range), Some(b_range)) = (section(a, da, sa, axis), section(b, db, sb, axis))
    else {
        return Pair::Ambiguous;
    };
    let lo = a_range[0].max(b_range[0]);
    let hi = a_range[1].min(b_range[1]);
    if lo.hi < hi.lo {
        // Each section already cuts *both* relative sides of its triangle.
        // A proven positive interval overlap therefore contains an open
        // segment interior to both. The chosen axis is monotonic on the line.
        Pair::Proper
    } else if hi.hi <= lo.lo {
        Pair::SeparateOrTouching
    } else {
        Pair::Ambiguous
    }
}

fn section(
    triangle: &Triangle,
    distances: [I; 3],
    sides: [Side; 3],
    axis: usize,
) -> Option<[I; 2]> {
    let mut points = [I::ZERO; 2];
    let mut seen = 0;
    let mut push = |v: I| {
        if !v.finite() {
            return None;
        }
        *points.get_mut(seen)? = v;
        seen += 1;
        Some(())
    };
    for (i, side) in sides.iter().enumerate() {
        if *side == Side::Zero {
            push(I::point(triangle.p[i][axis]))?;
        }
    }
    for (i, j) in [(0, 1), (1, 2), (2, 0)] {
        if !matches!(
            (sides[i], sides[j]),
            (Side::Negative, Side::Positive) | (Side::Positive, Side::Negative)
        ) {
            continue;
        }
        let t = distances[i].div(distances[i].sub(distances[j]));
        let p = I::point(triangle.p[i][axis]);
        let q = I::point(triangle.p[j][axis]);
        push(p.add(t.mul(q.sub(p))))?;
    }
    (seen == 2).then(|| [points[0].min(points[1]), points[0].max(points[1])])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triangle_crossings_enclosures_keep_tiny_and_exact_zero_distinct() {
        let one = I::point(1.0);
        let min = I::point(f64::from(f32::from_bits(1)));
        let inexact = one.add(min);
        assert_eq!(inexact.lo, 1.0);
        assert_eq!(inexact.hi, 1.0f64.next_up());
        assert!(one.sub(one).side() == Side::Zero);
        assert!(
            I::point(0.125)
                .mul(I::point(0.25))
                .sub(I::point(0.03125))
                .side()
                == Side::Zero
        );
        assert!(min.mul(min).mul(min).side() == Side::Positive);
        let outward = I::point(1.).div(I::point(3.));
        assert!(outward.lo < 1. / 3. && outward.hi > 1. / 3.);
    }

    #[test]
    fn triangle_crossings_blunt_near_parallel_guard_never_promotes_a_crossing() {
        let a = Triangle::new([[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]]);
        let eps = 2.0_f64.powi(-23);
        let b = Triangle::new([[-0.75, -0.75, -eps], [0.75, -0.75, eps], [0., 0.75, 0.]]);
        assert_eq!(classify(&a, &b), Pair::Ambiguous);
        let b = Triangle::new([[-0.75, -0.75, 0.], [0.75, -0.75, 0.], [0., 0.75, 0.]]);
        assert_eq!(classify(&a, &b), Pair::Coplanar);
    }

    #[test]
    fn triangle_crossings_position_only_budget_fails_before_triangle_work() {
        let mut positions = vec![Vec3::ZERO; MAX_POSITIONS + 1];
        positions[1] = Vec3::X;
        positions[2] = Vec3::Y;
        let error = triangle_crossings(&positions, &[0, 1, 2])
            .err()
            .expect("position cap applies independently of face cap");
        assert_eq!(error.code, "triangle_crossing_budget");
    }

    #[test]
    fn triangle_crossings_degenerate_single_face_is_not_reported_clean() {
        let r = triangle_crossings(&[Vec3::ZERO, Vec3::X, 2. * Vec3::X], &[0, 1, 2]).unwrap();
        assert_eq!(r.unresolved_faces, 1);
        assert_eq!(r.status, "inconclusive");
        assert_eq!(r.proper_crossing_pairs, 0);
        assert!(triangle_crossings(&[Vec3::ZERO, Vec3::X, Vec3::Y], &[0, 1, 3]).is_err());
    }
}
