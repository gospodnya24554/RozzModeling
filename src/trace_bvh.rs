//! Flat, binned-SAH BVH. Leaves store contiguous, pre-transformed triangles;
//! traversal needs only a bounded stack and early-outs on visibility rays.
use super::TraceError;
use glam::{Vec3, Vec3A};
use std::{convert::Infallible, mem::size_of, ops::Range};

#[cfg(test)]
#[path = "trace_bvh_build_tests.rs"]
mod build_tests;

const BINS: usize = 12;
const LEAF: usize = 4;
const USE_MEDIAN_AT_DEPTH: usize = 24;
// 24 heuristic levels, then median splitting of at most 524,288 faces.
const STACK: usize = 48;

#[derive(Clone, Copy)]
pub(super) struct Ray {
    pub o: Vec3A,
    pub d: Vec3A,
    inv: Vec3A,
}

impl Ray {
    pub fn new(o: Vec3A, d: Vec3A) -> Self {
        // Keep an exact zero component from producing NaN at a slab face.
        let inv = d.recip().clamp(Vec3A::splat(-1e24), Vec3A::splat(1e24));
        Self { o, d, inv }
    }
}

#[derive(Clone, Copy)]
struct Bounds {
    lo: Vec3A,
    hi: Vec3A,
}

impl Bounds {
    const EMPTY: Self = Self {
        lo: Vec3A::splat(f32::INFINITY),
        hi: Vec3A::splat(f32::NEG_INFINITY),
    };
    fn extend(self, rhs: Self) -> Self {
        Self {
            lo: self.lo.min(rhs.lo),
            hi: self.hi.max(rhs.hi),
        }
    }
    fn point(self, p: Vec3A) -> Self {
        Self {
            lo: self.lo.min(p),
            hi: self.hi.max(p),
        }
    }
    fn center(self) -> Vec3A {
        (self.lo + self.hi) * 0.5
    }
    fn area(self) -> f32 {
        let v = (self.hi - self.lo).max(Vec3A::ZERO);
        v.x * v.y + v.x * v.z + v.y * v.z
    }
    fn padded(self) -> Self {
        let eps = self.lo.abs().max(self.hi.abs()) * (2.0 * f32::EPSILON) + Vec3A::splat(1e-6);
        Self {
            lo: self.lo - eps,
            hi: self.hi + eps,
        }
    }
    #[inline]
    fn near(self, r: &Ray, max_t: f32) -> f32 {
        let a = (self.lo - r.o) * r.inv;
        let b = (self.hi - r.o) * r.inv;
        let near = a.min(b).max_element().max(0.0);
        let far = a.max(b).min_element().min(max_t);
        if near <= far {
            near
        } else {
            f32::INFINITY
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Triangle {
    a: Vec3A,
    e1: Vec3A,
    e2: Vec3A,
    pub normals: [u32; 3],
    pub material: u32,
}

impl Triangle {
    pub fn new([a, b, c]: [Vec3A; 3], normals: [u32; 3], material: u32) -> Self {
        Self {
            a,
            e1: b - a,
            e2: c - a,
            normals,
            material,
        }
    }
    fn bounds(&self) -> Bounds {
        Bounds::EMPTY
            .point(self.a)
            .point(self.a + self.e1)
            .point(self.a + self.e2)
    }
    pub fn geometry_normal(&self) -> Vec3A {
        self.e1.cross(self.e2).normalize_or_zero()
    }

    #[inline]
    fn intersect(&self, r: &Ray, max_t: f32) -> Option<Hit> {
        let p = r.d.cross(self.e2);
        let det = self.e1.dot(p);
        let from_a = r.o - self.a;
        let u = from_a.dot(p);
        let q = from_a.cross(self.e1);
        let v = r.d.dot(q);
        let sign = 1.0f32.copysign(det);
        let den = det.abs();
        if den <= 1e-22 {
            return None;
        }
        // The outward tolerance closes floating-point cracks on a shared
        // edge without relying on the object's world-space size.
        let eps = -3.0 * f32::EPSILON * den;
        if u * sign < eps || v * sign < eps || (u + v) * sign > den - eps {
            return None;
        }
        let inv = det.recip();
        let t = self.e2.dot(q) * inv;
        (t > 1e-6 && t < max_t).then_some(Hit {
            t,
            u: u * inv,
            v: v * inv,
            triangle: 0,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Hit {
    pub t: f32,
    pub u: f32,
    pub v: f32,
    pub triangle: usize,
}

#[derive(Clone, Copy)]
struct Node {
    bounds: Bounds,
    /// Branch: right child (left next); leaf: first triangle.
    index: u32,
    count: u32,
}

// Build-only record: the original ordinal occupies the fourth word next to
// the low corner, leaving the high corner in its original SIMD layout.
// Bounding math still uses the three original f32 words in each Vec3A.
#[derive(Clone, Copy)]
#[repr(C)]
struct Primitive {
    lo: Vec3,
    index: u32,
    hi: Vec3A,
}

impl Primitive {
    #[inline]
    fn bounds(&self) -> Bounds {
        Bounds {
            lo: self.lo.into(),
            hi: self.hi,
        }
    }
}

#[derive(Clone, Copy)]
struct Bin {
    bounds: Bounds,
    count: usize,
}

impl Bin {
    const EMPTY: Self = Self {
        bounds: Bounds::EMPTY,
        count: 0,
    };
    fn add(&mut self, p: Bounds) {
        self.bounds = self.bounds.extend(p);
        self.count += 1;
    }
    fn combine(self, rhs: Self) -> Self {
        Self {
            bounds: self.bounds.extend(rhs.bounds),
            count: self.count + rhs.count,
        }
    }
    fn cost(self) -> f32 {
        self.bounds.area() * self.count as f32
    }
}

struct Split {
    axis: usize,
    bin: usize,
    origin: f32,
    scale: f32,
}

impl Split {
    fn bin_of(&self, bounds: Bounds) -> usize {
        ((bounds.center()[self.axis] - self.origin) * self.scale) as usize
    }
}

fn sah(prims: &[Primitive], centroid: Bounds, area: f32) -> Option<Split> {
    let mut best = None;
    let mut best_cost = area * prims.len().max(2 * LEAF) as f32;
    for axis in 0..3 {
        let span = centroid.hi[axis] - centroid.lo[axis];
        if span <= 1e-12 {
            continue;
        }
        let mut split = Split {
            axis,
            bin: 0,
            origin: centroid.lo[axis],
            scale: BINS as f32 / span,
        };
        let mut bins = [Bin::EMPTY; BINS];
        for p in prims {
            let bounds = p.bounds();
            bins[split.bin_of(bounds).min(BINS - 1)].add(bounds);
        }
        let mut right = [Bin::EMPTY; BINS];
        for i in (0..BINS - 1).rev() {
            right[i] = right[i + 1].combine(bins[i + 1]);
        }
        let mut left = Bin::EMPTY;
        for i in 0..BINS - 1 {
            left = left.combine(bins[i]);
            let cost = left.cost() + right[i].cost() + area;
            if left.count != 0 && right[i].count != 0 && cost < best_cost {
                split.bin = i;
                best_cost = cost;
                best = Some(Split { ..split });
            }
        }
    }
    best
}

fn push_node(
    nodes: &mut Vec<Node>,
    prims: &mut [Primitive],
    offset: usize,
    level: usize,
) -> Result<(), TraceError> {
    let (bounds, centroid) = prims
        .iter()
        .fold((Bounds::EMPTY, Bounds::EMPTY), |(b, c), p| {
            let bounds = p.bounds();
            (b.extend(bounds), c.point(bounds.center()))
        });
    let i = nodes.len();
    if i == nodes.capacity() {
        nodes.try_reserve(1).map_err(|_| TraceError::Allocation)?;
    }
    nodes.push(Node {
        bounds: bounds.padded(),
        index: offset as u32,
        count: prims.len() as u32,
    });
    if prims.len() <= LEAF {
        return Ok(());
    }
    let middle = if level < USE_MEDIAN_AT_DEPTH {
        if let Some(split) = sah(prims, centroid, bounds.area()) {
            let mut left = 0;
            for right in 0..prims.len() {
                if split.bin_of(prims[right].bounds()) <= split.bin {
                    prims.swap(left, right);
                    left += 1;
                }
            }
            left
        } else if prims.len() <= 2 * LEAF {
            return Ok(());
        } else {
            0
        }
    } else {
        0
    };
    let middle = if middle == 0 || middle == prims.len() {
        let extent = centroid.hi - centroid.lo;
        let axis = if extent.x >= extent.y && extent.x >= extent.z {
            0
        } else if extent.y >= extent.z {
            1
        } else {
            2
        };
        let middle = prims.len() / 2;
        prims.select_nth_unstable_by(middle, |a, b| {
            a.bounds().center()[axis]
                .total_cmp(&b.bounds().center()[axis])
                .then(a.index.cmp(&b.index))
        });
        middle
    } else {
        middle
    };
    let (left, right) = prims.split_at_mut(middle);
    push_node(nodes, left, offset, level + 1)?;
    nodes[i].count = 0;
    nodes[i].index = nodes.len() as u32;
    push_node(nodes, right, offset + middle, level + 1)
}

/// The original OPAQUE instantiation generates no coverage checks or
/// work accounting. A MASK attempt can fail before visiting a node or
/// primitive; callers must not treat that failure as a missing hit.
pub(super) trait CandidateFilter {
    const FILTERED: bool;
    type Error;

    fn charge(&mut self) -> Result<(), Self::Error>;
    fn keeps(&self, triangle: &Triangle, hit: &Hit) -> bool;
}

pub(super) struct Solid;

impl CandidateFilter for Solid {
    const FILTERED: bool = false;
    type Error = Infallible;

    #[inline]
    fn charge(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }
    #[inline]
    fn keeps(&self, _: &Triangle, _: &Hit) -> bool {
        true
    }
}

pub(super) struct Bvh {
    nodes: Vec<Node>,
    triangles: Vec<Triangle>,
}

impl Bvh {
    pub fn new(mut triangles: Vec<Triangle>) -> Result<Self, TraceError> {
        if triangles.is_empty() {
            return Ok(Self {
                nodes: Vec::new(),
                triangles,
            });
        }
        // Tracer::new checks the existing scene cap (524,288 faces). Keep
        // the build ordinals explicitly lossless at the compact boundary.
        let count = u32::try_from(triangles.len()).map_err(|_| TraceError::Geometry)?;
        let mut nodes = Vec::new();
        let mut prims = Vec::new();
        nodes
            .try_reserve_exact(triangles.len().div_ceil(LEAF) * 2)
            .map_err(|_| TraceError::Allocation)?;
        prims
            .try_reserve_exact(triangles.len())
            .map_err(|_| TraceError::Allocation)?;
        prims.extend((0..count).zip(&triangles).map(|(index, t)| {
            let bounds = t.bounds();
            Primitive {
                lo: bounds.lo.into(),
                index,
                hi: bounds.hi,
            }
        }));
        push_node(&mut nodes, &mut prims, 0, 0)?;
        // Apply the leaf permutation in-place, avoiding a second triangle array.
        for start in 0..count {
            let mut i = start;
            loop {
                let p = &mut prims[i as usize];
                let next = p.index;
                p.index = i;
                if next == start {
                    break;
                }
                triangles.swap(i as usize, next as usize);
                i = next;
            }
        }
        #[cfg(test)]
        build_tests::observe(&nodes, &triangles, &prims);
        Ok(Self { nodes, triangles })
    }

    pub fn memory_bytes(&self) -> usize {
        self.nodes.capacity() * size_of::<Node>()
            + self.triangles.capacity() * size_of::<Triangle>()
    }
    pub fn triangle(&self, index: usize) -> &Triangle {
        &self.triangles[index]
    }

    #[inline]
    pub fn nearest(&self, ray: &Ray) -> Option<Hit> {
        self.walk::<false, Solid>(ray, &mut Solid)
            .unwrap_or_else(|never| match never {})
    }
    #[inline]
    pub fn blocked(&self, ray: &Ray) -> bool {
        self.walk::<true, Solid>(ray, &mut Solid)
            .unwrap_or_else(|never| match never {})
            .is_some()
    }

    #[inline]
    pub(super) fn walk<const ANY: bool, F: CandidateFilter>(
        &self,
        ray: &Ray,
        filter: &mut F,
    ) -> Result<Option<Hit>, F::Error> {
        let Some(root) = self.nodes.first() else {
            return Ok(None);
        };
        if F::FILTERED {
            filter.charge()?;
        }
        let mut near = root.bounds.near(ray, f32::INFINITY);
        let mut max_t = f32::INFINITY;
        let mut best = None;
        let mut stack = [(0, f32::INFINITY); STACK];
        let mut size = 0;
        let mut index = 0;
        loop {
            if near < max_t {
                let node = &self.nodes[index];
                let a = node.index as usize;
                if node.count != 0 {
                    let range = Range {
                        start: a,
                        end: a + node.count as usize,
                    };
                    for (offset, triangle) in self.triangles[range].iter().enumerate() {
                        if F::FILTERED {
                            filter.charge()?;
                        }
                        if let Some(mut hit) = triangle.intersect(ray, max_t) {
                            if F::FILTERED && !filter.keeps(triangle, &hit) {
                                // Never narrow max_t or return a blocker for
                                // an uncovered point, including ties.
                                continue;
                            }
                            if ANY {
                                return Ok(Some(hit));
                            }
                            hit.triangle = a + offset;
                            max_t = hit.t;
                            best = Some(hit);
                        }
                    }
                } else {
                    let l = index + 1;
                    let r = a;
                    if F::FILTERED {
                        filter.charge()?;
                    }
                    let ln = self.nodes[l].bounds.near(ray, max_t);
                    if F::FILTERED {
                        filter.charge()?;
                    }
                    let rn = self.nodes[r].bounds.near(ray, max_t);
                    let (next, other) = if ln <= rn {
                        ((l, ln), (r, rn))
                    } else {
                        ((r, rn), (l, ln))
                    };
                    if next.1 < max_t {
                        if other.1 < max_t {
                            stack[size] = other;
                            size += 1;
                        }
                        (index, near) = next;
                        continue;
                    }
                }
            }
            if size == 0 {
                return Ok(best);
            }
            size -= 1;
            (index, near) = stack[size];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hierarchy_matches_brute_force_even_on_parallel_and_shared_edges() {
        let vertices = [Vec3A::ZERO, Vec3A::X, Vec3A::new(1.0, 1.0, 0.0), Vec3A::Y];
        let make = |a, b, c, offset, id| {
            Triangle::new([a, b, c].map(|j: usize| vertices[j] + offset), [0; 3], id)
        };
        let mut triangles = Vec::new();
        for x in -7i32..=7 {
            for y in -3i32..=4 {
                let offset = Vec3A::new(x as f32, y as f32, ((x * x + y * y) % 11) as f32);
                let id = (x + 7) as u32 * 8 + (y + 3) as u32;
                triangles.push(make(0, 1, 2, offset, id));
                triangles.push(make(0, 2, 3, offset, id));
            }
        }
        // Overlapping triangle on the test ray at (0.5,0.5).
        triangles.push(make(0, 1, 2, Vec3A::Z * 2.0, 999));
        let tree = Bvh::new(triangles.clone()).unwrap();
        let parallel = |x, y| Ray::new(Vec3A::new(x, y, 12.0), -Vec3A::Z);
        assert_eq!(
            tree.triangle(tree.nearest(&parallel(0.5, 0.5)).unwrap().triangle)
                .material,
            999
        );
        assert!(!tree.blocked(&parallel(-9.5, 0.5)));

        for j in 0..31 {
            for i in 0..53 {
                let x = i as f32 * 0.3125 - 8.25;
                let y = j as f32 * 0.3125 - 4.25;
                let ray = parallel(x, y);
                let brute = triangles
                    .iter()
                    .filter_map(|t| t.intersect(&ray, f32::INFINITY))
                    .map(|hit| hit.t)
                    .min_by(f32::total_cmp);
                assert_eq!(tree.nearest(&ray).map(|h| h.t), brute);
                assert_eq!(tree.blocked(&ray), brute.is_some());
            }
        }
    }

    #[test]
    fn identical_centroids_fall_back_to_a_bounded_tree() {
        let t = Triangle::new([Vec3A::ZERO, Vec3A::X, Vec3A::Y], [0; 3], 0);
        let tree = Bvh::new(vec![t; 1025]).unwrap();
        let ray = Ray::new(Vec3A::new(0.25, 0.25, 3.0), -Vec3A::Z);
        assert_eq!(tree.nearest(&ray).unwrap().t, 3.0);
        assert!(tree.nodes.iter().all(|n| n.count as usize <= 2 * LEAF));
    }
}
