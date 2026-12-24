//! Refit a strict subset of a flat, balanced BVH after every brush dab.
//! Morton ordering is only a build heuristic. Bounds always follow the
//! current positions, including after an edit crosses a Morton cell.
use super::Hit;
use glam::Vec3;

const LEAF: usize = 32;

#[derive(Clone, Copy)]
struct Bounds {
    lo: Vec3,
    hi: Vec3,
}

impl Bounds {
    const EMPTY: Self = Self {
        lo: Vec3::splat(f32::INFINITY),
        hi: Vec3::splat(f32::NEG_INFINITY),
    };

    fn add(&mut self, p: Vec3) {
        self.lo = self.lo.min(p);
        self.hi = self.hi.max(p);
    }

    fn union(self, rhs: Self) -> Self {
        Self {
            lo: self.lo.min(rhs.lo),
            hi: self.hi.max(rhs.hi),
        }
    }

    fn near(&self, origin: Vec3, inv: Vec3, max: f32) -> f32 {
        if self.lo.x > self.hi.x {
            return f32::INFINITY;
        }
        let pad = self.lo.abs().max(self.hi.abs()).max(Vec3::ONE) * (4.0 * f32::EPSILON);
        let a = (self.lo - pad - origin) * inv;
        let b = (self.hi + pad - origin) * inv;
        let near = a.min(b).max_element().max(0.0);
        let far = a.max(b).min_element().min(max);
        if near <= far {
            near
        } else {
            f32::INFINITY
        }
    }

    fn touches(&self, center: Vec3, radius2: f32) -> bool {
        let d = (self.lo - center).max(center - self.hi).max(Vec3::ZERO);
        d.length_squared() <= radius2
    }
}

// Insert two zeroes between consecutive bits of a 10-bit coordinate.
fn interleave(x: f32) -> u32 {
    let v = x.clamp(0.0, 1023.0) as u32;
    let v = (v | v << 16) & 0x0300_00ff;
    let v = (v | v << 8) & 0x0300_f00f;
    let v = (v | v << 4) & 0x030c_30c3;
    (v | v << 2) & 0x0924_9249
}

pub(super) struct Tree {
    /// Original index-buffer offsets, in Morton order.
    order: Vec<u32>,
    nodes: Vec<Bounds>,
    first: usize,
    scheduled: Vec<bool>,
    queue: Vec<usize>,
}

impl Tree {
    pub(super) fn build(p: &[Vec3], ix: &[u32]) -> Self {
        let mut scene = Bounds::EMPTY;
        for &v in p {
            scene.add(v);
        }
        let scale = Vec3::splat(1024.0) / (scene.hi - scene.lo).max(Vec3::splat(1e-12));
        let mut keys = Vec::with_capacity(ix.len() / 3);
        for (f, tri) in ix.as_chunks::<3>().0.iter().enumerate() {
            let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| p[i as usize]);
            let v = ((a + b + c) / 3.0 - scene.lo) * scale;
            let key = interleave(v.x) | (interleave(v.y) << 1) | (interleave(v.z) << 2);
            keys.push((key, (3 * f) as u32));
        }
        keys.sort_unstable();
        let first = keys.len().div_ceil(LEAF).next_power_of_two();
        let mut tree = Self {
            order: keys.into_iter().map(|(_, original)| original).collect(),
            nodes: vec![Bounds::EMPTY; 2 * first],
            first,
            scheduled: vec![false; 2 * first],
            queue: Vec::new(),
        };
        for i in (1..first + tree.order.len().div_ceil(LEAF)).rev() {
            tree.update(i, p, ix);
        }
        tree
    }

    /// The caller stores Morton slots in its vertex-to-face CSR. This
    /// makes changing a leaf independent of the total face count.
    #[inline]
    pub(super) fn triangle(&self, slot: u32, ix: &[u32]) -> [usize; 3] {
        let i = self.order[slot as usize] as usize;
        [ix[i] as usize, ix[i + 1] as usize, ix[i + 2] as usize]
    }

    fn leaf_range(&self, node: usize) -> std::ops::Range<usize> {
        let start = (node - self.first) * LEAF;
        start..(start + LEAF).min(self.order.len())
    }

    fn update(&mut self, node: usize, p: &[Vec3], ix: &[u32]) {
        self.nodes[node] = if node < self.first {
            self.nodes[2 * node].union(self.nodes[2 * node + 1])
        } else {
            let mut bounds = Bounds::EMPTY;
            for slot in self.leaf_range(node) {
                for id in self.triangle(slot as u32, ix) {
                    bounds.add(p[id]);
                }
            }
            bounds
        };
    }

    fn schedule(&mut self, node: usize) {
        if !self.scheduled[node] {
            self.scheduled[node] = true;
            self.queue.push(node);
        }
    }

    pub(super) fn mark(&mut self, slot: u32) {
        self.schedule(self.first + slot as usize / LEAF);
    }

    pub(super) fn refit(&mut self, p: &[Vec3], ix: &[u32]) {
        // All leaves have identical depth. FIFO order puts each parent
        // after both children, even when both were modified.
        let mut cursor = 0;
        while cursor < self.queue.len() {
            let node = self.queue[cursor];
            cursor += 1;
            self.update(node, p, ix);
            self.scheduled[node] = false;
            if node > 1 {
                self.schedule(node / 2);
            }
        }
        self.queue.clear();
    }

    pub(super) fn visit_sphere(
        &self,
        ix: &[u32],
        center: Vec3,
        radius2: f32,
        mut visit: impl FnMut(usize),
    ) {
        let mut stack = vec![1];
        while let Some(node) = stack.pop() {
            if !self.nodes[node].touches(center, radius2) {
                continue;
            }
            if node < self.first {
                stack.push(2 * node);
                stack.push(2 * node + 1);
            } else {
                for slot in self.leaf_range(node) {
                    for id in self.triangle(slot as u32, ix) {
                        visit(id);
                    }
                }
            }
        }
    }

    pub(super) fn pick(
        &self,
        p: &[Vec3],
        normals: &[Vec3],
        ix: &[u32],
        origin: Vec3,
        direction: Vec3,
    ) -> Option<Hit> {
        if !origin.is_finite() {
            return None;
        }
        let dir = direction.try_normalize()?;
        let inv = dir.recip().clamp(Vec3::splat(-1e24), Vec3::splat(1e24));
        let mut best = f32::INFINITY;
        let mut hit = None;
        let mut stack = vec![(1usize, self.nodes[1].near(origin, inv, best))];
        while let Some((node, near)) = stack.pop() {
            if near >= best {
                continue;
            }
            if node < self.first {
                let left = 2 * node;
                let right = left + 1;
                let a = self.nodes[left].near(origin, inv, best);
                let b = self.nodes[right].near(origin, inv, best);
                if a < b {
                    stack.extend([(right, b), (left, a)]);
                } else {
                    stack.extend([(left, a), (right, b)]);
                }
                continue;
            }
            for slot in self.leaf_range(node) {
                let tri = self.triangle(slot as u32, ix);
                // Only a handful of leaf tests need double precision.
                // This keeps tiny triangles pickable far from the origin.
                let [a, b, c] = tri.map(|i| p[i].as_dvec3());
                let e = b - a;
                let f = c - a;
                let d = dir.as_dvec3();
                let h = d.cross(f);
                let det = e.dot(h);
                if det.abs() < 1e-24 {
                    continue;
                }
                let s = origin.as_dvec3() - a;
                let u = s.dot(h) / det;
                let q = s.cross(e);
                let v = d.dot(q) / det;
                if u < -1e-10 || v < -1e-10 || u + v > 1.0 + 1e-10 {
                    continue;
                }
                let t = (f.dot(q) / det) as f32;
                if t <= 0.0 || t >= best {
                    continue;
                }
                best = t;
                let [na, nb, nc] = tri.map(|i| normals[i]);
                let normal = (na * (1.0 - u - v) as f32 + nb * u as f32 + nc * v as f32)
                    .try_normalize()
                    .unwrap_or_else(|| e.cross(f).normalize().as_vec3());
                hit = Some(Hit {
                    point: (a + e * u + f * v).as_vec3(),
                    normal,
                });
            }
        }
        hit
    }
}
