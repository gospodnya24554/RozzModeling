//! Dense mesh editing with fixed topology. Positions, indices and normals
//! stay resident. Dabs cost work in the intersected leaves and one-ring,
//! without duplicating whole meshes in the stroke history.
use glam::Vec3;
use std::collections::VecDeque;

#[path = "dense_sculpt/spatial.rs"]
mod spatial;
use spatial::Tree;

pub const MAX_VERTICES: usize = 4_194_304;
pub const MAX_TRIANGLES: usize = 8_388_608;
const LIMIT: f32 = 8192.0;
const MIN_CROSS_SQUARED: f32 = 1e-24;
const MAX_STROKES: usize = 64;
// A full-mesh stroke fits even on the largest input. The open stroke has
// separate storage, also bounded to one entry per vertex.
const HISTORY_ENTRIES: usize = MAX_VERTICES;

const VISITED: u8 = 1;
const RECORDED: u8 = 2;
const DIRTY: u8 = 4;

#[derive(Clone, Copy, Debug)]
pub enum Brush {
    Raise,
    Lower,
    Smooth,
    Flatten,
}

#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub point: Vec3,
    pub normal: Vec3,
}

#[derive(Clone, Copy)]
struct Edit {
    vertex: u32,
    point: Vec3,
}

type Stroke = Box<[Edit]>;

struct Incidence {
    start: Vec<u32>,
    face: Vec<u32>,
}

impl Incidence {
    fn new(n: usize, ix: &[u32], tree: &Tree) -> Self {
        let mut start = vec![0_u32; n + 1];
        for &id in ix {
            start[id as usize + 1] += 1;
        }
        for i in 1..=n {
            start[i] += start[i - 1];
        }
        // Fill backwards using the end offset as the cursor. Shift back
        // afterwards so we don't need a second cursor array.
        let mut face = vec![0_u32; ix.len()];
        for slot in (0..(ix.len() / 3) as u32).rev() {
            for id in tree.triangle(slot, ix) {
                start[id + 1] -= 1;
                face[start[id + 1] as usize] = slot;
            }
        }
        start.copy_within(1..=n, 0);
        start[n] = ix.len() as u32;
        Self { start, face }
    }

    fn get(&self, id: usize) -> &[u32] {
        &self.face[self.start[id] as usize..self.start[id + 1] as usize]
    }
}

pub struct Sculpt {
    positions: Vec<Vec3>,
    indices: Vec<u32>,
    normals: Vec<Vec3>,
    tree: Tree,
    incident: Incidence,
    flags: Vec<u8>,
    dirty: Vec<u32>,
    pending: Vec<u32>,
    active: Vec<Edit>,
    undo: VecDeque<Stroke>,
    redo: Vec<Stroke>,
    history_entries: usize,
}

fn area([a, b, c]: [Vec3; 3]) -> Vec3 {
    (b - a).cross(c - a)
}

fn valid(point: Vec3) -> bool {
    point.is_finite() && point.abs().max_element() <= LIMIT
}

impl Sculpt {
    pub fn new(positions: Vec<Vec3>, indices: Vec<u32>) -> Result<Self, String> {
        let n = positions.len();
        if !(3..=MAX_VERTICES).contains(&n)
            || indices.is_empty()
            || indices.len() > MAX_TRIANGLES * 3
            || !indices.len().is_multiple_of(3)
        {
            return Err("sculpt needs 3..4194304 vertices and 1..8388608 indexed triangles".into());
        }
        if positions.iter().any(|&p| !valid(p)) {
            return Err("sculpt mesh coordinates must be finite and within ±8192".into());
        }
        for tri in indices.as_chunks::<3>().0 {
            let ids = [tri[0], tri[1], tri[2]].map(|i| i as usize);
            if ids.iter().any(|&i| i >= n)
                || area(ids.map(|i| positions[i])).length_squared() < MIN_CROSS_SQUARED
            {
                return Err("sculpt needs valid vertex indices and nondegenerate triangles".into());
            }
        }
        let tree = Tree::build(&positions, &indices);
        let incident = Incidence::new(n, &indices, &tree);
        let mut model = Self {
            positions,
            indices,
            normals: Vec::with_capacity(n),
            tree,
            incident,
            flags: vec![0; n],
            dirty: Vec::new(),
            pending: vec![u32::MAX; n],
            active: Vec::new(),
            undo: VecDeque::new(),
            redo: Vec::new(),
            history_entries: 0,
        };
        for i in 0..n {
            model.normals.push(model.normal(i));
        }
        Ok(model)
    }

    #[cfg(test)]
    pub fn sphere(resolution: usize) -> Result<Self, String> {
        let (p, ix) = sphere_mesh(resolution)?;
        Self::new(p, ix)
    }

    pub fn positions(&self) -> &[Vec3] {
        &self.positions
    }
    pub fn normals(&self) -> &[Vec3] {
        &self.normals
    }
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    pub fn pick(&self, origin: Vec3, direction: Vec3) -> Option<Hit> {
        self.tree.pick(
            &self.positions,
            &self.normals,
            &self.indices,
            origin,
            direction,
        )
    }

    fn normal(&self, id: usize) -> Vec3 {
        let mut sum = Vec3::ZERO;
        let mut last = Vec3::Y;
        for &slot in self.incident.get(id) {
            let vertices = self.tree.triangle(slot, &self.indices);
            last = area(vertices.map(|j| self.positions[j]));
            sum += last;
        }
        sum.try_normalize().unwrap_or_else(|| last.normalize())
    }

    fn smooth_delta(&self, id: usize) -> Vec3 {
        // Average incident edge displacements. In a closed manifold each
        // edge occurs twice. At a border, edges in one face weigh half.
        let mut sum = Vec3::ZERO;
        let faces = self.incident.get(id);
        for &slot in faces {
            for j in self.tree.triangle(slot, &self.indices) {
                sum += self.positions[j] - self.positions[id];
            }
        }
        sum / (2 * faces.len()) as f32
    }

    /// Check the exact proposed local geometry before mutating anything.
    /// No collapsed or reversed face is committed to history.
    fn safe(&self, edits: &[Edit]) -> bool {
        for (k, edit) in edits.iter().enumerate() {
            if !valid(edit.point) {
                return false;
            }
            for &slot in self.incident.get(edit.vertex as usize) {
                let ids = self.tree.triangle(slot, &self.indices);
                if ids.iter().any(|&j| self.pending[j] < k as u32) {
                    continue;
                }
                let old = area(ids.map(|j| self.positions[j]));
                let new = area(ids.map(|j| {
                    let i = self.pending[j];
                    if i == u32::MAX {
                        self.positions[j]
                    } else {
                        edits[i as usize].point
                    }
                }));
                if new.length_squared() < MIN_CROSS_SQUARED || new.dot(old) <= 0.0 {
                    return false;
                }
            }
        }
        true
    }

    /// Stamp in model space. Strength is a fraction in 0..=1. The radial
    /// kernel and its derivative vanish at the boundary. All vertex
    /// displacements are computed from the same pre-dab surface.
    pub fn dab(&mut self, hit: Hit, radius: f32, strength: f32, brush: Brush) -> usize {
        let Some(axis) = hit.normal.try_normalize() else {
            return 0;
        };
        if !valid(hit.point)
            || !(0.0..=1.0).contains(&strength)
            || strength == 0.0
            || !(0.0..=LIMIT).contains(&radius)
            || radius * radius <= 0.0
        {
            return 0;
        }
        let r2 = radius * radius;
        let mut candidates = Vec::new();
        self.tree.visit_sphere(&self.indices, hit.point, r2, |id| {
            if self.flags[id] & VISITED == 0
                && self.positions[id].distance_squared(hit.point) < r2
                && self.normals[id].dot(axis) > 0.0
            {
                self.flags[id] |= VISITED;
                candidates.push(id as u32);
            }
        });
        let mut edits = Vec::with_capacity(candidates.len());
        for vertex in candidates {
            let id = vertex as usize;
            self.flags[id] &= !VISITED;
            let p = self.positions[id];
            let falloff = 1.0 - p.distance_squared(hit.point) / r2;
            let delta = match brush {
                Brush::Raise => axis * (0.2 * radius),
                Brush::Lower => axis * (-0.2 * radius),
                Brush::Smooth => self.smooth_delta(id).clamp_length_max(radius),
                Brush::Flatten => axis * (hit.point - p).dot(axis),
            };
            let point = p + delta * (strength * falloff * falloff);
            if p != point {
                self.pending[id] = edits.len() as u32;
                edits.push(Edit { vertex, point });
            }
        }
        if edits.is_empty() {
            return 0;
        }
        // Reduce pressure near folds instead of tearing the mesh. The
        // retry bound also caps work for adversarial input geometry.
        let mut accepted = self.safe(&edits);
        for _ in 0..4 {
            if accepted {
                break;
            }
            for edit in &mut edits {
                let p = self.positions[edit.vertex as usize];
                edit.point = p + (edit.point - p) * 0.5;
            }
            accepted = self.safe(&edits);
        }
        for edit in &edits {
            self.pending[edit.vertex as usize] = u32::MAX;
        }
        if !accepted {
            return 0;
        }
        edits.retain(|e| self.positions[e.vertex as usize] != e.point);
        if edits.is_empty() {
            return 0;
        }
        if self.active.is_empty() {
            for discarded in self.redo.drain(..) {
                self.history_entries -= discarded.len();
            }
        }
        for edit in &edits {
            let i = edit.vertex as usize;
            if self.flags[i] & RECORDED == 0 {
                self.flags[i] |= RECORDED;
                self.active.push(Edit {
                    vertex: edit.vertex,
                    point: self.positions[i],
                });
            }
            self.positions[i] = edit.point;
        }
        self.refresh(&edits);
        edits.len()
    }

    /// Only incident triangles need new boxes. Only their vertices need
    /// new normals. GPU dirtiness spans the latter set until consumed.
    fn refresh(&mut self, edits: &[Edit]) {
        let mut affected = Vec::new();
        for edit in edits {
            for &slot in self.incident.get(edit.vertex as usize) {
                self.tree.mark(slot);
                for i in self.tree.triangle(slot, &self.indices) {
                    if self.flags[i] & VISITED == 0 {
                        self.flags[i] |= VISITED;
                        affected.push(i as u32);
                    }
                }
            }
        }
        self.tree.refit(&self.positions, &self.indices);
        for id in affected {
            let i = id as usize;
            self.normals[i] = self.normal(i);
            self.flags[i] &= !VISITED;
            if self.flags[i] & DIRTY == 0 {
                self.flags[i] |= DIRTY;
                self.dirty.push(id);
            }
        }
    }

    pub fn take_dirty(&mut self) -> Vec<u32> {
        let mut ids = std::mem::take(&mut self.dirty);
        ids.sort_unstable();
        for &i in &ids {
            self.flags[i as usize] &= !DIRTY;
        }
        ids
    }

    pub fn end_stroke(&mut self) {
        if self.active.is_empty() {
            return;
        }
        for entry in &self.active {
            self.flags[entry.vertex as usize] &= !RECORDED;
        }
        self.history_entries += self.active.len();
        self.undo
            .push_back(std::mem::take(&mut self.active).into_boxed_slice());
        while self.history_entries > HISTORY_ENTRIES || self.undo.len() > MAX_STROKES {
            let old = self.undo.pop_front().expect("a stroke was just completed");
            self.history_entries -= old.len();
        }
    }

    // Swapping consumes no extra history budget for redo.
    #[cfg_attr(
        not(all(
            feature = "desktop",
            feature = "gpu",
            any(windows, target_os = "linux")
        )),
        allow(dead_code)
    )]
    fn swap(&mut self, stroke: &mut [Edit]) {
        for entry in stroke.iter_mut() {
            std::mem::swap(&mut self.positions[entry.vertex as usize], &mut entry.point);
        }
        self.refresh(stroke);
    }

    #[cfg_attr(
        not(all(
            feature = "desktop",
            feature = "gpu",
            any(windows, target_os = "linux")
        )),
        allow(dead_code)
    )]
    pub fn undo(&mut self) -> bool {
        self.end_stroke();
        let Some(mut stroke) = self.undo.pop_back() else {
            return false;
        };
        self.swap(&mut stroke);
        self.redo.push(stroke);
        true
    }

    #[cfg_attr(
        not(all(
            feature = "desktop",
            feature = "gpu",
            any(windows, target_os = "linux")
        )),
        allow(dead_code)
    )]
    pub fn redo(&mut self) -> bool {
        self.end_stroke();
        let Some(mut stroke) = self.redo.pop() else {
            return false;
        };
        self.swap(&mut stroke);
        self.undo.push_back(stroke);
        true
    }
}

/// Unit UV sphere with single poles and a welded seam. Stable vertex
/// indices are shared by the virtual-geometry and sculpt demos.
pub fn sphere_mesh(resolution: usize) -> Result<(Vec<Vec3>, Vec<u32>), String> {
    if !(8..=2048).contains(&resolution) {
        return Err("sphere resolution must be 8..2048".into());
    }
    let rings = resolution - 1;
    let mut p = Vec::with_capacity(resolution * rings + 2);
    let mut ix = Vec::with_capacity(resolution * rings * 6);
    let circle: Vec<_> = (0..resolution)
        .map(|j| {
            let phi = std::f32::consts::TAU * j as f32 / resolution as f32;
            phi.sin_cos()
        })
        .collect();
    p.push(Vec3::Y);
    for i in 1..resolution {
        let (r, y) = (std::f32::consts::PI * i as f32 / resolution as f32).sin_cos();
        for &(z, x) in &circle {
            p.push(Vec3::new(r * x, y, r * z));
        }
    }
    let bottom = p.len() as u32;
    p.push(-Vec3::Y);
    let step = resolution as u32;
    for ring in 0..rings as u32 {
        let base = 1 + ring * step;
        for j in 0..step {
            let a = base + j;
            let b = base + (j + 1) % step;
            if ring == 0 {
                ix.extend_from_slice(&[0, b, a]);
            }
            if ring + 1 == rings as u32 {
                ix.extend_from_slice(&[a, b, bottom]);
            } else {
                ix.extend_from_slice(&[a, b, a + step, a + step, b, b + step]);
            }
        }
    }
    Ok((p, ix))
}

#[cfg(test)]
#[path = "dense_sculpt/tests.rs"]
mod tests;
