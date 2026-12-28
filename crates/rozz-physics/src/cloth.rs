//! XPBD cloth grid & pinned hair/rope strand chain solver with turbulent wind & sphere colliders.
use glam::Vec3;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
pub struct SphereCollider {
    pub center: Vec3,
    pub radius: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
pub struct WindField {
    /// Mean wind velocity vector (m/s).
    pub direction: Vec3,
    /// Gust oscillation amplitude.
    pub gust_strength: f32,
    /// Spatial/temporal gust frequency.
    pub frequency: f32,
}

impl Default for WindField {
    fn default() -> Self {
        Self {
            direction: Vec3::new(1.8, 0.15, 0.55),
            gust_strength: 1.35,
            frequency: 2.2,
        }
    }
}

impl WindField {
    pub fn sample(&self, pos: Vec3, time: f32) -> Vec3 {
        let phase = time * self.frequency + pos.x * 1.35 + pos.y * 0.85 + pos.z * 1.15;
        let gust = phase.sin() * 0.65 + (phase * 2.17 + 1.3).sin() * 0.35;
        self.direction
            + Vec3::new(gust, gust * 0.25, (phase * 0.8 + 0.7).cos() * 0.45) * self.gust_strength
    }
}

/// Pinned dynamic hair lock / rope / tassel chain simulated with XPBD distance constraints.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct HairStrand {
    pub id: String,
    pub positions: Vec<Vec3>,
    pub prev_positions: Vec<Vec3>,
    pub rest_lengths: Vec<f32>,
    pub damping: f32,
    pub stiffness: f32,
}

impl HairStrand {
    pub fn new(
        id: impl Into<String>,
        root: Vec3,
        segments: usize,
        seg_len: f32,
        dir: Vec3,
    ) -> Self {
        let n = segments.max(2) + 1;
        let d = dir.normalize_or(Vec3::NEG_Y);
        let positions: Vec<Vec3> = (0..n).map(|i| root + d * (seg_len * i as f32)).collect();
        let rest_lengths = vec![seg_len; n - 1];
        Self {
            id: id.into(),
            prev_positions: positions.clone(),
            positions,
            rest_lengths,
            damping: 0.96,
            stiffness: 0.92,
        }
    }

    pub fn step(
        &mut self,
        dt: f32,
        time: f32,
        gravity: Vec3,
        wind: &WindField,
        colliders: &[SphereCollider],
    ) {
        let n = self.positions.len();
        if n < 2 {
            return;
        }
        let dt2 = dt * dt;
        // Root (index 0) stays firmly pinned to the scalp/anchor.
        for i in 1..n {
            let p = self.positions[i];
            let vel = (p - self.prev_positions[i]) * self.damping;
            let force = gravity + wind.sample(p, time);
            self.prev_positions[i] = p;
            self.positions[i] = p + vel + force * dt2;
        }
        // XPBD distance + bending relaxation + head/shoulder sphere collision projection.
        for _ in 0..6 {
            for i in 0..(n - 1) {
                let p0 = self.positions[i];
                let p1 = self.positions[i + 1];
                let delta = p1 - p0;
                let dist = delta.length();
                if dist < 1e-6 {
                    continue;
                }
                let diff = (dist - self.rest_lengths[i]) / dist;
                let corr = delta * (diff * self.stiffness);
                if i == 0 {
                    self.positions[i + 1] -= corr;
                } else {
                    self.positions[i] += corr * 0.5;
                    self.positions[i + 1] -= corr * 0.5;
                }
            }
            for pos in self.positions.iter_mut().take(n).skip(1) {
                for col in colliders {
                    let d = *pos - col.center;
                    let dist = d.length();
                    if dist < col.radius {
                        let normal = if dist > 1e-6 { d / dist } else { Vec3::Y };
                        *pos = col.center + normal * col.radius;
                    }
                }
            }
        }
    }
}

/// Rectangular pinned cloth / banner / cape grid solved with XPBD structural & shear constraints.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct ClothGrid {
    pub id: String,
    pub cols: usize,
    pub rows: usize,
    pub positions: Vec<Vec3>,
    pub prev_positions: Vec<Vec3>,
    pub pinned: Vec<bool>,
    pub dx: f32,
    pub dy: f32,
    pub damping: f32,
}

impl ClothGrid {
    pub fn banner(
        id: impl Into<String>,
        top_left: Vec3,
        cols: usize,
        rows: usize,
        width: f32,
        height: f32,
    ) -> Self {
        let c = cols.max(2);
        let r = rows.max(2);
        let dx = width / (c - 1) as f32;
        let dy = height / (r - 1) as f32;
        let mut positions = Vec::with_capacity(c * r);
        let mut pinned = Vec::with_capacity(c * r);
        for j in 0..r {
            for i in 0..c {
                positions.push(top_left + Vec3::new(i as f32 * dx, -(j as f32 * dy), 0.0));
                pinned.push(j == 0);
            }
        }
        Self {
            id: id.into(),
            cols: c,
            rows: r,
            prev_positions: positions.clone(),
            positions,
            pinned,
            dx,
            dy,
            damping: 0.965,
        }
    }

    pub fn idx(&self, col: usize, row: usize) -> usize {
        row * self.cols + col
    }

    pub fn step(
        &mut self,
        dt: f32,
        time: f32,
        gravity: Vec3,
        wind: &WindField,
        colliders: &[SphereCollider],
    ) {
        let dt2 = dt * dt;
        for i in 0..self.positions.len() {
            if self.pinned[i] {
                continue;
            }
            let p = self.positions[i];
            let v = (p - self.prev_positions[i]) * self.damping;
            let force = gravity + wind.sample(p, time) * 1.45;
            self.prev_positions[i] = p;
            self.positions[i] = p + v + force * dt2;
        }
        let diag = (self.dx * self.dx + self.dy * self.dy).sqrt();
        for _ in 0..6 {
            for j in 0..self.rows {
                for i in 0..self.cols {
                    let a = self.idx(i, j);
                    if i + 1 < self.cols {
                        self.satisfy(a, self.idx(i + 1, j), self.dx, 0.92);
                    }
                    if j + 1 < self.rows {
                        self.satisfy(a, self.idx(i, j + 1), self.dy, 0.92);
                    }
                    if i + 1 < self.cols && j + 1 < self.rows {
                        self.satisfy(a, self.idx(i + 1, j + 1), diag, 0.55);
                        self.satisfy(self.idx(i + 1, j), self.idx(i, j + 1), diag, 0.55);
                    }
                }
            }
            for i in 0..self.positions.len() {
                if self.pinned[i] {
                    continue;
                }
                for col in colliders {
                    let d = self.positions[i] - col.center;
                    let dist = d.length();
                    if dist < col.radius {
                        let normal = if dist > 1e-6 { d / dist } else { Vec3::Y };
                        self.positions[i] = col.center + normal * col.radius;
                    }
                }
            }
        }
    }

    fn satisfy(&mut self, a: usize, b: usize, rest: f32, stiff: f32) {
        let pa = self.positions[a];
        let pb = self.positions[b];
        let d = pb - pa;
        let len = d.length();
        if len < 1e-6 {
            return;
        }
        let corr = d * (((len - rest) / len) * stiff);
        match (self.pinned[a], self.pinned[b]) {
            (true, true) => {}
            (true, false) => self.positions[b] -= corr,
            (false, true) => self.positions[a] += corr,
            (false, false) => {
                self.positions[a] += corr * 0.5;
                self.positions[b] -= corr * 0.5;
            }
        }
    }

    /// Generate crisp triangle mesh arrays (positions, normals, indices, uv) for direct rendering.
    pub fn to_mesh_arrays(&self) -> (Vec<Vec3>, Vec<Vec3>, Vec<u32>, Vec<[f32; 2]>) {
        let n = self.positions.len();
        let mut normals = vec![Vec3::ZERO; n];
        let mut indices = Vec::with_capacity((self.cols - 1) * (self.rows - 1) * 6);
        let mut uv = Vec::with_capacity(n);
        for j in 0..self.rows {
            for i in 0..self.cols {
                uv.push([
                    i as f32 / (self.cols - 1) as f32,
                    j as f32 / (self.rows - 1) as f32,
                ]);
            }
        }
        for j in 0..(self.rows - 1) {
            for i in 0..(self.cols - 1) {
                let a = self.idx(i, j) as u32;
                let b = self.idx(i + 1, j) as u32;
                let c = self.idx(i, j + 1) as u32;
                let d = self.idx(i + 1, j + 1) as u32;
                for [i0, i1, i2] in [[a, c, b], [b, c, d]] {
                    indices.extend_from_slice(&[i0, i1, i2]);
                    let e1 = self.positions[i1 as usize] - self.positions[i0 as usize];
                    let e2 = self.positions[i2 as usize] - self.positions[i0 as usize];
                    let fnrm = e1.cross(e2);
                    normals[i0 as usize] += fnrm;
                    normals[i1 as usize] += fnrm;
                    normals[i2 as usize] += fnrm;
                }
            }
        }
        for nm in &mut normals {
            *nm = nm.normalize_or(Vec3::Z);
        }
        (self.positions.clone(), normals, indices, uv)
    }
}
