//! Endpoint edge contractions on a small merged pair of clusters. Unmatched
//! directed edges mark the boundary: neither of their endpoints can move.
//! At the next merge formerly shared borders may become interior and unlock.
//! Original indexed vertices avoid any quantization cracks between cuts.
use glam::Vec3;
type Face = [u32; 3];
const MAX_RING: usize = 48;
const DEAD: Face = [u32::MAX; 3];

fn normal(f: Face, p: &[Vec3]) -> Vec3 {
    let [a, b, c] = f.map(|i| p[i as usize]);
    (b - a).cross(c - a).normalize_or_zero()
}

fn others(f: Face, v: u32) -> [u32; 2] {
    if f[0] == v {
        [f[1], f[2]]
    } else if f[1] == v {
        [f[2], f[0]]
    } else {
        [f[0], f[1]]
    }
}

fn locked(v: u32, incident: &[usize], faces: &[Face], normals: &[Vec3]) -> bool {
    if !(3..=MAX_RING).contains(&incident.len()) {
        return true;
    }
    // Require one connected oriented fan. Also freeze very sharp creases
    // and invalid faces instead of trying to repair imported topology.
    let mut edges = [[0; 2]; MAX_RING];
    let mut ids = [0; MAX_RING];
    for (i, &f) in incident.iter().enumerate() {
        edges[i] = others(faces[f], v);
        ids[i] = f;
    }
    let count = incident.len();
    for i in 1..count {
        let next = edges[i - 1][1];
        let Some(k) = edges[i..count].iter().position(|e| e[0] == next) else {
            return true;
        };
        if edges[..i].iter().any(|e| e[0] == next) {
            return true;
        }
        edges.swap(i, i + k);
        ids.swap(i, i + k);
        if normals[ids[i]].dot(normals[ids[i - 1]]) < 0.55 {
            return true;
        }
    }
    edges[count - 1][1] != edges[0][0] || normals[ids[0]].dot(normals[ids[count - 1]]) < 0.55
}

struct Candidate {
    src: u32,
    dst: u32,
    cost: f32,
}

fn candidates(
    positions: &[Vec3],
    faces: &[Face],
    incident: &[Vec<usize>],
    normals: &[Vec3],
) -> Vec<Candidate> {
    let blocked: Vec<_> = incident
        .iter()
        .enumerate()
        .map(|(i, fs)| locked(i as u32, fs, faces, normals))
        .collect();
    let mut list = Vec::with_capacity(faces.len() * 3 / 2);
    for (i, fs) in incident.iter().enumerate() {
        if blocked[i] {
            continue;
        }
        for &face in fs {
            let j = others(faces[face], i as u32)[0] as usize;
            if i >= j || blocked[j] {
                continue;
            }
            let delta = positions[i] - positions[j];
            // Two directed plane fits evaluated at the two existing vertices.
            // A small edge penalty discourages long, skinny planar triangles.
            let deviation = |ring: &[usize]| {
                ring.iter()
                    .map(|&f| normals[f].dot(delta).abs())
                    .fold(0., f32::max)
            };
            let a = deviation(fs);
            let b = deviation(&incident[j]);
            let (src, dst) = if a <= b { (i, j) } else { (j, i) };
            list.push(Candidate {
                src: src as u32,
                dst: dst as u32,
                cost: a.min(b) + 0.025 * delta.length(),
            });
        }
    }
    list.sort_unstable_by(|a, b| {
        a.cost
            .total_cmp(&b.cost)
            .then_with(|| (a.src, a.dst).cmp(&(b.src, b.dst)))
    });
    list
}

struct Work<'a> {
    positions: &'a [Vec3],
    faces: &'a mut Vec<Face>,
    incident: Vec<Vec<usize>>,
    normals: Vec<Vec3>,
    // At most one move per endpoint per pass. A neighboring collapse can
    // still alter a ring, so validate against *current* faces before commit.
    used: Vec<bool>,
}

impl Work<'_> {
    fn cost(&self, src: u32, dst: u32) -> Option<f32> {
        let left = &self.incident[src as usize];
        let right = &self.incident[dst as usize];
        if left.len() < 3 || right.len() < 3 || left.len() + right.len() > MAX_RING + 4 {
            return None;
        }
        let mut neighbors = [0; MAX_RING];
        for (i, &f) in right.iter().enumerate() {
            neighbors[i] = others(self.faces[f], dst)[0];
        }
        let neighbors = &neighbors[..right.len()];
        let delta = self.positions[src as usize] - self.positions[dst as usize];
        let length = delta.length();
        let mut error = 0.0f32;
        let mut shared_faces = 0;
        let mut shared_neighbors = 0;
        for &f in left {
            let [a, b] = others(self.faces[f], src);
            let common = neighbors.contains(&a);
            shared_neighbors += usize::from(common);
            error = error.max(self.normals[f].dot(delta).abs());
            if a == dst || b == dst {
                shared_faces += 1;
            } else {
                if common
                    && neighbors.contains(&b)
                    && right
                        .iter()
                        .any(|&r| self.faces[r].contains(&a) && self.faces[r].contains(&b))
                {
                    // Tetrahedron link: would leave two coincident faces.
                    return None;
                }
                let after = normal([dst, a, b], self.positions);
                if after.dot(self.normals[f]) < 0.55 {
                    return None;
                }
            }
        }
        // The intersection of the links must be exactly the opposite pair.
        (shared_faces == 2 && shared_neighbors == 2).then_some(error + length * 0.025)
    }

    fn contract(&mut self, src: u32, dst: u32) {
        self.used[src as usize] = true;
        self.used[dst as usize] = true;
        let faces = std::mem::take(&mut self.incident[src as usize]);
        for i in faces {
            let [a, b] = others(self.faces[i], src);
            if a == dst || b == dst {
                self.faces[i] = DEAD;
                for v in [a, b] {
                    self.incident[v as usize].retain(|&j| j != i);
                }
            } else {
                self.faces[i] = [dst, a, b];
                self.normals[i] = normal(self.faces[i], self.positions);
                self.incident[dst as usize].push(i);
            }
        }
    }
}

// The returned error is a monotone, world-space plane-deviation estimate,
// not a measured Hausdorff bound. Per-pass maxima accumulate up the tree.
pub(super) fn reduce(faces: &mut Vec<Face>, positions: &[Vec3], target: usize) -> f32 {
    let mut work = Work {
        incident: vec![Vec::new(); positions.len()],
        positions,
        normals: faces.iter().map(|&f| normal(f, positions)).collect(),
        used: vec![false; positions.len()],
        faces,
    };
    for (i, f) in work.faces.iter().enumerate() {
        for &v in f {
            work.incident[v as usize].push(i);
        }
    }
    let mut remaining = work.faces.len();
    let mut error = 0.0;
    for _ in 0..4 {
        let before = remaining;
        let mut max_change = 0.0f32;
        let list = candidates(positions, work.faces, &work.incident, &work.normals);
        work.used.fill(false);
        for c in list {
            if remaining <= target {
                break;
            }
            if work.used[c.src as usize] || work.used[c.dst as usize] {
                continue;
            }
            if let Some(cost) = work.cost(c.src, c.dst) {
                work.contract(c.src, c.dst);
                max_change = max_change.max(cost);
                remaining -= 2;
            }
        }
        error += max_change;
        if remaining <= target || remaining == before {
            break;
        }
    }
    work.faces.retain(|f| *f != DEAD);
    error
}
