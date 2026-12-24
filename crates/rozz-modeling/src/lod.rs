//! Deterministic disjoint one-ring edge collapses. Protect the entire boundary
//! and both ends of a >=60 degree crease; abort rather than returning a partial LOD.
use super::{
    error,
    topology::{area, Topology},
    Result,
};
use glam::Vec3;
use std::collections::BTreeSet;

pub struct Lod {
    pub positions: Vec<Vec3>,
    pub indices: Vec<u32>,
}
const MAX_PASSES: usize = 32;
pub fn simplify(p: &[Vec3], ix: &[u32], target: usize) -> Result<Lod> {
    let mut t = Topology::new(p, ix)?;
    if target == 0 || target >= t.faces.len() {
        return Err(error(
            "lod_target",
            "target_triangles",
            "target must be smaller than the source and greater than zero",
        ));
    }
    let mut p = p.to_vec();
    let mut work = 0usize;
    for _ in 0..MAX_PASSES {
        let mut locked = vec![false; p.len()];
        let mut candidates = Vec::new();
        for (&(a, b), sides) in &t.edges {
            if let [(f, _), (g, _)] = sides[..] {
                if t.area[f].normalize().dot(t.area[g].normalize()) > 0.5 {
                    let length =
                        (p[a as usize].as_dvec3() - p[b as usize].as_dvec3()).length_squared();
                    candidates.push((length, a, b));
                    continue;
                }
            }
            locked[a as usize] = true;
            locked[b as usize] = true;
        }
        candidates.sort_unstable_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| (a.1, a.2).cmp(&(b.1, b.2)))
        });
        let mut used = vec![false; p.len()];
        let mut map = (0..p.len() as u32).collect::<Vec<_>>();
        let mut remaining = t.faces.len();
        for (_, a, b) in candidates {
            let (ai, bi) = (a as usize, b as usize);
            if t.near[ai].len() > 64 || t.near[bi].len() > 64 {
                continue;
            }
            work += 1 + t.near[ai].len() + t.near[bi].len();
            if work > 4_000_000 {
                return Err(error(
                    "lod_unreachable",
                    "target_triangles",
                    "LOD candidate work cap reached; no mesh returned",
                ));
            }
            if locked[ai]
                || locked[bi]
                || used[ai]
                || used[bi]
                || t.near[ai]
                    .iter()
                    .chain(&t.near[bi])
                    .any(|&v| used[v as usize])
            {
                continue;
            }
            if t.near[ai]
                .iter()
                .filter(|v| t.near[bi].binary_search(v).is_ok())
                .count()
                != 2
            {
                continue;
            }
            let q = ((p[ai].as_dvec3() + p[bi].as_dvec3()) * 0.5).as_vec3();
            let mut changed = BTreeSet::new();
            let mut ok = true;
            for &f in t.incident[ai].iter().chain(&t.incident[bi]) {
                let face = t.faces[f];
                if face.contains(&a) && face.contains(&b) {
                    continue;
                }
                let mut k = face.map(|v| if v == b { a } else { v });
                k.sort_unstable();
                let n = area(face.map(|v| if v == a || v == b { q } else { p[v as usize] }));
                if !changed.insert(k) || n.length_squared() < 1e-24 || n.dot(t.area[f]) <= 0. {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            p[ai] = q;
            map[bi] = a;
            for &v in t.near[ai].iter().chain(&t.near[bi]) {
                used[v as usize] = true;
            }
            used[ai] = true;
            used[bi] = true;
            remaining -= 2;
            if remaining <= target {
                break;
            }
        }
        if remaining == t.faces.len() {
            break;
        }
        let mut remapped = vec![u32::MAX; p.len()];
        let mut next = Vec::new();
        let mut next_ix = Vec::with_capacity(3 * remaining);
        for f in &t.faces {
            let face = f.map(|v| map[v as usize]);
            let [a, b, c] = face;
            if a == b || b == c || c == a {
                continue;
            }
            for v in face {
                let m = &mut remapped[v as usize];
                if *m == u32::MAX {
                    *m = next.len() as u32;
                    next.push(p[v as usize]);
                }
                next_ix.push(*m);
            }
        }
        p = next;
        let indices = next_ix;
        t = Topology::new(&p, &indices)?;
        if t.faces.len() <= target {
            return Ok(Lod {
                positions: p,
                indices,
            });
        }
    }
    Err(error(
        "lod_unreachable",
        "target_triangles",
        "protected edges, topology, or 32-pass cap prevent this target; no mesh returned",
    ))
}
