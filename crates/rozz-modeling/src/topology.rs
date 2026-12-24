//! Build oriented edge incidence, neighbours and corner fans once per mesh/LOD pass.
use super::{error, Result};
use glam::{DVec3, Vec3};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) const MAX_VERTS: usize = 49_152;
pub(crate) const MAX_FACES: usize = 16_384;
pub(crate) type Edge = (u32, u32);
pub(crate) fn key(a: u32, b: u32) -> Edge {
    (a.min(b), a.max(b))
}
pub(crate) fn area([a, b, c]: [Vec3; 3]) -> DVec3 {
    let [a, b, c] = [a, b, c].map(|v| v.as_dvec3());
    (b - a).cross(c - a)
}
pub(crate) fn complete(p: &[Vec3], ix: &[u32]) -> Result<()> {
    let bad = |msg| error("modeling_topology", "geometry", msg);
    if p.len() > MAX_VERTS || ix.len() > 3 * MAX_FACES {
        return Err(error(
            "modeling_budget",
            "geometry",
            "maximum 49152 vertices / 16384 triangles",
        ));
    }
    if p.len() < 3
        || ix.is_empty()
        || !ix.len().is_multiple_of(3)
        || p.len() > ix.len()
        || p.iter()
            .any(|v| !v.is_finite() || v.abs().max_element() > 8192.)
        || ix.iter().any(|&i| i as usize >= p.len())
    {
        return Err(bad(
            "expected finite bounded vertices and complete in-range indices",
        ));
    }
    Ok(())
}
pub(crate) struct Fans(Vec<usize>);
impl Fans {
    pub fn new(count: usize) -> Self {
        Self((0..count).collect())
    }
    pub fn root(&mut self, mut a: usize) -> usize {
        while a != self.0[a] {
            self.0[a] = self.0[self.0[a]];
            a = self.0[a]
        }
        a
    }
    pub fn join(&mut self, a: usize, b: usize) {
        let a = self.root(a);
        let b = self.root(b);
        if a != b {
            self.0[b] = a;
        }
    }
}
pub(crate) struct Topology {
    pub faces: Vec<[u32; 3]>,
    pub area: Vec<DVec3>,
    pub edges: BTreeMap<Edge, Vec<(usize, bool)>>,
    pub near: Vec<Vec<u32>>,
    pub incident: Vec<Vec<usize>>,
}
impl Topology {
    pub fn new(p: &[Vec3], ix: &[u32]) -> Result<Self> {
        complete(p, ix)?;
        let bad = |msg| error("modeling_topology", "geometry", msg);
        let mut distinct = BTreeSet::new();
        if p.iter()
            .any(|v| !distinct.insert(v.to_array().map(|x| if x == 0. { 0 } else { x.to_bits() })))
        {
            return Err(bad(
                "coincident split source rows are not welded implicitly",
            ));
        }
        let faces = ix.as_chunks::<3>().0.to_vec();
        let mut area_vec = Vec::with_capacity(faces.len());
        let mut edges = BTreeMap::<Edge, Vec<(usize, bool)>>::new();
        let mut seen = BTreeSet::new();
        let mut near = vec![Vec::<u32>::new(); p.len()];
        let mut incident = vec![Vec::<usize>::new(); p.len()];
        for (f, face) in faces.iter().enumerate() {
            let ar = area(face.map(|i| p[i as usize]));
            let mut sorted = *face;
            sorted.sort_unstable();
            if !seen.insert(sorted) || ar.length_squared() < 1e-24 {
                return Err(bad("duplicate or degenerate triangle"));
            }
            area_vec.push(ar);
            for (i, &a) in face.iter().enumerate() {
                let b = face[(i + 1) % 3];
                incident[a as usize].push(f);
                let e = edges.entry(key(a, b)).or_default();
                if e.len() >= 2 || e.first().is_some_and(|&(_, dir)| dir == (a < b)) {
                    return Err(bad("edge is nonmanifold or inconsistently wound"));
                }
                e.push((f, a < b));
            }
        }
        let mut fans = Fans::new(ix.len());
        for (&(a, b), sides) in &edges {
            near[a as usize].push(b);
            near[b as usize].push(a);
            if let [(f, _), (g, _)] = sides[..] {
                for v in [a, b] {
                    let corner = |face: usize| {
                        3 * face
                            + faces[face]
                                .iter()
                                .position(|&i| i == v)
                                .expect("edge endpoint")
                    };
                    fans.join(corner(f), corner(g));
                }
            }
        }
        for (v, ring) in incident.iter().enumerate() {
            let mut fan = None;
            if ring.is_empty() {
                return Err(bad("unreferenced vertex"));
            }
            for &f in ring {
                let c = 3 * f
                    + faces[f]
                        .iter()
                        .position(|&i| i as usize == v)
                        .expect("incident vertex");
                let r = fans.root(c);
                if fan.replace(r).is_some_and(|t| t != r) {
                    return Err(bad("disconnected vertex fan"));
                }
            }
        }
        for n in &mut near {
            n.sort_unstable();
        }
        Ok(Self {
            faces,
            area: area_vec,
            edges,
            near,
            incident,
        })
    }
}
