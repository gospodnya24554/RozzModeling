use super::{
    simplify, valid, Node, Result, ENTRY, LEAF, MAGIC, MAX_TRIANGLES, MAX_VERTICES, PAGE_MAX,
};
use glam::Vec3;
use serde::Serialize;
use std::{fs::File, io::Write, path::Path};

#[derive(Debug, Serialize)]
pub struct PackStats {
    pub source_vertices: usize,
    pub source_triangles: usize,
    pub clusters: usize,
    pub pages: usize,
    pub leaf_pages: usize,
    pub coarsest_triangles: usize,
    pub file_bytes: u64,
}

struct Builder<'a> {
    file: &'a mut File,
    positions: &'a [Vec3],
    normals: Vec<Vec3>,
    // A dense lookup avoids hashing every index at every node. Reset only
    // the entries touched by this one page.
    local: Vec<u32>,
    nodes: Vec<Node>,
    offset: u64,
    pages: usize,
    leaves: usize,
}

type Tri = [u32; 3];

struct Branch {
    id: usize,
    coarsest: usize,
    triangles: Vec<Tri>,
}

impl Builder<'_> {
    fn append(
        &mut self,
        triangles: &[Tri],
        node: &mut Node,
        simplify_to: Option<usize>,
    ) -> Result<Vec<Tri>> {
        let mut ids = Vec::new();
        let mut local_faces = Vec::with_capacity(triangles.len());
        for tri in triangles {
            local_faces.push(tri.map(|v| {
                let slot = &mut self.local[v as usize];
                if *slot == u32::MAX {
                    *slot = ids.len() as u32;
                    ids.push(v);
                }
                *slot
            }));
        }
        for &v in &ids {
            self.local[v as usize] = u32::MAX;
        }
        if let Some(target) = simplify_to {
            let xyz: Vec<_> = ids.iter().map(|&v| self.positions[v as usize]).collect();
            let delta = simplify::reduce(&mut local_faces, &xyz, target);
            // A zero tolerance always requests the original leaf cuts.
            node.error += delta.max(f32::EPSILON * (node.hi - node.lo).length());
            if local_faces.len() > PAGE_MAX {
                // A disconnected or entirely locked mesh might not simplify.
                // Keep its exact descendant cut rather than truncate faces.
                return Ok(Vec::new());
            }
        }
        let mut remap = vec![u16::MAX; ids.len()];
        let mut global = Vec::with_capacity(local_faces.len());
        let mut vertices = Vec::with_capacity(ids.len() * 18);
        let mut indices = Vec::with_capacity(local_faces.len() * 6);
        for f in &local_faces {
            global.push(f.map(|i| {
                let slot = &mut remap[i as usize];
                let v = ids[i as usize];
                if *slot == u16::MAX {
                    *slot = node.vertices as u16;
                    node.vertices += 1;
                    for p in self.positions[v as usize].to_array() {
                        vertices.extend_from_slice(&p.to_le_bytes());
                    }
                    // Original area-weighted normals are shared bit for bit
                    // by all pages containing this vertex, including seams.
                    for x in self.normals[v as usize].to_array() {
                        vertices.extend_from_slice(&((x * 32767.).round() as i16).to_le_bytes());
                    }
                }
                indices.extend_from_slice(&slot.to_le_bytes());
                v
            }));
        }
        vertices.extend(indices);
        node.triangles = global.len();
        node.offset = self.offset;
        node.crc = crc32fast::hash(&vertices);
        self.file.write_all(&vertices).map_err(super::io_err)?;
        self.offset += vertices.len() as u64;
        self.pages += 1;
        Ok(global)
    }

    fn build(&mut self, triangles: &mut [Tri]) -> Result<Branch> {
        let mut node = Node {
            children: None,
            lo: Vec3::splat(f32::INFINITY),
            hi: Vec3::splat(f32::NEG_INFINITY),
            vertices: 0,
            triangles: 0,
            error: 0.,
            offset: 0,
            crc: 0,
        };
        let mut coarsest = 0;
        let output = if triangles.len() <= LEAF {
            self.leaves += 1;
            for &v in triangles.iter().flatten() {
                let p = self.positions[v as usize];
                node.lo = node.lo.min(p);
                node.hi = node.hi.max(p);
            }
            self.append(triangles, &mut node, None)?
        } else {
            // Median split gives a bounded depth even for coincident faces.
            // Repeated sums are cheaper than keeping another full-size mesh.
            let positions = self.positions;
            let center = |f: &Tri| {
                positions[f[0] as usize] + positions[f[1] as usize] + positions[f[2] as usize]
            };
            let mut lo = center(&triangles[0]);
            let mut hi = lo;
            for f in &*triangles {
                let p = center(f);
                lo = lo.min(p);
                hi = hi.max(p);
            }
            let axis = (hi - lo).max_position();
            let mid = triangles.len() / 2;
            triangles.select_nth_unstable_by(mid, |a, b| {
                center(a)[axis]
                    .total_cmp(&center(b)[axis])
                    .then_with(|| a.cmp(b))
            });
            let (left, right) = triangles.split_at_mut(mid);
            let mut a = self.build(left)?;
            let b = self.build(right)?;
            let [na, nb] = [self.nodes[a.id], self.nodes[b.id]];
            node.children = Some([a.id, b.id]);
            node.lo = na.lo.min(nb.lo);
            node.hi = na.hi.max(nb.hi);
            node.error = na.error.max(nb.error);
            coarsest = a.coarsest + b.coarsest;
            if a.triangles.is_empty() || b.triangles.is_empty() {
                Vec::new()
            } else {
                a.triangles.extend(b.triangles);
                let target = (a.triangles.len() / 2).max(LEAF / 2);
                self.append(&a.triangles, &mut node, Some(target))?
            }
        };
        let id = self.nodes.len();
        self.nodes.push(node);
        Ok(Branch {
            id,
            coarsest: if output.is_empty() {
                coarsest
            } else {
                output.len()
            },
            triangles: output,
        })
    }

    fn finish(&mut self) -> Result<()> {
        let mut records = Vec::with_capacity(self.nodes.len() * ENTRY);
        for n in &self.nodes {
            for word in [
                u32::from(n.children.is_some()),
                n.vertices as u32,
                n.triangles as u32,
                n.crc,
            ] {
                records.extend_from_slice(&word.to_le_bytes());
            }
            for v in
                n.lo.to_array()
                    .into_iter()
                    .chain(n.hi.to_array())
                    .chain([n.error])
            {
                records.extend_from_slice(&v.to_le_bytes());
            }
        }
        let crc = crc32fast::hash(&records);
        records.extend_from_slice(&(self.nodes.len() as u32).to_le_bytes());
        records.extend_from_slice(&crc.to_le_bytes());
        self.file.write_all(&records).map_err(super::io_err)?;
        self.offset += records.len() as u64;
        Ok(())
    }
}

pub fn pack(path: &Path, positions: &[Vec3], indices: &[u32]) -> Result<PackStats> {
    if !(3..=MAX_VERTICES).contains(&positions.len())
        || !(3..=MAX_TRIANGLES * 3).contains(&indices.len())
        || !indices.len().is_multiple_of(3)
        || positions.iter().any(|&p| !valid(p))
        || indices.iter().any(|&v| v as usize >= positions.len())
    {
        return Err("invalid virtual geometry input, index or size".into());
    }
    let mut triangles = indices.as_chunks::<3>().0.to_vec();
    let mut normals = vec![Vec3::ZERO; positions.len()];
    for f in &triangles {
        let [a, b, c] = f.map(|v| positions[v as usize]);
        let n = (b - a).cross(c - a);
        for &v in f {
            normals[v as usize] += n;
        }
    }
    for n in &mut normals {
        *n = n.try_normalize().unwrap_or(Vec3::Y);
    }
    let mut stats = PackStats {
        source_vertices: positions.len(),
        source_triangles: triangles.len(),
        clusters: 0,
        pages: 0,
        leaf_pages: 0,
        coarsest_triangles: 0,
        file_bytes: 0,
    };
    crate::output::write_atomic_mode(path, true, |file| {
        file.write_all(MAGIC)?;
        let mut b = Builder {
            file,
            positions,
            normals,
            local: vec![u32::MAX; positions.len()],
            nodes: Vec::new(),
            offset: MAGIC.len() as u64,
            pages: 0,
            leaves: 0,
        };
        stats.coarsest_triangles = b.build(&mut triangles)?.coarsest;
        b.finish()?;
        stats.clusters = b.nodes.len();
        stats.pages = b.pages;
        stats.leaf_pages = b.leaves;
        stats.file_bytes = b.offset;
        Ok(())
    })
    .map_err(|e| e.to_string())?;
    Ok(stats)
}
