//! Static virtual geometry. A postorder binary cluster tree indexes a set of
//! independently decodable pages. Only the directory and an LRU of decoded
//! pages stay on the CPU. The output cut can mix parent and child LODs in
//! different subtrees, but never draws a node and its descendant together.
//!
//! RZVG0001 (little endian): magic, page payloads, postorder records, then
//! u32 record count and directory CRC32. Records contain u32 flags, vertex
//! and triangle counts, payload CRC32, low/high XYZ bounds and f32 error.
//! Pages contain f32 XYZ, signed-normalized i16 XYZ normals and u16 indices.
//! Zero-sized branches have no proxy and must be visited, e.g. for soups.
use glam::{Mat4, Vec3};
use serde::Serialize;
use std::{
    collections::BinaryHeap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
    sync::Arc,
};

#[path = "virtual_geo/pack.rs"]
mod builder;
#[path = "virtual_geo/simplify.rs"]
mod simplify;
pub use builder::pack;

type Result<T> = std::result::Result<T, String>;
const MAGIC: &[u8; 8] = b"RZVG0001";
const LEAF: usize = 2048;
const PAGE_MAX: usize = 8192;
const MAX_VERTICES: usize = 4_194_304;
const MAX_TRIANGLES: usize = 8_388_608;
const MAX_NODES: usize = 2 * MAX_TRIANGLES / LEAF - 1;
const ENTRY: usize = 44;
const MIB: usize = 1024 * 1024;

fn valid(p: Vec3) -> bool {
    p.is_finite() && p.abs().max_element() <= 1.0e8
}

#[derive(Clone, Copy)]
struct Node {
    lo: Vec3,
    hi: Vec3,
    children: Option<[usize; 2]>,
    vertices: usize,
    triangles: usize,
    error: f32,
    offset: u64,
    crc: u32,
}
impl Node {
    fn packed_bytes(self) -> usize {
        self.vertices * 18 + self.triangles * 6
    }
    fn bytes(self) -> usize {
        self.vertices * 24 + self.triangles * 12
    }
    fn contains(self, p: Vec3) -> bool {
        p.cmpge(self.lo).all() && p.cmple(self.hi).all()
    }
}

pub struct Page {
    #[cfg_attr(
        not(all(
            feature = "desktop",
            feature = "gpu",
            any(windows, target_os = "linux")
        )),
        allow(dead_code)
    )]
    pub id: u32,
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub indices: Vec<u32>,
}

#[derive(Default, Debug, Serialize)]
pub struct FrameStats {
    pub triangles: usize,
    pub pages: usize,
    pub culled_nodes: usize,
    pub blocked_splits: usize,
    pub max_error_px: f32,
    pub bytes_read: usize,
    pub cache_hits: usize,
    pub evictions: usize,
    pub resident_bytes: usize,
    pub selected_bytes: usize,
}

pub struct Frame {
    pub pages: Vec<Arc<Page>>,
    pub stats: FrameStats,
}

struct Cached {
    page: Arc<Page>,
    stamp: u64,
}

pub struct Pager {
    file: File,
    nodes: Vec<Node>,
    cache: Vec<Option<Cached>>,
    clock: u64,
    used: usize,
    budget: usize,
}

fn io_err(e: std::io::Error) -> String {
    format!("virtual geometry IO: {e}")
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn vector(bytes: &[u8], offset: usize) -> Vec3 {
    Vec3::from_array([0, 4, 8].map(|i| f32::from_bits(word(bytes, offset + i))))
}

// Reconstruct links, offsets and depths instead of accepting arbitrary
// references or recursion from a file. Loading the directory requires no
// geometry pages, even if the source is much bigger than the cache.
fn directory(file: &mut File) -> Result<Vec<Node>> {
    let len = file.metadata().map_err(io_err)?.len();
    let mut tag = [0; 8];
    file.read_exact(&mut tag).map_err(io_err)?;
    if &tag != MAGIC {
        return Err("unsupported virtual geometry file".into());
    }
    file.seek(SeekFrom::End(-8)).map_err(io_err)?;
    file.read_exact(&mut tag).map_err(io_err)?;
    let count = word(&tag, 0) as usize;
    if !(1..=MAX_NODES).contains(&count) || len < (count * ENTRY + 16) as u64 {
        return Err("invalid cluster count or file length".into());
    }
    let start = len - (count * ENTRY + 8) as u64;
    let mut records = vec![0; count * ENTRY];
    file.seek(SeekFrom::Start(start)).map_err(io_err)?;
    file.read_exact(&mut records).map_err(io_err)?;
    if crc32fast::hash(&records) != word(&tag, 4) {
        return Err("cluster directory checksum mismatch".into());
    }
    let mut offset = 8u64;
    let mut roots: Vec<(usize, usize)> = Vec::new();
    let mut nodes: Vec<Node> = Vec::with_capacity(count);
    for r in records.as_chunks::<ENTRY>().0 {
        let mut n = Node {
            vertices: word(r, 4) as usize,
            triangles: word(r, 8) as usize,
            crc: word(r, 12),
            lo: vector(r, 16),
            hi: vector(r, 28),
            error: f32::from_bits(word(r, 40)),
            children: None,
            offset,
        };
        if !valid(n.lo)
            || !valid(n.hi)
            || !n.lo.cmple(n.hi).all()
            || !(0.0..=1.0e12).contains(&n.error)
            || n.triangles > PAGE_MAX
            || n.vertices > n.triangles * 3
            || (n.triangles != 0 && n.vertices < 3)
        {
            return Err("invalid cluster bounds or page size".into());
        }
        let depth = match word(r, 0) {
            0 if (1..=LEAF).contains(&n.triangles) && n.error == 0.0 => 0,
            1 if roots.len() >= 2 => {
                let (b, db) = roots.pop().unwrap();
                let (a, da) = roots.pop().unwrap();
                for child in [nodes[a], nodes[b]] {
                    if !n.contains(child.lo)
                        || !n.contains(child.hi)
                        || child.error > n.error
                        || da.max(db) >= 12
                        || (n.triangles > 0 && child.triangles == 0)
                    {
                        return Err("invalid cluster hierarchy".into());
                    }
                }
                n.children = Some([a, b]);
                da.max(db) + 1
            }
            _ => return Err("invalid cluster node".into()),
        };
        offset += n.packed_bytes() as u64;
        roots.push((nodes.len(), depth));
        nodes.push(n);
    }
    if roots.len() != 1 || offset != start {
        return Err("incomplete or inconsistent cluster tree".into());
    }
    Ok(nodes)
}

fn decode(file: &mut File, id: usize, n: Node) -> Result<Page> {
    let mut payload = vec![0u8; n.packed_bytes()];
    file.seek(SeekFrom::Start(n.offset)).map_err(io_err)?;
    file.read_exact(&mut payload).map_err(io_err)?;
    if crc32fast::hash(&payload) != n.crc {
        return Err(format!("cluster {id} checksum mismatch"));
    }
    let mut page = Page {
        id: id as u32,
        positions: Vec::with_capacity(n.vertices),
        normals: Vec::with_capacity(n.vertices),
        indices: Vec::with_capacity(n.triangles * 3),
    };
    let (verts, indices) = payload.split_at(n.vertices * 18);
    for v in verts.as_chunks::<18>().0 {
        let p = vector(v, 0);
        let normal = Vec3::from_array(
            [12, 14, 16].map(|i| i16::from_le_bytes([v[i], v[i + 1]]) as f32 / 32767.0),
        );
        if !n.contains(p) || !(0.999..=1.001).contains(&normal.length_squared()) {
            return Err(format!("invalid cluster {id} vertex"));
        }
        page.positions.push(p);
        page.normals.push(normal.normalize());
    }
    for i in indices.as_chunks::<2>().0 {
        let index = u16::from_le_bytes([i[0], i[1]]) as u32;
        if index as usize >= n.vertices {
            return Err(format!("invalid cluster {id} index"));
        }
        page.indices.push(index);
    }
    Ok(page)
}

// Plane / positive support point test for WebGPU clip space -w..w, -w..w, 0..w.
fn visible(n: Node, vp: Mat4) -> bool {
    let [x, y, z, w] = vp
        .transpose()
        .to_cols_array_2d()
        .map(glam::Vec4::from_array);
    [w + x, w - x, w + y, w - y, z, w - z].iter().all(|p| {
        let dir = p.truncate();
        let support = Vec3::select(dir.cmpge(Vec3::ZERO), n.hi, n.lo);
        dir.dot(support) + p.w >= 0.0
    })
}

impl Pager {
    pub fn open(path: &Path, budget_bytes: usize) -> Result<Self> {
        if !(MIB..=512 * MIB).contains(&budget_bytes) {
            return Err("virtual geometry cache must be 1..512 MiB".into());
        }
        if !path.is_file() {
            return Err("expected a regular virtual geometry file".into());
        }
        let mut file = File::open(path).map_err(io_err)?;
        let nodes = directory(&mut file)?;
        Ok(Self {
            file,
            cache: (0..nodes.len()).map(|_| None).collect(),
            nodes,
            clock: 0,
            used: 0,
            budget: budget_bytes,
        })
    }

    pub fn bounds(&self) -> (Vec3, f32) {
        let n = self.nodes.last().unwrap();
        ((n.hi + n.lo) * 0.5, (n.hi - n.lo).length() * 0.5)
    }

    pub fn frame(
        &mut self,
        view_projection: Mat4,
        eye: Vec3,
        focal_px: f32,
        error_px: f32,
    ) -> Result<Frame> {
        if !view_projection.is_finite()
            || !eye.is_finite()
            || !(0.001..=1.0e8).contains(&focal_px)
            || !(0.0..=1.0e8).contains(&error_px)
        {
            return Err("invalid virtual geometry camera or tolerance".into());
        }
        let mut stats = FrameStats::default();
        let nodes = &self.nodes;
        let error = |n: Node| {
            let distance = eye.distance(eye.clamp(n.lo, n.hi));
            n.error * focal_px / distance.max(1.0e-6)
        };
        // Build a coarsest *complete* cut first. Never drop a visible patch
        // merely to satisfy the budget. Refine in descending pixel error.
        let mut selected = vec![false; nodes.len()];
        let mut heap = BinaryHeap::new();
        let mut pending = vec![nodes.len() - 1];
        while let Some(id) = pending.pop() {
            let n = nodes[id];
            if !visible(n, view_projection) {
                stats.culled_nodes += 1;
            } else if n.triangles == 0 {
                pending.extend(n.children.unwrap());
            } else {
                heap.push((error(n).to_bits(), id));
                selected[id] = true;
                stats.selected_bytes += n.bytes();
            }
        }
        if stats.selected_bytes > self.budget {
            return Err(format!(
                "coarsest visible pages require {} bytes, cache has {}",
                stats.selected_bytes, self.budget
            ));
        }
        while let Some((bits, id)) = heap.pop() {
            let e = f32::from_bits(bits);
            if e <= error_px {
                break;
            }
            let n = nodes[id];
            let Some(children) = n.children else {
                continue;
            };
            let visible = children.map(|i| visible(nodes[i], view_projection));
            let mut size = stats.selected_bytes - n.bytes();
            for (child, show) in children.into_iter().zip(visible) {
                if show {
                    size += nodes[child].bytes();
                }
            }
            if size > self.budget {
                stats.blocked_splits += 1;
                continue;
            }
            stats.selected_bytes = size;
            selected[id] = false;
            for (child, show) in children.into_iter().zip(visible) {
                if show {
                    heap.push((error(nodes[child]).to_bits(), child));
                    selected[child] = true;
                } else {
                    stats.culled_nodes += 1;
                }
            }
        }
        // Pin *all* selected entries before admitting misses. An eviction
        // cannot force another read for a page already needed this frame.
        let mut old = Vec::new();
        let mut wanted = self.used;
        for (i, keep) in selected.iter().enumerate() {
            match (&self.cache[i], *keep) {
                (Some(c), false) => old.push((c.stamp, i)),
                (None, true) => wanted += nodes[i].bytes(),
                _ => {}
            }
        }
        if wanted > self.budget {
            old.sort_unstable();
            for (_, id) in old {
                self.cache[id] = None;
                stats.evictions += 1;
                wanted -= nodes[id].bytes();
                self.used -= nodes[id].bytes();
                if wanted <= self.budget {
                    break;
                }
            }
        }
        self.clock += 1;
        let mut pages = Vec::new();
        for (id, keep) in selected.into_iter().enumerate() {
            if !keep {
                continue;
            }
            let n = nodes[id];
            stats.max_error_px = stats.max_error_px.max(error(n));
            stats.triangles += n.triangles;
            if let Some(c) = &mut self.cache[id] {
                c.stamp = self.clock;
                stats.cache_hits += 1;
                pages.push(c.page.clone());
            } else {
                let page = Arc::new(decode(&mut self.file, id, n)?);
                stats.bytes_read += n.packed_bytes();
                self.used += n.bytes();
                self.cache[id] = Some(Cached {
                    page: page.clone(),
                    stamp: self.clock,
                });
                pages.push(page);
            }
        }
        stats.pages = pages.len();
        stats.resident_bytes = self.used;
        Ok(Frame { pages, stats })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{collections::HashMap, fs};
    fn camera() -> (Mat4, Vec3) {
        let e = Vec3::Z * 4.;
        (
            Mat4::perspective_rh(0.9, 1., 0.01, 100.) * Mat4::look_at_rh(e, Vec3::ZERO, Vec3::Y),
            e,
        )
    }
    fn closed(f: &Frame) {
        let mut edges = HashMap::new();
        for p in &f.pages {
            for t in p.indices.as_chunks::<3>().0 {
                let [a, b, c] = t.map(|i| p.positions[i as usize].to_array().map(f32::to_bits));
                for (u, v) in [(a, b), (b, c), (c, a)] {
                    let n = edges.entry((u.min(v), u.max(v))).or_insert((0, 0));
                    n.0 += 1;
                    n.1 += if u < v { 1 } else { -1 };
                }
            }
        }
        assert!(
            edges.values().all(|n| *n == (2, 0)),
            "unmatched cut boundary"
        );
    }
    #[test]
    fn lod_preserves_welds_reuses_pages_and_culls() {
        let path = std::env::temp_dir().join(format!("geo-{}-lod.rzvg", std::process::id()));
        let (p, i) = crate::dense_sculpt::sphere_mesh(112).unwrap();
        let stats = pack(&path, &p, &i).unwrap();
        assert!(stats.leaf_pages > 1 && stats.coarsest_triangles < stats.source_triangles);
        assert!(pack(&path, &p, &i).is_err());
        let mut pager = Pager::open(&path, 4 * MIB).unwrap();
        let (vp, eye) = camera();
        let detail = pager.frame(vp, eye, 720., 0.).unwrap();
        assert_eq!(detail.stats.triangles, i.len() / 3);
        closed(&detail);
        let again = pager.frame(vp, eye, 720., 0.).unwrap();
        assert_eq!(again.stats.bytes_read, 0);
        assert_eq!(again.stats.cache_hits, stats.leaf_pages);
        for tolerance in [6., 12., 32., 1e5] {
            let frame = pager.frame(vp, eye, 720., tolerance).unwrap();
            assert!(frame.stats.resident_bytes <= 4 * MIB);
            assert!(frame.stats.max_error_px <= tolerance);
            closed(&frame);
        }
        let off = vp * Mat4::from_translation(Vec3::X * 100.);
        assert!(pager.frame(off, eye, 720., 0.).unwrap().pages.is_empty());
        drop(pager);
        fs::remove_file(path).unwrap();
    }
    #[test]
    fn budget_and_corrupt_payload() {
        let path = std::env::temp_dir().join(format!("geo-{}-crc.rzvg", std::process::id()));
        let (p, i) = crate::dense_sculpt::sphere_mesh(168).unwrap();
        pack(&path, &p, &i).unwrap();
        let mut pager = Pager::open(&path, MIB).unwrap();
        let (vp, eye) = camera();
        let f = pager.frame(vp, eye, 720., 0.).unwrap();
        assert!(f.stats.blocked_splits > 0 && f.stats.resident_bytes <= MIB);
        closed(&f);
        drop(pager);
        let mut data = fs::read(&path).unwrap();
        data[8] ^= 1;
        fs::write(&path, &data).unwrap();
        assert!(Pager::open(&path, 8 * MIB)
            .unwrap()
            .frame(vp, eye, 720., 0.)
            .is_err());
        let n = data.len();
        data[n - 1] ^= 1;
        fs::write(&path, &data).unwrap();
        assert!(Pager::open(&path, MIB).is_err());
        fs::remove_file(path).unwrap();
    }
}
