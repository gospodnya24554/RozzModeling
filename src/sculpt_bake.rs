//! Deterministic BVH normal + ray-traced AO baker for high-density sculpt meshes.
//! Projects millions of triangles onto compact seamless PBR maps (`normal`, `ao`,
//! `albedo` with crevice AO, and glTF `orm`) and optionally writes a lightweight
//! ready-to-render JSON scene with exact orthonormal tangents.
use crate::{error, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use glam::Vec3;
use serde_json::{json, Value};
use std::{
    f32::consts::{PI, TAU},
    fs::File,
    io::BufWriter,
    path::Path,
    time::Instant,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Projection {
    Sphere,
    Planar,
}

impl Projection {
    pub(crate) fn parse(s: &str) -> Result<Self> {
        match s {
            "sphere" => Ok(Self::Sphere),
            "planar" => Ok(Self::Planar),
            _ => Err(error(
                "usage",
                "--projection",
                "expected \"sphere\" or \"planar\"",
            )),
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Sphere => "sphere",
            Self::Planar => "planar",
        }
    }
}

pub(crate) struct BakeOptions {
    pub(crate) size: u32,
    pub(crate) projection: Projection,
    pub(crate) ao_samples: u32,
    pub(crate) ao_radius: Option<f32>,
    pub(crate) roughness: f32,
    pub(crate) metallic: f32,
    pub(crate) albedo: [u8; 3],
    pub(crate) normal_scale: f32,
    pub(crate) low_out: Option<std::path::PathBuf>,
    pub(crate) prefix: String,
}

#[derive(Clone, Copy)]
struct Aabb {
    min: Vec3,
    max: Vec3,
}

impl Aabb {
    const EMPTY: Self = Self {
        min: Vec3::splat(f32::INFINITY),
        max: Vec3::splat(f32::NEG_INFINITY),
    };

    #[inline]
    fn grow_point(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    #[inline]
    fn grow_box(&mut self, other: Self) {
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
    }

    #[inline]
    fn hit(&self, origin: Vec3, inv_dir: Vec3, t_max: f32) -> bool {
        let t0 = (self.min - origin) * inv_dir;
        let t1 = (self.max - origin) * inv_dir;
        let tmin = t0.min(t1).max_element().max(0.0);
        let tmax = t0.max(t1).min_element().min(t_max);
        tmax >= tmin
    }
}

struct Node {
    bounds: Aabb,
    /// `count == 0`: internal node, `first` = left child index (right = `first + 1`).
    /// `count > 0`: leaf node, triangles `order[first..first + count]`.
    first: u32,
    count: u32,
}

struct Hit {
    point: Vec3,
    normal: Vec3,
}

struct HighMesh {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    indices: Vec<u32>,
    order: Vec<u32>,
    nodes: Vec<Node>,
    bounds: Aabb,
}

impl HighMesh {
    fn new(positions: Vec<Vec3>, indices: Vec<u32>) -> Self {
        let tri_count = indices.len() / 3;
        let mut normals = vec![Vec3::ZERO; positions.len()];
        let mut bounds = Aabb::EMPTY;
        let mut tri_boxes = Vec::with_capacity(tri_count);
        let mut centroids = Vec::with_capacity(tri_count);
        for tri in indices.as_chunks::<3>().0 {
            let [ia, ib, ic] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
            let [a, b, c] = [positions[ia], positions[ib], positions[ic]];
            let n = (b - a).cross(c - a);
            normals[ia] += n;
            normals[ib] += n;
            normals[ic] += n;
            let mut bb = Aabb::EMPTY;
            bb.grow_point(a);
            bb.grow_point(b);
            bb.grow_point(c);
            bounds.grow_box(bb);
            tri_boxes.push(bb);
            centroids.push((a + b + c) * (1.0 / 3.0));
        }
        for n in &mut normals {
            *n = n.try_normalize().unwrap_or(Vec3::Z);
        }
        let mut order: Vec<u32> = (0..tri_count as u32).collect();
        let mut nodes = Vec::with_capacity((tri_count / 4).max(1));
        nodes.push(Node {
            bounds,
            first: 0,
            count: tri_count as u32,
        });
        Self::subdivide(0, &mut nodes, &mut order, &tri_boxes, &centroids);
        Self {
            positions,
            normals,
            indices,
            order,
            nodes,
            bounds,
        }
    }

    fn subdivide(
        node_idx: usize,
        nodes: &mut Vec<Node>,
        order: &mut [u32],
        tri_boxes: &[Aabb],
        centroids: &[Vec3],
    ) {
        let (first, count) = (
            nodes[node_idx].first as usize,
            nodes[node_idx].count as usize,
        );
        if count <= 8 {
            return;
        }
        let mut cbox = Aabb::EMPTY;
        for &ti in &order[first..first + count] {
            cbox.grow_point(centroids[ti as usize]);
        }
        let extent = cbox.max - cbox.min;
        let axis = if extent.x >= extent.y && extent.x >= extent.z {
            0
        } else if extent.y >= extent.z {
            1
        } else {
            2
        };
        if extent[axis] <= 1e-7 {
            return;
        }
        let mid = count / 2;
        let slice = &mut order[first..first + count];
        slice.select_nth_unstable_by(mid, |&a, &b| {
            centroids[a as usize][axis].total_cmp(&centroids[b as usize][axis])
        });
        let mut left_bb = Aabb::EMPTY;
        for &ti in &slice[..mid] {
            left_bb.grow_box(tri_boxes[ti as usize]);
        }
        let mut right_bb = Aabb::EMPTY;
        for &ti in &slice[mid..] {
            right_bb.grow_box(tri_boxes[ti as usize]);
        }
        let left_idx = nodes.len();
        nodes.push(Node {
            bounds: left_bb,
            first: first as u32,
            count: mid as u32,
        });
        nodes.push(Node {
            bounds: right_bb,
            first: (first + mid) as u32,
            count: (count - mid) as u32,
        });
        nodes[node_idx].first = left_idx as u32;
        nodes[node_idx].count = 0;
        Self::subdivide(left_idx, nodes, order, tri_boxes, centroids);
        Self::subdivide(left_idx + 1, nodes, order, tri_boxes, centroids);
    }

    #[inline]
    fn intersect_tri(
        &self,
        tri_idx: u32,
        origin: Vec3,
        dir: Vec3,
        t_max: f32,
    ) -> Option<(f32, f32, f32)> {
        let base = tri_idx as usize * 3;
        let [a, b, c] = [
            self.positions[self.indices[base] as usize],
            self.positions[self.indices[base + 1] as usize],
            self.positions[self.indices[base + 2] as usize],
        ];
        let e1 = b - a;
        let e2 = c - a;
        let h = dir.cross(e2);
        let det = e1.dot(h);
        if det.abs() < 1e-10 {
            return None;
        }
        let inv = 1.0 / det;
        let s = origin - a;
        let u = inv * s.dot(h);
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        let q = s.cross(e1);
        let v = inv * dir.dot(q);
        if v < 0.0 || u + v > 1.0 {
            return None;
        }
        let t = inv * e2.dot(q);
        if t > 1e-6 && t < t_max {
            Some((t, u, v))
        } else {
            None
        }
    }

    fn closest(&self, origin: Vec3, dir: Vec3, mut t_max: f32) -> Option<Hit> {
        let inv_dir = Vec3::new(
            if dir.x.abs() > 1e-12 {
                1.0 / dir.x
            } else {
                f32::INFINITY
            },
            if dir.y.abs() > 1e-12 {
                1.0 / dir.y
            } else {
                f32::INFINITY
            },
            if dir.z.abs() > 1e-12 {
                1.0 / dir.z
            } else {
                f32::INFINITY
            },
        );
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = 0;
        let mut best: Option<(u32, f32, f32)> = None;
        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if !node.bounds.hit(origin, inv_dir, t_max) {
                continue;
            }
            if node.count == 0 {
                if sp + 2 < stack.len() {
                    stack[sp] = node.first;
                    stack[sp + 1] = node.first + 1;
                    sp += 2;
                }
            } else {
                let first = node.first as usize;
                let end = first + node.count as usize;
                for &ti in &self.order[first..end] {
                    if let Some((t, u, v)) = self.intersect_tri(ti, origin, dir, t_max) {
                        t_max = t;
                        best = Some((ti, u, v));
                    }
                }
            }
        }
        best.map(|(ti, u, v)| {
            let base = ti as usize * 3;
            let w = 1.0 - u - v;
            let n = (self.normals[self.indices[base] as usize] * w
                + self.normals[self.indices[base + 1] as usize] * u
                + self.normals[self.indices[base + 2] as usize] * v)
                .try_normalize()
                .unwrap_or(Vec3::Z);
            Hit {
                point: origin + dir * t_max,
                normal: n,
            }
        })
    }

    fn nearest_hit_dist(&self, origin: Vec3, dir: Vec3, mut t_max: f32) -> Option<f32> {
        let inv_dir = Vec3::new(
            if dir.x.abs() > 1e-12 {
                1.0 / dir.x
            } else {
                f32::INFINITY
            },
            if dir.y.abs() > 1e-12 {
                1.0 / dir.y
            } else {
                f32::INFINITY
            },
            if dir.z.abs() > 1e-12 {
                1.0 / dir.z
            } else {
                f32::INFINITY
            },
        );
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = 0;
        let mut hit = None;
        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if !node.bounds.hit(origin, inv_dir, t_max) {
                continue;
            }
            if node.count == 0 {
                if sp + 2 < stack.len() {
                    stack[sp] = node.first;
                    stack[sp + 1] = node.first + 1;
                    sp += 2;
                }
            } else {
                let first = node.first as usize;
                let end = first + node.count as usize;
                for &ti in &self.order[first..end] {
                    if let Some((t, _, _)) = self.intersect_tri(ti, origin, dir, t_max) {
                        t_max = t;
                        hit = Some(t);
                    }
                }
            }
        }
        hit
    }
}

#[inline]
fn sphere_frame(u: f32, v: f32) -> (Vec3, Vec3, Vec3) {
    let lon = (u - 0.5) * TAU;
    let lat = (0.5 - v) * PI;
    let (slon, clon) = lon.sin_cos();
    let (slat, clat) = lat.sin_cos();
    let n = Vec3::new(clat * clon, slat, clat * slon);
    let t = Vec3::new(-slon, 0.0, clon);
    // Bitangent points toward increasing V-up (world +Y on equator).
    let b = Vec3::new(-slat * clon, clat, -slat * slon);
    (t, b, n)
}

#[inline]
fn orthonormal_basis(n: Vec3) -> (Vec3, Vec3) {
    let up = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let t = up.cross(n).normalize();
    let b = n.cross(t);
    (t, b)
}

fn ray_trace_ao(high: &HighMesh, hit: &Hit, n: Vec3, samples: u32, radius: f32, seed: u32) -> f32 {
    if samples == 0 || radius <= 0.0 {
        return 1.0;
    }
    let (t, b) = orthonormal_basis(n);
    let origin = hit.point + n * (radius * 0.006).max(1e-4);
    let jitter =
        (seed.wrapping_mul(747_796_405).wrapping_add(2_891_336_453) as f32) / u32::MAX as f32;
    let mut occ = 0.0f32;
    let golden = 0.618_034;
    for i in 0..samples {
        let r1 = (i as f32 + 0.5) / samples as f32;
        let r2 = ((i as f32) * golden + jitter).fract();
        let sin_theta = (1.0 - r1).sqrt();
        let cos_theta = r1.sqrt();
        let (sp, cp) = (r2 * TAU).sin_cos();
        let dir = (t * (sin_theta * cp) + b * (sin_theta * sp) + n * cos_theta).normalize();
        if let Some(dist) = high.nearest_hit_dist(origin, dir, radius) {
            occ += (1.0 - dist / radius).clamp(0.0, 1.0).powf(0.8);
        }
    }
    (1.0 - occ / samples as f32).clamp(0.0, 1.0)
}

fn encode_rgb_png(width: u32, height: u32, rgb: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, width, height);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().map_err(|e| error("bake_io", "png", e))?;
        writer
            .write_image_data(rgb)
            .map_err(|e| error("bake_io", "png", e))?;
    }
    Ok(out)
}

fn write_bytes(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut w =
        BufWriter::new(File::create(path).map_err(|e| error("bake_io", path.display(), e))?);
    std::io::Write::write_all(&mut w, bytes).map_err(|e| error("bake_io", path.display(), e))
}

fn build_low_scene(
    proj: Projection,
    radius: f32,
    center: Vec3,
    bounds: Aabb,
    opts: &BakeOptions,
    (albedo_png, normal_png, orm_png): (&[u8], &[u8], &[u8]),
) -> Value {
    let (positions, normals, uvs, tangents, indices) = match proj {
        Projection::Sphere => {
            let segs = 36u32;
            let rings = 18u32;
            let mut pos = Vec::new();
            let mut nor = Vec::new();
            let mut uv = Vec::new();
            let mut tan = Vec::new();
            let mut ix = Vec::new();
            for ry in 0..=rings {
                // Keep poles slightly off ±90° so UV derivatives stay well-conditioned.
                let v = 0.005 + (ry as f32 / rings as f32) * 0.99;
                for rx in 0..=segs {
                    let u = rx as f32 / segs as f32;
                    let (t, _, n) = sphere_frame(u, v);
                    pos.push((center + n * radius).to_array());
                    nor.push(n.to_array());
                    uv.push([u, v]);
                    // tangent.w = -1 matches bitangent = cross(N, T) * -1 = +B.
                    tan.push([t.x, t.y, t.z, -1.0f32]);
                }
            }
            let stride = segs + 1;
            for ry in 0..rings {
                for rx in 0..segs {
                    let i0 = ry * stride + rx;
                    let i1 = i0 + 1;
                    let i2 = i0 + stride;
                    let i3 = i2 + 1;
                    ix.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
                }
            }
            (pos, nor, uv, tan, ix)
        }
        Projection::Planar => {
            let ext = (bounds.max - bounds.min) * 0.5;
            let c = (bounds.min + bounds.max) * 0.5;
            let pos = vec![
                [c.x - ext.x, c.y - ext.y, c.z],
                [c.x + ext.x, c.y - ext.y, c.z],
                [c.x + ext.x, c.y + ext.y, c.z],
                [c.x - ext.x, c.y + ext.y, c.z],
            ];
            let nor = vec![[0.0, 0.0, 1.0]; 4];
            let uv = vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
            let tan = vec![[1.0, 0.0, 0.0, 1.0f32]; 4];
            let ix = vec![0u32, 1, 2, 0, 2, 3];
            (pos, nor, uv, tan, ix)
        }
    };
    let mut tan_bytes = Vec::with_capacity(tangents.len() * 16);
    for t in &tangents {
        for &c in t {
            tan_bytes.extend_from_slice(&c.to_le_bytes());
        }
    }
    let cam_dist = (radius.max(0.5)) * 3.1;
    let eye = match proj {
        Projection::Sphere => center + Vec3::new(cam_dist * 0.35, cam_dist * 0.25, cam_dist * 0.9),
        Projection::Planar => center + Vec3::new(0.0, -cam_dist * 0.15, cam_dist),
    };
    json!({
        "version": 1,
        "camera": { "eye": eye.to_array(), "target": center.to_array(), "fov_y_deg": 40.0 },
        "light": { "direction": [-0.55, 0.58, 0.60], "color": [1.0, 0.95, 0.87], "intensity": 3.0 },
        "images": [
            STANDARD.encode(albedo_png),
            STANDARD.encode(normal_png),
            STANDARD.encode(orm_png),
        ],
        "objects": [{
            "id": "sculpt_baked",
            "position": [0.0, 0.0, 0.0],
            "material": { "base_color": [1.0, 1.0, 1.0], "roughness": 1.0, "metallic": 1.0 },
            "base_color_texture": { "image": 0, "alpha_factor": 1.0 },
            "normal_texture": {
                "image": 1,
                "scale": opts.normal_scale,
                "tangents_f32le": STANDARD.encode(&tan_bytes),
            },
            "metallic_roughness_texture": { "image": 2 },
            "geometry": {
                "kind": "mesh",
                "positions": positions,
                "normals": normals,
                "uv": uvs,
                "indices": indices,
            }
        }]
    })
}

pub(crate) fn bake(
    positions: Vec<Vec3>,
    indices: Vec<u32>,
    out_dir: &Path,
    opts: &BakeOptions,
) -> Result<Value> {
    let t0 = Instant::now();
    let high_vertices = positions.len();
    let high_triangles = indices.len() / 3;
    let high = HighMesh::new(positions, indices);
    let bvh_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let center = (high.bounds.min + high.bounds.max) * 0.5;
    let extent = high.bounds.max - high.bounds.min;
    let bound_radius = (extent.length() * 0.5).max(1e-3);
    let mut max_r = 0.0f32;
    let mut min_r = f32::INFINITY;
    for &p in &high.positions {
        let d = (p - center).length();
        max_r = max_r.max(d);
        min_r = min_r.min(d);
    }
    let avg_r = (min_r + max_r) * 0.5;
    let ao_radius = opts.ao_radius.unwrap_or(bound_radius * 0.22);
    let outer_r = max_r * 1.25 + 0.05;

    let size = opts.size;
    let count = (size * size) as usize;
    let mut normal_rgb = vec![0u8; count * 3];
    let mut ao_rgb = vec![0u8; count * 3];
    let mut albedo_rgb = vec![0u8; count * 3];
    let mut orm_rgb = vec![0u8; count * 3];
    let rough_u8 = (opts.roughness.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    let metal_u8 = (opts.metallic.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;

    let mut hits = 0usize;
    let mut ao_sum = 0.0f64;
    let mut ao_min = 1.0f32;

    for y in 0..size {
        let v = (y as f32 + 0.5) / size as f32;
        for x in 0..size {
            let u = (x as f32 + 0.5) / size as f32;
            let idx = (y * size + x) as usize;
            let (origin, ray_dir, t_frame, b_frame, n_frame, t_max) = match opts.projection {
                Projection::Sphere => {
                    let (t, b, n) = sphere_frame(u, v);
                    (center + n * outer_r, -n, t, b, n, outer_r * 1.15)
                }
                Projection::Planar => {
                    let px = high.bounds.min.x + u * extent.x;
                    let py = high.bounds.max.y - v * extent.y;
                    let pz = high.bounds.max.z + bound_radius * 0.5 + 0.05;
                    let dist = extent.z + bound_radius + 0.1;
                    (
                        Vec3::new(px, py, pz),
                        Vec3::NEG_Z,
                        Vec3::X,
                        Vec3::Y,
                        Vec3::Z,
                        dist,
                    )
                }
            };
            let (n_ts, ao) = if let Some(hit) = high.closest(origin, ray_dir, t_max) {
                hits += 1;
                // Flip inward normals on single-sided shells facing opposite to the probe ray.
                let nw = if hit.normal.dot(n_frame) < 0.0 {
                    -hit.normal
                } else {
                    hit.normal
                };
                let n_ts = Vec3::new(nw.dot(t_frame), nw.dot(b_frame), nw.dot(n_frame))
                    .try_normalize()
                    .unwrap_or(Vec3::Z);
                let seed = x.wrapping_mul(73_856_093) ^ y.wrapping_mul(19_349_663);
                let ao = ray_trace_ao(&high, &hit, nw, opts.ao_samples, ao_radius, seed);
                (n_ts, ao)
            } else {
                (Vec3::Z, 1.0)
            };
            ao_sum += f64::from(ao);
            ao_min = ao_min.min(ao);

            let o = idx * 3;
            normal_rgb[o] = ((n_ts.x * 0.5 + 0.5) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            normal_rgb[o + 1] = ((n_ts.y * 0.5 + 0.5) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            normal_rgb[o + 2] = ((n_ts.z * 0.5 + 0.5) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;

            let ao_u8 = (ao * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            ao_rgb[o] = ao_u8;
            ao_rgb[o + 1] = ao_u8;
            ao_rgb[o + 2] = ao_u8;

            // Bake subtle crevice AO into sRGB albedo because gpu.wgsl reads ORM .gb only.
            let ao_tint = 0.35 + 0.65 * ao;
            albedo_rgb[o] = (f32::from(opts.albedo[0]) * ao_tint + 0.5).clamp(0.0, 255.0) as u8;
            albedo_rgb[o + 1] = (f32::from(opts.albedo[1]) * ao_tint + 0.5).clamp(0.0, 255.0) as u8;
            albedo_rgb[o + 2] = (f32::from(opts.albedo[2]) * ao_tint + 0.5).clamp(0.0, 255.0) as u8;

            orm_rgb[o] = ao_u8;
            orm_rgb[o + 1] = rough_u8;
            orm_rgb[o + 2] = metal_u8;
        }
    }

    std::fs::create_dir_all(out_dir).map_err(|e| error("bake_io", out_dir.display(), e))?;
    let p_normal = out_dir.join(format!("{}_normal.png", opts.prefix));
    let p_ao = out_dir.join(format!("{}_ao.png", opts.prefix));
    let p_albedo = out_dir.join(format!("{}_albedo.png", opts.prefix));
    let p_orm = out_dir.join(format!("{}_orm.png", opts.prefix));

    let normal_png = encode_rgb_png(size, size, &normal_rgb)?;
    let ao_png = encode_rgb_png(size, size, &ao_rgb)?;
    let albedo_png = encode_rgb_png(size, size, &albedo_rgb)?;
    let orm_png = encode_rgb_png(size, size, &orm_rgb)?;

    write_bytes(&p_normal, &normal_png)?;
    write_bytes(&p_ao, &ao_png)?;
    write_bytes(&p_albedo, &albedo_png)?;
    write_bytes(&p_orm, &orm_png)?;

    let mut low_report = Value::Null;
    if let Some(low_path) = &opts.low_out {
        let low_r = match opts.projection {
            Projection::Sphere => avg_r,
            Projection::Planar => extent.x.max(extent.y) * 0.5,
        };
        let scene_doc = build_low_scene(
            opts.projection,
            low_r,
            center,
            high.bounds,
            opts,
            (&albedo_png, &normal_png, &orm_png),
        );
        let text = serde_json::to_string(&scene_doc).map_err(|e| error("bake_io", "json", e))?;
        write_bytes(low_path, text.as_bytes())?;
        low_report = json!({
            "path": low_path,
            "bytes": text.len(),
            "embedded_png_bytes": albedo_png.len() + normal_png.len() + orm_png.len(),
            "triangles": if opts.projection == Projection::Sphere { 36 * 18 * 2 } else { 2 },
        });
    }

    let bake_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(json!({
        "ok": true,
        "command": "bake-sculpt",
        "projection": opts.projection.name(),
        "size": size,
        "high_vertices": high_vertices,
        "high_triangles": high_triangles,
        "ao_samples": opts.ao_samples,
        "ao_radius": ao_radius,
        "hit_ratio": (hits as f64 / count as f64 * 1000.0).round() / 1000.0,
        "ao_mean": (ao_sum / count as f64 * 1000.0).round() / 1000.0,
        "ao_min": (f64::from(ao_min) * 1000.0).round() / 1000.0,
        "bvh_ms": (bvh_ms * 100.0).round() / 100.0,
        "bake_ms": (bake_ms * 100.0).round() / 100.0,
        "files": {
            "normal": p_normal,
            "ao": p_ao,
            "albedo": p_albedo,
            "orm": p_orm,
        },
        "low_out": low_report,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planar_bump_bakes_tilted_normal_and_crevice_ao() {
        // A small square grid with a depressed pit in the center.
        let n = 16usize;
        let mut pos = Vec::with_capacity(n * n);
        for y in 0..n {
            for x in 0..n {
                let fx = x as f32 / (n - 1) as f32 * 2.0 - 1.0;
                let fy = y as f32 / (n - 1) as f32 * 2.0 - 1.0;
                let d2 = fx * fx + fy * fy;
                let fz = -0.35 * (-d2 * 6.0).exp();
                pos.push(Vec3::new(fx, fy, fz));
            }
        }
        let mut ix = Vec::new();
        for y in 0..n - 1 {
            for x in 0..n - 1 {
                let i0 = (y * n + x) as u32;
                let i1 = i0 + 1;
                let i2 = i0 + n as u32;
                let i3 = i2 + 1;
                ix.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
            }
        }
        let high = HighMesh::new(pos, ix);
        let hit = high
            .closest(Vec3::new(0.0, 0.0, 2.0), Vec3::NEG_Z, 4.0)
            .unwrap();
        let ao_pit = ray_trace_ao(&high, &hit, hit.normal, 24, 0.8, 1);
        let edge_hit = high
            .closest(Vec3::new(0.85, 0.85, 2.0), Vec3::NEG_Z, 4.0)
            .unwrap();
        let ao_edge = ray_trace_ao(&high, &edge_hit, edge_hit.normal, 24, 0.8, 2);
        assert!(
            ao_pit < ao_edge,
            "pit AO {ao_pit} should be darker than flat rim {ao_edge}"
        );
        let slope_hit = high
            .closest(Vec3::new(0.35, 0.0, 2.0), Vec3::NEG_Z, 4.0)
            .unwrap();
        assert!(
            slope_hit.normal.x < -0.1,
            "expected tilted normal on pit wall, got {:?}",
            slope_hit.normal
        );
    }

    #[test]
    fn sphere_frame_is_orthonormal_and_matches_tangent_handedness() {
        for (u, v) in [(0.0, 0.5), (0.25, 0.35), (0.5, 0.5), (0.75, 0.65)] {
            let (t, b, n) = sphere_frame(u, v);
            assert!((t.length() - 1.0).abs() < 1e-5);
            assert!((b.length() - 1.0).abs() < 1e-5);
            assert!((n.length() - 1.0).abs() < 1e-5);
            assert!(t.dot(n).abs() < 1e-5);
            assert!(b.dot(n).abs() < 1e-5);
            assert!(t.dot(b).abs() < 1e-5);
            assert!((n.cross(t) * -1.0 - b).length() < 1e-5);
        }
    }
}
