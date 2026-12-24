//! Interactive diffuse transport and glossy reflections over the same triangle
//! stream on native ray queries and a portable WGSL software accelerator.
use crate::{
    error,
    rt_driver::Session,
    scene::{Camera, Generated, Light},
    Result,
};
use glam::Vec3;
use serde_json::{json, Value};
use std::{path::Path, time::Instant};

pub(crate) fn shader(native: bool) -> String {
    let source = if native {
        include_str!("radiance/hardware.wgsl")
    } else {
        include_str!("radiance/software.wgsl")
    };
    let code = include_str!("radiance/common.wgsl").replace("// TRAVERSAL", source);
    if native {
        format!("enable wgpu_ray_query;\n{code}")
    } else {
        code
    }
}

#[derive(Clone, Copy)]
struct Primitive {
    lo: Vec3,
    hi: Vec3,
    id: u32,
}

fn subtree(nodes: &mut Vec<[u32; 12]>, tris: &mut [Primitive]) {
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = -lo;
    for t in tris.iter() {
        lo = lo.min(t.lo);
        hi = hi.max(t.hi);
    }
    let slot = nodes.len();
    let mut node = [0; 12];
    node[..3].copy_from_slice(&lo.to_array().map(f32::to_bits));
    node[4..7].copy_from_slice(&hi.to_array().map(f32::to_bits));
    nodes.push(node);
    if tris.len() <= 4 {
        node[7] = tris.len() as u32;
        for (i, t) in tris.iter().enumerate() {
            node[8 + i] = t.id;
        }
    } else {
        let d = hi - lo;
        let axis = if d.x >= d.y.max(d.z) {
            0
        } else if d.y > d.z {
            1
        } else {
            2
        };
        let mid = tris.len() / 2;
        let key = |t: &Primitive| t.lo[axis] + t.hi[axis];
        tris.select_nth_unstable_by(mid, |a, b| key(a).total_cmp(&key(b)).then(a.id.cmp(&b.id)));
        subtree(nodes, &mut tris[..mid]);
        subtree(nodes, &mut tris[mid..]);
    }
    node[3] = nodes.len() as u32;
    nodes[slot] = node;
}
pub(crate) fn bvh(vertices: &[[f32; 12]], indices: &[u32]) -> Vec<[u32; 12]> {
    let p = |i: u32| Vec3::from_slice(&vertices[i as usize]);
    let mut tris = indices
        .as_chunks::<3>()
        .0
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let [a, b, c] = f.map(p);
            let pad = Vec3::splat(1e-6) + a.abs().max(b.abs()).max(c.abs()) * 1e-6;
            Primitive {
                lo: a.min(b).min(c) - pad,
                hi: a.max(b).max(c) + pad,
                id: i as u32,
            }
        })
        .collect::<Vec<_>>();
    let mut nodes = Vec::with_capacity(tris.len().next_power_of_two());
    if !tris.is_empty() {
        subtree(&mut nodes, &mut tris);
    }
    nodes
}

fn fail(e: impl std::fmt::Display) -> crate::SceneError {
    error("rt_render", "gi", e)
}
pub struct Request<'a> {
    pub extent: [u32; 2],
    pub mode: &'a str,
    pub samples: u32,
    pub output: Option<&'a Path>,
    pub interactive: bool,
    pub frames: Option<u32>,
    pub indirect: bool,
    pub reflections: bool,
}
struct View {
    camera: Camera,
    light: Light,
    size: [u32; 2],
    sample: u32,
    iteration: u32,
    indirect: bool,
    reflections: bool,
}
impl View {
    fn step(&mut self, rt: &mut Session) -> Result<()> {
        let [w, h] = self.size;
        let f = (self.camera.target - self.camera.eye)
            .try_normalize()
            .ok_or_else(|| fail("invalid camera"))?;
        let r = f.cross(Vec3::Y).try_normalize().unwrap_or(Vec3::X);
        let t = (self.camera.fov_y_deg.to_radians() * 0.5).tan();
        let data = [
            [
                w as f32,
                h as f32,
                self.sample as f32,
                self.iteration as f32,
            ],
            self.camera.eye.extend(0.).to_array(),
            f.extend(0.).to_array(),
            (r * (t * w as f32 / h as f32)).extend(0.).to_array(),
            (r.cross(f) * t).extend(0.).to_array(),
            self.light.direction.normalize().extend(0.018).to_array(),
            (self.light.color * self.light.intensity)
                .extend(0.56)
                .to_array(),
            [
                u8::from(self.indirect) as f32,
                u8::from(self.reflections) as f32,
                0.,
                0.,
            ],
        ];
        rt.step(&data).map_err(fail)?;
        self.sample += 1;
        self.iteration += 1;
        Ok(())
    }
}
fn rgb(hdr: Vec3) -> u32 {
    let x = hdr.max(Vec3::ZERO) * 1.12;
    let c = ((x * (x * 2.51 + Vec3::splat(0.03)))
        / (x * (x * 2.43 + Vec3::splat(0.59)) + Vec3::splat(0.14)))
    .clamp(Vec3::ZERO, Vec3::ONE);
    let [r, g, b] = c.to_array().map(|v| (v.sqrt() * 255. + 0.5) as u32);
    r << 16 | g << 8 | b
}
// Joint bilateral reconstruction using the first sample's primary normal
// Two-pass edge-aware a-trous bilateral denoiser in linear light guided by
// normal, relative depth, and soft luminance similarity. Preserves sharp
// glossy reflections and silhouettes while smoothing GI diffuse noise.
fn resolve(rt: &mut Session, view: &View) -> Result<Vec<u32>> {
    let (mut cur, guide) = rt.readback().map_err(fail)?;
    let [w, h] = view.size.map(|v| v as usize);
    if cur.iter().flatten().any(|v| !v.is_finite()) {
        return Err(fail("non-finite framebuffer"));
    }
    let luma = |c: Vec3| c.x * 0.2126 + c.y * 0.7152 + c.z * 0.0722;
    if view.sample < 192 {
        let mut next = cur.clone();
        for (step, luma_k) in [(1usize, 0.22f32), (2usize, 0.16f32)] {
            for y in 0..h {
                for x in 0..w {
                    let i = y * w + x;
                    let g = guide[i];
                    if g[3] <= 0.0 {
                        next[i] = cur[i];
                        continue;
                    }
                    let c0 = Vec3::from_slice(&cur[i]);
                    let l0 = luma(c0);
                    let n0 = Vec3::from_slice(&g);
                    let mut sum = c0;
                    let mut wsum = 1.0f32;
                    for dy in -2i32..=2 {
                        let ny = y as i32 + dy * step as i32;
                        if ny < 0 || ny >= h as i32 {
                            continue;
                        }
                        let ky = match dy.abs() {
                            0 => 1.0f32,
                            1 => 0.65,
                            _ => 0.30,
                        };
                        for dx in -2i32..=2 {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            let nx = x as i32 + dx * step as i32;
                            if nx < 0 || nx >= w as i32 {
                                continue;
                            }
                            let j = ny as usize * w + nx as usize;
                            let q = guide[j];
                            if q[3] <= 0.0 || (q[3] - g[3]).abs() > 0.03 * g[3] {
                                continue;
                            }
                            let nd = n0.dot(Vec3::from_slice(&q));
                            if nd < 0.85 {
                                continue;
                            }
                            let nw = ((nd - 0.85) / 0.15).powi(2);
                            let cj = Vec3::from_slice(&cur[j]);
                            let dl = (luma(cj) - l0).abs() / (l0 * 0.45 + luma_k);
                            let lw = (-dl * dl * 2.0).exp();
                            let kx = match dx.abs() {
                                0 => 1.0f32,
                                1 => 0.65,
                                _ => 0.30,
                            };
                            let w_ij = kx * ky * nw * lw;
                            sum += cj * w_ij;
                            wsum += w_ij;
                        }
                    }
                    let out = sum / wsum;
                    next[i] = [out.x, out.y, out.z, cur[i][3]];
                }
            }
            std::mem::swap(&mut cur, &mut next);
        }
    }
    Ok(cur
        .into_iter()
        .map(|px| rgb(Vec3::from_slice(&px)))
        .collect())
}
#[cfg(feature = "desktop")]
fn preview(rt: &mut Session, v: &mut View, req: &Request<'_>) -> Result<(Vec<u32>, u32)> {
    use minifb::{Key, MouseButton, MouseMode, Window, WindowOptions};
    let [w, h] = v.size.map(|x| x as usize);
    let mut win = Window::new("RozzModeling | GI", w, h, WindowOptions::default()).map_err(fail)?;
    win.set_target_fps(60);
    let original = (v.camera, v.light);
    let mut prev = None;
    let mut pixels = Vec::new();
    let mut drawn = 0;
    while win.is_open() && !win.is_key_down(Key::Escape) {
        let now = win.get_mouse_pos(MouseMode::Discard);
        let old = (v.camera, v.light);
        if let (Some((x, y)), Some((px, py))) = (now, prev) {
            if win.get_mouse_down(MouseButton::Left) || win.get_mouse_down(MouseButton::Right) {
                let rel = v.camera.eye - v.camera.target;
                let axis = Vec3::Y.cross(rel).try_normalize().unwrap_or(Vec3::X);
                let candidate = glam::Quat::from_axis_angle(axis, (py - y) * 0.005) * rel;
                let tilted = if candidate.normalize().y.abs() < 0.999 {
                    candidate
                } else {
                    rel
                };
                v.camera.eye =
                    v.camera.target + glam::Quat::from_rotation_y((px - x) * 0.005) * tilted;
            }
        }
        prev = now;
        if let Some((_, dy)) = win.get_scroll_wheel() {
            let rel = v.camera.eye - v.camera.target;
            v.camera.eye = v.camera.target
                + rel.normalize() * (rel.length() * (-dy * 0.12).exp()).clamp(0.03, 10000.);
        }
        let turn = i32::from(win.is_key_down(Key::Right)) - i32::from(win.is_key_down(Key::Left));
        if turn != 0 {
            v.light.direction = glam::Quat::from_rotation_y(turn as f32 * 0.06) * v.light.direction;
        }
        if win.is_key_down(Key::Home) {
            (v.camera, v.light) = original;
        }
        if old.1 != v.light {
            v.iteration = 0;
        }
        if old != (v.camera, v.light) {
            v.sample = 0;
        }
        if v.sample < req.samples {
            v.step(rt)?;
            pixels = resolve(rt, v)?;
            win.set_title(&format!("RozzModeling  |  {}  |  {} spp  |  Drag to orbit   Wheel zoom   Arrows rotate sun   Home reset   Esc close",rt.info["traversal"].as_str().unwrap_or("GI"),v.sample));
        }
        win.update_with_buffer(&pixels, w, h).map_err(fail)?;
        drawn += 1;
        if req.frames.is_some_and(|n| drawn >= n) {
            break;
        }
    }
    if pixels.is_empty() {
        return Err(fail("window closed before first frame"));
    }
    Ok((pixels, drawn))
}
pub fn run(world: &Generated, req: Request<'_>) -> Result<Value> {
    let started = Instant::now();
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for m in &world.meshes {
        if m.paint.is_some() || m.normal_paint.is_some() || m.metallic_roughness.is_some() {
            return Err(fail(
                "GI requires opaque scalar materials or vertex colors, no image maps",
            ));
        }
        let offset = vertices.len() as u32;
        for (id, v) in m.vertices.iter().enumerate() {
            let p = v.position;
            let n = v
                .normal
                .try_normalize()
                .ok_or_else(|| fail("invalid surface normal"))?;
            let c = m.material.base_color * m.vertex_rgb.as_ref().map_or(Vec3::ONE, |rgb| rgb[id]);
            vertices.push([
                p.x,
                p.y,
                p.z,
                m.material.roughness,
                n.x,
                n.y,
                n.z,
                m.material.metallic,
                c.x,
                c.y,
                c.z,
                0.,
            ]);
        }
        indices.extend(m.indices.iter().map(|i| i + offset));
    }
    let mut rt = Session::new(req.mode, &vertices, &indices, req.extent).map_err(fail)?;
    let mut view = View {
        camera: world.camera,
        light: world.light,
        size: req.extent,
        sample: 0,
        iteration: 0,
        indirect: req.indirect,
        reflections: req.reflections,
    };
    let setup_ms = started.elapsed().as_secs_f64() * 1000.;
    let (pixels, frames) = if req.interactive {
        #[cfg(feature = "desktop")]
        {
            preview(&mut rt, &mut view, &req)?
        }
        #[cfg(not(feature = "desktop"))]
        {
            let _ = req.frames;
            return Err(fail("window-gi requires desktop feature"));
        }
    } else {
        for _ in 0..req.samples {
            view.step(&mut rt)?;
        }
        (resolve(&mut rt, &view)?, 1)
    };
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.;
    if let Some(path) = req.output {
        crate::output::write_png_guarded(path, req.extent[0], req.extent[1], &pixels, true, || {
            Ok(())
        })
        .map_err(|e| error("output_io", path.display(), e))?;
    }
    Ok(
        json!({"ok":true,"adapter":rt.info,"size":req.extent,"samples":view.sample,"cache_iterations":view.iteration,"frames":frames,"triangles":indices.len()/3,"vertices":vertices.len(),"setup_ms":setup_ms,"elapsed_ms":elapsed_ms,"output":req.output,"indirect":req.indirect,"reflections":req.reflections}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validate_wgsl() {
        use wgpu::naga::{front::wgsl, valid::*};
        for native in [true, false] {
            let s = shader(native);
            let module = wgsl::parse_str(&s).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&s)));
            Validator::new(ValidationFlags::all(), Capabilities::all())
                .validate(&module)
                .unwrap();
        }
    }
    #[test]
    fn threaded_bvh_covers_primitives_once() {
        let tree = bvh(&[[0.; 12]; 3], &[0, 1, 2].repeat(67));
        let mut ids = Vec::new();
        for (i, node) in tree.iter().enumerate() {
            assert!(node[3] as usize > i && node[3] as usize <= tree.len());
            ids.extend_from_slice(&node[8..8 + node[7] as usize]);
        }
        ids.sort_unstable();
        assert_eq!(ids, (0..67).collect::<Vec<_>>());
    }
}
