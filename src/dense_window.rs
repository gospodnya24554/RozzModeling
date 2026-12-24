//! Interactive dense geometry modes. Both use the same camera and indexed
//! renderer. A stroke edits the full-resolution mesh, never its LOD proxy.
mod gpu;
mod hud;
use crate::{
    dense_sculpt::{Brush, Sculpt},
    error,
    virtual_geo::Pager,
    Result,
};
use glam::{Mat4, Vec2, Vec3};
use gpu::Viewport;
use hud::Toolbar;
use minifb::{Key, KeyRepeat, MouseButton, MouseMode, Window};
use serde_json::{json, Value};

#[derive(Clone, Copy)]
enum Action {
    Tool(usize),
    Undo,
    Redo,
    Save,
}
struct Tool {
    index: usize,
    radius: f32,
    strength: f32,
}
impl Tool {
    fn brush(&self, window: &Window) -> Brush {
        let ctrl = window.is_key_down(Key::LeftCtrl) || window.is_key_down(Key::RightCtrl);
        if window.is_key_down(Key::LeftShift) || window.is_key_down(Key::RightShift) {
            return Brush::Smooth;
        }
        match self.index {
            0 if !ctrl => Brush::Raise,
            1 if ctrl => Brush::Raise,
            0 | 1 => Brush::Lower,
            2 => Brush::Smooth,
            _ => Brush::Flatten,
        }
    }
}
struct Camera {
    eye: Vec3,
    back: Vec3,
    up: Vec3,
    right: Vec3,
    clip: Mat4,
    center: Vec2,
    focal: f32,
}
impl Camera {
    fn ray(&self, point: Vec2) -> Vec3 {
        let q = (point - self.center) / self.focal;
        (self.right * q.x - self.up * q.y - self.back).normalize()
    }
    fn dab(&self, m: &mut Sculpt, at: Vec2, tool: &Tool, brush: Brush) -> usize {
        let Some(hit) = m.pick(self.eye, self.ray(at)) else {
            return 0;
        };
        let radius = (self.eye - hit.point).dot(self.back) * tool.radius / self.focal;
        m.dab(hit, radius, tool.strength, brush)
    }
}
struct Orbit {
    center: Vec3,
    radius: f32,
    target: Vec3,
    yaw: f32,
    pitch: f32,
    distance: f32,
    size: [u32; 2],
    top: f32,
}
impl Orbit {
    fn new((center, radius): (Vec3, f32), size: [u32; 2], top: u32) -> Self {
        let radius = radius.max(1e-5);
        Self {
            center,
            radius,
            target: center,
            yaw: 0.,
            pitch: 0.,
            distance: 3. * radius,
            size,
            top: top as f32,
        }
    }
    fn camera(&self) -> Camera {
        let [w, h] = self.size.map(|x| x as f32);
        let height = h - self.top;
        let fov = 45f32.to_radians();
        let focal = height * 0.5 / (0.5 * fov).tan();
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        let back = Vec3::new(sy * cp, sp, cy * cp);
        let right = Vec3::new(cy, 0., -sy);
        let up = back.cross(right);
        let eye = self.target + back * self.distance;
        let proj = Mat4::perspective_rh(
            fov,
            w / height,
            self.distance * 0.0005,
            self.distance + 8. * self.radius + self.center.distance(self.target),
        );
        let clip = proj * Mat4::look_to_rh(eye, -back, up);
        Camera {
            eye,
            back,
            right,
            up,
            clip,
            focal,
            center: Vec2::new(w * 0.5, self.top + height * 0.5),
        }
    }
    fn update(&mut self, win: &Window, delta: Vec2, pan: bool, rotate: bool) -> bool {
        if win.is_key_pressed(Key::Home, KeyRepeat::No) {
            *self = Self::new((self.center, self.radius), self.size, self.top as u32);
            return true;
        }
        let (mut dx, mut dy) = (0., 0.);
        if rotate {
            dx = -delta.x * 0.007;
            dy = delta.y * 0.007;
        }
        let key = |k| u8::from(win.is_key_down(k)) as f32;
        dx += 0.035 * (key(Key::Right) - key(Key::Left));
        dy += 0.035 * (key(Key::Up) - key(Key::Down));
        self.yaw += dx;
        self.pitch = (self.pitch + dy).clamp(-1.56, 1.56);
        let scroll = win.get_scroll_wheel().map_or(0., |p| p.1);
        self.distance =
            (self.distance * (-0.15 * scroll).exp()).clamp(self.radius * 0.002, self.radius * 128.);
        if pan {
            let c = self.camera();
            self.target += (c.up * delta.y - c.right * delta.x) * (self.distance / c.focal);
        }
        dx != 0. || dy != 0. || scroll != 0. || (pan && delta != Vec2::ZERO)
    }
}
fn cursor(w: &Window) -> Option<Vec2> {
    w.get_mouse_pos(MouseMode::Discard)
        .map(|p| Vec2::new(p.0, p.1))
}
fn pan(w: &Window) -> bool {
    w.get_mouse_down(MouseButton::Middle)
        || (w.get_mouse_down(MouseButton::Left)
            && (w.is_key_down(Key::LeftAlt) || w.is_key_down(Key::RightAlt)))
}

fn display(
    gpu: &mut Viewport,
    c: &Camera,
    bar: &mut Toolbar,
    ring: Option<(Vec2, f32)>,
    tint: [f32; 4],
    miss: &mut usize,
) -> Result<bool> {
    if let Some(frame) = gpu.acquire()? {
        gpu.present(frame, c, bar, ring, tint)?;
        *miss = 0;
        return Ok(true);
    }
    *miss += 1;
    if *miss > 240 && gpu.target.window.is_active() {
        return Err(error("gpu_surface_frame", "viewport", "unable to present"));
    }
    std::thread::sleep(std::time::Duration::from_millis(12));
    Ok(false)
}
pub(crate) fn run(
    m: &mut Sculpt,
    extent: [u32; 2],
    frames: Option<u32>,
    mut unsaved: bool,
    mut save: impl FnMut(&Sculpt) -> Result<String>,
) -> Result<Value> {
    let mut gpu = Viewport::new(extent, "RozzModeling | Sculpt", frames.is_some())?;
    let mut bar = Toolbar::new(extent);
    let mut orbit = Orbit::new(bounds(m), extent, bar.height);
    gpu.update_sculpt(m);
    let mut tool = Tool {
        index: 0,
        radius: 36.,
        strength: 0.22,
    };
    let mut previous = None;
    let mut previous_tint = [0.; 4];
    let mut last_present = std::time::Instant::now();
    let mut previous_uploads = 0u64;
    let mut previous_patches = 0u64;
    let mut last_stamp: Option<Vec2> = None;
    let mut down = false;
    let mut painting = false;
    let mut confirm = false;
    let mut state = String::from("Ready");
    let summary = format!("{} vertices", m.positions().len());
    let (mut drawn, mut dabs, mut strokes, mut misses) = (0u32, 0usize, 0usize, 0usize);
    while frames.is_none_or(|n| drawn < n) {
        gpu.target.window.update();
        if !gpu.target.window.is_open() {
            if !unsaved || confirm || frames.is_some() {
                break;
            }
            // minifb's native close is final. Retain the sculpture and
            // reopen once so an accidental close cannot lose a stroke.
            m.end_stroke();
            painting = false;
            last_stamp = None;
            down = false;
            previous_uploads += gpu.uploads;
            previous_patches += gpu.patch_bytes;
            drop(gpu);
            gpu = Viewport::new(extent, "RozzModeling | Unsaved sculpture", false)?;
            gpu.update_sculpt(m);
            bar.dirty = true;
            confirm = true;
            state = "Unsaved edits. S to save or Esc to discard".into();
            continue;
        }
        let win = &gpu.target.window;
        if win.is_key_pressed(Key::Escape, KeyRepeat::No) {
            if !unsaved || confirm {
                break;
            }
            state = "Unsaved edits. S to save or Esc to discard".into();
            confirm = true;
        }
        let point = cursor(win);
        let delta = point.zip(previous).map_or(Vec2::ZERO, |(a, b)| a - b);
        let left = win.get_mouse_down(MouseButton::Left);
        let rotate = win.get_mouse_down(MouseButton::Right);
        let pan = pan(win);
        let canvas = point.filter(|p| p.y >= bar.height as f32);
        if !left || rotate || pan || canvas.is_none() {
            if painting {
                m.end_stroke();
            }
            painting = false;
            last_stamp = None;
        }
        if orbit.update(win, delta, pan, rotate) {
            gpu.rerender = true;
        }
        if win.is_key_pressed(Key::F, KeyRepeat::No) {
            let cam = orbit.camera();
            if let Some(hit) = canvas.and_then(|p| m.pick(cam.eye, cam.ray(p))) {
                orbit.target = hit.point;
                orbit.distance = (cam.eye.distance(hit.point) * 0.65).max(0.002 * orbit.radius);
                gpu.rerender = true;
            }
        }
        let cam = orbit.camera();
        let mut action = None;
        if left && !down && !pan && !rotate {
            action = point.and_then(|p| bar.click(p));
            painting = canvas.is_some();
        }
        for k in win.get_keys_pressed(KeyRepeat::Yes) {
            match k {
                Key::LeftBracket => tool.radius = (tool.radius / 1.15).max(2.),
                Key::RightBracket => tool.radius = (tool.radius * 1.15).min(450.),
                Key::Minus => tool.strength = (tool.strength - 0.03).max(0.01),
                Key::Equal => tool.strength = (tool.strength + 0.03).min(1.),
                _ => {}
            }
        }
        for k in win.get_keys_pressed(KeyRepeat::No) {
            action = hud::keyboard(k).or(action);
        }
        if let Some(a) = action {
            m.end_stroke();
            painting = false;
            last_stamp = None;
            confirm = false;
            match a {
                Action::Tool(i) => tool.index = i,
                Action::Undo | Action::Redo => {
                    let undo = matches!(a, Action::Undo);
                    let changed = if undo { m.undo() } else { m.redo() };
                    if changed {
                        unsaved = true;
                        state = if undo { "Undone" } else { "Redone" }.into();
                    } else {
                        state = "No more history".into();
                    }
                }
                Action::Save => match save(m) {
                    Ok(name) => {
                        unsaved = false;
                        state = format!("Saved  {name}");
                    }
                    Err(e) => {
                        state = format!("Save failed  {}", e.message);
                    }
                },
            }
        }
        let brush = tool.brush(win);
        if let Some(at) = canvas.filter(|_| painting) {
            let start = last_stamp.unwrap_or(at);
            let spacing = (tool.radius * 0.18).max(1.0);
            let steps = if last_stamp.is_none() {
                1
            } else {
                ((at - start).length() / spacing).floor().min(64.) as usize
            };
            let mut changed = 0;
            for k in 1..=steps {
                changed += cam.dab(m, start.lerp(at, k as f32 / steps as f32), &tool, brush);
            }
            if steps != 0 {
                if last_stamp.is_none() {
                    strokes += 1;
                }
                last_stamp = Some(at);
                dabs += steps;
                if changed != 0 {
                    unsaved = true;
                    confirm = false;
                    state = format!("Edited  {changed} vertex updates");
                } else {
                    state = "No change. Aim at surface or enlarge brush".into();
                }
            }
        }
        let tint = match brush {
            Brush::Raise => [0.2, 0.96, 0.76, 1.],
            Brush::Lower => [1., 0.43, 0.2, 1.],
            Brush::Smooth => [0.38, 0.7, 1., 1.],
            Brush::Flatten => [1., 0.8, 0.28, 1.],
        };
        bar.sculpt(&tool, &summary, &state, unsaved);
        gpu.update_sculpt(m);
        let need_present = frames.is_some()
            || gpu.rerender
            || bar.dirty
            || point != previous
            || previous_tint != tint
            || misses > 0
            || last_present.elapsed().as_millis() >= 500;
        previous_tint = tint;
        if need_present
            && display(
                &mut gpu,
                &cam,
                &mut bar,
                canvas.map(|p| (p, tool.radius)),
                tint,
                &mut misses,
            )?
        {
            drawn += 1;
            last_present = std::time::Instant::now();
        }
        down = left;
        previous = point;
    }
    m.end_stroke();
    gpu.finish()?;
    Ok(
        json!({"adapter":gpu.adapter,"frames":drawn,"strokes":strokes,"dabs":dabs,"initial_upload_bytes":previous_uploads+gpu.uploads,"patch_bytes":previous_patches+gpu.patch_bytes,"unsaved":unsaved}),
    )
}
pub(crate) fn view(
    pager: &mut Pager,
    extent: [u32; 2],
    frames: Option<u32>,
    tolerance: f32,
) -> Result<Value> {
    let mut gpu = Viewport::new(extent, "RozzModeling | Virtual geometry", frames.is_some())?;
    let mut bar = Toolbar::new(extent);
    let mut orbit = Orbit::new(pager.bounds(), extent, bar.height);
    let (mut previous, mut drawn, mut misses) = (None, 0u32, 0usize);
    let mut stats = Value::Null;
    let mut last_present = std::time::Instant::now();
    while gpu.target.window.is_open() && frames.is_none_or(|n| drawn < n) {
        gpu.target.window.update();
        let w = &gpu.target.window;
        if !w.is_open() || w.is_key_down(Key::Escape) {
            break;
        }
        let point = cursor(w);
        let delta = point.zip(previous).map_or(Vec2::ZERO, |(a, b)| a - b);
        let changed = orbit.update(w, delta, pan(w), w.get_mouse_down(MouseButton::Right));
        previous = point;
        let camera = orbit.camera();
        if drawn == 0 || changed {
            let f = pager
                .frame(camera.clip, camera.eye, camera.focal, tolerance)
                .map_err(|e| error("virtual_geometry", "frame", e))?;
            gpu.update_pages(&f);
            let s = &f.stats;
            bar.paging(format!("{} pages     {} triangles     {:.1} MiB in cache     {:.2} px error     {} KiB read",s.pages,s.triangles,s.resident_bytes as f32/1048576.,s.max_error_px,s.bytes_read/1024));
            stats = json!(s);
        }
        if (frames.is_some()
            || gpu.rerender
            || bar.dirty
            || misses > 0
            || last_present.elapsed().as_millis() >= 500)
            && display(&mut gpu, &camera, &mut bar, None, [0.; 4], &mut misses)?
        {
            drawn += 1;
            last_present = std::time::Instant::now();
        }
    }
    gpu.finish()?;
    Ok(
        json!({"ok":true,"adapter":gpu.adapter,"frames":drawn,"page_uploads":gpu.page_uploads,"upload_bytes":gpu.uploads,"last":stats}),
    )
}

fn bounds(m: &Sculpt) -> (Vec3, f32) {
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = -lo;
    for &p in m.positions() {
        lo = lo.min(p);
        hi = hi.max(p);
    }
    ((lo + hi) * 0.5, lo.distance(hi) * 0.5)
}
pub(crate) enum Subject<'a> {
    Sculpt(&'a mut Sculpt),
    Virtual(&'a mut Pager, f32),
}
pub(crate) fn render(
    subject: Subject<'_>,
    extent: [u32; 2],
    distance: f32,
    path: &std::path::Path,
) -> Result<Value> {
    let mut gpu = Viewport::offline(extent)?;
    let mut bar = Toolbar::new(extent);
    bar.height = 0;
    let bounds = match &subject {
        Subject::Sculpt(m) => bounds(m),
        Subject::Virtual(p, _) => p.bounds(),
    };
    let mut orbit = Orbit::new(bounds, extent, 0);
    orbit.distance = distance * orbit.radius;
    let cam = orbit.camera();
    let stats = match subject {
        Subject::Sculpt(m) => {
            gpu.update_sculpt(m);
            json!({"triangles":m.indices().len()/3,"vertices":m.positions().len()})
        }
        Subject::Virtual(p, e) => {
            let f = p
                .frame(cam.clip, cam.eye, cam.focal, e)
                .map_err(|why| error("virtual_geometry", "frame", why))?;
            gpu.update_pages(&f);
            json!(f.stats)
        }
    };
    let pixels = gpu.capture(&cam, &mut bar)?;
    crate::output::write_rgba_png_mode(path, extent[0], extent[1], &pixels, true)
        .map_err(|e| error("output_io", path.display(), e))?;
    Ok(
        json!({"ok":true,"output":path,"adapter":gpu.adapter,"size":extent,"stats":stats,"upload_bytes":gpu.uploads}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn camera_and_brush_agree_with_viewport() {
        let cam = Orbit::new((Vec3::ZERO, 1.), [1024, 720], 76).camera();
        let mut m = Sculpt::sphere(96).unwrap();
        let at = Vec2::new(550., 405.);
        let h = m.pick(cam.eye, cam.ray(at)).unwrap();
        let ndc = cam.clip.project_point3(h.point);
        let projected = cam.center + Vec2::new(ndc.x * 512., -ndc.y * 322.);
        assert!(projected.distance(at) < 0.001);
        assert!(
            cam.dab(
                &mut m,
                at,
                &Tool {
                    index: 0,
                    radius: 42.,
                    strength: 0.2
                },
                Brush::Raise
            ) > 0
        );
        let h2 = m.pick(cam.eye, cam.ray(at)).unwrap();
        assert!(h2.point.z > h.point.z);
    }
}
#[cfg(test)]
mod gpu_tests {
    use super::*;
    #[test]
    #[ignore = "requires a wgpu adapter"]
    fn patches_and_undo_change_exact_pixels() {
        let size = [640, 400];
        let mut gpu = Viewport::offline(size).unwrap();
        let mut bar = Toolbar::new(size);
        let cam = Orbit::new((Vec3::ZERO, 1.), size, bar.height).camera();
        let mut model = Sculpt::sphere(256).unwrap();
        let tool = Tool {
            index: 0,
            radius: 36.,
            strength: 0.65,
        };
        bar.sculpt(&tool, "65282 vertices", "Ready", false);
        gpu.update_sculpt(&mut model);
        let before = gpu.capture(&cam, &mut bar).unwrap();
        assert!(cam.dab(&mut model, cam.center, &tool, Brush::Raise) > 0);
        model.end_stroke();
        gpu.update_sculpt(&mut model);
        let after = gpu.capture(&cam, &mut bar).unwrap();
        assert_ne!(before, after);
        assert!(gpu.patch_bytes > 0 && gpu.patch_bytes < gpu.uploads / 2);
        assert!(model.undo());
        gpu.update_sculpt(&mut model);
        assert_eq!(before, gpu.capture(&cam, &mut bar).unwrap());
        assert!(model.redo());
        gpu.update_sculpt(&mut model);
        assert_eq!(after, gpu.capture(&cam, &mut bar).unwrap());
    }
}
