//! Godot-style startup splash screen with animated calligraphic handwriting for "RozzModeling".
//!
//! Pure-Rust software framebuffer renderer (zero extra dependencies, 60 FPS, instant skip on
//! click / Esc / Space / Enter, automatically skipped for `--smoke-frames` or `ROZZ_NO_SPLASH=1`).

#[cfg(feature = "desktop")]
use std::time::{Duration, Instant};

#[cfg(feature = "desktop")]
use minifb::{Key, MouseButton, Window};

#[derive(Clone, Copy)]
struct Pt {
    x: f32,
    y: f32,
}

impl Pt {
    const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
}

struct Stroke {
    pts: &'static [Pt],
    /// Relative stroke weight multiplier (1.0 = normal body, 0.7 = thin flourish).
    weight: f32,
    /// Relative animation draw speed (smaller = slower, more expressive).
    len_scale: f32,
    /// Whether this stroke is a crisp dot (drawn smoothly as a growing ink drop).
    is_dot: bool,
}

// Neat italic handwritten strokes for "RozzModeling" (y-up: baseline=0.0, x-height=0.52,
// ascender=0.96, descender=-0.34). A uniform 0.14 calligraphic shear is applied during sampling.
const R_STEM: &[Pt] = &[
    Pt::new(0.02, 0.01),
    Pt::new(0.05, 0.45),
    Pt::new(0.09, 0.94),
];
const R_BOWL_LEG: &[Pt] = &[
    Pt::new(0.00, 0.90),
    Pt::new(0.32, 0.98),
    Pt::new(0.60, 0.86),
    Pt::new(0.58, 0.62),
    Pt::new(0.34, 0.48),
    Pt::new(0.08, 0.48),
    Pt::new(0.32, 0.36),
    Pt::new(0.52, 0.12),
    Pt::new(0.68, 0.00),
    Pt::new(0.84, 0.12),
];

const O1: &[Pt] = &[
    Pt::new(1.32, 0.44),
    Pt::new(1.16, 0.54),
    Pt::new(0.95, 0.42),
    Pt::new(0.88, 0.18),
    Pt::new(1.04, 0.00),
    Pt::new(1.26, 0.06),
    Pt::new(1.38, 0.28),
    Pt::new(1.32, 0.45),
    Pt::new(1.50, 0.42),
];

const Z1: &[Pt] = &[
    Pt::new(1.62, 0.48),
    Pt::new(1.94, 0.50),
    Pt::new(2.14, 0.48),
    Pt::new(1.88, 0.24),
    Pt::new(1.62, 0.02),
    Pt::new(1.94, 0.00),
    Pt::new(2.22, 0.05),
];

const Z2: &[Pt] = &[
    Pt::new(2.38, 0.48),
    Pt::new(2.70, 0.50),
    Pt::new(2.90, 0.48),
    Pt::new(2.64, 0.24),
    Pt::new(2.38, 0.02),
    Pt::new(2.72, 0.00),
    Pt::new(3.04, 0.08),
];

const M_STROKE: &[Pt] = &[
    Pt::new(3.26, 0.02),
    Pt::new(3.38, 0.50),
    Pt::new(3.52, 0.94),
    Pt::new(3.72, 0.54),
    Pt::new(3.92, 0.16),
    Pt::new(4.14, 0.58),
    Pt::new(4.36, 0.94),
    Pt::new(4.48, 0.46),
    Pt::new(4.56, 0.04),
    Pt::new(4.72, 0.14),
];

const O2: &[Pt] = &[
    Pt::new(5.24, 0.44),
    Pt::new(5.08, 0.54),
    Pt::new(4.86, 0.42),
    Pt::new(4.80, 0.18),
    Pt::new(4.96, 0.00),
    Pt::new(5.18, 0.06),
    Pt::new(5.30, 0.28),
    Pt::new(5.24, 0.45),
    Pt::new(5.44, 0.40),
];

const D_BOWL: &[Pt] = &[
    Pt::new(6.00, 0.44),
    Pt::new(5.84, 0.54),
    Pt::new(5.60, 0.42),
    Pt::new(5.54, 0.18),
    Pt::new(5.70, 0.00),
    Pt::new(5.94, 0.08),
    Pt::new(6.04, 0.34),
    Pt::new(6.08, 0.72),
    Pt::new(6.14, 0.98),
    Pt::new(6.10, 0.62),
    Pt::new(6.08, 0.14),
    Pt::new(6.22, 0.00),
    Pt::new(6.38, 0.14),
];

const E_STROKE: &[Pt] = &[
    Pt::new(6.46, 0.25),
    Pt::new(6.78, 0.30),
    Pt::new(6.98, 0.42),
    Pt::new(6.82, 0.54),
    Pt::new(6.58, 0.44),
    Pt::new(6.52, 0.18),
    Pt::new(6.70, 0.00),
    Pt::new(6.96, 0.05),
    Pt::new(7.14, 0.20),
];

const L_STROKE: &[Pt] = &[
    Pt::new(7.24, 0.34),
    Pt::new(7.42, 0.72),
    Pt::new(7.52, 0.98),
    Pt::new(7.36, 0.96),
    Pt::new(7.28, 0.62),
    Pt::new(7.28, 0.16),
    Pt::new(7.42, 0.00),
    Pt::new(7.64, 0.14),
];

const I_STEM: &[Pt] = &[
    Pt::new(7.76, 0.46),
    Pt::new(7.76, 0.14),
    Pt::new(7.88, 0.00),
    Pt::new(8.06, 0.16),
];
const I_DOT: &[Pt] = &[Pt::new(7.80, 0.72), Pt::new(7.81, 0.72)];

const N_STROKE: &[Pt] = &[
    Pt::new(8.18, 0.02),
    Pt::new(8.22, 0.50),
    Pt::new(8.28, 0.42),
    Pt::new(8.48, 0.54),
    Pt::new(8.66, 0.42),
    Pt::new(8.68, 0.14),
    Pt::new(8.80, 0.00),
    Pt::new(8.96, 0.14),
];

const G_STROKE: &[Pt] = &[
    Pt::new(9.50, 0.44),
    Pt::new(9.34, 0.54),
    Pt::new(9.10, 0.42),
    Pt::new(9.06, 0.18),
    Pt::new(9.22, 0.00),
    Pt::new(9.46, 0.08),
    Pt::new(9.56, 0.44),
    Pt::new(9.52, 0.02),
    Pt::new(9.42, -0.32),
    Pt::new(9.18, -0.38),
    Pt::new(9.02, -0.22),
    Pt::new(9.20, -0.02),
    Pt::new(9.64, 0.16),
];

// Graceful sweeping calligraphic underline flourish beneath "RozzModeling"
const FLOURISH: &[Pt] = &[
    Pt::new(0.18, -0.32),
    Pt::new(2.20, -0.26),
    Pt::new(4.90, -0.28),
    Pt::new(7.60, -0.30),
    Pt::new(9.10, -0.24),
    Pt::new(9.92, -0.14),
];

const STROKES: &[Stroke] = &[
    Stroke {
        pts: R_STEM,
        weight: 1.15,
        len_scale: 1.0,
        is_dot: false,
    },
    Stroke {
        pts: R_BOWL_LEG,
        weight: 1.08,
        len_scale: 1.0,
        is_dot: false,
    },
    Stroke {
        pts: O1,
        weight: 1.00,
        len_scale: 1.0,
        is_dot: false,
    },
    Stroke {
        pts: Z1,
        weight: 0.96,
        len_scale: 1.0,
        is_dot: false,
    },
    Stroke {
        pts: Z2,
        weight: 0.96,
        len_scale: 1.0,
        is_dot: false,
    },
    Stroke {
        pts: M_STROKE,
        weight: 1.12,
        len_scale: 1.0,
        is_dot: false,
    },
    Stroke {
        pts: O2,
        weight: 1.00,
        len_scale: 1.0,
        is_dot: false,
    },
    Stroke {
        pts: D_BOWL,
        weight: 1.02,
        len_scale: 1.0,
        is_dot: false,
    },
    Stroke {
        pts: E_STROKE,
        weight: 0.98,
        len_scale: 1.0,
        is_dot: false,
    },
    Stroke {
        pts: L_STROKE,
        weight: 1.02,
        len_scale: 1.0,
        is_dot: false,
    },
    Stroke {
        pts: I_STEM,
        weight: 0.98,
        len_scale: 1.0,
        is_dot: false,
    },
    Stroke {
        pts: I_DOT,
        weight: 1.35,
        len_scale: 0.35,
        is_dot: true,
    },
    Stroke {
        pts: N_STROKE,
        weight: 1.00,
        len_scale: 1.0,
        is_dot: false,
    },
    Stroke {
        pts: G_STROKE,
        weight: 1.02,
        len_scale: 1.0,
        is_dot: false,
    },
    Stroke {
        pts: FLOURISH,
        weight: 0.62,
        len_scale: 0.85,
        is_dot: false,
    },
];

#[derive(Clone, Copy)]
struct Sample {
    x: f32,
    y: f32,
    /// Unit tangent y (negative on downstrokes -> fuller fountain-pen ink).
    dy: f32,
    /// Normalized position along this stroke [0..1] for entry/exit taper.
    s_t: f32,
    weight: f32,
    is_dot: bool,
    /// Cumulative arc-length offset at this sample.
    dist: f32,
}

fn catmull_rom(p0: Pt, p1: Pt, p2: Pt, p3: Pt, t: f32) -> Pt {
    let t2 = t * t;
    let t3 = t2 * t;
    let x = 0.5
        * (2.0 * p1.x
            + (-p0.x + p2.x) * t
            + (2.0 * p0.x - 5.0 * p1.x + 4.0 * p2.x - p3.x) * t2
            + (-p0.x + 3.0 * p1.x - 3.0 * p2.x + p3.x) * t3);
    let y = 0.5
        * (2.0 * p1.y
            + (-p0.y + p2.y) * t
            + (2.0 * p0.y - 5.0 * p1.y + 4.0 * p2.y - p3.y) * t2
            + (-p0.y + 3.0 * p1.y - 3.0 * p2.y + p3.y) * t3);
    Pt::new(x, y)
}

fn build_samples() -> (Vec<Vec<Sample>>, f32) {
    let shear = 0.14_f32;
    let mut strokes_out = Vec::with_capacity(STROKES.len());
    let mut total = 0.0_f32;

    for st in STROKES {
        let mut pts = Vec::new();
        if st.is_dot {
            let p = st.pts[0];
            pts.push(Pt::new(p.x + p.y * shear, p.y));
            pts.push(Pt::new(p.x + 0.005 + p.y * shear, p.y));
        } else {
            let n = st.pts.len();
            let steps_per_seg = 18;
            for seg in 0..(n - 1) {
                let p0 = if seg == 0 { st.pts[0] } else { st.pts[seg - 1] };
                let p1 = st.pts[seg];
                let p2 = st.pts[seg + 1];
                let p3 = if seg + 2 >= n {
                    st.pts[n - 1]
                } else {
                    st.pts[seg + 2]
                };
                let end_k = if seg == n - 2 {
                    steps_per_seg + 1
                } else {
                    steps_per_seg
                };
                for k in 0..end_k {
                    let t = k as f32 / steps_per_seg as f32;
                    let q = catmull_rom(p0, p1, p2, p3, t);
                    pts.push(Pt::new(q.x + q.y * shear, q.y));
                }
            }
        }
        let mut out = Vec::with_capacity(pts.len());
        let mut local_d = 0.0_f32;
        for i in 0..pts.len() {
            if i > 0 {
                let dx = pts[i].x - pts[i - 1].x;
                let dy = pts[i].y - pts[i - 1].y;
                local_d += (dx * dx + dy * dy).sqrt().max(0.001);
            }
            let dy = if i + 1 < pts.len() && i > 0 {
                let vx = pts[i + 1].x - pts[i - 1].x;
                let vy = pts[i + 1].y - pts[i - 1].y;
                let l = (vx * vx + vy * vy).sqrt().max(1e-4);
                vy / l
            } else {
                0.0
            };
            let s_t = i as f32 / (pts.len() - 1).max(1) as f32;
            out.push(Sample {
                x: pts[i].x,
                y: pts[i].y,
                dy,
                s_t,
                weight: st.weight,
                is_dot: st.is_dot,
                dist: total + local_d * st.len_scale,
            });
        }
        total += if st.is_dot {
            0.34
        } else {
            local_d * st.len_scale + 0.16
        };
        strokes_out.push(out);
    }
    (strokes_out, total.max(1.0))
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    if e1 < e0 {
        return 1.0 - smoothstep(e1, e0, x);
    }
    let t = ((x - e0) / (e1 - e0).max(1e-5)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn pack_rgb(r: f32, g: f32, b: f32) -> u32 {
    let ri = (r.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
    let gi = (g.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
    let bi = (b.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
    (ri << 16) | (gi << 8) | bi
}

#[inline]
fn blend_px(dst: &mut u32, r: f32, g: f32, b: f32, a: f32) {
    let a = a.clamp(0.0, 1.0);
    if a <= 0.002 {
        return;
    }
    let dr = ((*dst >> 16) & 0xff) as f32 / 255.0;
    let dg = ((*dst >> 8) & 0xff) as f32 / 255.0;
    let db = (*dst & 0xff) as f32 / 255.0;
    *dst = pack_rgb(lerp(dr, r, a), lerp(dg, g, a), lerp(db, b, a));
}

#[inline]
fn add_glow(dst: &mut u32, r: f32, g: f32, b: f32, k: f32) {
    if k <= 0.002 {
        return;
    }
    let dr = ((*dst >> 16) & 0xff) as f32 / 255.0;
    let dg = ((*dst >> 8) & 0xff) as f32 / 255.0;
    let db = (*dst & 0xff) as f32 / 255.0;
    *dst = pack_rgb(dr + r * k, dg + g * k, db + b * k);
}

#[allow(clippy::too_many_arguments)]
fn draw_aa_capsule(
    buf: &mut [u32],
    w: usize,
    h: usize,
    ax: f32,
    ay: f32,
    bx: f32,
    by: f32,
    rad: f32,
    col: (f32, f32, f32),
    alpha: f32,
) {
    let pad = rad + 2.2;
    let x0 = (ax.min(bx) - pad).floor().max(0.0) as usize;
    let x1 = (ax.max(bx) + pad).ceil().min((w - 1) as f32) as usize;
    let y0 = (ay.min(by) - pad).floor().max(0.0) as usize;
    let y1 = (ay.max(by) + pad).ceil().min((h - 1) as f32) as usize;
    let abx = bx - ax;
    let aby = by - ay;
    let ab2 = (abx * abx + aby * aby).max(1e-6);
    for py in y0..=y1 {
        let fy = py as f32 + 0.5;
        let row = py * w;
        for px in x0..=x1 {
            let fx = px as f32 + 0.5;
            let t = (((fx - ax) * abx + (fy - ay) * aby) / ab2).clamp(0.0, 1.0);
            let dx = fx - (ax + abx * t);
            let dy = fy - (ay + aby * t);
            let d = (dx * dx + dy * dy).sqrt();
            // Soft outer halo + crisp anti-aliased ink core
            let core = smoothstep(rad + 0.85, rad - 0.65, d);
            let halo = (-d * d / (rad * rad * 18.0 + 18.0)).exp() * 0.055;
            if halo > 0.002 {
                add_glow(&mut buf[row + px], 0.34, 0.72, 1.0, halo * alpha);
            }
            if core > 0.002 {
                blend_px(&mut buf[row + px], col.0, col.1, col.2, core * alpha);
            }
        }
    }
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        '3' => [
            0b01110, 0b10001, 0b00001, 0b00110, 0b00001, 0b10001, 0b01110,
        ],
        'D' => [
            0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110,
        ],
        'E' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111,
        ],
        'N' => [
            0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001,
        ],
        'G' => [
            0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110,
        ],
        'I' => [
            0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        '1' => [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        '2' => [
            0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111,
        ],
        '0' => [
            0b01110, 0b10011, 0b10101, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
        '.' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100,
        ],
        '•' => [
            0b00000, 0b00000, 0b00100, 0b01110, 0b00100, 0b00000, 0b00000,
        ],
        _ => [0; 7],
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_tracked_text(
    buf: &mut [u32],
    w: usize,
    h: usize,
    text: &str,
    cy: usize,
    scale: usize,
    tracking: usize,
    col: (f32, f32, f32),
    alpha: f32,
) {
    if alpha <= 0.005 {
        return;
    }
    let chars: Vec<char> = text.chars().collect();
    let total_w = chars.len() * (5 * scale + tracking) - tracking;
    let start_x = w.saturating_sub(total_w) / 2;
    for (ci, ch) in chars.iter().enumerate() {
        let rows = glyph_5x7(*ch);
        let gx = start_x + ci * (5 * scale + tracking);
        for (ry, bits) in rows.iter().enumerate() {
            for rx in 0..5 {
                if (bits >> (4 - rx)) & 1 == 1 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            let px = gx + rx * scale + sx;
                            let py = cy + ry * scale + sy;
                            if px < w && py < h {
                                blend_px(&mut buf[py * w + px], col.0, col.1, col.2, alpha);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Renders one frame of the Godot-style handwritten "RozzModeling" startup splash.
/// `progress` runs `0.0..=1.0` across the ~2.6 s animation timeline.
pub fn render_frame(buf: &mut Vec<u32>, w: usize, h: usize, progress: f32) {
    buf.resize(w * h, 0);
    let p = progress.clamp(0.0, 1.0);
    // Timeline:
    //   0.00..0.74: smooth calligraphic handwriting drawing
    //   0.64..0.84: subtitle & progress bar fade in
    //   0.86..1.00: gentle hold + fade out into the editor
    let write_t = smoothstep(0.02, 0.76, p);
    let sub_a = smoothstep(0.58, 0.80, p);
    let fade_out = 1.0 - smoothstep(0.90, 1.0, p);
    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.48;

    // 1. Deep obsidian-slate radial gradient background
    let min_dim = (w.min(h) as f32).max(1.0);
    for py in 0..h {
        let dy = (py as f32 - cy) / (h as f32 * 0.65);
        let row = py * w;
        for px in 0..w {
            let dx = (px as f32 - cx) / (w as f32 * 0.62);
            let r2 = dx * dx + dy * dy;
            let vig = (1.0 - r2 * 0.58).clamp(0.0, 1.0);
            let bg_r = 0.030 + vig * 0.034;
            let bg_g = 0.036 + vig * 0.044;
            let bg_b = 0.052 + vig * 0.072;
            buf[row + px] = pack_rgb(bg_r, bg_g, bg_b);
        }
    }

    // 2. Map normalized handwriting coords into viewport
    let (strokes, total_len) = build_samples();
    let target_len = write_t * total_len;
    let scale = (w as f32 * 0.58 / 10.1).min(h as f32 * 0.24);
    let origin_x = cx - 4.95 * scale;
    let origin_y = cy + 0.28 * scale;
    let base_rad = (scale * 0.040).clamp(1.4, 3.8);

    let mut nib: Option<(f32, f32)> = None;
    for st in &strokes {
        for i in 1..st.len() {
            let a = st[i - 1];
            let b = st[i];
            if a.dist > target_len {
                break;
            }
            let frac = if b.dist <= target_len {
                1.0
            } else {
                ((target_len - a.dist) / (b.dist - a.dist).max(1e-5)).clamp(0.0, 1.0)
            };
            let ax = origin_x + a.x * scale;
            let ay = origin_y - a.y * scale;
            let bx = origin_x + lerp(a.x, b.x, frac) * scale;
            let by = origin_y - lerp(a.y, b.y, frac) * scale;

            // Fountain-pen calligraphic modulation: fuller on downstrokes, lighter on upstrokes & tips
            let end_taper = if b.is_dot {
                smoothstep(0.0, 0.25, frac)
            } else {
                smoothstep(0.0, 0.06, b.s_t).min(smoothstep(1.0, 0.90, b.s_t)) * 0.35 + 0.65
            };
            let pressure = (0.72 + (-b.dy).max(0.0) * 0.42) * end_taper;
            let rad = base_rad * b.weight * pressure;

            // Subtle ivory -> ice-cyan gradient across the word
            let u = (b.x / 10.1).clamp(0.0, 1.0);
            let col = (
                lerp(0.95, 0.64, u * 0.85),
                lerp(0.97, 0.87, u * 0.65),
                lerp(1.00, 1.00, u),
            );
            draw_aa_capsule(buf, w, h, ax, ay, bx, by, rad, col, fade_out);
            nib = Some((bx, by));
        }
    }

    // 3. Soft glowing luminous pen-nib tip gliding along the active stroke
    if p < 0.80 {
        if let Some((nx, ny)) = nib {
            let spark_a = (1.0 - smoothstep(0.70, 0.80, p)) * fade_out;
            let r_halo = (min_dim * 0.055).max(16.0);
            let x0 = (nx - r_halo).floor().max(0.0) as usize;
            let x1 = (nx + r_halo).ceil().min((w - 1) as f32) as usize;
            let y0 = (ny - r_halo).floor().max(0.0) as usize;
            let y1 = (ny + r_halo).ceil().min((h - 1) as f32) as usize;
            for py in y0..=y1 {
                let dy = py as f32 + 0.5 - ny;
                let row = py * w;
                for px in x0..=x1 {
                    let dx = px as f32 + 0.5 - nx;
                    let d2 = dx * dx + dy * dy;
                    let g_soft = (-d2 / (r_halo * r_halo * 0.14)).exp() * 0.46 * spark_a;
                    let g_core = (-d2 / 14.0).exp() * 0.95 * spark_a;
                    add_glow(&mut buf[row + px], 0.48, 0.84, 1.0, g_soft);
                    add_glow(&mut buf[row + px], 1.0, 1.0, 1.0, g_core);
                }
            }
        }
    }

    // 4. Clean tracked subtitle fading in right beneath flourish
    let sub_scale = (w / 480).clamp(1, 3);
    let sub_y = (origin_y + 0.66 * scale) as usize;
    draw_tracked_text(
        buf,
        w,
        h,
        "3D ENGINE  •  1.2.0",
        sub_y.min(h.saturating_sub(24)),
        sub_scale,
        sub_scale * 3,
        (0.58, 0.72, 0.88),
        sub_a * 0.88 * fade_out,
    );

    // 5. Minimal hairline loading progress bar at bottom center
    let bar_w = (w as f32 * 0.28).round() as usize;
    let bar_h = (h / 260).clamp(2, 4);
    let bx0 = (w.saturating_sub(bar_w)) / 2;
    let by0 = (h as f32 * 0.82) as usize;
    let fill_w = (bar_w as f32 * smoothstep(0.0, 0.88, p)) as usize;
    for dy in 0..bar_h {
        let py = by0 + dy;
        if py >= h {
            break;
        }
        let row = py * w;
        for dx in 0..bar_w {
            let px = bx0 + dx;
            if dx < fill_w {
                let u = dx as f32 / bar_w.max(1) as f32;
                blend_px(
                    &mut buf[row + px],
                    lerp(0.24, 0.62, u),
                    lerp(0.65, 0.88, u),
                    1.0,
                    0.92 * fade_out,
                );
            } else {
                blend_px(&mut buf[row + px], 0.16, 0.20, 0.28, 0.55 * fade_out);
            }
        }
    }

    // 6. Smooth fade-out multiplier over dark editor tone at end
    if fade_out < 0.999 {
        let k = fade_out;
        for px in buf.iter_mut() {
            let r = ((*px >> 16) & 0xff) as f32 * k;
            let g = ((*px >> 8) & 0xff) as f32 * k;
            let b = (*px & 0xff) as f32 * k;
            *px = pack_rgb(r / 255.0, g / 255.0, b / 255.0);
        }
    }
}

/// Runs the live skippable ~2.5 s startup splash animation inside the native editor window.
#[cfg(feature = "desktop")]
pub fn play(window: &mut Window, frame: &mut Vec<u32>) {
    let total = Duration::from_millis(2550);
    let started = Instant::now();
    while window.is_open() {
        let elapsed = started.elapsed();
        if elapsed >= total {
            break;
        }
        if window.is_key_down(Key::Escape)
            || window.is_key_down(Key::Space)
            || window.is_key_down(Key::Enter)
            || window.get_mouse_down(MouseButton::Left)
        {
            break;
        }
        let (w, h) = window.get_size();
        if w < 16 || h < 16 {
            break;
        }
        let progress = (elapsed.as_secs_f32() / total.as_secs_f32()).clamp(0.0, 1.0);
        render_frame(frame, w, h, progress);
        if window.update_with_buffer(frame, w, h).is_err() {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splash_renders_clean_animation_and_optionally_dumps_frames() {
        let (w, h) = (960, 540);
        let mut buf = Vec::new();
        render_frame(&mut buf, w, h, 0.0);
        let p0 = buf[h / 2 * w + w / 2];
        render_frame(&mut buf, w, h, 0.85);
        assert_ne!(p0, 0);
        assert_eq!(buf.len(), w * h);
        // Ensure bright calligraphic ink actually drew onto the frame!
        let bright = buf.iter().filter(|&&c| ((c >> 16) & 0xff) > 160).count();
        assert!(
            bright > 1500,
            "expected bright handwritten ink pixels, got {bright}"
        );

        if let Ok(dir) = std::env::var("ROZZ_SPLASH_DUMP") {
            let out = std::path::PathBuf::from(dir);
            std::fs::create_dir_all(&out).unwrap();
            let frames = 36;
            for i in 0..frames {
                let p = i as f32 / (frames - 1) as f32;
                render_frame(&mut buf, w, h, p);
                let mut rgba = Vec::with_capacity(w * h * 4);
                for &c in &buf {
                    rgba.push(((c >> 16) & 0xff) as u8);
                    rgba.push(((c >> 8) & 0xff) as u8);
                    rgba.push((c & 0xff) as u8);
                    rgba.push(255);
                }
                crate::output::write_rgba_png_mode(
                    &out.join(format!("frame_{i:02}.png")),
                    w as u32,
                    h as u32,
                    &rgba,
                    true,
                )
                .unwrap();
            }
        }
    }
}
