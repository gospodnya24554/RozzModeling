//! Seamless, deterministic procedural PBR texture generator (albedo, tangent
//! normal map, and glTF ORM: R=AO, G=Roughness, B=Metallic). Zero external
//! dependencies so 1 KB recipes produce rich tileable PBR sets on demand.
use std::f32::consts::TAU;

pub const PRESETS: &[&str] = &["brick", "stone", "oak", "sand", "brushed_bronze", "scales"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PbrPreset {
    Brick,
    Stone,
    Oak,
    Sand,
    BrushedBronze,
    Scales,
}

impl PbrPreset {
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name.to_ascii_lowercase().as_str() {
            "brick" => Self::Brick,
            "stone" => Self::Stone,
            "oak" | "wood" => Self::Oak,
            "sand" => Self::Sand,
            "brushed_bronze" | "bronze" => Self::BrushedBronze,
            "scales" | "reptile" => Self::Scales,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Brick => "brick",
            Self::Stone => "stone",
            Self::Oak => "oak",
            Self::Sand => "sand",
            Self::BrushedBronze => "brushed_bronze",
            Self::Scales => "scales",
        }
    }
}

pub struct PbrTextureSet {
    pub size: u32,
    pub albedo_srgb: Vec<u8>,
    pub normal_rgb: Vec<u8>,
    pub orm_rgb: Vec<u8>,
}

fn hash2(x: i32, y: i32, period: i32, seed: u32) -> f32 {
    let wx = x.rem_euclid(period) as u32;
    let wy = y.rem_euclid(period) as u32;
    let mut h = wx.wrapping_mul(374_761_393)
        ^ wy.wrapping_mul(668_265_263)
        ^ seed.wrapping_mul(2_246_822_519);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    (h >> 8) as f32 * (1.0 / 16_777_216.0)
}

fn tile_noise(u: f32, v: f32, period: i32, seed: u32) -> f32 {
    let x = u * period as f32;
    let y = v * period as f32;
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = x - ix as f32;
    let fy = y - iy as f32;
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sy = fy * fy * (3.0 - 2.0 * fy);
    let a = hash2(ix, iy, period, seed);
    let b = hash2(ix + 1, iy, period, seed);
    let c = hash2(ix, iy + 1, period, seed);
    let d = hash2(ix + 1, iy + 1, period, seed);
    let ab = a + (b - a) * sx;
    let cd = c + (d - c) * sx;
    ab + (cd - ab) * sy
}

fn fbm_tile(u: f32, v: f32, base_period: i32, octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm = 0.0f32;
    let mut p = base_period;
    for oct in 0..octaves {
        sum += tile_noise(u, v, p, seed.wrapping_add(oct * 97)) * amp;
        norm += amp;
        amp *= 0.5;
        p *= 2;
    }
    sum / norm.max(1e-6)
}

fn voronoi_edge(u: f32, v: f32, cells: i32, seed: u32) -> (f32, f32) {
    let x = u * cells as f32;
    let y = v * cells as f32;
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let mut f1 = 9.0f32;
    let mut f2 = 9.0f32;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let cx = ix + dx;
            let cy = iy + dy;
            let ox = hash2(cx, cy, cells, seed);
            let oy = hash2(cx, cy, cells, seed ^ 0x5bd1_e995);
            let px = cx as f32 + 0.15 + 0.70 * ox - x;
            let py = cy as f32 + 0.15 + 0.70 * oy - y;
            let d = (px * px + py * py).sqrt();
            if d < f1 {
                f2 = f1;
                f1 = d;
            } else if d < f2 {
                f2 = d;
            }
        }
    }
    (f1, (f2 - f1).clamp(0.0, 1.0))
}

fn linear_to_srgb_u8(v: f32) -> u8 {
    let c = v.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Generate a seamless RGBA8 PBR texture set (`albedo_srgb`, `normal_rgb`, `orm_rgb`).
pub fn generate(preset: PbrPreset, size: u32, seed: u32) -> Result<PbrTextureSet, &'static str> {
    if !(64..=1024).contains(&size) {
        return Err("texture size must be in 64..=1024");
    }
    let n = size as usize;
    let total = n * n;
    let mut heights = vec![0.0f32; total];
    let mut albedo_srgb = vec![0u8; total * 4];
    let mut orm_rgb = vec![0u8; total * 4];

    let normal_strength = match preset {
        PbrPreset::Brick => 7.0,
        PbrPreset::Stone => 5.5,
        PbrPreset::Oak => 2.0,
        PbrPreset::Sand => 3.8,
        PbrPreset::BrushedBronze => 0.75,
        PbrPreset::Scales => 7.2,
    };

    for y in 0..n {
        let v = (y as f32 + 0.5) / n as f32;
        for x in 0..n {
            let u = (x as f32 + 0.5) / n as f32;
            let i = y * n + x;

            let (rgb, h, ao, rough, metal) = match preset {
                PbrPreset::Brick => {
                    let rows = 8.0;
                    let cols = 4.0;
                    let ry = v * rows;
                    let row_idx = ry.floor() as i32;
                    let fy = ry - row_idx as f32;
                    let offset = if row_idx.rem_euclid(2) == 0 { 0.0 } else { 0.5 };
                    let rx = u * cols + offset;
                    let col_idx = rx.floor() as i32;
                    let fx = rx - col_idx as f32;

                    let grain = fbm_tile(u, v, 16, 4, seed);
                    let chip = (fbm_tile(u, v, 32, 3, seed ^ 0x31) - 0.5) * 0.04;
                    let mx = smoothstep(0.03, 0.09, fx + chip)
                        * (1.0 - smoothstep(0.91, 0.97, fx + chip));
                    let my = smoothstep(0.05, 0.14, fy + chip)
                        * (1.0 - smoothstep(0.86, 0.95, fy + chip));
                    let mask = mx * my;

                    let brick_id = hash2(col_idx, row_idx, 8, seed ^ 0x77);
                    let warm = mix3([0.36, 0.11, 0.06], [0.56, 0.21, 0.10], brick_id);
                    let brick_col = mix3(warm, [0.26, 0.09, 0.05], grain * 0.45);
                    let mortar_col = mix3([0.46, 0.43, 0.37], [0.34, 0.32, 0.28], grain);
                    let height = mask * (0.72 + 0.28 * grain) + (1.0 - mask) * 0.18 * grain;
                    let ao = (0.36 + 0.64 * mask).clamp(0.0, 1.0);
                    let col = mix3(mortar_col, brick_col, mask);
                    let col = [
                        col[0] * (0.72 + 0.28 * ao),
                        col[1] * (0.72 + 0.28 * ao),
                        col[2] * (0.72 + 0.28 * ao),
                    ];
                    let rough = 0.72 + 0.20 * (1.0 - mask) + (grain - 0.5) * 0.12;
                    (col, height, ao, rough, 0.0)
                }
                PbrPreset::Stone => {
                    let f = fbm_tile(u, v, 6, 5, seed);
                    let (d1, edge) = voronoi_edge(u, v, 6, seed ^ 0x91);
                    let crack = smoothstep(0.02, 0.16, edge);
                    let strata = (v * TAU * 4.0 + f * 3.8).sin() * 0.5 + 0.5;
                    let height = (f * 0.55 + strata * 0.20 + (1.0 - d1).clamp(0.0, 1.0) * 0.25)
                        * (0.45 + 0.55 * crack);
                    let ao = (0.35 + 0.65 * crack) * (0.72 + 0.28 * f);
                    let base = mix3(
                        [0.16, 0.16, 0.17],
                        [0.46, 0.43, 0.39],
                        f * 0.75 + strata * 0.25,
                    );
                    let base = mix3(base, [0.30, 0.26, 0.20], (1.0 - crack) * 0.45);
                    let col = [base[0] * ao, base[1] * ao, base[2] * ao];
                    let rough = 0.58 + 0.32 * (1.0 - f) + 0.10 * (1.0 - crack);
                    (col, height, ao, rough, 0.0)
                }
                PbrPreset::Oak => {
                    let planks = 4.0;
                    let px = u * planks;
                    let plank_idx = px.floor() as i32;
                    let fx = px - plank_idx as f32;
                    let seam = smoothstep(0.015, 0.045, fx) * (1.0 - smoothstep(0.955, 0.985, fx));
                    let p_seed = hash2(plank_idx, 0, 8, seed ^ 0x22);
                    let warp = fbm_tile(u, v, 4, 4, seed ^ 0x44) * 0.55;
                    let rings = ((u * 26.0 + p_seed * 9.0 + warp * 5.0) * TAU).sin() * 0.5 + 0.5;
                    let fine = fbm_tile(u, v, 24, 3, seed ^ 0x55);
                    let height = seam * (0.55 + rings * 0.30 + fine * 0.15);
                    let ao = 0.42 + 0.58 * seam;
                    let light_wood = mix3([0.28, 0.16, 0.08], [0.44, 0.27, 0.13], p_seed);
                    let dark_ring = [
                        light_wood[0] * 0.52,
                        light_wood[1] * 0.48,
                        light_wood[2] * 0.44,
                    ];
                    let col = mix3(dark_ring, light_wood, rings * 0.72 + fine * 0.28);
                    let col = [col[0] * ao, col[1] * ao, col[2] * ao];
                    let rough = 0.38 + 0.34 * (1.0 - rings) + 0.20 * (1.0 - seam);
                    (col, height, ao, rough, 0.0)
                }
                PbrPreset::Sand => {
                    let warp = fbm_tile(u, v, 4, 3, seed) * 1.1;
                    let ripple = ((v * 10.0 + warp * 1.8) * TAU).sin() * 0.5 + 0.5;
                    let grain = fbm_tile(u, v, 32, 3, seed ^ 0x88);
                    let sparkle = hash2(x as i32, y as i32, size as i32, seed ^ 0xaa);
                    let height = ripple * 0.75 + grain * 0.25;
                    let ao = 0.72 + 0.28 * ripple;
                    let col = mix3(
                        [0.52, 0.40, 0.24],
                        [0.78, 0.65, 0.43],
                        ripple * 0.6 + grain * 0.4,
                    );
                    let rough = if sparkle > 0.992 {
                        0.28
                    } else {
                        0.76 + 0.18 * (1.0 - ripple)
                    };
                    (col, height, ao, rough, 0.0)
                }
                PbrPreset::BrushedBronze => {
                    let streak = fbm_tile(u * 0.12, v, 12, 3, seed);
                    let patina_noise = fbm_tile(u, v, 4, 3, seed ^ 0x66);
                    let patina = smoothstep(0.66, 0.84, patina_noise);
                    let height = streak * 0.72 + (1.0 - patina) * 0.28;
                    let bronze = mix3([0.58, 0.37, 0.18], [0.86, 0.62, 0.34], streak);
                    let oxide = [0.16, 0.28, 0.23];
                    let col = mix3(bronze, oxide, patina * 0.68);
                    let ao = 0.84 + 0.16 * height;
                    let rough = (0.16 + 0.20 * (1.0 - streak)) * (1.0 - patina) + 0.72 * patina;
                    let metal = (1.0 - patina) * 0.96 + patina * 0.20;
                    (col, height, ao, rough, metal)
                }
                PbrPreset::Scales => {
                    let sx = u * 10.0;
                    let sy = v * 12.0;
                    let row = sy.floor() as i32;
                    let fy = sy - row as f32;
                    let ox = if row.rem_euclid(2) == 0 { 0.0 } else { 0.5 };
                    let rx = sx + ox;
                    let col_i = rx.floor() as i32;
                    let fx = rx - col_i as f32;
                    let dx = (fx - 0.5) * 2.0;
                    let dy = (fy - 0.5) * 2.0;
                    let dist = (dx * dx * 1.1 + dy * dy * 1.35).sqrt();
                    let dome = (1.0 - dist.min(1.0)).powf(0.55);
                    let edge = smoothstep(0.76, 0.98, dist);
                    let jitter = hash2(col_i, row, 16, seed ^ 0xc7);
                    let micro = fbm_tile(u, v, 24, 3, seed ^ 0x19);
                    let height = dome * (0.78 + 0.22 * micro) * (1.0 - edge * 0.65);
                    let ao = (0.30 + 0.70 * dome).clamp(0.0, 1.0);
                    let base = mix3(
                        [0.14, 0.24, 0.14],
                        [0.34, 0.42, 0.20],
                        jitter * 0.6 + dome * 0.4,
                    );
                    let crest = mix3(base, [0.56, 0.44, 0.22], dome * dome * 0.45);
                    let col = [
                        crest[0] * (0.35 + 0.65 * ao),
                        crest[1] * (0.35 + 0.65 * ao),
                        crest[2] * (0.35 + 0.65 * ao),
                    ];
                    let rough = 0.28 + 0.48 * edge + (micro - 0.5) * 0.08;
                    (col, height, ao, rough, 0.05)
                }
            };

            heights[i] = h;
            let p4 = i * 4;
            albedo_srgb[p4] = linear_to_srgb_u8(rgb[0]);
            albedo_srgb[p4 + 1] = linear_to_srgb_u8(rgb[1]);
            albedo_srgb[p4 + 2] = linear_to_srgb_u8(rgb[2]);
            albedo_srgb[p4 + 3] = 255;

            orm_rgb[p4] = to_u8(ao);
            orm_rgb[p4 + 1] = to_u8(rough);
            orm_rgb[p4 + 2] = to_u8(metal);
            orm_rgb[p4 + 3] = 255;
        }
    }

    // Periodic central-difference tangent-space normal map (OpenGL +Y up).
    let mut normal_rgb = vec![0u8; total * 4];
    let h_at = |x: i32, y: i32| -> f32 {
        let wx = x.rem_euclid(n as i32) as usize;
        let wy = y.rem_euclid(n as i32) as usize;
        heights[wy * n + wx]
    };
    for y in 0..n as i32 {
        for x in 0..n as i32 {
            let gx = (h_at(x + 1, y) - h_at(x - 1, y)) * normal_strength;
            let gy = (h_at(x, y + 1) - h_at(x, y - 1)) * normal_strength;
            let nx = -gx;
            let ny = gy;
            let nz = 1.0f32;
            let inv = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();
            let p4 = (y as usize * n + x as usize) * 4;
            normal_rgb[p4] = to_u8(nx * inv * 0.5 + 0.5);
            normal_rgb[p4 + 1] = to_u8(ny * inv * 0.5 + 0.5);
            normal_rgb[p4 + 2] = to_u8(nz * inv * 0.5 + 0.5);
            normal_rgb[p4 + 3] = 255;
        }
    }

    Ok(PbrTextureSet {
        size,
        albedo_srgb,
        normal_rgb,
        orm_rgb,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_preset_produces_valid_seamless_pbr_maps() {
        for &name in PRESETS {
            let preset = PbrPreset::parse(name).expect(name);
            let set = generate(preset, 64, 17).unwrap();
            assert_eq!(set.albedo_srgb.len(), 64 * 64 * 4);
            assert_eq!(set.normal_rgb.len(), 64 * 64 * 4);
            assert_eq!(set.orm_rgb.len(), 64 * 64 * 4);
            // Normal Z channel must always point outward (> 127).
            assert!(set
                .normal_rgb
                .as_chunks::<4>()
                .0
                .iter()
                .all(|px| px[2] > 127));
            // Deterministic repeat.
            let set2 = generate(preset, 64, 17).unwrap();
            assert_eq!(set.albedo_srgb, set2.albedo_srgb);
            assert_eq!(set.normal_rgb, set2.normal_rgb);
            assert_eq!(set.orm_rgb, set2.orm_rgb);
        }
        assert!(generate(PbrPreset::Brick, 32, 1).is_err());
    }
}
