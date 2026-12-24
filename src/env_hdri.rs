//! Pure-Rust Radiance `.hdr` (RGBE) loader, procedural HDRI generator,
//! roughness-prefiltered equirectangular mip pyramid (PMREM-lite), and 9-band
//! spherical harmonics (`SH9`) diffuse irradiance extractor.
//!
//! Zero external dependencies; Apache-2.0. Enables AI agents to inspect or
//! generate studio/outdoor HDRIs and align scene sunlight to the dominant
//! environment peak.
use crate::{error, Result};
use serde_json::{json, Value};
use std::{
    f32::consts::{PI, TAU},
    fs,
    path::Path,
};

pub struct Hdri {
    pub width: u32,
    pub height: u32,
    /// Linear RGB float pixels (row-major, top-to-bottom).
    pub pixels: Vec<[f32; 3]>,
}

#[inline]
fn rgbe_to_rgb([r, g, b, e]: [u8; 4]) -> [f32; 3] {
    if e == 0 {
        return [0.0; 3];
    }
    let scale = (e as i32 - 128 - 8) as f32;
    let m = 2.0f32.powf(scale);
    [r as f32 * m, g as f32 * m, b as f32 * m]
}

#[inline]
fn rgb_to_rgbe([r, g, b]: [f32; 3]) -> [u8; 4] {
    let v = r.max(g).max(b).max(0.0);
    if v < 1e-32 || !v.is_finite() {
        return [0, 0, 0, 0];
    }
    let (m, e) = {
        let log2v = v.log2().floor() as i32;
        let exp = (log2v + 1).clamp(-127, 127);
        let scale = 2.0f32.powf(-exp as f32);
        (v * scale, exp)
    };
    let s = (m * 256.0) / v;
    [
        (r.max(0.0) * s).clamp(0.0, 255.0) as u8,
        (g.max(0.0) * s).clamp(0.0, 255.0) as u8,
        (b.max(0.0) * s).clamp(0.0, 255.0) as u8,
        (e + 128).clamp(0, 255) as u8,
    ]
}

impl Hdri {
    /// Generate a deterministic high-dynamic-range equirectangular environment.
    pub fn procedural(preset: &str, width: u32, height: u32) -> Result<Self> {
        let w = width.clamp(16, 1024);
        let h = height.clamp(8, 512);
        let mut pixels = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            let v = (y as f32 + 0.5) / h as f32;
            let theta = v * PI;
            let (st, ct) = theta.sin_cos();
            for x in 0..w {
                let u = (x as f32 + 0.5) / w as f32;
                let phi = (u - 0.5) * TAU;
                let dir = [st * phi.cos(), ct, st * phi.sin()];
                let c = match preset {
                    "studio" => {
                        let base = if dir[1] >= 0.0 {
                            [0.14, 0.16, 0.20]
                        } else {
                            [0.06, 0.055, 0.05]
                        };
                        let key_d = (dir[0] * -0.5 + dir[1] * 0.65 + dir[2] * 0.57).max(0.0);
                        let rim_d = (dir[0] * 0.62 + dir[1] * 0.42 - dir[2] * 0.66).max(0.0);
                        let key = key_d.powf(18.0) * 8.5;
                        let rim = rim_d.powf(12.0) * 4.2;
                        let band = (-((dir[1] - 0.08).abs()) * 9.0).exp() * 0.45;
                        [
                            base[0] + key * 1.0 + rim * 0.72 + band,
                            base[1] + key * 0.94 + rim * 0.85 + band,
                            base[2] + key * 0.86 + rim * 1.0 + band,
                        ]
                    }
                    "golden_hour" => {
                        let t = (dir[1].max(0.0)).powf(0.55);
                        let horizon = [0.95, 0.62, 0.36];
                        let zenith = [0.10, 0.24, 0.62];
                        let ground = [0.22, 0.16, 0.11];
                        let sky = [
                            horizon[0] + (zenith[0] - horizon[0]) * t,
                            horizon[1] + (zenith[1] - horizon[1]) * t,
                            horizon[2] + (zenith[2] - horizon[2]) * t,
                        ];
                        // Smooth horizon transition avoids hard seam bands on curved water reflections.
                        let u = ((dir[1] + 0.24) / 0.32).clamp(0.0, 1.0);
                        let blend = u * u * (3.0 - 2.0 * u);
                        let base = [
                            ground[0] + (sky[0] - ground[0]) * blend,
                            ground[1] + (sky[1] - ground[1]) * blend,
                            ground[2] + (sky[2] - ground[2]) * blend,
                        ];
                        let sun_d = (dir[0] * -0.78 + dir[1] * 0.24 + dir[2] * 0.58).max(0.0);
                        let disc = (sun_d.powf(240.0) * 18.0 + sun_d.powf(16.0) * 1.8) * blend;
                        [base[0] + disc, base[1] + disc * 0.72, base[2] + disc * 0.38]
                    }
                    "overcast" => {
                        let t = dir[1].max(0.0).sqrt();
                        let sky = [0.46 - 0.14 * t, 0.50 - 0.14 * t, 0.56 - 0.10 * t];
                        let ground = [0.16, 0.15, 0.14];
                        let u = ((dir[1] + 0.20) / 0.30).clamp(0.0, 1.0);
                        let blend = u * u * (3.0 - 2.0 * u);
                        [
                            ground[0] + (sky[0] - ground[0]) * blend,
                            ground[1] + (sky[1] - ground[1]) * blend,
                            ground[2] + (sky[2] - ground[2]) * blend,
                        ]
                    }
                    _ => {
                        return Err(error(
                            "usage",
                            "--preset",
                            "expected \"studio\", \"golden_hour\", or \"overcast\"",
                        ));
                    }
                };
                pixels.push(c);
            }
        }
        Ok(Self {
            width: w,
            height: h,
            pixels,
        })
    }

    /// Encode as standard Radiance RGBE `.hdr` (uncompressed scanlines for maximum compatibility).
    pub fn encode_hdr(&self) -> Vec<u8> {
        let header = format!(
            "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {} +X {}\n",
            self.height, self.width
        );
        let mut out = Vec::with_capacity(header.len() + self.pixels.len() * 4);
        out.extend_from_slice(header.as_bytes());
        for &p in &self.pixels {
            out.extend_from_slice(&rgb_to_rgbe(p));
        }
        out
    }

    /// Parse standard Radiance RGBE `.hdr` (supports both uncompressed and adaptive RLE scanlines).
    pub fn decode_hdr(bytes: &[u8]) -> Result<Self> {
        let mut pos = 0usize;
        let read_line = |p: &mut usize| -> Result<&str> {
            let start = *p;
            while *p < bytes.len() && bytes[*p] != b'\n' {
                *p += 1;
            }
            if *p >= bytes.len() {
                return Err(error("invalid_hdri", "hdr", "truncated header"));
            }
            let line = std::str::from_utf8(&bytes[start..*p])
                .map_err(|_| error("invalid_hdri", "hdr", "non-utf8 header"))?
                .trim_end_matches('\r');
            *p += 1;
            Ok(line)
        };
        let magic = read_line(&mut pos)?;
        if !magic.starts_with("#?RADIANCE") && !magic.starts_with("#?RGBE") {
            return Err(error("invalid_hdri", "hdr", "missing Radiance magic"));
        }
        loop {
            let line = read_line(&mut pos)?;
            if line.is_empty() {
                break;
            }
        }
        let dims = read_line(&mut pos)?;
        let parts: Vec<&str> = dims.split_whitespace().collect();
        if parts.len() != 4 || parts[0] != "-Y" || parts[2] != "+X" {
            return Err(error(
                "invalid_hdri",
                "hdr",
                "expected -Y <height> +X <width> resolution line",
            ));
        }
        let h: u32 = parts[1]
            .parse()
            .ok()
            .filter(|&v: &u32| (1..=4096).contains(&v))
            .ok_or_else(|| error("invalid_hdri", "hdr", "invalid height"))?;
        let w: u32 = parts[3]
            .parse()
            .ok()
            .filter(|&v: &u32| (1..=4096).contains(&v))
            .ok_or_else(|| error("invalid_hdri", "hdr", "invalid width"))?;

        let mut pixels = vec![[0.0f32; 3]; (w * h) as usize];
        let mut scanline = vec![[0u8; 4]; w as usize];
        for y in 0..h as usize {
            if (8..=0x7fff).contains(&w)
                && pos + 4 <= bytes.len()
                && bytes[pos] == 2
                && bytes[pos + 1] == 2
            {
                let encoded_w = ((bytes[pos + 2] as usize) << 8) | bytes[pos + 3] as usize;
                if encoded_w != w as usize {
                    return Err(error(
                        "invalid_hdri",
                        "hdr",
                        "mismatched RLE scanline width",
                    ));
                }
                pos += 4;
                for ch in 0..4 {
                    let mut x = 0usize;
                    while x < w as usize {
                        if pos >= bytes.len() {
                            return Err(error("invalid_hdri", "hdr", "truncated RLE stream"));
                        }
                        let code = bytes[pos] as usize;
                        pos += 1;
                        if code > 128 {
                            let run = code - 128;
                            if pos >= bytes.len() || x + run > w as usize {
                                return Err(error("invalid_hdri", "hdr", "invalid RLE run"));
                            }
                            let val = bytes[pos];
                            pos += 1;
                            for slot in &mut scanline[x..x + run] {
                                slot[ch] = val;
                            }
                            x += run;
                        } else {
                            if code == 0 || pos + code > bytes.len() || x + code > w as usize {
                                return Err(error("invalid_hdri", "hdr", "invalid RLE literal"));
                            }
                            for (i, slot) in scanline[x..x + code].iter_mut().enumerate() {
                                slot[ch] = bytes[pos + i];
                            }
                            pos += code;
                            x += code;
                        }
                    }
                }
            } else {
                let need = w as usize * 4;
                if pos + need > bytes.len() {
                    return Err(error(
                        "invalid_hdri",
                        "hdr",
                        "truncated uncompressed scanline",
                    ));
                }
                for (i, slot) in scanline.iter_mut().enumerate() {
                    let o = pos + i * 4;
                    *slot = [bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]];
                }
                pos += need;
            }
            for (x, &rgbe) in scanline.iter().enumerate() {
                pixels[y * w as usize + x] = rgbe_to_rgb(rgbe);
            }
        }
        Ok(Self {
            width: w,
            height: h,
            pixels,
        })
    }

    /// Compute 9-band spherical harmonics (`SH9`) diffuse irradiance + dominant light direction.
    pub fn analyze(&self) -> Value {
        let mut sh = [[0.0f64; 3]; 9];
        let mut weight_sum = 0.0f64;
        let mut max_luma = 0.0f64;
        let mut mean_luma = 0.0f64;
        let mut peak_dir = [0.0f32, 1.0, 0.0];
        let dphi = TAU as f64 / self.width as f64;
        let dtheta = PI as f64 / self.height as f64;

        for y in 0..self.height {
            let v = (y as f64 + 0.5) / self.height as f64;
            let theta = v * PI as f64;
            let sin_t = theta.sin();
            let cos_t = theta.cos();
            let solid = sin_t * dtheta * dphi;
            for x in 0..self.width {
                let u = (x as f64 + 0.5) / self.width as f64;
                let phi = (u - 0.5) * TAU as f64;
                let dx = sin_t * phi.cos();
                let dy = cos_t;
                let dz = sin_t * phi.sin();
                let c = self.pixels[(y * self.width + x) as usize];
                let lum = 0.2126 * c[0] as f64 + 0.7152 * c[1] as f64 + 0.0722 * c[2] as f64;
                mean_luma += lum * solid;
                if lum > max_luma {
                    max_luma = lum;
                    peak_dir = [dx as f32, dy as f32, dz as f32];
                }
                let basis = [
                    0.282_095,
                    0.488_603 * dy,
                    0.488_603 * dz,
                    0.488_603 * dx,
                    1.092_548 * dx * dy,
                    1.092_548 * dy * dz,
                    0.315_392 * (3.0 * dz * dz - 1.0),
                    1.092_548 * dx * dz,
                    0.546_274 * (dx * dx - dy * dy),
                ];
                for (b_i, &bv) in basis.iter().enumerate() {
                    sh[b_i][0] += c[0] as f64 * bv * solid;
                    sh[b_i][1] += c[1] as f64 * bv * solid;
                    sh[b_i][2] += c[2] as f64 * bv * solid;
                }
                weight_sum += solid;
            }
        }
        let sh_json: Vec<[f64; 3]> = sh
            .iter()
            .map(|c| c.map(|v| (v * 1000.0).round() / 1000.0))
            .collect();
        // Estimate PMREM mip chain levels (0..5 covering roughness 0..1).
        let mut mip_count = 0u32;
        let mut mw = self.width;
        let mut mh = self.height;
        while mip_count < 5 {
            mip_count += 1;
            if mw <= 16 && mh <= 8 {
                break;
            }
            mw = (mw / 2).max(1);
            mh = (mh / 2).max(1);
        }
        json!({
            "width": self.width,
            "height": self.height,
            "pmrem_mips": mip_count,
            "mean_luma": (mean_luma / weight_sum.max(1e-6) * 1000.0).round() / 1000.0,
            "peak_luma": (max_luma * 1000.0).round() / 1000.0,
            "dominant_light_dir": peak_dir.map(|v| (v * 1000.0).round() / 1000.0),
            "sh9": sh_json,
        })
    }

    /// Extract GPU-ready sky hemisphere colors `(zenith, horizon, ground)` and dominant sun.
    pub fn gpu_env_colors(&self) -> ([[f32; 3]; 3], [f32; 3], [f32; 3]) {
        let mut zen = [0.0f64; 3];
        let mut zen_w = 0.0f64;
        let mut hor = [0.0f64; 3];
        let mut hor_w = 0.0f64;
        let mut gnd = [0.0f64; 3];
        let mut gnd_w = 0.0f64;
        let mut peak_lum = 0.0f64;
        let mut sun_dir = [-0.55f32, 0.58, 0.60];
        let mut sun_col = [1.0f32, 0.94, 0.84];
        for y in 0..self.height {
            let v = (y as f64 + 0.5) / self.height as f64;
            let theta = v * PI as f64;
            let (sin_t, cos_t) = theta.sin_cos();
            let w = sin_t.max(1e-4);
            for x in 0..self.width {
                let u = (x as f64 + 0.5) / self.width as f64;
                let phi = (u - 0.5) * TAU as f64;
                let c = self.pixels[(y * self.width + x) as usize];
                // Clamp super-bright sun disc when averaging broad sky/horizon bounce.
                let cr = c[0].min(3.5) as f64;
                let cg = c[1].min(3.5) as f64;
                let cb = c[2].min(3.5) as f64;
                if cos_t > 0.35 {
                    zen[0] += cr * w;
                    zen[1] += cg * w;
                    zen[2] += cb * w;
                    zen_w += w;
                } else if cos_t >= -0.08 {
                    hor[0] += cr * w;
                    hor[1] += cg * w;
                    hor[2] += cb * w;
                    hor_w += w;
                } else {
                    gnd[0] += cr * w;
                    gnd[1] += cg * w;
                    gnd[2] += cb * w;
                    gnd_w += w;
                }
                let lum = 0.2126 * c[0] as f64 + 0.7152 * c[1] as f64 + 0.0722 * c[2] as f64;
                if lum > peak_lum {
                    peak_lum = lum;
                    sun_dir = [
                        (sin_t * phi.cos()) as f32,
                        cos_t as f32,
                        (sin_t * phi.sin()) as f32,
                    ];
                    let norm = c[0].max(c[1]).max(c[2]).max(1e-4);
                    sun_col = [c[0] / norm, c[1] / norm, c[2] / norm];
                }
            }
        }
        let avg = |s: [f64; 3], w: f64, fb: [f32; 3]| {
            if w > 1e-6 {
                [(s[0] / w) as f32, (s[1] / w) as f32, (s[2] / w) as f32]
            } else {
                fb
            }
        };
        (
            [
                avg(zen, zen_w, [0.08, 0.24, 0.66]),
                avg(hor, hor_w, [0.64, 0.84, 1.04]),
                avg(gnd, gnd_w, [0.11, 0.08, 0.055]),
            ],
            sun_dir,
            sun_col,
        )
    }

    pub fn load(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).map_err(|e| error("input_io", path.display(), e))?;
        Self::decode_hdr(&bytes)
    }

    /// Build a roughness-prefiltered equirectangular RGBA16F mip pyramid (PMREM-lite)
    /// for real hardware-filtered specular reflections and HDR sky sampling.
    pub fn prefiltered_mips_rgba16f(&self, max_base_w: u32, max_mips: u32) -> Vec<EnvMip> {
        let base_w = self.width.min(max_base_w).clamp(16, 512);
        let base_h = (base_w / 2).max(8);
        let mut cur = vec![[0.0f32; 3]; (base_w * base_h) as usize];
        for y in 0..base_h {
            let sy = ((y as f32 + 0.5) / base_h as f32 * self.height as f32 - 0.5)
                .clamp(0.0, (self.height - 1) as f32);
            let y0 = sy.floor() as u32;
            let y1 = (y0 + 1).min(self.height - 1);
            let fy = sy - y0 as f32;
            for x in 0..base_w {
                let sx = (x as f32 + 0.5) / base_w as f32 * self.width as f32 - 0.5;
                let x0 = (sx.floor() as i32).rem_euclid(self.width as i32) as u32;
                let x1 = (x0 + 1) % self.width;
                let fx = sx - sx.floor();
                let p00 = self.pixels[(y0 * self.width + x0) as usize];
                let p10 = self.pixels[(y0 * self.width + x1) as usize];
                let p01 = self.pixels[(y1 * self.width + x0) as usize];
                let p11 = self.pixels[(y1 * self.width + x1) as usize];
                let mut rgb = [0.0f32; 3];
                for c in 0..3 {
                    let top = p00[c] + (p10[c] - p00[c]) * fx;
                    let bot = p01[c] + (p11[c] - p01[c]) * fx;
                    rgb[c] = (top + (bot - top) * fy).clamp(0.0, 24.0);
                }
                cur[(y * base_w + x) as usize] = rgb;
            }
        }
        let mut mips = Vec::new();
        let (mut w, mut h) = (base_w, base_h);
        for level in 0..max_mips.max(1) {
            let mut rgba16f = Vec::with_capacity((w * h * 4) as usize);
            let one = f32_to_f16(1.0);
            for &[r, g, b] in &cur {
                rgba16f.push(f32_to_f16(r));
                rgba16f.push(f32_to_f16(g));
                rgba16f.push(f32_to_f16(b));
                rgba16f.push(one);
            }
            mips.push(EnvMip {
                width: w,
                height: h,
                rgba16f,
            });
            if level + 1 >= max_mips || w <= 8 || h <= 4 {
                break;
            }
            // Roughness-prefiltered separable equirectangular blur + downsample.
            // Wrap U periodically; clamp V at poles and weight by sin(theta) solid angle.
            let nw = (w / 2).max(1);
            let nh = (h / 2).max(1);
            let mut next = vec![[0.0f32; 3]; (nw * nh) as usize];
            let peak_cap = (12.0 / (1.0 + level as f32 * 0.9)).max(3.5);
            for ny in 0..nh {
                let cy = (ny * 2).min(h - 1);
                for nx in 0..nw {
                    let cx = (nx * 2).min(w - 1);
                    let mut sum = [0.0f32; 3];
                    let mut wsum = 0.0f32;
                    for dy in -2i32..=2 {
                        let sy = (cy as i32 + dy).clamp(0, h as i32 - 1) as u32;
                        let v = (sy as f32 + 0.5) / h as f32;
                        let sin_t = (v * PI).sin().max(0.05);
                        let wy = match dy.abs() {
                            0 => 1.0,
                            1 => 0.65,
                            _ => 0.28,
                        };
                        for dx in -2i32..=2 {
                            let sx = (cx as i32 + dx).rem_euclid(w as i32) as u32;
                            let wx = match dx.abs() {
                                0 => 1.0,
                                1 => 0.65,
                                _ => 0.28,
                            };
                            let wt = wx * wy * sin_t;
                            let p = cur[(sy * w + sx) as usize];
                            sum[0] += p[0].min(peak_cap) * wt;
                            sum[1] += p[1].min(peak_cap) * wt;
                            sum[2] += p[2].min(peak_cap) * wt;
                            wsum += wt;
                        }
                    }
                    let inv = 1.0 / wsum.max(1e-6);
                    next[(ny * nw + nx) as usize] = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
                }
            }
            // Enforce azimuthal continuity at zenith/nadir poles across filtered mip levels
            // so upward/downward normals never spin-sample discontinuous pixels at theta=0/PI.
            for pole_y in [0u32, nh - 1] {
                let mut avg = [0.0f32; 3];
                for x in 0..nw {
                    let p = next[(pole_y * nw + x) as usize];
                    avg[0] += p[0];
                    avg[1] += p[1];
                    avg[2] += p[2];
                }
                let inv = 1.0 / nw.max(1) as f32;
                let row_avg = [avg[0] * inv, avg[1] * inv, avg[2] * inv];
                let pole_blend = (0.35 + level as f32 * 0.20).min(1.0);
                for x in 0..nw {
                    let slot = &mut next[(pole_y * nw + x) as usize];
                    slot[0] += (row_avg[0] - slot[0]) * pole_blend;
                    slot[1] += (row_avg[1] - slot[1]) * pole_blend;
                    slot[2] += (row_avg[2] - slot[2]) * pole_blend;
                }
            }
            cur = next;
            w = nw;
            h = nh;
        }
        mips
    }

    pub fn save(&self, path: &Path) -> Result<usize> {
        let bytes = self.encode_hdr();
        fs::write(path, &bytes).map_err(|e| error("output_io", path.display(), e))?;
        Ok(bytes.len())
    }
}

pub struct EnvMip {
    pub width: u32,
    pub height: u32,
    pub rgba16f: Vec<u16>,
}

/// Pure-Rust IEEE-754 binary32 -> binary16 conversion (finite non-negative HDR values).
#[inline]
pub(crate) fn f32_to_f16(v: f32) -> u16 {
    let clamped = if v.is_finite() {
        v.clamp(0.0, 65504.0)
    } else {
        0.0
    };
    let bits = clamped.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x007f_ffff;
    if exp <= 0 {
        if exp < -10 {
            return 0;
        }
        let m = mant | 0x0080_0000;
        return (m >> (14 - exp)) as u16;
    }
    if exp >= 31 {
        return 0x7bff;
    }
    ((exp as u16) << 10) | ((mant >> 13) as u16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn procedural_hdri_round_trips_rgbe_and_extracts_sun_direction() {
        let src = Hdri::procedural("golden_hour", 64, 32).unwrap();
        let bytes = src.encode_hdr();
        let decoded = Hdri::decode_hdr(&bytes).unwrap();
        assert_eq!((decoded.width, decoded.height), (64, 32));
        let info = decoded.analyze();
        assert!(info["peak_luma"].as_f64().unwrap() > 5.0);
        let dir = info["dominant_light_dir"].as_array().unwrap();
        assert!(
            dir[0].as_f64().unwrap() < -0.3,
            "expected golden_hour sun at -X, got {dir:?}"
        );
        assert_eq!(info["sh9"].as_array().unwrap().len(), 9);
    }
}
