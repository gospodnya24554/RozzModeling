//! Reference-based image metrics, not a standalone fidelity judgement.
//! Dimensions are checked from IHDR before frame allocation.

use super::{issue, scratch, Checked};
use png::{BitDepth, ColorType, Decoder, Limits, Transformations};
use serde_json::{json, Value};
use std::{
    fs::{self, File},
    io::{BufReader, Read},
    path::Path,
};

const MAX_BYTES: u64 = 64 * 1024 * 1024;
const MAX_SIDE: u32 = 4096;
const MAX_PIXELS: u32 = 4096 * 2160;
const TILE: usize = 8;

struct Frame {
    width: usize,
    height: usize,
    color: ColorType,
    bytes: Vec<u8>,
}

impl Frame {
    fn sample(&self, p: usize) -> ([u8; 3], u8) {
        let (rgb, alpha) = match self.color {
            ColorType::Grayscale => ([self.bytes[p]; 3], 255),
            ColorType::GrayscaleAlpha => ([self.bytes[2 * p]; 3], self.bytes[2 * p + 1]),
            ColorType::Rgb => (self.bytes.as_chunks::<3>().0[p], 255),
            ColorType::Rgba => {
                let [r, g, b, a] = self.bytes.as_chunks::<4>().0[p];
                ([r, g, b], a)
            }
            ColorType::Indexed => unreachable!("decoder expands palette entries"),
        };
        // Compare visible code values over black; alpha has its own metric.
        let rgb = if alpha == 255 {
            rgb
        } else {
            rgb.map(|v| ((u16::from(v) * u16::from(alpha) + 127) / 255) as u8)
        };
        (rgb, alpha)
    }
}

fn decode(path: &Path, label: &str) -> Checked<Frame> {
    let io = |e: std::io::Error| crate::scene::SceneError {
        code: "quality_input_io",
        path: label.to_owned(),
        message: e.to_string(),
    };
    let meta = fs::metadata(path).map_err(io)?;
    if !meta.is_file() {
        return Err(issue(
            "quality_input_io",
            label,
            "expected a regular PNG file",
        ));
    }
    if meta.len() > MAX_BYTES {
        return Err(issue(
            "quality_image_budget",
            label,
            "PNG exceeds the 64 MiB input limit",
        ));
    }
    let file = File::open(path).map_err(io)?;
    let mut decoder = Decoder::new_with_limits(
        BufReader::new(file.take(MAX_BYTES + 1)),
        Limits {
            bytes: 16 * 1024 * 1024,
        },
    );
    decoder.set_ignore_iccp_chunk(true);
    decoder.set_ignore_text_chunk(true);
    decoder.set_transformations(Transformations::normalize_to_color8());
    let bad_png = |e: png::DecodingError| crate::scene::SceneError {
        code: "quality_png",
        path: label.to_owned(),
        message: e.to_string(),
    };
    let header = decoder.read_header_info().map_err(bad_png)?;
    let (w, h) = (header.width, header.height);
    if !(1..=MAX_SIDE).contains(&w) || !(1..=MAX_SIDE).contains(&h) || w * h > MAX_PIXELS {
        return Err(issue(
            "quality_image_budget",
            label,
            "expected dimensions up to 4096 on either side and at most 4096 x 2160 pixels",
        ));
    }
    let mut reader = decoder.read_info().map_err(bad_png)?;
    if reader.info().animation_control.is_some() {
        return Err(issue(
            "quality_png",
            label,
            "animated PNG is not a single reference image",
        ));
    }
    let n = reader.output_buffer_size();
    if n > (w * h) as usize * 4 {
        return Err(issue(
            "quality_image_budget",
            label,
            "expanded output exceeds RGBA8 budget",
        ));
    }
    let mut bytes = scratch(n)?;
    bytes.resize(n, 0);
    let image = reader.next_frame(&mut bytes).map_err(bad_png)?;
    if image.width != w
        || image.height != h
        || image.bit_depth != BitDepth::Eight
        || image.color_type == ColorType::Indexed
    {
        return Err(issue("quality_png", label, "unsupported PNG pixel layout"));
    }
    reader.finish().map_err(bad_png)?;
    bytes.truncate(image.buffer_size());
    Ok(Frame {
        width: w as usize,
        height: h as usize,
        color: image.color_type,
        bytes,
    })
}

/// Compare equal-size still PNGs. Inputs are read-only and contain no output path.
pub fn compare_png(reference: &Path, candidate: &Path) -> Checked<Value> {
    let a = decode(reference, "--reference")?;
    let b = decode(candidate, "--candidate")?;
    if (a.width, a.height) != (b.width, b.height) {
        return Err(issue(
            "quality_image_dimensions",
            "--candidate",
            "PNG dimensions must match the reference",
        ));
    }
    let pixels = a.width * a.height;
    let mut rgb_squared = 0u64;
    let mut alpha_squared = 0u64;
    let mut changed = 0usize;
    let mut max_rgb_difference = 0u8;
    let mut sum_ssim = 0.0;
    for y in (0..a.height).step_by(TILE) {
        for x in (0..a.width).step_by(TILE) {
            let mut tile = TileStats::default();
            for row in y..(y + TILE).min(a.height) {
                for col in x..(x + TILE).min(a.width) {
                    let p = row * a.width + col;
                    let ((ac, aa), (bc, ba)) = (a.sample(p), b.sample(p));
                    changed += usize::from(ac != bc || aa != ba);
                    let da = u64::from(aa.abs_diff(ba));
                    alpha_squared += da * da;
                    for i in 0..3 {
                        let diff = ac[i].abs_diff(bc[i]);
                        max_rgb_difference = max_rgb_difference.max(diff);
                        rgb_squared += u64::from(diff) * u64::from(diff);
                    }
                    tile.push(luma(ac), luma(bc));
                }
            }
            sum_ssim += tile.count * tile.ssim();
        }
    }
    let mse = rgb_squared as f64 / (pixels * 3) as f64;
    Ok(json!({
        "version":1,
        "width":a.width,"height":a.height,
        "identical":changed==0,"changed_pixels":changed,"changed_fraction":changed as f64/pixels as f64,
        "rgb_rmse":mse.sqrt(),"max_rgb_difference":max_rgb_difference,
        "alpha_rmse":(alpha_squared as f64/pixels as f64).sqrt(),
        "psnr_db":(mse > 0.0).then(|| 10.0*(255.0_f64.powi(2)/mse).log10()),
        "ssim_luma_8x8":if rgb_squared == 0 { 1.0 } else { (sum_ssim/pixels as f64).clamp(-1.,1.) },
        "method":"8-bit sample values; embedded profiles not color-managed. RGB is composited over black, alpha compared separately. PSNR null means zero RGB error. SSIM uses non-overlapping up-to-8-by-8 luminance tiles and population moments, weighted by pixel count."
    }))
}

fn luma([r, g, b]: [u8; 3]) -> f64 {
    f64::from(r) * 0.2126 + f64::from(g) * 0.7152 + f64::from(b) * 0.0722
}

#[derive(Default)]
struct TileStats {
    count: f64,
    sum: [f64; 2],
    squares: [f64; 2],
    product: f64,
}

impl TileStats {
    fn push(&mut self, a: f64, b: f64) {
        self.count += 1.;
        self.sum[0] += a;
        self.sum[1] += b;
        self.squares[0] += a * a;
        self.squares[1] += b * b;
        self.product += a * b;
    }
    fn ssim(self) -> f64 {
        const C1: f64 = 2.55 * 2.55;
        const C2: f64 = 7.65 * 7.65;
        let [a, b] = self.sum.map(|sum| sum / self.count);
        let [av, bv] = [
            self.squares[0] / self.count - a * a,
            self.squares[1] / self.count - b * b,
        ]
        .map(|v| v.max(0.));
        let covariance = self.product / self.count - a * b;
        ((2. * a * b + C1) * (2. * covariance + C2)) / ((a * a + b * b + C1) * (av + bv + C2))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, path::PathBuf};

    struct Images(PathBuf);
    impl Images {
        fn new() -> Self {
            let nonce = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let dir =
                std::env::temp_dir().join(format!("rozz-quality-{}-{nonce}", std::process::id()));
            fs::create_dir(&dir).unwrap();
            Self(dir)
        }

        fn image(
            &self,
            name: &str,
            shape: (u32, u32),
            color: png::ColorType,
            bytes: &[u8],
        ) -> PathBuf {
            let path = self.0.join(name);
            let mut e = png::Encoder::new(fs::File::create(&path).unwrap(), shape.0, shape.1);
            e.set_color(color);
            e.set_depth(png::BitDepth::Eight);
            let mut w = e.write_header().unwrap();
            w.write_image_data(bytes).unwrap();
            w.finish().unwrap();
            path
        }
    }

    impl Drop for Images {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn identical_rgb_and_rgba_have_perfect_agreement_but_no_finite_psnr() {
        let f = Images::new();
        let a = f.image("a.png", (1, 1), png::ColorType::Rgb, &[13, 25, 200]);
        let b = f.image("b.png", (1, 1), png::ColorType::Rgba, &[13, 25, 200, 255]);
        let r = compare_png(&a, &b).unwrap();
        assert_eq!(r["identical"], true);
        assert_eq!(r["changed_pixels"], 0);
        assert_eq!(r["rgb_rmse"], 0.0);
        assert_eq!(r["ssim_luma_8x8"], 1.0);
        assert!(r["psnr_db"].is_null());
    }

    #[test]
    fn identical_textured_tiles_clamp_to_exact_unit_similarity() {
        let f = Images::new();
        // Different moments on interior and partial edge tiles.
        let samples: Vec<u8> = (0..257_u32 * 269)
            .map(|i| if i % 257 < 256 { 144 } else { 199 })
            .collect();
        let a = f.image("a.png", (257, 269), png::ColorType::Grayscale, &samples);
        let report = compare_png(&a, &a).unwrap();
        assert_eq!(report["ssim_luma_8x8"], 1.0);
    }

    #[test]
    fn rejects_oversized_ihdr_before_reading_pixels() {
        let f = Images::new();
        let a = f.image("a.png", (1, 1), png::ColorType::Grayscale, &[0]);
        let b = f.0.join("huge.png");
        let header = png::Encoder::new(fs::File::create(&b).unwrap(), 8192, 8192);
        header.write_header().unwrap().finish().unwrap();
        assert_eq!(
            compare_png(&a, &b).unwrap_err().code,
            "quality_image_budget"
        );
    }

    #[test]
    fn known_one_code_value_shift_and_opposite_checkerboard() {
        let f = Images::new();
        let a = f.image("a.png", (1, 1), png::ColorType::Grayscale, &[0]);
        let b = f.image("b.png", (1, 1), png::ColorType::Grayscale, &[1]);
        let r = compare_png(&a, &b).unwrap();
        assert_eq!(r["changed_pixels"], 1);
        assert_eq!(r["rgb_rmse"], 1.0);
        assert!((r["psnr_db"].as_f64().unwrap() - 48.1308).abs() < 0.0001);
        let checker: Vec<_> = (0..64)
            .map(|i| if (i % 8 + i / 8) % 2 == 0 { 255 } else { 0 })
            .collect();
        let inverse: Vec<_> = checker.iter().map(|v| 255 - v).collect();
        let a = f.image("c.png", (8, 8), png::ColorType::Grayscale, &checker);
        let b = f.image("d.png", (8, 8), png::ColorType::Grayscale, &inverse);
        let r = compare_png(&a, &b).unwrap();
        assert_eq!(r["changed_pixels"], 64);
        assert_eq!(r["rgb_rmse"], 255.0);
        assert!(r["ssim_luma_8x8"].as_f64().unwrap() < -0.9);
    }

    #[test]
    fn changes_to_hidden_rgb_and_alpha_have_distinct_semantics() {
        let f = Images::new();
        let a = f.image("a.png", (1, 1), png::ColorType::Rgba, &[255, 0, 0, 0]);
        let b = f.image("b.png", (1, 1), png::ColorType::Rgba, &[0, 0, 0, 0]);
        assert_eq!(compare_png(&a, &b).unwrap()["identical"], true);
        let c = f.image("c.png", (1, 1), png::ColorType::Rgba, &[0, 0, 0, 128]);
        let r = compare_png(&b, &c).unwrap();
        assert_eq!(r["identical"], false);
        assert_eq!(r["rgb_rmse"], 0.0);
        assert_eq!(r["alpha_rmse"], 128.0);
    }

    #[test]
    fn mismatched_size_and_unreadable_png_are_structured_errors() {
        let f = Images::new();
        let a = f.image("a.png", (1, 1), png::ColorType::Grayscale, &[2]);
        let b = f.image("b.png", (2, 1), png::ColorType::Grayscale, &[2, 3]);
        assert_eq!(
            compare_png(&a, &b).unwrap_err().code,
            "quality_image_dimensions"
        );
        fs::write(&b, b"not a PNG").unwrap();
        assert_eq!(compare_png(&a, &b).unwrap_err().code, "quality_png");
    }
}
