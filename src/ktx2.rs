//! Pure-Rust Khronos KTX 2.0 reader/writer for uncompressed RGBA8 PBR textures
//! (`VK_FORMAT_R8G8B8A8_SRGB = 43` and `VK_FORMAT_R8G8B8A8_UNORM = 37`,
//! `supercompressionScheme = 0 / NONE`). Zero external dependencies beyond `png`.
use crate::scene::SceneError;
use flate2::{read::ZlibDecoder, write::ZlibEncoder, Compression};
use std::{
    fs::{self, OpenOptions},
    io::{Read, Write},
    path::Path,
};

fn error(code: &'static str, path: &str, message: impl ToString) -> SceneError {
    SceneError {
        code,
        path: path.to_owned(),
        message: message.to_string(),
    }
}

pub const KTX2_MAGIC: [u8; 12] = [
    0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A,
];
pub const VK_FORMAT_R8G8B8A8_UNORM: u32 = 37;
pub const VK_FORMAT_R8G8B8A8_SRGB: u32 = 43;
const HEADER_LEN: usize = 80;
const LEVEL_ENTRY_LEN: usize = 24;
const DFD_LEN: usize = 92; // 4-byte totalSize + 88-byte basic DFD for 4x8-bit RGBA
const MAX_EDGE: u32 = 4096;
const MAX_PIXELS_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ktx2Image {
    pub width: u32,
    pub height: u32,
    pub srgb: bool,
    pub rgba: Vec<u8>,
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn read_u32(bytes: &[u8], offset: usize) -> Option<u32> {
    let slice: [u8; 4] = bytes.get(offset..offset + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(slice))
}

fn read_u64(bytes: &[u8], offset: usize) -> Option<u64> {
    let slice: [u8; 8] = bytes.get(offset..offset + 8)?.try_into().ok()?;
    Some(u64::from_le_bytes(slice))
}

fn write_dfd(out: &mut Vec<u8>, srgb: bool) {
    let transfer = if srgb { 2u8 } else { 1u8 }; // 2 = sRGB, 1 = Linear
    push_u32(out, DFD_LEN as u32);
    // Descriptor block header (8 bytes)
    out.extend_from_slice(&0u16.to_le_bytes()); // vendorId = KHR
    out.extend_from_slice(&0u16.to_le_bytes()); // descriptorType = BASICFORMAT
    out.extend_from_slice(&2u16.to_le_bytes()); // versionNumber = 2
    out.extend_from_slice(&((DFD_LEN - 4) as u16).to_le_bytes()); // descriptorBlockSize
                                                                  // Basic format fields (16 bytes)
    out.push(1); // colorModel = RGBSDA
    out.push(1); // colorPrimaries = BT709
    out.push(transfer);
    out.push(0); // flags = straight alpha
    out.extend_from_slice(&[0, 0, 0, 0]); // texelBlockDimension 1x1x1x1 stored as dim-1
    out.extend_from_slice(&[4, 0, 0, 0, 0, 0, 0, 0]); // bytesPlane[0..8]
                                                      // 4 sample descriptions (16 bytes each = 64 bytes): R, G, B, A
    for (idx, channel_id) in [0u8, 1u8, 2u8, 15u8].into_iter().enumerate() {
        let bit_offset = (idx * 8) as u16;
        out.extend_from_slice(&bit_offset.to_le_bytes());
        out.push(7); // bitLength - 1 (8 bits)
        out.push(channel_id);
        out.extend_from_slice(&[0, 0, 0, 0]); // samplePosition
        push_u32(out, 0); // sampleLower
        push_u32(out, 255); // sampleUpper
    }
}

/// Encode tightly packed RGBA8 pixels into a valid Khronos KTX 2.0 byte stream.
pub fn write_rgba8(
    width: u32,
    height: u32,
    rgba: &[u8],
    srgb: bool,
) -> Result<Vec<u8>, SceneError> {
    write_rgba8_mode(width, height, rgba, srgb, false)
}

/// Encode RGBA8 pixels using KTX 2.0 ZLIB supercompression (`supercompressionScheme = 3`).
pub fn write_rgba8_zlib(
    width: u32,
    height: u32,
    rgba: &[u8],
    srgb: bool,
) -> Result<Vec<u8>, SceneError> {
    write_rgba8_mode(width, height, rgba, srgb, true)
}

fn write_rgba8_mode(
    width: u32,
    height: u32,
    rgba: &[u8],
    srgb: bool,
    compress: bool,
) -> Result<Vec<u8>, SceneError> {
    if width == 0 || height == 0 || width > MAX_EDGE || height > MAX_EDGE {
        return Err(error(
            "invalid_ktx2",
            "dimensions",
            "KTX2 dimensions must be in 1..=4096",
        ));
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .filter(|&n| n <= MAX_PIXELS_BYTES)
        .ok_or_else(|| error("budget_exceeded", "ktx2", "KTX2 image exceeds 64 MiB"))?;
    if rgba.len() != expected {
        return Err(error(
            "invalid_ktx2",
            "pixels",
            format!("expected {expected} RGBA bytes, got {}", rgba.len()),
        ));
    }
    let stored: Vec<u8> = if compress {
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(rgba)
            .map_err(|e| error("invalid_ktx2", "zlib", e))?;
        enc.finish().map_err(|e| error("invalid_ktx2", "zlib", e))?
    } else {
        rgba.to_vec()
    };
    let supercomp = if compress { 3u32 } else { 0u32 };
    let dfd_offset = (HEADER_LEN + LEVEL_ENTRY_LEN) as u32;
    let level_offset = (HEADER_LEN + LEVEL_ENTRY_LEN + DFD_LEN) as u64;
    let vk_format = if srgb {
        VK_FORMAT_R8G8B8A8_SRGB
    } else {
        VK_FORMAT_R8G8B8A8_UNORM
    };
    let mut out = Vec::with_capacity(level_offset as usize + stored.len());
    out.extend_from_slice(&KTX2_MAGIC);
    push_u32(&mut out, vk_format);
    push_u32(&mut out, 1);
    push_u32(&mut out, width);
    push_u32(&mut out, height);
    push_u32(&mut out, 0);
    push_u32(&mut out, 0);
    push_u32(&mut out, 1);
    push_u32(&mut out, 1);
    push_u32(&mut out, supercomp);
    push_u32(&mut out, dfd_offset);
    push_u32(&mut out, DFD_LEN as u32);
    push_u32(&mut out, 0);
    push_u32(&mut out, 0);
    push_u64(&mut out, 0);
    push_u64(&mut out, 0);
    push_u64(&mut out, level_offset);
    push_u64(&mut out, stored.len() as u64);
    push_u64(&mut out, rgba.len() as u64);
    write_dfd(&mut out, srgb);
    debug_assert_eq!(out.len(), level_offset as usize);
    out.extend_from_slice(&stored);
    Ok(out)
}

/// Decode an uncompressed RGBA8 Khronos KTX 2.0 texture.
pub fn read_rgba8(bytes: &[u8]) -> Result<Ktx2Image, SceneError> {
    if bytes.len() < HEADER_LEN + LEVEL_ENTRY_LEN {
        return Err(error("invalid_ktx2", "header", "truncated KTX2 header"));
    }
    if bytes[..12] != KTX2_MAGIC {
        return Err(error("invalid_ktx2", "magic", "invalid KTX 2.0 signature"));
    }
    let vk_format = read_u32(bytes, 12).unwrap_or(0);
    let srgb = match vk_format {
        VK_FORMAT_R8G8B8A8_SRGB => true,
        VK_FORMAT_R8G8B8A8_UNORM => false,
        other => {
            return Err(error(
                "unsupported_ktx2",
                "vkFormat",
                format!("unsupported vkFormat {other}; expected R8G8B8A8_UNORM (37) or SRGB (43)"),
            ));
        }
    };
    let width = read_u32(bytes, 20).unwrap_or(0);
    let height = read_u32(bytes, 24).unwrap_or(0);
    let depth = read_u32(bytes, 28).unwrap_or(0);
    let layers = read_u32(bytes, 32).unwrap_or(0);
    let faces = read_u32(bytes, 36).unwrap_or(0);
    let levels = read_u32(bytes, 40).unwrap_or(0);
    let supercomp = read_u32(bytes, 44).unwrap_or(u32::MAX);
    if width == 0 || height == 0 || width > MAX_EDGE || height > MAX_EDGE {
        return Err(error(
            "invalid_ktx2",
            "dimensions",
            "KTX2 dimensions must be in 1..=4096",
        ));
    }
    if depth != 0 || layers != 0 || faces != 1 || levels == 0 {
        return Err(error(
            "unsupported_ktx2",
            "header",
            "only 2D single-face non-array KTX2 textures are supported",
        ));
    }
    if supercomp != 0 && supercomp != 3 {
        return Err(error(
            "unsupported_ktx2",
            "supercompressionScheme",
            "only NONE (0) and ZLIB (3) KTX2 supercompression are supported",
        ));
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .filter(|&n| n <= MAX_PIXELS_BYTES)
        .ok_or_else(|| error("budget_exceeded", "ktx2", "KTX2 image exceeds 64 MiB"))?;
    let level_offset = read_u64(bytes, HEADER_LEN).unwrap_or(0) as usize;
    let level_len = read_u64(bytes, HEADER_LEN + 8).unwrap_or(0) as usize;
    let uncomp_len = read_u64(bytes, HEADER_LEN + 16).unwrap_or(0) as usize;
    if uncomp_len != expected {
        return Err(error(
            "invalid_ktx2",
            "level[0]",
            "level 0 uncompressed byte length does not match RGBA8 dimensions",
        ));
    }
    let end = level_offset
        .checked_add(level_len)
        .ok_or_else(|| error("invalid_ktx2", "level[0]", "level 0 offset overflow"))?;
    let payload = bytes
        .get(level_offset..end)
        .ok_or_else(|| error("invalid_ktx2", "level[0]", "truncated KTX2 level 0 data"))?;
    let rgba = if supercomp == 3 {
        let mut decoder = ZlibDecoder::new(payload).take((expected + 1) as u64);
        let mut decoded = Vec::with_capacity(expected);
        decoder
            .read_to_end(&mut decoded)
            .map_err(|e| error("invalid_ktx2", "zlib", e))?;
        if decoded.len() != expected {
            return Err(error(
                "invalid_ktx2",
                "zlib",
                "decompressed ZLIB payload length does not match RGBA8 dimensions",
            ));
        }
        decoded
    } else {
        if level_len != expected {
            return Err(error(
                "invalid_ktx2",
                "level[0]",
                "level 0 byte length does not match RGBA8 dimensions",
            ));
        }
        payload.to_vec()
    };
    Ok(Ktx2Image {
        width,
        height,
        srgb,
        rgba,
    })
}

pub fn export_png_to_ktx2(
    png_path: &Path,
    out_path: &Path,
    linear: bool,
    compress: bool,
) -> Result<usize, SceneError> {
    let file = fs::File::open(png_path)
        .map_err(|e| error("input_io", &png_path.display().to_string(), e))?;
    let mut decoder = png::Decoder::new(std::io::BufReader::new(file));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .map_err(|e| error("invalid_png", &png_path.display().to_string(), e))?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| error("invalid_png", &png_path.display().to_string(), e))?;
    let raw = &buf[..info.buffer_size()];
    let rgba = match info.color_type {
        png::ColorType::Rgba => raw.to_vec(),
        png::ColorType::Rgb => raw
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|&[r, g, b]| [r, g, b, 255])
            .collect(),
        png::ColorType::GrayscaleAlpha => raw
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|&[l, a]| [l, l, l, a])
            .collect(),
        png::ColorType::Grayscale => raw.iter().flat_map(|&l| [l, l, l, 255]).collect(),
        png::ColorType::Indexed => {
            return Err(error(
                "invalid_png",
                &png_path.display().to_string(),
                "indexed PNG should have been expanded",
            ));
        }
    };
    let encoded = if compress {
        write_rgba8_zlib(info.width, info.height, &rgba, !linear)?
    } else {
        write_rgba8(info.width, info.height, &rgba, !linear)?
    };
    let mut out = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(out_path)
        .map_err(|e| error("output_conflict", &out_path.display().to_string(), e))?;
    out.write_all(&encoded)
        .map_err(|e| error("output_io", &out_path.display().to_string(), e))?;
    Ok(encoded.len())
}

pub fn import_ktx2_to_png(
    ktx2_path: &Path,
    out_path: &Path,
) -> Result<(u32, u32, bool), SceneError> {
    let bytes =
        fs::read(ktx2_path).map_err(|e| error("input_io", &ktx2_path.display().to_string(), e))?;
    let image = read_rgba8(&bytes)?;
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(out_path)
        .map_err(|e| error("output_conflict", &out_path.display().to_string(), e))?;
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), image.width, image.height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    if image.srgb {
        encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    }
    let mut writer = encoder
        .write_header()
        .map_err(|e| error("output_io", &out_path.display().to_string(), e))?;
    writer
        .write_image_data(&image.rgba)
        .map_err(|e| error("output_io", &out_path.display().to_string(), e))?;
    Ok((image.width, image.height, image.srgb))
}

pub fn run_cli(args: &[String]) -> Option<Result<String, SceneError>> {
    let cmd = args.first()?.as_str();
    if cmd != "export-ktx2" && cmd != "import-ktx2" {
        return None;
    }
    let mut input: Option<&str> = None;
    let mut output: Option<&str> = None;
    let mut linear = false;
    let mut compress = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--in" if i + 1 < args.len() => {
                input = Some(&args[i + 1]);
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                output = Some(&args[i + 1]);
                i += 2;
            }
            "--linear" if cmd == "export-ktx2" => {
                linear = true;
                i += 1;
            }
            "--compress" if cmd == "export-ktx2" => {
                compress = true;
                i += 1;
            }
            other => {
                return Some(Err(error(
                    "usage",
                    other,
                    "expected --in FILE --out NEW_FILE [--linear] [--compress]",
                )));
            }
        }
    }
    let (Some(input), Some(output)) = (input, output) else {
        return Some(Err(error("usage", cmd, "both --in and --out are required")));
    };
    Some(if cmd == "export-ktx2" {
        export_png_to_ktx2(Path::new(input), Path::new(output), linear, compress).map(|bytes| {
            serde_json::json!({
                "ok": true,
                "command": "export-ktx2",
                "out": output,
                "output_bytes": bytes,
                "supercompression": if compress { "zlib" } else { "none" },
                "format": if linear { "R8G8B8A8_UNORM" } else { "R8G8B8A8_SRGB" }
            })
            .to_string()
        })
    } else {
        import_ktx2_to_png(Path::new(input), Path::new(output)).map(|(w, h, srgb)| {
            serde_json::json!({
                "ok": true,
                "command": "import-ktx2",
                "out": output,
                "width": w,
                "height": h,
                "srgb": srgb
            })
            .to_string()
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_srgb_and_linear_rgba8_and_checks_header() {
        let pixels = vec![
            255, 128, 64, 255, 12, 34, 56, 200, 0, 255, 0, 128, 1, 2, 3, 255,
        ];
        for srgb in [true, false] {
            let encoded = write_rgba8(2, 2, &pixels, srgb).unwrap();
            assert_eq!(&encoded[..12], &KTX2_MAGIC);
            let decoded = read_rgba8(&encoded).unwrap();
            assert_eq!(decoded.width, 2);
            assert_eq!(decoded.height, 2);
            assert_eq!(decoded.srgb, srgb);
            assert_eq!(decoded.rgba, pixels);
        }
        let repeated: Vec<u8> = [12, 128, 220, 255].repeat(64 * 64);
        let raw = write_rgba8(64, 64, &repeated, true).unwrap();
        let z = write_rgba8_zlib(64, 64, &repeated, true).unwrap();
        assert!(z.len() < raw.len() / 8, "raw={} z={}", raw.len(), z.len());
        let dec = read_rgba8(&z).unwrap();
        assert_eq!(dec.rgba, repeated);
    }

    #[test]
    fn rejects_corrupt_truncated_and_unsupported_ktx2_inputs() {
        assert!(read_rgba8(b"not ktx").is_err());
        let valid = write_rgba8(1, 1, &[10, 20, 30, 255], true).unwrap();
        assert!(read_rgba8(&valid[..valid.len() - 1]).is_err());
        let mut bad_fmt = valid.clone();
        bad_fmt[12..16].copy_from_slice(&999u32.to_le_bytes());
        assert_eq!(read_rgba8(&bad_fmt).unwrap_err().code, "unsupported_ktx2");
        let mut bad_comp = valid;
        bad_comp[44..48].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(read_rgba8(&bad_comp).unwrap_err().code, "unsupported_ktx2");
    }
}
