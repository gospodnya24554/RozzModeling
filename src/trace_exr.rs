//! Scene-linear OpenEXR: single-part, uncompressed FLOAT RGB scanlines.
//! The channel payloads and scanline offset table follow the file layout at
//! https://openexr.com/en/latest/OpenEXRFileLayout.html.
use super::{ImageWriteResult, MAX_PIXELS, MAX_SIDE};
use glam::Vec3;
use std::{
    error::Error,
    io::{self, BufWriter, Write},
    path::Path,
};

const CHANNELS: [(u8, usize); 3] = [(b'B', 2), (b'G', 1), (b'R', 0)];

pub fn write_exr(
    path: &Path,
    width: u32,
    height: u32,
    pixels: &[Vec3],
) -> Result<(), Box<dyn Error>> {
    crate::output::write_atomic(path, exr_writer(width, height, pixels)?)
}

// Validate before legacy pathname publication or encoding into a pinned file.
pub(crate) fn exr_writer(
    width: u32,
    height: u32,
    pixels: &[Vec3],
) -> ImageWriteResult<impl FnOnce(&mut std::fs::File) -> ImageWriteResult<()> + '_> {
    let count = u64::from(width) * u64::from(height);
    if !(1..=MAX_SIDE).contains(&width)
        || !(1..=MAX_SIDE).contains(&height)
        || count > MAX_PIXELS
        || count != pixels.len() as u64
    {
        return Err("EXR pixel count or dimensions do not match the render budget".into());
    }
    if pixels
        .iter()
        .any(|p| !p.is_finite() || p.min_element() < 0.0)
    {
        return Err("EXR image contains invalid linear radiance".into());
    }
    Ok(move |file: &mut std::fs::File| {
        let mut out = BufWriter::new(file);
        encode(&mut out, width, height, pixels)?;
        out.flush()?;
        Ok(())
    })
}

fn attribute(header: &mut Vec<u8>, name: &[u8], kind: &[u8], value: &[u8]) {
    header.extend_from_slice(name);
    header.push(0);
    header.extend_from_slice(kind);
    header.push(0);
    header.extend_from_slice(&(value.len() as u32).to_le_bytes());
    header.extend_from_slice(value);
}

fn header(width: u32, height: u32) -> Vec<u8> {
    let mut header = Vec::with_capacity(384);
    header.extend_from_slice(&20_000_630u32.to_le_bytes());
    // Version 2 and no flags: regular scanlines, one part, short names.
    header.extend_from_slice(&2u32.to_le_bytes());

    let mut channels = Vec::with_capacity(CHANNELS.len() * 18 + 1);
    for (name, _) in CHANNELS {
        channels.extend_from_slice(&[name, 0]);
        channels.extend_from_slice(&2i32.to_le_bytes()); // FLOAT
        channels.extend_from_slice(&[0; 4]); // pLinear and reserved bytes
        channels.extend_from_slice(&1i32.to_le_bytes()); // xSampling
        channels.extend_from_slice(&1i32.to_le_bytes()); // ySampling
    }
    channels.push(0); // end of channel list

    let mut window = [0u8; 16]; // minimum and maximum pixel coordinates, inclusive
    window[8..12].copy_from_slice(&(width - 1).to_le_bytes());
    window[12..16].copy_from_slice(&(height - 1).to_le_bytes());

    attribute(&mut header, b"channels", b"chlist", &channels);
    attribute(&mut header, b"compression", b"compression", &[0]);
    attribute(&mut header, b"dataWindow", b"box2i", &window);
    attribute(&mut header, b"displayWindow", b"box2i", &window);
    attribute(&mut header, b"lineOrder", b"lineOrder", &[0]); // increasing Y
    attribute(
        &mut header,
        b"pixelAspectRatio",
        b"float",
        &1.0f32.to_le_bytes(),
    );
    attribute(&mut header, b"screenWindowCenter", b"v2f", &[0; 8]);
    attribute(
        &mut header,
        b"screenWindowWidth",
        b"float",
        &1.0f32.to_le_bytes(),
    );
    header.push(0); // end of attribute list
    header
}

fn encode(out: &mut impl Write, width: u32, height: u32, pixels: &[Vec3]) -> io::Result<()> {
    let header = header(width, height);
    // The validated trace limits keep the size fields in i32 (<= 49,152 bytes
    // per scanline of RGB pixels), and y in i32 (<= 4,095).
    let payload_bytes = width * 3 * 4;
    let block_bytes = u64::from(payload_bytes) + 8;
    let first_block = header.len() as u64 + u64::from(height) * 8;
    out.write_all(&header)?;

    // No backpatching or index allocation. Without compression, block offsets
    // are known before encoding the first row.
    for y in 0..height {
        out.write_all(&(first_block + u64::from(y) * block_bytes).to_le_bytes())?;
    }

    let mut channel = vec![0u8; width as usize * 4];
    for (y, row) in pixels.chunks_exact(width as usize).enumerate() {
        out.write_all(&(y as u32).to_le_bytes())?;
        out.write_all(&payload_bytes.to_le_bytes())?;
        for (_, component) in CHANNELS {
            for (sample, dst) in row.iter().zip(channel.as_chunks_mut::<4>().0) {
                *dst = sample[component].to_le_bytes();
            }
            out.write_all(&channel)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offset_table_points_to_sorted_planar_float_scanlines() {
        let pixels = [Vec3::new(4.0, 16.0, 64.0), Vec3::new(0.5, 2.0, 8.0)];
        let mut bytes = Vec::new();
        encode(&mut bytes, 1, 2, &pixels).unwrap();

        let table = header(1, 2).len();
        let first = table + 16;
        let block_bytes = 20;
        assert_eq!(bytes.len(), first + 2 * block_bytes);
        for (y, pixel) in pixels.iter().enumerate() {
            let offset = table + y * 8;
            let chunk = first + y * block_bytes;
            assert_eq!(&bytes[offset..offset + 8], &(chunk as u64).to_le_bytes());
            assert_eq!(&bytes[chunk..chunk + 4], &(y as u32).to_le_bytes());
            assert_eq!(&bytes[chunk + 4..chunk + 8], &12u32.to_le_bytes());
            let samples: Vec<f32> = bytes[chunk + 8..chunk + 20]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&word| f32::from_le_bytes(word))
                .collect();
            assert_eq!(samples, [pixel.z, pixel.y, pixel.x]);
        }
    }
}
