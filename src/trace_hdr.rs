//! RGBE encoding for scene-linear Radiance HDR images. Writes one row at a
//! time; the shared atomic writer publishes only a completely encoded frame.
use super::{ImageWriteResult, MAX_PIXELS, MAX_SIDE};
use glam::Vec3;
use std::{
    error::Error,
    io::{BufWriter, Write},
    path::Path,
};

pub fn write_hdr(
    path: &Path,
    width: u32,
    height: u32,
    pixels: &[Vec3],
) -> Result<(), Box<dyn Error>> {
    crate::output::write_atomic(path, hdr_writer(width, height, pixels)?)
}

// Validate before legacy pathname publication or encoding into a pinned file.
pub(crate) fn hdr_writer(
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
        return Err("HDR pixel count or dimensions do not match the render budget".into());
    }
    if pixels
        .iter()
        .any(|p| !p.is_finite() || p.min_element() < 0.0)
    {
        return Err("HDR image contains invalid linear radiance".into());
    }
    Ok(move |file: &mut std::fs::File| {
        let mut out = BufWriter::new(file);
        encode(&mut out, width, height, pixels)?;
        out.flush()?;
        Ok(())
    })
}

fn rgbe(v: Vec3) -> [u8; 4] {
    let max = v.max_element();
    if max < 1e-32 {
        return [0; 4];
    }
    let e = (((max.to_bits() >> 23) & 255) as i32 - 126).min(127);
    let scale = f32::from_bits(((135 - e) as u32) << 23);
    [
        (v.x * scale) as u8,
        (v.y * scale) as u8,
        (v.z * scale) as u8,
        (e + 128) as u8,
    ]
}

fn length(v: &[u8]) -> usize {
    v.iter().take(127).take_while(|&&x| x == v[0]).count()
}

fn rle(mut v: &[u8], out: &mut impl Write) -> std::io::Result<()> {
    while !v.is_empty() {
        let run = length(v);
        if run >= 4 {
            out.write_all(&[128 + run as u8, v[0]])?;
            v = &v[run..];
        } else {
            let mut lit = run;
            while lit < v.len() && lit < 128 {
                let have = length(&v[lit..]);
                if have >= 4 {
                    break;
                }
                lit = (lit + have).min(128);
            }
            out.write_all(&[lit as u8])?;
            out.write_all(&v[..lit])?;
            v = &v[lit..];
        }
    }
    Ok(())
}

fn encode(out: &mut impl Write, width: u32, height: u32, pixels: &[Vec3]) -> std::io::Result<()> {
    write!(
        out,
        "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {height} +X {width}\n"
    )?;
    let mut line = [[0_u8; 4]; MAX_SIDE as usize];
    let mut channel = [0_u8; MAX_SIDE as usize];
    let short = width < 8;
    for row in pixels.chunks_exact(width as usize) {
        if short {
            for &p in row {
                out.write_all(&rgbe(p))?;
            }
        } else {
            let [hi, lo] = (width as u16).to_be_bytes();
            out.write_all(&[2, 2, hi, lo])?;
            for (cell, &p) in line.iter_mut().zip(row) {
                *cell = rgbe(p);
            }
            for c in 0..4 {
                for (dst, src) in channel.iter_mut().zip(&line[..row.len()]) {
                    *dst = src[c];
                }
                rle(&channel[..row.len()], out)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgb_linear_radiance_above_one_survives_encoding() {
        let colors = [
            Vec3::new(256., 32., 4.),
            Vec3::splat(0.),
            Vec3::new(0.5, 0.25, 0.125),
        ];
        let mut image = Vec::new();
        encode(&mut image, 3, 1, &colors).unwrap();
        let header = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 3\n";
        assert!(image.starts_with(header));
        assert_eq!(
            &image[header.len()..],
            &[128, 16, 2, 137, 0, 0, 0, 0, 128, 64, 32, 128]
        );
    }

    #[test]
    fn rle_splits_runs_and_literal_packets_at_format_limits() {
        let mut input = vec![123; 260];
        input.extend((0..255).map(|i| i as u8));
        let mut packet = Vec::new();
        rle(&input, &mut packet).unwrap();
        assert_eq!(&packet[..6], &[255, 123, 255, 123, 134, 123]);
        assert_eq!(packet[6], 128);
        assert_eq!(packet[135], 127);
        let mut reconstructed = Vec::new();
        let mut stream = packet.as_slice();
        while let Some((&tag, payload)) = stream.split_first() {
            if tag > 128 {
                reconstructed.extend(std::iter::repeat_n(payload[0], usize::from(tag) - 128));
                stream = &payload[1..];
            } else {
                reconstructed.extend_from_slice(&payload[..usize::from(tag)]);
                stream = &payload[usize::from(tag)..];
            }
        }
        assert_eq!(reconstructed, input);
    }
}
