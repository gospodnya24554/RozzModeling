//! Strict lossless PNG input for the standalone texture converter.
//!
//! The pinned png library handles chunk checksums and zlib. Before it sees
//! any metadata, we gate all chunks that could change the meaning of the
//! stored samples. We check the raw row budget before reversing the five
//! standard byte filters; there is no gamma, palette, or alpha transform.
use crate::ktx2_embedded as ktx2;

#[derive(Debug)]
pub(crate) enum Error {
    Invalid(&'static str),
    Unsupported(&'static str),
    Limit(&'static str),
    Decode(png::DecodingError),
}

pub(crate) struct Image {
    pub width: u32,
    pub height: u32,
    pub channels: usize,
    pub srgb_intent: u8,
    pub rgba: Vec<u8>,
}

struct Profile {
    width: u32,
    height: u32,
    channels: usize,
    srgb_intent: u8,
}

fn u32be(data: &[u8]) -> u32 {
    u32::from_be_bytes(data.try_into().expect("fixed four-byte field"))
}

fn chunk<'a>(data: &mut &'a [u8]) -> Result<(&'a [u8; 4], &'a [u8]), Error> {
    let (head, rest) = data
        .split_at_checked(8)
        .ok_or(Error::Invalid("truncated PNG chunk header"))?;
    let length = u32be(&head[..4]) as usize;
    let (body, rest) = rest
        .split_at_checked(length)
        .ok_or(Error::Invalid("truncated PNG chunk payload"))?;
    *data = rest
        .get(4..)
        .ok_or(Error::Invalid("missing PNG chunk CRC"))?;
    // The streaming decoder validates all CRCs, including ancillary chunks.
    Ok((head[4..].try_into().expect("fixed chunk type"), body))
}

fn preflight(input: &[u8]) -> Result<Profile, Error> {
    if input.len() > ktx2::MAX_FILE {
        return Err(Error::Limit("PNG file bytes"));
    }
    let mut rest = input
        .strip_prefix(b"\x89PNG\r\n\x1a\n")
        .ok_or(Error::Invalid("PNG signature"))?;
    let (kind, hdr) = chunk(&mut rest)?;
    if kind != b"IHDR" || hdr.len() != 13 {
        return Err(Error::Invalid("PNG IHDR"));
    }
    let (w, h) = (u32be(&hdr[..4]), u32be(&hdr[4..8]));
    if w == 0 || h == 0 || hdr[10] != 0 || hdr[11] != 0 || hdr[12] > 1 {
        return Err(Error::Invalid("PNG IHDR fields"));
    }
    if !ktx2::bounded_dimensions(w, h) {
        return Err(Error::Limit("PNG dimensions"));
    }
    let channels = match (hdr[8], hdr[9], hdr[12]) {
        (8, 2, 0) => 3,
        (8, 6, 0) => 4,
        _ => return Err(Error::Unsupported("only non-interlaced 8-bit RGB/RGBA PNG")),
    };
    const CHROMA: [u32; 8] = [31270, 32900, 64000, 33000, 30000, 60000, 15000, 6000];
    let mut srgb = None;
    let (mut gamma, mut chroma, mut idat, mut pixels) = (false, false, false, false);
    for _ in 0..4096 {
        let (kind, body) = chunk(&mut rest)?;
        match kind {
            b"sRGB" => {
                if idat || srgb.is_some() || body.len() != 1 || body[0] > 3 {
                    return Err(Error::Invalid("invalid or misplaced sRGB chunk"));
                }
                srgb = Some(body[0]);
            }
            b"gAMA" => {
                if idat || gamma || body.len() != 4 {
                    return Err(Error::Invalid("invalid or misplaced gAMA chunk"));
                }
                if u32be(body) != 45455 {
                    return Err(Error::Unsupported("gAMA is not the standard sRGB fallback"));
                }
                gamma = true;
            }
            b"cHRM" => {
                if idat || chroma || body.len() != 32 {
                    return Err(Error::Invalid("invalid or misplaced cHRM chunk"));
                }
                if !body
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(CHROMA)
                    .all(|(value, reference)| u32::from_be_bytes(*value) == reference)
                {
                    return Err(Error::Unsupported("cHRM is not the standard sRGB fallback"));
                }
                chroma = true;
            }
            b"IDAT" => {
                idat = true;
                pixels |= !body.is_empty();
            }
            b"IEND" => {
                if !pixels || !body.is_empty() || !rest.is_empty() {
                    return Err(Error::Invalid("invalid PNG end or missing image data"));
                }
                return Ok(Profile {
                    width: w,
                    height: h,
                    channels,
                    srgb_intent: srgb.ok_or(Error::Unsupported("explicit sRGB chunk required"))?,
                });
            }
            b"IHDR" => return Err(Error::Invalid("duplicate PNG IHDR")),
            b"iCCP" | b"cICP" => return Err(Error::Unsupported("PNG color profile")),
            b"acTL" | b"fcTL" | b"fdAT" => return Err(Error::Unsupported("animated PNG")),
            b"tRNS" => return Err(Error::Unsupported("PNG color-key transparency")),
            _ => return Err(Error::Unsupported("PNG chunk outside the texture profile")),
        }
    }
    Err(Error::Limit("too many PNG chunks"))
}

fn inflate(mut input: &[u8], expect: usize, rgba_size: usize) -> Result<Vec<u8>, Error> {
    let mut options = png::DecodeOptions::default();
    options.set_ignore_adler32(false);
    options.set_skip_ancillary_crc_failures(false);
    let mut decoder = png::StreamingDecoder::new_with_options(options);
    let mut raw = Vec::with_capacity(expect.max(rgba_size));
    let mut stalled = false;
    while !input.is_empty() {
        let before = raw.len();
        // Keep each call fed from a bounded slab. Check produced bytes every
        // time, rather than allowing an oversized stream to run to the end.
        let (n, event) = decoder
            .update(&input[..input.len().min(4096)], &mut raw)
            .map_err(Error::Decode)?;
        if raw.len() > expect {
            return Err(Error::Invalid("excess PNG scanline data"));
        }
        input = &input[n..];
        if matches!(event, png::Decoded::ImageEnd) {
            return if raw.len() == expect && input.is_empty() {
                Ok(raw)
            } else {
                Err(Error::Invalid("incomplete PNG scanline data"))
            };
        }
        let blocked = n == 0 && before == raw.len();
        if stalled && blocked {
            return Err(Error::Invalid("stalled PNG decoding"));
        }
        stalled = blocked;
    }
    Err(Error::Invalid("missing PNG end"))
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let (a, b, c) = (i32::from(a), i32::from(b), i32::from(c));
    let p = a + b - c;
    let (da, db, dc) = ((p - a).abs(), (p - b).abs(), (p - c).abs());
    if da <= db && da <= dc {
        a as u8
    } else if db <= dc {
        b as u8
    } else {
        c as u8
    }
}

pub(crate) fn unfilter(raw: &mut [u8], line: usize, bpp: usize) -> Result<(), Error> {
    let stride = line + 1;
    for row in 0..raw.len() / stride {
        let (before, at) = raw.split_at_mut(row * stride);
        let filter = at[0];
        if filter == 0 {
            continue;
        }
        if filter > 4 {
            return Err(Error::Invalid("invalid PNG filter"));
        }
        let upper = before.get(before.len().saturating_sub(line)..);
        let bytes = &mut at[1..stride];
        for x in 0..bytes.len() {
            let left = x.checked_sub(bpp).map_or(0, |n| bytes[n]);
            let above = upper.and_then(|b| b.get(x)).copied().unwrap_or(0);
            let diag = x
                .checked_sub(bpp)
                .and_then(|n| upper.and_then(|b| b.get(n)))
                .copied()
                .unwrap_or(0);
            let add = match filter {
                1 => left,
                2 => above,
                3 => ((u16::from(left) + u16::from(above)) / 2) as u8,
                _ => paeth(left, above, diag),
            };
            bytes[x] = bytes[x].wrapping_add(add);
        }
    }
    Ok(())
}

pub(crate) fn decode(input: &[u8]) -> Result<Image, Error> {
    let Profile {
        width,
        height,
        channels,
        srgb_intent,
    } = preflight(input)?;
    // Safe under the dimensions and area checked before allocating.
    let width_px = width as usize;
    let height_px = height as usize;
    let line = width_px * channels;
    let stride = line + 1;
    let rgba_size = width_px * height_px * 4;
    let mut raw = inflate(input, stride * height_px, rgba_size)?;
    unfilter(&mut raw, line, channels)?;
    if channels == 4 {
        for y in 0..height_px {
            let start = y * stride + 1;
            raw.copy_within(start..start + line, y * line);
        }
        raw.truncate(rgba_size);
    } else {
        // Expand back-to-front so the single scanline/frame allocation
        // becomes the packed RGBA buffer without overwriting unread RGB.
        raw.resize(rgba_size, 0);
        for y in (0..height_px).rev() {
            for x in (0..width_px).rev() {
                let src = y * stride + 1 + x * 3;
                let dst = 4 * (y * width_px + x);
                let [r, g, b] = [raw[src], raw[src + 1], raw[src + 2]];
                raw[dst..dst + 4].copy_from_slice(&[r, g, b, 255]);
            }
        }
    }
    Ok(Image {
        width,
        height,
        channels,
        srgb_intent,
        rgba: raw,
    })
}
