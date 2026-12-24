//! Bounded byte reader for a deliberately narrow KTX2 texture profile.
//!
//! No files, URIs, graphics API or codec are used. Each mip value borrows
//! unmodified, tightly packed RGBA8 bytes (sRGB RGB, straight linear alpha).
//! This is not a Basis Universal decoder or a glTF `KHR_texture_basisu` reader.

const IDENT: &[u8; 12] = b"\xabKTX 20\xbb\r\n\x1a\n";
pub(crate) const MAX_FILE: usize = 2 * 1024 * 1024;
const MAX_KVD: usize = 16 * 1024;
const MAX_EDGE: u32 = 1024;
const MAX_BASE_TEXELS: u64 = 262_144;
const MAX_LEVELS: usize = 11; // 1 + floor(log2(MAX_EDGE))

use std::io::{self, Write};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// A required wire-format invariant is violated.
    Invalid(&'static str),
    /// A valid feature may be present, but this profile cannot represent it.
    Unsupported(&'static str),
    /// Exceeds this reader's resource budget.
    Limit(&'static str),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mip<'a> {
    pub width: u32,
    pub height: u32,
    pub rgba: &'a [u8],
}

#[derive(Debug)]
pub struct Texture<'a> {
    /// Original complete KVD, including keys, values, lengths and alignment.
    pub metadata: &'a [u8],
    /// True only when KTXorientation explicitly declared right/down. The
    /// other supported case is absent, not an assertion about the producer.
    pub explicit_rd: bool,
    levels: [Mip<'a>; MAX_LEVELS],
    len: usize,
}
impl<'a> Texture<'a> {
    /// Authored levels, largest first, retaining non-power-of-two dimensions.
    pub fn mips(&self) -> &[Mip<'a>] {
        &self.levels[..self.len]
    }
}

fn take<'a>(data: &mut &'a [u8], n: usize, what: &'static str) -> Result<&'a [u8], Error> {
    let (value, rest) = data.split_at_checked(n).ok_or(Error::Invalid(what))?;
    *data = rest;
    Ok(value)
}

fn word(header: &[u8], at: usize) -> u32 {
    // Called only with a pre-sliced fixed-size header and constant field offsets.
    u32::from_le_bytes([header[at], header[at + 1], header[at + 2], header[at + 3]])
}

// Single canonical Khronos basic descriptor used by both reading and writing.
// v2; RGBSDA, BT.709, sRGB, straight alpha; 1x1x1x1 texels in a 4-byte plane.
const DFD: [u8; 92] = {
    let mut dfd = [0; 92];
    dfd[0] = 92;
    dfd[8] = 2;
    dfd[10] = 88;
    dfd[12] = 1;
    dfd[13] = 1;
    dfd[14] = 2;
    dfd[20] = 4;
    let mut channel = 0;
    while channel < 4 {
        let sample = 28 + channel * 16;
        dfd[sample] = (channel * 8) as u8;
        dfd[sample + 2] = 7;
        // Alpha ID 15 | LINEAR qualifier 16 in an sRGB DFD.
        dfd[sample + 3] = [0, 1, 2, 31][channel];
        dfd[sample + 12] = 255;
        channel += 1;
    }
    dfd
};

fn canonical_dfd(dfd: &[u8]) -> Result<(), Error> {
    if dfd.len() < 4 || word(dfd, 0) as usize != dfd.len() {
        return Err(Error::Invalid("DFD size"));
    }
    if dfd != DFD {
        return Err(Error::Unsupported("noncanonical DFD"));
    }
    Ok(())
}

pub(crate) fn bounded_dimensions(width: u32, height: u32) -> bool {
    (1..=MAX_EDGE).contains(&width)
        && (1..=MAX_EDGE).contains(&height)
        && u64::from(width) * u64::from(height) <= MAX_BASE_TEXELS
}

/// Direct serialization of one authored, top-left, tightly packed sRGB
/// RGBA8 base level. Array/face/depth generation and compression are absent.
pub(crate) fn write_single_rgba8(
    dst: &mut impl Write,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> io::Result<()> {
    if !bounded_dimensions(width, height)
        || u64::from(width) * u64::from(height) * 4 != rgba.len() as u64
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid RGBA8 texture size",
        ));
    }
    const HEADER_LEN: usize = 80;
    const INDEX_LEN: usize = 24;
    // Sorted KTX keys; lengths include terminators, not alignment padding.
    const KVD: &[u8; 68] = b"\x12\0\0\0KTXorientation\0rd\0\0\0\
        \x27\0\0\0KTXwriter\0RozzModeling texture-convert\0\0";
    const DFD_OFFSET: usize = HEADER_LEN + INDEX_LEN;
    const KVD_OFFSET: usize = DFD_OFFSET + DFD.len();
    const DATA_OFFSET: usize = KVD_OFFSET + KVD.len();
    let mut h = [0; DFD_OFFSET];
    h[..12].copy_from_slice(IDENT);
    for (at, val) in [
        (12, 43u32),
        (16, 1),
        (20, width),
        (24, height),
        (36, 1),
        (40, 1),
        (48, DFD_OFFSET as u32),
        (52, DFD.len() as u32),
        (56, KVD_OFFSET as u32),
        (60, KVD.len() as u32),
    ] {
        h[at..at + 4].copy_from_slice(&val.to_le_bytes());
    }
    for (n, val) in [DATA_OFFSET as u64, rgba.len() as u64, rgba.len() as u64]
        .into_iter()
        .enumerate()
    {
        let at = HEADER_LEN + n * 8;
        h[at..at + 8].copy_from_slice(&val.to_le_bytes());
    }
    dst.write_all(&h)?;
    dst.write_all(&DFD)?;
    dst.write_all(KVD)?;
    dst.write_all(rgba)
}

fn metadata(mut kv: &[u8]) -> Result<bool, Error> {
    let mut previous: Option<&[u8]> = None;
    let mut explicit_rd = false;
    while !kv.is_empty() {
        let n = word(take(&mut kv, 4, "metadata record")?, 0) as usize;
        let record = take(&mut kv, n, "metadata record")?;
        let pad = take(&mut kv, (4 - n % 4) % 4, "metadata padding")?;
        if pad.iter().any(|&c| c != 0) {
            return Err(Error::Invalid("metadata padding"));
        }
        let sep = record
            .iter()
            .position(|&c| c == 0)
            .filter(|&c| c > 0)
            .ok_or(Error::Invalid("metadata key"))?;
        let key = &record[..sep];
        if std::str::from_utf8(key).is_err() || key.starts_with(&[0xef, 0xbb, 0xbf]) {
            return Err(Error::Invalid("metadata key"));
        }
        if previous.is_some_and(|p| p >= key) {
            return Err(Error::Invalid("metadata key order"));
        }
        previous = Some(key);
        let value = &record[sep + 1..];
        match key {
            b"KTXorientation" => match value {
                b"rd\0" => explicit_rd = true,
                [b'r' | b'l', b'd' | b'u', 0] => return Err(Error::Unsupported("orientation")),
                _ => return Err(Error::Invalid("orientation")),
            },
            b"KTXswizzle" => match value {
                b"rgba\0" => (),
                [r, g, b, a, 0] if [r, g, b, a].into_iter().all(|c| b"rgba01".contains(c)) => {
                    return Err(Error::Unsupported("swizzle"))
                }
                _ => return Err(Error::Invalid("swizzle")),
            },
            b"KTXwriter" => {
                let name = value.strip_suffix(&[0]).ok_or(Error::Invalid("writer"))?;
                if name.is_empty()
                    || name.contains(&0)
                    || name.starts_with(&[0xef, 0xbb, 0xbf])
                    || std::str::from_utf8(name).is_err()
                {
                    return Err(Error::Invalid("writer"));
                }
            }
            _ => return Err(Error::Unsupported("metadata key")),
        }
    }
    Ok(explicit_rd)
}

/// Read a complete embedded KTX2 document. Limits: 1024 pixels/edge,
/// 262144 base texels, 2 MiB/file, 16 KiB/metadata. No heap allocations, mip
/// synthesis, resampling, premultiplication, color conversion or row flipping.
pub fn parse(input: &[u8]) -> Result<Texture<'_>, Error> {
    if input.len() > MAX_FILE {
        return Err(Error::Limit("file bytes"));
    }
    let mut rest = input;
    let h = take(&mut rest, 80, "header")?;
    if &h[..12] != IDENT {
        return Err(Error::Invalid("identifier"));
    }
    if word(h, 12) != 43 {
        return Err(Error::Unsupported("vkFormat"));
    }
    if word(h, 44) != 0 {
        return Err(Error::Unsupported("supercompression"));
    }
    if word(h, 16) != 1 {
        return Err(Error::Invalid("typeSize"));
    }
    let (width, height) = (word(h, 20), word(h, 24));
    if width == 0 {
        return Err(Error::Invalid("width"));
    }
    if height == 0 || word(h, 28) != 0 || word(h, 32) != 0 || word(h, 36) != 1 {
        return Err(Error::Unsupported("texture shape"));
    }
    if !bounded_dimensions(width, height) {
        return Err(Error::Limit("dimensions"));
    }
    let count = word(h, 40);
    if count == 0 {
        return Err(Error::Unsupported("generate mipmaps"));
    }
    if count > width.max(height).ilog2() + 1 {
        return Err(Error::Invalid("mip count"));
    }
    let len = count as usize;
    // At most MAX_LEVELS entries after the dimension/count checks.
    let table = take(&mut rest, len * 24, "level index")?;
    if h[64..80] != [0; 16] {
        return Err(Error::Invalid("unexpected global data"));
    }
    if word(h, 48) as usize != input.len() - rest.len() {
        return Err(Error::Invalid("DFD offset"));
    }
    let dfd = take(&mut rest, word(h, 52) as usize, "DFD size")?;
    canonical_dfd(dfd)?;
    let kv_len = word(h, 60) as usize;
    if kv_len > MAX_KVD {
        return Err(Error::Limit("metadata bytes"));
    }
    let kv_offset = if kv_len == 0 {
        0
    } else {
        input.len() - rest.len()
    };
    if word(h, 56) as usize != kv_offset {
        return Err(Error::Invalid("metadata offset"));
    }
    let kv = take(&mut rest, kv_len, "metadata size")?;
    let explicit_rd = metadata(kv)?;
    let mut levels = [Mip {
        width: 0,
        height: 0,
        rgba: &[],
    }; MAX_LEVELS];
    for (i, entry) in table.as_chunks::<24>().0.iter().enumerate().rev() {
        let w = (width >> i).max(1);
        let h = (height >> i).max(1);
        let bytes = u64::from(w) * u64::from(h) * 4;
        let offset = (input.len() - rest.len()) as u64;
        // All DFD/KVD fields end on 4-byte boundaries and RGBA8 levels are
        // already 4-byte multiples. No gaps, aliases, reversed levels, trailing
        // data, or out-of-range 64-bit offsets are admissible in this profile.
        if entry[..8] != offset.to_le_bytes() {
            return Err(Error::Invalid("level layout"));
        }
        if entry[8..16] != bytes.to_le_bytes() || entry[16..] != bytes.to_le_bytes() {
            return Err(Error::Invalid("level size"));
        }
        let rgba = take(&mut rest, bytes as usize, "truncated level")?;
        levels[i] = Mip {
            width: w,
            height: h,
            rgba,
        };
    }
    if !rest.is_empty() {
        return Err(Error::Invalid("trailing data"));
    }
    Ok(Texture {
        metadata: kv,
        explicit_rd,
        levels,
        len,
    })
}

#[cfg(test)]
#[path = "ktx2_embedded_tests.rs"]
mod tests;
