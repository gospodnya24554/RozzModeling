//! Offline authored color data at bounded resolutions of the stock-top atlas.
//! The generic scene PNG path is unchanged. A strict result seeds an ordinary
//! Image cache before its handle can escape to an eventual material consumer.
use super::{Budget, Data, Fault, Image, Pixels, Shape};
use base64::{engine::general_purpose::STANDARD, Engine};
use flate2::{Decompress, FlushDecompress, Status};
use serde::{de::Error as _, Deserialize, Deserializer, Serialize, Serializer};
use std::sync::{Arc, OnceLock};

const LEGACY_MAX_BYTES: usize = 256 * 1024;
const MAX_CHUNKS: usize = 1024;
const SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";
const LARGE_IHDR_PREFIX: &[u8] = b"\0\0\0\rIHDR\0\0\x01\0\0\0\x01\0";
const INVALID: Fault = Fault(
    "invalid_stock_top_texture",
    "invalid stock-top PNG chunks, checksum or scanlines",
);
const UNSUPPORTED: Fault = Fault(
    "unsupported_stock_top_texture",
    "expected non-interlaced square 64x64, 128x128 or 256x256 RGB8 or opaque RGBA8 PNG with explicit sRGB and simple metadata",
);
const LIMIT: Fault = Fault(
    "texture_budget",
    "stock-top PNG exceeds its source or memory budget",
);

#[derive(Clone, Copy, Debug)]
struct Profile {
    shape: Shape,
    first_idat: usize,
    end_idat: usize,
    compressed_bytes: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct StockTopPng {
    // No code can get this Image without the strict once-lock path below.
    image: Image,
    profile: Result<Profile, Fault>,
    #[cfg(test)]
    decoder_entries: Arc<std::sync::atomic::AtomicUsize>,
}

impl PartialEq for StockTopPng {
    fn eq(&self, other: &Self) -> bool {
        self.image == other.image
    }
}

impl StockTopPng {
    // 256x256 RGBA scanlines take 262,400 bytes before zlib and chunk
    // overhead. The extra room does not raise the 64x64 or 128x128 cap.
    pub(crate) const MAX_BYTES: usize = 272 * 1024;

    pub(crate) fn source_byte_limit(bytes: &[u8]) -> usize {
        // This is only a size allowance. A matching prefix does not waive
        // the authenticated IHDR, complete chunk or decoded pixel checks.
        if bytes
            .strip_prefix(SIGNATURE)
            .is_some_and(|rest| rest.starts_with(LARGE_IHDR_PREFIX))
        {
            Self::MAX_BYTES
        } else {
            LEGACY_MAX_BYTES
        }
    }

    fn store(bytes: Vec<u8>, profile: Result<Profile, Fault>) -> Self {
        Self {
            image: Image(Arc::new(Data {
                external: false,
                bytes: bytes.into_boxed_slice(),
                decoded: OnceLock::new(),
            })),
            profile,
            #[cfg(test)]
            decoder_entries: Default::default(),
        }
    }

    #[cfg(any(
        test,
        all(
            target_os = "linux",
            target_arch = "x86_64",
            target_pointer_width = "64"
        ),
        all(target_os = "windows", target_arch = "x86_64")
    ))]
    pub(crate) fn from_bytes(bytes: Vec<u8>) -> Result<Self, Fault> {
        let profile = preflight(&bytes)?;
        Ok(Self::store(bytes, Ok(profile)))
    }

    #[cfg(any(
        test,
        all(
            target_os = "linux",
            target_arch = "x86_64",
            target_pointer_width = "64"
        ),
        all(target_os = "windows", target_arch = "x86_64")
    ))]
    pub(crate) fn extent(&self) -> Result<[usize; 2], Fault> {
        let shape = self.profile?.shape;
        Ok([shape.w, shape.h])
    }

    pub(crate) fn charge(&self, budget: &mut Budget) -> Result<(), Fault> {
        // Strict metadata/CRC were checked without inflation. Charge the
        // same source bytes and texels as any independent native image.
        self.profile?;
        budget.charge(self.image.bytes())
    }

    pub(crate) fn image(&self) -> Result<&Image, Fault> {
        let profile = self.profile?;
        self.image
            .0
            .decoded
            .get_or_init(|| {
                #[cfg(test)]
                self.decoder_entries
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                decode(self.image.bytes(), profile)
            })
            .as_ref()
            .map_err(|e| *e)?;
        Ok(&self.image)
    }

    #[cfg(feature = "desktop")]
    pub(crate) fn matches_image_identity(&self, id: &super::ImageIdentity) -> bool {
        id.matches(&self.image)
    }

    #[cfg(feature = "desktop")]
    pub(crate) fn same_storage(&self, other: &Self) -> bool {
        self.image.same_storage(&other.image)
    }

    #[cfg(feature = "desktop")]
    pub(crate) fn encoded_len(&self) -> usize {
        self.image.bytes().len().div_ceil(3) * 4
    }

    #[cfg(feature = "desktop")]
    pub(crate) fn retained_heap_bytes(&self) -> usize {
        // History charges each handle independently. Include the maximum
        // retained decode buffer for this shape even if the cache is cold.
        // This is the same scanline capacity, including the spare byte, as
        // the strict decoder; querying history never performs inflation.
        let decode_capacity = self.profile.as_ref().map_or(0, |p| {
            let shape = p.shape;
            (shape.w * shape.channels + 1) * shape.h + 1
        });
        self.image
            .retained_bytes()
            .max(self.image.bytes().len() + decode_capacity)
    }

    #[cfg(test)]
    pub(crate) fn decode_entries(&self) -> usize {
        self.decoder_entries
            .load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl Serialize for StockTopPng {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.image.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for StockTopPng {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let encoded = String::deserialize(deserializer)?;
        if encoded.len() > Self::MAX_BYTES.div_ceil(3) * 4 {
            return Err(D::Error::custom(LIMIT.1));
        }
        let bytes = STANDARD.decode(encoded).map_err(D::Error::custom)?;
        // Keep the bounded metadata result for Scene's typed path. Encoding
        // errors remain JSON errors; malformed image contents don't.
        let profile = preflight(&bytes);
        Ok(Self::store(bytes, profile))
    }
}

struct Chunk<'a> {
    kind: &'a [u8; 4],
    body: &'a [u8],
    crc: u32,
}

fn take_chunk<'a>(data: &mut &'a [u8]) -> Result<Chunk<'a>, Fault> {
    let (head, rest) = data.split_at_checked(8).ok_or(INVALID)?;
    let size = u32::from_be_bytes(head[..4].try_into().expect("chunk length"));
    let size = usize::try_from(size).map_err(|_| INVALID)?;
    let (body, rest) = rest.split_at_checked(size).ok_or(INVALID)?;
    let (crc, rest) = rest.split_at_checked(4).ok_or(INVALID)?;
    *data = rest;
    Ok(Chunk {
        kind: head[4..].try_into().expect("chunk kind"),
        body,
        crc: u32::from_be_bytes(crc.try_into().expect("chunk CRC")),
    })
}

fn check_crc(chunk: &Chunk<'_>) -> Result<(), Fault> {
    let mut crc = crc32fast::Hasher::new();
    crc.update(chunk.kind);
    crc.update(chunk.body);
    (crc.finalize() == chunk.crc).then_some(()).ok_or(INVALID)
}

fn preflight(input: &[u8]) -> Result<Profile, Fault> {
    if input.len() > StockTopPng::source_byte_limit(input) {
        return Err(LIMIT);
    }
    let mut rest = input.strip_prefix(SIGNATURE).ok_or(INVALID)?;
    let ihdr = take_chunk(&mut rest)?;
    check_crc(&ihdr)?;
    let h: &[u8; 13] = ihdr.body.try_into().map_err(|_| INVALID)?;
    if ihdr.kind != b"IHDR" {
        return Err(INVALID);
    }
    let w = u32::from_be_bytes(h[..4].try_into().expect("IHDR width"));
    let height = u32::from_be_bytes(h[4..8].try_into().expect("IHDR height"));
    if w == 0 || height == 0 || h[10] != 0 || h[11] != 0 || h[12] > 1 {
        return Err(INVALID);
    }
    if !matches!(w, 64 | 128 | 256) || height != w || h[12] != 0 {
        return Err(UNSUPPORTED);
    }
    let channels = match (h[8], h[9]) {
        (8, 2) => 3,
        (8, 6) => 4,
        _ => return Err(UNSUPPORTED),
    };
    let shape = Shape {
        w: w as usize,
        h: height as usize,
        channels,
    };
    const CHROMA: [u32; 8] = [31270, 32900, 64000, 33000, 30000, 60000, 15000, 6000];
    let (mut srgb, mut gamma, mut chroma) = (false, false, false);
    let (mut first_idat, mut end_idat, mut compressed_bytes) = (None, 0, 0usize);
    for _ in 0..MAX_CHUNKS {
        let start = input.len() - rest.len();
        let chunk = take_chunk(&mut rest)?;
        check_crc(&chunk)?;
        let Chunk { kind, body, .. } = chunk;
        match kind {
            b"sRGB" => {
                if first_idat.is_some() || srgb || body.len() != 1 || body[0] > 3 {
                    return Err(INVALID);
                }
                srgb = true;
            }
            b"gAMA" => {
                if first_idat.is_some() || gamma || body.len() != 4 {
                    return Err(INVALID);
                }
                if body != 45_455u32.to_be_bytes() {
                    return Err(UNSUPPORTED);
                }
                gamma = true;
            }
            b"cHRM" => {
                if first_idat.is_some() || chroma || body.len() != 32 {
                    return Err(INVALID);
                }
                if !body
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(CHROMA)
                    .all(|(value, expected)| u32::from_be_bytes(*value) == expected)
                {
                    return Err(UNSUPPORTED);
                }
                chroma = true;
            }
            b"IDAT" => {
                first_idat.get_or_insert(start);
                end_idat = input.len() - rest.len();
                compressed_bytes = compressed_bytes.checked_add(body.len()).ok_or(LIMIT)?;
            }
            b"IEND" => {
                if !body.is_empty() || !rest.is_empty() || compressed_bytes == 0 {
                    return Err(INVALID);
                }
                if !srgb {
                    return Err(UNSUPPORTED);
                }
                return Ok(Profile {
                    shape,
                    first_idat: first_idat.ok_or(INVALID)?,
                    end_idat,
                    compressed_bytes,
                });
            }
            b"IHDR" => return Err(INVALID),
            // Includes ICC, tRNS, APNG, newer color profiles and private
            // metadata. Don't silently assign sRGB to ambiguous input.
            _ => return Err(UNSUPPORTED),
        }
    }
    Err(LIMIT)
}

fn decode(input: &[u8], profile: Profile) -> Result<Pixels, Fault> {
    let shape = profile.shape;
    // At most 256x256, 3 or 4 channels. The spare byte detects excess raw
    // output without allowing an attacker-controlled Vec to grow.
    let line = shape.w * shape.channels;
    let stride = line + 1;
    let expected = stride * shape.h;
    let mut raw = Vec::new();
    raw.try_reserve_exact(expected + 1).map_err(|_| LIMIT)?;
    raw.resize(expected + 1, 0);
    let mut inflater = Decompress::new(true);
    let mut finished = false;
    let mut idat = input
        .get(profile.first_idat..profile.end_idat)
        .ok_or(INVALID)?;
    while !idat.is_empty() {
        // Preflight already authenticated the same immutable chunks.
        let mut remaining = take_chunk(&mut idat)?.body;
        while !remaining.is_empty() {
            if finished {
                return Err(INVALID);
            }
            let (read, written) = (inflater.total_in(), inflater.total_out());
            let output = raw.get_mut(written as usize..).ok_or(INVALID)?;
            let status = inflater
                .decompress(remaining, output, FlushDecompress::None)
                .map_err(|_| INVALID)?;
            let consumed = (inflater.total_in() - read) as usize;
            if inflater.total_out() > expected as u64
                || (consumed == 0 && inflater.total_out() == written && status != Status::StreamEnd)
            {
                return Err(INVALID);
            }
            remaining = remaining.get(consumed..).ok_or(INVALID)?;
            finished = status == Status::StreamEnd;
        }
    }
    if !finished {
        let output = raw
            .get_mut(inflater.total_out() as usize..)
            .ok_or(INVALID)?;
        finished = inflater
            .decompress(&[], output, FlushDecompress::Finish)
            .map_err(|_| INVALID)?
            == Status::StreamEnd;
    }
    if !finished
        || inflater.total_in() != profile.compressed_bytes as u64
        || inflater.total_out() != expected as u64
    {
        return Err(INVALID);
    }
    raw.truncate(expected);
    crate::texture_png::unfilter(&mut raw, line, shape.channels).map_err(|_| INVALID)?;
    for row in 0..shape.h {
        let start = row * stride + 1;
        raw.copy_within(start..start + line, row * line);
    }
    raw.truncate(line * shape.h);
    if shape.channels == 4 && raw.as_chunks::<4>().0.iter().any(|rgba| rgba[3] != 255) {
        return Err(UNSUPPORTED);
    }
    Ok(Pixels {
        shape,
        bytes: raw,
        has_trns: false,
        forward_normals: OnceLock::new(),
    })
}
