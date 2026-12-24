//! RZASSET1: an external local store for independently resident native scene pages.
//! No entry contains a filename/URI. The catalog describes a complete tiling
//! of one seekable file, followed by its bounded directory. Handles are supplied
//! by the application; this crate does not resolve or open filesystem paths.
use std::io::{self, ErrorKind};

mod reader;
mod writer;
pub use reader::PackReader;
pub use writer::PackWriter;

const MAGIC: &[u8; 8] = b"RZASSET1";
const HEADER: u64 = 32;
pub const MAX_PAGES: usize = 4096;
pub const MAX_OBJECTS_PER_PAGE: usize = 256;
pub const MAX_IMAGES_PER_PAGE: usize = 16;
pub const MAX_DESCRIPTOR_BYTES: usize = 2 << 20;
pub const MAX_IMAGE_BYTES: usize = 16 << 20;
pub const MAX_PAGE_IMAGE_BYTES: usize = 32 << 20;
pub const MAX_IMAGE_TEXELS: usize = 16 << 20;
pub const MAX_PAGE_TEXELS: usize = 32 << 20;
pub const MAX_PACK_BYTES: u64 = 8 << 30;
const MAX_RECORDS: usize = MAX_PAGES * (1 + MAX_IMAGES_PER_PAGE);
const MAX_CATALOG: usize = 8 + 12 * MAX_RECORDS + (12 + 4 * MAX_IMAGES_PER_PAGE) * MAX_PAGES;
const DESCRIPTOR: u32 = 1;
const PNG: u32 = 2;

#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct Stats {
    pub pages: usize,
    pub objects: usize,
    pub unique_images: usize,
    pub image_refs: usize,
    pub file_bytes: u64,
}
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
pub struct ReadStats {
    /// Number of complete logical extent reads (not physical disk operations).
    pub reads: usize,
    pub catalog_bytes: u64,
    pub payload_bytes: u64,
}
#[derive(Debug)]
pub struct Page {
    pub descriptor: Vec<u8>,
    pub objects: usize,
    /// One owned payload per distinct record in this page, in first-use order.
    pub images: Vec<Vec<u8>>,
    /// Original native image table slots; repeated indices reuse one Image.
    pub image_slots: Vec<usize>,
}
#[derive(Debug, Copy, Clone)]
struct Record {
    kind: u32,
    at: u64,
    len: u32,
    crc: u32,
}
#[derive(Debug)]
struct Entry {
    body: u32,
    objects: u32,
    images: Vec<u32>,
}
fn bad(msg: &'static str) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, msg)
}
fn valid_len(kind: u32, len: usize) -> bool {
    len > 0
        && match kind {
            DESCRIPTOR => len <= MAX_DESCRIPTOR_BYTES,
            PNG => len <= MAX_IMAGE_BYTES,
            _ => false,
        }
}
fn word(buf: &mut Vec<u8>, n: u32) {
    buf.extend_from_slice(&n.to_le_bytes());
}

mod spatial;
pub use spatial::PayloadLru;
