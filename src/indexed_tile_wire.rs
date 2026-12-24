//! RZIMT1 vocabulary and positioned regular-file reads. No filesystem mapping.
#[cfg(windows)]
use crate::stock_top_texture_command::IndexedInput;
use crate::{
    error,
    scene::{Geometry, Material, Object, SceneError},
    Result,
};
use glam::Vec3;
use serde::Serialize;
#[cfg(target_os = "linux")]
use std::{
    fs::{self, File, Metadata, OpenOptions},
    os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt},
};
use std::{io, mem::size_of, path::Path};

#[path = "indexed_tile_pack.rs"]
pub(super) mod pack;

const MAGIC: &[u8; 8] = b"RZIMT1\0\0";
const HEADER_BYTES: usize = 64;
const ENTRY_BYTES: usize = 64;
const MAX_ENTRIES: usize = 1024;
pub(super) const MAX_VERTICES: usize = 1024;
pub(super) const MAX_TRIANGLES: usize = 2048;
const MAX_SOURCE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_RECEIPT_READS: usize = 18; // two metadata reads + at most 8 visits * 2
pub(super) const MAX_PAYLOAD: usize = 24 * MAX_VERTICES + 12 * MAX_TRIANGLES;

fn format(why: &'static str) -> SceneError {
    error("indexed_format", "--atlas", why)
}

fn checksum(why: &'static str) -> SceneError {
    error("indexed_checksum", "--atlas", why)
}

fn geometry(why: &'static str) -> SceneError {
    error("indexed_geometry", "--atlas", why)
}

pub(super) fn allocated<T>(count: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(count).map_err(|_| {
        error(
            "indexed_budget",
            "indexed",
            "could not reserve bounded storage",
        )
    })?;
    Ok(v)
}

#[cfg(target_os = "linux")]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Stamp {
    dev: u64,
    ino: u64,
    pub(super) len: u64,
    mode: u32,
    modified: [i64; 2],
    changed: [i64; 2],
}

#[cfg(target_os = "linux")]
impl Stamp {
    pub(super) fn regular(m: &Metadata) -> Option<Self> {
        m.is_file().then(|| Self {
            dev: m.dev(),
            ino: m.ino(),
            len: m.len(),
            mode: m.mode(),
            modified: [m.mtime(), m.mtime_nsec()],
            changed: [m.ctime(), m.ctime_nsec()],
        })
    }

    pub(super) fn same_inode(&self, other: Self) -> bool {
        self.dev == other.dev && self.ino == other.ino
    }
}

#[derive(Default, Serialize)]
pub(super) struct Receipt {
    pub(super) logical_reads: usize,
    pub(super) logical_bytes: u64,
    pub(super) positioned_read_calls: usize,
    pub(super) positioned_bytes: u64,
    pub(super) read_ranges: Vec<[u64; 2]>,
}

#[cfg(target_os = "linux")]
impl Receipt {
    /// Commit one real worker read at the ordered main-thread demand point.
    pub(super) fn absorb_tile(&mut self, entry: Entry, other: Self) -> Result<()> {
        let bytes = entry.bytes as u64;
        if self.read_ranges.len() >= MAX_RECEIPT_READS
            || other.read_ranges.as_slice() != [[entry.offset, bytes]]
            || other.logical_reads != 1
            || other.logical_bytes != bytes
            || other.positioned_read_calls == 0
            || other.positioned_bytes != bytes
        {
            return Err(format(
                "invalid positioned prefetch receipt for selected extent",
            ));
        }
        self.logical_reads += 1;
        self.logical_bytes += bytes;
        self.positioned_read_calls += other.positioned_read_calls;
        self.positioned_bytes += other.positioned_bytes;
        self.read_ranges.push([entry.offset, bytes]);
        Ok(())
    }
}

pub(super) struct Source<'a> {
    #[cfg(target_os = "linux")]
    file: File,
    #[cfg(windows)]
    file: IndexedInput<'a>,
    pub(super) path: &'a Path,
    #[cfg(target_os = "linux")]
    pub(super) stamp: Stamp,
    pub(super) receipt: Receipt,
}

#[cfg(target_os = "linux")]
fn check_stamp(file: &File, path: &Path, stamp: Stamp) -> Result<()> {
    let handle = file.metadata().ok().as_ref().and_then(Stamp::regular);
    let pathname = fs::symlink_metadata(path)
        .ok()
        .as_ref()
        .and_then(Stamp::regular);
    if handle == Some(stamp) && pathname == handle {
        Ok(())
    } else {
        Err(error(
            "indexed_changed",
            path.display(),
            "the input was changed, replaced or truncated",
        ))
    }
}

#[cfg(all(target_os = "linux", feature = "desktop"))]
pub(super) struct SourceWitness {
    file: File,
    path: std::path::PathBuf,
    stamp: Stamp,
}

#[cfg(all(target_os = "linux", feature = "desktop"))]
impl SourceWitness {
    pub(super) fn check(&self) -> Result<()> {
        check_stamp(&self.file, &self.path, self.stamp)
    }
}

#[cfg(target_os = "linux")]
impl<'a> Source<'a> {
    pub(super) fn open(path: &'a Path) -> Result<Self> {
        // Linux x86-64 ABI: only direct non-blocking regular-file handles.
        const O_NOFOLLOW: i32 = 0o400000;
        const O_NONBLOCK: i32 = 0o4000;
        let failed = |e: io::Error| error("indexed_source", path.display(), e);
        let meta = fs::symlink_metadata(path).map_err(failed)?;
        let stamp = Stamp::regular(&meta).ok_or_else(|| {
            error(
                "indexed_source",
                path.display(),
                "expected an explicit regular file, not a link",
            )
        })?;
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(O_NOFOLLOW | O_NONBLOCK)
            .open(path)
            .map_err(failed)?;
        let source = Self {
            file,
            path,
            stamp,
            receipt: Receipt::default(),
        };
        source.check()?;
        Ok(source)
    }

    pub(super) fn open_named(path: &'a Path, _: &'static str) -> Result<Self> {
        Self::open(path)
    }

    pub(super) fn same_file(&self, other: &Self) -> bool {
        self.stamp.same_inode(other.stamp)
    }

    pub(super) fn fork_for_prefetch(&self) -> Result<Self> {
        self.check()?;
        let copy = Self {
            file: self
                .file
                .try_clone()
                .map_err(|e| error("indexed_source", self.path.display(), e))?,
            path: self.path,
            stamp: self.stamp,
            receipt: Receipt::default(),
        };
        copy.check()?;
        Ok(copy)
    }

    pub(super) fn check(&self) -> Result<()> {
        check_stamp(&self.file, self.path, self.stamp)
    }

    /// Once per native viewer session. The UI can check identities without
    /// reopening a pathname or reading any selected payload itself.
    #[cfg(feature = "desktop")]
    pub(super) fn witness(&self) -> Result<SourceWitness> {
        self.check()?;
        let witness = SourceWitness {
            file: self
                .file
                .try_clone()
                .map_err(|why| error("indexed_source", self.path.display(), why))?,
            path: self.path.to_path_buf(),
            stamp: self.stamp,
        };
        witness.check()?;
        Ok(witness)
    }

    pub(super) fn len(&self) -> u64 {
        self.stamp.len
    }

    fn read_at(&mut self, dst: &mut [u8], offset: u64) -> io::Result<usize> {
        self.file.read_at(dst, offset)
    }
}

#[cfg(windows)]
impl<'a> Source<'a> {
    pub(super) fn open_named(path: &'a Path, flag: &'static str) -> Result<Self> {
        Ok(Self {
            file: IndexedInput::open(path, flag)?,
            path,
            receipt: Receipt::default(),
        })
    }

    pub(super) fn len(&self) -> u64 {
        self.file.len()
    }

    pub(super) fn same_file(&self, other: &Self) -> bool {
        self.file.same_file(&other.file)
    }

    pub(super) fn check(&self) -> Result<()> {
        self.file.check()
    }

    fn read_at(&mut self, dst: &mut [u8], offset: u64) -> io::Result<usize> {
        self.file.read_at(dst, offset)
    }
}

impl Source<'_> {
    // All supported platforms take the same checked ranges and commit a
    // logical read only after the actual positioned bytes have been verified.
    pub(super) fn read(&mut self, at: u64, dst: &mut [u8]) -> Result<()> {
        self.check()?;
        let len = dst.len() as u64;
        if at.checked_add(len).is_none_or(|end| end > self.len()) {
            return Err(format("selected read crosses the declared file extent"));
        }
        if self.receipt.read_ranges.len() >= MAX_RECEIPT_READS {
            return Err(error(
                "indexed_budget",
                "route",
                "too many requests in the bounded route",
            ));
        }
        let mut position = 0;
        while position < dst.len() {
            self.receipt.positioned_read_calls += 1;
            match self.read_at(&mut dst[position..], at + position as u64) {
                Ok(0) => {
                    self.check()?;
                    return Err(format("unexpected end of a selected range"));
                }
                Ok(n) => {
                    self.receipt.positioned_bytes += n as u64;
                    position += n;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => self.check()?,
                Err(e) => {
                    self.check()?;
                    return Err(error("indexed_source", self.path.display(), e));
                }
            }
        }
        self.check()?;
        self.receipt.logical_bytes += len;
        self.receipt.logical_reads += 1;
        self.receipt.read_ranges.push([at, len]);
        Ok(())
    }
}

const fn crc_table() -> [u32; 256] {
    let mut table = [0; 256];
    let mut i = 0;
    while i < table.len() {
        let mut v = i as u32;
        let mut bit = 0;
        while bit < 8 {
            v = (v >> 1) ^ if v & 1 != 0 { 0xedb88320 } else { 0 };
            bit += 1;
        }
        table[i] = v;
        i += 1;
    }
    table
}
const CRC: [u32; 256] = crc_table();

fn fold(initial: u32, data: &[u8]) -> u32 {
    data.iter().fold(initial, |acc, &v| {
        (acc >> 8) ^ CRC[((acc as u8) ^ v) as usize]
    })
}
fn crc32(data: &[u8]) -> u32 {
    !fold(u32::MAX, data)
}

pub(super) fn rgba_crc32(pixels: &[u32]) -> u32 {
    !pixels.iter().fold(u32::MAX, |acc, &pixel| {
        let [_, r, g, b] = pixel.to_be_bytes();
        fold(acc, &[r, g, b, 255])
    })
}

fn u32le(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("bounded fixed field"))
}
fn u64le(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().expect("bounded fixed field"))
}
fn num(bytes: &[u8], at: usize) -> f32 {
    f32::from_bits(u32le(bytes, at))
}
fn xyz(bytes: &[u8], at: usize) -> Vec3 {
    Vec3::new(num(bytes, at), num(bytes, at + 4), num(bytes, at + 8))
}

#[derive(Clone, Copy)]
pub(super) struct Entry {
    vertices: usize,
    triangles: usize,
    crc: u32,
    offset: u64,
    pub(super) bytes: usize,
    material: Material,
}

pub(super) struct Catalog {
    pub(super) entries: Vec<Entry>,
    pub(super) directory_staging_bytes: usize,
}

impl Catalog {
    pub(super) fn read(source: &mut Source<'_>) -> Result<Self> {
        if !(HEADER_BYTES as u64..=MAX_SOURCE_BYTES).contains(&source.len()) {
            return Err(format(
                "expected a bounded RZIMT1 file no larger than 64 MiB",
            ));
        }
        let mut header = [0; HEADER_BYTES];
        source.read(0, &mut header)?;
        if &header[..8] != MAGIC {
            return Err(format(
                "expected RZIMT1; legacy and height atlases are not compatible",
            ));
        }
        if crc32(&header[..60]) != u32le(&header, 60) {
            return Err(checksum("invalid indexed header checksum"));
        }
        let count = u32le(&header, 16) as usize;
        if u32le(&header, 8) as usize != HEADER_BYTES
            || u32le(&header, 12) != 0
            || !(1..=MAX_ENTRIES).contains(&count)
            || u32le(&header, 20) as usize != ENTRY_BYTES
            || u64le(&header, 24) != HEADER_BYTES as u64
            || u64le(&header, 32) != source.len()
            || header[44..60].iter().any(|&b| b != 0)
        {
            return Err(format("invalid indexed header bounds or reserved fields"));
        }
        let len = count
            .checked_mul(ENTRY_BYTES)
            .ok_or_else(|| format("directory size overflow"))?;
        let mut end = (HEADER_BYTES as u64)
            .checked_add(len as u64)
            .filter(|&end| end < source.len())
            .ok_or_else(|| format("directory crosses indexed extent"))?;
        let mut directory = allocated(len)?;
        directory.resize(len, 0);
        source.read(HEADER_BYTES as u64, &mut directory)?;
        if crc32(&directory) != u32le(&header, 40) {
            return Err(checksum("invalid indexed directory checksum"));
        }
        let (rows, tail) = directory.as_chunks::<ENTRY_BYTES>();
        if !tail.is_empty() || rows.len() != count {
            return Err(format("indexed directory is not made of whole entries"));
        }
        let mut entries = allocated(count)?;
        for (ordinal, row) in rows.iter().enumerate() {
            let vertices = u32le(row, 4) as usize;
            let triangles = u32le(row, 8) as usize;
            let offset = u64le(row, 16);
            let bytes = u32le(row, 24) as usize;
            let material = Material {
                base_color: xyz(row, 32),
                roughness: num(row, 44),
                metallic: num(row, 48),
            };
            let canonical_bytes = vertices
                .checked_mul(24)
                .and_then(|a| triangles.checked_mul(12).and_then(|b| a.checked_add(b)));
            if u32le(row, 0) as usize != ordinal
                || !(3..=MAX_VERTICES).contains(&vertices)
                || !(1..=MAX_TRIANGLES).contains(&triangles)
                || bytes > MAX_PAYLOAD
                || canonical_bytes != Some(bytes)
                || offset != end
                || u32le(row, 28) != 0
                || row[52..].iter().any(|&b| b != 0)
                || !material.base_color.is_finite()
                || material.base_color.min_element() < 0.
                || material.base_color.max_element() > 1.
                || !(0.0..=1.0).contains(&material.roughness)
                || !(0.0..=1.0).contains(&material.metallic)
            {
                return Err(format(
                    "invalid indexed entry bounds, material, order or payload offset",
                ));
            }
            end = offset
                .checked_add(bytes as u64)
                .filter(|&next| next <= source.len())
                .ok_or_else(|| format("payload range overflow or outside file"))?;
            entries.push(Entry {
                vertices,
                triangles,
                crc: u32le(row, 12),
                offset,
                bytes,
                material,
            });
        }
        if end != source.len() {
            return Err(format("indexed atlas has trailing bytes or a gap"));
        }
        Ok(Self {
            entries,
            directory_staging_bytes: directory.capacity(),
        })
    }

    pub(super) fn retained_bytes(&self) -> usize {
        self.entries.capacity() * size_of::<Entry>()
    }
}

impl Entry {
    #[cfg(all(target_os = "linux", feature = "desktop", test))]
    pub(super) fn extent(&self) -> [u64; 2] {
        [self.offset, self.bytes as u64]
    }

    pub(super) fn read_validated(&self, source: &mut Source<'_>, dst: &mut [u8]) -> Result<()> {
        if dst.len() != self.bytes {
            return Err(format(
                "selected staging does not match the validated extent",
            ));
        }
        source.read(self.offset, dst)?;
        if crc32(dst) != self.crc {
            return Err(checksum("invalid selected indexed tile checksum"));
        }
        self.validate_payload_geometry(dst)
    }

    fn validate_payload_geometry(&self, dst: &[u8]) -> Result<()> {
        let (vertices, faces) = dst.split_at(self.vertices * 24);
        let (vertex_records, vertex_tail) = vertices.as_chunks::<24>();
        let (face_records, face_tail) = faces.as_chunks::<12>();
        if !vertex_tail.is_empty()
            || !face_tail.is_empty()
            || vertex_records.len() != self.vertices
            || face_records.len() != self.triangles
        {
            return Err(format(
                "indexed payload is not made of whole vertices and triangles",
            ));
        }
        for v in vertex_records {
            let p = xyz(v, 0);
            let n = xyz(v, 12);
            if !p.is_finite() || p.abs().max_element() > 8192. || !n.is_normalized() {
                return Err(geometry(
                    "positions must be finite and in range, normals must be finite unit vectors",
                ));
            }
        }
        let mut used = [false; MAX_VERTICES];
        for face in face_records {
            let indices = [0, 4, 8].map(|at| u32le(face, at) as usize);
            let [a, b, c] = indices;
            if indices.iter().any(|&i| i >= self.vertices) || a == b || b == c || c == a {
                return Err(geometry(
                    "selected tile has an invalid index or incomplete triangle",
                ));
            }
            let [a, b, c] = indices.map(|i| {
                used[i] = true;
                xyz(&vertex_records[i], 0)
            });
            if (b - a).cross(c - a).length_squared() < 1e-24 {
                return Err(geometry("selected tile has a degenerate triangle"));
            }
        }
        if used[..self.vertices].contains(&false) {
            return Err(geometry("selected tile contains an unreferenced vertex"));
        }
        Ok(())
    }

    pub(super) fn object(&self, id: usize, validated: &[u8]) -> Result<Object> {
        if validated.len() != self.bytes {
            return Err(format("cached tile does not match its validated extent"));
        }
        let (verts, faces) = validated.split_at(self.vertices * 24);
        let (vertex_records, vertex_tail) = verts.as_chunks::<24>();
        let (index_records, index_tail) = faces.as_chunks::<4>();
        if !vertex_tail.is_empty()
            || !index_tail.is_empty()
            || vertex_records.len() != self.vertices
            || index_records.len() != self.triangles * 3
        {
            return Err(format(
                "cached tile is not made of whole vertices and indices",
            ));
        }
        let mut positions = allocated(self.vertices)?;
        let mut normals = allocated(self.vertices)?;
        let mut indices = allocated(self.triangles * 3)?;
        for v in vertex_records {
            positions.push(xyz(v, 0));
            normals.push(xyz(v, 12));
        }
        indices.extend(index_records.iter().map(|x| u32le(x, 0)));
        #[cfg(all(target_os = "linux", test, feature = "desktop"))]
        super::view::geometry_backings(
            1,
            0,
            3,
            (positions.capacity() + normals.capacity()) * size_of::<glam::Vec3>()
                + indices.capacity() * size_of::<u32>(),
            (positions.len() + normals.len()) * size_of::<glam::Vec3>()
                + indices.len() * size_of::<u32>(),
            0,
        );
        Ok(Object {
            double_sided: false,
            id: format!("t{id:04}"),
            position: Vec3::ZERO,
            geometry: Geometry::Mesh {
                positions,
                indices,
                normals,
                uv: Vec::new(),
            },
            material: self.material,
            base_color_texture: None,
            normal_texture: None,
            metallic_roughness_texture: None,
        })
    }
}

#[cfg(test)]
#[path = "indexed_tile_wire_io_tests.rs"]
mod io_tests;
