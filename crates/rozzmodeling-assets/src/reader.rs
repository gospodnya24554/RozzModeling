use super::*;
use std::io::{Read, Seek, SeekFrom};

pub struct PackReader<R> {
    file: R,
    records: Vec<Record>,
    pages: Vec<Entry>,
    stats: Stats,
    io: ReadStats,
}
impl<R: Read + Seek> PackReader<R> {
    pub fn open(mut file: R) -> io::Result<Self> {
        let size = file.seek(SeekFrom::End(0))?;
        if !(HEADER..=MAX_PACK_BYTES).contains(&size) {
            return Err(bad("asset store file size out of range"));
        }
        file.seek(SeekFrom::Start(0))?;
        let mut header = [0; HEADER as usize];
        file.read_exact(&mut header)?;
        if &header[..8] != MAGIC || header[24..] != [0; 8] {
            return Err(bad("expected RZASSET1 header"));
        }
        let start = u64::from_le_bytes(header[8..16].try_into().unwrap());
        let n = u32::from_le_bytes(header[16..20].try_into().unwrap()) as usize;
        let hash = u32::from_le_bytes(header[20..24].try_into().unwrap());
        if !(8..=MAX_CATALOG).contains(&n)
            || start < HEADER
            || start.checked_add(n as u64) != Some(size)
        {
            return Err(bad("invalid asset catalog extent"));
        }
        file.seek(SeekFrom::Start(start))?;
        let mut catalog = vec![0; n];
        file.read_exact(&mut catalog)?;
        if crc32fast::hash(&catalog) != hash {
            return Err(bad("asset catalog checksum mismatch"));
        }
        let mut bytes = catalog.as_slice();
        fn next(bytes: &mut &[u8]) -> io::Result<u32> {
            let (v, rest) = bytes
                .split_at_checked(4)
                .ok_or_else(|| bad("truncated asset catalog"))?;
            *bytes = rest;
            Ok(u32::from_le_bytes(v.try_into().unwrap()))
        }
        let nr = next(&mut bytes)? as usize;
        let np = next(&mut bytes)? as usize;
        if !(1..=MAX_PAGES).contains(&np)
            || !(1..=MAX_RECORDS).contains(&nr)
            || nr * 12 + np * 12 > bytes.len()
        {
            return Err(bad("invalid asset table counts"));
        }
        let mut stats = Stats {
            pages: np,
            file_bytes: size,
            ..Stats::default()
        };
        let mut records = Vec::with_capacity(nr);
        let mut at = HEADER;
        for _ in 0..nr {
            let kind = next(&mut bytes)?;
            let len = next(&mut bytes)?;
            let crc = next(&mut bytes)?;
            if !valid_len(kind, len as usize) || at + u64::from(len) > start {
                return Err(bad("invalid asset record extent"));
            }
            if kind == PNG {
                stats.unique_images += 1;
            }
            records.push(Record { kind, at, len, crc });
            at += u64::from(len);
        }
        if at != start {
            return Err(bad("asset payload must exactly tile its extent"));
        }
        let mut pages = Vec::with_capacity(np);
        let mut used = vec![false; nr];
        for _ in 0..np {
            let body = next(&mut bytes)?;
            let objects = next(&mut bytes)?;
            let count = next(&mut bytes)? as usize;
            if objects as usize > MAX_OBJECTS_PER_PAGE
                || count > MAX_IMAGES_PER_PAGE
                || count * 4 > bytes.len()
                || !records
                    .get(body as usize)
                    .is_some_and(|r| r.kind == DESCRIPTOR)
            {
                return Err(bad("invalid asset page"));
            }
            used[body as usize] = true;
            let mut images = Vec::with_capacity(count);
            let mut image_bytes = 0;
            for _ in 0..count {
                let id = next(&mut bytes)?;
                let r = records
                    .get(id as usize)
                    .filter(|r| r.kind == PNG)
                    .ok_or_else(|| bad("invalid asset image reference"))?;
                image_bytes += r.len as usize;
                used[id as usize] = true;
                images.push(id);
            }
            if image_bytes > MAX_PAGE_IMAGE_BYTES {
                return Err(bad("active image byte budget exceeded"));
            }
            stats.objects += objects as usize;
            stats.image_refs += count;
            pages.push(Entry {
                body,
                objects,
                images,
            });
        }
        if !bytes.is_empty() || used.contains(&false) {
            return Err(bad("trailing asset catalog data or unreferenced record"));
        }
        Ok(Self {
            file,
            records,
            pages,
            stats,
            io: ReadStats {
                reads: 2,
                catalog_bytes: HEADER + n as u64,
                payload_bytes: 0,
            },
        })
    }
    /// Inspect a descriptor-only page before admitting any payload allocation.
    /// Spatial packs never silently read or ignore an image table.
    pub fn plain_extent(&self, index: usize) -> io::Result<(usize, usize)> {
        let p = self
            .pages
            .get(index)
            .filter(|p| p.images.is_empty())
            .ok_or_else(|| bad("expected plain spatial page"))?;
        Ok((
            p.objects as usize,
            self.records[p.body as usize].len as usize,
        ))
    }
    pub fn stats(&self) -> Stats {
        self.stats
    }
    pub fn io(&self) -> ReadStats {
        self.io
    }
    /// A read/seek handle is held throughout a visit. The caller verifies the
    /// handle's identity and stamp against its pinned local path at commit.
    pub fn page(&mut self, index: usize) -> io::Result<Page> {
        let entry = self
            .pages
            .get(index)
            .ok_or_else(|| io::Error::new(ErrorKind::NotFound, "asset page index out of range"))?;
        let mut read = |id: u32| -> io::Result<Vec<u8>> {
            let r = self.records[id as usize];
            self.file.seek(SeekFrom::Start(r.at))?;
            let mut b = vec![0; r.len as usize];
            self.file.read_exact(&mut b)?;
            self.io.reads += 1;
            self.io.payload_bytes += u64::from(r.len);
            if crc32fast::hash(&b) != r.crc {
                return Err(bad("asset record checksum mismatch"));
            }
            Ok(b)
        };
        let descriptor = read(entry.body)?;
        let mut ids = Vec::new();
        let mut images = Vec::new();
        let mut image_slots = Vec::with_capacity(entry.images.len());
        for &id in &entry.images {
            let slot = if let Some(slot) = ids.iter().position(|&old| old == id) {
                slot
            } else {
                let next = ids.len();
                images.push(read(id)?);
                ids.push(id);
                next
            };
            image_slots.push(slot);
        }
        Ok(Page {
            descriptor,
            objects: entry.objects as usize,
            images,
            image_slots,
        })
    }
}
