use super::*;
use std::{
    collections::BTreeMap,
    io::{Read, Seek, SeekFrom, Write},
};

/// One caller-owned private staging handle. Writing and comparing require no
/// previous page to stay in memory. Partial failed stages must not be published.
pub struct PackWriter<'a, W> {
    file: &'a mut W,
    end: u64,
    records: Vec<Record>,
    pages: Vec<Entry>,
    lookup: BTreeMap<(u32, u32, u32), Vec<u32>>,
    stats: Stats,
}
impl<'a, W: Read + Write + Seek> PackWriter<'a, W> {
    pub fn new(file: &'a mut W) -> io::Result<Self> {
        if file.seek(SeekFrom::End(0))? != 0 {
            return Err(bad("asset stage must be empty"));
        }
        file.write_all(&[0; HEADER as usize])?;
        Ok(Self {
            file,
            end: HEADER,
            records: Vec::new(),
            pages: Vec::new(),
            lookup: BTreeMap::new(),
            stats: Stats::default(),
        })
    }
    fn record(&mut self, kind: u32, bytes: &[u8]) -> io::Result<u32> {
        if !valid_len(kind, bytes.len()) {
            return Err(bad("record exceeds asset budget"));
        }
        let len = bytes.len() as u32;
        let crc = crc32fast::hash(bytes);
        let bucket = self.lookup.entry((kind, len, crc)).or_default();
        let mut scratch = [0; 8192];
        // CRC indexes candidates; length and a complete byte comparison decide identity.
        for &idx in bucket.iter() {
            self.file
                .seek(SeekFrom::Start(self.records[idx as usize].at))?;
            let mut equal = true;
            for chunk in bytes.chunks(scratch.len()) {
                let part = &mut scratch[..chunk.len()];
                self.file.read_exact(part)?;
                if part != chunk {
                    equal = false;
                    break;
                }
            }
            if equal {
                return Ok(idx);
            }
        }
        if bucket.len() >= 8 {
            return Err(bad("too many nonidentical assets in one lookup bucket"));
        }
        if self.records.len() >= MAX_RECORDS || self.end + u64::from(len) > MAX_PACK_BYTES {
            return Err(bad("asset store limit"));
        }
        let id = self.records.len() as u32;
        self.file.seek(SeekFrom::Start(self.end))?;
        self.file.write_all(bytes)?;
        self.records.push(Record {
            kind,
            at: self.end,
            len,
            crc,
        });
        self.end += u64::from(len);
        bucket.push(id);
        if kind == PNG {
            self.stats.unique_images += 1;
        }
        Ok(id)
    }
    /// The engine validates descriptor semantics, role and PNG pixels before packing.
    pub fn add_page(
        &mut self,
        descriptor: &[u8],
        objects: usize,
        images: &[&[u8]],
    ) -> io::Result<()> {
        if self.pages.len() >= MAX_PAGES
            || objects > MAX_OBJECTS_PER_PAGE
            || images.len() > MAX_IMAGES_PER_PAGE
            || !valid_len(DESCRIPTOR, descriptor.len())
            || images.iter().any(|b| !valid_len(PNG, b.len()))
            || images.iter().map(|b| b.len()).sum::<usize>() > MAX_PAGE_IMAGE_BYTES
        {
            return Err(bad("page exceeds active asset limits"));
        }
        let body = self.record(DESCRIPTOR, descriptor)?;
        let refs = images
            .iter()
            .map(|b| self.record(PNG, b))
            .collect::<io::Result<Vec<_>>>()?;
        self.stats.objects += objects;
        self.stats.pages += 1;
        self.stats.image_refs += refs.len();
        self.pages.push(Entry {
            body,
            objects: objects as u32,
            images: refs,
        });
        Ok(())
    }
    /// Finish the bounded catalog only after all referenced records have been written.
    pub fn finish(mut self) -> io::Result<Stats> {
        if self.pages.is_empty() {
            return Err(bad("expected at least one asset page"));
        }
        let mut directory = Vec::new();
        word(&mut directory, self.records.len() as u32);
        word(&mut directory, self.pages.len() as u32);
        for r in &self.records {
            for x in [r.kind, r.len, r.crc] {
                word(&mut directory, x);
            }
        }
        for p in &self.pages {
            for x in [p.body, p.objects, p.images.len() as u32] {
                word(&mut directory, x);
            }
            for &id in &p.images {
                word(&mut directory, id);
            }
        }
        self.stats.file_bytes = self.end + directory.len() as u64;
        if self.stats.file_bytes > MAX_PACK_BYTES {
            return Err(bad("catalog would exceed asset store budget"));
        }
        self.file.seek(SeekFrom::Start(self.end))?;
        self.file.write_all(&directory)?;
        let mut header = [0; HEADER as usize];
        header[..8].copy_from_slice(MAGIC);
        header[8..16].copy_from_slice(&self.end.to_le_bytes());
        header[16..20].copy_from_slice(&(directory.len() as u32).to_le_bytes());
        header[20..24].copy_from_slice(&crc32fast::hash(&directory).to_le_bytes());
        self.file.seek(SeekFrom::Start(0))?;
        self.file.write_all(&header)?;
        self.file.flush()?;
        Ok(self.stats)
    }
}
