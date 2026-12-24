//! Byte-accounted immutable record cache for spatial working sets. Stale
//! records are evicted before the next allocation. Small metadata is separate.
use super::{bad, io, MAX_DESCRIPTOR_BYTES};
use std::collections::VecDeque;
pub struct PayloadLru {
    budget: usize,
    bytes: usize,
    entries: VecDeque<(usize, Box<[u8]>)>,
    hits: usize,
    evictions: usize,
}
impl PayloadLru {
    pub fn new(budget: usize) -> io::Result<Self> {
        if budget == 0 || budget > 16 * MAX_DESCRIPTOR_BYTES {
            return Err(bad("invalid spatial cache budget"));
        }
        Ok(Self {
            budget,
            bytes: 0,
            entries: VecDeque::new(),
            hits: 0,
            evictions: 0,
        })
    }
    pub fn budget(&self) -> usize {
        self.budget
    }
    pub fn bytes(&self) -> usize {
        self.bytes
    }
    pub fn hits(&self) -> usize {
        self.hits
    }
    pub fn evictions(&self) -> usize {
        self.evictions
    }
    pub fn get_or_load(
        &mut self,
        id: usize,
        len: usize,
        load: impl FnOnce() -> io::Result<Vec<u8>>,
    ) -> io::Result<&[u8]> {
        if len == 0 || len > self.budget {
            return Err(bad("spatial record exceeds cache budget"));
        }
        if let Some(i) = self.entries.iter().position(|(key, _)| *key == id) {
            if self.entries[i].1.len() != len {
                return Err(bad("changed spatial record extent"));
            }
            let item = self.entries.remove(i).expect("known LRU slot");
            self.entries.push_back(item);
            self.hits += 1;
        } else {
            // Bound record metadata as well as payload in pathological tiny-tile packs.
            while self.bytes + len > self.budget || self.entries.len() >= 128 {
                let (_, old) = self.entries.pop_front().expect("nonempty over-admission");
                self.bytes -= old.len();
                self.evictions += 1;
            }
            let data = load()?;
            if data.len() != len {
                return Err(bad("wrong spatial record length"));
            }
            self.entries.push_back((id, data.into_boxed_slice()));
            self.bytes += len;
        }
        Ok(&self.entries.back().expect("one admitted record").1)
    }
}
