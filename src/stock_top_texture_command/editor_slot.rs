//! Immutable, bounded local checkpoint generations. The base is a native JSON
//! file. All successors bind the previous *exact* scene bytes (not a weak hash).
//! Every path derives from one startup grant, every publication is no-clobber.
use super::{DescriptorFiles, LocalLeaf};
use crate::{error, scene::MAX_SCENE_BYTES, Result};
use std::{
    io::Write,
    path::{Path, PathBuf},
};

const MAX_GENERATIONS: usize = 32;
const MAGIC: &[u8; 8] = b"RZCP01\r\n";
const HEADER: usize = 20;
const LIMIT: usize = 2 * MAX_SCENE_BYTES + HEADER;

#[cfg_attr(not(feature = "desktop"), allow(dead_code))]
pub(crate) struct ProjectSlot<'p> {
    base: &'p Path,
    base_leaf: LocalLeaf<'p>,
    descriptors: DescriptorFiles,
    count: usize,
    expected: Option<Vec<u8>>,
}

fn conflict() -> crate::SceneError {
    error(
        "project_slot_changed",
        "checkpoint",
        "checkpoint moved, changed, or contains an incompatible generation",
    )
}

fn unpack(record: &[u8], index: usize, before: &[u8]) -> Result<Vec<u8>> {
    let count = |i: usize| {
        u32::from_le_bytes(record[i..i + 4].try_into().expect("checked header")) as usize
    };
    if record.len() < HEADER
        || &record[..8] != MAGIC
        || count(8) != index
        || count(12) != before.len()
        || count(16) > MAX_SCENE_BYTES
        || record.len() != HEADER + before.len() + count(16)
        || record[HEADER..HEADER + before.len()] != *before
    {
        return Err(conflict());
    }
    Ok(record[HEADER + before.len()..].to_vec())
}

#[cfg_attr(not(feature = "desktop"), allow(dead_code))]
impl<'p> ProjectSlot<'p> {
    pub(crate) fn pin(path: &'p Path) -> Result<Self> {
        let base_leaf = super::leaf(path, "--out")?;
        let descriptors = super::descriptors()?;
        let mut slot = Self {
            base: path,
            base_leaf,
            descriptors,
            count: 0,
            expected: None,
        };
        let (count, head) = slot.scan()?;
        if let Some(bytes) = &head {
            let text = std::str::from_utf8(bytes).map_err(|_| conflict())?;
            crate::scene::Scene::parse(text.strip_prefix('\u{feff}').unwrap_or(text))?;
        }
        slot.count = count;
        slot.expected = head;
        Ok(slot)
    }
    fn name(&self, i: usize) -> PathBuf {
        if i == 0 {
            return self.base.to_owned();
        }
        let name = self
            .base
            .file_name()
            .and_then(|n| n.to_str())
            .expect("validated local UTF-8 checkpoint");
        self.base
            .with_file_name(format!("{name}.r{i:03}.rzcheckpoint"))
    }
    fn member<'a>(&self, path: &'a Path) -> Result<LocalLeaf<'a>> {
        let next = super::leaf(path, "--out")?;
        if !self.base_leaf.same_directory_as(&next) {
            return Err(conflict());
        }
        Ok(next)
    }
    // Stop at the first missing generation. Never enumerate the directory or
    // open unrelated filenames. At most one bounded record and one prior JSON
    // are live; a gap or inconsistent continuation cannot be overwritten.
    fn scan(&self) -> Result<(usize, Option<Vec<u8>>)> {
        let mut last = None;
        for i in 0..MAX_GENERATIONS {
            let path = self.name(i);
            let leaf = self.member(&path)?;
            match leaf.check_new() {
                Ok(()) => return Ok((i, last)),
                Err(e) if e.code == "output_conflict" => {}
                Err(e) => return Err(e),
            }
            let bytes = leaf
                .read_pinned(
                    &self.descriptors,
                    if i == 0 { MAX_SCENE_BYTES } else { LIMIT },
                )?
                .bytes;
            last = Some(if let Some(prev) = last {
                unpack(&bytes, i, &prev)?
            } else {
                bytes
            });
        }
        Ok((MAX_GENERATIONS, last))
    }
    fn verify(&self) -> Result<Option<Vec<u8>>> {
        let (count, head) = self.scan()?;
        if count != self.count || head != self.expected {
            return Err(conflict());
        }
        Ok(head)
    }
    pub(crate) fn load(&self) -> Result<Vec<u8>> {
        self.verify()?.ok_or_else(|| {
            error(
                "project_slot_empty",
                "checkpoint",
                "checkpoint has not been saved",
            )
        })
    }
    /// True if the requested name still denoted the committed copy at return.
    /// A rename by a third party after publication is a committed result, not a
    /// failed operation that could safely be replayed.
    pub(crate) fn save(&mut self, bytes: Vec<u8>) -> Result<bool> {
        if bytes.len() > MAX_SCENE_BYTES {
            return Err(conflict());
        }
        // The atomic publisher rechecks every version immediately before
        // linking. Use the already-held head when staging: an extra full scan
        // before writing the private unpublished file would add no guarantee.
        let before = self.expected.as_deref();
        if before == Some(&bytes[..]) {
            self.verify()?;
            return Ok(true);
        }
        if self.count >= MAX_GENERATIONS {
            return Err(error(
                "project_slot_full",
                "checkpoint",
                "32 generations used; grant a new checkpoint",
            ));
        }
        let path = self.name(self.count);
        let leaf = self.member(&path)?;
        let named = match leaf.publish_with(
            &self.descriptors,
            |f| {
                let io = |why| error("output_io", "checkpoint", why);
                let header = if let Some(prev) = before {
                    f.write_all(MAGIC).map_err(io)?;
                    for n in [self.count, prev.len(), bytes.len()] {
                        f.write_all(&(n as u32).to_le_bytes()).map_err(io)?;
                    }
                    f.write_all(prev).map_err(io)?;
                    HEADER + prev.len()
                } else {
                    0
                };
                f.write_all(&bytes).map_err(io)?;
                Ok(header + bytes.len())
            },
            || self.verify().map(|_| ()),
        ) {
            Ok(()) => true,
            Err(e) if e.code == "output_published_path_changed" => false,
            Err(e) => return Err(e),
        };
        self.count += 1;
        self.expected = Some(bytes);
        Ok(named)
    }
}
