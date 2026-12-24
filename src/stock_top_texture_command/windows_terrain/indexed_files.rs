//! Held fixed-NTFS files for the direct synchronous RZIMT1 CPU route.
//! The wire reader still owns all range checks, retry logic and accounting.
use super::{direct_path, error, nt, DescriptorFiles, LocalLeaf, Result, SceneError, Stamp};
use crate::output;
use std::{fs::File, io, os::windows::fs::FileExt, path::Path};

fn pin_leaf<'p>(path: &'p Path, flag: &'static str) -> Result<LocalLeaf<'p>> {
    let invalid = || {
        error(
            "indexed_path",
            path.display(),
            "expected a direct local NTFS file path",
        )
    };
    let value = path.to_str().ok_or_else(invalid)?;
    let checked = direct_path(value, flag).map_err(|_| invalid())?;
    let name = checked
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(invalid)?;
    // Path::file_name suppresses terminal separators and "/.". Require a
    // literal leaf before opening anything under the held native directory.
    if value.rsplit(std::path::is_separator).next() != Some(name) {
        return Err(invalid());
    }
    LocalLeaf::pin(checked, flag).map_err(|why| {
        let code = if flag == "--out" || why.code == "usage" {
            "indexed_path"
        } else {
            "indexed_source"
        };
        error(code, path.display(), why.message)
    })
}

fn changed(path: &Path) -> SceneError {
    error(
        "indexed_changed",
        path.display(),
        "the input was changed, replaced or truncated",
    )
}

pub(crate) struct IndexedInput<'p> {
    path: LocalLeaf<'p>,
    file: File,
    stamp: Stamp,
}

impl<'p> IndexedInput<'p> {
    pub(crate) fn open(path: &'p Path, flag: &'static str) -> Result<Self> {
        let leaf = pin_leaf(path, flag)?;
        // `open_checked` opens one regular, non-reparse, single-link file.
        // Its live data handle shares neither writing nor deletion.
        let (file, stamp) = leaf.open_checked().map_err(|why| {
            if why.code == "input_changed" {
                changed(path)
            } else {
                error("indexed_source", path.display(), why.message)
            }
        })?;
        let held = Self {
            path: leaf,
            file,
            stamp,
        };
        held.check()?;
        Ok(held)
    }

    pub(crate) fn len(&self) -> u64 {
        self.stamp.len as u64
    }

    pub(crate) fn same_file(&self, other: &Self) -> bool {
        self.stamp.identity == other.stamp.identity
    }

    pub(crate) fn read_at(&mut self, dst: &mut [u8], offset: u64) -> io::Result<usize> {
        // seek_read can move the cursor on Windows. The handle is never
        // duplicated or exported, and every read provides an absolute offset.
        self.file.seek_read(dst, offset)
    }

    pub(crate) fn check(&self) -> Result<()> {
        let current = self.path.stamp(&self.file).ok();
        let named = nt::open_entry(self.path.parent(), &self.path.leaf)
            .ok()
            .and_then(|file| self.path.stamp(&file).ok());
        if current.as_ref() == Some(&self.stamp)
            && current == named
            && self.path.same_named_parent()
        {
            Ok(())
        } else {
            Err(changed(self.path.requested))
        }
    }
}

pub(crate) struct IndexedPngOutput<'p> {
    path: LocalLeaf<'p>,
}

impl<'p> IndexedPngOutput<'p> {
    pub(crate) fn open(out: &'p Path) -> Result<Self> {
        let path = pin_leaf(out, "--out")?;
        path.check_new().map_err(|why| {
            if why.code == "output_conflict" {
                error(
                    why.code,
                    out.display(),
                    "choose a new PNG filename; existing files are not replaced",
                )
            } else {
                error(why.code, out.display(), why.message)
            }
        })?;
        Ok(Self { path })
    }

    pub(crate) fn publish_png(
        &self,
        width: u32,
        height: u32,
        pixels: &[u32],
        before_commit: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        let name = self.path.requested.display();
        let mut guard_failed = false;
        self.path.publish_with(
            &DescriptorFiles,
            |staged| {
                output::encode_png(staged, width, height, pixels)
                    .map_err(|why| error("output_io", &name, why))?;
                let bytes = staged.metadata().map_err(|why| error("output_io", &name, why))?.len();
                usize::try_from(bytes).map_err(|why| error("output_io", &name, why))
            },
            || before_commit().inspect_err(|_| guard_failed = true),
        ).map_err(|why| {
            if guard_failed {
                return why;
            }
            match why.code {
                "output_conflict" => error("output_changed", &name, "a different file appeared at the requested destination"),
                "output_published_path_changed" => error(why.code, &name, "the PNG was published but its path could not be confirmed; locate the committed file before retrying"),
                _ => error(why.code, &name, why.message),
            }
        })
    }
}

/// A new-only archive or scene, with no temp pathname exposed to its encoder.
/// This shares the existing checked NTFS pin, guarded stage and rename policy.
pub(crate) struct IndexedNewOutput<'p> {
    path: LocalLeaf<'p>,
}

impl<'p> IndexedNewOutput<'p> {
    pub(crate) fn open(out: &'p Path) -> Result<Self> {
        let path = pin_leaf(out, "--out")?;
        path.check_new()
            .map_err(|why| error(why.code, out.display(), why.message))?;
        Ok(Self { path })
    }

    pub(crate) fn publish(
        &self,
        encode: impl FnOnce(&mut File) -> Result<usize>,
        guard: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        let mut encode_failed = false;
        let mut guard_failed = false;
        self.path
            .publish_with(
                &DescriptorFiles,
                |file| encode(file).inspect_err(|_| encode_failed = true),
                || guard().inspect_err(|_| guard_failed = true),
            )
            .map_err(|why| {
                if encode_failed || guard_failed {
                    why
                } else {
                    error(why.code, self.path.requested.display(), why.message)
                }
            })
    }
}
