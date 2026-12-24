//! One opaque RZHF1 input opened on the same checked local NTFS path as
//! other explicit Windows commands. No sequential reads or cloned handles.
use super::{direct_path, error, nt, DescriptorFiles, LocalLeaf, Result, Stamp};
use crate::output;
use std::{fs::File, io, os::windows::fs::FileExt, path::Path};

const ATLAS: &str = "--height-atlas";

pub(crate) struct AtlasSource<'a> {
    path: LocalLeaf<'a>,
    file: File,
    stamp: Stamp,
}

impl<'a> AtlasSource<'a> {
    pub(crate) fn open(path: &'a Path) -> Result<Self> {
        let failed = |why| error("atlas_source", ATLAS, why);
        let value = path
            .to_str()
            .ok_or_else(|| error("atlas_source", ATLAS, "expected a direct local NTFS path"))?;
        let path = direct_path(value, ATLAS).map_err(failed)?;
        let path = LocalLeaf::pin(path, ATLAS).map_err(failed)?;
        let (file, stamp) = path.open_checked().map_err(|e| {
            if e.code == "input_changed" {
                error("atlas_changed", ATLAS, e)
            } else {
                failed(e)
            }
        })?;
        let source = Self { path, file, stamp };
        source.check()?;
        Ok(source)
    }

    pub(crate) fn len(&self) -> u64 {
        self.stamp.len as u64
    }

    pub(crate) fn read_at(&mut self, bytes: &mut [u8], offset: u64) -> io::Result<usize> {
        // seek_read sets this handle's cursor on Windows. The handle never
        // escapes and every read supplies its own absolute byte offset.
        self.file.seek_read(bytes, offset)
    }

    pub(crate) fn check(&self) -> Result<()> {
        let stable = self.path.stamp(&self.file).ok().as_ref() == Some(&self.stamp)
            && nt::open_entry(self.path.parent(), &self.path.leaf)
                .ok()
                .and_then(|current| self.path.stamp(&current).ok())
                .as_ref()
                == Some(&self.stamp)
            && self.path.same_named_parent();
        if !stable {
            return Err(error(
                "atlas_changed",
                ATLAS,
                "height atlas was replaced or modified during the render",
            ));
        }
        Ok(())
    }

    pub(crate) fn write_png(
        &self,
        output: &Path,
        width: u32,
        height: u32,
        pixels: &[u32],
    ) -> Result<()> {
        let value = output
            .to_str()
            .ok_or_else(|| error("usage", "--out", "expected a direct local NTFS output path"))?;
        let output = LocalLeaf::pin(direct_path(value, "--out")?, "--out")?;
        let io = |e| error("output_io", "--out", e);
        output.publish_with(
            &DescriptorFiles,
            |file| {
                output::encode_png(file, width, height, pixels).map_err(io)?;
                file.metadata()
                    .map(|m| m.len() as usize)
                    .map_err(|e| error("output_io", "--out", e))
            },
            || self.check(),
        )
    }
}
