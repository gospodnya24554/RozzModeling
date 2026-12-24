//! Pinned native project input and new-only output for the explicit CPU
//! normal-map trace. Both platform backends expose the same held-file API.
use super::{direct_path, DescriptorFiles, LocalLeaf, PinnedInput};
use crate::{error, scene::MAX_SCENE_BYTES, Result};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

pub(crate) struct TraceFiles<'p> {
    input: LocalLeaf<'p>,
    snapshot: PinnedInput,
    output: LocalLeaf<'p>,
    descriptors: DescriptorFiles,
}

fn leaf<'p>(path: &'p Path, flag: &'static str) -> Result<LocalLeaf<'p>> {
    let bad = || error("usage", flag, "expected a direct local file name");
    let value = path.to_str().ok_or_else(bad)?;
    let checked = direct_path(value, flag)?;
    // Path::file_name normalizes a terminal slash or "/.". The literal
    // spelling must designate a file before opening a scoped handle to it.
    let name = checked
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(bad)?;
    if value.rsplit(std::path::is_separator).next() != Some(name) {
        return Err(bad());
    }
    LocalLeaf::pin(checked, flag)
}

fn source_changed() -> crate::SceneError {
    error(
        "source_changed",
        "--scene",
        "native scene changed before publishing the trace",
    )
}

#[path = "editor_slot.rs"]
mod editor_slot;
pub(crate) use editor_slot::ProjectSlot;

fn descriptors() -> Result<DescriptorFiles> {
    #[cfg(not(windows))]
    let descriptors =
        DescriptorFiles::open().map_err(|why| error("trace_normal_platform", "--scene", why))?;
    #[cfg(windows)]
    let descriptors = DescriptorFiles;
    Ok(descriptors)
}

impl<'p> TraceFiles<'p> {
    pub(crate) fn open(scene: &'p Path, out: &'p Path) -> Result<Self> {
        let output = leaf(out, "--out")?;
        output.check_new().map_err(|why| {
            if why.code == "output_conflict" {
                error(
                    "output_conflict",
                    "--out",
                    "choose a new frame filename; existing files are not replaced",
                )
            } else {
                why
            }
        })?;
        let input = leaf(scene, "--scene")?;
        let descriptors = descriptors()?;
        let snapshot = input
            .read_pinned(&descriptors, MAX_SCENE_BYTES)
            .map_err(|why| {
                if why.code == "input_changed" {
                    source_changed()
                } else {
                    why
                }
            })?;
        Ok(Self {
            input,
            snapshot,
            output,
            descriptors,
        })
    }

    pub(crate) fn scene_bytes(&self) -> &[u8] {
        &self.snapshot.bytes
    }

    /// The callback writes into the held private file. The returned size is
    /// taken from that handle, never from a later lookup of the output name.
    pub(crate) fn publish(self, encode: impl FnOnce(&mut File) -> Result<()>) -> Result<usize> {
        let PinnedInput {
            bytes,
            mut file,
            stamp,
        } = self.snapshot;
        let mut size = 0;
        self.output
            .publish_with(
                &self.descriptors,
                |staged| {
                    encode(staged)?;
                    let len = staged
                        .metadata()
                        .map_err(|why| error("output_io", "--out", why))?
                        .len();
                    size = usize::try_from(len).map_err(|why| error("output_io", "--out", why))?;
                    Ok(size)
                },
                || {
                    // In addition to file and parent identity, compare the pinned
                    // bytes at the publication boundary, in bounded blocks.
                    file.seek(SeekFrom::Start(0))
                        .map_err(|_| source_changed())?;
                    let mut buf = [0; 8192];
                    for chunk in bytes.chunks(buf.len()) {
                        let actual = &mut buf[..chunk.len()];
                        if file.read_exact(actual).is_err() || actual != chunk {
                            return Err(source_changed());
                        }
                    }
                    if !matches!(file.read(&mut buf[..1]), Ok(0)) {
                        return Err(source_changed());
                    }
                    self.input
                        .verify_snapshot(&file, stamp, bytes.len())
                        .map_err(|_| source_changed())
                },
            )
            .map_err(|why| {
                // An occupied destination during open() is an output_conflict.
                // After a successful open(), it changed during this one render.
                if why.code == "output_conflict" && why.path == "--out" {
                    error(
                        "output_changed",
                        "--out",
                        "a different file appeared at the requested destination",
                    )
                } else if why.code == "output_published_path_changed" && why.path == "--out" {
                    error(why.code, "--out", "the frame was published but its path could not be confirmed; locate the committed file before retrying")
                } else {
                    why
                }
            })?;
        Ok(size)
    }
}

#[cfg(test)]
#[path = "trace_files_tests.rs"]
mod tests;
