//! Windows x64, direct fixed NTFS drives only. The existing placement,
//! OPAQUE material PNG, stock-top attachment and canonical stock animation
//! imports are shared with Linux. This adapter handles only relative native
//! file operations and publication by held file handle.
#[path = "portable/base_color.rs"]
mod base_color;
#[path = "portable_routes.rs"]
pub(super) mod routes;
#[path = "portable/skeletal_key.rs"]
mod skeletal_snapshot;
#[path = "portable/stock_animation.rs"]
mod stock_animation;
#[path = "portable/stock_texture.rs"]
mod stock_texture;
#[path = "portable/terrain_placement.rs"]
mod terrain_placement;

// Only the common direct CPU evaluator is exposed here. Its colocated
// static snapshot, saved-pose and viewer APIs are not Windows commands.
#[expect(
    dead_code,
    reason = "placed actor project commands are not enabled here"
)]
#[path = "linux/external_actor_placement.rs"]
mod actor_placement;
#[expect(dead_code, reason = "saved actor pose commands are not enabled here")]
#[path = "linux/actor_pose_scope.rs"]
mod actor_pose_scope;
#[path = "asset_io.rs"]
pub(crate) mod asset_io;
pub(super) mod external_rig;
mod indexed_files;
mod nt;
mod positioned_atlas;
#[expect(
    dead_code,
    reason = "the Windows public routes use the portable rigid/weighted snapshot, rig envelope and direct APNG profiles, not every Linux viewer/actor API"
)]
#[path = "linux/skeletal_snapshot_profile.rs"]
mod profile;
#[path = "trace_files.rs"]
pub(super) mod trace_files;

pub(crate) use indexed_files::{IndexedInput, IndexedNewOutput, IndexedPngOutput};
pub(crate) use positioned_atlas::AtlasSource;

use super::{error, Result};
use crate::{output::windows_file, SceneError};
use std::{
    fs::{File, OpenOptions},
    io::{self, Read},
    os::windows::fs::{MetadataExt, OpenOptionsExt},
    path::{Component, Path, Prefix},
    sync::atomic::{AtomicU64, Ordering},
};

const MAX_PATH_BYTES: usize = 4096;
const MAX_COMPONENTS: usize = 64;
const MAX_LEAF_WORDS: usize = 255;
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;

fn checked_descriptors(_: &'static str, _: &'static str) -> Result<DescriptorFiles> {
    // All file operations use checked handles relative to a retained NTFS parent.
    Ok(DescriptorFiles)
}

fn usage(flag: &'static str, message: &'static str) -> SceneError {
    error("usage", flag, message)
}

fn output_conflict() -> SceneError {
    error(
        "output_conflict",
        "--out",
        "choose a new scene filename; existing files are never replaced",
    )
}

fn valid_name(s: &str) -> bool {
    if s.is_empty()
        || s.ends_with([' ', '.'])
        || s.encode_utf16().count() > MAX_LEAF_WORDS
        || s.chars()
            .any(|c| c.is_control() || r#"<>:"/\|?*"#.contains(c))
    {
        return false;
    }
    let stem = s
        .split('.')
        .next()
        .unwrap_or_default()
        .trim_end_matches(' ');
    let stem = stem.to_ascii_uppercase();
    !matches!(
        stem.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
    ) && !["COM", "LPT"].into_iter().any(|p| {
        stem.strip_prefix(p).is_some_and(|tail| {
            matches!(
                tail,
                "0" | "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"
            )
        })
    })
}

fn acceptable_path(path: &Path, allow_root: bool) -> bool {
    let mut components = path.components();
    let leading = components.next();
    let components_ok = |c: Component<'_>| match c {
        Component::Normal(s) => s.to_str().is_some_and(valid_name),
        Component::CurDir => true,
        _ => false,
    };
    match leading {
        Some(Component::Prefix(p)) => {
            let disk = match p.kind() {
                Prefix::Disk(_) => true,
                Prefix::VerbatimDisk(_) => allow_root,
                _ => false,
            };
            disk && components.next() == Some(Component::RootDir) && components.all(components_ok)
        }
        Some(leading) => components_ok(leading) && components.all(components_ok),
        None => false,
    }
}

fn direct_path<'a>(value: &'a str, flag: &'static str) -> Result<&'a Path> {
    let path = Path::new(value);
    if value.len() > MAX_PATH_BYTES
        || path.components().count() > MAX_COMPONENTS
        || !acceptable_path(path, false)
    {
        return Err(usage(
            flag,
            "use a direct local drive or relative path without traversal, devices, streams or URI",
        ));
    }
    Ok(path)
}

fn has_literal_suffix(path: &Path, value: &str, suffix: &str) -> bool {
    let leaf = value.rsplit(['/', '\\']).next().unwrap_or_default();
    leaf.len() > suffix.len()
        && leaf.as_bytes()[leaf.len() - suffix.len()..].eq_ignore_ascii_case(suffix.as_bytes())
        && path.file_name().and_then(|n| n.to_str()) == Some(leaf)
}

struct DescriptorFiles;

#[derive(Eq, PartialEq)]
struct Stamp {
    identity: windows_file::FileId,
    len: usize,
    written: i64,
    changed: i64,
}

struct PinnedInput {
    bytes: Vec<u8>,
    file: File,
    stamp: Stamp,
}

struct LocalLeaf<'a> {
    requested: &'a Path,
    // Keep every ancestor opened without delete sharing until the operation
    // finishes. Each actual name lookup is under one of these handles.
    parents: Vec<File>,
    leaf: Vec<u16>,
    flag: &'static str,
}

impl<'a> LocalLeaf<'a> {
    fn pin(path: &'a Path, flag: &'static str) -> Result<Self> {
        let local = |why| error("local_path", flag, why);
        let absolute = if path.is_absolute() {
            path.to_owned()
        } else {
            std::env::current_dir().map_err(local)?.join(path)
        };
        if absolute.as_os_str().len() > MAX_PATH_BYTES
            || absolute.components().count() > MAX_COMPONENTS
            || !acceptable_path(&absolute, true)
        {
            return Err(usage(flag, "expected a bounded direct local NTFS path"));
        }
        let mut parts = absolute.components();
        let Some(Component::Prefix(prefix)) = parts.next() else {
            return Err(usage(flag, "expected a direct local drive"));
        };
        let (Prefix::Disk(drive) | Prefix::VerbatimDisk(drive)) = prefix.kind() else {
            return Err(usage(flag, "expected a direct local drive"));
        };
        if parts.next() != Some(Component::RootDir) {
            return Err(usage(flag, "expected an absolute drive root"));
        }
        let root = format!("{}:\\", char::from(drive));
        if !nt::fixed_drive(&root) {
            return Err(error(
                "local_path",
                flag,
                "requires a fixed local NTFS drive",
            ));
        }
        let output_parent = flag == "--out";
        let remaining = parts.clone().count();
        let file = OpenOptions::new()
            .access_mode(nt::directory_access(output_parent && remaining == 1))
            .share_mode(nt::SHARE_DIRECTORY)
            .custom_flags(nt::ROOT_DIRECTORY_FLAGS)
            .open(&root)
            .map_err(local)?;
        if !nt::is_ntfs(&file).map_err(local)? || !direct_directory(&file).map_err(local)? {
            return Err(error(
                "local_path",
                flag,
                "requires a fixed local NTFS drive",
            ));
        }
        let mut parents = vec![file];
        let leaf = parts
            .next_back()
            .and_then(|n| match n {
                Component::Normal(s) => s.to_str(),
                _ => None,
            })
            .ok_or_else(|| usage(flag, "expected a direct file name"))?;
        for (i, component) in parts.enumerate() {
            let Component::Normal(name) = component else {
                return Err(usage(flag, "expected a direct local directory"));
            };
            let wide: Vec<u16> = name
                .to_str()
                .expect("validated UTF-8 name")
                .encode_utf16()
                .collect();
            let dir = nt::open_directory(
                parents.last().expect("held drive root"),
                &wide,
                output_parent && i + 2 == remaining,
            )
            .map_err(local)?;
            if !direct_directory(&dir).map_err(local)? {
                return Err(error(
                    "local_path",
                    flag,
                    "a directory link or reparse point is not supported",
                ));
            }
            parents.push(dir);
        }
        Ok(Self {
            requested: path,
            parents,
            leaf: leaf.encode_utf16().collect(),
            flag,
        })
    }

    fn parent(&self) -> &File {
        self.parents.last().expect("pinned containing directory")
    }

    #[cfg_attr(not(feature = "desktop"), allow(dead_code))]
    fn same_directory_as(&self, other: &LocalLeaf<'_>) -> bool {
        windows_file::identity(self.parent())
            .ok()
            .zip(windows_file::identity(other.parent()).ok())
            .is_some_and(|(a, b)| a == b)
    }

    fn same_named_parent(&self) -> bool {
        let current = Self::pin(self.requested, self.flag);
        let Ok(current) = current else { return false };
        current.parents.len() == self.parents.len()
            && current.parents.iter().zip(&self.parents).all(|(a, b)| {
                windows_file::identity(a)
                    .ok()
                    .zip(windows_file::identity(b).ok())
                    .is_some_and(|(a, b)| a == b)
            })
    }

    fn changed(&self) -> SceneError {
        error(
            "input_changed",
            self.flag,
            "file changed during the snapshot",
        )
    }

    fn check_new(&self) -> Result<()> {
        match nt::open_entry(self.parent(), &self.leaf) {
            Ok(_) => Err(output_conflict()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(error("output_io", "--out", e)),
        }
    }

    fn stamp(&self, file: &File) -> Result<Stamp> {
        let io = |why| error("input_io", self.flag, why);
        let meta = file.metadata().map_err(io)?;
        let state = nt::state(file).map_err(io)?;
        if !meta.is_file()
            || meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
            || state.links != 1
            || state.delete_pending != 0
        {
            return Err(error(
                "input_file_type",
                self.flag,
                "expected one regular local file, not a link",
            ));
        }
        let len =
            usize::try_from(meta.len()).map_err(|why| error("input_too_large", self.flag, why))?;
        Ok(Stamp {
            identity: windows_file::identity(file).map_err(io)?,
            len,
            written: state.written,
            changed: state.changed,
        })
    }

    fn verify_snapshot(&self, file: &File, before: Stamp, read_len: usize) -> Result<()> {
        let now = nt::open_entry(self.parent(), &self.leaf).map_err(|_| self.changed())?;
        if self.stamp(file)? != before
            || read_len != before.len
            || self.stamp(&now)? != before
            || !self.same_named_parent()
        {
            return Err(self.changed());
        }
        Ok(())
    }

    fn open_checked(&self) -> Result<(File, Stamp)> {
        let io = |why| error("input_io", self.flag, why);
        let entry = nt::open_entry(self.parent(), &self.leaf).map_err(io)?;
        let checked = self.stamp(&entry)?;
        let file = nt::open_source(self.parent(), &self.leaf).map_err(io)?;
        let stamp = self.stamp(&file)?;
        if stamp != checked {
            return Err(self.changed());
        }
        Ok((file, stamp))
    }

    fn read_pinned(&self, _: &DescriptorFiles, limit: usize) -> Result<PinnedInput> {
        let io = |why| error("input_io", self.flag, why);
        let (mut file, stamp) = self.open_checked()?;
        let too_large = || {
            error(
                "input_too_large",
                self.flag,
                format!("maximum {limit} bytes"),
            )
        };
        if stamp.len > limit {
            return Err(too_large());
        }
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(stamp.len + 1).map_err(|_| {
            error(
                "input_allocation",
                self.flag,
                "could not reserve the bounded read",
            )
        })?;
        (&mut file)
            .take(limit as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(io)?;
        if bytes.len() > limit {
            return Err(too_large());
        }
        // A second identity/length/time check after copy, plus a no-write/no-
        // delete sharing handle kept through the subsequent publication.
        let now = nt::open_entry(self.parent(), &self.leaf).map_err(|_| self.changed())?;
        if self.stamp(&file)? != stamp
            || self.stamp(&now)? != stamp
            || bytes.len() != stamp.len
            || !self.same_named_parent()
        {
            return Err(self.changed());
        }
        Ok(PinnedInput { bytes, file, stamp })
    }

    fn publish_with(
        &self,
        _: &DescriptorFiles,
        write: impl FnOnce(&mut File) -> Result<usize>,
        before_link: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        self.check_new()?;
        let io = |why| error("output_io", "--out", why);
        let mut staging = Staging::create(self.parent())
            .map_err(|why| error("output_atomic_unsupported", "--out", why))?;
        let attempt = (|| {
            let expected = write(&mut staging.file)?;
            staging.file.sync_all().map_err(io)?;
            let state = nt::state(&staging.file).map_err(io)?;
            let meta = staging.file.metadata().map_err(io)?;
            if !meta.is_file()
                || meta.len() != expected as u64
                || state.links != 1
                || state.delete_pending != 0
                || meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
            {
                return Err(error(
                    "output_io",
                    "--out",
                    "prepared private stage changed",
                ));
            }
            let staged_id = windows_file::identity(&staging.file).map_err(io)?;
            before_link()?;
            if !self.same_named_parent() {
                return Err(error(
                    "output_changed",
                    "--out",
                    "the requested output directory changed before publication",
                ));
            }
            match nt::rename_new(&staging.file, self.parent(), &self.leaf) {
                Ok(()) => staging.finished = true,
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => return Err(output_conflict()),
                Err(e) => return Err(error("output_atomic_unsupported", "--out", e)),
            }
            Ok(staged_id)
        })();
        let staged_id = match attempt {
            Ok(id) => id,
            Err(failure) => {
                let cleanup = nt::remove_staging(&staging.file);
                staging.finished = cleanup.is_ok();
                cleanup.map_err(|why| {
                    error(
                        "output_atomic_unsupported",
                        "--out",
                        format!("{failure}; unpublished stage cleanup failed: {why}"),
                    )
                })?;
                return Err(failure);
            }
        };
        drop(staging);
        let verified = nt::open_entry(self.parent(), &self.leaf)
            .ok()
            .and_then(|f| windows_file::identity(&f).ok())
            .is_some_and(|named| named == staged_id);
        if !verified || !self.same_named_parent() {
            return Err(error("output_published_path_changed", "--out", "the scene was published, but the requested pathname could not be confirmed; locate the committed copy before trying again"));
        }
        Ok(())
    }
}

fn direct_directory(file: &File) -> io::Result<bool> {
    let meta = file.metadata()?;
    Ok(meta.is_dir() && meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT == 0)
}

struct Staging {
    file: File,
    finished: bool,
}

impl Staging {
    fn create(parent: &File) -> io::Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        for _ in 0..64 {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let name: Vec<u16> = format!(".rozz-placement-{}-{n}.tmp", std::process::id())
                .encode_utf16()
                .collect();
            match nt::create_staging(parent, &name) {
                Ok(file) => {
                    return Ok(Self {
                        file,
                        finished: false,
                    })
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => (),
                Err(e) => return Err(e),
            }
        }
        Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "private stage names are busy",
        ))
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        if !self.finished {
            let _ = nt::remove_staging(&self.file);
        }
    }
}

#[cfg(test)]
mod indexed_files_tests;
#[cfg(test)]
mod tests;
