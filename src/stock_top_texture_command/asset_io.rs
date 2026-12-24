//! The asset domain addresses records only by integer offsets. This thin host
//! adapter opens *explicit* local input paths and publishes new immutable files
//! through the same held-directory discipline as the existing project commands.
use super::{direct_path, DescriptorFiles, LocalLeaf};
use crate::{error, Result};
use std::{fs::File, path::Path};

pub(crate) struct Proof(Box<dyn Fn() -> Result<()> + Send>);
impl Proof {
    pub(crate) fn check(&self) -> Result<()> {
        (self.0)()
    }
}
fn leaf<'p>(path: &'p Path, flag: &'static str) -> Result<LocalLeaf<'p>> {
    let bad = || {
        error(
            "asset_path",
            flag,
            "expected a direct local path without traversal or URI",
        )
    };
    let raw = path.to_str().ok_or_else(bad)?;
    if raw.contains("://")
        || raw.starts_with("//")
        || raw.starts_with("\\\\")
        || raw.rsplit(std::path::is_separator).next() != path.file_name().and_then(|s| s.to_str())
    {
        return Err(bad());
    }
    let p = direct_path(raw, flag)?;
    LocalLeaf::pin(p, flag)
}
fn descriptors() -> Result<DescriptorFiles> {
    #[cfg(windows)]
    {
        Ok(DescriptorFiles)
    }
    #[cfg(not(windows))]
    {
        DescriptorFiles::open().map_err(|why| error("asset_io", "input", why))
    }
}
pub(crate) fn input(path: &Path, flag: &'static str, limit: u64) -> Result<(File, Proof)> {
    let named = leaf(path, flag)?;
    let requested = path.to_owned();
    let failed = move |why| error("asset_io", flag, why);
    #[cfg(not(windows))]
    let (file, stamp, check_parent) = {
        let entry = named.path_handle().map_err(failed)?;
        let stamp = named.regular_stamp(&entry)?;
        let file = descriptors()?
            .reopen(&entry, super::O_NONBLOCK)
            .map_err(failed)?;
        if named.regular_stamp(&file)? != stamp {
            return Err(named.changed());
        }
        let original = named.parent;
        let check = move |now: &LocalLeaf<'_>| -> Result<bool> {
            Ok(super::identity(&original.metadata().map_err(failed)?)
                == super::identity(&now.parent.metadata().map_err(failed)?))
        };
        (file, stamp, check)
    };
    #[cfg(windows)]
    let (file, stamp, check_parent) = {
        let (file, stamp) = named.open_checked()?;
        let original = named.parents;
        let check = move |now: &LocalLeaf<'_>| -> Result<bool> {
            if now.parents.len() != original.len() {
                return Ok(false);
            }
            for (a, b) in original.iter().zip(&now.parents) {
                if crate::output::windows_file::identity(a).map_err(failed)?
                    != crate::output::windows_file::identity(b).map_err(failed)?
                {
                    return Ok(false);
                }
            }
            Ok(true)
        };
        (file, stamp, check)
    };
    let len = file.metadata().map_err(failed)?.len();
    if len > limit {
        return Err(error("asset_limit", flag, "input exceeds its byte budget"));
    }
    let held = file.try_clone().map_err(failed)?;
    let proof = Proof(Box::new(move || {
        let current = leaf(&requested, flag)?;
        if !check_parent(&current)? {
            return Err(current.changed());
        }
        #[cfg(not(windows))]
        let same = current.regular_stamp(&held)? == stamp
            && current.regular_stamp(&current.path_handle().map_err(failed)?)? == stamp;
        #[cfg(windows)]
        let same = current.stamp(&held)? == stamp
            && current
                .stamp(&super::nt::open_entry(current.parent(), &current.leaf).map_err(failed)?)?
                == stamp;
        if !same {
            return Err(current.changed());
        }
        Ok(())
    }));
    proof.check()?;
    Ok((file, proof))
}
pub(crate) fn new_output(path: &Path) -> Result<()> {
    leaf(path, "--out")?.check_new()
}
pub(crate) fn publish(
    path: &Path,
    write: impl FnOnce(&mut File) -> Result<usize>,
    check: impl FnOnce() -> Result<()>,
) -> Result<()> {
    leaf(path, "--out")?.publish_with(&descriptors()?, write, check)
}
