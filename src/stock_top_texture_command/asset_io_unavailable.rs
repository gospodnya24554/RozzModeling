use crate::{error, Result};
use std::{fs::File, path::Path};
fn unavailable() -> crate::SceneError {
    error(
        "asset_platform",
        "file",
        "secure local asset-project I/O is available on Linux x86_64 or Windows x64 fixed NTFS",
    )
}
pub(crate) enum Proof {}
impl Proof {
    pub(crate) fn check(&self) -> Result<()> {
        match *self {}
    }
}
pub(crate) fn input(_: &Path, _: &'static str, _: u64) -> Result<(File, Proof)> {
    Err(unavailable())
}
pub(crate) fn new_output(_: &Path) -> Result<()> {
    Err(unavailable())
}
pub(crate) fn publish(
    _: &Path,
    _: impl FnOnce(&mut File) -> Result<usize>,
    _: impl FnOnce() -> Result<()>,
) -> Result<()> {
    Err(unavailable())
}
