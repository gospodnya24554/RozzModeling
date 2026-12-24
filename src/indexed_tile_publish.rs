//! New-only archive and scene publication. All encoding remains shared.
#[cfg(windows)]
use crate::stock_top_texture_command::IndexedNewOutput;
use crate::{error, Result, SceneError};
use std::{borrow::Cow, fs::File, path::Path};
#[cfg(target_os = "linux")]
use std::{fs, io, path::PathBuf};

#[derive(Clone, Copy)]
pub(super) enum Kind {
    Archive,
    Scene,
}

impl Kind {
    fn conflict(self, out: &Path) -> SceneError {
        error(
            "output_conflict",
            out.display(),
            match self {
                Self::Archive => "expected a new, unoccupied .rzim path",
                Self::Scene => "expected a new, unoccupied .scene.json path",
            },
        )
    }

    fn write_error(self, why: Box<dyn std::error::Error>, out: &Path) -> SceneError {
        match why.downcast::<SceneError>() {
            Ok(problem) => *problem,
            #[cfg(target_os = "linux")]
            Err(why)
                if why
                    .downcast_ref::<io::Error>()
                    .is_some_and(|e| e.kind() == io::ErrorKind::AlreadyExists) =>
            {
                self.conflict(out)
            }
            Err(why) => error("output_io", out.display(), why),
        }
    }
}

pub(super) struct NewOutput<'a> {
    path: Cow<'a, Path>,
    kind: Kind,
    #[cfg(windows)]
    held: IndexedNewOutput<'a>,
}

impl<'a> NewOutput<'a> {
    pub(super) fn open(path: &'a Path, kind: Kind) -> Result<Self> {
        #[cfg(target_os = "linux")]
        {
            let path = match kind {
                Kind::Archive => archive_leaf(path)?,
                Kind::Scene => super::command::resolve_leaf(path)?,
            };
            let output = Self {
                path: Cow::Owned(path),
                kind,
            };
            output.check_new()?;
            Ok(output)
        }
        #[cfg(windows)]
        {
            let held = IndexedNewOutput::open(path).map_err(|why| {
                if why.code == "output_conflict" {
                    kind.conflict(path)
                } else {
                    why
                }
            })?;
            Ok(Self {
                path: Cow::Borrowed(path),
                kind,
                held,
            })
        }
    }

    pub(super) fn path(&self) -> &Path {
        &self.path
    }

    #[cfg(target_os = "linux")]
    fn check_new(&self) -> Result<()> {
        match fs::symlink_metadata(self.path()) {
            Ok(_) => Err(self.kind.conflict(self.path())),
            Err(why) if why.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(why) => Err(error("output_io", self.path().display(), why)),
        }
    }

    pub(super) fn publish(
        &self,
        expected: usize,
        write: impl FnOnce(&mut File) -> std::result::Result<(), Box<dyn std::error::Error>>,
        guard: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        #[cfg(target_os = "linux")]
        {
            let _ = expected; // Both Linux encoders already check the exact staged length.
            crate::output::write_new_atomic(self.path(), write, || {
                guard()?;
                if matches!(self.kind, Kind::Archive) {
                    self.check_new()?;
                }
                Ok(())
            })
            .map_err(|why| self.kind.write_error(why, self.path()))
        }
        #[cfg(windows)]
        self.held
            .publish(
                |file| {
                    write(file).map_err(|why| self.kind.write_error(why, self.path()))?;
                    Ok(expected)
                },
                guard,
            )
            .map_err(|why| {
                if why.code == "output_conflict" {
                    self.kind.conflict(self.path())
                } else {
                    why
                }
            })
    }
}

/// Preserve Linux's original output-parent resolution and typed errors.
#[cfg(target_os = "linux")]
fn archive_leaf(path: &Path) -> Result<PathBuf> {
    let leaf = path
        .file_name()
        .ok_or_else(|| error("indexed_path", "--out", "expected a named file"))?;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
        .canonicalize()
        .map_err(|why| error("indexed_path", "--out", why))?;
    if !parent.is_dir() {
        return Err(error(
            "indexed_path",
            "--out",
            "containing directory must already exist",
        ));
    }
    Ok(parent.join(leaf))
}

/// Linux has always resolved the extraction inputs' parents; the new
/// Windows reader instead validates and pins each literal NTFS component.
pub(super) fn extraction_input(path: &Path) -> Result<Cow<'_, Path>> {
    #[cfg(target_os = "linux")]
    return super::command::resolve_leaf(path).map(Cow::Owned);
    #[cfg(windows)]
    Ok(Cow::Borrowed(path))
}
