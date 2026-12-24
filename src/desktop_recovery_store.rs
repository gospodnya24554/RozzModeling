//! One overwritable checkpoint in a newly reserved directory per window.
//! The caller owns eligibility and validated native bytes; this has no access
//! to the live project. Guard ordinary aliases, not concurrent hostile path
//! swaps. Syncing the staged file does not establish power-loss durability.
use crate::{output::write_atomic, scene::MAX_SCENE_BYTES};
use std::{
    error::Error,
    fs::{self, DirBuilder, File, Metadata},
    io::{self, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

const LATEST: &str = "latest.scene.json";
static NEXT_SESSION: AtomicUsize = AtomicUsize::new(0);

pub(super) struct RecoveryStore {
    root: Directory,
    session: Option<Session>,
}

struct Session {
    directory: Directory,
    latest: Option<Metadata>,
}

struct Directory {
    path: PathBuf,
    identity: Metadata,
}

fn directory_metadata(path: &Path) -> io::Result<Metadata> {
    let meta = fs::symlink_metadata(path)?;
    if !meta.is_dir() || is_alias(&meta) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "recovery path must be an existing directory, not a link",
        ));
    }
    Ok(meta)
}

fn is_alias(meta: &Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
        if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return true;
        }
    }
    meta.file_type().is_symlink()
}

#[cfg(unix)]
fn same_entry(expected: &Metadata, actual: &Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    expected.dev() == actual.dev() && expected.ino() == actual.ino()
}

#[cfg(not(unix))]
fn same_entry(expected: &Metadata, actual: &Metadata) -> bool {
    // Portable metadata supplies no stable inode key here. In addition to
    // canonical paths, compare directory creation time when the FS provides it.
    if expected.is_dir() {
        match (expected.created(), actual.created()) {
            (Ok(a), Ok(b)) => a == b,
            _ => true,
        }
    } else {
        // Some filesystems (including Windows) defer last-write metadata
        // until closing the writer; the staged length is already known.
        expected.len() == actual.len()
    }
}

impl Directory {
    fn open(path: &Path) -> io::Result<Self> {
        // A trailing separator or `/.` otherwise makes symlink_metadata
        // follow a directory link on Unix before its type can be checked.
        let requested: PathBuf = path.components().collect();
        let before = directory_metadata(&requested)?;
        let canonical = fs::canonicalize(requested)?;
        let identity = directory_metadata(&canonical)?;
        if !same_entry(&before, &identity) {
            return Err(io::Error::other(
                "recovery directory changed during opening",
            ));
        }
        Ok(Self {
            path: canonical,
            identity,
        })
    }

    fn verify(&self) -> io::Result<()> {
        if !same_entry(&self.identity, &directory_metadata(&self.path)?)
            || fs::canonicalize(&self.path)? != self.path
        {
            return Err(io::Error::other("recovery directory changed"));
        }
        Ok(())
    }
}

impl Session {
    fn create(root: &Directory) -> io::Result<Self> {
        let mut builder = DirBuilder::new();
        builder.recursive(false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let pid = std::process::id();
        for _ in 0..64 {
            let seq = NEXT_SESSION.fetch_add(1, Ordering::Relaxed);
            let path = root.path.join(format!("rozz-recovery-{pid}-{nonce}-{seq}"));
            match builder.create(&path) {
                Ok(()) => {
                    let directory = Directory::open(&path)?;
                    if directory.path != path {
                        return Err(io::Error::other("recovery session directory changed"));
                    }
                    return Ok(Self {
                        directory,
                        latest: None,
                    });
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
        Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "recovery session names are busy",
        ))
    }

    fn verify_leaf(&self, path: &Path) -> io::Result<()> {
        match fs::symlink_metadata(path) {
            Ok(meta) => {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::MetadataExt;
                    if meta.nlink() != 1 {
                        return Err(io::Error::other("recovery checkpoint has hard links"));
                    }
                }
                if meta.is_file()
                    && !is_alias(&meta)
                    && self
                        .latest
                        .as_ref()
                        .is_some_and(|seen| same_entry(seen, &meta))
                {
                    Ok(())
                } else {
                    Err(io::Error::new(
                        io::ErrorKind::AlreadyExists,
                        "refusing to replace an unexpected recovery checkpoint",
                    ))
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound && self.latest.is_none() => Ok(()),
            Err(e) => Err(e),
        }
    }
}

fn io_error(error: Box<dyn Error>) -> io::Error {
    match error.downcast::<io::Error>() {
        Ok(inner) => *inner,
        Err(other) => io::Error::other(other.to_string()),
    }
}

impl RecoveryStore {
    /// Check the explicitly selected parent without creating a session yet.
    pub(super) fn new(root: &Path) -> io::Result<Self> {
        Ok(Self {
            root: Directory::open(root)?,
            session: None,
        })
    }

    /// Bytes are a complete, validated native scene from the current document.
    pub(super) fn publish(&mut self, bytes: &[u8]) -> io::Result<PathBuf> {
        self.publish_with(bytes, |_| Ok(()))
    }

    fn publish_with(
        &mut self,
        bytes: &[u8],
        after_write: impl FnOnce(&File) -> io::Result<()>,
    ) -> io::Result<PathBuf> {
        if bytes.is_empty() || bytes.len() > MAX_SCENE_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "recovery scene must contain at most 2 MiB of native JSON",
            ));
        }
        self.root.verify()?;
        let session = match &mut self.session {
            Some(session) => session,
            slot @ None => slot.insert(Session::create(&self.root)?),
        };
        session.directory.verify()?;
        let path = session.directory.path.join(LATEST);
        session.verify_leaf(&path)?;
        let mut staged = None;
        write_atomic(&path, |temp| {
            temp.write_all(bytes)?;
            after_write(temp)?;
            // Capture before the commit so no new fallible step can report a
            // failure after the old snapshot has already been replaced.
            staged = Some(temp.metadata()?);
            Ok(())
        })
        .map_err(io_error)?;
        session.latest = staged;
        Ok(path)
    }

    #[cfg(test)]
    pub(super) fn publish_interrupted(&mut self, bytes: &[u8]) -> io::Result<PathBuf> {
        self.publish_with(bytes, |temp| {
            temp.sync_all()?;
            Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "interrupted before checkpoint rename",
            ))
        })
    }
}
