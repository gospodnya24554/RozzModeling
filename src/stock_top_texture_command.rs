//! Checked local PNG snapshots for explicit texture commands and X11 stock reload.
use crate::{error, Result};

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
mod windows_terrain;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub(crate) use windows_terrain::{AtlasSource, IndexedInput, IndexedNewOutput, IndexedPngOutput};

#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
#[allow(unused_imports)]
pub(crate) use linux::trace_files::{ProjectSlot, TraceFiles};
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
#[allow(unused_imports)]
pub(crate) use windows_terrain::trace_files::{ProjectSlot, TraceFiles};

// Thin guarded host file handles shared by the external asset store.
#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
pub(crate) use linux::asset_io;
#[cfg(all(windows, target_arch = "x86_64"))]
pub(crate) use windows_terrain::asset_io;
#[cfg(not(any(
    all(
        target_os = "linux",
        target_arch = "x86_64",
        target_pointer_width = "64"
    ),
    all(windows, target_arch = "x86_64")
)))]
#[path = "stock_top_texture_command/asset_io_unavailable.rs"]
pub(crate) mod asset_io;

// Do not silently fall back to an unpinned filename on other platforms.
#[cfg(not(any(
    all(
        target_os = "linux",
        target_arch = "x86_64",
        target_pointer_width = "64"
    ),
    all(target_os = "windows", target_arch = "x86_64")
)))]
mod trace_unavailable {
    use crate::{error, Result};
    use std::{fs::File, path::Path};

    #[allow(dead_code)]
    pub(crate) struct ProjectSlot<'p>(std::marker::PhantomData<&'p Path>);
    #[allow(dead_code)]
    impl<'p> ProjectSlot<'p> {
        pub(crate) fn pin(_: &'p Path) -> Result<Self> {
            Err(error(
                "project_slot_platform",
                "checkpoint",
                "no checked local checkpoint backend on this platform",
            ))
        }
        pub(crate) fn load(&self) -> Result<Vec<u8>> {
            unreachable!()
        }
        pub(crate) fn save(&mut self, _: Vec<u8>) -> Result<bool> {
            unreachable!()
        }
    }
    pub(crate) enum TraceFiles {}
    impl TraceFiles {
        pub(crate) fn open(_: &Path, _: &Path) -> Result<Self> {
            Err(error(
                "trace_normal_platform",
                "--authored-normal-map",
                "guarded normal-map trace requires Linux x86_64 or Windows x64 on fixed local NTFS",
            ))
        }

        pub(crate) fn scene_bytes(&self) -> &[u8] {
            match *self {}
        }
        pub(crate) fn publish(self, _: impl FnOnce(&mut File) -> Result<()>) -> Result<usize> {
            match self {}
        }
    }
}
#[cfg(not(any(
    all(
        target_os = "linux",
        target_arch = "x86_64",
        target_pointer_width = "64"
    ),
    all(target_os = "windows", target_arch = "x86_64")
)))]
#[allow(unused_imports)]
pub(crate) use trace_unavailable::{ProjectSlot, TraceFiles};

pub(crate) const RELOAD_PNG_FLAG: &str = "--stock-top-reload-png";
pub(crate) const BASE_COLOR_RELOAD_PNG_FLAG: &str = "--base-color-reload-png";
pub(crate) const BASE_COLOR_RELOAD_MAP_FLAG: &str = "--base-color-reload-map";
pub(crate) const BASE_COLOR_ATTACH_FLAG: &str = "--base-color-attach";

// Other explicitly armed native outputs can use the same anchored,
// anonymous no-clobber publisher without seeing its descriptors.
#[cfg(all(
    feature = "desktop",
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
pub(crate) use linux::PinnedNewLocalOutput;

// F8 grants depend on positively identified native input. Only the X11 backend
// currently has that queue witness; never silently arm F8 on another backend.
#[cfg(all(
    feature = "desktop",
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
#[path = "stock_top_texture_command/reload_x11.rs"]
mod reload_io;
#[cfg(not(all(
    feature = "desktop",
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
)))]
#[path = "stock_top_texture_command/reload_unavailable.rs"]
mod reload_io;

pub(crate) use reload_io::{
    check_base_color_reload_map_path, check_base_color_reload_png_path, check_reload_png_path,
};
#[cfg(feature = "desktop")]
pub(crate) use reload_io::{read_base_color_reload_png, read_reload_png};

#[cfg(feature = "desktop")]
#[path = "stock_top_texture_command/reload_grants.rs"]
mod reload_grants;
#[cfg(feature = "desktop")]
pub(crate) use reload_grants::{BaseColorReloadConfig, BaseColorReloadWitness};

#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
mod linux {
    #[path = "../asset_io.rs"]
    pub(crate) mod asset_io;
    #[path = "../portable/base_color.rs"]
    mod base_color;
    #[cfg(feature = "desktop")]
    pub(super) mod base_color_reload_map;
    #[path = "../portable_routes.rs"]
    pub(super) mod routes;
    mod skeletal_snapshot;
    #[path = "../portable/stock_animation.rs"]
    mod stock_animation;
    #[path = "../portable/stock_texture.rs"]
    mod stock_texture;
    #[path = "../portable/terrain_placement.rs"]
    mod terrain_placement;
    #[path = "../trace_files.rs"]
    pub(super) mod trace_files;

    use super::{error, Result};
    use crate::scene::SceneError;
    #[cfg(feature = "desktop")]
    use crate::scene::StockTopTexture;
    #[cfg(feature = "desktop")]
    use crate::texture::Fault;
    use std::{
        ffi::{c_char, c_int, c_long, c_uint, c_void, CStr, CString},
        fs::{File, Metadata},
        io::{self, Read, Write},
        os::{
            fd::{AsRawFd, FromRawFd},
            unix::{ffi::OsStrExt, fs::MetadataExt},
        },
        path::{Component, Path},
    };

    const MAX_PATH_BYTES: usize = 4096;
    const MAX_COMPONENTS: usize = 64;

    // Linux x86_64 LP64 fcntl ABI. Internal names are single components; every
    // user-named directory and leaf is opened beneath an already-held fd.
    #[cfg(test)]
    const O_WRONLY: c_int = 1;
    const O_RDWR: c_int = 2;

    const O_NONBLOCK: c_int = 0o4000;
    const O_DIRECTORY: c_int = 0o200000;
    const O_NOFOLLOW: c_int = 0o400000;
    const O_CLOEXEC: c_int = 0o2000000;
    const O_PATH: c_int = 0o10000000;
    const DIRECT: c_int = O_NOFOLLOW | O_CLOEXEC;
    const O_TMPFILE: c_int = 0o20000000 | O_DIRECTORY;
    const AT_SYMLINK_FOLLOW: c_int = 0x400;
    const AT_EMPTY_PATH: c_int = 0x1000;
    const PROC_SUPER_MAGIC: c_long = 0x9fa0;

    unsafe extern "C" {
        fn openat(parent: c_int, leaf: *const c_char, flags: c_int, ...) -> c_int;
        fn linkat(
            from_parent: c_int,
            from: *const c_char,
            to_parent: c_int,
            to: *const c_char,
            flags: c_int,
        ) -> c_int;
        fn fstatfs(fd: c_int, result: *mut c_void) -> c_int;
    }

    fn open_at(parent: &File, leaf: &CStr, flags: c_int, mode: c_uint) -> io::Result<File> {
        // SAFETY: the fd is borrowed and live, the name is nul-terminated,
        // and the optional mode is supplied for O_CREAT. Linux returns a new
        // owned handle on success; turn that one handle into a File.
        let raw = unsafe { openat(parent.as_raw_fd(), leaf.as_ptr(), flags, mode) };
        if raw < 0 {
            Err(io::Error::last_os_error())
        } else {
            // SAFETY: successful openat returned a unique open descriptor.
            Ok(unsafe { File::from_raw_fd(raw) })
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    struct Identity(u64, u64);

    fn identity(meta: &Metadata) -> Identity {
        Identity(meta.dev(), meta.ino())
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    struct Stamp {
        identity: Identity,
        len: u64,
        mtime: (i64, i64),
        ctime: (i64, i64),
    }

    impl Stamp {
        fn regular(meta: Metadata) -> Option<Self> {
            (meta.is_file() && meta.nlink() == 1).then(|| Self {
                identity: identity(&meta),
                len: meta.len(),
                mtime: (meta.mtime(), meta.mtime_nsec()),
                ctime: (meta.ctime(), meta.ctime_nsec()),
            })
        }
    }

    /// The only intentional symlink follow in this command is a kernel
    /// magic link for a live descriptor already held by this process.
    struct DescriptorFiles(File);

    impl DescriptorFiles {
        fn open() -> io::Result<Self> {
            let fd = File::open("/proc/self/fd")?;
            // Linux x86_64 LP64 struct statfs is 120 bytes, aligned to eight.
            // Initialize the buffer and inspect only its first member (f_type).
            let mut stat: [c_long; 15] = [0; 15];
            // SAFETY: the descriptor is live and the write buffer is a
            // correctly aligned/initialized Linux x86_64 LP64 statfs buffer.
            let result = unsafe { fstatfs(fd.as_raw_fd(), stat.as_mut_ptr().cast()) };
            if result < 0 {
                return Err(io::Error::last_os_error());
            }
            if stat[0] != PROC_SUPER_MAGIC || !fd.metadata()?.is_dir() {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "the private descriptor directory is not procfs",
                ));
            }
            Ok(Self(fd))
        }

        fn own_name(owned: &File) -> CString {
            CString::new(owned.as_raw_fd().to_string()).expect("numeric descriptor name")
        }

        fn reopen(&self, owned: &File, flags: c_int) -> io::Result<File> {
            open_at(&self.0, &Self::own_name(owned), O_CLOEXEC | flags, 0)
        }

        fn publish(
            &self,
            staged: &File,
            destination: &File,
            name: &CStr,
            expected_bytes: usize,
        ) -> Result<()> {
            let io = |why| error("output_io", "--out", why);
            let exact = staged.metadata().map_err(io)?;
            if !exact.is_file() || exact.nlink() != 0 || exact.len() != expected_bytes as u64 {
                return Err(error(
                    "output_io",
                    "--out",
                    "prepared anonymous output changed",
                ));
            }
            // SAFETY: the prepared descriptor stays open and the two
            // names are the empty AT_EMPTY_PATH source and exact output
            // leaf under a live destination directory. No overwrite.
            let direct = unsafe {
                linkat(
                    staged.as_raw_fd(),
                    c"".as_ptr(),
                    destination.as_raw_fd(),
                    name.as_ptr(),
                    AT_EMPTY_PATH,
                )
            };
            if direct == 0 {
                return Ok(());
            }
            let direct_error = io::Error::last_os_error();
            if direct_error.kind() == io::ErrorKind::AlreadyExists {
                return Err(output_conflict());
            }
            // Ordinary unprivileged Linux may not allow AT_EMPTY_PATH.
            // Pin and verify the current descriptor entry in real procfs,
            // not an input-supplied symlink or a mutable staging filename.
            if !matches!(
                direct_error.kind(),
                io::ErrorKind::PermissionDenied | io::ErrorKind::NotFound
            ) {
                return Err(io(direct_error));
            }
            let check = self
                .reopen(staged, O_PATH)
                .and_then(|fd| fd.metadata())
                .map_err(|e| error("output_atomic_unsupported", "--out", e))?;
            if !check.is_file() || identity(&exact) != identity(&check) || check.nlink() != 0 {
                return Err(error(
                    "output_atomic_unsupported",
                    "--out",
                    "could not verify the prepared private descriptor",
                ));
            }
            let entry = Self::own_name(staged);
            // SAFETY: AT_SYMLINK_FOLLOW applies only to this generated
            // numeric entry in the pinned, verified procfs descriptor
            // directory. The original fd remains open across publication.
            let result = unsafe {
                linkat(
                    self.0.as_raw_fd(),
                    entry.as_ptr(),
                    destination.as_raw_fd(),
                    name.as_ptr(),
                    AT_SYMLINK_FOLLOW,
                )
            };
            if result == 0 {
                Ok(())
            } else {
                let e = io::Error::last_os_error();
                if e.kind() == io::ErrorKind::AlreadyExists {
                    Err(output_conflict())
                } else {
                    Err(error("output_atomic_unsupported", "--out", e))
                }
            }
        }
    }

    struct PinnedInput {
        bytes: Vec<u8>,
        file: File,
        stamp: Stamp,
    }

    struct LocalLeaf<'a> {
        requested: &'a Path,
        parent: File,
        leaf: CString,
        flag: &'static str,
    }

    impl<'a> LocalLeaf<'a> {
        fn pin(path: &'a Path, flag: &'static str) -> Result<Self> {
            let io = |why| error("local_path", flag, why);
            let mut parent = File::open(if path.is_absolute() { "/" } else { "." }).map_err(io)?;
            for c in path
                .parent()
                .ok_or_else(|| usage(flag, "expected a file"))?
                .components()
            {
                match c {
                    Component::Normal(name) => {
                        let name = CString::new(name.as_bytes())
                            .map_err(|_| usage(flag, "invalid path component"))?;
                        parent = open_at(&parent, &name, DIRECT | O_DIRECTORY | O_NONBLOCK, 0)
                            .map_err(io)?;
                    }
                    Component::CurDir | Component::RootDir => {}
                    _ => return Err(usage(flag, "expected a direct local path")),
                }
            }
            let leaf = CString::new(
                path.file_name()
                    .ok_or_else(|| usage(flag, "expected a file"))?
                    .as_bytes(),
            )
            .map_err(|_| usage(flag, "invalid filename"))?;
            Ok(Self {
                requested: path,
                parent,
                leaf,
                flag,
            })
        }

        #[cfg_attr(not(feature = "desktop"), allow(dead_code))]
        fn same_directory_as(&self, other: &LocalLeaf<'_>) -> bool {
            self.parent
                .metadata()
                .ok()
                .zip(other.parent.metadata().ok())
                .is_some_and(|(a, b)| identity(&a) == identity(&b))
        }

        fn same_named_parent(&self) -> bool {
            let Ok(pinned) = self.parent.metadata() else {
                return false;
            };
            Self::pin(self.requested, self.flag)
                .ok()
                .and_then(|fresh| fresh.parent.metadata().ok())
                .is_some_and(|fresh| identity(&fresh) == identity(&pinned))
        }

        fn path_handle(&self) -> io::Result<File> {
            // O_PATH | O_NOFOLLOW holds the directory entry itself, even if
            // it is a dangling symlink or a FIFO. No content is opened here.
            open_at(&self.parent, &self.leaf, DIRECT | O_PATH, 0)
        }

        fn regular_stamp(&self, descriptor: &File) -> Result<Stamp> {
            let meta = descriptor
                .metadata()
                .map_err(|why| error("input_io", self.flag, why))?;
            Stamp::regular(meta).ok_or_else(|| {
                error(
                    "input_file_type",
                    self.flag,
                    "expected one regular local file, not a link",
                )
            })
        }

        fn changed(&self) -> SceneError {
            error(
                "input_changed",
                self.flag,
                "file changed during the snapshot",
            )
        }

        fn too_large(&self, limit: usize) -> SceneError {
            error(
                "input_too_large",
                self.flag,
                format!("maximum {limit} bytes"),
            )
        }

        fn read_pinned(&self, descriptors: &DescriptorFiles, limit: usize) -> Result<PinnedInput> {
            let io = |why| error("input_io", self.flag, why);
            let pinned = self.path_handle().map_err(io)?;
            let before = self.regular_stamp(&pinned)?;
            if before.len > limit as u64 {
                return Err(self.too_large(limit));
            }
            // Open the checked regular inode for content through its live
            // private fd. Do not resolve the mutable input leaf a second
            // time for reading, including if it became a FIFO.
            let mut file = descriptors.reopen(&pinned, O_NONBLOCK).map_err(io)?;
            if self.regular_stamp(&file)? != before {
                return Err(self.changed());
            }
            let mut bytes = Vec::new();
            bytes
                .try_reserve_exact(before.len as usize + 1)
                .map_err(|_| {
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
                return Err(self.too_large(limit));
            }
            self.verify_snapshot(&file, before, bytes.len())?;
            Ok(PinnedInput {
                bytes,
                file,
                stamp: before,
            })
        }

        fn verify_snapshot(&self, file: &File, before: Stamp, read_len: usize) -> Result<()> {
            let io = |why| error("input_io", self.flag, why);
            if self.regular_stamp(file)? != before
                || read_len != before.len as usize
                || self.regular_stamp(&self.path_handle().map_err(io)?)? != before
                || !self.same_named_parent()
            {
                return Err(self.changed());
            }
            Ok(())
        }

        fn check_new(&self) -> Result<()> {
            match self.path_handle() {
                Ok(_) => Err(output_conflict()),
                Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
                Err(e) => Err(error("output_io", "--out", e)),
            }
        }

        fn publish(
            &self,
            descriptors: &DescriptorFiles,
            bytes: &[u8],
            before_link: impl FnOnce() -> Result<()>,
        ) -> Result<()> {
            self.publish_with(
                descriptors,
                |staged| {
                    staged
                        .write_all(bytes)
                        .map_err(|why| error("output_io", "--out", why))?;
                    Ok(bytes.len())
                },
                before_link,
            )
        }

        fn publish_with(
            &self,
            descriptors: &DescriptorFiles,
            write: impl FnOnce(&mut File) -> Result<usize>,
            before_link: impl FnOnce() -> Result<()>,
        ) -> Result<()> {
            self.check_new()?;
            let io = |why| error("output_io", "--out", why);
            let mut staged = open_at(&self.parent, c".", O_TMPFILE | O_RDWR | O_CLOEXEC, 0o600)
                .map_err(|e| error("output_atomic_unsupported", "--out", e))?;
            let expected_bytes = write(&mut staged)?;
            staged.sync_all().map_err(io)?;
            before_link()?;
            if !self.same_named_parent() {
                return Err(error(
                    "output_changed",
                    "--out",
                    "the requested output directory changed before publication",
                ));
            }
            descriptors.publish(&staged, &self.parent, &self.leaf, expected_bytes)?;
            // Closing the fd releases any unpublished inode; there is no
            // named temporary file or directory to look up or remove.
            self.verify_published(&staged)
        }

        fn verify_published(&self, staged: &File) -> Result<()> {
            let linked = staged.metadata().ok().zip(
                self.path_handle()
                    .ok()
                    .and_then(|entered| entered.metadata().ok()),
            );
            if linked.is_some_and(|(staged, entered)| {
                entered.is_file() && identity(&staged) == identity(&entered)
            }) && self.same_named_parent()
            {
                Ok(())
            } else {
                Err(error(
                    "output_published_path_changed",
                    "--out",
                    "the scene was published, but the requested pathname could not be confirmed; locate the committed copy before trying again",
                ))
            }
        }
    }

    #[cfg(feature = "desktop")]
    pub(crate) struct PinnedNewLocalOutput<'a> {
        target: LocalLeaf<'a>,
        descriptors: DescriptorFiles,
    }

    #[cfg(feature = "desktop")]
    impl<'a> PinnedNewLocalOutput<'a> {
        pub(crate) fn pin(
            value: &'a str,
            flag: &'static str,
            suffix: &'static str,
        ) -> Result<Self> {
            let path = direct_path(value, flag)?;
            if !has_literal_suffix(path, value, suffix) {
                return Err(error(
                    "usage",
                    flag,
                    format!("expected a new {suffix} filename"),
                ));
            }
            let target = LocalLeaf::pin(path, flag)?;
            target
                .check_new()
                .map_err(|why| Self::output_error(flag, why))?;
            let descriptors = DescriptorFiles::open()
                .map_err(|why| error("output_atomic_unsupported", flag, why))?;
            Ok(Self {
                target,
                descriptors,
            })
        }

        pub(crate) fn publish(
            &self,
            bytes: &[u8],
            before_link: impl FnOnce() -> Result<()>,
        ) -> Result<()> {
            self.target
                .publish(&self.descriptors, bytes, before_link)
                .map_err(|why| Self::output_error(self.target.flag, why))
        }

        fn output_error(flag: &'static str, why: SceneError) -> SceneError {
            if why.path != "--out" {
                return why; // Keep a changed-input diagnostic from the caller.
            }
            match why.code {
                "output_conflict" => error(why.code, flag, "choose a new filename; existing files are never replaced"),
                "output_published_path_changed" => error(why.code, flag, "the file was published, but its pathname could not be confirmed; locate the committed copy before trying again"),
                _ => error(why.code, flag, why.message),
            }
        }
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

    fn direct_path<'a>(value: &'a str, flag: &'static str) -> Result<&'a Path> {
        let path = Path::new(value);
        if value.len() > MAX_PATH_BYTES
            || value.starts_with("//")
            || value.contains("://")
            || value.contains('\\')
            || value.bytes().any(|b| b < 32 || b == 127)
            || path.components().count() > MAX_COMPONENTS
            || path
                .components()
                .any(|c| matches!(c, Component::ParentDir | Component::Prefix(_)))
        {
            return Err(usage(
                flag,
                "use a direct local file path without traversal or a URI",
            ));
        }
        Ok(path)
    }

    fn has_literal_suffix(path: &Path, value: &str, suffix: &str) -> bool {
        // Path normalizes a trailing "/."; check the literal terminal
        // component before the name can reach the descriptor opener.
        let leaf = value.rsplit_once('/').map_or(value, |(_, name)| name);
        leaf.len() > suffix.len()
            && leaf.as_bytes()[leaf.len() - suffix.len()..].eq_ignore_ascii_case(suffix.as_bytes())
            && path
                .file_name()
                .is_some_and(|name| name.as_bytes() == leaf.as_bytes())
    }

    fn checked_descriptors(code: &'static str, field: &'static str) -> Result<DescriptorFiles> {
        DescriptorFiles::open().map_err(|why| error(code, field, why))
    }

    #[cfg(feature = "desktop")]
    pub(super) fn check_reload_png_path(value: &str) -> Result<()> {
        stock_texture::path_arg(value, super::RELOAD_PNG_FLAG, ".png")
    }

    #[cfg(feature = "desktop")]
    pub(super) fn check_base_color_reload_png_path(value: &str) -> Result<()> {
        let flag = super::BASE_COLOR_RELOAD_PNG_FLAG;
        if !has_literal_suffix(direct_path(value, flag)?, value, ".png") {
            return Err(usage(flag, "expected a local base-color .png file"));
        }
        Ok(())
    }

    #[cfg(feature = "desktop")]
    pub(super) enum ColorWitness {
        Fixed(base_color_reload_map::Snapshot),
        Mapped(base_color_reload_map::Witness),
    }

    #[cfg(feature = "desktop")]
    impl ColorWitness {
        pub(super) fn check(&self) -> Result<()> {
            match self {
                Self::Fixed(snapshot) => snapshot.check_for(
                    super::BASE_COLOR_RELOAD_PNG_FLAG,
                    "input_changed",
                    "the selected PNG changed during its first attachment",
                ),
                Self::Mapped(snapshot) => snapshot.check(),
            }
        }
    }

    #[cfg(feature = "desktop")]
    pub(super) fn read_base_color_attach_png(
        value: &str,
    ) -> Result<(crate::texture::Image, ColorWitness)> {
        let flag = super::BASE_COLOR_RELOAD_PNG_FLAG;
        check_base_color_reload_png_path(value)?;
        let requested = Path::new(value);
        let absolute = if requested.is_absolute() {
            requested.to_path_buf()
        } else {
            std::env::current_dir()
                .map_err(|why| error("local_path", flag, why))?
                .join(requested)
        };
        let descriptors = DescriptorFiles::open()
            .map_err(|why| error("base_color_reload_descriptor_support", flag, why))?;
        let leaf = LocalLeaf::pin(&absolute, flag)?;
        let input = leaf.read_pinned(&descriptors, crate::texture::MAX_BYTES)?;
        let (snapshot, bytes) = base_color_reload_map::Snapshot::split(leaf, input);
        let witness = ColorWitness::Fixed(snapshot);
        witness.check()?;
        let image =
            crate::texture::Image::new(bytes).map_err(|Fault(code, why)| error(code, flag, why))?;
        Ok((image, witness))
    }

    #[cfg(feature = "desktop")]
    pub(super) fn read_base_color_reload_png(value: &str) -> Result<crate::texture::Image> {
        let flag = super::BASE_COLOR_RELOAD_PNG_FLAG;
        check_base_color_reload_png_path(value)?;
        let descriptors = DescriptorFiles::open()
            .map_err(|why| error("base_color_reload_descriptor_support", flag, why))?;
        let leaf = LocalLeaf::pin(Path::new(value), flag)?;
        let input = leaf.read_pinned(&descriptors, crate::texture::MAX_BYTES)?;
        crate::texture::Image::new(input.bytes).map_err(|Fault(code, why)| error(code, flag, why))
    }

    #[cfg(feature = "desktop")]
    pub(super) fn read_reload_png(value: &str) -> Result<StockTopTexture> {
        let flag = super::RELOAD_PNG_FLAG;
        check_reload_png_path(value)?;
        let descriptors = DescriptorFiles::open()
            .map_err(|why| error("stock_top_texture_descriptor_support", flag, why))?;
        let leaf = LocalLeaf::pin(Path::new(value), flag)?;
        let png = stock_texture::read_png(&leaf, &descriptors)?;
        StockTopTexture::from_png(png.bytes).map_err(|Fault(code, why)| error(code, flag, why))
    }

    pub(super) fn run_external_rig(command: &str, args: &[String]) -> Result<String> {
        skeletal_snapshot::run_external(command, args)
    }

    #[cfg(feature = "desktop")]
    pub(super) fn run_external_rig_view(args: &[String]) -> Result<String> {
        skeletal_snapshot::run_external_view(args)
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::fs;

        struct ReloadRoom(std::path::PathBuf);

        impl ReloadRoom {
            fn new(tag: &str) -> Self {
                let path = std::env::temp_dir().join(format!(
                    "rozz-reload-{tag}-{}-{}",
                    std::process::id(),
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap()
                        .as_nanos()
                ));
                fs::create_dir(&path).unwrap();
                Self(path)
            }
        }

        impl Drop for ReloadRoom {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        #[cfg(feature = "desktop")]
        #[test]
        fn stock_top_reload_file_boundary_refuses_missing_linked_fifo_and_oversized_inputs() {
            use crate::stock_top_texture_command::{read_reload_png as reload, RELOAD_PNG_FLAG};
            use std::{os::unix::fs::symlink, sync::mpsc, time::Duration};

            let room = ReloadRoom::new("read-boundary");
            let missing = room.0.join("missing.png");
            let failure = |path: &Path, code| {
                let err = reload(path.to_str().unwrap()).unwrap_err();
                assert_eq!((err.code, err.path.as_str()), (code, RELOAD_PNG_FLAG));
                err
            };
            failure(&missing, "input_io");
            let descriptors = DescriptorFiles::open().unwrap();
            let legacy = LocalLeaf::pin(&missing, "--png").unwrap();
            let err = stock_texture::read_png(&legacy, &descriptors)
                .err()
                .unwrap();
            assert_eq!((err.code, err.path.as_str()), ("input_io", "--png"));

            let authored = include_bytes!("../examples/stock-top-pattern-64.png");
            let source = room.0.join("stock.png");
            fs::write(&source, authored).unwrap();
            let link = room.0.join("link.png");
            symlink(&source, &link).unwrap();
            failure(&link, "input_file_type");
            fs::remove_file(&link).unwrap();
            fs::hard_link(&source, &link).unwrap();
            failure(&link, "input_file_type");
            fs::remove_file(&link).unwrap();
            let indirect = room.0.join("indirect");
            symlink(".", &indirect).unwrap();
            failure(&indirect.join("stock.png"), "local_path");

            unsafe extern "C" {
                fn mkfifo(path: *const c_char, mode: c_uint) -> c_int;
            }
            let fifo = room.0.join("stream.png");
            let name = CString::new(fifo.as_os_str().as_bytes()).unwrap();
            // SAFETY: private fixture path, live C string, ordinary mode.
            assert_eq!(unsafe { mkfifo(name.as_ptr(), 0o600) }, 0);
            let (send, receive) = mpsc::sync_channel(1);
            let worker = std::thread::spawn(move || {
                send.send(reload(fifo.to_str().unwrap())).unwrap();
            });
            let err = receive
                .recv_timeout(Duration::from_secs(5))
                .expect("a FIFO must be refused without waiting for a writer")
                .unwrap_err();
            worker.join().unwrap();
            assert_eq!(
                (err.code, err.path.as_str()),
                ("input_file_type", RELOAD_PNG_FLAG)
            );

            let encoded = File::options().write(true).open(&source).unwrap();
            for limit in [256 * 1024, StockTopTexture::MAX_PNG_BYTES] {
                encoded.set_len(limit as u64 + 1).unwrap();
                let err = failure(&source, "input_too_large");
                assert_eq!(err.message, format!("maximum {limit} bytes"));
            }
        }

        #[cfg(feature = "desktop")]
        #[test]
        fn stock_top_reload_file_boundary_returns_a_cold_immutable_png_snapshot() {
            use crate::stock_top_texture_command::read_reload_png as reload;

            let room = ReloadRoom::new("cold-snapshot");
            let path = room.0.join("fixed.png");
            let tmp = room.0.join("next.png");
            let old_png = include_bytes!("../examples/stock-top-pattern-64.png");
            fs::write(&path, old_png).unwrap();
            let first = reload(path.to_str().unwrap()).unwrap();
            assert_eq!(first.decode_entries(), 0);
            assert_eq!(first.extent().unwrap(), [64, 64]);

            let new_png = include_bytes!("../examples/stock-top-detail-256.png");
            fs::write(&tmp, new_png).unwrap();
            fs::rename(&tmp, &path).unwrap();
            let second = reload(path.to_str().unwrap()).unwrap();
            assert_eq!(second.decode_entries(), 0);
            assert_eq!(second.extent().unwrap(), [256, 256]);
            fs::remove_file(&path).unwrap();
            assert_eq!(first.image().unwrap().bytes(), old_png);
            assert_eq!(second.image().unwrap().bytes(), new_png);
            assert_eq!(first.decode_entries(), 1);
            assert_eq!(second.decode_entries(), 1);

            let mut translucent = Vec::new();
            let mut png = png::Encoder::new(&mut translucent, 64, 64);
            png.set_color(png::ColorType::Rgba);
            png.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
            let mut writer = png.write_header().unwrap();
            writer.write_image_data(&[127; 64 * 64 * 4]).unwrap();
            writer.finish().unwrap();
            fs::write(&path, translucent).unwrap();
            let cold = reload(path.to_str().unwrap()).unwrap();
            assert_eq!(cold.decode_entries(), 0);
            assert_eq!(cold.image().unwrap_err().0, "unsupported_stock_top_texture");
            assert_eq!(cold.decode_entries(), 1);
        }

        #[test]
        fn stock_top_reload_file_boundary_rejects_post_copy_timestamp_and_parent_changes() {
            use std::time::{Duration, UNIX_EPOCH};

            let room = ReloadRoom::new("stamp");
            let parent = room.0.join("directory");
            fs::create_dir(&parent).unwrap();
            let path = parent.join("fixed.png");
            fs::write(&path, b"stable bytes").unwrap();
            let leaf = LocalLeaf::pin(&path, super::super::RELOAD_PNG_FLAG).unwrap();
            let pinned = leaf.path_handle().unwrap();
            let descriptors = DescriptorFiles::open().unwrap();
            let mut source = descriptors.reopen(&pinned, O_NONBLOCK).unwrap();
            let metadata = source.metadata().unwrap();
            let before = leaf.regular_stamp(&source).unwrap();
            let mut bytes = Vec::new();
            source.read_to_end(&mut bytes).unwrap();
            leaf.verify_snapshot(&source, before, bytes.len()).unwrap();

            // Force an unambiguous date change on the same regular inode
            // after the content copy, without depending on a timer or race.
            let different = if metadata.modified().unwrap() == UNIX_EPOCH {
                UNIX_EPOCH + Duration::from_secs(60)
            } else {
                UNIX_EPOCH
            };
            source
                .set_times(fs::FileTimes::new().set_modified(different))
                .unwrap();
            let later = leaf.regular_stamp(&source).unwrap();
            assert!(later.identity == before.identity && later.len == before.len);
            assert_ne!(later.mtime, before.mtime);
            let err = leaf
                .verify_snapshot(&source, before, bytes.len())
                .unwrap_err();
            assert_eq!(err.code, "input_changed");

            fs::rename(&parent, room.0.join("formerly named")).unwrap();
            fs::create_dir(&parent).unwrap();
            fs::write(&path, &bytes).unwrap();
            assert!(leaf.regular_stamp(&pinned).unwrap() == later);
            let err = leaf
                .verify_snapshot(&source, later, bytes.len())
                .unwrap_err();
            assert_eq!(err.code, "input_changed");
        }

        #[test]
        fn stock_top_publication_distinguishes_pre_and_post_link_path_changes() {
            let name = format!(
                "rozz-top-publish-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            );
            let directory = std::env::temp_dir().join(name);
            fs::create_dir(&directory).unwrap();
            struct Scratch(std::path::PathBuf);
            impl Drop for Scratch {
                fn drop(&mut self) {
                    let _ = fs::remove_dir_all(&self.0);
                }
            }
            let scratch = Scratch(directory);
            let path = scratch.0.join("new.scene.json");
            let destination = LocalLeaf::pin(&path, "--out").unwrap();
            let descriptors = DescriptorFiles::open().unwrap();
            let error = destination
                .publish(&descriptors, b"complete staged copy", || {
                    fs::write(&path, b"another writer's final leaf").unwrap();
                    Ok(())
                })
                .unwrap_err();
            assert_eq!(error.code, "output_conflict");
            assert_eq!(fs::read(&path).unwrap(), b"another writer's final leaf");
            assert_eq!(fs::read_dir(&scratch.0).unwrap().count(), 1);
            let fresh = scratch.0.join("manually selected fresh.scene.json");
            LocalLeaf::pin(&fresh, "--out")
                .unwrap()
                .publish(&descriptors, b"complete staged copy", || Ok(()))
                .unwrap();
            assert_eq!(fs::read(&fresh).unwrap(), b"complete staged copy");
            assert_eq!(fs::read_dir(&scratch.0).unwrap().count(), 2);

            let directory = scratch.0.join("original chosen output");
            let displaced = scratch.0.join("displaced");
            fs::create_dir(&directory).unwrap();
            let request = directory.join("must-not-publish.scene.json");
            let original_parent = LocalLeaf::pin(&request, "--out").unwrap();
            let error = original_parent
                .publish(&descriptors, b"complete snapshot", || {
                    fs::rename(&directory, &displaced).unwrap();
                    fs::create_dir(&directory).unwrap();
                    Ok(())
                })
                .unwrap_err();
            assert_eq!(error.code, "output_changed");
            assert!(fs::read_dir(&directory).unwrap().next().is_none());
            assert!(fs::read_dir(displaced).unwrap().next().is_none());

            // Exercise the real anonymous publish, then move its directory
            // before asking the receipt step to confirm the requested path.
            let output = LocalLeaf::pin(&request, "--out").unwrap();
            let mut staged = open_at(
                &output.parent,
                c".",
                O_TMPFILE | O_WRONLY | O_CLOEXEC,
                0o600,
            )
            .unwrap();
            let complete = b"the complete committed scene";
            staged.write_all(complete).unwrap();
            staged.sync_all().unwrap();
            descriptors
                .publish(&staged, &output.parent, &output.leaf, complete.len())
                .unwrap();
            assert_eq!(fs::read(&request).unwrap(), complete);
            let committed_dir = scratch.0.join("moved after successful publication");
            fs::rename(&directory, &committed_dir).unwrap();
            fs::create_dir(&directory).unwrap();
            let error = output.verify_published(&staged).unwrap_err();
            assert_eq!(error.code, "output_published_path_changed");
            assert!(!request.exists());
            assert_eq!(
                fs::read(committed_dir.join(request.file_name().unwrap())).unwrap(),
                complete
            );
            assert_eq!(fs::read_dir(committed_dir).unwrap().count(), 1);
        }

        #[cfg(feature = "desktop")]
        #[test]
        fn committed_stock_top_copy_opens_after_moving_json_without_the_png() {
            use crate::{desktop::WindowInput, scene::Scene, Options};

            let scratch = std::env::temp_dir().join(format!(
                "rozz-top-moved-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos(),
            ));
            fs::create_dir(&scratch).unwrap();
            struct Cleanup(std::path::PathBuf);
            impl Drop for Cleanup {
                fn drop(&mut self) {
                    let _ = fs::remove_dir_all(&self.0);
                }
            }
            let scratch = Cleanup(scratch);
            let input = scratch.0.join("source.scene.json");
            let png = scratch.0.join("source.png");
            let output = scratch.0.join("authored.scene.json");
            let relocated = scratch.0.join("moved");
            fs::create_dir(&relocated).unwrap();
            let original = include_bytes!("../examples/human-stock-top.scene.json");
            fs::write(&input, original).unwrap();
            let mut texels = Vec::new();
            let mut image = png::Encoder::new(&mut texels, 64, 64);
            image.set_color(png::ColorType::Rgb);
            image.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
            let mut writer = image.write_header().unwrap();
            writer.write_image_data(&vec![170; 64 * 64 * 3]).unwrap();
            writer.finish().unwrap();
            fs::write(&png, &texels).unwrap();
            let args = [
                "--scene",
                input.to_str().unwrap(),
                "--png",
                png.to_str().unwrap(),
                "--out",
                output.to_str().unwrap(),
            ]
            .map(str::to_owned);
            routes::run(&args).unwrap();
            assert_eq!(fs::read(&input).unwrap(), original);
            assert_eq!(fs::read(&png).unwrap(), texels);
            let moved = relocated.join("only project.scene.json");
            fs::rename(output, &moved).unwrap();
            fs::remove_file(png).unwrap();
            let window = ["window", "--scene", moved.to_str().unwrap()].map(str::to_owned);
            let loaded = crate::window_input(&Options::parse(&window).unwrap()).unwrap();
            let WindowInput::Loaded(loaded) = loaded else {
                panic!("the embedded project must use the committed open route, not legacy import");
            };
            let source = Scene::parse(std::str::from_utf8(original).unwrap()).unwrap();
            assert_eq!(loaded.path, moved);
            let loaded = loaded.scene.into_scene();
            assert_eq!(loaded.objects, source.objects);
            assert_eq!(loaded.camera, source.camera);
            assert_eq!(loaded.light, source.light);
            let old_top = source.stock_athletic_top.unwrap();
            let new_top = loaded.stock_athletic_top.unwrap();
            assert_eq!(new_top.actor, old_top.actor);
            assert_eq!(new_top.base_color, old_top.base_color);
            assert_eq!(new_top.texture.unwrap().image().unwrap().bytes(), texels);
        }
    }
}

// A single platform selection for the shared CLI. The command implementations never
// fall back to unverified filename I/O when a host has no held-handle adapter.
#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
use linux::routes;
#[cfg(all(windows, target_arch = "x86_64"))]
use windows_terrain::routes;
#[cfg(not(any(
    all(
        target_os = "linux",
        target_arch = "x86_64",
        target_pointer_width = "64"
    ),
    all(windows, target_arch = "x86_64")
)))]
#[path = "stock_top_texture_command/portable_routes_unavailable.rs"]
mod routes;
pub(crate) use routes::{
    run, run_base_color, run_metallic_roughness, run_normal, run_skeletal_snapshot,
    run_stock_animation, run_terrain_placement,
};

// A flag's value cannot select a route. Mixed source types stay unsupported
// before path resolution; the shared playback parser validates all other flags.
#[cfg(any(test, all(target_os = "windows", target_arch = "x86_64")))]
fn direct_asset_playback_only(command: &str, args: &[String]) -> bool {
    if command != "play-external-rig" {
        return false;
    }
    let mut asset = false;
    for pair in args.chunks(2) {
        match pair[0].as_str() {
            "--asset" => asset = true,
            "--scene" | "--actor-project" => return false,
            _ => {}
        }
    }
    asset
}

pub(crate) fn run_external_rig(command: &str, args: &[String]) -> Result<String> {
    #[cfg(all(
        target_os = "linux",
        target_arch = "x86_64",
        target_pointer_width = "64"
    ))]
    {
        linux::run_external_rig(command, args)
    }
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        if direct_asset_playback_only(command, args) {
            return windows_terrain::external_rig::run(args);
        }
        if matches!(
            command,
            "import-external-rig" | "sample-external-rig" | "export-external-rig"
        ) {
            return windows_terrain::external_rig::run_portable(command, args);
        }
        Err(error(
            "external_rig_platform",
            command,
            "Windows x64 local NTFS supports import/sample/export of the portable rig envelope and direct play-external-rig --asset; other workflows require x86_64 Linux",
        ))
    }
    #[cfg(not(any(
        all(
            target_os = "linux",
            target_arch = "x86_64",
            target_pointer_width = "64"
        ),
        all(target_os = "windows", target_arch = "x86_64")
    )))]
    {
        let _ = args;
        Err(error(
            "external_rig_platform",
            command,
            "external rigs require x86_64 Linux, or Windows x64 local NTFS for portable rig commands and direct asset playback",
        ))
    }
}

pub(crate) const RIG_VIEW_ASSET_FLAG: &str = "--rig-asset";

pub(crate) fn run_external_rig_view(args: &[String]) -> Result<String> {
    #[cfg(all(
        feature = "desktop",
        target_os = "linux",
        target_arch = "x86_64",
        target_pointer_width = "64"
    ))]
    {
        linux::run_external_rig_view(args)
    }
    #[cfg(not(all(
        feature = "desktop",
        target_os = "linux",
        target_arch = "x86_64",
        target_pointer_width = "64"
    )))]
    {
        let _ = args;
        Err(error(
            "external_rig_view_platform",
            "window",
            "the read-only external rig viewer requires the Linux x86_64 X11 desktop build",
        ))
    }
}

#[cfg(test)]
mod direct_rig_scope_tests {
    use super::*;
    #[test]
    fn only_a_direct_asset_flag_selects_windows_rig_playback() {
        let cases: &[(&str, &[&str], bool)] = &[
            (
                "play-external-rig",
                &["--asset", "a.glb", "--clip", "Walk"],
                true,
            ),
            (
                "play-external-rig",
                &["--clip", "Run", "--asset", "a.glb"],
                true,
            ),
            (
                "play-external-rig",
                &["--asset", "a.glb", "--actor-project", "a.rzactor"],
                false,
            ),
            (
                "play-external-rig",
                &["--scene", "a.rig.scene.json", "--asset", "a.glb"],
                false,
            ),
            ("play-external-rig", &["--clip", "--asset"], false),
            ("sample-external-rig", &["--asset", "a.glb"], false),
            ("render-person-place", &["--asset", "a.glb"], false),
            ("play-external-rig", &[], false),
        ];
        for (command, words, expected) in cases {
            let args = words.iter().map(|s| s.to_string()).collect::<Vec<_>>();
            assert_eq!(
                direct_asset_playback_only(command, &args),
                *expected,
                "{command} {words:?}"
            );
        }
    }
}
