//! Minimal x64 Windows SDK ABI. Existing file handles remain Rust-owned.
//! The caller supplies only one previously verified single name at a time.
use super::MAX_LEAF_WORDS;
use std::{
    ffi::c_void,
    fs::File,
    io,
    mem::offset_of,
    os::windows::io::{AsRawHandle, FromRawHandle, RawHandle},
    ptr,
};

const SYNCHRONIZE: u32 = 0x0010_0000;
const DELETE: u32 = 0x0001_0000;
const GENERIC_READ: u32 = 0x8000_0000;
const GENERIC_WRITE: u32 = 0x4000_0000;
const LIST_DIRECTORY: u32 = 0x1;
const ADD_FILE: u32 = 0x2;
const TRAVERSE: u32 = 0x20;
const READ_ATTRIBUTES: u32 = 0x80;
const SHARE_READ: u32 = 1;
const SHARE_WRITE: u32 = 2;
const SHARE_DELETE: u32 = 4;
const OPEN: u32 = 1;
const CREATE: u32 = 2;
const DIRECTORY: u32 = 1;
const NON_DIRECTORY: u32 = 0x40;
const OPEN_REPARSE_POINT: u32 = 0x0020_0000;
const SYNCHRONOUS_NONALERT: u32 = 0x20;
const NORMAL_ATTRIBUTE: u32 = 0x80;
const CASE_INSENSITIVE: u32 = 0x40;
const DRIVE_FIXED: u32 = 3;
const BASIC_INFO: i32 = 0;
const STANDARD_INFO: i32 = 1;
const RENAME_INFORMATION: i32 = 10;
const DISPOSITION_INFORMATION: i32 = 13;

pub(super) const SHARE_DIRECTORY: u32 = SHARE_READ | SHARE_WRITE;
pub(super) const ROOT_DIRECTORY_FLAGS: u32 = 0x0200_0000 | OPEN_REPARSE_POINT;

pub(super) fn directory_access(can_add: bool) -> u32 {
    LIST_DIRECTORY | TRAVERSE | READ_ATTRIBUTES | SYNCHRONIZE | if can_add { ADD_FILE } else { 0 }
}

#[repr(C)]
struct UnicodeString {
    len: u16,
    max_len: u16,
    data: *const u16,
}

#[repr(C)]
struct ObjectAttributes {
    len: u32,
    parent: RawHandle,
    name: *const UnicodeString,
    attributes: u32,
    security_descriptor: *const c_void,
    quality_of_service: *const c_void,
}

// First word is the native union of NTSTATUS and a pointer.
#[repr(C)]
#[derive(Default)]
struct IoStatus {
    status_or_pointer: usize,
    information: usize,
}

#[repr(C)]
#[derive(Default)]
struct BasicInfo {
    created: i64,
    accessed: i64,
    written: i64,
    changed: i64,
    attributes: u32,
}

#[repr(C)]
#[derive(Default)]
struct StandardInfo {
    allocation: i64,
    eof: i64,
    links: u32,
    delete_pending: u8,
    directory: u8,
}

#[repr(C)]
struct Rename {
    flags_or_replace: u32,
    parent: RawHandle,
    name_bytes: u32,
    name: [u16; MAX_LEAF_WORDS],
}

const _: () = {
    assert!(size_of::<UnicodeString>() == 16);
    assert!(size_of::<ObjectAttributes>() == 48);
    assert!(size_of::<IoStatus>() == 16);
    assert!(size_of::<BasicInfo>() == 40);
    assert!(size_of::<StandardInfo>() == 24);
    assert!(offset_of!(Rename, parent) == 8);
    assert!(offset_of!(Rename, name_bytes) == 16);
    assert!(offset_of!(Rename, name) == 20);
};

#[link(name = "ntdll")]
unsafe extern "system" {
    fn NtCreateFile(
        handle: *mut RawHandle,
        access: u32,
        attributes: *const ObjectAttributes,
        status: *mut IoStatus,
        allocation: *const i64,
        file_attributes: u32,
        share: u32,
        disposition: u32,
        options: u32,
        ea_buffer: *const c_void,
        ea_length: u32,
    ) -> i32;
    fn NtSetInformationFile(
        handle: RawHandle,
        status: *mut IoStatus,
        info: *const c_void,
        bytes: u32,
        class: i32,
    ) -> i32;
    fn RtlNtStatusToDosError(status: i32) -> u32;
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetDriveTypeW(root: *const u16) -> u32;
    fn GetVolumeInformationByHandleW(
        handle: RawHandle,
        volume_name: *mut u16,
        volume_name_words: u32,
        serial: *mut u32,
        max_component: *mut u32,
        filesystem_flags: *mut u32,
        filesystem_name: *mut u16,
        filesystem_name_words: u32,
    ) -> i32;
    fn GetFileInformationByHandleEx(
        handle: RawHandle,
        class: i32,
        buf: *mut c_void,
        len: u32,
    ) -> i32;
}

fn status_result(status: i32) -> io::Result<()> {
    if status >= 0 {
        Ok(())
    } else {
        // SAFETY: this is a scalar conversion defined for an NTSTATUS.
        Err(io::Error::from_raw_os_error(
            unsafe { RtlNtStatusToDosError(status) } as i32,
        ))
    }
}

pub(super) fn fixed_drive(root: &str) -> bool {
    let c: Vec<_> = root.encode_utf16().chain([0]).collect();
    // SAFETY: the caller generated a drive root; c is nul-terminated and live.
    (unsafe { GetDriveTypeW(c.as_ptr()) }) == DRIVE_FIXED
}

pub(super) fn is_ntfs(root: &File) -> io::Result<bool> {
    let mut name = [0_u16; 16];
    // SAFETY: root is live; optional outputs may be null; the buffer is
    // initialized and advertised in UTF-16 elements, not in bytes.
    let ok = unsafe {
        GetVolumeInformationByHandleW(
            root.as_raw_handle(),
            ptr::null_mut(),
            0,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            name.as_mut_ptr(),
            name.len() as u32,
        )
    };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(name[..5] == [78, 84, 70, 83, 0])
}

fn valid_single(name: &[u16]) -> bool {
    !name.is_empty()
        && name.len() <= MAX_LEAF_WORDS
        && !name.iter().any(|&u| matches!(u, 0 | 0x2f | 0x5c | 0x3a))
}

fn relative_open(
    parent: &File,
    name: &[u16],
    access: u32,
    share: u32,
    disposition: u32,
    options: u32,
) -> io::Result<File> {
    if !valid_single(name) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected one local NT name",
        ));
    }
    let len = std::mem::size_of_val(name) as u16;
    let wide = UnicodeString {
        len,
        max_len: len,
        data: name.as_ptr(),
    };
    let attributes = ObjectAttributes {
        len: size_of::<ObjectAttributes>() as u32,
        parent: parent.as_raw_handle(),
        name: &wide,
        attributes: CASE_INSENSITIVE,
        security_descriptor: ptr::null(),
        quality_of_service: ptr::null(),
    };
    let mut handle = ptr::null_mut();
    let mut ios = IoStatus::default();
    // SAFETY: the name is one counted UTF-16 component under a live owned
    // directory. The kernel cannot follow its terminal reparse point;
    // there is no intermediate name to traverse. The file object is opened
    // for synchronous I/O and data structures outlive the call.
    let status = unsafe {
        NtCreateFile(
            &mut handle,
            access | SYNCHRONIZE,
            &attributes,
            &mut ios,
            ptr::null(),
            if disposition == CREATE {
                NORMAL_ATTRIBUTE
            } else {
                0
            },
            share,
            disposition,
            options | OPEN_REPARSE_POINT | SYNCHRONOUS_NONALERT,
            ptr::null(),
            0,
        )
    };
    status_result(status)?;
    if handle.is_null() || handle as isize == -1 {
        return Err(io::Error::other(
            "the kernel returned no opened file handle",
        ));
    }
    // SAFETY: successful opening returned a new non-null owned handle.
    Ok(unsafe { File::from_raw_handle(handle) })
}

pub(super) fn open_directory(parent: &File, name: &[u16], can_add: bool) -> io::Result<File> {
    relative_open(
        parent,
        name,
        directory_access(can_add),
        SHARE_DIRECTORY,
        OPEN,
        DIRECTORY,
    )
}

pub(super) fn open_entry(parent: &File, name: &[u16]) -> io::Result<File> {
    relative_open(
        parent,
        name,
        READ_ATTRIBUTES,
        SHARE_READ | SHARE_WRITE | SHARE_DELETE,
        OPEN,
        0,
    )
}

pub(super) fn open_source(parent: &File, name: &[u16]) -> io::Result<File> {
    relative_open(parent, name, GENERIC_READ, SHARE_READ, OPEN, NON_DIRECTORY)
}

pub(super) fn create_staging(parent: &File, name: &[u16]) -> io::Result<File> {
    relative_open(
        parent,
        name,
        GENERIC_READ | GENERIC_WRITE | DELETE | READ_ATTRIBUTES,
        0,
        CREATE,
        NON_DIRECTORY,
    )
}

pub(super) struct State {
    pub(super) links: u32,
    pub(super) delete_pending: u8,
    pub(super) written: i64,
    pub(super) changed: i64,
}

pub(super) fn state(file: &File) -> io::Result<State> {
    let mut standard = StandardInfo::default();
    let mut basic = BasicInfo::default();
    // SAFETY: both SDK structs are C-layout with checked x64 sizes; file
    // stays open; each individual output is writable and non-overlapping.
    let first = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            STANDARD_INFO,
            (&mut standard as *mut StandardInfo).cast(),
            size_of::<StandardInfo>() as u32,
        )
    };
    if first == 0 {
        return Err(io::Error::last_os_error());
    }
    let second = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            BASIC_INFO,
            (&mut basic as *mut BasicInfo).cast(),
            size_of::<BasicInfo>() as u32,
        )
    };
    if second == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(State {
        links: standard.links,
        delete_pending: standard.delete_pending,
        written: basic.written,
        changed: basic.changed,
    })
}

pub(super) fn rename_new(staged: &File, parent: &File, name: &[u16]) -> io::Result<()> {
    if !valid_single(name) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected one local NT destination name",
        ));
    }
    let mut rename = Rename {
        flags_or_replace: 0,
        parent: parent.as_raw_handle(),
        name_bytes: std::mem::size_of_val(name) as u32,
        name: [0; MAX_LEAF_WORDS],
    };
    rename.name[..name.len()].copy_from_slice(name);
    let len = offset_of!(Rename, name) as u32 + rename.name_bytes;
    let mut ios = IoStatus::default();
    // SAFETY: held synchronous source and parent, exact counted relative
    // name bounded within the C-layout buffer, ReplaceIfExists is FALSE.
    // No original stage name is resolved and neither handle is consumed.
    status_result(unsafe {
        NtSetInformationFile(
            staged.as_raw_handle(),
            &mut ios,
            (&rename as *const Rename).cast(),
            len,
            RENAME_INFORMATION,
        )
    })
}

pub(super) fn remove_staging(staged: &File) -> io::Result<()> {
    let mut ios = IoStatus::default();
    let delete: u8 = 1;
    // SAFETY: FILE_DISPOSITION_INFORMATION is exactly one BOOLEAN; stage
    // always opened for synchronous I/O and DELETE. No pathname is traversed.
    status_result(unsafe {
        NtSetInformationFile(
            staged.as_raw_handle(),
            &mut ios,
            (&delete as *const u8).cast(),
            1,
            DISPOSITION_INFORMATION,
        )
    })
}
