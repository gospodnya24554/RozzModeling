//! Windows x64 file identity from an already-open file, not its name.
use std::{
    ffi::c_void,
    fs::{File, OpenOptions},
    io,
    os::windows::{fs::OpenOptionsExt, io::AsRawHandle},
    path::Path,
};

const FILE_READ_ATTRIBUTES: u32 = 0x80;
const FILE_ID_INFO_CLASS: i32 = 18;

#[repr(C)]
#[derive(Default, Eq, PartialEq)]
pub(crate) struct FileId {
    volume_serial_number: u64,
    file_identifier: [u8; 16],
}

const _: () = assert!(size_of::<FileId>() == 24);

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetFileInformationByHandleEx(
        file: *mut c_void,
        information_class: i32,
        buffer: *mut c_void,
        buffer_bytes: u32,
    ) -> i32;
}

pub(super) fn open_attributes(path: &Path) -> io::Result<File> {
    // Attribute access does not require opening the destination for reading
    // its contents or taking an exclusive lock on either user path.
    OpenOptions::new()
        .access_mode(FILE_READ_ATTRIBUTES)
        .open(path)
}

pub(crate) fn identity(file: &File) -> io::Result<FileId> {
    let mut result = FileId::default();
    // SAFETY: the live file handle is borrowed, not consumed. FILE_ID_INFO
    // is a u64 and sixteen byte ID in C layout; the kernel gets its full size.
    let ok = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            FILE_ID_INFO_CLASS,
            (&mut result as *mut FileId).cast(),
            size_of::<FileId>() as u32,
        )
    };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    if result.file_identifier == [0; 16] {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "the volume provided no stable file identity",
        ));
    }
    Ok(result)
}
