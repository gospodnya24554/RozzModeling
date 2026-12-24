//! Thin Win32 WM_DROPFILES notification; minifb owns and pumps the window.
//! No filesystem/scene operations in the callback. Same validator as Xdnd.
use super::DropResult;
use std::{
    cell::RefCell,
    ffi::{c_void, OsString},
    os::windows::ffi::OsStringExt,
    path::PathBuf,
};
type H = *mut c_void;
type Proc = unsafe extern "system" fn(H, u32, usize, isize, usize, usize) -> isize;
#[link(name = "comctl32")]
unsafe extern "system" {
    fn SetWindowSubclass(hwnd: H, call: Proc, id: usize, data: usize) -> i32;
    fn RemoveWindowSubclass(hwnd: H, call: Proc, id: usize) -> i32;
    fn DefSubclassProc(hwnd: H, msg: u32, wp: usize, lp: isize) -> isize;
}
#[link(name = "shell32")]
unsafe extern "system" {
    fn DragAcceptFiles(hwnd: H, accept: i32);
    fn DragQueryFileW(drop: H, index: u32, name: *mut u16, n: u32) -> u32;
    fn DragFinish(drop: H);
}
pub(in super::super) struct Receiver {
    hwnd: H,
    pending: Box<RefCell<Option<DropResult>>>,
}
const ID: usize = 0x52445a;
unsafe extern "system" fn callback(
    hwnd: H,
    msg: u32,
    wp: usize,
    lp: isize,
    _id: usize,
    data: usize,
) -> isize {
    if msg != 0x0233 {
        return unsafe { DefSubclassProc(hwnd, msg, wp, lp) };
    }
    let drop = wp as H;
    // SAFETY: HDROP valid for this message; shell reports UTF-16 counts excluding NUL.
    let result = unsafe {
        let n = DragQueryFileW(drop, u32::MAX, std::ptr::null_mut(), 0);
        let len = if n == 1 {
            DragQueryFileW(drop, 0, std::ptr::null_mut(), 0)
        } else {
            0
        };
        let result = if (1..=8192).contains(&len) {
            let mut s = vec![0u16; len as usize + 1];
            if DragQueryFileW(drop, 0, s.as_mut_ptr(), len + 1) == len {
                s.truncate(len as usize);
                Ok(PathBuf::from(OsString::from_wide(&s)))
            } else {
                Err("Unreadable native file drop.")
            }
        } else {
            Err("Drop one bounded local file.")
        };
        DragFinish(drop);
        result
    };
    // SAFETY: pointer remains stable in the owner-thread Box until subclass removed.
    let queue = unsafe { &*(data as *const RefCell<Option<DropResult>>) };
    if let Ok(mut q) = queue.try_borrow_mut() {
        if q.is_none() {
            *q = Some(result);
        }
    }
    0
}
impl Receiver {
    pub(in super::super) fn new(window: &minifb::Window) -> Result<Self, String> {
        let hwnd = window.get_window_handle();
        let pending = Box::new(RefCell::new(None));
        // SAFETY: both registration and unregistration are on minifb's owner thread.
        unsafe {
            if SetWindowSubclass(
                hwnd,
                callback,
                ID,
                (&*pending as *const RefCell<Option<DropResult>>) as usize,
            ) == 0
            {
                return Err("Cannot register native file drop.".into());
            }
            DragAcceptFiles(hwnd, 1);
        }
        Ok(Self { hwnd, pending })
    }
    pub(in super::super) fn deadline(&self) -> Option<std::time::Instant> {
        None
    }
    pub(in super::super) fn complete(&mut self, _accepted: bool) {}
    pub(in super::super) fn take(&mut self) -> Option<DropResult> {
        self.pending.get_mut().take()
    }
}
impl Drop for Receiver {
    fn drop(&mut self) {
        unsafe {
            DragAcceptFiles(self.hwnd, 0);
            RemoveWindowSubclass(self.hwnd, callback, ID);
        }
    }
}
