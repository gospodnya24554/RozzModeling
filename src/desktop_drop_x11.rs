//! Xdnd v3-v5 on a private XCB connection. The proxy has its own queue, so
//! minifb cannot swallow drops. XCB errors (including vanished source/target
//! windows) are ordinary error replies/events; no process-global Xlib handler.
use super::{uri_list, DropResult};
use std::{
    ffi::{c_char, c_void, CStr},
    ptr,
    time::{Duration, Instant},
};
type Conn = *mut c_void;
#[repr(C)]
struct Cookie {
    seq: u32,
}
#[repr(C)]
struct AtomReply {
    response: u8,
    second: u8,
    seq: u16,
    len: u32,
    value: u32,
}
#[repr(C)]
struct Property {
    response: u8,
    format: u8,
    seq: u16,
    len: u32,
    kind: u32,
    after: u32,
    count: u32,
    pad: [u8; 12],
}
#[link(name = "libxcb.so.1", kind = "dylib", modifiers = "+verbatim")]
unsafe extern "C" {
    fn xcb_connect(name: *const c_char, screen: *mut i32) -> Conn;
    fn xcb_disconnect(c: Conn);
    fn xcb_connection_has_error(c: Conn) -> i32;
    fn xcb_get_file_descriptor(c: Conn) -> i32;
    fn xcb_generate_id(c: Conn) -> u32;
    fn xcb_intern_atom(c: Conn, only: u8, n: u16, s: *const c_char) -> Cookie;
    fn xcb_intern_atom_reply(c: Conn, cookie: Cookie, err: *mut *mut c_void) -> *mut AtomReply;
    fn xcb_create_window(
        c: Conn,
        depth: u8,
        id: u32,
        parent: u32,
        x: i16,
        y: i16,
        w: u16,
        h: u16,
        border: u16,
        class: u16,
        visual: u32,
        mask: u32,
        values: *const c_void,
    ) -> Cookie;
    fn xcb_change_property(
        c: Conn,
        mode: u8,
        win: u32,
        prop: u32,
        kind: u32,
        format: u8,
        n: u32,
        data: *const c_void,
    ) -> Cookie;
    fn xcb_delete_property(c: Conn, win: u32, prop: u32) -> Cookie;
    fn xcb_get_property(
        c: Conn,
        delete: u8,
        win: u32,
        prop: u32,
        kind: u32,
        off: u32,
        n: u32,
    ) -> Cookie;
    fn xcb_get_property_reply(c: Conn, cookie: Cookie, err: *mut *mut c_void) -> *mut Property;
    fn xcb_get_property_value(p: *const Property) -> *mut c_void;
    fn xcb_get_property_value_length(p: *const Property) -> i32;
    fn xcb_get_selection_owner(c: Conn, selection: u32) -> Cookie;
    fn xcb_get_selection_owner_reply(
        c: Conn,
        cookie: Cookie,
        err: *mut *mut c_void,
    ) -> *mut AtomReply;
    fn xcb_convert_selection(
        c: Conn,
        requestor: u32,
        sel: u32,
        target: u32,
        prop: u32,
        time: u32,
    ) -> Cookie;
    fn xcb_send_event(c: Conn, propagate: u8, to: u32, mask: u32, event: *const c_char) -> Cookie;
    fn xcb_poll_for_event(c: Conn) -> *mut u8;
    fn xcb_flush(c: Conn) -> i32;
    fn free(p: *mut c_void);
}
struct Connection(Conn);
impl Drop for Connection {
    fn drop(&mut self) {
        unsafe { xcb_disconnect(self.0) }
    }
}
// XCB allocates events/replies with malloc. Ignore error bodies in checked queries.
fn atom_value(p: *mut AtomReply) -> u32 {
    if p.is_null() {
        return 0;
    }
    unsafe {
        let value = (*p).value;
        free(p.cast());
        value
    }
}
struct Atoms {
    aware: u32,
    proxy: u32,
    enter: u32,
    position: u32,
    status: u32,
    leave: u32,
    drop: u32,
    finished: u32,
    selection: u32,
    types: u32,
    copy: u32,
    uri: u32,
    property: u32,
}
pub(in super::super) struct Receiver {
    conn: Connection,
    window: u32,
    proxy: u32,
    a: Atoms,
    source: u32,
    admits: bool,
    copy_position: bool,
    pending: Option<Instant>,
    ready: bool,
}
fn word(ev: &[u8; 32], i: usize) -> u32 {
    u32::from_ne_bytes(ev[i..i + 4].try_into().unwrap())
}
impl Receiver {
    pub(in super::super) fn new(window: &minifb::Window) -> Result<Self, String> {
        // SAFETY: private connection, owned on the same thread as the parent window.
        unsafe {
            let d = xcb_connect(ptr::null(), ptr::null_mut());
            if d.is_null() {
                return Err("Native drop connection unavailable.".into());
            }
            let conn = Connection(d);
            if xcb_connection_has_error(d) != 0 {
                return Err("Native drop connection unavailable.".into());
            }
            let atom = |s: &CStr| {
                let v = atom_value(xcb_intern_atom_reply(
                    d,
                    xcb_intern_atom(d, 0, s.to_bytes().len() as u16, s.as_ptr()),
                    ptr::null_mut(),
                ));
                if v == 0 {
                    Err("Native drop atoms unavailable.".to_string())
                } else {
                    Ok(v)
                }
            };
            let a = Atoms {
                aware: atom(c"XdndAware")?,
                proxy: atom(c"XdndProxy")?,
                enter: atom(c"XdndEnter")?,
                position: atom(c"XdndPosition")?,
                status: atom(c"XdndStatus")?,
                leave: atom(c"XdndLeave")?,
                drop: atom(c"XdndDrop")?,
                finished: atom(c"XdndFinished")?,
                selection: atom(c"XdndSelection")?,
                types: atom(c"XdndTypeList")?,
                copy: atom(c"XdndActionCopy")?,
                uri: atom(c"text/uri-list")?,
                property: atom(c"ROZZ_DROP_URI")?,
            };
            let win = window.get_window_handle() as usize as u32;
            let proxy = xcb_generate_id(d);
            xcb_create_window(d, 0, proxy, win, 0, 0, 1, 1, 0, 2, 0, 0, ptr::null());
            let version = 5u32;
            for id in [win, proxy] {
                xcb_change_property(d, 0, id, a.aware, 4, 32, 1, (&raw const version).cast());
                xcb_change_property(d, 0, id, a.proxy, 33, 32, 1, (&raw const proxy).cast());
            }
            xcb_flush(d);
            Ok(Self {
                conn,
                window: win,
                proxy,
                a,
                source: 0,
                admits: false,
                copy_position: false,
                pending: None,
                ready: false,
            })
        }
    }
    fn property(&self, w: u32, p: u32, kind: u32, format: u8, max: usize) -> Option<Vec<u8>> {
        // SAFETY: bound requested bytes before issuing the query; copy only a
        // complete result of expected type/format, before freeing its owner.
        unsafe {
            let c = self.conn.0;
            let reply = xcb_get_property_reply(
                c,
                xcb_get_property(c, 0, w, p, kind, 0, max.div_ceil(4) as u32),
                ptr::null_mut(),
            );
            if reply.is_null() {
                return None;
            }
            let r = &*reply;
            let n = xcb_get_property_value_length(r);
            let result = if r.kind == kind
                && r.format == format
                && r.after == 0
                && n > 0
                && n as usize <= max
            {
                Some(
                    std::slice::from_raw_parts(xcb_get_property_value(r).cast::<u8>(), n as usize)
                        .to_vec(),
                )
            } else {
                None
            };
            free(reply.cast());
            result
        }
    }
    fn owner(&self) -> u32 {
        unsafe {
            let c = self.conn.0;
            atom_value(xcb_get_selection_owner_reply(
                c,
                xcb_get_selection_owner(c, self.a.selection),
                ptr::null_mut(),
            ))
        }
    }
    fn reply(&self, kind: u32, yes: bool) {
        if self.source == 0 {
            return;
        }
        let mut ev = [0u8; 32];
        ev[0] = 33;
        ev[1] = 32;
        for (offset, v) in [
            (4, self.source),
            (8, kind),
            (12, self.window),
            (16, u32::from(yes)),
            (
                if kind == self.a.status { 28 } else { 20 },
                if yes { self.a.copy } else { 0 },
            ),
        ] {
            ev[offset..offset + 4].copy_from_slice(&v.to_ne_bytes());
        }
        unsafe {
            xcb_send_event(self.conn.0, 0, self.source, 0, ev.as_ptr().cast());
            xcb_flush(self.conn.0);
        }
    }
    fn clear(&mut self) {
        self.pending = None;
        self.admits = false;
        self.copy_position = false;
        self.source = 0;
    }
    pub(in super::super) fn fd(&self) -> i32 {
        unsafe { xcb_get_file_descriptor(self.conn.0) }
    }
    pub(in super::super) fn deadline(&self) -> Option<Instant> {
        if self.ready {
            Some(Instant::now())
        } else {
            self.pending.map(|t| t + Duration::from_secs(3))
        }
    }
    pub(in super::super) fn complete(&mut self, accepted: bool) {
        if self.pending.is_some() {
            self.reply(self.a.finished, accepted);
        }
        self.clear();
    }
    pub(in super::super) fn take(&mut self) -> Option<DropResult> {
        let c = self.conn.0;
        self.ready = true;
        for _ in 0..64 {
            // SAFETY: XCB returns null or a malloc-owned full 32-byte event.
            let ev = unsafe {
                let p = xcb_poll_for_event(c);
                if p.is_null() {
                    self.ready = false;
                    break;
                }
                let e = ptr::read_unaligned(p.cast::<[u8; 32]>());
                free(p.cast());
                e
            };
            let ty = ev[0] & 127;
            if ty == 33 && ev[1] == 32 && [self.window, self.proxy].contains(&word(&ev, 4)) {
                let msg = word(&ev, 8);
                let src = word(&ev, 12);
                if msg == self.a.enter && src != 0 {
                    self.clear();
                    self.source = src;
                    let flags = word(&ev, 16);
                    self.admits = (3..=5).contains(&(flags >> 24))
                        && if flags & 1 != 0 {
                            self.property(src, self.a.types, 4, 32, 256)
                                .is_some_and(|b| {
                                    b.as_chunks::<4>().0.contains(&self.a.uri.to_ne_bytes())
                                })
                        } else {
                            [20, 24, 28].into_iter().any(|i| word(&ev, i) == self.a.uri)
                        };
                } else if src != 0 && src == self.source {
                    if msg == self.a.position {
                        self.copy_position = self.admits && word(&ev, 28) == self.a.copy;
                        self.reply(self.a.status, self.copy_position);
                    } else if msg == self.a.leave {
                        self.clear();
                    } else if msg == self.a.drop {
                        if !self.copy_position || self.pending.is_some() || self.owner() != src {
                            self.reply(self.a.finished, false);
                            self.clear();
                            continue;
                        }
                        unsafe {
                            xcb_delete_property(c, self.proxy, self.a.property);
                            xcb_convert_selection(
                                c,
                                self.proxy,
                                self.a.selection,
                                self.a.uri,
                                self.a.property,
                                word(&ev, 20),
                            );
                            xcb_flush(c);
                        }
                        self.pending = Some(Instant::now());
                    }
                }
            } else if ty == 31
                && self.pending.is_some()
                && word(&ev, 8) == self.proxy
                && word(&ev, 12) == self.a.selection
                && word(&ev, 16) == self.a.uri
            {
                let result = if word(&ev, 20) != self.a.property || self.owner() != self.source {
                    Err("Drop source changed.")
                } else {
                    self.property(self.proxy, self.a.property, self.a.uri, 8, 16384)
                        .ok_or("Unsupported or oversized drop payload.")
                        .and_then(|b| uri_list(&b))
                };
                unsafe {
                    xcb_delete_property(c, self.proxy, self.a.property);
                }
                return Some(result);
            }
        }
        if self
            .pending
            .is_some_and(|t| t.elapsed() >= Duration::from_secs(3))
        {
            self.reply(self.a.finished, false);
            self.clear();
            return Some(Err("File drop timed out."));
        }
        None
    }
}
impl Drop for Receiver {
    fn drop(&mut self) {
        if self.pending.is_some() {
            self.reply(self.a.finished, false);
        }
        // Closing the connection destroys its proxy. The parent belongs to
        // minifb; remove our advertisement there without touching its event mask.
        unsafe {
            for p in [self.a.proxy, self.a.aware] {
                xcb_delete_property(self.conn.0, self.window, p);
            }
            xcb_flush(self.conn.0);
        }
    }
}
