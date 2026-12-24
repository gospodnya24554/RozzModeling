//! Native inspector action for a frame the user has actually been shown.
use super::{
    anchor::RasterStamp,
    base_color_reload::{BaseColorFrame, BaseColorRaster},
    editor::{Editor, Effects},
    ui::{Action, Layout, Rect},
};

#[derive(Clone, Copy, PartialEq)]
pub(super) struct ClearBaseColorFrame {
    owner: BaseColorFrame,
    raster: RasterStamp,
    button: Rect,
}

impl ClearBaseColorFrame {
    pub(super) fn new(
        editor: &Editor,
        layout: &Layout,
        native: (usize, usize),
        raster: RasterStamp,
        color_raster: Option<BaseColorRaster>,
    ) -> Option<Self> {
        if raster.revision != editor.doc.view_revision() || raster.viewport != layout.viewport {
            return None;
        }
        Some(Self {
            owner: BaseColorFrame::new(editor, layout, native, raster.canvas, color_raster)?,
            raster,
            button: layout.clear_base_color_button(
                &editor.state,
                editor.doc.scene.objects.get(editor.state.selected),
            )?,
        })
    }
}

#[derive(Default)]
pub(super) struct ClearBaseColor {
    shown: Option<ClearBaseColorFrame>,
    input: Option<ClearBaseColorFrame>,
}

impl ClearBaseColor {
    pub(super) fn submitted(&mut self, frame: Option<ClearBaseColorFrame>) {
        // X11 may already have queued the click before the later blit.
        self.input = frame.filter(|f| Some(*f) == self.shown);
        self.shown = frame;
    }

    pub(super) fn click(
        &mut self,
        editor: &mut Editor,
        hit: Option<Action>,
        current: Option<ClearBaseColorFrame>,
        clean_recorded_down: Option<(usize, usize)>,
        effects: &mut Effects,
    ) -> bool {
        if hit != Some(Action::ClearBaseColor) {
            return false;
        }
        let Some(frame) = current.filter(|f| {
            Some(*f) == self.input
                && clean_recorded_down.is_some_and(|point| f.button.has(point))
                && f.owner.current(editor)
        }) else {
            return true;
        };
        self.submitted(None);
        effects.chrome = true;
        match editor
            .doc
            .clear_base_color_png(editor.state.selected, frame.owner.stamp())
        {
            Ok(()) => {
                editor.status(
                    "Base-color PNG cleared. Undo restores it; Save keeps the edit.",
                    false,
                );
                effects.paint = true;
            }
            Err(why) => editor.status(why.to_string(), true),
        }
        true
    }
}

// Inspect the same native batch after the genuine Button1 event was put
// back. This only certifies the queued click; it consumes neither input
// nor the later minifb callback. A newly arriving unmatched click cannot
// borrow this receipt or the sampled held-button state.
#[cfg(target_os = "linux")]
mod x11 {
    use x11_dl::xlib;

    pub(in super::super) struct NativeClearClick {
        expected: xlib::XButtonEvent,
        pressed: bool,
        released: bool,
        blocked: bool,
    }

    impl NativeClearClick {
        pub(in super::super) fn new(expected: xlib::XButtonEvent) -> Self {
            Self {
                expected,
                pressed: false,
                released: false,
                blocked: false,
            }
        }

        pub(in super::super) fn accepted(&self) -> bool {
            self.pressed && !self.blocked
        }

        pub(in super::super) unsafe extern "C" fn observe(
            _: *mut xlib::Display,
            event: *mut xlib::XEvent,
            data: *mut std::ffi::c_char,
        ) -> std::ffi::c_int {
            // SAFETY: Xlib supplies a live event and the caller passes this
            // exclusive observer for the duration of a synchronous scan.
            let (this, event) = unsafe { (&mut *data.cast::<Self>(), &*event) };
            this.inspect(event);
            0 // XCheckIfEvent must never consume any item.
        }

        fn inspect(&mut self, event: &xlib::XEvent) {
            // SAFETY: read the matching tagged union arm for inspected events.
            unsafe {
                match event.type_ {
                    xlib::ButtonPress | xlib::ButtonRelease => {
                        let b = event.button;
                        let down = event.type_ == xlib::ButtonPress;
                        let mask = xlib::LockMask
                            | xlib::Mod2Mask
                            | if down { 0 } else { xlib::Button1Mask };
                        if b.window != self.expected.window
                            || b.button != xlib::Button1
                            || b.send_event != 0
                            || b.state & !mask != 0
                        {
                            self.blocked = true;
                        } else if down {
                            self.blocked |= self.pressed
                                || self.released
                                || (b.x, b.y, b.time, b.serial)
                                    != (
                                        self.expected.x,
                                        self.expected.y,
                                        self.expected.time,
                                        self.expected.serial,
                                    );
                            self.pressed = true;
                        } else {
                            self.blocked |= !self.pressed || self.released;
                            self.released = true;
                        }
                    }
                    xlib::KeyPress
                    | xlib::KeyRelease
                    | xlib::FocusIn
                    | xlib::FocusOut
                    | xlib::ConfigureNotify
                    | xlib::UnmapNotify
                    | xlib::DestroyNotify
                    | xlib::ClientMessage
                        if event.any.window == self.expected.window =>
                    {
                        self.blocked = true;
                    }
                    _ => {}
                }
            }
        }
    }

    #[cfg(test)]
    #[test]
    fn clear_base_color_native_queue_needs_one_genuine_unmodified_press() {
        let input = |kind, button, window, send_event, state| xlib::XEvent {
            button: xlib::XButtonEvent {
                type_: kind,
                button,
                window,
                send_event,
                state,
                x: 150,
                y: 190,
                time: 911,
                serial: 47,
                ..unsafe { std::mem::zeroed() }
            },
        };
        let down = input(xlib::ButtonPress, xlib::Button1, 21, 0, xlib::Mod2Mask);
        let release = input(xlib::ButtonRelease, xlib::Button1, 21, 0, xlib::Button1Mask);
        let accepts = |batch: &[xlib::XEvent]| {
            let mut proof = NativeClearClick::new(unsafe { down.button });
            for event in batch {
                proof.inspect(event);
            }
            proof.accepted()
        };
        let foreign = input(xlib::ButtonPress, xlib::Button1, 22, 0, 0);
        let synthetic = input(xlib::ButtonPress, xlib::Button1, 21, 1, 0);
        let modified = input(xlib::ButtonPress, xlib::Button1, 21, 0, xlib::ShiftMask);
        let right = input(xlib::ButtonPress, xlib::Button3, 21, 0, 0);
        let focus_out = xlib::XEvent {
            focus_change: xlib::XFocusChangeEvent {
                type_: xlib::FocusOut,
                window: 21,
                serial: 48,
                send_event: 0,
                display: std::ptr::null_mut(),
                mode: 0,
                detail: 0,
            },
        };
        assert!(accepts(&[down]));
        assert!(accepts(&[down, release]));
        for batch in [
            &[][..],
            &[foreign],
            &[synthetic],
            &[modified],
            &[down, right],
            &[release, down],
            &[down, down],
            &[down, focus_out],
        ] {
            assert!(!accepts(batch));
        }
    }
}

#[cfg(target_os = "linux")]
pub(super) use x11::NativeClearClick;
