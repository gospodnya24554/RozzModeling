//! The native input/presentation adapter, not an Editor or a source owner.
use super::{Events, Keyboard, Keys};
use crate::{error, Result, SceneError};
use minifb::{Key, Scale, Window, WindowOptions};
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum AuthoredClipInput {
    None,
    Toggle,
    Previous,
    Next,
    First,
    Last,
    Switch,
    Blurred,
    Close,
}

pub(crate) struct AuthoredClipSurface {
    window: Window,
    events: Events,
    keyboard: Keyboard,
    dims: (u32, u32),
    fresh_input: bool,
}

fn desktop_error(why: impl std::fmt::Display) -> SceneError {
    error("desktop", "window", why)
}

impl AuthoredClipSurface {
    pub(crate) fn open(dims: (u32, u32)) -> Result<Self> {
        let mut window = Window::new(
            "RozzModeling | Authored clip",
            dims.0 as usize,
            dims.1 as usize,
            WindowOptions {
                resize: false,
                scale: Scale::X2,
                ..WindowOptions::default()
            },
        )
        .map_err(desktop_error)?;
        let events = Events::new(&window).map_err(desktop_error)?;
        let keyboard = Keyboard::default();
        window.set_input_callback(Box::new(keyboard.clone()));
        window.set_target_fps(0);
        Ok(Self {
            window,
            events,
            keyboard,
            dims,
            fresh_input: false,
        })
    }

    pub(crate) fn title(&mut self, title: &str) {
        self.window.set_title(title);
    }

    pub(crate) fn draw(&mut self, pixels: &[u32]) -> Result<()> {
        self.events
            .pump(&mut self.window, pixels, self.dims, false, false)
            .map_err(desktop_error)?;
        self.fresh_input = true;
        Ok(())
    }

    pub(crate) fn pending(&self) -> Result<bool> {
        let display = Events::display(&self.window).map_err(desktop_error)?;
        // SAFETY: this is the live minifb Xlib display, used on its owner
        // thread. XPending does not consume any event.
        Ok(unsafe { (self.events.xlib.XPending)(display) } > 0)
    }

    pub(crate) fn wait(&self, deadline: Option<Instant>) -> Result<()> {
        self.events
            .wait(&self.window, deadline)
            .map_err(desktop_error)
    }

    pub(crate) fn is_open(&self) -> bool {
        self.window.is_open()
    }

    pub(crate) fn has_focus(&mut self) -> bool {
        self.window.is_active()
    }

    pub(crate) fn input(&mut self) -> AuthoredClipInput {
        use AuthoredClipInput::*;
        if !self.window.is_open() {
            return Close;
        }
        if !std::mem::take(&mut self.fresh_input) {
            return None;
        }
        if !self.window.is_active() {
            self.keyboard.clear();
            return Blurred;
        }
        let keys = self.keyboard.read();
        let _ = self.keyboard.0.chars.take();
        key_input(keys)
    }
}

fn key_input(keys: Keys) -> AuthoredClipInput {
    use AuthoredClipInput::*;
    if keys.pressed(Key::Escape) {
        return Close;
    }
    for (key, action) in [
        (Key::Space, Toggle),
        (Key::Left, Previous),
        (Key::Right, Next),
        (Key::Home, First),
        (Key::End, Last),
        (Key::C, Switch),
    ] {
        let bit = 1u128 << key as usize;
        if keys.edges == bit && keys.held & !bit == 0 {
            return action;
        }
    }
    None
}

#[cfg(test)]
#[test]
fn authored_clip_surface_latches_short_edges_and_rejects_chords() {
    use minifb::InputCallback;
    let mut keys = Keyboard::default();
    keys.set_key_state(Key::Space, true);
    keys.set_key_state(Key::Space, false);
    assert!(matches!(key_input(keys.read()), AuthoredClipInput::Toggle));
    assert!(matches!(key_input(keys.read()), AuthoredClipInput::None));
    keys.set_key_state(Key::Left, true);
    keys.set_key_state(Key::Right, true);
    assert!(matches!(key_input(keys.read()), AuthoredClipInput::None));
    keys.clear();
    keys.set_key_state(Key::LeftCtrl, true);
    keys.set_key_state(Key::Right, true);
    assert!(matches!(key_input(keys.read()), AuthoredClipInput::None));
    keys.clear();
    keys.set_key_state(Key::Escape, true);
    keys.set_key_state(Key::Escape, false);
    assert!(matches!(key_input(keys.read()), AuthoredClipInput::Close));
}

// Exercise the real key-edge adapter in a process with no display server.
#[cfg(test)]
#[test]
fn authored_clip_surface_requests_switch_on_a_single_c_press() {
    use minifb::InputCallback;
    let mut keys = Keyboard::default();
    keys.set_key_state(Key::C, true);
    keys.set_key_state(Key::C, false);
    assert!(
        key_input(keys.read()) == AuthoredClipInput::Switch,
        "an isolated C edge must request a clip switch from the native viewer"
    );
    assert!(key_input(keys.read()) == AuthoredClipInput::None);
    keys.set_key_state(Key::LeftCtrl, true);
    keys.set_key_state(Key::C, true);
    keys.set_key_state(Key::C, false);
    assert!(key_input(keys.read()) == AuthoredClipInput::None);
}
