//! A presentation-scoped confirmation for one named, already authored bend.
use super::{
    editor::{Editor, Effects},
    key_action,
    ui::{Action, Layout, Rect},
    Keys,
};
use crate::scene::{Geometry, PointBend};
use minifb::Key;

#[derive(Clone, Copy)]
enum Target {
    Human,
    Static,
}

impl Target {
    fn bend(self, geometry: &Geometry) -> Option<&PointBend> {
        match self {
            Self::Human => geometry.point_bend(),
            Self::Static => geometry.static_point_bend(),
        }
    }
}

pub(super) struct Request {
    serial: u64,
    revision: (u64, u64),
    selection: usize,
    target: Target,
    pub(super) actor: String,
    pub(super) bend: PointBend,
}

impl Request {
    pub(super) fn owner_label(&self) -> &'static str {
        match self.target {
            Target::Human => "Human",
            Target::Static => "Mesh",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Frame {
    serial: u64,
    canvas: (u32, u32),
    rect: Rect,
}

#[derive(Default)]
pub(super) struct ClearBend {
    serial: u64,
    shown: Option<Frame>,
    input: Option<Frame>,
    inhibit_enter: bool,
}

pub(super) struct Input {
    pub(super) keys: Keys,
    pub(super) hit: Option<Action>,
    pub(super) active: bool,
    pub(super) anchor_active: bool,
    pub(super) canvas: (u32, u32),
    pub(super) native: (usize, usize),
}

impl ClearBend {
    pub(super) fn frame(
        editor: &Editor,
        layout: &Layout,
        canvas: (u32, u32),
        native: (usize, usize),
    ) -> Option<Frame> {
        if (canvas.0 as usize, canvas.1 as usize) != native {
            return None;
        }
        Some(Frame {
            serial: editor.state.clear_bend.as_ref()?.serial,
            canvas,
            rect: layout.clear_bend_dialog()?,
        })
    }

    // The pump can collect events queued before drawing the new canvas.
    // Only accept an event when it followed an earlier successful submission
    // of the same popup with the same canvas hit targets.
    pub(super) fn submitted(&mut self, frame: Option<Frame>) {
        self.input = frame.filter(|f| self.shown == Some(*f));
        self.shown = frame;
    }

    pub(super) fn cancel(&mut self, editor: &mut Editor, effects: &mut Effects) {
        if editor.state.clear_bend.take().is_some() {
            editor.status("Kept the authored bend.", false);
            effects.chrome = true;
        }
        self.submitted(None);
        self.inhibit_enter = false;
    }

    pub(super) fn handle(
        &mut self,
        editor: &mut Editor,
        layout: &Layout,
        input: Input,
        effects: &mut Effects,
    ) -> bool {
        let enter_down = input.keys.active(Key::Enter) || input.keys.active(Key::NumPadEnter);
        let other_modal = editor.state.close || editor.state.help || editor.state.quality.is_some();
        if let Some(pending) = &editor.state.clear_bend {
            if !input.active || input.keys.pressed(Key::Escape) {
                self.cancel(editor, effects);
                return true;
            }
            let same_owner = editor
                .doc
                .scene
                .objects
                .get(editor.state.selected)
                .is_some_and(|o| {
                    o.id == pending.actor && pending.target.bend(&o.geometry) == Some(&pending.bend)
                });
            if editor.state.selected != pending.selection
                || editor.doc.view_revision() != pending.revision
                || !same_owner
                || editor.state.number.is_some()
                || other_modal
                || input.anchor_active
            {
                self.cancel(editor, effects);
                editor.status(
                    "The named bend or selection changed. Open Clear bend again.",
                    true,
                );
                return true;
            }
            let now = Self::frame(editor, layout, input.canvas, input.native);
            let fresh = now.is_some() && now == self.input;
            if !enter_down {
                self.inhibit_enter = false;
            } else if !fresh {
                self.inhibit_enter = true;
            }
            let enter = !input.keys.ctrl()
                && !input.keys.alt()
                && !self.inhibit_enter
                && (input.keys.pressed(Key::Enter) || input.keys.pressed(Key::NumPadEnter));
            if fresh && input.hit == Some(Action::KeepBend) {
                self.cancel(editor, effects);
            } else if fresh && (enter || input.hit == Some(Action::ConfirmBendClear)) {
                let request = editor.state.clear_bend.take().expect("pending clear");
                self.submitted(None);
                self.inhibit_enter = false;
                let result = match request.target {
                    Target::Human => editor.doc.clear_bend_controller(
                        request.selection,
                        &request.actor,
                        &request.bend,
                    ),
                    Target::Static => editor.doc.clear_static_bend_controller(
                        request.selection,
                        &request.actor,
                        &request.bend,
                    ),
                };
                match result {
                    Ok(()) => {
                        editor.status("Authored bend cleared. Undo restores it.", false);
                        effects.world = true;
                    }
                    Err(error) => editor.status(error.to_string(), true),
                }
                effects.chrome = true;
            }
            return true;
        }
        if !input.active || other_modal || input.anchor_active {
            return false;
        }
        // Inspector click is the only static entry. The existing hotkey
        // remains Human-scoped, even when a static owner is selected.
        let target = if input.hit == Some(Action::BeginBendClear) {
            if input.keys.pressed(Key::Escape) {
                return true;
            }
            Target::Static
        } else if key_action(input.keys) == Some(Action::BeginBendClear) {
            Target::Human
        } else {
            return false;
        };
        effects.chrome = true;
        if editor.state.number.is_some() {
            editor.status(
                "Apply or cancel the current value before clearing a bend.",
                false,
            );
        } else if layout.clear_bend_dialog().is_none()
            || (input.canvas.0 as usize, input.canvas.1 as usize) != input.native
        {
            editor.status(
                "Resize to a settled window to show the Clear bend prompt.",
                false,
            );
        } else if let Some((object, bend)) = editor
            .doc
            .scene
            .objects
            .get(editor.state.selected)
            .and_then(|o| target.bend(&o.geometry).map(|bend| (o, bend)))
        {
            self.serial = self.serial.wrapping_add(1);
            self.submitted(None);
            self.inhibit_enter = enter_down;
            editor.state.clear_bend = Some(Request {
                serial: self.serial,
                revision: editor.doc.view_revision(),
                selection: editor.state.selected,
                target,
                actor: object.id.clone(),
                bend: bend.clone(),
            });
            editor.status("Confirm before clearing the authored bend.", false);
        } else {
            editor.status(
                match target {
                    Target::Human => "Select a human with an existing bend first.",
                    Target::Static => "Select a static mesh with an existing bend first.",
                },
                false,
            );
        }
        true
    }
}

#[cfg(test)]
#[path = "desktop_clear_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "desktop_static_clear_tests.rs"]
mod static_tests;
