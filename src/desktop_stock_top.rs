//! Only recorded native input against submitted stock controls is accepted.
use super::{
    editor::{Editor, Effects},
    model::StockTopReloadLease,
    preview::{StockStep, StockTopView},
    stock_loop::StockTransportAction,
    stock_top_loader::{LoadEvent, LoadToken, StockTopLoader},
    ui::{
        stock_loop_name, stock_top_pose_label, Action, Layout, StockTopChrome, StockTopPoseChrome,
        StockTransportChrome,
    },
};
use std::time::Instant;

#[derive(Default)]
pub(super) struct StockTopClicks {
    shown: Option<StockTopChrome>,
    input: Option<StockTopChrome>,
    held: Option<StockTopPoseChrome>,
    transport: Option<StockTransportChrome>,
}

pub(super) struct StockTopInput {
    // Coordinates of the down event in the native client grid, not its
    // later cursor sample. None includes backends without that provenance.
    pub(super) down: Option<(usize, usize)>,
    pub(super) previous_left: bool,
    pub(super) mixed: bool,
    pub(super) native: (usize, usize),
}

#[derive(Clone, Copy)]
pub(super) struct ReloadInput {
    pub(super) native: (usize, usize),
    pub(super) displayed: Option<StockTopView>,
    pub(super) fresh_f8: bool,
}

impl StockTopClicks {
    pub(super) fn submitted(&mut self, chrome: Option<StockTopChrome>) {
        // A Button1 may have been queued before this submission. Both
        // successful submissions must describe the same visible controls.
        self.input = chrome
            .map(StockTopChrome::tint_only)
            .filter(|c| Some(*c) == self.shown.map(StockTopChrome::tint_only));
        self.held = self
            .input
            .and(chrome.and_then(|c| c.held))
            .filter(|held| Some(*held) == self.shown.and_then(|old| old.held));
        self.transport = self
            .input
            .and(chrome.and_then(|c| c.transport))
            .zip(self.shown.and_then(|old| old.transport))
            .filter(|(new, old)| new.stable_controls(*old))
            .map(|(new, _)| new);
        self.shown = chrome;
    }

    fn received(
        &self,
        editor: &Editor,
        layout: &Layout,
        input: StockTopInput,
    ) -> Option<((usize, usize), StockTopChrome)> {
        let down = input
            .down
            .filter(|_| !input.previous_left && !input.mixed)?;
        Some((down, self.current_chrome(editor, layout, input.native)?))
    }

    fn current_chrome(
        &self,
        editor: &Editor,
        layout: &Layout,
        native: (usize, usize),
    ) -> Option<StockTopChrome> {
        let chrome = layout.stock_top_chrome(&editor.state, native)?;
        (self.input == Some(chrome.tint_only())
            && chrome.revision == editor.doc.view_revision()
            && chrome.owner == editor.state.selected)
            .then_some(chrome)
    }

    pub(super) fn reload_owner(
        &self,
        editor: &Editor,
        layout: &Layout,
        input: ReloadInput,
    ) -> Option<(usize, StockTopView)> {
        if !input.fresh_f8 {
            return None;
        }
        self.reload_target(editor, layout, input.native, input.displayed)
    }

    fn reload_target(
        &self,
        editor: &Editor,
        layout: &Layout,
        native: (usize, usize),
        displayed: Option<StockTopView>,
    ) -> Option<(usize, StockTopView)> {
        let displayed =
            displayed.filter(|shown| Some(*shown) == editor.doc.preview.stock_top_view())?;
        let chrome = self.current_chrome(editor, layout, native)?;
        editor
            .doc
            .scene
            .stock_athletic_top
            .as_ref()
            .is_some_and(|top| top.texture.is_some())
            .then_some((chrome.owner, displayed))
    }

    pub(super) fn reload_view(
        &self,
        editor: &Editor,
        layout: &Layout,
        native: (usize, usize),
        displayed: Option<StockTopView>,
    ) -> Option<StockTopView> {
        self.reload_target(editor, layout, native, displayed)
            .map(|(_, view)| view)
    }

    pub(super) fn apply_transport(
        &self,
        editor: &mut Editor,
        layout: &Layout,
        input: StockTopInput,
        now: Instant,
        effects: &mut Effects,
    ) {
        let Some((down, chrome)) = self.received(editor, layout, input) else {
            return;
        };
        let Some(transport) = chrome.transport.filter(|t| Some(*t) == self.transport) else {
            return;
        };
        let Some((_, action)) = transport
            .buttons
            .into_iter()
            .find(|(r, action)| r.has(down) && transport.enabled(*action))
        else {
            return;
        };
        match editor
            .doc
            .stock_transport(chrome.owner, transport.state, action, now)
        {
            Ok(true) => {
                effects.stock_transport = true;
                effects.chrome = true;
                match action {
                    StockTransportAction::Play(kind) => {
                        editor.status(format!("Playing stock {}.", stock_loop_name(kind)), false);
                    }
                    StockTransportAction::Pause => editor.status("Stock pose paused.", false),
                }
            }
            Ok(false) => {}
            Err(error) => {
                pause_stock(editor, effects);
                editor.status(error.to_string(), true);
                effects.chrome = true;
            }
        }
    }

    pub(super) fn apply(
        &self,
        editor: &mut Editor,
        layout: &Layout,
        input: StockTopInput,
        effects: &mut Effects,
    ) {
        let Some((down, chrome)) = self.received(editor, layout, input) else {
            return;
        };
        if let Some((_, swatch)) = chrome.buttons.into_iter().find(|(r, _)| r.has(down)) {
            match editor
                .doc
                .edit_stock_top_color(chrome.owner, swatch.color())
            {
                Ok(true) => {
                    effects.world = true;
                    effects.chrome = true;
                    editor.status("Top color updated.", false);
                }
                Ok(false) => {}
                Err(e) => {
                    effects.chrome = true;
                    editor.status(e.to_string(), true);
                }
            }
            return;
        }
        let Some(held) = chrome.held.filter(|h| Some(*h) == self.held) else {
            return;
        };
        let Some((_, pose)) = held.buttons.into_iter().find(|(r, _)| r.has(down)) else {
            return;
        };
        match editor.doc.hold_stock_top(chrome.owner, held.view, pose) {
            Ok(true) => {
                effects.world = true;
                effects.chrome = true;
                editor.status(format!("Held pose: {}", stock_top_pose_label(pose)), false);
            }
            Ok(false) => {}
            Err(e) => {
                effects.chrome = true;
                editor.status(e.to_string(), true);
            }
        }
    }
}

struct ReloadJob {
    token: LoadToken,
    lease: StockTopReloadLease,
    ready: Option<LoadEvent>,
}

/// Window-side coordination. Only the worker reads or decodes the chosen PNG.
pub(super) struct StockTopReload {
    loader: StockTopLoader,
    job: Option<ReloadJob>,
}

impl StockTopReload {
    pub(super) fn new(fixed_path: &str) -> Self {
        Self {
            loader: StockTopLoader::new(fixed_path),
            job: None,
        }
    }

    pub(super) fn request(
        &mut self,
        editor: &mut Editor,
        owner: usize,
        displayed: StockTopView,
        effects: &mut Effects,
    ) {
        if self.job.is_some() {
            return;
        }
        // A cancelled worker may still be leaving the bounded read. Do not
        // wait on it or start a second worker. Retire it if it already exited.
        let _ = self.loader.poll();
        if self.loader.is_busy() {
            return;
        }
        let prepared = editor.doc.begin_stock_top_reload(owner, displayed);
        match prepared {
            Ok((lease, work)) => match self.loader.start(work) {
                Ok(Some(token)) => {
                    self.job = Some(ReloadJob {
                        token,
                        lease,
                        ready: None,
                    });
                    editor.status(
                        "Loading stock top PNG. The current top stays visible.",
                        false,
                    );
                    effects.chrome = true;
                }
                Ok(None) => {}
                Err(why) => reload_failed(editor, effects, why),
            },
            Err(why) => reload_failed(editor, effects, why),
        }
    }

    pub(super) fn cancel(&mut self, editor: &mut Editor, effects: &mut Effects) -> bool {
        let Some(job) = self.job.take() else {
            return false;
        };
        self.loader.cancel(job.token);
        if !effects.chrome {
            editor.status("Stock top PNG reload cancelled.", false);
            effects.chrome = true;
        }
        true
    }

    pub(super) fn needs_pump(&self, can_present: bool) -> bool {
        self.job.as_ref().is_some_and(|job| match &job.ready {
            // Until the window receives a terminal message it must not enter
            // an unbounded native wait, even if the worker has already exited.
            None => true,
            Some(event) => event.result.is_err() || can_present,
        })
    }

    /// False leaves the regular stock clock alone. A successful edit uses the
    /// freshly presented key for one redraw, not the pose at request time.
    pub(super) fn advance(
        &mut self,
        editor: &mut Editor,
        displayed: Option<StockTopView>,
        effects: &mut Effects,
    ) -> bool {
        let selected = editor.state.selected;
        let Some(job) = self.job.as_mut() else {
            return false;
        };
        if !editor.doc.stock_top_reload_current(selected, &job.lease) {
            self.cancel(editor, effects);
            return false;
        }
        if job.ready.is_none() {
            job.ready = self.loader.poll().filter(|event| event.token == job.token);
        }
        let Some(event) = &job.ready else {
            return false;
        };
        if effects.chrome || (event.result.is_ok() && displayed.is_none()) {
            return false;
        }
        let job = self.job.take().expect("ready job");
        let event = job.ready.expect("terminal reload result");
        let result = match event.result {
            Ok(prepared) => editor
                .doc
                .finish_stock_top_reload(
                    selected,
                    displayed.expect("an eligible presented pose"),
                    job.lease,
                    prepared,
                )
                .map_err(|why| why.to_string()),
            Err(why) => Err(why.to_string()),
        };
        match result {
            Ok(true) => {
                effects.world = true;
                effects.chrome = true;
                editor.status("Stock top PNG reloaded. Save to keep the edit.", false);
                true
            }
            Ok(false) => {
                editor.status("Stock top PNG unchanged.", false);
                effects.chrome = true;
                false
            }
            Err(why) => {
                reload_failed(editor, effects, why);
                false
            }
        }
    }
}

fn reload_failed(editor: &mut Editor, effects: &mut Effects, why: impl std::fmt::Display) {
    editor.status(format!("Stock top PNG not reloaded: {why}"), true);
    effects.chrome = true;
}

/// minifb can observe a close, focus loss or resize *during* a successful
/// blit/pump. Such a return is not authority for any new transport action.
pub(super) fn finish_stock_pump(
    editor: &mut Editor,
    chrome: Option<StockTopChrome>,
    same_native_window: bool,
    effects: &mut Effects,
) -> Option<StockTopChrome> {
    let after = chrome.map(|mut c| {
        c.transport = c.transport.filter(|transport| {
            same_native_window
                && c.revision == editor.doc.view_revision()
                && c.owner == editor.state.selected
                && Some(transport.state) == editor.doc.preview.stock_top_state()
        });
        c
    });
    if after.and_then(|c| c.transport).is_none() && pause_stock(editor, effects) {
        editor.status("Stock pose paused.", false);
    }
    after
}

pub(super) fn pause_stock(editor: &mut Editor, effects: &mut Effects) -> bool {
    if editor.doc.preview.pause_stock() {
        effects.stock_transport = true;
        effects.chrome = true;
        true
    } else {
        false
    }
}

pub(super) fn keeps_stock_frame(action: Action) -> bool {
    matches!(
        action,
        Action::StockTopColor(_)
            | Action::Undo
            | Action::Redo
            | Action::Save
            | Action::SaveCopy
            | Action::Capture
            | Action::Reset
    )
}

/// Called once after native input, so authored operations use the displayed
/// key and a timer opportunity never preempts the matching native gesture.
pub(super) fn tick_stock(
    editor: &mut Editor,
    now: Instant,
    active: bool,
    keep_shown: bool,
    effects: &mut Effects,
) -> Option<StockStep> {
    if !editor.doc.preview.stock_playing() {
        return None;
    }
    if !active {
        pause_stock(editor, effects);
        editor.status("Stock pose paused.", false);
        return None;
    }
    if keep_shown {
        return None;
    }
    match editor.doc.tick_stock(editor.state.selected, now) {
        Ok(Some(step)) => {
            effects.world = true;
            effects.chrome = true;
            Some(step)
        }
        Ok(None) => None,
        Err(error) => {
            pause_stock(editor, effects);
            editor.status(error.to_string(), true);
            None
        }
    }
}

pub(super) fn restore_stock_frame(
    editor: &mut Editor,
    step: StockStep,
    error: impl std::fmt::Display,
    effects: &mut Effects,
) -> Result<(), crate::scene::SceneError> {
    editor.doc.rollback_stock(step)?;
    editor.status(format!("Stock playback paused: {error}"), true);
    effects.stock_transport = true;
    effects.chrome = true;
    Ok(())
}

#[cfg(test)]
mod reload_tests {
    use super::*;
    use crate::{
        desktop::model::Document,
        scene::{Scene, StockTopTexture},
    };

    #[test]
    fn reload_authority_requires_f8_for_start_and_the_latest_display_for_commit() {
        let mut scene =
            Scene::parse(include_str!("../examples/human-stock-top.scene.json")).unwrap();
        let old = include_bytes!("../examples/stock-top-pattern-64.png");
        scene
            .attach_stock_top_texture(StockTopTexture::from_png(old.to_vec()).unwrap())
            .unwrap();
        let mut editor = Editor::new(Document::new(scene, None).unwrap());
        editor.state.static_add_input = true;
        let layout = editor.layout((1280, 760));
        let native = (1280, 760);
        let chrome = layout.stock_top_chrome(&editor.state, native).unwrap();
        let displayed = editor.doc.preview.stock_top_view();
        let input = ReloadInput {
            native,
            displayed,
            fresh_f8: true,
        };
        let mut clicks = StockTopClicks::default();
        clicks.submitted(Some(chrome));
        assert!(clicks.reload_owner(&editor, &layout, input).is_none());
        clicks.submitted(Some(chrome));
        for stale in [
            ReloadInput {
                fresh_f8: false,
                ..input
            },
            ReloadInput {
                displayed: None,
                ..input
            },
            ReloadInput {
                native: (1279, 760),
                ..input
            },
        ] {
            assert!(clicks.reload_owner(&editor, &layout, stale).is_none());
        }
        editor.state.selected = 1;
        assert!(clicks.reload_owner(&editor, &layout, input).is_none());
        editor.state.selected = 0;
        clicks.submitted(None);
        assert!(clicks.reload_owner(&editor, &layout, input).is_none());
        clicks.submitted(Some(chrome));
        clicks.submitted(Some(chrome));
        assert_eq!(
            clicks.reload_owner(&editor, &layout, input),
            displayed.map(|view| (0, view))
        );
        assert!(!editor.doc.dirty() && !editor.doc.can_undo());

        assert!(editor
            .doc
            .hold_stock_top(0, displayed.unwrap(), crate::rig::HeldStockTopPose::Walk40)
            .unwrap());
        let latest = editor.doc.preview.stock_top_view();
        assert_ne!(displayed, latest);
        assert!(clicks
            .reload_view(&editor, &layout, native, displayed)
            .is_none());
        assert_eq!(clicks.reload_view(&editor, &layout, native, latest), latest);

        assert!(editor
            .doc
            .edit_stock_top_color(0, glam::Vec3::new(0.7, 0.1, 0.2))
            .unwrap());
        assert!(
            clicks
                .reload_view(&editor, &layout, native, latest)
                .is_none(),
            "paused view is still the same, but the prior document revision is stale"
        );
    }
}
