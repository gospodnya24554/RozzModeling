//! Native scene editor. Idle native damage re-presents cached viewport pixels;
//! geometry is rasterized again only when the view or authored document changes.
#[path = "desktop_add.rs"]
mod add;
#[path = "desktop_anchor.rs"]
mod anchor;
#[path = "desktop_base_color_clear.rs"]
mod base_color_clear;
#[path = "desktop_base_color_reload.rs"]
mod base_color_reload;
#[path = "desktop_clear.rs"]
mod clear_bend;
#[cfg(all(feature = "gpu", any(windows, target_os = "linux")))]
#[path = "desktop_detail.rs"]
mod detail;
#[path = "desktop_editor.rs"]
mod editor;
#[path = "desktop_hud.rs"]
mod hud;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[path = "desktop_indexed_view.rs"]
mod indexed_view;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) use indexed_view::run as run_indexed_view;
#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
pub(crate) use indexed_view::{compose_indexed_view_for_test, INDEXED_TEST_CANVAS_LEN};
#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
#[path = "desktop_authored_clip_surface.rs"]
mod authored_clip_surface;
#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
pub(crate) use authored_clip_surface::{AuthoredClipInput, AuthoredClipSurface};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[path = "desktop_height_atlas_view.rs"]
mod height_atlas_view;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) use height_atlas_view::run as run_height_atlas_view;
#[cfg(test)]
#[path = "desktop_asset_merge_tests.rs"]
mod asset_merge_tests;
#[cfg(test)]
#[path = "desktop_asset_open_tests.rs"]
mod asset_open_tests;
#[path = "desktop_asset_pages.rs"]
mod asset_pages;
#[path = "desktop_model.rs"]
mod model;
#[path = "desktop_motion.rs"]
mod motion;
#[path = "desktop_drop.rs"]
mod native_drop;
#[path = "desktop_preview.rs"]
mod preview;
#[path = "desktop_provider.rs"]
mod provider;
#[path = "desktop_recovery_store.rs"]
mod recovery_store;
#[cfg(test)]
#[path = "desktop_recovery_tests.rs"]
mod recovery_tests;
#[path = "desktop_stock_loop.rs"]
mod stock_loop;
#[path = "desktop_stock_top.rs"]
mod stock_top;
#[path = "desktop_stock_top_loader.rs"]
mod stock_top_loader;
#[path = "desktop_studio.rs"]
mod studio;
#[path = "desktop_ui.rs"]
mod ui;

use anchor::{AddInput, AnchorPicker, PickInput, PresentedViewport, RasterStamp};
#[cfg(target_os = "linux")]
use base_color_clear::NativeClearClick;
use base_color_clear::{ClearBaseColor, ClearBaseColorFrame};
use base_color_reload::{BaseColorFrame, BaseColorRaster, BaseColorReload};
use clear_bend::{ClearBend, Input as ClearInput};
use editor::{Editor, Effects};
use hud::SceneMonitor;
use model::{Document, RecoveryStamp};
use motion::Playback;
use recovery_store::RecoveryStore;
use stock_top::{
    finish_stock_pump, keeps_stock_frame, pause_stock, restore_stock_frame, tick_stock,
    ReloadInput, StockTopClicks, StockTopInput, StockTopReload,
};
use ui::{Action, PreviewAction, Screen, StockTopChrome, Timeline};

use crate::{
    output::{rss_bytes, write_png},
    render::Renderer,
    rig::Clip,
    scene::{Camera, Scene},
};
use glam::{Vec2, Vec3};
use minifb::{InputCallback, Key, MouseButton, MouseMode, Window, WindowOptions};
use std::{
    cell::{Cell, RefCell},
    error::Error,
    path::{Path, PathBuf},
    rc::Rc,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

const MAX_PIXELS: u32 = 4096 * 2160;
const RECOVERY_DEBOUNCE: Duration = Duration::from_millis(600);

#[derive(Default)]
struct RecoveryDebounce {
    observed: Option<RecoveryStamp>,
    deadline: Option<Instant>,
    durable: Option<(u64, u64)>,
}

impl RecoveryDebounce {
    fn observe(&mut self, current: Option<RecoveryStamp>, now: Instant) {
        if self.observed != current {
            self.observed = current;
            // Undo/redo must invalidate in-flight scheduling via the epoch.
            // An already durable scene revision need not be written again.
            self.deadline = current
                .filter(|s| self.durable != Some((s.instance, s.revision)))
                .map(|_| now + RECOVERY_DEBOUNCE);
        }
    }

    fn deadline(&self) -> Option<Instant> {
        self.deadline
    }

    fn take_due(&mut self, now: Instant) -> Option<RecoveryStamp> {
        if self.deadline.is_none_or(|deadline| now < deadline) {
            return None;
        }
        // A failed attempt can display its reason without retrying forever
        // at idle. A new accepted edit will establish a new deadline.
        self.deadline = None;
        self.observed
    }

    fn saved(&mut self, stamp: RecoveryStamp) {
        self.durable = Some((stamp.instance, stamp.revision));
    }
}

enum RecoveryStatus {
    Armed,
    Written(PathBuf),
    Failed(String),
    Disarmed,
}

pub(crate) struct ProjectRecovery {
    store: RecoveryStore,
    debounce: RecoveryDebounce,
    status: RecoveryStatus,
}

impl ProjectRecovery {
    pub(crate) fn new(root: &Path) -> std::io::Result<Self> {
        Ok(Self {
            store: RecoveryStore::new(root)?,
            debounce: RecoveryDebounce::default(),
            status: RecoveryStatus::Armed,
        })
    }

    fn deadline(&self) -> Option<Instant> {
        self.debounce.deadline()
    }

    fn advance(&mut self, doc: &Document, now: Instant, allowed: bool, idle: bool) -> bool {
        if doc.recovery_source().is_none() {
            self.debounce.observe(None, now);
            let changed = !matches!(self.status, RecoveryStatus::Disarmed);
            self.status = RecoveryStatus::Disarmed;
            return changed;
        }
        let current = if allowed { doc.recovery_stamp() } else { None };
        let changed = current != self.debounce.observed;
        self.debounce.observe(current, now);
        if !idle {
            return changed;
        }
        let Some(stamp) = self.debounce.take_due(now) else {
            return changed;
        };
        // Run only on the owner thread, after manual actions, with no
        // publisher that can outlive an edit, Save, or closing the window.
        self.status = match doc.recovery_snapshot(stamp) {
            Ok(Some(snapshot))
                if snapshot.stamp == stamp
                    && doc.recovery_stamp() == Some(stamp)
                    && doc.recovery_source() == Some(snapshot.source.as_path()) =>
            {
                match self.store.publish(&snapshot.bytes) {
                    Ok(path) => {
                        self.debounce.saved(stamp);
                        RecoveryStatus::Written(path)
                    }
                    Err(why) => RecoveryStatus::Failed(why.to_string()),
                }
            }
            Ok(_) => return changed,
            Err(why) => RecoveryStatus::Failed(why.to_string()),
        };
        true
    }

    fn title_detail(&self) -> String {
        if self.deadline().is_some() {
            return String::from(" | Recovery pending");
        }
        match &self.status {
            RecoveryStatus::Armed => String::from(" | Recovery on"),
            RecoveryStatus::Written(path) => format!(" | Recovery copy: {}", path.display()),
            RecoveryStatus::Failed(why) => format!(" | Recovery not written: {why}"),
            RecoveryStatus::Disarmed => String::from(" | Recovery off after Save Copy"),
        }
    }
}

/// The viewport can be minimized or larger than the renderer's safety limits.
fn size((w, h): (usize, usize), pixels: u32) -> (u32, u32) {
    let (w, h) = (w.max(1) as f64, h.max(1) as f64);
    let scale = (f64::from(pixels) / (w * h))
        .sqrt()
        .min(4096.0 / w.max(h))
        .min(1.);
    ((w * scale).max(1.) as u32, (h * scale).max(1.) as u32)
}

const VIEWPORT_SETTLE: Duration = Duration::from_millis(750);

#[derive(Default)]
struct ViewportTrim {
    layout: (usize, usize),
    ready_at: Option<Instant>,
}

impl ViewportTrim {
    fn due(&mut self, layout: (usize, usize), now: Instant) -> bool {
        if layout != self.layout {
            self.layout = layout;
            self.ready_at = Some(now + VIEWPORT_SETTLE);
            return false;
        }
        if self.ready_at.is_some_and(|ready| now >= ready) {
            self.ready_at = None;
            true
        } else {
            false
        }
    }
}

struct View {
    camera: Camera,
    yaw: f32,
    pitch: f32,
    distance: f32,
}

impl View {
    fn new(camera: Camera) -> Self {
        let v = camera.eye - camera.target;
        Self {
            camera,
            yaw: v.x.atan2(v.z),
            pitch: v.y.atan2(v.x.hypot(v.z)),
            distance: v.length(),
        }
    }

    fn orbit(&mut self, radians: Vec2) {
        let limit = 89_f32.to_radians();
        self.distance = self.distance.max(0.05);
        self.yaw = (self.yaw + radians.x) % std::f32::consts::TAU;
        self.pitch = (self.pitch + radians.y).clamp(-limit, limit);
        self.position_eye();
    }

    fn zoom(&mut self, steps: f32) {
        self.distance = (self.distance * (-0.14 * steps).exp()).clamp(0.05, 1.0e6);
        self.position_eye();
    }

    fn position_eye(&mut self) {
        let (x, z) = self.yaw.sin_cos();
        let (y, horizontal) = self.pitch.sin_cos();
        self.camera.eye =
            self.camera.target + self.distance * Vec3::new(horizontal * x, y, horizontal * z);
    }

    fn pan(&mut self, delta: Vec2, height: f32) {
        self.distance = self.distance.max(0.05);
        let back = (self.camera.eye - self.camera.target).normalize_or_zero();
        let right = Vec3::Y.cross(back).normalize_or_zero();
        let up = back.cross(right);
        let units_per_pixel =
            2. * self.distance * (0.5 * self.camera.fov_y_deg.to_radians()).tan() / height;
        let shift = (up * delta.y - right * delta.x) * units_per_pixel;
        // Match the scene coordinate bounds. At much larger coordinates a
        // subsequent close zoom can round eye and target to the same f32.
        let limit = Vec3::splat(8192.);
        self.camera.target = (self.camera.target + shift).clamp(-limit, limit);
        self.position_eye();
    }
    fn travel(&mut self, direction: Vec2, metres: f32) -> bool {
        if direction == Vec2::ZERO {
            return false;
        }
        let (s, c) = self.yaw.sin_cos();
        let d = direction.normalize();
        let shift = (Vec3::new(c, 0., -s) * d.x - Vec3::new(s, 0., c) * d.y) * metres;
        let limit = Vec3::splat(8192.);
        let target = (self.camera.target + shift).clamp(-limit, limit);
        if target == self.camera.target {
            return false;
        }
        self.camera.target = target;
        self.distance = self.distance.max(0.05);
        self.position_eye();
        true
    }
}

// The event callback latches quick key taps and ordered numeric characters.
#[derive(Default, Clone, Copy)]
struct Keys {
    held: u128,
    edges: u128,
    clear_bend_edge: bool,
    add_changes: u8,
    add_f10_downs: u8,
    add_f10_idle: bool,
    reload_f8_downs: u8,
    reload_f8_idle: bool,
}
impl Keys {
    const ADD_F10: u8 = 1;
    const ADD_OTHER_KEY_OR_CHAR: u8 = 2;
    const RELOAD_F8: u8 = 4;

    fn pressed(self, key: Key) -> bool {
        self.edges & (1 << key as usize) != 0
    }
    fn active(self, key: Key) -> bool {
        (self.held | self.edges) & (1 << key as usize) != 0
    }
    fn monitor_key(self) -> bool {
        let bit = 1u128 << Key::F4 as usize;
        self.edges == bit && self.held & !bit == 0
    }
    fn standalone_add_key(self) -> bool {
        let f10 = 1u128 << Key::F10 as usize;
        self.add_f10_downs == 1
            && self.add_f10_idle
            && self.add_changes == Self::ADD_F10
            && self.edges == f10
            && self.held & !f10 == 0
    }
    fn add_mouse_keyboard_clean(self) -> bool {
        self.held == 0 && self.edges == 0 && self.add_changes == 0
    }
    fn standalone_reload_key(self) -> bool {
        let f8 = 1u128 << Key::F8 as usize;
        self.reload_f8_downs == 1
            && self.reload_f8_idle
            && self.add_changes == Self::RELOAD_F8
            && self.edges == f8
            && self.held & !f8 == 0
    }
    fn ctrl(self) -> bool {
        self.active(Key::LeftCtrl) || self.active(Key::RightCtrl)
    }
    fn shift(self) -> bool {
        self.active(Key::LeftShift) || self.active(Key::RightShift)
    }
    fn alt(self) -> bool {
        self.active(Key::LeftAlt) || self.active(Key::RightAlt)
    }
}

#[derive(Default)]
struct Chars {
    bytes: [u8; 24],
    count: usize,
}
#[derive(Default)]
struct KeyData {
    keys: Cell<Keys>,
    chars: Cell<Chars>,
    track_add_form: Cell<bool>,
    capture_studio: Cell<bool>,
    studio: RefCell<studio::TextQueue>,
}
#[derive(Default, Clone)]
struct Keyboard(Rc<KeyData>);
impl Keyboard {
    fn read(&self) -> Keys {
        let keys = self.0.keys.get();
        self.0.keys.set(Keys {
            edges: 0,
            clear_bend_edge: false,
            add_changes: 0,
            add_f10_downs: 0,
            add_f10_idle: false,
            reload_f8_downs: 0,
            reload_f8_idle: false,
            ..keys
        });
        keys
    }
    fn clear(&self) {
        self.0.keys.take();
        self.0.chars.take();
        self.0.studio.borrow_mut().take();
        self.0.capture_studio.set(false);
        self.0.track_add_form.set(false);
    }
    fn track_studio(&self, active: bool) {
        self.0.capture_studio.set(active);
    }
    fn track_add_form(&self, active: bool) {
        self.0.track_add_form.set(active);
    }
}
impl InputCallback for Keyboard {
    fn add_char(&mut self, ch: u32) {
        if self.0.capture_studio.get() {
            let keys = self.0.keys.get();
            let held = |key: Key| keys.held & (1u128 << key as usize) != 0;
            if ![Key::LeftCtrl, Key::RightCtrl, Key::LeftAlt, Key::RightAlt]
                .into_iter()
                .any(held)
            {
                if let Some(ch) = char::from_u32(ch).filter(|c| !c.is_control()) {
                    self.0
                        .studio
                        .borrow_mut()
                        .push(studio::TextEvent::Insert(ch));
                }
            }
            return;
        }
        if self.0.track_add_form.get() {
            let mut keys = self.0.keys.get();
            keys.add_changes |= Keys::ADD_OTHER_KEY_OR_CHAR;
            self.0.keys.set(keys);
        }
        let Ok(ch) = u8::try_from(ch) else {
            return;
        };
        if !matches!(ch, b'0'..=b'9' | b'.' | b'-' | b'+' | b'e' | b'E') {
            return;
        }
        let mut chars = self.0.chars.take();
        if chars.count < chars.bytes.len() {
            chars.bytes[chars.count] = ch;
            chars.count += 1;
        }
        self.0.chars.set(chars);
    }
    fn set_key_state(&mut self, key: Key, down: bool) {
        let bit = 1u128 << key as usize;
        let mut keys = self.0.keys.get();
        if self.0.capture_studio.get() && down && keys.held & bit == 0 {
            use studio::TextEvent;
            let held = |key: Key| keys.held & (1u128 << key as usize) != 0;
            let ctrl = held(Key::LeftCtrl) || held(Key::RightCtrl);
            let alt = held(Key::LeftAlt) || held(Key::RightAlt);
            let event = match (key, ctrl, alt) {
                (Key::A, true, false) => Some(TextEvent::Clear),
                (Key::Enter | Key::NumPadEnter, false, false) => Some(TextEvent::Submit),
                (Key::Backspace, false, false) => Some(TextEvent::Backspace),
                (Key::Up, false, false) => Some(TextEvent::Recall),
                _ => None,
            };
            if let Some(event) = event {
                self.0.studio.borrow_mut().push(event);
            }
        }
        if self.0.track_add_form.get() {
            if key == Key::F10 {
                keys.add_changes |= Keys::ADD_F10;
                if down && keys.held & bit == 0 {
                    keys.add_f10_downs = keys.add_f10_downs.saturating_add(1);
                    // Sample at the event, before a held modifier can be
                    // released within this same native input pump.
                    keys.add_f10_idle = keys.add_f10_downs == 1 && keys.held == 0;
                }
            } else if key == Key::F8 {
                let earlier_f8 = keys.add_changes & Keys::RELOAD_F8 != 0;
                keys.add_changes |= Keys::RELOAD_F8;
                if down {
                    keys.reload_f8_downs = keys.reload_f8_downs.saturating_add(1);
                    keys.reload_f8_idle =
                        !earlier_f8 && keys.reload_f8_downs == 1 && keys.held == 0;
                }
            } else {
                keys.add_changes |= Keys::ADD_OTHER_KEY_OR_CHAR;
            }
        }
        if down {
            if key == Key::F9 && keys.held & bit == 0 {
                // Capture modifiers at the F9 edge, not a stale Shift tap
                // or modifier change before the UI drains this event batch.
                let held = |k: Key| keys.held & (1 << k as usize) != 0;
                keys.clear_bend_edge |= (held(Key::LeftShift) || held(Key::RightShift))
                    && !(held(Key::LeftCtrl)
                        || held(Key::RightCtrl)
                        || held(Key::LeftAlt)
                        || held(Key::RightAlt));
            }
            keys.edges |= bit & !keys.held;
            keys.held |= bit;
        } else {
            keys.held &= !bit;
        }
        self.0.keys.set(keys);
    }
}

#[derive(Default)]
struct Controls {
    drag: Option<(bool, Vec2)>,
    spin: bool,
    down: bool,
}
struct Pointer {
    cursor: Vec2,
    in_view: bool,
    left: bool,
    right: bool,
    wheel: f32,
    height: f32,
}
impl Controls {
    fn step(&mut self, pointer: Pointer, keys: Keys, dt: f32, view: &mut View) -> bool {
        if keys.pressed(Key::Space) {
            self.spin = !self.spin;
        }
        let pan = pointer.right;
        let down = pointer.left || pointer.right;
        let start = pointer.in_view && !self.down;
        self.down = down;
        let drag = (down && (start || self.drag.is_some())).then_some((pan, pointer.cursor));
        let mut delta = Vec2::ZERO;
        if let (Some((old_pan, old_pos)), Some((_, pos))) = (self.drag, drag) {
            if old_pan == pan {
                delta = pos - old_pos;
            }
        }
        self.drag = drag;

        let axis =
            |plus, minus| (i8::from(keys.active(plus)) - i8::from(keys.active(minus))) as f32;
        let mut angles = Vec2::ZERO;
        if !keys.alt() && !keys.ctrl() {
            angles = Vec2::new(axis(Key::Right, Key::Left), axis(Key::Up, Key::Down)) * (1.5 * dt);
        }
        if self.spin {
            angles.x += 0.4 * dt;
        }
        if pan && delta != Vec2::ZERO {
            view.pan(delta, pointer.height);
        } else if !pan {
            angles += Vec2::new(-delta.x, delta.y) * (3. / pointer.height);
        }
        if angles != Vec2::ZERO {
            view.orbit(angles);
        }
        let zoom = pointer.wheel
            + dt * 9. * (axis(Key::Equal, Key::Minus) + axis(Key::NumPadPlus, Key::NumPadMinus));
        if zoom != 0. {
            view.zoom(zoom);
        }
        angles != Vec2::ZERO || delta != Vec2::ZERO || zoom != 0.
    }
}

fn key_action(keys: Keys) -> Option<Action> {
    if keys.clear_bend_edge {
        return Some(Action::BeginBendClear);
    }
    if keys.ctrl() {
        if keys.pressed(Key::S) {
            return Some(if keys.shift() {
                Action::SaveCopy
            } else {
                Action::Save
            });
        }
        if keys.pressed(Key::Z) {
            return Some(if keys.shift() {
                Action::Redo
            } else {
                Action::Undo
            });
        }
        if keys.pressed(Key::D) {
            return Some(Action::Duplicate);
        }
        if keys.pressed(Key::Y) {
            return Some(Action::Redo);
        }
        return None;
    }
    if keys.pressed(Key::H) || keys.pressed(Key::F1) {
        Some(Action::Help)
    } else if keys.pressed(Key::F3) && !keys.alt() && !keys.shift() {
        Some(Action::ProposeMaterial)
    } else if keys.pressed(Key::F6) && !keys.alt() && !keys.shift() {
        Some(Action::ApplyMaterial)
    } else if keys.pressed(Key::R) {
        Some(Action::Reset)
    } else if keys.pressed(Key::Q) && !keys.alt() {
        Some(Action::Quality)
    } else if keys.pressed(Key::P) {
        Some(Action::Capture)
    } else if keys.pressed(Key::Delete) {
        Some(Action::Delete)
    } else {
        None
    }
}

fn proposal_enter_action(keys: Keys, had_number: bool, pending: bool) -> Option<Action> {
    (pending
        && !had_number
        && !keys.ctrl()
        && !keys.alt()
        && !keys.shift()
        && (keys.pressed(Key::Enter) || keys.pressed(Key::NumPadEnter)))
    .then_some(Action::ApplyMaterial)
}

struct MediaInput {
    press: Option<Vec2>,
    cursor: Vec2,
    left: bool,
    keys: Keys,
    now: Instant,
    enabled: bool,
}
#[derive(Default)]
struct MediaControls {
    playback: Playback,
    scrubbing: bool,
    creature: Option<CreatureFocus>,
}

struct CreatureFocus {
    actor: String,
    durations: [f32; 2],
    document: (u64, u64),
    human: Playback,
    last_good: Playback,
}

impl MediaControls {
    const CREATURE_CLIPS: [Clip; 2] = [Clip::Idle, Clip::Walk];

    fn sync_target(&mut self, doc: &Document) -> bool {
        let next = doc.preview.creature_timeline();
        let revision = doc.view_revision();
        if let Some((actor, durations)) = next {
            if let Some(focus) = self
                .creature
                .as_mut()
                .filter(|f| f.actor == actor && f.durations == durations)
            {
                if focus.document != revision {
                    // A rebuilt world starts in bind, not in the last
                    // validated pose of the earlier authored revision.
                    focus.last_good = Playback::default();
                    focus.document = revision;
                }
                return false;
            }
            let mut human = self.creature.take().map_or(self.playback, |f| f.human);
            human.suspend();
            self.playback = Playback::default();
            self.creature = Some(CreatureFocus {
                actor: actor.to_owned(),
                durations,
                document: revision,
                human,
                last_good: Playback::default(),
            });
        } else if let Some(focus) = self.creature.take() {
            self.playback = focus.human;
            self.playback.suspend();
        } else {
            return false;
        }
        self.scrubbing = false;
        true
    }

    fn seek_authored(&mut self, clip: Clip, tick: u16) {
        if self.creature.is_some() {
            return;
        }
        let wanted = Clip::ALL
            .iter()
            .position(|&x| x == clip)
            .expect("known human clip") as i32;
        self.playback
            .select_next(wanted - self.playback.clip_index() as i32, Clip::ALL.len());
        self.playback.seek(f32::from(tick) / 1000., clip.duration());
        self.scrubbing = false;
    }

    fn once(&self) -> bool {
        self.creature.is_some() && self.clip() == Clip::Walk
    }

    fn duration(&self) -> f32 {
        self.creature.as_ref().map_or_else(
            || self.clip().duration(),
            |focus| focus.durations[self.playback.clip_index()],
        )
    }

    fn advance(&mut self, now: Instant, enabled: bool) -> bool {
        let duration = self.duration();
        if self.once() {
            self.playback.advance_once(now, duration, enabled)
        } else {
            self.playback.advance(now, duration, enabled)
        }
    }

    fn pose(&mut self, editor: &mut Editor) -> Result<(), crate::scene::SceneError> {
        let result = editor.doc.preview.pose_timeline(
            &mut editor.doc.world,
            self.clip(),
            self.playback.seconds(),
        );
        if let Some(focus) = &mut self.creature {
            if result.is_ok() {
                focus.last_good = self.playback;
            } else {
                // Pose evaluation used private scratch. Keep the last good
                // mesh and return the visible playhead to that sample.
                self.playback = focus.last_good;
                self.playback.pause();
            }
        }
        result
    }

    fn apply(
        &mut self,
        editor: &mut Editor,
        layout: &ui::Layout,
        input: MediaInput,
        effects: &mut Effects,
    ) -> (bool, bool) {
        let changed_target = self.sync_target(&editor.doc);
        if !input.enabled {
            self.scrubbing = false;
            return (false, changed_target);
        }
        let mut action = input.press.and_then(|p| layout.preview_hit(pos(p)));
        let actions_enabled = !input.keys.ctrl() && !input.keys.alt();
        let character = editor.doc.preview.has_character();
        let terrain = editor.doc.preview.terrain_available;
        let mut reverse = false;
        if action.is_none() && actions_enabled {
            if character && input.keys.pressed(Key::T) {
                action = Some(PreviewAction::Play);
            }
            if character
                && (input.keys.pressed(Key::LeftBracket) || input.keys.pressed(Key::RightBracket))
            {
                action = Some(PreviewAction::Clip);
                reverse = input.keys.pressed(Key::LeftBracket);
            }
            if terrain && input.keys.pressed(Key::L) {
                action = Some(PreviewAction::Terrain);
            }
        }
        if !input.left {
            self.scrubbing = false;
        }
        if self.scrubbing {
            if let Some(pos) = layout.seek_at(input.cursor.x.max(0.) as usize) {
                action = Some(PreviewAction::Seek(pos));
            }
        }
        let Some(action) = action else {
            return (false, changed_target);
        };
        effects.chrome = true;
        let mut pose = changed_target;
        match action {
            PreviewAction::Play => {
                if self.once() && self.playback.seconds() == self.duration() {
                    editor.status("Walk complete / scrub back to replay", false);
                } else {
                    self.playback.toggle(input.now);
                    editor.status(
                        if self.playback.playing() {
                            "Animation playing"
                        } else {
                            "Animation paused"
                        },
                        false,
                    );
                }
            }
            PreviewAction::Clip => {
                let count = if self.creature.is_some() {
                    Self::CREATURE_CLIPS.len()
                } else {
                    Clip::ALL.len()
                };
                self.playback
                    .select_next(if reverse { -1 } else { 1 }, count);
                if self.creature.is_some() {
                    self.playback.pause();
                }
                pose = true;
                editor.status(format!("Animation: {}", self.clip().name()), false);
            }
            PreviewAction::Seek(at) => {
                self.scrubbing = input.left;
                pose |= self.playback.seek(at, self.duration());
                if input.press.is_some() {
                    editor.status("Animation timeline / paused", false);
                }
            }
            PreviewAction::Terrain => match editor.doc.toggle_streaming() {
                Ok(()) => {
                    effects.world = true;
                    editor.status(
                        if editor.doc.preview.is_live() {
                            "Live terrain enabled / WASD to travel / Shift for speed"
                        } else {
                            "Finite terrain restored"
                        },
                        false,
                    );
                }
                Err(e) => editor.status(e.to_string(), true),
            },
        }
        (true, pose)
    }
    fn clip(&self) -> Clip {
        if self.creature.is_some() {
            Self::CREATURE_CLIPS[self.playback.clip_index()]
        } else {
            Clip::ALL[self.playback.clip_index()]
        }
    }
    fn timeline(&self) -> Timeline {
        Timeline {
            name: self.clip().name(),
            playing: self.playback.playing(),
            seconds: self.playback.seconds(),
            duration: self.duration(),
        }
    }
}

fn capture(width: u32, height: u32, pixels: &[u32]) -> (String, bool) {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let file = format!("rozz-{stamp}.png");
    match write_png(Path::new(&file), width, height, pixels) {
        Ok(()) => (format!("Saved {file}"), false),
        Err(error) => (format!("PNG failed: {error}"), true),
    }
}

#[derive(Default)]
struct PumpedInput {
    left_press: Option<Vec2>,
    recorded_for_window: bool,
    other_button_press: bool,
    stock_reload_allowed: bool,
    reload_context_changed: bool,
    clean_clear_click: bool,
    #[cfg(all(feature = "gpu", any(windows, target_os = "linux")))]
    surface_repaint: bool,
}

#[cfg(target_os = "linux")]
impl PumpedInput {
    fn record_button_press(
        &mut self,
        button: x11_dl::xlib::XButtonEvent,
        window: x11_dl::xlib::Window,
    ) {
        if button.button == x11_dl::xlib::Button1 {
            self.left_press = Some(Vec2::new(button.x as f32, button.y as f32));
            // A positional hint is not authoritative input if it is an
            // XSendEvent or came from a different owner window.
            self.recorded_for_window = button.window == window && button.send_event == 0;
        } else {
            self.other_button_press = true;
        }
    }
}

#[cfg(target_os = "linux")]
struct ReloadQueue {
    window: x11_dl::xlib::Window,
    keycode: std::ffi::c_uint,
    pressed: bool,
    released: bool,
    blocked: bool,
    context_changed: bool,
}

#[cfg(target_os = "linux")]
impl ReloadQueue {
    unsafe extern "C" fn observe(
        _: *mut x11_dl::xlib::Display,
        event: *mut x11_dl::xlib::XEvent,
        data: *mut std::ffi::c_char,
    ) -> std::ffi::c_int {
        // SAFETY: Xlib supplies a live queue entry; Events::reload_queue_status
        // supplied this exclusive state for the synchronous callback.
        let (queued, event) = unsafe { (&mut *data.cast::<Self>(), &*event) };
        // Inspect, but never consume or move, events ahead of minifb.
        queued.inspect(event);
        0
    }

    fn inspect(&mut self, event: &x11_dl::xlib::XEvent) {
        use x11_dl::xlib;

        // SAFETY: the tagged XEvent union has the corresponding member.
        unsafe {
            match event.type_ {
                xlib::KeyPress | xlib::KeyRelease if event.key.window == self.window => {
                    let key = event.key;
                    if key.keycode != self.keycode
                        || key.send_event != 0
                        || key.state & !(xlib::LockMask | xlib::Mod2Mask) != 0
                    {
                        self.blocked = true;
                    } else if event.type_ == xlib::KeyPress {
                        self.blocked |= self.pressed || self.released;
                        self.pressed = true;
                    } else {
                        self.blocked |= self.released || !self.pressed;
                        self.released = true;
                    }
                }
                xlib::FocusIn
                | xlib::FocusOut
                | xlib::ConfigureNotify
                | xlib::UnmapNotify
                | xlib::DestroyNotify
                | xlib::ClientMessage
                    if event.any.window == self.window =>
                {
                    self.blocked = true;
                    self.context_changed = true;
                }
                xlib::ButtonPress | xlib::ButtonRelease if event.any.window == self.window => {
                    self.blocked = true;
                }
                _ => {}
            }
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
mod reload_queue_tests {
    use super::*;
    use x11_dl::xlib;

    fn key(type_: i32, window: xlib::Window, send_event: xlib::Bool, state: u32) -> xlib::XEvent {
        xlib::XEvent {
            key: xlib::XKeyEvent {
                type_,
                window,
                send_event,
                state,
                keycode: 74,
                // SAFETY: remaining fields are integers or the unused raw display pointer.
                ..unsafe { std::mem::zeroed() }
            },
        }
    }

    #[test]
    fn stock_top_reload_vetoes_known_conflicts_without_requiring_a_prequeued_edge() {
        let accepts = |events: &[xlib::XEvent]| {
            let mut queue = ReloadQueue {
                window: 12,
                keycode: 74,
                pressed: false,
                released: false,
                blocked: false,
                context_changed: false,
            };
            for event in events {
                queue.inspect(event);
            }
            !queue.blocked
        };
        let down = key(xlib::KeyPress, 12, 0, xlib::Mod2Mask);
        let up = key(xlib::KeyRelease, 12, 0, xlib::Mod2Mask);
        let focus_out = xlib::XEvent {
            focus_change: xlib::XFocusChangeEvent {
                type_: xlib::FocusOut,
                window: 12,
                serial: 0,
                send_event: 0,
                display: std::ptr::null_mut(),
                mode: 0,
                detail: 0,
            },
        };
        assert!(accepts(&[]), "the key may arrive during presentation");
        assert!(accepts(&[down]));
        assert!(accepts(&[down, up]));
        assert!(accepts(&[key(xlib::KeyPress, 13, 0, 0)]));
        assert!(!accepts(&[key(xlib::KeyPress, 12, 1, 0)]));
        assert!(!accepts(&[key(xlib::KeyPress, 12, 0, xlib::ControlMask)]));
        assert!(!accepts(&[down, down]));
        assert!(!accepts(&[up, down]));
        assert!(!accepts(&[down, focus_out]));
        assert!(!accepts(&[focus_out, down]));
    }

    #[test]
    fn stock_top_reload_is_a_fresh_unmixed_callback_edge() {
        let mut keyboard = Keyboard::default();
        keyboard.track_add_form(true);
        keyboard.set_key_state(Key::F8, true);
        assert!(keyboard.read().standalone_reload_key());
        keyboard.set_key_state(Key::F8, true);
        assert!(!keyboard.read().standalone_reload_key());
        // Legacy repeat may send a release/press pair during the post-scan pump.
        keyboard.set_key_state(Key::F8, false);
        keyboard.set_key_state(Key::F8, true);
        assert!(!keyboard.read().standalone_reload_key());
        keyboard.set_key_state(Key::F8, false);
        keyboard.set_key_state(Key::LeftCtrl, true);
        assert!(!keyboard.read().standalone_reload_key());
        keyboard.set_key_state(Key::F8, true);
        keyboard.set_key_state(Key::LeftCtrl, false);
        assert!(!keyboard.read().standalone_reload_key());
        keyboard.set_key_state(Key::F8, false);
        let _ = keyboard.read();
        keyboard.set_key_state(Key::F8, true);
        keyboard.add_char('x' as u32);
        assert!(!keyboard.read().standalone_reload_key());
    }
}

// minifb's update_with_buffer also handles events. Do not mix it with
// update(): on Win32 the window keeps a pointer to the last submitted frame.
struct Events {
    #[cfg(target_os = "linux")]
    xlib: x11_dl::xlib::Xlib,
    static_add_input: bool,
}

#[cfg(all(feature = "gpu", target_os = "linux"))]
struct SurfaceDamage {
    window: x11_dl::xlib::Window,
    repaint: bool,
}

#[cfg(all(feature = "gpu", target_os = "linux"))]
impl SurfaceDamage {
    unsafe extern "C" fn observe(
        _: *mut x11_dl::xlib::Display,
        event: *mut x11_dl::xlib::XEvent,
        data: *mut std::ffi::c_char,
    ) -> std::ffi::c_int {
        use x11_dl::xlib::{Expose, MapNotify};
        // SAFETY: Xlib supplies a live queue entry. The synchronous caller
        // supplies a private SurfaceDamage; neither pointer is retained.
        let (this, event) = unsafe { (&mut *data.cast::<Self>(), &*event) };
        // SAFETY: the tag and common window field follow the XEvent layout.
        this.repaint |= unsafe {
            (event.type_ == Expose || event.type_ == MapNotify) && event.any.window == this.window
        };
        0 // observe only; minifb owns and consumes all events
    }
}

impl Events {
    #[cfg(target_os = "linux")]
    fn display(window: &Window) -> Result<*mut x11_dl::xlib::Display, Box<dyn Error>> {
        use raw_window_handle::{HasDisplayHandle, RawDisplayHandle};
        if let RawDisplayHandle::Xlib(handle) =
            window.display_handle().map_err(|e| e.to_string())?.as_raw()
        {
            if let Some(display) = handle.display {
                return Ok(display.as_ptr().cast());
            }
        }
        Err("no X11 display for native window".into())
    }

    fn new(_window: &Window) -> Result<Self, Box<dyn Error>> {
        #[cfg(target_os = "linux")]
        {
            use std::mem::MaybeUninit;
            use x11_dl::xlib::{ButtonMotionMask, ExposureMask, XWindowAttributes, Xlib};
            let xlib = Xlib::open()?;
            let display = Self::display(_window)?;
            let id = _window.get_window_handle() as x11_dl::xlib::Window;
            let mut attrs = MaybeUninit::<XWindowAttributes>::uninit();
            // SAFETY: both handles belong to this live minifb Xlib window on
            // its owner thread. XGetWindowAttributes initializes attrs on success.
            unsafe {
                if (xlib.XGetWindowAttributes)(display, id, attrs.as_mut_ptr()) == 0 {
                    return Err("cannot query native window".into());
                }
                // Keep minifb's existing mask. Wake on drags and occlusion
                // changes too, but not ordinary pointer motion over the window.
                let mask = attrs.assume_init().your_event_mask | ButtonMotionMask | ExposureMask;
                (xlib.XSelectInput)(display, id, mask);
            }
            // First-bend authoring requires the actual Xlib display and
            // its queued Button1 origin, not the Linux target alone.
            Ok(Self {
                xlib,
                static_add_input: true,
            })
        }
        #[cfg(not(target_os = "linux"))]
        Ok(Self {
            static_add_input: false,
        })
    }

    #[cfg(target_os = "linux")]
    fn reload_queue_status(
        &self,
        display: *mut x11_dl::xlib::Display,
        window: x11_dl::xlib::Window,
    ) -> (bool, bool) {
        use std::{mem::MaybeUninit, ptr::from_mut};
        use x11_dl::keysym::XK_F8;

        // SAFETY: the display is the borrowed live window's handle on the
        // owner thread. The observer returns False for every event.
        unsafe {
            let keycode = (self.xlib.XKeysymToKeycode)(display, XK_F8.into());
            if keycode == 0 {
                return (false, false);
            }
            let mut queue = ReloadQueue {
                window,
                keycode: keycode.into(),
                pressed: false,
                released: false,
                blocked: false,
                context_changed: false,
            };
            let mut unused = MaybeUninit::uninit();
            (self.xlib.XCheckIfEvent)(
                display,
                unused.as_mut_ptr(),
                Some(ReloadQueue::observe),
                from_mut(&mut queue).cast(),
            );
            // This scan can veto known conflicting native events, but it
            // cannot prove that the queue will remain unchanged. minifb
            // polls X11 again while presenting, so a fresh isolated callback
            // edge can legitimately arrive after this snapshot. The user
            // already armed the exact local source at launch; the callback,
            // two presentation receipts and owner/revision still gate reads.
            (!queue.blocked, queue.context_changed)
        }
    }

    fn pump(
        &self,
        window: &mut Window,
        frame: &[u32],
        dims: (u32, u32),
        track_reload: bool,
        track_clear: bool,
    ) -> Result<PumpedInput, Box<dyn Error>> {
        self.pump_selected(window, Some((frame, dims)), track_reload, track_clear)
    }

    #[cfg(all(feature = "gpu", any(windows, target_os = "linux")))]
    fn surface_needs_repaint(&self, window: &Window) -> Result<bool, Box<dyn Error>> {
        #[cfg(target_os = "linux")]
        {
            let display = Self::display(window)?;
            let mut queue = SurfaceDamage {
                window: window.get_window_handle() as x11_dl::xlib::Window,
                repaint: false,
            };
            let mut unused = std::mem::MaybeUninit::uninit();
            // SAFETY: window and display are still alive on the owner thread.
            // XCheckIfEvent calls the observer synchronously and never consumes
            // a native event because the callback always returns false.
            unsafe {
                (self.xlib.XCheckIfEvent)(
                    display,
                    unused.as_mut_ptr(),
                    Some(SurfaceDamage::observe),
                    std::ptr::from_mut(&mut queue).cast(),
                );
            }
            Ok(queue.repaint)
        }
        #[cfg(windows)]
        {
            #[link(name = "user32")]
            unsafe extern "system" {
                fn GetUpdateRect(
                    window: *mut std::ffi::c_void,
                    rect: *mut std::ffi::c_void,
                    erase: i32,
                ) -> i32;
            }
            // SAFETY: read the live owner's client invalidation without
            // erasing or consuming the WM_PAINT which minifb handles next.
            Ok(unsafe { GetUpdateRect(window.get_window_handle(), std::ptr::null_mut(), 0) != 0 })
        }
    }

    fn pump_selected(
        &self,
        window: &mut Window,
        cpu: Option<(&[u32], (u32, u32))>,
        track_reload: bool,
        track_clear: bool,
    ) -> Result<PumpedInput, Box<dyn Error>> {
        #[cfg(target_os = "linux")]
        let queued = {
            use x11_dl::xlib::{ButtonPress, ButtonPressMask, XEvent};
            let display = Self::display(window)?;
            let mut event = std::mem::MaybeUninit::<XEvent>::uninit();
            let (reload_allowed, reload_context_changed) = if track_reload {
                self.reload_queue_status(
                    display,
                    window.get_window_handle() as x11_dl::xlib::Window,
                )
            } else {
                (false, false)
            };
            let mut queued = PumpedInput {
                stock_reload_allowed: reload_allowed,
                reload_context_changed,
                ..PumpedInput::default()
            };
            // SAFETY: borrowed live display; XCheckMaskEvent initializes the
            // result on success. Restore the same event for minifb to process.
            unsafe {
                if (self.xlib.XCheckMaskEvent)(display, ButtonPressMask, event.as_mut_ptr()) != 0 {
                    let mut event = event.assume_init();
                    if event.type_ == ButtonPress {
                        queued.record_button_press(
                            event.button,
                            window.get_window_handle() as x11_dl::xlib::Window,
                        );
                    }
                    (self.xlib.XPutBackEvent)(display, &mut event);
                    if track_clear && queued.recorded_for_window {
                        let mut click = NativeClearClick::new(event.button);
                        let mut unused = std::mem::MaybeUninit::uninit();
                        (self.xlib.XCheckIfEvent)(
                            display,
                            unused.as_mut_ptr(),
                            Some(NativeClearClick::observe),
                            std::ptr::from_mut(&mut click).cast(),
                        );
                        queued.clean_clear_click = click.accepted();
                    }
                }
            }
            queued
        };
        #[cfg(not(target_os = "linux"))]
        let queued = {
            let _ = (track_reload, track_clear);
            PumpedInput::default()
        };
        #[cfg(all(feature = "gpu", any(windows, target_os = "linux")))]
        let queued = {
            let mut queued = queued;
            if cpu.is_none() {
                queued.surface_repaint = self.surface_needs_repaint(window)?;
            }
            queued
        };
        if let Some((frame, dims)) = cpu {
            window.update_with_buffer(frame, dims.0 as usize, dims.1 as usize)?;
        } else {
            // GPU window event pumping never installs a minifb CPU draw pointer.
            window.update();
        }
        Ok(queued)
    }

    #[cfg(target_os = "linux")]
    fn wait_x11_until(
        &self,
        display: *mut x11_dl::xlib::Display,
        deadline: Option<Instant>,
        extra_fd: Option<i32>,
    ) -> Result<(), Box<dyn Error>> {
        use std::{ffi, io};

        #[repr(C)]
        struct PollFd {
            fd: ffi::c_int,
            events: ffi::c_short,
            revents: ffi::c_short,
        }
        unsafe extern "C" {
            fn poll(fds: *mut PollFd, count: ffi::c_ulong, timeout: ffi::c_int) -> ffi::c_int;
        }
        const READABLE: ffi::c_short = 0x001;
        const BROKEN: ffi::c_short = 0x008 | 0x010 | 0x020;
        // SAFETY: the display is borrowed from the live window on this thread.
        let fd = unsafe { (self.xlib.XConnectionNumber)(display) };
        if fd < 0 {
            return Err("invalid X11 connection for recovery deadline".into());
        }
        let mut connections = [
            PollFd {
                fd,
                events: READABLE,
                revents: 0,
            },
            PollFd {
                fd: extra_fd.unwrap_or(-1),
                events: READABLE,
                revents: 0,
            },
        ];
        loop {
            // SAFETY: same display as above. XPending does not remove any
            // event; minifb remains the owner of the actual input pump.
            if unsafe { (self.xlib.XPending)(display) } > 0 {
                return Ok(());
            }
            let timeout =
                deadline.map_or(-1, |d| wait_milliseconds(Instant::now(), d) as ffi::c_int);
            if timeout == 0 {
                return Ok(());
            }
            // SAFETY: two live C-layout descriptors, both on this stack.
            let ready = unsafe { poll(connections.as_mut_ptr(), 2, timeout) };
            if ready >= 0 {
                if ready > 0 && connections[0].revents & BROKEN != 0 {
                    return Err("X11 connection lost during recovery wait".into());
                }
                return Ok(());
            }
            let why = io::Error::last_os_error();
            if why.kind() != io::ErrorKind::Interrupted {
                return Err(why.into());
            }
        }
    }

    fn wait_editor(
        &self,
        window: &Window,
        deadline: Option<Instant>,
        receiver: Option<&native_drop::Receiver>,
    ) -> Result<(), Box<dyn Error>> {
        let at = deadline
            .into_iter()
            .chain(receiver.and_then(native_drop::Receiver::deadline))
            .min();
        #[cfg(target_os = "linux")]
        if let Some(r) = receiver {
            return self.wait_x11_until(Self::display(window)?, at, Some(r.fd()));
        }
        // Win32's normal message queue already wakes on WM_DROPFILES.
        self.wait(window, at)
    }
    fn wait(&self, _window: &Window, deadline: Option<Instant>) -> Result<(), Box<dyn Error>> {
        #[cfg(target_os = "linux")]
        {
            let display = Self::display(_window)?;
            if let Some(deadline) = deadline {
                return self.wait_x11_until(display, Some(deadline), None);
            }
            let mut event = std::mem::MaybeUninit::uninit();
            // SAFETY: display is borrowed from the live window on its UI
            // thread. XPeekEvent writes one XEvent and leaves it for minifb,
            // including WM_DELETE_WINDOW, key, mouse and resize notifications.
            unsafe { (self.xlib.XPeekEvent)(display, event.as_mut_ptr()) };
        }
        #[cfg(windows)]
        {
            #[link(name = "user32")]
            unsafe extern "system" {
                fn WaitMessage() -> i32;
                fn MsgWaitForMultipleObjectsEx(
                    count: u32,
                    handles: *const *mut std::ffi::c_void,
                    milliseconds: u32,
                    wake_mask: u32,
                    flags: u32,
                ) -> u32;
            }
            if let Some(deadline) = deadline {
                const ALL_INPUT: u32 = 0x1cff;
                const INPUT_AVAILABLE: u32 = 0x0004;
                let timeout = wait_milliseconds(Instant::now(), deadline);
                // SAFETY: zero extra handles; wait on this UI thread's
                // messages without consuming them or waiting past the deadline.
                let result = unsafe {
                    MsgWaitForMultipleObjectsEx(
                        0,
                        std::ptr::null(),
                        timeout,
                        ALL_INPUT,
                        INPUT_AVAILABLE,
                    )
                };
                if result == u32::MAX {
                    return Err(std::io::Error::last_os_error().into());
                }
                return Ok(());
            }
            // SAFETY: we are on the owner thread after draining its queue.
            if unsafe { WaitMessage() } == 0 {
                return Err(std::io::Error::last_os_error().into());
            }
        }
        // Other backends have no portable event wait in minifb.
        #[cfg(not(any(windows, target_os = "linux")))]
        {
            let delay = Duration::from_millis(40);
            std::thread::sleep(deadline.map_or(delay, |at| {
                delay.min(at.saturating_duration_since(Instant::now()))
            }));
        }
        Ok(())
    }
}

#[cfg(any(windows, target_os = "linux"))]
fn wait_milliseconds(now: Instant, deadline: Instant) -> u32 {
    deadline
        .saturating_duration_since(now)
        .as_nanos()
        .div_ceil(1_000_000)
        .min(i32::MAX as u128) as u32
}

#[derive(Default)]
struct Timing {
    last: Option<Instant>,
    frame_ms: f64,
    draw_ms: f64,
}

impl Timing {
    fn present(&mut self, now: Instant) {
        if let Some(previous) = self.last.replace(now) {
            let ms = (now - previous).as_secs_f64() * 1000.;
            self.frame_ms = if self.frame_ms == 0. {
                ms
            } else {
                self.frame_ms * 0.85 + ms * 0.15
            };
        } else {
            self.frame_ms = 0.;
        }
    }

    fn stats(&self, (w, h): (u32, u32), bytes: usize, moving: bool, rss: Option<u64>) -> String {
        let pace = if !moving {
            String::from("idle")
        } else if self.frame_ms > 0. {
            format!(
                "motion {:.1}/s / {:.1} ms",
                1000. / self.frame_ms,
                self.frame_ms
            )
        } else {
            String::from("sampling motion")
        };
        const MIB: f64 = 1_048_576.;
        let rss = rss.map_or_else(
            || String::from("n/a"),
            |b| format!("{:.1} MiB", b as f64 / MIB),
        );
        format!(
            "{pace} | draw {:.1} ms | RSS {rss} | engine {:.1} MiB | {w}x{h}",
            self.draw_ms,
            bytes as f64 / MIB
        )
    }
}

fn open(extent: (usize, usize), keyboard: &Keyboard) -> Result<(Window, Events), Box<dyn Error>> {
    let mut window = Window::new(
        "RozzModeling",
        extent.0.max(460),
        extent.1.max(470),
        WindowOptions {
            resize: true,
            ..WindowOptions::default()
        },
    )
    .map_err(|e| format!("{e:?}; for a headless image use render --out scene.png"))?;
    let events = Events::new(&window)?;
    window.set_input_callback(Box::new(keyboard.clone()));
    window.set_target_fps(60);
    Ok((window, events))
}

fn stock_pump_rate(window: &mut Window, stock_rate: &mut bool, playing: bool) {
    if std::mem::replace(stock_rate, playing) != playing {
        window.set_target_fps(if playing { 30 } else { 60 });
    }
}

fn pos(v: Vec2) -> (usize, usize) {
    if !v.is_finite() || v.x < 0. || v.y < 0. {
        return (usize::MAX, usize::MAX);
    }
    (v.x as usize, v.y as usize)
}

#[allow(dead_code)] // Keep the original embeddable entry point.
pub fn run(scene: Scene, smoke_frames: Option<u32>) -> Result<(), Box<dyn Error>> {
    run_project(scene, smoke_frames, None)
}

#[allow(dead_code)] // Keep the embeddable path-aware entry point.
pub fn run_project(
    scene: Scene,
    smoke_frames: Option<u32>,
    project: Option<PathBuf>,
) -> Result<(), Box<dyn Error>> {
    run_input(
        WindowInput::Legacy { scene, project },
        smoke_frames,
        None,
        None,
        false,
        None,
        None,
    )
}

pub(crate) enum WindowInput {
    AssetPage {
        scene: Scene,
        pager: crate::asset_project::Pager,
        index: usize,
    },
    Loaded(crate::LoadedNativeProject),
    AssetMerge(model::StartupAssetMerge),
    Legacy {
        scene: Scene,
        project: Option<PathBuf>,
    },
}

impl WindowInput {
    pub(crate) fn merged_asset(
        scene: Scene,
        first_object: usize,
        first_image: usize,
    ) -> crate::Result<Self> {
        model::StartupAssetMerge::checked(scene, first_object, first_image).map(Self::AssetMerge)
    }
}

pub(crate) fn run_input(
    input: WindowInput,
    smoke_frames: Option<u32>,
    stock_top_reload_png: Option<&str>,
    base_color_reload_config: Option<crate::stock_top_texture_command::BaseColorReloadConfig>,
    base_color_attach: bool,
    mut recovery: Option<ProjectRecovery>,
    editor_bridge: Option<crate::mcp::EditorBridgeConfig>,
) -> Result<(), Box<dyn Error>> {
    if smoke_frames == Some(0) {
        return Err("smoke frame count must be positive".into());
    }
    let base_color_enabled = base_color_reload_config.is_some();
    if base_color_attach && !base_color_enabled {
        return Err("first base-color attachment requires one checked F8 source".into());
    }
    if base_color_enabled
        && (stock_top_reload_png.is_some()
            || smoke_frames.is_some()
            || !matches!(&input, WindowInput::Loaded(_)))
    {
        return Err(
            "base-color PNG reload needs one exact native scene and one F8 reload mode".into(),
        );
    }
    if recovery.is_some() && (!matches!(&input, WindowInput::Loaded(_)) || smoke_frames.is_some()) {
        return Err("project recovery needs a direct native scene outside smoke mode".into());
    }
    let (input, mut paging) = match input {
        WindowInput::AssetPage {
            scene,
            pager,
            index,
        } => (
            WindowInput::Legacy {
                scene,
                project: None,
            },
            Some(asset_pages::Navigation::new(pager, index)),
        ),
        other => (other, None),
    };
    let mut editor = Editor::new(Document::from_window_input(input)?);
    if let Some(nav) = &paging {
        editor.status(nav.label(), false);
    }
    let mut view = View::new(editor.doc.scene.camera);
    let mut renderer = Renderer::new();
    // Keep the front buffer alive until after the window is dropped.
    let mut frame = Vec::new();
    let keyboard = Keyboard::default();
    let (mut window, mut events) = open((1280, 760), &keyboard)?;
    if smoke_frames.is_none()
        && stock_top_reload_png.is_none()
        && !base_color_enabled
        && std::env::var_os("ROZZ_NO_SPLASH").is_none()
    {
        crate::splash::play(&mut window, &mut frame);
    }
    let mut drop_receiver: Option<native_drop::Receiver> = None;
    let mut drop_requested = false;
    // Do not open any editor transport if there is no native window.
    let mut live_bridge = editor_bridge
        .map(|config| editor::EditorLive::new(config, &editor))
        .transpose()?;
    // Declare after Window so every return drops the borrowed surface first.
    #[cfg(all(feature = "gpu", any(windows, target_os = "linux")))]
    let mut surface = None::<crate::gpu::surface::editor::EditorSurface>;
    #[cfg(all(feature = "gpu", any(windows, target_os = "linux")))]
    let mut cpu_window =
        smoke_frames.is_some() || stock_top_reload_png.is_some() || base_color_enabled;
    editor.state.static_add_input = events.static_add_input;
    if stock_top_reload_png.is_some() {
        if !events.static_add_input {
            return Err("stock top PNG reload requires the checked X11 input path".into());
        }
        editor.status("F8 reloads the PNG on the selected stock top.", false);
    }
    if base_color_enabled {
        if !events.static_add_input || editor.doc.scene.stock_athletic_top.is_some() {
            return Err(
                "base-color PNG reload needs a checked X11 window without a stock top".into(),
            );
        }
        editor.status(
            if base_color_attach {
                "F8 attaches the PNG to the selected unpainted static UV0 mesh."
            } else {
                "F8 reloads the PNG on the selected static OPAQUE mesh."
            },
            false,
        );
    }
    let mut controls = Controls::default();
    let mut media = MediaControls::default();
    let mut terrain_text = None;
    let mut timing = Timing::default();
    let mut monitor = SceneMonitor::default();
    let mut last_stats = Instant::now();
    let mut stats = String::new();
    let mut previous = None;
    let mut dimensions = (0, 0);
    let mut compose_dims = (0, 0);
    let mut viewport_trim = ViewportTrim::default();
    let mut preview_pixels = 1280 * 720;
    let mut remaining = smoke_frames;
    let mut queued = PumpedInput::default();
    let mut anchor_picker = AnchorPicker::default();
    let mut bend_clear = ClearBend::default();
    let mut stock_top_clicks = StockTopClicks::default();
    let mut stock_top_reload = stock_top_reload_png.map(StockTopReload::new);
    let mut base_color_reload = base_color_reload_config.map(|config| {
        if base_color_attach {
            BaseColorReload::configured(config, true)
        } else {
            BaseColorReload::new(config)
        }
    });
    let mut clear_base_color = ClearBaseColor::default();
    let mut clear_color_chrome = None::<ClearBaseColorFrame>;
    let mut base_color_raster = None::<BaseColorRaster>;
    let mut base_color_chrome = None::<BaseColorFrame>;
    let mut stock_top_chrome = None::<StockTopChrome>;
    let mut stock_rate = false;
    let mut repair_stock_raster = false;
    let mut raster_stamp = None;
    let mut raster_stock_top = None;
    let mut presented_viewport = None::<PresentedViewport>;
    let mut stable_pick_pointer = false;
    let mut raster_number = 0_u64;
    let mut prev_left = false;
    let mut prev_add_other_button = false;
    let mut force_ui = true;
    #[cfg(all(feature = "gpu", any(windows, target_os = "linux")))]
    let mut detail_panel = detail::Panel::default();

    loop {
        let mut effects = Effects::default();
        if !window.is_open() {
            if remaining.is_some() {
                return Err("window closed before the smoke test finished".into());
            }
            anchor_picker.clear(&mut editor);
            bend_clear.cancel(&mut editor, &mut effects);
            clear_base_color.submitted(None);
            clear_color_chrome = None;
            if let Some(reload) = &mut stock_top_reload {
                reload.cancel(&mut editor, &mut effects);
            }
            if let Some(reload) = &mut base_color_reload {
                reload.cancel(&mut editor, &mut effects);
                reload.submitted(None);
            }
            pause_stock(&mut editor, &mut effects);
            stock_top_clicks.submitted(None);
            stock_top_chrome = None;
            presented_viewport = None;
            stable_pick_pointer = false;
            editor.request_close(&mut effects);
            if effects.exit {
                return Ok(());
            }
            // minifb marks native close as final. Reopen with the same input
            // state and position while the unsaved project is still in memory.
            let position = window.get_position();
            let extent = window.get_size();
            keyboard.clear();
            #[cfg(all(feature = "gpu", any(windows, target_os = "linux")))]
            {
                drop(surface.take());
            }
            drop(drop_receiver.take());
            drop_requested = false;
            (window, events) = open(extent, &keyboard)?;
            stock_rate = false;
            monitor = SceneMonitor::default();
            editor.state.static_add_input = events.static_add_input;
            window.set_position(position.0, position.1);
            force_ui = true;
            controls = Controls::default();
            viewport_trim = ViewportTrim::default();
        }
        let extent = window.get_size();
        let minimized = extent.0 == 0 || extent.1 == 0;
        if minimized {
            force_ui |= editor
                .state
                .studio
                .as_mut()
                .is_some_and(studio::Studio::cancel_gesture);
            viewport_trim = ViewportTrim::default();
            #[cfg(all(feature = "gpu", any(windows, target_os = "linux")))]
            {
                // Native restore can leave the same canvas extent but lose its contents.
                force_ui |= surface.is_some();
            }
        }
        if minimized && remaining.is_none() && compose_dims != (0, 0) {
            monitor.activity(Instant::now(), false);
            if let Some(reload) = &mut stock_top_reload {
                force_ui |= reload.cancel(&mut editor, &mut effects);
            }
            if let Some(reload) = &mut base_color_reload {
                force_ui |= reload.cancel(&mut editor, &mut effects);
                reload.submitted(None);
            }
            if pause_stock(&mut editor, &mut effects) {
                force_ui = true;
                editor.status("Stock pose paused.", false);
            }
            stock_pump_rate(&mut window, &mut stock_rate, false);
            if editor.state.clear_bend.is_some() {
                bend_clear.cancel(&mut editor, &mut effects);
                force_ui = true;
            }
            if anchor_picker.active() {
                let adding = anchor_picker.adding();
                force_ui |= adding;
                anchor_picker.clear(&mut editor);
                editor.status(
                    if adding {
                        "Viewport minimized. Open Add local bend again."
                    } else {
                        "Viewport minimized. Open Pick bend anchor again."
                    },
                    false,
                );
            }
            presented_viewport = None;
            stable_pick_pointer = false;
            stock_top_clicks.submitted(None);
            stock_top_chrome = None;
            let recovery_deadline = recovery.as_mut().and_then(|copy| {
                // There is no active camera or pose pump while minimized.
                // Do not process a pending terrain window just to take a copy.
                let idle = !editor.doc.preview.pending();
                force_ui |= copy.advance(&editor.doc, Instant::now(), !editor.state.close, idle);
                if idle {
                    copy.deadline()
                } else {
                    None
                }
            });
            // A minimized window must still reap a bounded provider process;
            // it never schedules a second request or changes the document.
            editor.state.provider.poll();
            let deadline = recovery_deadline
                .into_iter()
                .chain(
                    editor
                        .state
                        .provider
                        .sending()
                        .then(|| Instant::now() + Duration::from_millis(100)),
                )
                .min();
            events.wait(&window, deadline)?;
            clear_base_color.submitted(None);
            clear_color_chrome = None;
            #[cfg(all(feature = "gpu", any(windows, target_os = "linux")))]
            let native_surface = surface.is_some();
            #[cfg(not(all(feature = "gpu", any(windows, target_os = "linux"))))]
            let native_surface = false;
            queued = if native_surface {
                events.pump_selected(&mut window, None, false, false)?
            } else {
                events.pump(&mut window, &frame, compose_dims, false, false)?
            };
            previous = None;
            media.playback.suspend();
            continue;
        }
        #[cfg(all(feature = "gpu", any(windows, target_os = "linux")))]
        {
            force_ui |= queued.surface_repaint;
        }
        let active = window.is_active() && !minimized;
        let clear_color_enabled = remaining.is_none() && events.static_add_input;
        if !active || queued.reload_context_changed {
            clear_base_color.submitted(None);
            if let Some(reload) = &mut base_color_reload {
                reload.cancel(&mut editor, &mut effects);
                reload.submitted(None);
            }
        }
        if !active {
            keyboard.clear();
            controls.drag = None;
            stock_top_clicks.submitted(None);
            if let Some(reload) = &mut stock_top_reload {
                reload.cancel(&mut editor, &mut effects);
            }
            if pause_stock(&mut editor, &mut effects) {
                editor.status("Stock pose paused.", false);
            }
        }
        let keys = keyboard.read();
        let chars = keyboard.0.chars.take();
        let (studio_events, studio_overflow) = keyboard.0.studio.borrow_mut().take();
        if let Some(nav) = &mut paging {
            let direction = asset_pages::Navigation::step(keys);
            let eligible = active
                && live_bridge.is_none()
                && editor.state.studio.is_none()
                && editor.state.monitor_allowed()
                && !anchor_picker.active()
                && controls.drag.is_none()
                && !media.playback.playing()
                && !editor.doc.preview.stock_playing()
                && (keys.edges == 0 || direction.is_some())
                && chars.count == 0
                && queued.left_press.is_none()
                && !queued.other_button_press
                && ![MouseButton::Left, MouseButton::Right, MouseButton::Middle]
                    .into_iter()
                    .any(|b| window.get_mouse_down(b));
            let vp = editor.layout(size(extent, MAX_PIXELS)).viewport;
            let (switched, chrome) = nav.tick(
                &mut editor,
                eligible,
                direction,
                view.camera,
                vp.w as f32 / vp.h.max(1) as f32,
            );
            effects.chrome |= chrome;
            if switched {
                let manual = nav.tile_m().is_none();
                if manual {
                    view = View::new(editor.doc.scene.camera);
                    controls = Controls::default();
                }
                media = MediaControls::default();
                renderer = Renderer::new();
                anchor_picker = AnchorPicker::default();
                bend_clear = ClearBend::default();
                clear_base_color = ClearBaseColor::default();
                stock_top_clicks = StockTopClicks::default();
                clear_color_chrome = None;
                base_color_raster = None;
                base_color_chrome = None;
                stock_top_chrome = None;
                raster_stamp = None;
                raster_stock_top = None;
                presented_viewport = None;
                stable_pick_pointer = false;
                terrain_text = None;
                dimensions = (0, 0);
                prev_left = false;
                prev_add_other_button = false;
                effects.reset = manual;
                effects.world = true;
                force_ui = true;
            }
        }
        let dims = size(extent, MAX_PIXELS);
        let mut layout = editor.layout(dims);
        if dims != compose_dims {
            editor.ensure_selected(&layout);
        }
        let actual_x = dims.0 as f32 / extent.0.max(1) as f32;
        let actual_y = dims.1 as f32 / extent.1.max(1) as f32;
        let scale = Vec2::new(actual_x, actual_y);
        let cursor = window
            .get_mouse_pos(MouseMode::Pass)
            .map_or(Vec2::splat(-1.), Vec2::from)
            * scale;
        let left = active && window.get_mouse_down(MouseButton::Left);
        let previous_left = std::mem::replace(&mut prev_left, left);
        let queued_left = queued.left_press;
        let recorded_left = queued.recorded_for_window && !previous_left;
        let new_left = queued_left
            .map(|p| p * scale)
            .or_else(|| (left && !previous_left).then_some(cursor));
        let hud_covers =
            |point: Vec2| monitor.open && layout.monitor_panel().is_some_and(|r| r.has(pos(point)));
        let pointer_over_monitor = hud_covers(cursor);
        // A passive HUD must not activate a control or start a viewport drag behind it.
        let new_left = if active {
            new_left.filter(|p| !hud_covers(*p))
        } else {
            None
        };
        let add_form = editor.state.add_draft.is_some();
        let other_button = add_form
            && (window.get_mouse_down(MouseButton::Right)
                || window.get_mouse_down(MouseButton::Middle));
        let previous_other = std::mem::replace(&mut prev_add_other_button, other_button);
        let hit =
            new_left.and_then(|p| layout.hit(pos(p), &editor.state, &editor.doc.scene.objects));
        let scroll = window.get_scroll_wheel();
        let wheel = scroll.map_or(0., |(_, y)| y)
            / if cfg!(windows) {
                12.
            } else if cfg!(target_os = "linux") {
                2.
            } else {
                1.
            };
        let now = Instant::now();
        let dt = previous
            .replace(now)
            .map_or(1. / 60., |t| (now - t).as_secs_f32().min(0.05));

        // Work against the last successfully submitted raster, before any event
        // can alter camera, pose or terrain. Decline OS-scaled/resize frames;
        // viewport_pixel handles the compositor's own adaptive raster scale.
        let presented = presented_viewport.filter(|p| {
            Some(p.frame) == raster_stamp
                && p.frame.camera == view.camera
                && p.frame.revision == editor.doc.view_revision()
                && p.frame.viewport == layout.viewport
                && p.frame.canvas == dims
                && p.frame.raster == dimensions
                && (dims.0 as usize, dims.1 as usize) == extent
        });
        let was_picking = anchor_picker.active();
        let authoring_locked_by_play =
            media.playback.playing() || editor.doc.preview.stock_playing();
        let studio_toggle = keys.pressed(Key::F2) && !keys.ctrl() && !keys.alt() && !keys.shift();
        let studio_consumed = studio::dispatch(
            &mut editor,
            &layout,
            &view.camera,
            studio::Sample {
                toggle: active
                    && !was_picking
                    && !authoring_locked_by_play
                    && (studio_toggle || hit == Some(Action::Studio)),
                escape: keys.pressed(Key::Escape),
                cancel_drag: !active
                    || dims != compose_dims
                    || window.get_mouse_down(MouseButton::Right)
                    || window.get_mouse_down(MouseButton::Middle)
                    || queued.other_button_press,
                press: new_left.map(pos),
                cursor: (cursor.x >= 0.
                    && cursor.y >= 0.
                    && cursor.x < dims.0 as f32
                    && cursor.y < dims.1 as f32)
                    .then(|| pos(cursor)),
                left,
            },
            &studio_events,
            studio_overflow,
            &mut effects,
        );
        let accepts_drop = !minimized
            && remaining.is_none()
            && !base_color_enabled
            && stock_top_reload_png.is_none()
            && paging.is_none()
            && !authoring_locked_by_play
            && native_drop::wanted(&editor);
        if accepts_drop != drop_requested {
            drop_requested = accepts_drop;
            if accepts_drop {
                match native_drop::Receiver::new(&window) {
                    Ok(r) => drop_receiver = Some(r),
                    Err(msg) => {
                        editor.status(msg, true);
                        effects.chrome = true;
                    }
                }
            } else {
                drop_receiver = None;
            }
        }
        if let Some(receiver) = drop_receiver.as_mut() {
            if let Some(path) = receiver.take() {
                let accepted = native_drop::deliver(&mut editor, path, &mut effects);
                receiver.complete(accepted);
            }
        }
        if let Some(ok) = editor.state.provider.poll() {
            if editor
                .state
                .studio
                .as_ref()
                .is_some_and(|s| s.tab == studio::Tab::Provider)
            {
                editor.status(
                    if ok {
                        "Text reply ready (read-only)."
                    } else {
                        "No provider reply; scene unchanged."
                    },
                    !ok,
                );
                effects.chrome = true;
            }
        }
        let clear_consumed = studio_consumed
            || bend_clear.handle(
                &mut editor,
                &layout,
                ClearInput {
                    keys,
                    hit,
                    active,
                    anchor_active: was_picking,
                    canvas: dims,
                    native: extent,
                },
                &mut effects,
            );
        let pick_consumed = if !clear_consumed
            && active
            && !editor.state.close
            && !editor.state.help
            && editor.state.quality.is_none()
        {
            if add_form {
                // Only input reported by the existing backend can appear
                // here. A held sample never supplies confirmed click origin.
                let other_pointer = other_button
                    || previous_other
                    || queued.other_button_press
                    || scroll.is_some_and(|(x, y)| x != 0. || y != 0.);
                anchor_picker.handle_add_draft(
                    &mut editor,
                    &layout,
                    AddInput {
                        hit,
                        recorded_down: recorded_left && !other_pointer,
                        pointer_intent: other_pointer
                            || previous_left
                            || left
                            || new_left.is_some(),
                        keys,
                        chars: &chars.bytes[..chars.count],
                        playing: authoring_locked_by_play,
                        presented,
                        native: extent,
                    },
                    &mut effects,
                )
            } else {
                anchor_picker.handle(
                    &mut editor,
                    &renderer,
                    PickInput {
                        hit,
                        click: new_left.map(pos),
                        recorded_down: recorded_left,
                        escape: keys.pressed(Key::Escape),
                        enter: keys.pressed(Key::Enter) || keys.pressed(Key::NumPadEnter),
                        playing: authoring_locked_by_play,
                        dragging: controls.drag.is_some(),
                        presented,
                        stable_pointer: stable_pick_pointer,
                    },
                    &mut effects,
                )
            }
        } else {
            if anchor_picker.active() {
                anchor_picker.clear(&mut editor);
                effects.chrome = true;
            }
            false
        };
        let paint_clear_consumed = if clear_consumed || pick_consumed {
            false
        } else {
            let clean = active
                && clear_color_enabled
                && !was_picking
                && !anchor_picker.active()
                && !authoring_locked_by_play
                && !controls.spin
                && controls.drag.is_none()
                && recorded_left
                && queued.clean_clear_click
                && !queued.reload_context_changed
                && keys.add_mouse_keyboard_clean()
                && chars.count == 0
                && !queued.other_button_press
                && !window.get_mouse_down(MouseButton::Right)
                && !window.get_mouse_down(MouseButton::Middle)
                && !scroll.is_some_and(|(x, y)| x != 0. || y != 0.);
            let current = presented.filter(|_| clean).and_then(|shown| {
                ClearBaseColorFrame::new(&editor, &layout, extent, shown.frame, base_color_raster)
            });
            clear_base_color.click(
                &mut editor,
                hit,
                current,
                queued_left.filter(|_| clean).map(pos),
                &mut effects,
            )
        };
        let locks_preview =
            clear_consumed || paint_clear_consumed || was_picking || anchor_picker.active();
        let media_enabled = active && !locks_preview && editor.state.preview_enabled();
        let (media_consumed, mut pose_needed) = media.apply(
            &mut editor,
            &layout,
            MediaInput {
                press: new_left,
                cursor,
                left,
                keys,
                now,
                enabled: media_enabled,
            },
            &mut effects,
        );
        #[cfg(all(feature = "gpu", any(windows, target_os = "linux")))]
        {
            if detail_panel.poll(&mut editor) {
                effects.chrome = true;
            }
            if media_enabled
                && !media_consumed
                && !authoring_locked_by_play
                && !left
                && !previous_left
                && new_left.is_none()
                && controls.drag.is_none()
                && editor.state.monitor_allowed()
                && detail_panel.open(keys, &mut editor, view.camera)
            {
                effects.chrome = true;
            }
        }
        let mut keep_stock_shown = false;
        if clear_consumed || pick_consumed || paint_clear_consumed {
            // A presentation-scoped tool already handled the event.
        } else if editor.state.close {
            if let Some(a) = hit {
                editor.action(a, keys.shift(), &layout, &mut effects);
            } else if keys.pressed(Key::Escape) {
                editor.action(Action::Cancel, false, &layout, &mut effects);
            }
        } else if editor.state.quality.is_some() {
            if hit == Some(Action::Cancel)
                || keys.pressed(Key::Escape)
                || keys.pressed(Key::Enter)
                || key_action(keys) == Some(Action::Quality)
            {
                editor.action(Action::Cancel, false, &layout, &mut effects);
            }
        } else if editor.state.help {
            if let Some(a) = hit {
                editor.action(a, keys.shift(), &layout, &mut effects);
            } else if keys.pressed(Key::Escape) || keys.pressed(Key::H) || keys.pressed(Key::F1) {
                editor.action(Action::Cancel, false, &layout, &mut effects);
            } else if let Some(Action::SaveCopy) = key_action(keys) {
                editor.action(Action::SaveCopy, false, &layout, &mut effects);
            }
        } else if keys.monitor_key()
            && active
            && !locks_preview
            && !media_consumed
            && new_left.is_none()
            && !left
            && !previous_left
            && controls.drag.is_none()
            && !window.get_mouse_down(MouseButton::Right)
            && !window.get_mouse_down(MouseButton::Middle)
            && !queued.other_button_press
            && scroll.is_none_or(|(x, y)| x == 0. && y == 0.)
            && chars.count == 0
            && editor.state.monitor_allowed()
            && layout.monitor_panel().is_some()
        {
            monitor.toggle();
            effects.chrome = true;
        } else if keys.pressed(Key::Escape) {
            if monitor.open {
                monitor.dismiss();
                effects.chrome = true;
            } else if editor.state.number.is_some() {
                editor.action(Action::Cancel, false, &layout, &mut effects);
            } else if editor.state.material_proposal.is_some() {
                editor.action(Action::RejectMaterial, false, &layout, &mut effects);
            } else {
                editor.request_close(&mut effects);
            }
        } else if let Some(reload) = stock_top_reload.as_mut().filter(|_| {
            active
                && !media_consumed
                && !locks_preview
                && editor.state.preview_enabled()
                && queued.stock_reload_allowed
                && keys.standalone_reload_key()
                && chars.count == 0
                && !previous_left
                && !left
                && new_left.is_none()
                && controls.drag.is_none()
                && !queued.other_button_press
                && !window.get_mouse_down(MouseButton::Right)
                && !window.get_mouse_down(MouseButton::Middle)
                && !scroll.is_some_and(|(x, y)| x != 0. || y != 0.)
        }) {
            if let Some((owner, displayed)) = stock_top_clicks.reload_owner(
                &editor,
                &layout,
                ReloadInput {
                    native: extent,
                    displayed: presented.and(raster_stock_top),
                    fresh_f8: true,
                },
            ) {
                reload.request(&mut editor, owner, displayed, &mut effects);
            }
        } else if let Some(reload) = base_color_reload.as_mut().filter(|_| {
            active
                && !media_consumed
                && !locks_preview
                && editor.state.preview_enabled()
                && queued.stock_reload_allowed
                && keys.standalone_reload_key()
                && chars.count == 0
                && !previous_left
                && !left
                && new_left.is_none()
                && controls.drag.is_none()
                && !queued.other_button_press
                && !window.get_mouse_down(MouseButton::Right)
                && !window.get_mouse_down(MouseButton::Middle)
                && !scroll.is_some_and(|(x, y)| x != 0. || y != 0.)
        }) {
            let current = BaseColorFrame::new(
                &editor,
                &layout,
                extent,
                dims,
                presented.and(base_color_raster),
            );
            reload.request(&mut editor, current, keys, true, &mut effects);
        } else if !media_consumed {
            let from = editor.state.number.as_ref().map(|n| n.field);
            if let Some(n) = editor.state.number.as_mut() {
                if keys.pressed(Key::Backspace) {
                    n.backspace();
                    effects.chrome = true;
                }
                if !keys.ctrl() && !keys.alt() {
                    for ch in &chars.bytes[..chars.count] {
                        effects.chrome |= n.insert(*ch);
                    }
                }
                if keys.pressed(Key::Enter) || keys.pressed(Key::NumPadEnter) {
                    editor.commit(&mut effects);
                }
            }
            if let Some(a) = hit.or_else(|| {
                key_action(keys)
                    .filter(|a| {
                        editor.state.number.is_none()
                            || matches!(
                                a,
                                Action::Save | Action::SaveCopy | Action::Undo | Action::Redo
                            )
                    })
                    .or_else(|| {
                        proposal_enter_action(
                            keys,
                            from.is_some(),
                            editor.state.material_proposal.is_some(),
                        )
                    })
            }) {
                keep_stock_shown = keeps_stock_frame(a);
                if matches!(
                    a,
                    Action::StockTopColor(_) | Action::StockTopPose(_) | Action::StockTransport(_)
                ) {
                    let input = StockTopInput {
                        down: queued_left.filter(|_| queued.recorded_for_window).map(pos),
                        previous_left,
                        mixed: !keys.add_mouse_keyboard_clean()
                            || chars.count != 0
                            || queued.other_button_press
                            || window.get_mouse_down(MouseButton::Right)
                            || window.get_mouse_down(MouseButton::Middle)
                            || scroll.is_some_and(|(x, y)| x != 0. || y != 0.),
                        native: extent,
                    };
                    if matches!(a, Action::StockTransport(_)) {
                        stock_top_clicks.apply_transport(
                            &mut editor,
                            &layout,
                            input,
                            now,
                            &mut effects,
                        );
                    } else {
                        stock_top_clicks.apply(&mut editor, &layout, input, &mut effects);
                    }
                } else {
                    editor.action(a, keys.shift(), &layout, &mut effects);
                }
            } else if keys.pressed(Key::Tab) {
                if let Some(field) = layout.tab_field(
                    editor.doc.scene.objects.get(editor.state.selected),
                    from,
                    keys.shift(),
                ) {
                    editor.action(Action::Number(field), false, &layout, &mut effects);
                }
            } else if !editor.doc.scene.objects.is_empty()
                && keys.alt()
                && (keys.pressed(Key::Up) || keys.pressed(Key::Down))
            {
                let n = editor.state.selected;
                let i = if keys.pressed(Key::Up) {
                    n.saturating_sub(1)
                } else {
                    (n + 1).min(editor.doc.scene.objects.len() - 1)
                };
                editor.action(Action::Select(i), false, &layout, &mut effects);
            } else if wheel != 0. && layout.in_list(pos(cursor)) {
                effects.chrome |= editor.scroll(if wheel > 0. { -1 } else { 1 }, layout.rows);
            } else if new_left.is_some_and(|p| layout.viewport_body_at(pos(p), &editor.state)) {
                editor.commit_on_blur(&mut effects);
            }
        }
        if monitor.open
            && (!editor.state.monitor_allowed()
                || anchor_picker.active()
                || !active
                || layout.monitor_panel().is_none())
        {
            monitor.dismiss();
            effects.chrome = true;
        }
        if effects.exit {
            if remaining.is_some() {
                return Err("window closed before the smoke test finished".into());
            }
            return Ok(());
        }
        let mut reload_can_present = false;
        if let Some(reload) = &mut stock_top_reload {
            if editor.state.close {
                reload.cancel(&mut editor, &mut effects);
            } else {
                reload_can_present = active
                    && !locks_preview
                    && editor.state.preview_enabled()
                    && layout.stock_top_chrome(&editor.state, extent).is_some();
                // Native actions get this turn first. In particular Save
                // cannot include a ready PNG which hasn't been displayed,
                // and a pose change must present its new raster first.
                let displayed = if reload_can_present
                    && !media_consumed
                    && !keep_stock_shown
                    && !effects.chrome
                    && !effects.world
                {
                    stock_top_clicks.reload_view(
                        &editor,
                        &layout,
                        extent,
                        presented.and(raster_stock_top),
                    )
                } else {
                    None
                };
                keep_stock_shown |= reload.advance(&mut editor, displayed, &mut effects);
            }
        }
        if effects.world || effects.stock_transport || effects.pose_target {
            layout = editor.layout(dims);
            editor.ensure_selected(&layout);
        }
        let in_view = !pointer_over_monitor
            && layout.viewport_body_at(pos(cursor), &editor.state)
            && layout.preview_hit(pos(cursor)).is_none();
        let camera_enabled = active && !locks_preview && editor.state.preview_enabled();
        let mut camera_moving = if remaining.is_some() {
            view.orbit(Vec2::new(0.01, 0.));
            true
        } else if effects.reset {
            view = View::new(editor.doc.scene.camera);
            controls = Controls::default();
            false
        } else if camera_enabled {
            controls.step(
                Pointer {
                    cursor,
                    in_view,
                    left,
                    right: window.get_mouse_down(MouseButton::Right)
                        || window.get_mouse_down(MouseButton::Middle),
                    wheel: if in_view { wheel } else { 0. },
                    height: layout.viewport.h.max(1) as f32,
                },
                keys,
                dt,
                &mut view,
            )
        } else {
            controls.drag = None;
            controls.down = left;
            false
        };

        if camera_enabled && !keys.ctrl() && !keys.alt() {
            if let Some(size) = editor
                .doc
                .preview
                .chunk_size()
                .or_else(|| paging.as_ref().and_then(asset_pages::Navigation::tile_m))
            {
                let axis = |positive, negative| {
                    (i8::from(keys.active(positive)) - i8::from(keys.active(negative))) as f32
                };
                let d = Vec2::new(axis(Key::D, Key::A), axis(Key::W, Key::S));
                camera_moving |= view.travel(d, size * dt * if keys.shift() { 4.0 } else { 1.2 });
            }
        }

        pose_needed |= media.sync_target(&editor.doc);
        let has_character = editor.doc.preview.has_character();
        let clock_enabled = has_character
            && camera_enabled
            && (media.creature.is_none() || !editor.doc.preview.actor_waits_for_terrain());
        pose_needed |= media.advance(now, clock_enabled);
        if let Some((clip, tick)) = effects.motion_cursor {
            media.seek_authored(clip, tick);
            pose_needed = true;
        }
        pose_needed |= has_character && (force_ui || effects.world || effects.pose_target);
        if pose_needed {
            if let Err(error) = media.pose(&mut editor) {
                editor.status(error.to_string(), true);
                effects.chrome = true;
                pose_needed = false;
            }
        }
        let clip = media.clip();
        let animating = clock_enabled && media.playback.playing();

        let stock_can_tick = editor.doc.preview.stock_playing()
            && camera_enabled
            && !pick_consumed
            && dims == compose_dims
            && presented.is_some()
            && raster_stock_top == editor.doc.preview.stock_top_view()
            && layout
                .stock_top_chrome(&editor.state, extent)
                .is_some_and(|chrome| chrome.transport.is_some());
        let stock_step = tick_stock(
            &mut editor,
            now,
            stock_can_tick,
            keep_stock_shown,
            &mut effects,
        );
        if stock_step.is_some() || effects.stock_transport {
            layout = editor.layout(dims);
        }
        let stock_playing = editor.doc.preview.stock_playing();
        stock_pump_rate(&mut window, &mut stock_rate, stock_playing);

        let terrain_changed = editor.doc.preview.update(
            &mut editor.doc.world,
            &view.camera,
            layout.viewport.h as u32,
        );
        let new_terrain = editor.doc.preview.terrain_text();
        if terrain_text != new_terrain {
            terrain_text = new_terrain;
            effects.chrome = true;
        }
        let mut base_color_can_present = false;
        if let Some(reload) = &mut base_color_reload {
            // Selection, Save/Save Copy, capture, camera and the native
            // preview have precedence over an off-thread completion.
            let owner_visible = layout.shows_base_color_owner(&editor.state, extent);
            if !owner_visible {
                reload.cancel(&mut editor, &mut effects);
            }
            base_color_can_present = owner_visible
                && active
                && !locks_preview
                && editor.state.preview_enabled()
                && editor.doc.base_color_stamp().is_some()
                && !camera_moving
                && controls.drag.is_none()
                && !left
                && new_left.is_none()
                && !window.get_mouse_down(MouseButton::Right)
                && !window.get_mouse_down(MouseButton::Middle)
                && !scroll.is_some_and(|(x, y)| x != 0. || y != 0.);
            let current = if base_color_can_present
                && !media_consumed
                && !effects.reset
                && !terrain_changed
                && !keys.pressed(Key::F8)
            {
                BaseColorFrame::new(
                    &editor,
                    &layout,
                    extent,
                    dims,
                    presented.and(base_color_raster),
                )
            } else {
                None
            };
            reload.advance(&mut editor, current, &mut effects);
        }
        if let Some(bridge) = &mut live_bridge {
            let authored = editor.doc.authored_stamp();
            let old_camera = editor.doc.scene.camera;
            bridge.tick(&mut editor, &mut effects);
            let available = bridge.active();
            if editor.state.bridge_active != available {
                editor.state.bridge_active = available;
                effects.chrome |= editor.state.studio.is_some();
            }
            if authored != editor.doc.authored_stamp() {
                layout = editor.layout(dims);
                editor.ensure_selected(&layout);
                if old_camera != editor.doc.scene.camera {
                    view = View::new(editor.doc.scene.camera);
                    controls = Controls::default();
                    effects.reset = true;
                }
                if media.sync_target(&editor.doc) {
                    if let Err(why) = media.pose(&mut editor) {
                        editor.status(why.to_string(), true);
                    }
                }
                editor.doc.preview.update(
                    &mut editor.doc.world,
                    &view.camera,
                    layout.viewport.h as u32,
                );
            }
        }
        let moving = camera_moving || animating;
        let preview = !effects.capture && (moving || controls.drag.is_some());
        let viewport = (layout.viewport.w, layout.viewport.h);
        let requested = size(viewport, if preview { preview_pixels } else { MAX_PIXELS });
        #[cfg(all(feature = "gpu", any(windows, target_os = "linux")))]
        let surface_plan = {
            use crate::gpu::surface::editor::{EditorSurface, Plan};
            let rect = layout.viewport;
            let plan = (!cpu_window
                && !anchor_picker.active()
                && (dims.0 as usize, dims.1 as usize) == extent
                && editor.doc.preview.can_use_editor_surface(&editor.doc.world))
            .then(|| Plan::new(dims, (rect.x, rect.y, rect.w, rect.h), requested))
            .flatten();
            if plan.is_none() {
                if surface.take().is_some() {
                    dimensions = (0, 0);
                    force_ui = true;
                }
                // Do not re-enter GPU mode after minifb retains a CPU buffer,
                // or repeatedly probe a missing device on every edit.
                cpu_window = true;
            } else if surface.is_none() {
                // SAFETY: this UI-thread window is still alive. The surface
                // is declared after the window and explicitly dropped before reopening.
                match unsafe { EditorSurface::new(&window) } {
                    Ok(value) => surface = Some(value),
                    Err(_) => cpu_window = true,
                }
            }
            plan.filter(|_| surface.is_some())
        };
        #[cfg(all(feature = "gpu", any(windows, target_os = "linux")))]
        let gpu_view = surface_plan.is_some();
        #[cfg(not(all(feature = "gpu", any(windows, target_os = "linux"))))]
        let gpu_view = false;
        let redraw = moving
            || pose_needed
            || terrain_changed
            || effects.reset
            || effects.world
            || effects.paint
            || repair_stock_raster
            || dimensions != requested;
        let scene_candidate = redraw
            && active
            && !minimized
            && editor.state.monitor_allowed()
            && !anchor_picker.active();
        monitor.activity(Instant::now(), scene_candidate);
        let mode_changed = moving != timing.last.is_some();
        if !moving {
            timing.last = None;
        }
        if (!gpu_view && redraw) || (gpu_view && effects.capture) {
            let (w, h) = requested;
            let start = Instant::now();
            let visible = editor.doc.preview.visible_world(&editor.doc.world);
            if let Err(error) = renderer.render(visible, &view.camera, w, h) {
                let Some(step) = stock_step else {
                    return Err(error.into());
                };
                // The old compositor was not touched; failed renderer pixels
                // and projections must not be used for capture, pick or paint.
                restore_stock_frame(&mut editor, step, error, &mut effects)?;
                stock_pump_rate(&mut window, &mut stock_rate, false);
                stock_top_clicks.submitted(None);
                stock_top_chrome = None;
                raster_stamp = None;
                raster_stock_top = None;
                repair_stock_raster = true;
                force_ui = true;
                queued = PumpedInput::default();
                if let Some(previous) = presented_viewport {
                    view = View::new(previous.frame.camera);
                }
                continue;
            }
            repair_stock_raster = false;
            raster_stock_top = editor.doc.preview.stock_top_view();
            if base_color_reload.is_some() || clear_color_enabled {
                base_color_raster = BaseColorRaster::new(&editor);
            }
            timing.draw_ms = start.elapsed().as_secs_f64() * 1000.;
            dimensions = requested;
            raster_number = raster_number.wrapping_add(1);
            raster_stamp = Some(RasterStamp {
                number: raster_number,
                revision: editor.doc.view_revision(),
                camera: view.camera,
                canvas: dims,
                viewport: layout.viewport,
                raster: dimensions,
            });
            if !gpu_view && moving && preview && !(8.0..=16.0).contains(&timing.draw_ms) {
                let ratio = (12. / timing.draw_ms).clamp(0.5, 1.25);
                preview_pixels = ((f64::from(w * h) * ratio) as u32).clamp(640 * 360, 1920 * 1080);
            }
        }
        if gpu_view {
            // The displayed GPU viewport does not carry a CPU geometry/depth
            // receipt. An explicit P capture above renders the same in-memory
            // scene and camera through the authoritative ordinary CPU path.
            dimensions = requested;
            raster_stamp = None;
            raster_stock_top = None;
        }
        // Match a successfully rendered layout and wait for native resizing to
        // settle. Adaptive drag-scale changes never arm this trim. No idle wake
        // or compositor-buffer reallocation is needed.
        if !gpu_view
            && !minimized
            && dimensions == requested
            && viewport_trim.due(viewport, now)
            && renderer.trim_viewport_buffers(viewport.0.max(1).saturating_mul(viewport.1.max(1)))
        {
            force_ui = true;
        }
        if effects.capture {
            let (w, h) = dimensions;
            let (message, failed) = capture(w, h, renderer.pixels());
            if gpu_view {
                // Keep no redundant CPU raster/working set for the GPU viewport.
                renderer = Renderer::new();
            }
            editor.status(message, failed);
        }
        let recovery_deadline = recovery.as_mut().and_then(|copy| {
            // Serialization and atomic disk output are synchronous. Never
            // put them in the path of live motion or an active worker/drag.
            // Explicit Save/Save Copy and capture were handled above.
            let idle = !moving
                && !redraw
                && !stock_playing
                && controls.drag.is_none()
                && !left
                && !window.get_mouse_down(MouseButton::Right)
                && !window.get_mouse_down(MouseButton::Middle)
                && !editor.doc.preview.pending()
                && stock_top_reload
                    .as_ref()
                    .is_none_or(|reload| !reload.needs_pump(true))
                && base_color_reload
                    .as_ref()
                    .is_none_or(|reload| !reload.needs_pump(true))
                && !effects.capture;
            effects.chrome |= copy.advance(&editor.doc, Instant::now(), !editor.state.close, idle);
            if idle {
                copy.deadline()
            } else {
                None
            }
        });
        let stats_due = force_ui
            || mode_changed
            || effects.chrome
            || (redraw && (!moving || last_stats.elapsed() >= Duration::from_millis(250)));
        let display_now = Instant::now();
        if stats_due || monitor.due(display_now) {
            monitor.sample_memory(display_now, rss_bytes);
        }
        let monitor_changed = monitor.refresh(display_now);
        if stats_due || monitor_changed {
            let bytes = editor.doc.memory_bytes()
                + renderer.memory_bytes()
                + frame.capacity().max((dims.0 * dims.1) as usize) * size_of::<u32>();
            stats = timing.stats(dimensions, bytes, moving, monitor.memory);
            let marker = if editor.doc.dirty() { " *" } else { "" };
            let animation_detail = if let Some(actor) = editor.doc.preview.active_actor() {
                format!(
                    " | {actor}: {} {:.2}s {}",
                    clip.name(),
                    media.playback.seconds(),
                    if editor.doc.preview.actor_waits_for_terrain() {
                        "waiting for terrain"
                    } else if animating {
                        "playing"
                    } else if media.playback.playing() {
                        "suspended"
                    } else {
                        "paused"
                    }
                )
            } else {
                String::new()
            };
            let terrain_detail = terrain_text
                .as_ref()
                .map_or_else(String::new, |s| format!(" | {s}"));
            let reload_detail = if stock_top_reload_png.is_some() {
                " | F8: Reload top PNG"
            } else if base_color_enabled && editor.doc.recovery_source().is_some() {
                " | F8: Reload base-color PNG"
            } else {
                ""
            };
            let recovery_detail = recovery
                .as_ref()
                .map_or_else(String::new, ProjectRecovery::title_detail);
            let monitor_detail = if monitor.open {
                format!(
                    " | F4 Scene monitor | {} | {} | {}",
                    monitor.readout.memory, monitor.readout.pace, monitor.readout.detail
                )
            } else {
                String::new()
            };
            #[cfg(all(feature = "gpu", any(windows, target_os = "linux")))]
            let surface_detail = surface
                .as_ref()
                .map_or_else(String::new, |gpu| format!(" | {}", gpu.label()));
            #[cfg(not(all(feature = "gpu", any(windows, target_os = "linux"))))]
            let surface_detail = "";
            let media_detail = if editor.doc.scene.trace_media.is_none() {
                ""
            } else if gpu_view {
                " | analytic medium preview (not final trace)"
            } else {
                " | CPU raster: media not shown; use trace"
            };
            window.set_title(&format!(
                "RozzModeling{marker} | {stats}{animation_detail}{terrain_detail}{reload_detail}{recovery_detail}{monitor_detail}{surface_detail}{media_detail} | {}",
                editor.state.status.text
            ));
            last_stats = Instant::now();
        }
        let draw_ui = redraw
            || effects.chrome
            || mode_changed
            || force_ui
            || monitor_changed
            || dims != compose_dims;
        let pixel_count = (dims.0 * dims.1) as usize;
        // On Windows minifb retains the previous submitted pointer until its
        // next presentation. Preserve it across any resize reallocation.
        let _old_frame = if draw_ui && frame.capacity() < pixel_count {
            let mut next = Vec::new();
            next.try_reserve_exact(pixel_count)?;
            Some(std::mem::replace(&mut frame, next))
        } else {
            None
        };
        if draw_ui {
            frame.resize(pixel_count, 0);
            let screen = Screen {
                layout: &layout,
                state: &editor.state,
                doc: &editor.doc,
                camera: &view.camera,
                viewport: renderer.pixels(),
                viewport_size: dimensions,
                stats: &stats,
                animation: has_character.then(|| media.timeline()),
                terrain_live: editor.doc.preview.is_live(),
                terrain_text: terrain_text.as_deref(),
                anchor_overlay: anchor_picker.overlay(),
            };
            #[cfg(all(feature = "gpu", any(windows, target_os = "linux")))]
            let paint = if gpu_view { ui::paint_gpu } else { ui::paint };
            #[cfg(not(all(feature = "gpu", any(windows, target_os = "linux"))))]
            let paint = ui::paint;
            paint(&mut frame, &screen);
            if monitor.open {
                ui::paint_monitor(&mut frame, &layout, &monitor.readout);
            }
            // Record only chrome this paint actually put into the front buffer.
            stock_top_chrome = layout.stock_top_chrome(&editor.state, extent);
            if base_color_reload.is_some() {
                base_color_chrome =
                    BaseColorFrame::new(&editor, &layout, extent, dims, base_color_raster);
            }
            clear_color_chrome = raster_stamp
                .filter(|_| clear_color_enabled && !anchor_picker.active())
                .and_then(|stamp| {
                    ClearBaseColorFrame::new(&editor, &layout, extent, stamp, base_color_raster)
                });
            compose_dims = dims;
            force_ui = false;
        } else {
            previous = None;
            if editor.doc.preview.pending()
                || (!stock_playing
                    && stock_top_reload
                        .as_ref()
                        .is_some_and(|reload| reload.needs_pump(reload_can_present)))
                || base_color_reload
                    .as_ref()
                    .is_some_and(|reload| reload.needs_pump(base_color_can_present))
            {
                // Worker requests are bounded and coalesced; only poll while a
                // native wake is impossible for a pending off-thread result
                // or its next eligible stock-frame presentation.
                std::thread::sleep(Duration::from_millis(12));
            } else if !stock_playing {
                let bridge_deadline = live_bridge
                    .as_ref()
                    .filter(|bridge| bridge.active())
                    .map(|_| Instant::now() + Duration::from_millis(40));
                let deadline = recovery_deadline
                    .into_iter()
                    .chain(
                        editor
                            .state
                            .provider
                            .sending()
                            .then(|| Instant::now() + Duration::from_millis(32)),
                    )
                    .chain(monitor.deadline())
                    .chain(bridge_deadline)
                    .chain(paging.as_ref().and_then(asset_pages::Navigation::deadline))
                    .min();
                events.wait_editor(&window, deadline, drop_receiver.as_ref())?;
            }
        }
        let submitting = raster_stamp
            .filter(|stamp| stamp.canvas == compose_dims && stamp.viewport == layout.viewport)
            .map(|frame| PresentedViewport {
                frame,
                clean: anchor_picker.active(),
            });
        let submitting_clear = ClearBend::frame(&editor, &layout, compose_dims, extent);
        let add_open = editor.state.add_draft.is_some();
        let submitting_add = add_open.then(|| anchor_picker.add_frame(&editor, &layout, extent));
        let submitted_held_raster = raster_stock_top.filter(|_| {
            submitting.is_some_and(|p| {
                p.frame.revision == editor.doc.view_revision()
                    && p.frame.camera == view.camera
                    && p.frame.raster == dimensions
            })
        });
        let submitting_stock_top = stock_top_chrome
            .filter(|chrome| active && chrome.native == extent)
            .map(|chrome| chrome.require_held_raster(submitted_held_raster));
        let submitting_base_color = if active
            && submitting.is_some_and(|p| {
                p.frame.revision == editor.doc.view_revision()
                    && p.frame.camera == view.camera
                    && p.frame.raster == dimensions
            }) {
            base_color_chrome.filter(|shown| {
                Some(*shown)
                    == BaseColorFrame::new(&editor, &layout, extent, dims, base_color_raster)
            })
        } else {
            None
        };
        let submitting_clear_color = submitting
            .filter(|_| active && clear_color_enabled && !locks_preview && !moving)
            .and_then(|p| {
                clear_color_chrome.filter(|shown| {
                    Some(*shown)
                        == ClearBaseColorFrame::new(
                            &editor,
                            &layout,
                            extent,
                            p.frame,
                            base_color_raster,
                        )
                })
            });
        keyboard.track_studio(
            active
                && editor
                    .state
                    .studio
                    .as_ref()
                    .is_some_and(|s| matches!(s.tab, studio::Tab::Agent | studio::Tab::Provider)),
        );
        keyboard.track_add_form(
            add_open
                || submitting_stock_top.is_some()
                || submitting_base_color.is_some()
                || submitting_clear_color.is_some(),
        );
        let track_reload = stock_top_reload_png.is_some()
            && submitting_stock_top.is_some()
            && submitted_held_raster.is_some()
            || submitting_base_color.is_some()
            || base_color_reload
                .as_ref()
                .is_some_and(BaseColorReload::awaiting_context)
            || submitting_clear_color.is_some();
        #[cfg(all(feature = "gpu", any(windows, target_os = "linux")))]
        let gpu_submitted = if draw_ui {
            use crate::gpu::surface::editor::Present;
            if let Some((gpu, plan)) = surface.as_mut().zip(surface_plan) {
                let started = Instant::now();
                match gpu.draw(
                    plan,
                    (
                        &editor.doc.world,
                        &editor.doc.scene,
                        editor.doc.preview.surface_media_owners(),
                    ),
                    &view.camera,
                    (
                        editor.doc.view_revision(),
                        pose_needed || effects.pose_target,
                    ),
                    redraw,
                    &frame,
                ) {
                    Ok(Present::Submitted) => {
                        timing.draw_ms = started.elapsed().as_secs_f64() * 1000.;
                        if redraw {
                            raster_number = raster_number.wrapping_add(1);
                        }
                        true
                    }
                    Ok(Present::Deferred) => {
                        // Allow the native queue to settle before the retry.
                        force_ui = true;
                        std::thread::sleep(Duration::from_millis(32));
                        false
                    }
                    Ok(Present::Occluded) => {
                        // Wait for native damage/restore instead of rendering
                        // or polling at 30 Hz behind a covered window.
                        false
                    }
                    Err(_) => {
                        // Only the GPU surface is discarded. The same window,
                        // document, input history and stock CPU UI remain live.
                        drop(surface.take());
                        cpu_window = true;
                        dimensions = (0, 0);
                        force_ui = true;
                        presented_viewport = None;
                        stable_pick_pointer = false;
                        queued = PumpedInput::default();
                        continue;
                    }
                }
            } else {
                false
            }
        } else {
            false
        };
        #[cfg(not(all(feature = "gpu", any(windows, target_os = "linux"))))]
        let gpu_submitted = false;
        let cpu_frame = (!gpu_view).then_some((frame.as_slice(), compose_dims));
        queued = match events.pump_selected(
            &mut window,
            cpu_frame,
            track_reload,
            submitting_clear_color.is_some(),
        ) {
            Ok(input) => input,
            Err(error) => {
                // Neither this key nor its controls get a presentation receipt.
                if let Some(step) = stock_step {
                    restore_stock_frame(&mut editor, step, &error, &mut effects)?;
                } else {
                    pause_stock(&mut editor, &mut effects);
                }
                return Err(error);
            }
        };
        // Events::pump has successfully submitted the composed buffer. Idle
        // blits, HUD changes and failed/dropped rasters are not scene frames.
        if scene_candidate
            && (!gpu_view || gpu_submitted)
            && window.is_open()
            && window.is_active()
            && window.get_size() == extent
        {
            monitor.submitted(
                Instant::now(),
                if gpu_view {
                    Some(raster_number)
                } else {
                    submitting.map(|p| p.frame.number)
                },
            );
        }
        if queued.stock_reload_allowed {
            queued.stock_reload_allowed =
                window.is_open() && window.is_active() && window.get_size() == extent;
        }
        if let Some(reload) = &mut base_color_reload {
            let same_native_window =
                window.is_open() && window.is_active() && window.get_size() == extent;
            reload.submitted(if same_native_window && !queued.reload_context_changed {
                submitting_base_color
            } else {
                None
            });
        }
        clear_base_color.submitted(submitting_clear_color.filter(|_| {
            window.is_open()
                && window.is_active()
                && window.get_size() == extent
                && !queued.reload_context_changed
        }));
        let confirmed_stock =
            if stock_playing || submitting_stock_top.is_some_and(|c| c.transport.is_some()) {
                let same_native_window =
                    window.is_open() && window.is_active() && window.get_size() == extent;
                let confirmed = finish_stock_pump(
                    &mut editor,
                    submitting_stock_top,
                    same_native_window,
                    &mut effects,
                );
                if stock_playing && !editor.doc.preview.stock_playing() {
                    force_ui = true;
                    stock_pump_rate(&mut window, &mut stock_rate, false);
                }
                confirmed
            } else {
                submitting_stock_top
            };
        stock_top_clicks.submitted(confirmed_stock);
        bend_clear.submitted(submitting_clear);
        if let Some(add_frame) = submitting_add {
            anchor_picker.add_submitted(add_frame);
        }
        stable_pick_pointer = submitting.is_some() && submitting == presented_viewport;
        presented_viewport = submitting;
        if moving && (!gpu_view || gpu_submitted) {
            timing.present(Instant::now());
        }
        if let Some(left) = remaining.as_mut() {
            *left -= 1;
            if *left == 0 {
                return Ok(());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monitor_needs_a_bare_f4_edge_and_does_not_replace_modal_tools() {
        let mut keyboard = Keyboard::default();
        keyboard.set_key_state(Key::F4, true);
        assert!(keyboard.read().monitor_key());
        assert!(!keyboard.read().monitor_key());
        for extra in [
            Key::LeftCtrl,
            Key::LeftShift,
            Key::LeftAlt,
            Key::F3,
            Key::F6,
        ] {
            let mut keys = Keyboard::default();
            keys.set_key_state(extra, true);
            keys.set_key_state(Key::F4, true);
            assert!(!keys.read().monitor_key());
        }
        assert!(ui::State::default().monitor_allowed());
        for state in [
            ui::State {
                help: true,
                ..Default::default()
            },
            ui::State {
                close: true,
                ..Default::default()
            },
            ui::State {
                number: Some(ui::Number::new(model::Field::X, 0.)),
                ..Default::default()
            },
            ui::State {
                quality: Some(ui::QualityCard::new(&serde_json::Value::Null)),
                ..Default::default()
            },
        ] {
            assert!(!state.monitor_allowed());
        }
    }

    #[test]
    fn recovery_debounces_latest_edit_and_dedupes_a_durable_redo() {
        let first = RecoveryStamp {
            instance: 1,
            authored_epoch: 1,
            revision: 1,
        };
        let second = RecoveryStamp {
            instance: 1,
            authored_epoch: 2,
            revision: 2,
        };
        let mut clock = RecoveryDebounce::default();
        let start = Instant::now();
        let later = start + Duration::from_millis(100);
        clock.observe(Some(first), start);
        clock.observe(Some(first), later);
        assert_eq!(clock.deadline(), Some(start + RECOVERY_DEBOUNCE));
        clock.observe(Some(second), later);
        assert_eq!(clock.take_due(start + RECOVERY_DEBOUNCE), None);
        assert_eq!(clock.take_due(later + RECOVERY_DEBOUNCE), Some(second));
        assert_eq!(clock.take_due(later + 2 * RECOVERY_DEBOUNCE), None);
        clock.saved(second);
        clock.observe(None, later + RECOVERY_DEBOUNCE);
        let redone = RecoveryStamp {
            authored_epoch: 4,
            ..second
        };
        clock.observe(Some(redone), later + 2 * RECOVERY_DEBOUNCE);
        assert_ne!(redone, second);
        assert_eq!(clock.deadline(), None);
    }

    #[cfg(any(windows, target_os = "linux"))]
    #[test]
    fn recovery_native_wait_rounds_fractional_deadlines_up() {
        let now = Instant::now();
        assert_eq!(wait_milliseconds(now, now), 0);
        assert_eq!(wait_milliseconds(now, now + Duration::from_nanos(1)), 1);
        assert_eq!(wait_milliseconds(now, now + RECOVERY_DEBOUNCE), 600);
        assert_eq!(wait_milliseconds(now + RECOVERY_DEBOUNCE, now), 0);
    }

    #[test]
    fn viewport_trim_is_armed_once_only_after_layout_settles() {
        let large = (3830, 2110);
        let small = (640, 360);
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let mut trim = ViewportTrim::default();
        assert!(!trim.due(large, at(0)));
        assert!(!trim.due(small, at(100)));
        assert!(!trim.due(large, at(500)));
        assert!(!trim.due(small, at(600)));
        assert!(!trim.due(small, at(600) + VIEWPORT_SETTLE - Duration::from_millis(1)));
        assert!(trim.due(small, at(600) + VIEWPORT_SETTLE));
        assert!(!trim.due(small, at(3100)));
        assert!(!trim.due(large, at(3600)));
        assert!(!trim.due(small, at(3700)));
        assert!(trim.due(small, at(3700) + VIEWPORT_SETTLE));
    }

    fn home() -> Camera {
        Camera {
            eye: 5.0 * Vec3::Z,
            target: Vec3::ZERO,
            fov_y_deg: 90.0,
        }
    }

    #[test]
    fn orbit_stays_upright_at_both_poles_and_preserves_radius() {
        let mut view = View::new(home());
        for tilt in [100., -100.] {
            view.orbit(Vec2::new(1.0, tilt));
            let back = view.camera.eye - view.camera.target;
            assert!((back.length() - 5.).abs() < 1e-5);
            assert!(back.cross(Vec3::Y).length() > 0.01);
            assert_eq!(back.y.signum(), tilt.signum());
        }
    }

    #[test]
    fn pan_is_in_screen_pixels_and_moves_the_pivot_with_the_eye() {
        let mut view = View::new(home());
        view.pan(Vec2::new(100., -50.), 500.);
        assert!(view
            .camera
            .target
            .abs_diff_eq(Vec3::new(-2., -1., 0.), 1e-5));
        assert!((view.camera.eye - view.camera.target).abs_diff_eq(home().eye, 1e-5));
    }

    #[test]
    fn zoom_is_bounded_and_reversible_around_the_pivot() {
        let mut view = View::new(home());
        view.zoom(1.);
        assert!(view.camera.eye.z < 5.);
        view.zoom(-1.);
        assert!(view.camera.eye.abs_diff_eq(home().eye, 1e-5));
        view.zoom(10_000.);
        assert!(view.camera.eye.z > 0.02);
        view.zoom(-10_000.);
        assert!(view.camera.eye.is_finite());
    }

    #[test]
    fn preview_preserves_aspect_ratio_and_never_exceeds_render_limits() {
        assert_eq!(size((1920, 1080), 960 * 540), (960, 540));
        assert_eq!(size((1920, 1080), MAX_PIXELS), (1920, 1080));
        for extent in [(0, 0), (1, 60_000), (60_000, 1), (7680, 4320), (5000, 5000)] {
            let (w, h) = size(extent, MAX_PIXELS);
            assert!((1..=4096).contains(&w) && (1..=4096).contains(&h));
            assert!(w * h <= MAX_PIXELS);
        }
    }

    #[test]
    fn shift_f9_must_supply_one_explicit_clear_bend_request_edge() {
        let mut keyboard = Keyboard::default();
        keyboard.set_key_state(Key::F9, true);
        assert_eq!(key_action(keyboard.read()), None, "unmodified F9");
        keyboard.set_key_state(Key::F9, false);
        keyboard.set_key_state(Key::LeftShift, true);
        keyboard.set_key_state(Key::F9, true);
        assert_eq!(key_action(keyboard.read()), Some(Action::BeginBendClear));
        keyboard.set_key_state(Key::F9, true);
        assert_eq!(
            key_action(keyboard.read()),
            None,
            "held chord must not rearm"
        );
        keyboard.set_key_state(Key::F9, false);
        keyboard.set_key_state(Key::LeftShift, false);
        keyboard.set_key_state(Key::RightShift, true);
        keyboard.set_key_state(Key::RightShift, false);
        keyboard.set_key_state(Key::F9, true);
        assert_eq!(
            key_action(keyboard.read()),
            None,
            "earlier released Shift is not a chord"
        );
        keyboard.set_key_state(Key::F9, false);
        keyboard.set_key_state(Key::RightShift, true);
        keyboard.set_key_state(Key::F9, true);
        keyboard.set_key_state(Key::F9, false);
        keyboard.set_key_state(Key::RightShift, false);
        assert_eq!(
            key_action(keyboard.read()),
            Some(Action::BeginBendClear),
            "a real quick chord survives release"
        );
        keyboard.set_key_state(Key::RightCtrl, true);
        keyboard.set_key_state(Key::RightShift, true);
        keyboard.set_key_state(Key::F9, true);
        keyboard.set_key_state(Key::RightCtrl, false);
        assert_eq!(
            key_action(keyboard.read()),
            None,
            "Ctrl held at F9 is a different chord"
        );
    }

    #[test]
    fn a_quick_tap_survives_until_consumed_and_repeat_is_suppressed() {
        let mut keyboard = Keyboard::default();
        keyboard.set_key_state(Key::P, true);
        keyboard.set_key_state(Key::P, false);
        assert!(keyboard.read().pressed(Key::P));
        assert!(!keyboard.read().pressed(Key::P));
        keyboard.set_key_state(Key::Space, true);
        assert!(keyboard.read().pressed(Key::Space));
        keyboard.set_key_state(Key::Space, true);
        assert!(!keyboard.read().pressed(Key::Space));
    }

    #[test]
    fn presentation_rate_ignores_time_spent_blocked_on_input() {
        let start = Instant::now();
        let mut timing = Timing::default();
        timing.present(start);
        timing.present(start + Duration::from_millis(20));
        assert!((timing.frame_ms - 20.).abs() < 1e-6);
        timing.last = None;
        timing.present(start + Duration::from_secs(30));
        assert_eq!(timing.frame_ms, 0.);
        timing.present(start + Duration::from_millis(30_025));
        assert!((timing.frame_ms - 25.).abs() < 1e-6);
    }

    #[test]
    fn long_pan_then_zoom_does_not_collapse_the_camera_into_its_target() {
        let mut view = View::new(home());
        view.orbit(Vec2::splat(0.6));
        view.zoom(-10_000.);
        view.pan(Vec2::new(2000., 1000.), 200.);
        view.zoom(10_000.);
        assert!(view.camera.eye.distance(view.camera.target) > 0.02);
    }
    #[test]
    fn terrain_travel_is_horizontal_preserving_orbit_pose_and_world_bounds() {
        let mut view = View::new(home());
        assert!(view.travel(Vec2::Y, 16.));
        assert_eq!(view.camera.target, Vec3::new(0., 0., -16.));
        assert!((view.camera.eye - view.camera.target).abs_diff_eq(home().eye, 1.0e-6));
        assert!(view.travel(Vec2::X, 100_000.));
        assert_eq!(view.camera.target.x, 8192.);
        assert!(!view.travel(Vec2::X, 100_000.));
    }
}

#[cfg(all(
    test,
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
#[path = "desktop_base_color_reload_tests.rs"]
mod base_color_reload_tests;

#[cfg(test)]
#[path = "desktop_studio_tests.rs"]
mod studio_tests;
