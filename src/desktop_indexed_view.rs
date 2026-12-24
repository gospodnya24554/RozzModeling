//! Native RZIMT1 browser; read-only by default and not an Editor document.
#[cfg(test)]
#[path = "desktop_indexed_ownership_tests.rs"]
mod frame_ownership;
#[path = "desktop_indexed_playback.rs"]
mod playback;

use self::playback::Playback;
use super::{
    pos,
    ui::{paint_indexed_bar, INDEXED_BAR_HEIGHT, INDEXED_CAPTURE, INDEXED_NEXT, INDEXED_PREVIOUS},
    wait_milliseconds, Events, Keyboard, PumpedInput,
};
use crate::{
    error,
    indexed_tiles::view::{
        pin_capture_output, CaptureOutput, Demand, IndexedFrame, IndexedViewer, OrbitInput, HEIGHT,
        WIDTH,
    },
    Result, SceneError,
};
use minifb::{Key, MouseButton, ScaleMode, Window, WindowOptions};
use serde_json::json;
use std::{io, os::fd::AsRawFd, path::Path, time::Instant};

const W: usize = WIDTH as usize;
const H: usize = HEIGHT as usize;
const CANVAS_HEIGHT: usize = H + INDEXED_BAR_HEIGHT;
const VIEW_PIXELS: usize = W * H;

fn desktop_error(why: impl std::fmt::Display) -> SceneError {
    error("desktop", "window", why)
}

fn pump(events: &Events, window: &mut Window, canvas: &[u32]) -> Result<PumpedInput> {
    events
        .pump(window, canvas, (WIDTH, CANVAS_HEIGHT as u32), false, false)
        .map_err(desktop_error)
}

fn wait_for_activity(
    events: &Events,
    window: &Window,
    viewer: &IndexedViewer,
    deadline: Option<Instant>,
) -> Result<()> {
    let Some(wake) = viewer.wake_fd() else {
        return events.wait(window, deadline).map_err(desktop_error);
    };
    #[repr(C)]
    struct PollFd {
        fd: std::ffi::c_int,
        events: std::ffi::c_short,
        revents: std::ffi::c_short,
    }
    unsafe extern "C" {
        fn poll(
            fds: *mut PollFd,
            count: std::ffi::c_ulong,
            timeout: std::ffi::c_int,
        ) -> std::ffi::c_int;
    }
    const READABLE: i16 = 0x001;
    const BROKEN: i16 = 0x008 | 0x010 | 0x020;
    let display = Events::display(window).map_err(desktop_error)?;
    // SAFETY: this is the live minifb Xlib display, used only by the UI thread.
    let x_fd = unsafe { (events.xlib.XConnectionNumber)(display) };
    if x_fd < 0 {
        return Err(desktop_error("invalid X11 connection for indexed viewer"));
    }
    let mut fds = [
        PollFd {
            fd: x_fd,
            events: READABLE,
            revents: 0,
        },
        PollFd {
            fd: wake.as_raw_fd(),
            events: READABLE,
            revents: 0,
        },
    ];
    loop {
        // SAFETY: same live display. XPending does not consume any event;
        // minifb remains responsible for pumping X11.
        if unsafe { (events.xlib.XPending)(display) } > 0 {
            return Ok(());
        }
        // An optional one-shot dwell times out this wait; otherwise it is
        // indefinite. Recompute the remaining time on Interrupted. The next
        // native pump still precedes any auto advance, even on timeout.
        let wait = deadline.map_or(-1, |at| wait_milliseconds(Instant::now(), at) as i32);
        // SAFETY: Linux ABI layout, two live descriptors for the whole call.
        let count = unsafe { poll(fds.as_mut_ptr(), fds.len() as std::ffi::c_ulong, wait) };
        if count == 0 {
            return Ok(());
        }
        if count > 0 {
            if fds[0].revents & BROKEN != 0 {
                return Err(desktop_error("X11 connection lost during indexed wait"));
            }
            return Ok(());
        }
        if count < 0 {
            let why = io::Error::last_os_error();
            if why.kind() != io::ErrorKind::Interrupted {
                return Err(desktop_error(why));
            }
        }
    }
}

fn browse_index(viewer: &IndexedViewer) -> usize {
    viewer
        .target()
        .or(viewer.failure_visit())
        .or(viewer.current().map(|frame| frame.demand.visit))
        .unwrap_or(0)
}

fn controls(viewer: &IndexedViewer) -> (bool, bool) {
    let Some(count) = viewer.visit_count().filter(|_| viewer.is_open()) else {
        return (false, false);
    };
    let at = browse_index(viewer);
    (at > 0, at + 1 < count)
}

fn apply_navigation(
    viewer: &mut IndexedViewer,
    keys: super::Keys,
    click: Option<(usize, usize)>,
) -> Result<bool> {
    let previous = keys.pressed(Key::Left) || click.is_some_and(|p| INDEXED_PREVIOUS.has(p));
    let next = keys.pressed(Key::Right) || click.is_some_and(|p| INDEXED_NEXT.has(p));
    let (can_previous, can_next) = controls(viewer);
    let ordinal = browse_index(viewer);
    if previous && !next && can_previous {
        viewer.request(ordinal - 1)
    } else if next && !previous && can_next {
        viewer.request(ordinal + 1)
    } else if previous || next || keys.ctrl() || keys.alt() || keys.shift() {
        // Browsing keeps precedence over orbit; do not combine actions within
        // one native pump or treat a keyboard chord as an orbit command.
        Ok(false)
    } else {
        let input = match (
            keys.pressed(Key::A),
            keys.pressed(Key::D),
            keys.pressed(Key::R),
        ) {
            (true, false, false) => OrbitInput::Left,
            (false, true, false) => OrbitInput::Right,
            (false, false, true) => OrbitInput::Reset,
            _ => return Ok(false),
        };
        viewer.request_orbit(input)
    }
}

fn indexed_click(
    native: &PumpedInput,
    previous_left: bool,
    extent: (usize, usize),
) -> Option<(usize, usize)> {
    native
        .left_press
        .filter(|_| native.recorded_for_window && !previous_left && extent == (W, CANVAS_HEIGHT))
        .map(pos)
        .and_then(|(x, y)| y.checked_sub(H).map(|local| (x, local)))
}

enum Capture<'a> {
    Disabled,
    Armed(CaptureOutput<'a>),
    Saved,
    Failed(SceneError),
}

impl<'a> Capture<'a> {
    fn open(path: Option<&'a str>) -> Result<Self> {
        path.map_or(Ok(Self::Disabled), |p| {
            pin_capture_output(p).map(Self::Armed)
        })
    }

    fn button(&self, ready: bool) -> Option<(&'static str, bool)> {
        match self {
            Self::Disabled => None,
            Self::Armed(_) => Some(("Capture route", ready)),
            Self::Saved => Some(("Route saved", false)),
            Self::Failed(why) if why.code == "output_published_path_changed" => {
                Some(("Check output", false))
            }
            Self::Failed(_) => Some(("Not saved", false)),
        }
    }

    fn on_click(&mut self, viewer: &mut IndexedViewer, stable_pump: Option<Demand>) -> bool {
        let Some(displayed) = stable_pump.filter(|s| viewer.can_capture(Some(*s))) else {
            return false;
        };
        if !matches!(self, Self::Armed(_)) {
            return false;
        }
        let Self::Armed(output) = std::mem::replace(self, Self::Disabled) else {
            unreachable!("checked armed capture")
        };
        // One explicit attempt at an armed destination. No implicit retry,
        // including when the publisher reports an uncertain final pathname.
        *self = match viewer.capture(displayed, output) {
            Ok(()) => Self::Saved,
            Err(why) => Self::Failed(why),
        };
        true
    }
}

fn apply_view_input(
    viewer: &mut IndexedViewer,
    capture: &mut Capture<'_>,
    keys: super::Keys,
    click: Option<(usize, usize)>,
    stable_pump: Option<Demand>,
) -> Result<bool> {
    if keys.add_mouse_keyboard_clean() && click.is_some_and(|p| INDEXED_CAPTURE.has(p)) {
        return Ok(capture.on_click(viewer, stable_pump));
    }
    apply_navigation(viewer, keys, click)
}

#[derive(Clone, Copy)]
struct IndexedInput {
    click: Option<(usize, usize)>,
    stable_pump: Option<Demand>,
    mouse_clean: bool,
}

fn apply_playback_input(
    viewer: &mut IndexedViewer,
    capture: &mut Capture<'_>,
    playback: &mut Playback,
    keys: super::Keys,
    input: IndexedInput,
    now: Instant,
) -> Result<bool> {
    let space = 1u128 << Key::Space as usize;
    if playback.enabled() && input.mouse_clean && keys.edges == space && keys.held & !space == 0 {
        return Ok(playback.toggle(viewer, input.stable_pump, now));
    }
    let paused = playback.playing()
        && (keys.pressed(Key::Left)
            || keys.pressed(Key::Right)
            || (viewer.orbit_enabled()
                && (keys.pressed(Key::A) || keys.pressed(Key::D) || keys.pressed(Key::R)))
            || input.click.is_some_and(|p| {
                INDEXED_NEXT.has(p)
                    || INDEXED_PREVIOUS.has(p)
                    || (matches!(capture, Capture::Armed(_)) && INDEXED_CAPTURE.has(p))
            }))
        && playback.pause();
    let changed = apply_view_input(viewer, capture, keys, input.click, input.stable_pump)?;
    Ok(paused || changed)
}

#[cfg(test)]
fn compose(viewer: &IndexedViewer, canvas: &mut [u32], shown: &mut Option<Demand>) -> String {
    compose_frame(
        viewer,
        canvas,
        shown,
        None,
        &Capture::Disabled,
        &Playback::new(false),
    )
}

fn compose_frame(
    viewer: &IndexedViewer,
    canvas: &mut [u32],
    shown: &mut Option<Demand>,
    candidate: Option<&IndexedFrame>,
    capture: &Capture<'_>,
    playback: &Playback,
) -> String {
    let frame = candidate.or_else(|| viewer.current());
    if let Some(frame) = frame {
        if *shown != Some(frame.demand) {
            canvas[..VIEW_PIXELS].copy_from_slice(&frame.pixels);
            *shown = Some(frame.demand);
        }
    }
    let count = viewer.visit_count().unwrap_or(0);
    let current = frame.map_or_else(
        || "No frame yet".into(),
        |f| {
            let at = format!("Showing {}/{}", f.demand.visit + 1, count);
            if f.orbit_degrees == 0 {
                at
            } else {
                format!("{at} | Orbit {:+} deg", f.orbit_degrees)
            }
        },
    );
    let failed = viewer.error().is_some();
    let status = if candidate.is_some() {
        current
    } else if let Some(why) = viewer.error() {
        let action = if viewer.is_open() {
            "Failed"
        } else {
            "Stopped"
        };
        viewer.failure_visit().map_or_else(
            || format!("{current} | {action}: {}", why.code),
            |visit| format!("{current} | {action} {}: {}", visit + 1, why.code),
        )
    } else if let Some(degrees) = viewer.orbit_target() {
        if degrees == 0 {
            format!("{current} | Resetting camera")
        } else {
            format!("{current} | Orbiting {degrees:+} deg")
        }
    } else if let Some(visit) = viewer.target() {
        format!("{current} | Loading {}/{}", visit + 1, count)
    } else if viewer.pending() {
        "Opening indexed atlas and route".into()
    } else {
        current
    };
    let status = if playback.enabled() {
        let playing = playback.playing()
            && candidate.is_none_or(|frame| Playback::has_next(viewer, frame.demand));
        format!("{status} | {}", if playing { "Playing" } else { "Paused" })
    } else {
        status
    };
    let (previous, next) = controls(viewer);
    paint_indexed_bar(
        &mut canvas[VIEW_PIXELS..],
        W,
        previous,
        next,
        &status,
        failed,
        // A candidate's canvas is only blitted if its final pinned guard
        // succeeds. No capture event carried out of that pump is accepted.
        capture.button(candidate.is_some() || viewer.can_capture(*shown)),
    );
    status
}

#[cfg(test)]
pub(crate) const INDEXED_TEST_CANVAS_LEN: usize = W * CANVAS_HEIGHT;

#[cfg(test)]
pub(crate) fn compose_indexed_view_for_test(
    viewer: &IndexedViewer,
    canvas: &mut [u32],
    shown: &mut Option<Demand>,
) -> String {
    compose(viewer, canvas, shown)
}

fn title(
    viewer: &IndexedViewer,
    status: &str,
    capture: &Capture<'_>,
    playback: &Playback,
) -> String {
    let keys = match (viewer.orbit_enabled(), playback.enabled()) {
        (true, true) => "Space play/pause, Left/Right, A/D orbit, R reset, Esc",
        (false, true) => "Space play/pause, Left/Right, Esc",
        (true, false) => "Left/Right, A/D orbit, R reset, Esc",
        (false, false) => "Left/Right, Esc",
    };
    if let Some(why) = viewer.error().or({
        if let Capture::Failed(why) = capture {
            Some(why)
        } else {
            None
        }
    }) {
        let detail: String = why
            .message
            .chars()
            .take(120)
            .map(|c| if c.is_control() { ' ' } else { c })
            .collect();
        format!("RozzModeling Indexed | {status} | {detail}")
    } else if let Some(frame) = viewer.current() {
        format!(
            "RozzModeling Indexed | {status} | Tiles {:?} | {} V, {} T | {keys}",
            frame.tiles, frame.vertices, frame.triangles
        )
    } else {
        format!("RozzModeling Indexed | {status} | {keys}")
    }
}

pub(crate) fn run(
    atlas: &Path,
    route: &Path,
    orbit: bool,
    capture_path: Option<&str>,
    playback: bool,
    context: Option<&Path>,
) -> Result<String> {
    let mut capture = Capture::open(capture_path)?;
    let mut playback = Playback::new(playback);
    let keyboard = Keyboard::default();
    let mut window = Window::new(
        "RozzModeling Indexed",
        W,
        CANVAS_HEIGHT,
        WindowOptions {
            resize: false,
            scale_mode: ScaleMode::Center,
            ..WindowOptions::default()
        },
    )
    .map_err(|why| desktop_error(format!("{why:?}; for a headless image use render-indexed")))?;
    let events = Events::new(&window).map_err(desktop_error)?;
    window.set_input_callback(Box::new(keyboard.clone()));
    window.set_target_fps(0);
    let mut canvas = Vec::new();
    canvas
        .try_reserve_exact(W * CANVAS_HEIGHT)
        .map_err(desktop_error)?;
    canvas.resize(W * CANVAS_HEIGHT, 0);
    let mut viewer = if let Some(context) = context {
        IndexedViewer::open_context(atlas, route, context, orbit)?
    } else if orbit {
        IndexedViewer::open_orbit(atlas, route)?
    } else {
        IndexedViewer::open(atlas, route)?
    };
    let mut shown = None;
    let mut was_left = false;
    let initial = compose_frame(&viewer, &mut canvas, &mut shown, None, &capture, &playback);
    window.set_title(&title(&viewer, &initial, &capture, &playback));

    let mut native = pump(&events, &mut window, &canvas)?;
    let mut stable_pump = None;
    let mut playback_hud_refresh = false;
    while window.is_open() {
        // Process all actions from the preceding native pump before accepting
        // any worker completion. A candidate pump supplies the next actions.
        let keys = keyboard.read();
        let _ = keyboard.0.chars.take();
        let focused = window.is_active();
        if !window.is_open() || (focused && keys.pressed(Key::Escape)) {
            break;
        }
        let left = focused && window.get_mouse_down(MouseButton::Left);
        let previous_left = std::mem::replace(&mut was_left, left);
        let mut changed = std::mem::take(&mut playback_hud_refresh);
        if focused {
            let input = IndexedInput {
                click: indexed_click(&native, previous_left, window.get_size()),
                stable_pump: stable_pump.filter(|_| !native.other_button_press),
                mouse_clean: native.left_press.is_none() && !native.other_button_press,
            };
            changed |= apply_playback_input(
                &mut viewer,
                &mut capture,
                &mut playback,
                keys,
                input,
                Instant::now(),
            )?;
        } else {
            keyboard.clear();
            changed |= playback.pause();
        }
        changed |= viewer.stage_ready();
        if playback.playing() {
            changed |= playback.tick(&mut viewer, focused, Instant::now())?;
        }
        if let Some(candidate) = viewer.ready() {
            let expected = candidate.demand;
            let mut candidate_shown = shown;
            // Prepare pixels privately before the last source-reference check.
            // The window retains its previous submitted canvas until the pump.
            let status = compose_frame(
                &viewer,
                &mut canvas,
                &mut candidate_shown,
                Some(candidate),
                &capture,
                &playback,
            );
            let mut presented = None;
            let submitted = viewer.submit_ready(expected, |_, _| {
                presented = Some(pump(&events, &mut window, &canvas)?);
                Ok::<(), SceneError>(())
            });
            if matches!(submitted, Ok(true)) {
                shown = candidate_shown;
                // Only a successful native submission starts a fresh dwell.
                if playback.playing() {
                    playback_hud_refresh =
                        playback.presented(&viewer, window.is_active(), Instant::now());
                }
                window.set_title(&title(&viewer, &status, &capture, &playback));
                native = presented.expect("successful native indexed presentation");
                // Events::pump peeks for Button1 before the blit. A click
                // carried out of this pump could belong to the old canvas.
                // Keep it for navigation, never for a capture of this frame.
                stable_pump = None;
                continue;
            }
            // Neither a failed guard nor a failed presenter promotes the
            // candidate. Recover the private canvas from the retained frame.
            if viewer.current().is_none() {
                canvas[..VIEW_PIXELS].fill(0);
            }
            playback.pause();
            let status = compose_frame(
                &viewer,
                &mut canvas,
                &mut candidate_shown,
                None,
                &capture,
                &playback,
            );
            shown = candidate_shown;
            window.set_title(&title(&viewer, &status, &capture, &playback));
            submitted?;
            changed = true; // final source check may have changed status
        }
        if changed {
            let status = compose_frame(&viewer, &mut canvas, &mut shown, None, &capture, &playback);
            window.set_title(&title(&viewer, &status, &capture, &playback));
        } else {
            wait_for_activity(&events, &window, &viewer, playback.deadline())?;
        }
        native = pump(&events, &mut window, &canvas)?;
        // Only this unchanged-frame pump can carry a capture gesture.
        stable_pump = shown;
    }
    viewer.close();
    if let Some(why) = viewer.error().filter(|_| viewer.current().is_none()) {
        return Err(error(why.code, &why.path, &why.message));
    }
    Ok(json!({"ok": true, "command": "window", "profile": "RZIMT1_viewer"}).to_string())
}

#[cfg(all(test, target_pointer_width = "64"))]
mod orbit_tests {
    use super::*;
    use crate::{
        indexed_tiles::view::Probe,
        indexed_window_tests::{all_native, mesh_words, rgba_crc, Archive},
    };
    use minifb::InputCallback;
    use std::time::Duration;

    fn tap(keyboard: &mut Keyboard, key: Key) -> super::super::Keys {
        keyboard.set_key_state(key, true);
        keyboard.set_key_state(key, false);
        keyboard.read()
    }

    fn present(viewer: &mut IndexedViewer, visit: usize) {
        while viewer
            .current()
            .is_none_or(|frame| frame.demand.visit != visit || viewer.pending())
        {
            assert!(
                viewer.wait_event(Duration::from_secs(8)),
                "{:?}",
                viewer.error()
            );
        }
    }

    #[test]
    fn indexed_opt_in_a_edge_orbits_current_committed_visit() {
        let source = Archive::new();
        let mut viewer = IndexedViewer::open_orbit(&source.atlas, &source.route).unwrap();
        present(&mut viewer, 0);
        let mut keyboard = Keyboard::default();
        assert!(apply_navigation(&mut viewer, tap(&mut keyboard, Key::Right), None).unwrap());
        // Visit 1 is the only one with exact ordered tile pair [2, 3].
        // Default R119 never keeps this generated world for another camera.
        present(&mut viewer, 1);
        let previous = viewer.current().unwrap().demand;
        let mut canvas = vec![0; W * CANVAS_HEIGHT];
        let mut shown = None;
        compose(&viewer, &mut canvas, &mut shown);
        assert_eq!(shown, Some(previous));
        let before = canvas[..VIEW_PIXELS].to_vec();
        // These are actual pressed/released minifb keyboard callback edges,
        // driving the same reducer as the real Window, without an X11 device.
        assert!(
            apply_navigation(&mut viewer, tap(&mut keyboard, Key::A), None).unwrap(),
            "pressing A on one completely presented authored visit must request orbit"
        );
        assert_eq!(viewer.target(), Some(1));
        assert_eq!(viewer.current().unwrap().demand, previous);
        assert_eq!(canvas[..VIEW_PIXELS], before);
        present(&mut viewer, 1);
        let current = viewer.current().unwrap();
        assert!(current.demand.generation > previous.generation);
        assert_eq!(current.tiles, [2, 3]);
        assert_ne!(current.pixels, before);
    }
    // These camera bits and frame CRCs were produced independently by
    // exact sin/cos radicals and the issued R119 executable on native scenes.
    const ANGLES: [(i8, u32, u32, u32); 9] = [
        (0, 0xc0766666, 0x40c66666, 291727805),
        (-1, 0xc0aa1a71, 0x409fc930, 930000292),
        (-2, 0xc0cd6a11, 0x405cb234, 3413189491),
        (-3, 0xc0e2ba0a, 0x3fd5d28a, 3842551475),
        (-4, 0xc0e8968a, 0xbe607565, 3460245725),
        (1, 0xc007cd39, 0x40df8f14, 1696298721),
        (2, 0xbe7f2db6, 0x40e98c4d, 1969751758),
        (3, 0x3fd1fb80, 0x40e3afcc, 949586525),
        (4, 0x405ac6af, 0x40ce5fd4, 2462660166),
    ];

    fn camera_words(camera: crate::scene::Camera) -> ([u32; 3], [u32; 3], u32) {
        (
            camera.eye.to_array().map(f32::to_bits),
            camera.target.to_array().map(f32::to_bits),
            camera.fov_y_deg.to_bits(),
        )
    }

    fn assert_no_read_or_build(current: &IndexedFrame) {
        let w = current.geometry_work;
        assert!(current.read_ranges.is_empty(), "{:?}", current.read_ranges);
        assert_eq!(
            [
                w.decoded_tiles,
                w.built_meshes,
                w.pni_allocations,
                w.pni_capacity_bytes,
                w.pni_filled_bytes,
                w.native_index_copy_bytes
            ],
            [0; 6]
        );
        assert_eq!(current.raw_staging_capacity_bytes, 720);
        assert_eq!(
            current.retained_world_capacity_bytes,
            current.world_geometry_capacity_bytes
        );
        assert_eq!(current.tiles, [2, 3]);
    }

    #[test]
    fn indexed_opt_in_orbit_matches_every_native_rgb_and_depth_without_new_reads() {
        use crate::render::Renderer;
        use std::sync::mpsc::channel;

        let source = Archive::new();
        // Corruption of a tile outside even the authored visits must not
        // influence the viewport, regardless of where orbit points the eye.
        source.corrupt_before_open(21);
        let before_atlas = std::fs::read(&source.atlas).unwrap();
        let before_route = std::fs::read(&source.route).unwrap();
        let expected = all_native(1, [2, 3]).generate().unwrap();
        let mut reference = all_native(1, [2, 3]).generate().unwrap();
        let mut native = Renderer::new();
        native.enable_replay_phases();
        let (tx, rx) = channel();
        let mut viewer = IndexedViewer::with_orbit_hook(&source.atlas, &source.route, move |p| {
            if let Probe::Rendered {
                demand,
                world,
                depth,
            } = p
            {
                if demand.visit != 1 {
                    return;
                }
                assert_eq!(world.meshes.len(), 2);
                for (want, actual) in expected.meshes.iter().zip(&world.meshes) {
                    mesh_words(want, actual);
                }
                assert_eq!(
                    expected.light.direction.to_array().map(f32::to_bits),
                    world.light.direction.to_array().map(f32::to_bits)
                );
                assert_eq!(
                    expected.light.color.to_array().map(f32::to_bits),
                    world.light.color.to_array().map(f32::to_bits)
                );
                assert_eq!(
                    expected.light.intensity.to_bits(),
                    world.light.intensity.to_bits()
                );
                tx.send((
                    demand,
                    camera_words(world.camera),
                    world
                        .meshes
                        .iter()
                        .map(|m| (m.vertices.as_ptr() as usize, m.indices.as_ptr() as usize))
                        .collect::<Vec<_>>(),
                    depth.iter().map(|d| d.to_bits()).collect::<Vec<_>>(),
                ))
                .unwrap();
            }
        })
        .unwrap();
        present(&mut viewer, 0);
        let mut keyboard = Keyboard::default();
        assert!(apply_navigation(&mut viewer, tap(&mut keyboard, Key::Right), None).unwrap());
        present(&mut viewer, 1);
        let mut original_backings = None;
        let mut observed = 0;
        let mut base_pixels = Vec::new();
        for (key, angle) in [
            (None, 0),
            (Some(Key::A), -1),
            (Some(Key::A), -2),
            (Some(Key::A), -3),
            (Some(Key::A), -4),
            (Some(Key::R), 0),
            (Some(Key::D), 1),
            (Some(Key::D), 2),
            (Some(Key::D), 3),
            (Some(Key::D), 4),
            (Some(Key::R), 0),
        ] {
            if let Some(key) = key {
                let prior = viewer.current().unwrap().demand;
                assert!(apply_navigation(&mut viewer, tap(&mut keyboard, key), None).unwrap());
                assert_eq!(viewer.current().unwrap().demand, prior);
                present(&mut viewer, 1);
                assert_no_read_or_build(viewer.current().unwrap());
            }
            let frame = viewer.current().unwrap();
            let (token, camera, backings, depth) = rx.recv_timeout(Duration::from_secs(8)).unwrap();
            let &(_, x, z, crc) = ANGLES.iter().find(|row| row.0 == angle).unwrap();
            assert_eq!(token, frame.demand);
            assert_eq!(frame.orbit_degrees, 15 * angle);
            reference.camera.eye.x = f32::from_bits(x);
            reference.camera.eye.z = f32::from_bits(z);
            assert_eq!(camera, camera_words(reference.camera));
            let exact = native
                .render(&reference, &reference.camera, WIDTH, HEIGHT)
                .unwrap();
            assert_eq!(&frame.pixels, exact, "{angle}");
            assert_eq!(rgba_crc(&frame.pixels), crc);
            assert!(depth
                .into_iter()
                .eq(native.replay_frame().1.iter().map(|d| d.to_bits())));
            if key.is_none() {
                original_backings = Some(backings.clone());
                base_pixels = frame.pixels.clone();
                assert_eq!(frame.read_ranges, [[2912, 720], [3632, 720]]);
                assert_eq!(
                    frame.retained_world_capacity_bytes,
                    1440 + 2 * size_of::<crate::scene::Mesh>()
                );
            }
            assert_eq!(original_backings.as_ref(), Some(&backings));
            if angle == 0 {
                assert_eq!(frame.pixels, base_pixels);
            } else {
                assert_ne!(frame.pixels, base_pixels);
            }
            if angle.abs() == 4 {
                assert!(
                    !apply_navigation(&mut viewer, tap(&mut keyboard, key.unwrap()), None).unwrap()
                );
                assert!(!viewer.pending());
            }
            observed += 1;
        }
        let mut disabled = IndexedViewer::open(&source.atlas, &source.route).unwrap();
        present(&mut disabled, 0);
        assert!(disabled.request(1).unwrap());
        present(&mut disabled, 1);
        assert_eq!(disabled.current().unwrap().retained_world_capacity_bytes, 0);
        assert!(!apply_navigation(&mut disabled, tap(&mut keyboard, Key::A), None).unwrap());
        assert_eq!(std::fs::read(&source.atlas).unwrap(), before_atlas);
        assert_eq!(std::fs::read(&source.route).unwrap(), before_route);
        println!("r120 orbit: {observed} complete exact worker RGB/f32 depth frames, 10 zero-read/no-build same-world updates, opt-in and default tested separately");
    }

    #[test]
    fn superseded_same_visit_orbit_keeps_last_frame_then_navigation_wins() {
        use std::sync::mpsc::sync_channel;
        let source = Archive::new();
        let (started, first_started) = sync_channel(0);
        let (release, proceed) = sync_channel(0);
        let mut viewer = IndexedViewer::with_orbit_hook(&source.atlas, &source.route, move |p| {
            if let Probe::BeforeWorldReuse { demand } = p {
                if demand.visit == 1 && demand.generation == 3 {
                    started.send(demand).unwrap();
                    proceed.recv_timeout(Duration::from_secs(8)).unwrap();
                }
            }
        })
        .unwrap();
        let mut keyboard = Keyboard::default();
        present(&mut viewer, 0);
        assert!(apply_navigation(&mut viewer, tap(&mut keyboard, Key::Right), None).unwrap());
        present(&mut viewer, 1);
        let previous = viewer.current().unwrap().demand;
        let mut canvas = vec![0; W * CANVAS_HEIGHT];
        let mut shown = None;
        compose(&viewer, &mut canvas, &mut shown);
        let before = canvas[..VIEW_PIXELS].to_vec();
        assert!(apply_navigation(&mut viewer, tap(&mut keyboard, Key::A), None).unwrap());
        let stale = first_started.recv_timeout(Duration::from_secs(8)).unwrap();
        assert!(compose(&viewer, &mut canvas, &mut shown).contains("Orbiting -15 deg"));
        assert!(apply_navigation(&mut viewer, tap(&mut keyboard, Key::A), None).unwrap());
        assert!(compose(&viewer, &mut canvas, &mut shown).contains("Orbiting -30 deg"));
        assert_eq!(shown, Some(previous));
        assert_eq!(canvas[..VIEW_PIXELS], before);
        release.send(()).unwrap();
        present(&mut viewer, 1);
        assert_eq!(
            viewer.current().unwrap().demand.generation,
            stale.generation + 1
        );
        assert_eq!(viewer.current().unwrap().orbit_degrees, -30);
        assert_no_read_or_build(viewer.current().unwrap());
        assert_eq!(rgba_crc(&viewer.current().unwrap().pixels), 3413189491);
        // The resolver receives both edges in one batch. Right must navigate
        // using the authored visit, not orbit or a guessed adjacent tile.
        for key in [Key::A, Key::Right] {
            keyboard.set_key_state(key, true);
            keyboard.set_key_state(key, false);
        }
        assert!(apply_navigation(&mut viewer, keyboard.read(), None).unwrap());
        assert_eq!(viewer.target(), Some(2));
        assert!(!apply_navigation(&mut viewer, tap(&mut keyboard, Key::D), None).unwrap());
        present(&mut viewer, 2);
        let current = viewer.current().unwrap();
        assert_eq!(current.tiles, [3, 7]);
        assert_eq!(current.read_ranges, [[6512, 720]]);
        assert_eq!(current.orbit_degrees, 0);
        assert_eq!(rgba_crc(&current.pixels), 2274199014);
        assert!(apply_navigation(&mut viewer, tap(&mut keyboard, Key::Left), None).unwrap());
        present(&mut viewer, 1);
        assert_eq!(viewer.current().unwrap().orbit_degrees, 0);
        assert_eq!(rgba_crc(&viewer.current().unwrap().pixels), 291727805);
    }

    #[test]
    fn staged_orbit_refuses_changed_atlas_or_route_at_real_presenter_boundary() {
        for replace_atlas in [true, false] {
            let source = Archive::new();
            let mut viewer = IndexedViewer::open_orbit(&source.atlas, &source.route).unwrap();
            let mut keyboard = Keyboard::default();
            present(&mut viewer, 0);
            let current = viewer.current().unwrap();
            let (old, pixels) = (current.demand, current.pixels.clone());
            assert!(apply_navigation(&mut viewer, tap(&mut keyboard, Key::A), None).unwrap());
            assert!(viewer.wait_ready_for_test(Duration::from_secs(8)));
            let staged = viewer.ready().unwrap();
            assert_eq!(staged.orbit_degrees, -15);
            assert_ne!(staged.pixels, pixels);
            assert!(staged.read_ranges.is_empty());
            let expected = staged.demand;
            let file = if replace_atlas {
                &source.atlas
            } else {
                &source.route
            };
            let replacement = file.with_extension("replacement");
            std::fs::write(&replacement, std::fs::read(file).unwrap()).unwrap();
            std::fs::rename(replacement, file).unwrap();
            assert!(!viewer
                .submit_ready(expected, |_, _| -> Result<()> {
                    panic!("an invalidated source must never reach the presenter");
                })
                .unwrap());
            let current = viewer.current().unwrap();
            assert_eq!(
                (current.demand, current.pixels.as_slice()),
                (old, pixels.as_slice())
            );
            assert_eq!(viewer.error().unwrap().code, "indexed_changed");
            assert!(!viewer.is_open() && !viewer.pending() && viewer.ready().is_none());
        }
    }

    #[test]
    fn out_of_bounds_orbit_keeps_one_visit_available_for_a_valid_direction() {
        let source = Archive::new();
        let mut route: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&source.route).unwrap()).unwrap();
        let mut only = route["visits"][1].clone();
        only["camera"]["eye"] = serde_json::json!([8000.0, 2.0, 2000.0]);
        route["visits"] = serde_json::json!([only]);
        std::fs::write(&source.route, serde_json::to_vec(&route).unwrap()).unwrap();
        let mut viewer = IndexedViewer::open_orbit(&source.atlas, &source.route).unwrap();
        present(&mut viewer, 0);
        let mut keyboard = Keyboard::default();
        assert_eq!(controls(&viewer), (false, false));
        let previous = viewer.current().unwrap().demand;
        assert!(apply_navigation(&mut viewer, tap(&mut keyboard, Key::D), None).unwrap());
        present(&mut viewer, 0);
        assert_eq!(viewer.current().unwrap().demand, previous);
        assert_eq!(viewer.error().unwrap().code, "indexed_orbit_camera");
        assert!(apply_navigation(&mut viewer, tap(&mut keyboard, Key::A), None).unwrap());
        present(&mut viewer, 0);
        assert!(viewer.error().is_none());
        assert_eq!(viewer.current().unwrap().orbit_degrees, -15);
        assert_no_read_or_build(viewer.current().unwrap());
    }

    #[test]
    fn indexed_capture_button_saves_exact_presented_orbit() {
        let source = Archive::new();
        let out = source.route.with_file_name("exact shown frame.route.json");
        let mut keyboard = Keyboard::default();
        let mut viewer = IndexedViewer::open_orbit(&source.atlas, &source.route).unwrap();
        present(&mut viewer, 0);
        assert!(apply_navigation(&mut viewer, tap(&mut keyboard, Key::Right), None).unwrap());
        present(&mut viewer, 1);
        assert!(apply_navigation(&mut viewer, tap(&mut keyboard, Key::A), None).unwrap());
        present(&mut viewer, 1);
        let frame = viewer.current().unwrap();
        assert_eq!(frame.tiles, [2, 3]);
        assert_eq!(frame.orbit_degrees, -15);
        assert_eq!(rgba_crc(&frame.pixels), 930000292);
        let mut canvas = vec![0; W * CANVAS_HEIGHT];
        let mut shown = None;
        assert_eq!(
            compose(&viewer, &mut canvas, &mut shown),
            "Showing 2/8 | Orbit -15 deg"
        );
        assert_eq!(shown, Some(frame.demand));
        assert!(!out.exists());
        let mut capture = Capture::open(Some(out.to_str().unwrap())).unwrap();
        // This is the HUD location of the indexed-only Capture route control.
        // No native X11/device interaction is being claimed.
        assert!(
            apply_view_input(
                &mut viewer,
                &mut capture,
                keyboard.read(),
                Some((236, 20)),
                shown
            )
            .unwrap(),
            "a Capture route click on the visible -15 degree frame must save that exact view"
        );
        let stored: serde_json::Value =
            serde_json::from_slice(&std::fs::read(out).unwrap()).unwrap();
        assert_eq!(stored["visits"].as_array().unwrap().len(), 1);
        assert_eq!(stored["visits"][0]["tiles"], serde_json::json!([2, 3]));
        assert_eq!(
            stored["visits"][0]["camera"]["eye"][0].as_f64().unwrap() as f32,
            f32::from_bits(0xc0aa1a71)
        );
        assert_eq!(
            stored["visits"][0]["camera"]["eye"][2].as_f64().unwrap() as f32,
            f32::from_bits(0x409fc930)
        );
    }

    fn capture_button(send_event: bool, target: x11_dl::xlib::Window) -> PumpedInput {
        use x11_dl::xlib::{Button1, ButtonPress, XButtonEvent};
        let mut native = PumpedInput::default();
        native.record_button_press(
            XButtonEvent {
                type_: ButtonPress,
                window: target,
                send_event: i32::from(send_event),
                x: 236,
                y: (H + 20) as i32,
                button: Button1,
                // SAFETY: the other fields are numeric or the unused display pointer.
                ..unsafe { std::mem::zeroed() }
            },
            23,
        );
        native
    }

    fn presented_orbit(viewer: &mut IndexedViewer, keyboard: &mut Keyboard) -> Demand {
        present(viewer, 0);
        assert!(apply_navigation(viewer, tap(keyboard, Key::Right), None).unwrap());
        present(viewer, 1);
        assert!(apply_navigation(viewer, tap(keyboard, Key::A), None).unwrap());
        present(viewer, 1);
        let frame = viewer.current().unwrap();
        assert_eq!(frame.orbit_degrees, -15);
        assert_eq!(frame.tiles, [2, 3]);
        assert_eq!(rgba_crc(&frame.pixels), 930000292);
        frame.demand
    }

    #[test]
    fn captured_route_reopens_and_extracts_source_free_exact_rgb_depth_geometry() {
        use crate::{indexed_tiles, render::Renderer, scene::Scene};
        use std::{fs, sync::mpsc::channel};

        let source = Archive::new();
        source.corrupt_before_open(21);
        let atlas_bytes = fs::read(&source.atlas).unwrap();
        let route_bytes = fs::read(&source.route).unwrap();
        let native_scene = all_native(1, [2, 3]);
        let geometry = native_scene.generate().unwrap();
        let (rendered, observed) = channel();
        let mut viewer =
            IndexedViewer::with_orbit_hook(&source.atlas, &source.route, move |probe| {
                if let Probe::Rendered {
                    demand,
                    world,
                    depth,
                } = probe
                {
                    if demand.visit == 1 && demand.generation == 3 {
                        for (expected, actual) in geometry.meshes.iter().zip(&world.meshes) {
                            mesh_words(expected, actual);
                        }
                        rendered
                            .send((
                                demand,
                                camera_words(world.camera),
                                depth.iter().map(|z| z.to_bits()).collect::<Vec<_>>(),
                            ))
                            .unwrap();
                    }
                }
            })
            .unwrap();
        let mut keyboard = Keyboard::default();
        let shown = presented_orbit(&mut viewer, &mut keyboard);
        let mut canvas = vec![0; W * CANVAS_HEIGHT];
        let mut composed = None;
        let status = compose(&viewer, &mut canvas, &mut composed);
        assert_eq!(status, "Showing 2/8 | Orbit -15 deg");
        assert_eq!(composed, Some(shown));
        let out = source.route.with_file_name("shown orbit.route.json");
        let mut capture = Capture::open(Some(out.to_str().unwrap())).unwrap();
        let (stamp, exact_camera, exact_depth) =
            observed.recv_timeout(Duration::from_secs(8)).unwrap();
        assert_eq!(shown, stamp);
        assert!(exact_depth.iter().any(|&v| f32::from_bits(v) > 0.0));
        let front = viewer.current().unwrap().pixels.clone();
        let button = capture_button(false, 23);
        assert_eq!(
            indexed_click(&button, false, (W, CANVAS_HEIGHT)),
            Some((236, 20))
        );
        eprintln!("r121-capture-window begin");
        assert!(apply_view_input(
            &mut viewer,
            &mut capture,
            keyboard.read(),
            indexed_click(&button, false, (W, CANVAS_HEIGHT)),
            composed,
        )
        .unwrap());
        eprintln!("r121-capture-window end");
        assert!(matches!(capture, Capture::Saved));
        assert_eq!(viewer.current().unwrap().demand, shown);
        assert_eq!(viewer.current().unwrap().pixels, front);
        let encoded = fs::read(&out).unwrap();
        assert!(encoded.len() < 512);
        let route_doc: serde_json::Value = serde_json::from_slice(&encoded).unwrap();
        let stored_light: crate::scene::Light =
            serde_json::from_value(route_doc["light"].clone()).unwrap();
        assert_eq!(
            stored_light.direction.to_array().map(f32::to_bits),
            native_scene.light.direction.to_array().map(f32::to_bits)
        );
        assert_eq!(
            stored_light.color.to_array().map(f32::to_bits),
            native_scene.light.color.to_array().map(f32::to_bits)
        );
        assert_eq!(
            stored_light.intensity.to_bits(),
            native_scene.light.intensity.to_bits()
        );
        assert_eq!(route_doc["visits"].as_array().unwrap().len(), 1);
        assert_eq!(route_doc["visits"][0]["tiles"], serde_json::json!([2, 3]));
        assert_eq!(route_doc["version"], 1);

        // A second click cannot publish a file even if the original result
        // was moved away, but that saved one-visit route is usable immediately.
        let moved_route = out.with_file_name("moved capture.route.json");
        fs::rename(&out, &moved_route).unwrap();
        assert!(!apply_view_input(
            &mut viewer,
            &mut capture,
            keyboard.read(),
            indexed_click(&button, false, (W, CANVAS_HEIGHT)),
            composed,
        )
        .unwrap());
        assert!(!out.exists());
        viewer.close();

        let (rendered, observed) = channel();
        let mut reopened = IndexedViewer::with_hook(&source.atlas, &moved_route, move |probe| {
            if let Probe::Rendered { world, depth, .. } = probe {
                rendered
                    .send((
                        camera_words(world.camera),
                        depth.iter().map(|z| z.to_bits()).collect::<Vec<_>>(),
                    ))
                    .unwrap();
            }
        })
        .unwrap();
        present(&mut reopened, 0);
        assert_eq!(reopened.current().unwrap().pixels, front);
        assert_eq!(
            reopened.current().unwrap().read_ranges,
            [[2912, 720], [3632, 720]]
        );
        let (camera, depth) = observed.recv_timeout(Duration::from_secs(8)).unwrap();
        assert_eq!(camera, exact_camera);
        assert_eq!(depth, exact_depth);
        reopened.close();

        let scene = moved_route.with_file_name("portable authored scene.scene.json");
        let args = [
            "--atlas",
            source.atlas.to_str().unwrap(),
            "--route",
            moved_route.to_str().unwrap(),
            "--visit",
            "0",
            "--out",
            scene.to_str().unwrap(),
        ]
        .map(str::to_owned);
        let receipt: serde_json::Value =
            serde_json::from_str(&indexed_tiles::extract(&args).unwrap()).unwrap();
        assert_eq!(receipt["tiles"], serde_json::json!([2, 3]));
        assert_eq!(
            receipt["atlas"]["read_ranges"],
            serde_json::json!([[0, 64], [64, 1408], [2912, 720], [3632, 720]])
        );
        assert_eq!(fs::read(&source.atlas).unwrap(), atlas_bytes);
        assert_eq!(fs::read(&source.route).unwrap(), route_bytes);
        let independent = scene.with_file_name("relocated");
        fs::create_dir(&independent).unwrap();
        let relocated = independent.join("project.scene.json");
        fs::rename(scene, &relocated).unwrap();
        for path in [&source.atlas, &source.route, &moved_route] {
            fs::remove_file(path).unwrap();
        }
        let native = Scene::parse(&fs::read_to_string(relocated).unwrap()).unwrap();
        assert_eq!(
            native
                .objects
                .iter()
                .map(|o| o.id.as_str())
                .collect::<Vec<_>>(),
            ["t0002", "t0003"]
        );
        assert_eq!(native.light, native_scene.light);
        assert_eq!(camera_words(native.camera), exact_camera);
        let native_world = native.generate().unwrap();
        for (expected, current) in native_scene
            .generate()
            .unwrap()
            .meshes
            .iter()
            .zip(&native_world.meshes)
        {
            mesh_words(expected, current);
        }
        let mut renderer = Renderer::new();
        renderer.enable_replay_phases();
        assert_eq!(
            renderer
                .render(&native_world, &native_world.camera, WIDTH, HEIGHT)
                .unwrap(),
            front
        );
        assert!(renderer
            .replay_frame()
            .1
            .iter()
            .map(|d| d.to_bits())
            .eq(exact_depth));
    }

    #[test]
    fn capture_refuses_pending_staged_old_pump_foreign_synthetic_mixed_and_closed_input() {
        use std::fs;
        let source = Archive::new();
        let out = source.route.with_file_name("guarded capture.route.json");
        let mut capture = Capture::open(Some(out.to_str().unwrap())).unwrap();
        let mut viewer = IndexedViewer::open_orbit(&source.atlas, &source.route).unwrap();
        let mut keyboard = Keyboard::default();
        let blank = keyboard.read();
        let real = capture_button(false, 23);
        let click = indexed_click(&real, false, (W, CANVAS_HEIGHT));
        assert!(click.is_some());
        assert!(!apply_view_input(&mut viewer, &mut capture, blank, click, None).unwrap());
        present(&mut viewer, 0);
        let old = viewer.current().unwrap().demand;
        assert!(apply_navigation(&mut viewer, tap(&mut keyboard, Key::Right), None).unwrap());
        assert!(!apply_view_input(&mut viewer, &mut capture, blank, click, Some(old)).unwrap());
        assert!(viewer.wait_ready_for_test(Duration::from_secs(8)));
        let staged = viewer.ready().unwrap().demand;
        assert!(!apply_view_input(&mut viewer, &mut capture, blank, click, Some(staged)).unwrap());
        assert!(viewer
            .submit_ready(staged, |_, _| Ok::<(), SceneError>(()))
            .unwrap());
        // The candidate pump either carries no capture stamp or has the
        // prior ordinary pump's generation. Neither grants the new frame.
        for stamp in [None, Some(old)] {
            assert!(!apply_view_input(&mut viewer, &mut capture, blank, click, stamp).unwrap());
        }
        for click in [
            indexed_click(&capture_button(true, 23), false, (W, CANVAS_HEIGHT)),
            indexed_click(&capture_button(false, 24), false, (W, CANVAS_HEIGHT)),
            indexed_click(&real, true, (W, CANVAS_HEIGHT)),
            indexed_click(&real, false, (W, CANVAS_HEIGHT + 1)),
        ] {
            assert!(click.is_none());
            assert!(
                !apply_view_input(&mut viewer, &mut capture, blank, click, Some(staged)).unwrap()
            );
        }
        assert!(!apply_view_input(
            &mut viewer,
            &mut capture,
            tap(&mut keyboard, Key::F8),
            click,
            Some(staged),
        )
        .unwrap());
        assert_eq!(viewer.current().unwrap().demand, staged);
        assert!(!out.exists());
        assert!(matches!(capture, Capture::Armed(_)));
        viewer.close();
        assert!(!apply_view_input(&mut viewer, &mut capture, blank, click, Some(staged)).unwrap());
        assert!(!out.exists());
        assert!(fs::read_dir(out.parent().unwrap()).unwrap().all(|e| !e
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".rozz-")));
    }

    #[test]
    fn capture_source_changes_before_or_after_staging_never_publish() {
        use std::fs;
        for replace_atlas in [true, false] {
            for during_staging in [true, false] {
                let source = Archive::new();
                let mut keyboard = Keyboard::default();
                let mut viewer = IndexedViewer::open_orbit(&source.atlas, &source.route).unwrap();
                let displayed = presented_orbit(&mut viewer, &mut keyboard);
                let before = viewer.current().unwrap().pixels.clone();
                let out = source.route.with_file_name("disallowed capture.route.json");
                let target = pin_capture_output(out.to_str().unwrap()).unwrap();
                let input = if replace_atlas {
                    &source.atlas
                } else {
                    &source.route
                };
                let replacement = input.with_extension("replacement");
                let change_input = || {
                    fs::write(&replacement, fs::read(input).unwrap()).unwrap();
                    fs::rename(&replacement, input).unwrap();
                };
                if !during_staging {
                    change_input();
                }
                let err = viewer
                    .capture_with(displayed, target, || {
                        assert!(
                            during_staging,
                            "an invalidated input must be caught before staging"
                        );
                        change_input();
                        Ok(())
                    })
                    .unwrap_err();
                assert_eq!(err.code, "indexed_changed");
                assert!(!out.exists());
                assert!(!viewer.is_open());
                assert_eq!(viewer.current().unwrap().demand, displayed);
                assert_eq!(viewer.current().unwrap().pixels, before);
            }
        }
    }

    #[test]
    fn capture_does_not_replace_a_competing_leaf_or_follow_a_replaced_parent() {
        use std::fs;
        for change_parent in [false, true] {
            let source = Archive::new();
            let mut keyboard = Keyboard::default();
            let mut viewer = IndexedViewer::open_orbit(&source.atlas, &source.route).unwrap();
            let displayed = presented_orbit(&mut viewer, &mut keyboard);
            let dir = source.route.with_file_name("existing destination");
            let previous_dir = dir.with_file_name("moved old destination");
            fs::create_dir(&dir).unwrap();
            let out = dir.join("one frame.route.json");
            let target = pin_capture_output(out.to_str().unwrap()).unwrap();
            let sentinel = b"a competing writer's own bytes";
            let err = viewer
                .capture_with(displayed, target, || {
                    if change_parent {
                        fs::rename(&dir, &previous_dir).unwrap();
                        fs::create_dir(&dir).unwrap();
                    } else {
                        fs::write(&out, sentinel).unwrap();
                    }
                    Ok(())
                })
                .unwrap_err();
            if change_parent {
                assert_eq!(err.code, "output_changed");
                assert!(fs::read_dir(&dir).unwrap().next().is_none());
                assert!(fs::read_dir(&previous_dir).unwrap().next().is_none());
            } else {
                assert_eq!(err.code, "output_conflict");
                assert_eq!(fs::read(&out).unwrap(), sentinel);
            }
            assert!(viewer.is_open());
            assert_eq!(viewer.current().unwrap().demand, displayed);
        }
    }

    #[test]
    #[ignore = "expects the issued 1024-tile terrain oracle"]
    fn indexed_playback_space_starts_from_committed_terrain_view() {
        let data = std::path::PathBuf::from(
            std::env::var_os("ROZZ_R122_TERRAIN_ORACLE")
                .expect("issued real terrain fixture directory"),
        );
        let atlas = data.join("pressure.rzim");
        let route = data.join("visits.json");
        let mut viewer = IndexedViewer::open(&atlas, &route).unwrap();
        present(&mut viewer, 0);
        let frame = viewer.current().unwrap();
        assert_eq!(frame.tiles, [0, 1]);
        assert_eq!((frame.vertices, frame.triangles), (578, 1024));
        assert_eq!(rgba_crc(&frame.pixels), 1625555206);
        let mut canvas = vec![0; W * CANVAS_HEIGHT];
        let mut shown = None;
        assert_eq!(compose(&viewer, &mut canvas, &mut shown), "Showing 1/8");
        assert_eq!(shown, Some(frame.demand));
        let mut keyboard = Keyboard::default();
        let mut capture = Capture::Disabled;
        // Real callback edge and the same offscreen HUD/input reducer as
        // the native viewer; no X11 device is needed for this semantic RED.
        let mut playback = Playback::new(true);
        let now = Instant::now();
        assert!(
            apply_playback_input(
                &mut viewer, &mut capture, &mut playback,
                tap(&mut keyboard, Key::Space),
                IndexedInput { click: None, stable_pump: shown, mouse_clean: true },
                now,
            ).unwrap(),
            "a focused Space edge on the actually presented terrain view must start indexed playback"
        );
        assert_eq!(viewer.current().unwrap().demand, shown.unwrap());
        assert!(!viewer.pending());
        let next = now + Duration::from_secs(1);
        assert_eq!(playback.deadline(), Some(next));
        assert!(playback.tick(&mut viewer, true, next).unwrap());
        assert_eq!(viewer.target(), Some(1));
        assert!(playback.deadline().is_none());
        assert_eq!(viewer.current().unwrap().demand, shown.unwrap());
        present(&mut viewer, 1);
        let frame = viewer.current().unwrap();
        assert_eq!(frame.tiles, [0, 1]);
        assert_eq!(rgba_crc(&frame.pixels), 6098980);
        assert!(frame.read_ranges.is_empty());
    }

    fn keys_only(viewer: &IndexedViewer) -> IndexedInput {
        IndexedInput {
            click: None,
            stable_pump: viewer.current().map(|frame| frame.demand),
            mouse_clean: true,
        }
    }

    fn clock_key(
        viewer: &mut IndexedViewer,
        capture: &mut Capture<'_>,
        state: &mut Playback,
        keyboard: &mut Keyboard,
        key: Key,
        now: Instant,
    ) -> bool {
        let input = keys_only(viewer);
        apply_playback_input(viewer, capture, state, tap(keyboard, key), input, now).unwrap()
    }

    #[test]
    #[ignore = "expects the issued 1024-tile terrain + independent native project oracles"]
    fn indexed_playback_every_presented_terrain_view_preserves_rgb_depth_and_exact_ranges() {
        use crate::{render::Renderer, scene::Scene};
        use std::{
            fs,
            sync::{mpsc::channel, Arc},
        };

        let root = std::path::PathBuf::from(
            std::env::var_os("ROZZ_R122_TERRAIN_ORACLE")
                .expect("issued real terrain fixture directory"),
        );
        let atlas = root.join("pressure.rzim");
        let route = root.join("visits.json");
        let route_bytes = fs::read(&route).unwrap();
        let wanted = Arc::new(
            (0..8)
                .map(|i| {
                    Scene::parse(
                        &fs::read_to_string(root.join(format!("native-{i}.scene.json"))).unwrap(),
                    )
                    .unwrap()
                    .generate()
                    .unwrap()
                })
                .collect::<Vec<_>>(),
        );
        let oracle = Arc::clone(&wanted);
        let receipt: serde_json::Value =
            serde_json::from_slice(&fs::read(root.join("frozen-receipt.json")).unwrap()).unwrap();
        let want_frames = receipt["frames"].as_array().unwrap();
        let literal_ranges: [&[[u64; 2]]; 8] = [
            &[[65600, 13080], [78680, 13080]],
            &[],
            &[[91760, 13080]],
            &[],
            &[[104840, 13080]],
            &[],
            &[],
            &[[65600, 13080], [78680, 13080]],
        ];
        let (send, receive) = channel();
        let mut viewer = IndexedViewer::with_hook(&atlas, &route, move |p| {
            if let Probe::Rendered {
                demand,
                world,
                depth,
            } = p
            {
                let independent = &oracle[demand.visit];
                assert_eq!(camera_words(independent.camera), camera_words(world.camera));
                assert_eq!(independent.light, world.light);
                assert_eq!(world.meshes.len(), independent.meshes.len());
                for (expected, actual) in independent.meshes.iter().zip(&world.meshes) {
                    mesh_words(expected, actual);
                }
                send.send((
                    demand,
                    depth.iter().map(|d| d.to_bits()).collect::<Vec<_>>(),
                ))
                .unwrap();
            }
        })
        .unwrap();
        let mut native = Renderer::new();
        native.enable_replay_phases();
        let mut phase = Playback::new(true);
        let mut capture = Capture::Disabled;
        let mut keyboard = Keyboard::default();
        let mut canvas = vec![0; W * CANVAS_HEIGHT];
        let mut stamp = None;
        let mut now = Instant::now();
        present(&mut viewer, 0);
        assert!(phase.deadline().is_none());
        assert_eq!(
            compose_frame(&viewer, &mut canvas, &mut stamp, None, &capture, &phase),
            "Showing 1/8 | Paused"
        );
        assert!(clock_key(
            &mut viewer,
            &mut capture,
            &mut phase,
            &mut keyboard,
            Key::Space,
            now
        ));
        let mut all_ranges = Vec::new();
        for visit in 0..8 {
            let frame = viewer.current().unwrap();
            let previous = frame.demand;
            assert_eq!(frame.demand.visit, visit);
            assert_eq!((frame.vertices, frame.triangles), (578, 1024));
            assert_eq!(frame.orbit_degrees, 0);
            let want_tiles: Vec<usize> =
                serde_json::from_value(want_frames[visit]["tiles"].clone()).unwrap();
            assert_eq!(frame.tiles, want_tiles);
            assert_eq!(
                rgba_crc(&frame.pixels),
                want_frames[visit]["rgba_crc32"].as_u64().unwrap() as u32
            );
            assert_eq!(frame.read_ranges, literal_ranges[visit]);
            all_ranges.extend_from_slice(&frame.read_ranges);
            let (demand, depth) = receive.recv_timeout(Duration::from_secs(8)).unwrap();
            assert_eq!(demand, previous);
            let world = &wanted[visit];
            let fresh_rgb = native.render(world, &world.camera, WIDTH, HEIGHT).unwrap();
            assert_eq!(frame.pixels, fresh_rgb);
            assert!(depth
                .into_iter()
                .eq(native.replay_frame().1.iter().map(|z| z.to_bits())));
            if visit == 7 {
                assert!(!phase.playing());
                assert!(phase.deadline().is_none());
                assert!(!clock_key(
                    &mut viewer,
                    &mut capture,
                    &mut phase,
                    &mut keyboard,
                    Key::Space,
                    now
                ));
                assert!(!phase
                    .tick(&mut viewer, true, now + Duration::from_secs(3600))
                    .unwrap());
                break;
            }
            let frame_pixels = frame.pixels.clone();
            let dwell = now + Duration::from_secs(1);
            assert_eq!(phase.deadline(), Some(dwell));
            assert!(!phase
                .tick(&mut viewer, true, dwell - Duration::from_nanos(1))
                .unwrap());
            assert!(phase.tick(&mut viewer, true, dwell).unwrap());
            assert_eq!(viewer.target(), Some(visit + 1));
            assert_eq!(viewer.current().unwrap().pixels, frame_pixels);
            assert!(phase.deadline().is_none());
            assert!(viewer.wait_ready_for_test(Duration::from_secs(8)));
            let next = viewer.ready().unwrap().demand;
            // Rendering and staging finish; the fake clock now jumps much
            // farther than the total route. The front is unchanged and no
            // deadline is owed until the successful shared presenter.
            now = dwell + Duration::from_secs(73);
            assert!(!phase.tick(&mut viewer, true, now).unwrap());
            assert_eq!(viewer.current().unwrap().demand, previous);
            assert_eq!(viewer.current().unwrap().pixels, frame_pixels);
            assert!(phase.deadline().is_none());
            assert!(viewer
                .submit_ready(next, |_, _| Ok::<(), SceneError>(()))
                .unwrap());
            phase.presented(&viewer, true, now);
        }
        assert_eq!(all_ranges.len(), 6);
        assert_eq!(all_ranges.iter().map(|r| r[1]).sum::<u64>(), 78_480);
        assert_eq!(fs::read(&route).unwrap(), route_bytes);
        println!("r122 terrain: eight exact authored RGB/f32 depth and ordered geometry frames, six selected actual payload reads / 78480 returned logical bytes; no timed movement before successful submit");
    }

    #[test]
    fn indexed_playback_held_request_can_finish_once_or_be_superseded_by_manual_selection() {
        use std::sync::mpsc::sync_channel;
        for manual in [false, true] {
            let source = Archive::new();
            let (started, before_read) = sync_channel(0);
            let (resume, permit) = sync_channel(0);
            let mut viewer = IndexedViewer::with_hook(&source.atlas, &source.route, move |probe| {
                if let Probe::BeforeRead {
                    demand, tile: 2, ..
                } = probe
                {
                    if demand.visit == 1 {
                        started.send(demand).unwrap();
                        permit.recv_timeout(Duration::from_secs(8)).unwrap();
                    }
                }
            })
            .unwrap();
            let mut phase = Playback::new(true);
            let mut capture = Capture::Disabled;
            let mut keyboard = Keyboard::default();
            let mut canvas = vec![0; W * CANVAS_HEIGHT];
            let mut stamp = None;
            let now = Instant::now();
            present(&mut viewer, 0);
            let front = viewer.current().unwrap();
            let (old, pixels) = (front.demand, front.pixels.clone());
            assert!(clock_key(
                &mut viewer,
                &mut capture,
                &mut phase,
                &mut keyboard,
                Key::Space,
                now
            ));
            assert!(phase
                .tick(&mut viewer, true, now + Duration::from_secs(1))
                .unwrap());
            let held = before_read.recv_timeout(Duration::from_secs(8)).unwrap();
            let later = now + Duration::from_secs(1000);
            assert!(!phase.tick(&mut viewer, true, later).unwrap());
            assert!(phase.deadline().is_none());
            assert_eq!(viewer.target(), Some(held.visit));
            assert_eq!(
                compose_frame(&viewer, &mut canvas, &mut stamp, None, &capture, &phase),
                "Showing 1/8 | Loading 2/8 | Playing"
            );
            assert_eq!(canvas[..VIEW_PIXELS], pixels);
            let key = if manual { Key::Right } else { Key::Space };
            assert!(clock_key(
                &mut viewer,
                &mut capture,
                &mut phase,
                &mut keyboard,
                key,
                later
            ));
            assert!(!phase.playing());
            assert!(phase.deadline().is_none());
            assert_eq!(viewer.current().unwrap().demand, old);
            let want = if manual { 2 } else { 1 };
            assert_eq!(viewer.target(), Some(want));
            resume.send(()).unwrap();
            if manual {
                // A completed but superseded auto result must not stage.
                assert!(viewer.wait_ready_for_test(Duration::from_secs(8)));
                assert!(viewer.ready().is_none());
                assert_eq!(viewer.current().unwrap().demand, old);
            }
            present(&mut viewer, want);
            phase.presented(&viewer, true, later);
            assert_eq!(
                viewer.current().unwrap().demand.generation,
                held.generation + u64::from(manual)
            );
            assert!(!phase
                .tick(&mut viewer, true, later + Duration::from_secs(10))
                .unwrap());
            assert_eq!(viewer.current().unwrap().demand.visit, want);
            assert!(!viewer.pending());
        }
    }

    #[test]
    fn indexed_playback_requires_standalone_stable_start_and_yields_to_focus_orbit_and_capture() {
        let source = Archive::new();
        let out = source
            .route
            .with_file_name("manual playback capture.route.json");
        let mut capture = Capture::open(Some(out.to_str().unwrap())).unwrap();
        let mut viewer = IndexedViewer::open_orbit(&source.atlas, &source.route).unwrap();
        let mut phase = Playback::new(true);
        let mut keyboard = Keyboard::default();
        let start = Instant::now();
        assert!(!clock_key(
            &mut viewer,
            &mut capture,
            &mut phase,
            &mut keyboard,
            Key::Space,
            start
        ));
        present(&mut viewer, 0);
        let key = tap(&mut keyboard, Key::Space);
        let mut input = keys_only(&viewer);
        input.stable_pump = None;
        assert!(
            !apply_playback_input(&mut viewer, &mut capture, &mut phase, key, input, start)
                .unwrap()
        );
        input = keys_only(&viewer);
        input.mouse_clean = false;
        assert!(
            !apply_playback_input(&mut viewer, &mut capture, &mut phase, key, input, start)
                .unwrap()
        );
        let mut default = Playback::new(false);
        assert!(!clock_key(
            &mut viewer,
            &mut capture,
            &mut default,
            &mut keyboard,
            Key::Space,
            start
        ));
        assert!(default.deadline().is_none());
        assert!(clock_key(
            &mut viewer,
            &mut capture,
            &mut phase,
            &mut keyboard,
            Key::Space,
            start
        ));
        let later = start + Duration::from_secs(8);
        assert!(phase.tick(&mut viewer, false, later).unwrap());
        assert!(!phase.playing());
        assert!(!phase.tick(&mut viewer, true, later).unwrap());
        assert!(viewer.target().is_none());
        assert!(clock_key(
            &mut viewer,
            &mut capture,
            &mut phase,
            &mut keyboard,
            Key::Space,
            later
        ));
        assert!(clock_key(
            &mut viewer,
            &mut capture,
            &mut phase,
            &mut keyboard,
            Key::A,
            later
        ));
        assert!(!phase.playing());
        assert_eq!(viewer.orbit_target(), Some(-15));
        present(&mut viewer, 0);
        assert_eq!(viewer.current().unwrap().orbit_degrees, -15);
        assert!(clock_key(
            &mut viewer,
            &mut capture,
            &mut phase,
            &mut keyboard,
            Key::Space,
            later
        ));
        let button = capture_button(false, 23);
        let input = IndexedInput {
            click: indexed_click(&button, false, (W, CANVAS_HEIGHT)),
            stable_pump: Some(viewer.current().unwrap().demand),
            mouse_clean: false,
        };
        assert!(apply_playback_input(
            &mut viewer,
            &mut capture,
            &mut phase,
            keyboard.read(),
            input,
            later,
        )
        .unwrap());
        assert!(matches!(capture, Capture::Saved));
        assert!(out.is_file());
        assert!(!phase.playing() && !viewer.pending());
        assert!(!phase
            .tick(&mut viewer, true, later + Duration::from_secs(100))
            .unwrap());
        assert_eq!(viewer.current().unwrap().orbit_degrees, -15);
    }

    #[test]
    fn indexed_playback_stops_on_bad_selected_tile_without_evicting_last_frame() {
        let source = Archive::new();
        source.corrupt_before_open(3);
        let mut capture = Capture::Disabled;
        let mut viewer = IndexedViewer::open(&source.atlas, &source.route).unwrap();
        let mut phase = Playback::new(true);
        let mut keyboard = Keyboard::default();
        let now = Instant::now();
        present(&mut viewer, 0);
        let front = viewer.current().unwrap();
        let (old, pixels) = (front.demand, front.pixels.clone());
        assert!(clock_key(
            &mut viewer,
            &mut capture,
            &mut phase,
            &mut keyboard,
            Key::Space,
            now
        ));
        let due = now + Duration::from_secs(1);
        assert!(phase.tick(&mut viewer, true, due).unwrap());
        assert!(viewer.wait_ready_for_test(Duration::from_secs(8)));
        assert!(viewer.ready().is_none());
        assert_eq!(viewer.error().unwrap().code, "indexed_checksum");
        assert!(phase.tick(&mut viewer, true, due).unwrap());
        assert!(!phase.playing());
        assert_eq!(viewer.current().unwrap().demand, old);
        assert_eq!(viewer.current().unwrap().pixels, pixels);
        assert!(!phase
            .tick(&mut viewer, true, due + Duration::from_secs(30))
            .unwrap());
        assert!(!viewer.pending());
    }

    #[test]
    fn indexed_playback_focus_lost_inside_presenter_requests_one_paused_hud_refresh() {
        let source = Archive::new();
        let mut viewer = IndexedViewer::open(&source.atlas, &source.route).unwrap();
        let mut capture = Capture::Disabled;
        let mut phase = Playback::new(true);
        let mut keyboard = Keyboard::default();
        let mut canvas = vec![0; W * CANVAS_HEIGHT];
        let mut shown = None;
        let now = Instant::now();
        present(&mut viewer, 0);
        assert!(clock_key(
            &mut viewer,
            &mut capture,
            &mut phase,
            &mut keyboard,
            Key::Space,
            now
        ));
        let next = now + Duration::from_secs(1);
        assert!(phase.tick(&mut viewer, true, next).unwrap());
        assert!(viewer.wait_ready_for_test(Duration::from_secs(8)));
        let staged = viewer.ready().unwrap();
        assert_eq!(
            compose_frame(
                &viewer,
                &mut canvas,
                &mut shown,
                Some(staged),
                &capture,
                &phase
            ),
            "Showing 2/8 | Playing"
        );
        let expected = staged.demand;
        assert!(viewer
            .submit_ready(expected, |_, _| Ok::<(), SceneError>(()))
            .unwrap());
        // The native pump can report a lost focus only after the candidate
        // has been blitted. Its prospective HUD must be repainted once.
        assert!(phase.presented(&viewer, false, next));
        assert_eq!(
            compose_frame(&viewer, &mut canvas, &mut shown, None, &capture, &phase),
            "Showing 2/8 | Paused"
        );
        assert!(!phase.presented(&viewer, false, next));
        assert!(!phase
            .tick(&mut viewer, true, next + Duration::from_secs(30))
            .unwrap());
        assert!(phase.deadline().is_none() && !viewer.pending());
    }
}
