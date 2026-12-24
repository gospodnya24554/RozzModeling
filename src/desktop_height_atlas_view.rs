//! Read-only X11 adapter for one bounded direct RZHF1 viewport.
use super::{Events, Keyboard, Keys};
use crate::{
    error,
    height_atlas::view::{Viewport, HEIGHT, WIDTH},
    Result, SceneError,
};
use minifb::{Key, Window, WindowOptions};
use serde_json::json;
use std::path::Path;

fn desktop_error(why: impl std::fmt::Display) -> SceneError {
    error("desktop", "window", why)
}
#[derive(PartialEq, Eq, Debug)]
enum Action {
    None,
    Pan(i8, i8),
    Home,
    Close,
}
fn action(keys: Keys) -> Action {
    if keys.pressed(Key::Escape) {
        return Action::Close;
    }
    for (key, act) in [
        (Key::Left, Action::Pan(-1, 0)),
        (Key::Right, Action::Pan(1, 0)),
        (Key::Up, Action::Pan(0, -1)),
        (Key::Down, Action::Pan(0, 1)),
        (Key::Home, Action::Home),
    ] {
        let bit = 1u128 << key as usize;
        if keys.edges == bit && keys.held & !bit == 0 {
            return act;
        }
    }
    Action::None
}
pub(crate) fn run(scene: &Path, atlas: &Path) -> Result<String> {
    let mut view = Viewport::open(scene, atlas)?;
    view.stage(view.home)?;
    let mut window = Window::new(
        "RozzModeling | Authored height atlas",
        WIDTH as usize,
        HEIGHT as usize,
        WindowOptions {
            resize: false,
            ..WindowOptions::default()
        },
    )
    .map_err(desktop_error)?;
    let events = Events::new(&window).map_err(desktop_error)?;
    let keyboard = Keyboard::default();
    window.set_input_callback(Box::new(keyboard.clone()));
    window.set_target_fps(0);
    let mut pending = true;
    let mut commits = 0u64;
    let mut last_refusal = None;
    while window.is_open() {
        if pending {
            pending = false;
            let navigation = view.current.is_some();
            let presented = view.present(|rgb| {
                if navigation && !window.is_active() {
                    return Err(error(
                        "atlas_view_inactive",
                        "window",
                        "lost focus before submit",
                    ));
                }
                events
                    .pump(&mut window, rgb, (WIDTH, HEIGHT), false, false)
                    .map_err(desktop_error)?;
                if !window.is_open() {
                    return Err(error(
                        "atlas_view_closed",
                        "window",
                        "closed before submit completed",
                    ));
                }
                if navigation && !window.is_active() {
                    return Err(error(
                        "atlas_view_inactive",
                        "window",
                        "lost focus during submit",
                    ));
                }
                Ok(())
            });
            match presented {
                Ok(()) => {
                    commits = commits.saturating_add(1);
                    last_refusal = None;
                    let p = view.current.as_ref().expect("submitted frame").packet;
                    window.set_title(&format!(
                        "RozzModeling | Height atlas ({},{}) {}x{} | Arrows pan, Home resets",
                        p.min[0], p.min[1], p.chunks[0], p.chunks[1]
                    ));
                }
                Err(why) => {
                    if !window.is_open() {
                        break;
                    }
                    let Some(previous) = &view.current else {
                        return Err(why);
                    };
                    events
                        .pump(&mut window, &previous.rgb, (WIDTH, HEIGHT), false, false)
                        .map_err(desktop_error)?;
                    window.set_title(&format!(
                        "RozzModeling | Height atlas | Kept previous frame: {}",
                        why.code
                    ));
                    last_refusal = Some(why.code);
                }
            }
        }
        if !window.is_open() {
            break;
        }
        let keys = keyboard.read();
        let _ = keyboard.0.chars.take();
        if window.is_active() {
            let camera = match action(keys) {
                Action::Close => break,
                Action::None => None,
                Action::Home => Some(view.home),
                Action::Pan(x, z) => Some(view.pan(x, z)),
            };
            if let Some(camera) = camera {
                match view.stage(camera) {
                    Ok(()) => {
                        pending = true;
                        continue;
                    }
                    Err(why) => {
                        last_refusal = Some(why.code);
                        window.set_title(&format!(
                            "RozzModeling | Height atlas | Kept previous frame: {}",
                            why.code
                        ));
                    }
                }
            }
        } else {
            keyboard.clear();
        }
        events.wait(&window, None).map_err(desktop_error)?;
        if let Some(f) = &view.current {
            events
                .pump(&mut window, &f.rgb, (WIDTH, HEIGHT), false, false)
                .map_err(desktop_error)?;
        }
    }
    let shown = view.current.as_ref().map(|f| {
        json!({"camera":f.camera,"min_chunk":f.packet.min,
        "chunks":f.packet.chunks,"depth_samples":f.depth.len(),"atlas_reads":f.stats.read_requests,
        "atlas_logical_bytes":f.stats.logical_bytes,"atlas_demand":f.demand_stats()})
    });
    let mut report = json!({"ok":true,"command":"window","mode":"finite_height_atlas","width":WIDTH,"height":HEIGHT,
        "submitted_frames":commits,"last_refusal":last_refusal,"displayed":shown});
    if !view.landmark_ids().is_empty() {
        report["landmark_ids"] = json!(view.landmark_ids());
    }
    Ok(report.to_string())
}

#[cfg(test)]
#[test]
fn explicit_height_view_requires_isolated_arrow_or_home() {
    use minifb::InputCallback;
    let mut keys = Keyboard::default();
    keys.set_key_state(Key::Right, true);
    keys.set_key_state(Key::Right, false);
    assert_eq!(action(keys.read()), Action::Pan(1, 0));
    assert_eq!(action(keys.read()), Action::None);
    keys.set_key_state(Key::LeftCtrl, true);
    keys.set_key_state(Key::Home, true);
    assert_eq!(action(keys.read()), Action::None);
    keys.clear();
    keys.set_key_state(Key::Home, true);
    assert_eq!(action(keys.read()), Action::Home);
}
