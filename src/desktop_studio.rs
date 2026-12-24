//! Portable owner-thread controller for the editor workbench. No shell, provider or socket.
#[path = "desktop_studio_motion.rs"]
pub(super) mod motion;
#[path = "desktop_studio_sculpt.rs"]
pub(super) mod sculpt;
use super::{
    editor::{Editor, Effects},
    model::Field,
    ui::{Layout, Rect},
};
use crate::scene::{Camera, Geometry};
use glam::Vec3;

pub(super) const MAX_COMMAND: usize = 4096;
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum Tab {
    #[default]
    Agent,
    Material,
    Library,
    Scene,
    Provider,
    Sculpt,
    Motion,
}
impl Tab {
    pub(super) const ALL: [Self; 7] = [
        Self::Agent,
        Self::Material,
        Self::Library,
        Self::Scene,
        Self::Provider,
        Self::Sculpt,
        Self::Motion,
    ];
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Agent => "Agent",
            Self::Material => "Materials",
            Self::Library => "Library",
            Self::Scene => "Scene",
            Self::Provider => "AI",
            Self::Sculpt => "Sculpt",
            Self::Motion => "Motion",
        }
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Asset {
    Box,
    Sphere,
    Cylinder,
    Cone,
    Capsule,
    Torus,
}
impl Asset {
    pub(super) const ALL: [Self; 6] = [
        Self::Box,
        Self::Sphere,
        Self::Cylinder,
        Self::Cone,
        Self::Capsule,
        Self::Torus,
    ];
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Box => "Box",
            Self::Sphere => "Sphere",
            Self::Cylinder => "Cylinder",
            Self::Cone => "Cone",
            Self::Capsule => "Capsule",
            Self::Torus => "Torus",
        }
    }
    pub(super) fn descriptor(self) -> (Geometry, f32) {
        match self {
            Self::Box => (Geometry::Box { size: Vec3::ONE }, 0.5),
            Self::Sphere => (
                Geometry::Sphere {
                    radius: 0.6,
                    segments: 24,
                },
                0.6,
            ),
            Self::Cylinder => (
                Geometry::Cylinder {
                    radius: 0.45,
                    height: 1.2,
                    segments: 24,
                },
                0.6,
            ),
            Self::Cone => (
                Geometry::Cone {
                    radius: 0.65,
                    height: 1.5,
                    segments: 24,
                },
                0.75,
            ),
            Self::Capsule => (
                Geometry::Capsule {
                    radius: 0.4,
                    height: 1.6,
                    segments: 24,
                },
                0.8,
            ),
            Self::Torus => (
                Geometry::Torus {
                    major_radius: 0.65,
                    minor_radius: 0.2,
                    segments: 32,
                    tube_segments: 12,
                },
                0.2,
            ),
        }
    }
}
pub(super) const CHANNELS: [Field; 5] = [
    Field::Red,
    Field::Green,
    Field::Blue,
    Field::Roughness,
    Field::Metal,
];

#[derive(Default)]
pub(super) struct Studio {
    pub(super) motion: motion::MotionDraft,
    pub(super) tab: Tab,
    pub(super) command: String,
    pub(super) tree_start: usize,
    pub(super) prompt: String,
    pub(super) reply_page: usize,
    prompt_overflow: bool,
    last: String,
    overflow: bool,
    drag: Option<Drag>,
    pub(super) sculpt: sculpt::Controls,
}
#[derive(Clone, Copy)]
enum Drag {
    Asset {
        asset: Asset,
        stamp: (u64, u64),
        camera: Camera,
        vp: Rect,
        hover: Option<(usize, usize)>,
    },
    Material {
        channel: usize,
        selected: usize,
        stamp: (u64, u64),
        value: f32,
    },
}
impl Studio {
    pub(super) fn cancel_gesture(&mut self) -> bool {
        self.drag.take().is_some() | self.sculpt.cancel()
    }
    pub(super) fn passive(&self) -> bool {
        self.tab == Tab::Agent && self.command.is_empty() && !self.overflow
    }
    pub(super) fn drag_marker(&self) -> Option<(usize, usize)> {
        match self.drag {
            Some(Drag::Asset { hover, .. }) => hover,
            _ => None,
        }
    }
    pub(super) fn dragging_asset(&self) -> bool {
        matches!(self.drag, Some(Drag::Asset { .. }))
    }
    pub(super) fn material_preview(&self, channel: usize) -> Option<f32> {
        match self.drag {
            Some(Drag::Material {
                channel: c, value, ..
            }) if channel == c => Some(value),
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum TextEvent {
    Insert(char),
    Backspace,
    Submit,
    Recall,
    Clear,
}
#[derive(Default)]
pub(super) struct TextQueue {
    events: Vec<TextEvent>,
    overflow: bool,
}
impl TextQueue {
    pub(super) fn push(&mut self, e: TextEvent) {
        if self.events.len() == MAX_COMMAND {
            self.overflow = true;
        } else {
            self.events.push(e);
        }
    }
    pub(super) fn take(&mut self) -> (Vec<TextEvent>, bool) {
        (
            std::mem::take(&mut self.events),
            std::mem::take(&mut self.overflow),
        )
    }
}
#[derive(Clone, Copy, Default)]
pub(super) struct Sample {
    pub(super) toggle: bool,
    pub(super) escape: bool,
    pub(super) cancel_drag: bool,
    pub(super) press: Option<(usize, usize)>,
    pub(super) cursor: Option<(usize, usize)>,
    pub(super) left: bool,
}

// Ground at world y=0 using the same basis as projection, never a viewpoint-dependent arbitrary depth.
fn ground(camera: &Camera, v: Rect, p: (usize, usize)) -> Option<Vec3> {
    if !v.has(p) || v.h == 0 || v.w == 0 {
        return None;
    }
    let forward = (camera.target - camera.eye).try_normalize()?;
    let reference = if forward.y.abs() > 0.99999 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let right = forward.cross(reference).try_normalize()?;
    let up = right.cross(forward);
    let inv_focal = 2.0 * (0.5 * camera.fov_y_deg.to_radians()).tan() / v.h as f32;
    let x = (p.0 - v.x) as f32 + 0.5 - v.w as f32 * 0.5;
    let y = v.h as f32 * 0.5 - ((p.1 - v.y) as f32 + 0.5);
    let ray = forward + inv_focal * (x * right + y * up);
    if ray.y.abs() < 1e-6 {
        return None;
    }
    let t = -camera.eye.y / ray.y;
    let p = camera.eye + t * ray;
    (t > 0.02 && p.is_finite() && p.abs().max_element() <= 8192.).then_some(Vec3::new(p.x, 0., p.z))
}
fn slider_value(r: Rect, x: usize, channel: usize) -> f32 {
    let t = x.saturating_sub(r.x).min(r.w - 1) as f32 / (r.w - 1) as f32;
    // The existing scalar plane accepts 0..1. Some authored material profiles require >=0.04.
    if channel == 3 {
        0.04 + t * 0.96
    } else {
        t
    }
}

fn submit(e: &mut Editor, studio: &mut Studio, fx: &mut Effects) {
    if studio.overflow {
        e.status("Command too long. Clear it before retrying.", true);
        return;
    }
    if studio.command.trim().is_empty() {
        e.status("Enter a version 1 command batch, or choose Example.", true);
        return;
    }
    let before = e.doc.scene.camera;
    match e.doc.apply_live_commands(&studio.command) {
        Ok(changed) => {
            fx.world |= changed;
            fx.reset |= changed && before != e.doc.scene.camera;
            studio.last = std::mem::take(&mut studio.command);
            e.status(
                if changed {
                    "Command applied. Ctrl+Z outside Studio to undo."
                } else {
                    "No change."
                },
                false,
            );
        }
        Err(err) => e.status(
            format!(
                "Command rejected: {}",
                err.to_string().chars().take(180).collect::<String>()
            ),
            true,
        ),
    }
}
/// True even on a closing click/key: that pump must not reach viewport or editor shortcuts.
pub(super) fn dispatch(
    e: &mut Editor,
    l: &Layout,
    camera: &Camera,
    s: Sample,
    events: &[TextEvent],
    overflow: bool,
    fx: &mut Effects,
) -> bool {
    let Some(mut studio) = e.state.studio.take() else {
        if !s.toggle {
            return false;
        }
        if !e.state.monitor_allowed() || l.studio_panel().is_none() {
            e.status(
                "Finish the current tool or enlarge the window before opening Studio.",
                true,
            );
        } else {
            e.state.studio = Some(Studio::default());
            e.status(
                "Studio / Agent: type local JSON commands. No AI provider is called.",
                false,
            );
        }
        fx.chrome = true;
        return true;
    };
    if s.escape || s.toggle || l.studio_panel().is_none() {
        e.status("Studio closed. Unapplied drafts discarded.", false);
        fx.chrome = true;
        return true;
    }
    let panel = l.studio_panel().expect("checked above");
    if s.cancel_drag {
        if studio.cancel_gesture() {
            e.status("Gesture cancelled. The scene was not changed.", false);
            fx.chrome = true;
        }
        e.state.studio = Some(studio);
        return true;
    }
    if let Some(p) = s.press {
        if panel.close().has(p) {
            e.status("Studio closed. Unapplied drafts discarded.", false);
            fx.chrome = true;
            return true;
        }
        if let Some(tab) = Tab::ALL.into_iter().find(|t| panel.tab(*t).has(p)) {
            studio.tab = tab;
            if tab == Tab::Provider {
                e.state.provider.configure();
            }
            if tab == Tab::Scene {
                studio.tree_start = e.state.selected / 4 * 4;
            }
            if tab == Tab::Motion {
                studio.motion.opened(e, fx);
            }
            studio.cancel_gesture();
            fx.chrome = true;
            e.status(format!("Studio / {}", tab.label()), false);
        } else if studio.tab == Tab::Scene {
            let count = e.doc.scene.objects.len();
            if panel.tree_nav(false).has(p) {
                studio.tree_start = studio.tree_start.saturating_sub(4);
            } else if panel.tree_nav(true).has(p) {
                studio.tree_start = (studio.tree_start + 4).min(count.saturating_sub(1) / 4 * 4);
            } else if let Some(i) = (0..4).find(|&i| panel.tree_row(i).has(p)) {
                let index = studio.tree_start + i;
                if index < count {
                    e.set_selected(index);
                    e.status(format!("Selected {}", e.doc.scene.objects[index].id), false);
                }
            } else if let Some((axis, up)) = (0..3)
                .flat_map(|i| [(i, false), (i, true)])
                .find(|&(i, d)| panel.prop_step(i, d).has(p))
            {
                if let Some(obj) = e.doc.scene.objects.get(e.state.selected) {
                    let pos = obj.position[axis] + if up { 0.25 } else { -0.25 };
                    match e
                        .doc
                        .edit(e.state.selected, [Field::X, Field::Y, Field::Z][axis], pos)
                    {
                        Ok(changed) => {
                            fx.world |= changed;
                            e.status("Position updated. Ctrl+Z outside Studio to undo.", false);
                        }
                        Err(_) => e.status("Position rejected; scene unchanged.", true),
                    }
                }
            }
            fx.chrome = true;
        } else if studio.tab == Tab::Provider {
            if panel.ai_send().has(p) {
                if studio.prompt_overflow {
                    e.status("Prompt too long; clear and retry.", true);
                } else {
                    match e.state.provider.send(&studio.prompt) {
                        Ok(()) => {
                            studio.reply_page = 0;
                            e.status("Sending typed text only. No scene or files.", false);
                        }
                        Err(why) => e.status(why, true),
                    }
                }
            } else if panel.ai_clear().has(p) {
                studio.prompt.clear();
                studio.prompt_overflow = false;
            } else if panel.ai_next().has(p) {
                studio.reply_page = studio.reply_page.wrapping_add(1);
            }
            fx.chrome = true;
        } else if studio.tab == Tab::Motion {
            if let Some(a) = panel.motion_hit(p) {
                studio.motion.action(e, fx, a);
                fx.chrome = true;
            }
        } else if studio.tab == Tab::Agent && panel.example().has(p) {
            if studio.command.is_empty() {
                let cmd = if let Some(obj) = e.doc.scene.objects.get(e.state.selected) {
                    let mut pos = obj.position.to_array();
                    pos[0] = (pos[0] + 0.25).min(8192.);
                    serde_json::json!({"op":"modify_object","id":obj.id,"position":pos})
                } else {
                    serde_json::json!({"op":"set_light","light":{"direction":[0.4,1.0,0.5],"color":[1.0,0.95,0.85],"intensity":1.5}})
                };
                studio.command = serde_json::json!({"version":1,"commands":[cmd]}).to_string();
                studio.overflow = false;
                e.status("Example inserted, not applied. Enter to run.", false);
            } else {
                e.status(
                    "Clear the current draft before inserting the example.",
                    true,
                );
            }
            fx.chrome = true;
        } else if studio.tab == Tab::Agent && panel.run().has(p) {
            submit(e, &mut studio, fx);
            fx.chrome = true;
        } else if studio.tab == Tab::Agent && panel.clear().has(p) {
            studio.command.clear();
            studio.overflow = false;
            fx.chrome = true;
        } else if studio.tab == Tab::Library {
            if let Some(asset) = Asset::ALL.into_iter().find(|a| panel.asset(*a).has(p)) {
                studio.drag = Some(Drag::Asset {
                    asset,
                    stamp: e.doc.authored_stamp(),
                    camera: *camera,
                    vp: l.viewport,
                    hover: None,
                });
                fx.chrome = true;
            }
        } else if studio.tab == Tab::Material && e.doc.scene.objects.get(e.state.selected).is_some()
        {
            if let Some(channel) = (0..CHANNELS.len()).find(|&i| panel.slider(i).has(p)) {
                studio.drag = Some(Drag::Material {
                    channel,
                    selected: e.state.selected,
                    stamp: e.doc.authored_stamp(),
                    value: slider_value(panel.slider(channel), p.0, channel),
                });
                fx.chrome = true;
            }
        }
    }
    if studio.tab == Tab::Sculpt {
        sculpt::dispatch(&mut studio.sculpt, e, l, s, fx);
    }
    if let Some(drag) = studio.drag.take() {
        match drag {
            Drag::Asset {
                asset,
                stamp,
                camera: began,
                vp,
                hover,
            } => {
                let target = s
                    .cursor
                    .filter(|&p| !panel.body.has(p) && l.preview_hit(p).is_none());
                let point = target.and_then(|p| ground(camera, vp, p));
                let next = target.filter(|_| point.is_some());
                if *camera != began || l.viewport != vp || e.doc.authored_stamp() != stamp {
                    e.status("Drop cancelled: the target changed.", true);
                    fx.chrome = true;
                } else if s.left {
                    fx.chrome |= hover != next;
                    studio.drag = Some(Drag::Asset {
                        asset,
                        stamp,
                        camera: began,
                        vp,
                        hover: next,
                    });
                } else {
                    fx.chrome = true;
                    if let Some(p) = point {
                        match e.doc.insert_library_object(asset, p) {
                            Ok(n) => {
                                e.set_selected(n);
                                fx.world = true;
                                e.status(
                                    format!(
                                        "Placed {} on the ground plane.",
                                        asset.label().to_ascii_lowercase()
                                    ),
                                    false,
                                );
                            }
                            Err(err) => e.status(format!("Drop rejected: {err}"), true),
                        }
                    } else {
                        e.status(
                            "Drop cancelled. Release over the visible ground plane.",
                            false,
                        );
                    }
                }
            }
            Drag::Material {
                channel,
                selected,
                stamp,
                value,
            } => {
                let r = panel.slider(channel);
                let inside = s.cursor.filter(|&p| r.has(p));
                if selected != e.state.selected || stamp != e.doc.authored_stamp() {
                    e.status("Material changed. Start the slider again.", true);
                    fx.chrome = true;
                } else if s.left {
                    let next = inside.map_or(value, |p| slider_value(r, p.0, channel));
                    fx.chrome |= value != next;
                    studio.drag = Some(Drag::Material {
                        channel,
                        selected,
                        stamp,
                        value: next,
                    });
                } else if let Some(p) = inside {
                    fx.chrome = true;
                    match e
                        .doc
                        .edit(selected, CHANNELS[channel], slider_value(r, p.0, channel))
                    {
                        Ok(changed) => {
                            fx.world |= changed;
                            e.status(
                                if changed {
                                    "Material updated. Ctrl+Z outside Studio to undo."
                                } else {
                                    "Material unchanged."
                                },
                                false,
                            );
                        }
                        Err(err) => e.status(format!("Material rejected: {err}"), true),
                    }
                } else {
                    fx.chrome = true;
                    e.status("Slider cancelled outside its track.", false);
                }
            }
        }
    }
    if studio.tab == Tab::Agent {
        if overflow {
            studio.overflow = true;
            e.status("Input queue full; command not run. Clear and retry.", true);
            fx.chrome = true;
        } else {
            for event in events {
                fx.chrome = true;
                match event {
                    TextEvent::Clear => {
                        studio.command.clear();
                        studio.overflow = false;
                    }
                    TextEvent::Recall => {
                        if !studio.last.is_empty() {
                            studio.command.clone_from(&studio.last);
                            studio.overflow = false;
                        }
                    }
                    TextEvent::Backspace => {
                        studio.command.pop();
                    }
                    TextEvent::Submit => submit(e, &mut studio, fx),
                    TextEvent::Insert(ch) if !studio.overflow && !ch.is_control() => {
                        if studio.command.len() + ch.len_utf8() <= MAX_COMMAND {
                            studio.command.push(*ch);
                        } else {
                            studio.overflow = true;
                            e.status("Command too long. Clear and retry; it was not run.", true);
                        }
                    }
                    TextEvent::Insert(_) => {}
                }
            }
        }
    }
    if studio.tab == Tab::Provider {
        if overflow {
            studio.prompt_overflow = true;
            e.status("Input queue full; no request sent.", true);
            fx.chrome = true;
        }
        for event in events {
            fx.chrome = true;
            match *event {
                TextEvent::Backspace => {
                    studio.prompt.pop();
                }
                TextEvent::Clear => {
                    studio.prompt.clear();
                    studio.prompt_overflow = false;
                }
                TextEvent::Insert(ch) if !studio.prompt_overflow && !ch.is_control() => {
                    if studio.prompt.len() + ch.len_utf8() <= super::provider::MAX_PROMPT {
                        studio.prompt.push(ch);
                    } else {
                        studio.prompt_overflow = true;
                        e.status("Prompt too long; no request sent.", true);
                    }
                }
                // Enter never contacts a provider; a click on Send text is required.
                _ => {}
            }
        }
    }
    e.state.studio = Some(studio);
    true
}
