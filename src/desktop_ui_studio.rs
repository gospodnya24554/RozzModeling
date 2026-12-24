//! Shared chrome, geometry and hit boxes for native software and GPU compositing.
use super::super::studio::sculpt;
#[path = "desktop_ui_motion.rs"]
pub(super) mod motion;
use super::super::studio::{Asset, Studio, Tab, CHANNELS};
use super::*;

pub(crate) struct StudioPanel {
    pub(crate) body: Rect,
}
impl Layout {
    pub(crate) fn studio_panel(&self) -> Option<StudioPanel> {
        let v = self.viewport;
        let w = v.w.saturating_sub(24).min(440);
        (w >= 286 && v.h >= 301).then(|| StudioPanel {
            body: rect(v.x + 12, v.y + 44, w, 248),
        })
    }
}
impl StudioPanel {
    pub(crate) fn tab(&self, tab: Tab) -> Rect {
        let r = self.body;
        // These targets are the R147 first row. Header additions never renumber them.
        let index = match tab {
            Tab::Agent => 0,
            Tab::Material => 1,
            Tab::Library => 2,
            Tab::Scene => return self.extra_tab(0),
            Tab::Provider => return self.extra_tab(1),
            Tab::Sculpt => return self.extra_tab(2),
            Tab::Motion => return self.extra_tab(3),
        };
        let unit = (r.w - 60) / 3;
        rect(r.x + 10 + index * unit, r.y + 33, unit - 4, 26)
    }
    pub(crate) fn extra_tab(&self, slot: usize) -> Rect {
        let r = self.body;
        let unit = (r.w - 80) / 4;
        rect(r.x + 32 + slot * unit, r.y + 6, unit - 3, 24)
    }
    pub(crate) fn tree_row(&self, i: usize) -> Rect {
        let r = self.body;
        rect(r.x + 10, r.y + 88 + i * 23, r.w / 2 - 15, 21)
    }
    pub(crate) fn tree_nav(&self, next: bool) -> Rect {
        let r = self.body;
        rect(r.x + 10 + usize::from(next) * 50, r.y + 185, 45, 22)
    }
    pub(crate) fn prop_step(&self, i: usize, up: bool) -> Rect {
        let r = self.body;
        rect(
            r.x + r.w - 66 + usize::from(up) * 27,
            r.y + 103 + i * 25,
            25,
            22,
        )
    }
    pub(crate) fn ai_send(&self) -> Rect {
        let r = self.body;
        rect(r.x + 10, r.y + 125, 105, 24)
    }
    pub(crate) fn ai_clear(&self) -> Rect {
        let r = self.body;
        rect(r.x + 120, r.y + 125, 62, 24)
    }
    pub(crate) fn ai_next(&self) -> Rect {
        let r = self.body;
        rect(r.x + r.w - 70, r.y + 125, 60, 24)
    }
    pub(crate) fn sculpt_brush(&self, i: usize) -> Rect {
        let r = self.body;
        let unit = (r.w - 20) / 3;
        rect(r.x + 10 + i * unit, r.y + 65, unit - 3, 24)
    }
    pub(crate) fn sculpt_pad(&self) -> Rect {
        let r = self.body;
        rect(r.x + 10, r.y + 95, r.w - 20, 83)
    }
    pub(crate) fn sculpt_action(&self, i: usize) -> Rect {
        let r = self.body;
        let unit = (r.w - 20) / 4;
        rect(r.x + 10 + i * unit, r.y + 183, unit - 3, 25)
    }
    pub(crate) fn close(&self) -> Rect {
        let r = self.body;
        rect(r.x + r.w - 42, r.y + 7, 33, 23)
    }
    pub(crate) fn slider(&self, i: usize) -> Rect {
        let r = self.body;
        rect(r.x + 114, r.y + 89 + i * 25, r.w - 156, 19)
    }
    pub(crate) fn asset(&self, a: Asset) -> Rect {
        let r = self.body;
        let i = a as usize;
        let unit = (r.w - 20) / 3;
        rect(
            r.x + 10 + (i % 3) * unit,
            r.y + 92 + (i / 3) * 40,
            unit - 6,
            32,
        )
    }
    fn button(&self, i: usize) -> Rect {
        let r = self.body;
        let unit = (r.w - 20) / 3;
        rect(r.x + 10 + i * unit, r.y + 130, unit - 5, 25)
    }
    pub(crate) fn example(&self) -> Rect {
        self.button(0)
    }
    pub(crate) fn run(&self) -> Rect {
        self.button(1)
    }
    pub(crate) fn clear(&self) -> Rect {
        self.button(2)
    }
}
pub(super) fn paint(
    c: &mut Canvas<'_>,
    l: &Layout,
    doc: &Document,
    state: &State,
    studio: &Studio,
) {
    let Some(panel) = l.studio_panel() else {
        return;
    };
    let r = panel.body;
    c.frame(r, TEAL, BG);
    c.label(rect(r.x + 6, r.y + 8, 24, 18), "F2", TEAL, true);
    c.button(panel.close(), "X", false, true);
    for tab in Tab::ALL {
        let target = panel.tab(tab);
        c.button(target, tab_text(tab, target), tab == studio.tab, true);
    }
    match studio.tab {
        Tab::Agent => {
            let ready = if state.bridge_active {
                "Local MCP bridge: running"
            } else {
                "Local MCP bridge: off"
            };
            c.label(
                rect(r.x + 10, r.y + 68, r.w - 20, 18),
                ready,
                if state.bridge_active { TEAL } else { MUTE },
                true,
            );
            let input = rect(r.x + 10, r.y + 91, r.w - 20, 31);
            c.frame(input, BORDER, PANEL);
            let cap = input.w.saturating_sub(28) / 9;
            let start = studio
                .command
                .char_indices()
                .rev()
                .nth(cap.saturating_sub(1))
                .map_or(0, |(i, _)| i);
            let text = if studio.command.is_empty() {
                "Type command JSON..."
            } else {
                &studio.command[start..]
            };
            c.label(
                rect(input.x + 6, input.y + 6, input.w - 12, 18),
                text,
                if studio.command.is_empty() {
                    MUTE
                } else {
                    TEXT
                },
                false,
            );
            for (hit, name, accent) in [
                (panel.example(), "Example", false),
                (panel.run(), "Run / Enter", true),
                (panel.clear(), "Clear", false),
            ] {
                c.button(hit, name, accent, true);
            }
            c.label(
                rect(r.x + 10, r.y + 164, r.w - 20, 18),
                "JSON commands only. No shell or model call.",
                MUTE,
                false,
            );
            c.label(
                rect(r.x + 10, r.y + 185, r.w - 20, 18),
                "Up: recall   Ctrl+A: clear   Esc: close",
                MUTE,
                false,
            );
        }
        Tab::Scene => {
            let count = doc.scene.objects.len();
            c.label(
                rect(r.x + 10, r.y + 66, r.w / 2 - 10, 18),
                &format!("Scene / {count}"),
                TEAL,
                true,
            );
            for (i, obj) in doc
                .scene
                .objects
                .iter()
                .skip(studio.tree_start)
                .take(4)
                .enumerate()
            {
                c.button(
                    panel.tree_row(i),
                    &obj.id,
                    i + studio.tree_start == state.selected,
                    true,
                );
            }
            c.button(panel.tree_nav(false), "<", false, studio.tree_start > 0);
            c.button(
                panel.tree_nav(true),
                ">",
                false,
                studio.tree_start + 4 < count,
            );
            let x = r.x + r.w / 2 + 4;
            let w = r.x + r.w - x - 8;
            if let Some(obj) = doc.scene.objects.get(state.selected) {
                c.label(
                    rect(x, r.y + 67, w, 18),
                    super::super::model::kind(obj),
                    TEXT,
                    true,
                );
                c.label(rect(x, r.y + 84, w, 18), "Local position", MUTE, false);
                for (i, n) in ["X", "Y", "Z"].iter().enumerate() {
                    c.label(
                        rect(x, r.y + 105 + i * 25, w - 59, 17),
                        &format!("{n} {:.2}", obj.position[i]),
                        TEXT,
                        false,
                    );
                    c.button(panel.prop_step(i, false), "-", false, true);
                    c.button(panel.prop_step(i, true), "+", false, true);
                }
                c.label(
                    rect(x, r.y + 187, w, 18),
                    "Drop GLB / JSON here",
                    MUTE,
                    false,
                );
            }
        }
        Tab::Provider => {
            let ready = &state.provider;
            c.label(
                rect(r.x + 10, r.y + 65, r.w - 20, 18),
                &ready.label(),
                if ready.ready() { TEAL } else { MUTE },
                false,
            );
            let input = rect(r.x + 10, r.y + 90, r.w - 20, 30);
            c.frame(input, BORDER, PANEL);
            let cap = (input.w.saturating_sub(16) / 9).max(1);
            let start = studio
                .prompt
                .char_indices()
                .rev()
                .nth(cap - 1)
                .map_or(0, |(i, _)| i);
            c.label(
                rect(input.x + 6, input.y + 6, input.w - 12, 18),
                if studio.prompt.is_empty() {
                    "Type text to send (no scene / files)"
                } else {
                    &studio.prompt[start..]
                },
                TEXT,
                false,
            );
            c.button(panel.ai_send(), "Send text", true, ready.ready());
            c.button(panel.ai_clear(), "Clear", false, true);
            let reply: Vec<char> = ready.answer.chars().collect();
            let cols = (r.w.saturating_sub(24) / 9).max(1);
            let pages = reply.len().div_ceil(3 * cols).max(1);
            c.button(panel.ai_next(), "More", false, pages > 1);
            if reply.is_empty() {
                c.label(
                    rect(r.x + 10, r.y + 163, r.w - 20, 18),
                    "Reply is read-only. Enter does not send.",
                    MUTE,
                    false,
                );
            } else {
                let page = studio.reply_page % pages;
                for (i, line) in reply[page * 3 * cols..].chunks(cols).take(3).enumerate() {
                    c.label(
                        rect(r.x + 10, r.y + 155 + 19 * i, r.w - 20, 18),
                        &line.iter().collect::<String>(),
                        TEXT,
                        false,
                    );
                }
            }
        }
        Tab::Motion => motion::paint(c, &panel, studio, doc, state),
        Tab::Material => {
            let Some(o) = doc.scene.objects.get(state.selected) else {
                c.label(
                    rect(r.x + 10, r.y + 75, r.w - 20, 18),
                    "Select an object to edit its material.",
                    MUTE,
                    false,
                );
                return;
            };
            c.label(rect(r.x + 10, r.y + 65, r.w - 64, 18), &o.id, TEXT, true);
            let mut rgb = o.material.base_color.to_array();
            for (i, ch) in rgb.iter_mut().enumerate() {
                if let Some(v) = studio.material_preview(i) {
                    *ch = v;
                }
            }
            let encode = |v: f32| {
                let v = v.clamp(0., 1.);
                ((if v <= 0.0031308 {
                    12.92 * v
                } else {
                    1.055 * v.powf(1. / 2.4) - 0.055
                }) * 255.)
                    .round() as u32
            };
            let swatch = (encode(rgb[0]) << 16) | (encode(rgb[1]) << 8) | encode(rgb[2]);
            c.frame(rect(r.x + r.w - 36, r.y + 65, 25, 17), BORDER, swatch);
            for (i, ch) in CHANNELS.into_iter().enumerate() {
                let slider = panel.slider(i);
                let value = studio
                    .material_preview(i)
                    .or_else(|| ch.get(o))
                    .unwrap_or(0.);
                c.label(rect(r.x + 10, slider.y, 101, 17), ch.name(), TEXT, false);
                c.frame(slider, BORDER, PANEL);
                let frac = if i == 3 { (value - 0.04) / 0.96 } else { value }.clamp(0., 1.);
                let fill = ((slider.w - 4) as f32 * frac).round() as usize;
                c.fill(rect(slider.x + 2, slider.y + 5, fill, slider.h - 10), TEAL);
                c.label(
                    rect(slider.x + slider.w + 4, slider.y, 37, 17),
                    &format!("{value:.2}"),
                    TEXT,
                    false,
                );
            }
        }
        Tab::Sculpt => {
            for (i, label) in sculpt::NAMES.iter().enumerate() {
                c.button(panel.sculpt_brush(i), label, studio.sculpt.brush == i, true);
            }
            let pad = panel.sculpt_pad();
            c.frame(pad, BORDER, BG);
            let geom = doc
                .scene
                .objects
                .get(state.selected)
                .and_then(sculpt::geometry);
            if let Some((points, map)) =
                geom.and_then(|(p, _)| Some((p, sculpt::Map::new(p, pad, studio.sculpt.axis)?)))
            {
                for &v in points {
                    let (x, y) = map.pixel(v);
                    c.fill(rect(x - 1, y - 1, 3, 3), MUTE);
                }
                if let Some((x, y)) = studio.sculpt.active_point() {
                    c.fill(rect(x - 2, y - 2, 5, 5), TEAL);
                }
            } else {
                c.label(
                    rect(pad.x + 5, pad.y + 7, pad.w - 10, 18),
                    "Select a plain mesh (max 4096 vertices).",
                    MUTE,
                    false,
                );
            }
            for (i, label) in [
                sculpt::AXES[studio.sculpt.axis],
                studio.sculpt.radius_label(),
                "LOD 75%",
                "UV atlas",
            ]
            .into_iter()
            .enumerate()
            {
                c.button(panel.sculpt_action(i), label, false, true);
            }
        }
        Tab::Library => {
            c.label(
                rect(r.x + 10, r.y + 67, r.w - 20, 18),
                "PRIMITIVES  /  drag a tile onto the ground",
                MUTE,
                true,
            );
            for asset in Asset::ALL {
                c.button(panel.asset(asset), asset.label(), false, true);
            }
            c.label(
                rect(r.x + 10, r.y + 175, r.w - 20, 18),
                "Drop a local GLB to import, JSON to open.",
                MUTE,
                false,
            );
            c.label(
                rect(r.x + 10, r.y + 195, r.w - 20, 18),
                "Esc cancels. Undo removes one placement.",
                MUTE,
                false,
            );
            if studio.dragging_asset() {
                if let Some((x, y)) = studio.drag_marker() {
                    c.fill(rect(x.saturating_sub(5), y, 11, 1), TEAL);
                    c.fill(rect(x, y.saturating_sub(5), 1, 11), TEAL);
                }
            }
        }
    }
    c.fill(rect(r.x + 10, r.y + 217, r.w - 20, 1), BORDER);
    c.label(
        rect(r.x + 10, r.y + 223, r.w - 20, 18),
        &state.status.text,
        if state.status.error { RED } else { MUTE },
        false,
    );
}

#[cfg(test)]
mod header_tests {
    use super::*;
    #[test]
    fn four_header_hitboxes_fit_at_minimum_and_preserve_original_controls() {
        // 310px client, no sidebar: 286px panel is the minimum admitted.
        for (extent, width) in [((310, 400), 286), ((1280, 760), 440)] {
            let l = Layout::new(extent, 2);
            let p = l.studio_panel().unwrap();
            assert_eq!(p.body.w, width);
            let mut end = p.body.x + 30;
            for slot in 0..4 {
                let b = p.extra_tab(slot);
                assert!(b.x >= end && b.x + b.w <= p.close().x && b.w >= 48);
                assert!(b.y + b.h <= p.tab(Tab::Agent).y);
                end = b.x + b.w;
            }
            assert_eq!(p.tab(Tab::Agent).y, p.body.y + 33);
            assert_eq!(p.slider(0).y, p.body.y + 89);
            assert_eq!(p.asset(Asset::Box).y, p.body.y + 92);
            assert_eq!(p.body.h, 248);
        }
        assert!(Layout::new((309, 400), 0).studio_panel().is_none());
    }
}

fn tab_text(tab: Tab, target: Rect) -> &'static str {
    if target.w < 54 {
        match tab {
            Tab::Scene => "Tree",
            Tab::Sculpt => "Brush",
            Tab::Motion => "Pose",
            _ => tab.label(),
        }
    } else {
        tab.label()
    }
}

#[cfg(test)]
mod combined_tab_tests {
    use super::*;
    #[test]
    fn old_row_and_four_header_targets_remain_distinct_and_readable_at_all_widths() {
        for w in 286..=440 {
            let r = rect(21, 64, w, 248);
            let panel = StudioPanel { body: r };
            let u = (w - 60) / 3;
            for (i, t) in [Tab::Agent, Tab::Material, Tab::Library]
                .into_iter()
                .enumerate()
            {
                assert_eq!(panel.tab(t), rect(r.x + 10 + i * u, r.y + 33, u - 4, 26));
            }
            for (i, t) in [Tab::Scene, Tab::Provider, Tab::Sculpt, Tab::Motion]
                .into_iter()
                .enumerate()
            {
                assert_eq!(panel.tab(t), panel.extra_tab(i));
            }
            for (i, tab) in Tab::ALL.into_iter().enumerate() {
                let target = panel.tab(tab);
                assert!(
                    r.has((target.x, target.y))
                        && r.has((target.x + target.w - 1, target.y + target.h - 1))
                );
                let overlaps = |other: Rect| {
                    target.x < other.x + other.w
                        && other.x < target.x + target.w
                        && target.y < other.y + other.h
                        && other.y < target.y + target.h
                };
                assert!(!overlaps(panel.close()));
                assert!(Tab::ALL[i + 1..]
                    .iter()
                    .all(|other| !overlaps(panel.tab(*other))));
                let label = tab_text(tab, target);
                let advance: usize = label
                    .bytes()
                    .map(|b| usize::from(GLYPHS[usize::from(b - 32) * STRIDE]))
                    .sum();
                assert!(advance <= target.w - 10, "clipped label {label} at {w}");
            }
        }
    }
}
