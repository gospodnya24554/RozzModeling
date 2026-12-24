//! Hit geometry is shared by the software and GPU-composited editor chrome.
use super::super::*;
use super::{Studio, StudioPanel};
use rozz_motion::Kind;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(in super::super::super) enum MotionAction {
    Clip,
    Limb,
    Key,
    Delete,
    Move,
    Previous,
    Next,
    Time(u16),
    Axis(usize, f32),
    Toggle(Kind),
}
impl StudioPanel {
    fn motion_cell(&self, col: usize, total: usize, dy: usize, height: usize) -> Rect {
        let r = self.body;
        let unit = (r.w - 20) / total;
        rect(r.x + 10 + unit * col, r.y + dy, unit - 3, height)
    }
    pub(in super::super::super) fn motion_hit(&self, p: (usize, usize)) -> Option<MotionAction> {
        for (i, act) in [
            MotionAction::Clip,
            MotionAction::Limb,
            MotionAction::Key,
            MotionAction::Move,
            MotionAction::Delete,
        ]
        .into_iter()
        .enumerate()
        {
            if self.motion_cell(i, 5, 91, 23).has(p) {
                return Some(act);
            }
        }
        let full = self.motion_cell(0, 1, 118, 22);
        if rect(full.x, full.y, 23, full.h).has(p) {
            return Some(MotionAction::Previous);
        }
        if rect(full.x + full.w - 23, full.y, 23, full.h).has(p) {
            return Some(MotionAction::Next);
        }
        let time = rect(full.x + 26, full.y, full.w - 52, full.h);
        let fraction = |r: Rect| (p.0.saturating_sub(r.x) as f32 / (r.w - 1) as f32).clamp(0., 1.);
        if time.has(p) {
            return Some(MotionAction::Time((fraction(time) * 999.).round() as u16));
        }
        for i in 0..3 {
            let r = self.motion_cell(i, 3, 147, 22);
            if r.has(p) {
                return Some(MotionAction::Axis(i, 2. * fraction(r) - 1.));
            }
        }
        for (i, k) in Kind::ALL.into_iter().enumerate() {
            if self.motion_cell(i, 3, 180, 22).has(p) {
                return Some(MotionAction::Toggle(k));
            }
        }
        None
    }
}
pub(super) fn paint(
    c: &mut Canvas<'_>,
    panel: &StudioPanel,
    studio: &Studio,
    doc: &Document,
    state: &State,
) {
    let draft = &studio.motion;
    let Some(o) = doc.scene.objects.get(state.selected).filter(|o| {
        matches!(o.geometry, crate::scene::Geometry::Human { .. })
            && doc.preview.active_actor() == Some(o.id.as_str())
    }) else {
        let r = panel.body;
        c.label(
            rect(r.x + 9, r.y + 100, r.w - 18, 40),
            "Select a Human in the hierarchy.",
            MUTE,
            false,
        );
        return;
    };
    let layer = o.geometry.motion_layer();
    for (i, s) in [draft.clip.label(), draft.limb.label(), "Key", "Move", "Del"]
        .into_iter()
        .enumerate()
    {
        c.button(panel.motion_cell(i, 5, 91, 23), s, i == 2, true);
    }
    let full = panel.motion_cell(0, 1, 118, 22);
    c.button(rect(full.x, full.y, 23, full.h), "<", false, true);
    c.button(
        rect(full.x + full.w - 23, full.y, 23, full.h),
        ">",
        false,
        true,
    );
    let time = rect(full.x + 26, full.y, full.w - 52, full.h);
    c.frame(time, BORDER, PANEL);
    let at = |tick: u16| time.x + ((time.w - 1) * usize::from(tick) + 499) / 999;
    if let Some(t) = layer.and_then(|l| l.tracks.iter().find(|t| t.limb == draft.limb)) {
        for k in &t.keys {
            c.fill(rect(at(k.tick), time.y + time.h - 5, 1, 4), AMBER);
        }
    }
    c.fill(rect(at(draft.tick), time.y + 1, 1, time.h - 2), TEAL);
    c.label(
        rect(time.x + 4, time.y + 2, time.w - 7, 17),
        &format!(
            "Tick {:03} / key {}",
            draft.tick,
            draft
                .selected_key
                .map_or_else(|| "-".into(), |t| format!("{t:03}"))
        ),
        TEXT,
        false,
    );
    for (i, axis) in ["X", "Y", "Z"].into_iter().enumerate() {
        let r = panel.motion_cell(i, 3, 147, 22);
        let value = draft.target[i];
        c.frame(r, BORDER, PANEL);
        let x = r.x + (((r.w - 1) as f32) * (value + 1.) * 0.5).round() as usize;
        c.fill(rect(x, r.y + 1, 1, r.h - 2), TEAL);
        c.label(
            rect(r.x + 4, r.y + 2, r.w - 7, 17),
            &format!("{axis} {value:+.2}"),
            TEXT,
            false,
        );
    }
    for (i, k) in Kind::ALL.into_iter().enumerate() {
        c.button(
            panel.motion_cell(i, 3, 180, 22),
            k.label(),
            super::super::super::studio::motion::active(layer, k),
            true,
        );
    }
}
