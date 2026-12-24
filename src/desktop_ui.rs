//! Software-drawn editor chrome. No platform fonts, widget toolkit or hidden event loop.
#[path = "desktop_ui_studio.rs"]
mod studio_chrome;
use super::{
    add::{AddDraft, DraftAxis, DraftField},
    clear_bend::Request as ClearRequest,
    model::{kind, Document, Field, MaterialProposal, YawState},
    preview::{StockTopSample, StockTopState, StockTopView},
    stock_loop::StockTransportAction,
};
use crate::{
    rig::{HeldStockTopPose, StockTopLoop},
    scene::{Camera, Object},
};
use glam::Vec3;
pub(super) use studio_chrome::motion::MotionAction;

const BG: u32 = 0x0c1422;
const PANEL: u32 = 0x121e2e;
const RAISED: u32 = 0x1a2b3e;
const BORDER: u32 = 0x2b4054;
const MUTE: u32 = 0x9bb4ca;
const TEXT: u32 = 0xe7f3fc;
const TEAL: u32 = 0x5fe6cc;
const AMBER: u32 = 0xf6c76a;
const RED: u32 = 0xff9c95;
const INK: u32 = 0x072c30;

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(super) struct Rect {
    pub(super) x: usize,
    pub(super) y: usize,
    pub(super) w: usize,
    pub(super) h: usize,
}
impl Rect {
    #[cfg(test)]
    pub(super) fn center(self) -> (usize, usize) {
        (self.x + self.w / 2, self.y + self.h / 2)
    }
    pub(super) fn has(self, (x, y): (usize, usize)) -> bool {
        x >= self.x && x < self.x + self.w && y >= self.y && y < self.y + self.h
    }
}
const fn rect(x: usize, y: usize, w: usize, h: usize) -> Rect {
    Rect { x, y, w, h }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TopSwatch {
    Ocean,
    Clay,
    Moss,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StockTopChrome {
    pub(super) native: (usize, usize),
    pub(super) owner: usize,
    pub(super) revision: (u64, u64),
    pub(super) buttons: [(Rect, TopSwatch); 3],
    pub(super) held: Option<StockTopPoseChrome>,
    pub(super) transport: Option<StockTransportChrome>,
}

impl StockTopChrome {
    pub(super) fn tint_only(mut self) -> Self {
        self.held = None;
        self.transport = None;
        self
    }

    pub(super) fn require_held_raster(mut self, displayed: Option<StockTopView>) -> Self {
        self.held = self.held.filter(|h| Some(h.view) == displayed);
        self.transport = self.transport.filter(|t| Some(t.state.raster) == displayed);
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StockTopPoseChrome {
    pub(super) view: StockTopView,
    pub(super) buttons: [(Rect, HeldStockTopPose); 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StockTransportChrome {
    pub(super) state: StockTopState,
    pub(super) buttons: [(Rect, StockTransportAction); 3],
}

impl StockTransportChrome {
    pub(super) fn stable_controls(self, previous: Self) -> bool {
        self.state.lifetime == previous.state.lifetime
            && self.state.transport == previous.state.transport
            && self.buttons == previous.buttons
    }

    pub(super) fn enabled(self, action: StockTransportAction) -> bool {
        match action {
            StockTransportAction::Play(kind) => self.state.transport.clip != Some(kind),
            StockTransportAction::Pause => self.state.transport.clip.is_some(),
        }
    }

    fn label(self) -> String {
        match self.state.raster.sample {
            StockTopSample::Bind => "Stock playback / Bind".to_owned(),
            StockTopSample::Key(key) => format!(
                "{} {} key {}",
                if self.state.transport.clip.is_some() {
                    "Playing"
                } else {
                    "Paused"
                },
                stock_loop_name(key.loop_kind()),
                key.index(),
            ),
        }
    }
}

pub(super) fn stock_loop_name(kind: StockTopLoop) -> &'static str {
    match kind {
        StockTopLoop::Walk => "Walk",
        StockTopLoop::Run => "Run",
    }
}

fn transport_text(action: StockTransportAction) -> &'static str {
    match action {
        StockTransportAction::Play(StockTopLoop::Walk) => "Play Walk",
        StockTransportAction::Play(StockTopLoop::Run) => "Play Run",
        StockTransportAction::Pause => "Pause",
    }
}

pub(super) fn stock_top_pose_label(pose: HeldStockTopPose) -> &'static str {
    match pose {
        HeldStockTopPose::Bind => "Bind",
        HeldStockTopPose::Walk40 => "Walk key 40",
        HeldStockTopPose::Run45 => "Run key 45",
    }
}

impl TopSwatch {
    const ALL: [Self; 3] = [Self::Ocean, Self::Clay, Self::Moss];

    pub(super) fn color(self) -> Vec3 {
        match self {
            Self::Ocean => Vec3::new(0.055, 0.19, 0.26),
            Self::Clay => Vec3::new(0.34, 0.08, 0.047),
            Self::Moss => Vec3::new(0.13, 0.25, 0.077),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Action {
    Studio,
    Undo,
    Redo,
    Reset,
    Capture,
    Quality,
    ProposeMaterial,
    ApplyMaterial,
    RejectMaterial,
    Help,
    Save,
    SaveCopy,
    Previous,
    Next,
    Select(usize),
    Number(Field),
    StockTopColor(TopSwatch),
    StockTopPose(HeldStockTopPose),
    StockTransport(StockTransportAction),
    PickBendAnchor,
    BeginStaticBendAdd,
    SetDraftAxis(DraftAxis),
    FocusDraftNumber(DraftField),
    CommitStaticBendAdd,
    CancelStaticBendAdd,
    BeginBendClear,
    ConfirmBendClear,
    KeepBend,
    ClearBaseColor,
    Step(Field, i8),
    Cancel,
    Discard,
    SaveClose,
    AddBox,
    AddSphere,
    Duplicate,
    Delete,
}

pub(super) struct Label {
    pub(super) text: String,
    pub(super) error: bool,
}
impl Default for Label {
    fn default() -> Self {
        Self {
            text: "Select an object, then edit its properties.".into(),
            error: false,
        }
    }
}

enum NumberOwner {
    Bend(String, String),
    Yaw(String, YawState),
}

pub(super) struct Number {
    pub(super) field: Field,
    pub(super) text: String,
    pub(super) replace: bool,
    owner: Option<NumberOwner>,
}
impl Number {
    pub(super) fn new(field: Field, value: f32) -> Self {
        Self {
            field,
            text: value.to_string(),
            replace: true,
            owner: None,
        }
    }
    pub(super) fn for_object(mut self, object: &Object) -> Self {
        self.owner = match self.field {
            Field::BendAngle => object
                .geometry
                .point_bend()
                .map(|b| NumberOwner::Bend(object.id.clone(), b.id.clone())),
            Field::Yaw => YawState::of(object).map(|yaw| NumberOwner::Yaw(object.id.clone(), yaw)),
            _ => None,
        };
        self
    }
    pub(super) fn matches_owner(&self, object: Option<&Object>) -> bool {
        match (self.owner.as_ref(), object) {
            (Some(NumberOwner::Bend(actor, controller)), Some(object)) => {
                self.field == Field::BendAngle
                    && actor == &object.id
                    && object
                        .geometry
                        .point_bend()
                        .is_some_and(|bend| &bend.id == controller)
            }
            (Some(NumberOwner::Yaw(actor, yaw)), Some(object)) => {
                self.field == Field::Yaw
                    && actor == &object.id
                    && YawState::of(object) == Some(*yaw)
            }
            _ => !self.field.confirms_on_enter(),
        }
    }
    pub(super) fn insert(&mut self, ch: u8) -> bool {
        if !matches!(ch, b'0'..=b'9' | b'+' | b'-' | b'.' | b'e' | b'E')
            || self.text.len() >= 22 && !self.replace
        {
            return false;
        }
        if self.replace {
            self.text.clear();
            self.replace = false;
        }
        self.text.push(char::from(ch));
        true
    }
    pub(super) fn backspace(&mut self) {
        if self.replace {
            self.text.clear();
            self.replace = false;
        } else {
            self.text.pop();
        }
    }
}

#[derive(Default)]
pub(super) struct State {
    pub(super) selected: usize,
    pub(super) selection_epoch: u64,
    pub(super) offset: usize,
    pub(super) number: Option<Number>,
    pub(super) help: bool,
    pub(super) quality: Option<QualityCard>,
    pub(super) material_proposal: Option<MaterialProposal>,
    pub(super) clear_bend: Option<ClearRequest>,
    pub(super) static_add_input: bool,
    pub(super) add_draft: Option<AddDraft>,
    pub(super) close: bool,
    pub(super) status: Label,
    pub(super) studio: Option<super::studio::Studio>,
    pub(super) provider: super::provider::Provider,
    pub(super) bridge_active: bool,
}

impl State {
    pub(super) fn monitor_allowed(&self) -> bool {
        self.preview_enabled() && self.material_proposal.is_none()
    }
    pub(super) fn bridge_editable(&self) -> bool {
        self.base_idle()
            && self.material_proposal.is_none()
            && self
                .studio
                .as_ref()
                .is_none_or(super::studio::Studio::passive)
    }
    pub(super) fn preview_enabled(&self) -> bool {
        self.studio.is_none() && self.base_idle()
    }
    fn base_idle(&self) -> bool {
        !self.help
            && !self.close
            && self.quality.is_none()
            && self.number.is_none()
            && self.clear_bend.is_none()
            && self.add_draft.is_none()
    }
}

/// Keep a small display snapshot only. In particular, never retain the
/// diagnostic JSON for each mesh or recompute the audit on animation frames.
pub(super) struct QualityCard {
    pub(super) caption: String,
    progress: f64,
    color: u32,
    rows: [String; 6],
}
impl QualityCard {
    pub(super) fn new(report: &serde_json::Value) -> Self {
        let r = &report["rating"];
        let s = &report["summary"];
        let status = report["status"].as_str().unwrap_or("unknown");
        let percent = r["percent"].as_f64();
        let score = match percent {
            None => "n/a".to_string(),
            Some(p) if (99.995..100.).contains(&p) || (p > 0. && p < 0.005) => format!("{p:.4}%"),
            Some(p) => format!("{p:.2}%"),
        };
        let mut reversed = 0;
        let mut normals = 0;
        let mut materials = 0;
        if let Some(meshes) = report["meshes"].as_array() {
            for mesh in meshes {
                reversed += mesh["faces"]["fully_reversed_normals"]
                    .as_u64()
                    .unwrap_or_default();
                normals += mesh["bad_normals"].as_u64().unwrap_or_default();
                materials += usize::from(mesh["material_valid"] == false);
            }
        }
        let caption = format!(
            "Triangle checks: {score}  /  {}/{} passed  /  {status}",
            r["passed_triangles"], report["triangles"]
        );
        let color = match status {
            "clean" => TEAL,
            "review" => AMBER,
            _ => RED,
        };
        Self {
            caption,
            progress: percent.unwrap_or_default() / 100.,
            color,
            rows: [
                format!(
                    "Meshes: {}   /   Review: {}   /   Invalid: {}",
                    report["mesh_count"], s["review_meshes"], s["invalid_meshes"]
                ),
                format!(
                    "Vertices: {}   /   Failed triangles: {}",
                    report["vertices"], r["failed_triangles"]
                ),
                format!(
                    "Degenerate: {}   /   Slivers: {}   /   Duplicates: {}",
                    s["degenerate_faces"], s["sliver_faces"], s["duplicate_welded_faces"]
                ),
                format!(
                    "Nonmanifold: {}   /   Winding: {}   /   Split fans: {}",
                    s["welded_nonmanifold_edges"], s["welded_inconsistent_winding_edges"], s["welded_split_vertex_fans"]
                ),
                format!("Bad normals: {normals}   /   Reversed: {reversed}   /   Bad materials: {materials}"),
                "Tests geometry, normals and materials, not appearance.".to_string(),
            ],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum PreviewAction {
    Play,
    Clip,
    Seek(f32),
    Terrain,
}

#[derive(Clone, Copy)]
pub(super) struct Timeline {
    pub(super) name: &'static str,
    pub(super) playing: bool,
    pub(super) seconds: f32,
    pub(super) duration: f32,
}

pub(super) struct AddControls {
    pub(super) dialog: Rect,
    axes: [Rect; 3],
    fields: [Rect; 2],
    cancel: Rect,
    apply: Rect,
}

pub(super) struct Layout {
    width: usize,
    height: usize,
    footer_y: usize,
    side: usize,
    top: usize,
    list_y: usize,
    inspector_y: usize,
    pub(super) rows: usize,
    pub(super) viewport: Rect,
    timeline: Option<Rect>,
    terrain: bool,
    stock_top: Option<(usize, Vec3, (u64, u64))>,
    stock_top_state: Option<StockTopState>,
    base_color_clear: bool,
}

impl Layout {
    pub(super) fn shows_base_color_owner(&self, state: &State, native: (usize, usize)) -> bool {
        (self.width, self.height) == native
            && self.side >= 220
            && state.static_add_input
            && state.preview_enabled()
            && state
                .selected
                .checked_sub(state.offset)
                .is_some_and(|row| row < self.rows)
    }

    pub(super) fn new((w, h): (u32, u32), objects: usize) -> Self {
        let (w, h) = (w as usize, h as usize);
        let top = 58.min(h / 3);
        let footer_y = h.saturating_sub(32).max(top);
        let side = if w >= 720 && h >= 470 {
            276
        } else if w >= 460 && h >= 470 {
            220
        } else {
            0
        };
        let list_y = top + 79;
        let max_rows = (footer_y.saturating_sub(list_y + 292) / 32).clamp(1, 6);
        let rows = max_rows.min(objects);
        let inspector_y = list_y + 32 * rows + 8;
        Self {
            width: w,
            height: h,
            footer_y,
            side,
            top,
            list_y,
            inspector_y,
            rows,
            timeline: None,
            terrain: false,
            stock_top: None,
            stock_top_state: None,
            base_color_clear: false,
            viewport: rect(
                side + usize::from(side > 0),
                top,
                w.saturating_sub(side + usize::from(side > 0)),
                footer_y.saturating_sub(top),
            ),
        }
    }
    pub(super) fn with_previews(mut self, animation: bool, terrain: bool) -> Self {
        if animation && self.viewport.w >= 320 && self.viewport.h >= 112 {
            self.viewport.h -= 45;
            self.timeline = Some(rect(
                self.viewport.x,
                self.viewport.y + self.viewport.h,
                self.viewport.w,
                45,
            ));
        }
        self.terrain = terrain;
        self
    }

    pub(super) fn with_base_color_clear(mut self, enabled: bool) -> Self {
        self.base_color_clear = enabled;
        self
    }

    pub(super) fn clear_base_color_button(
        &self,
        state: &State,
        object: Option<&Object>,
    ) -> Option<Rect> {
        if !self.base_color_clear
            || !self.shows_base_color_owner(state, (self.width, self.height))
            || !super::model::base_color_clear_candidate(object?)
        {
            return None;
        }
        let r = rect(self.side - 120, self.inspector_y + 3, 112, 22);
        (r.y + r.h <= self.footer_y).then_some(r)
    }

    pub(super) fn with_stock_top(
        mut self,
        top: Option<(usize, Vec3)>,
        state: Option<StockTopState>,
        revision: (u64, u64),
    ) -> Self {
        self.stock_top = top.map(|(owner, color)| (owner, color, revision));
        self.stock_top_state = state;
        self
    }
    pub(super) fn stock_top_chrome(
        &self,
        state: &State,
        native: (usize, usize),
    ) -> Option<StockTopChrome> {
        if (self.width, self.height) != native {
            return None;
        }
        let (owner, _, revision) = self.stock_top?;
        Some(StockTopChrome {
            native,
            owner,
            revision,
            buttons: self.stock_top_swatches(state)?,
            held: self.held_stock_controls(state),
            transport: self.stock_transport(state),
        })
    }
    pub(super) fn stock_top_swatches(&self, state: &State) -> Option<[(Rect, TopSwatch); 3]> {
        let (owner, _, _) = self.stock_top?;
        let last = self.property(8).2;
        let y = last.y + last.h + 8;
        if !state.static_add_input
            || owner != state.selected
            || self.side < 220
            || y + 24 > self.footer_y
            || state.number.is_some()
            || state.close
            || state.help
            || state.quality.is_some()
            || state.clear_bend.is_some()
            || state.add_draft.is_some()
        {
            return None;
        }
        Some(std::array::from_fn(|i| {
            (rect(109 + 33 * i, y, 26, 24), TopSwatch::ALL[i])
        }))
    }

    fn stock_top_poses(&self, state: &State) -> Option<StockTopPoseChrome> {
        let view = self.stock_top_state?.raster;
        let [first, ..] = self.stock_top_swatches(state)?;
        let y = first.0.y + first.0.h + 30;
        // A full label must fit; leave existing tint controls available at
        // shorter heights/narrower widths without enacting invisible actions.
        (self.side >= 272 && y + 24 <= self.footer_y).then_some(StockTopPoseChrome {
            view,
            buttons: [
                (rect(14, y, 52, 24), HeldStockTopPose::Bind),
                (rect(74, y, 92, 24), HeldStockTopPose::Walk40),
                (rect(174, y, 84, 24), HeldStockTopPose::Run45),
            ],
        })
    }

    fn held_stock_controls(&self, state: &State) -> Option<StockTopPoseChrome> {
        self.stock_top_state
            .filter(|context| context.transport.clip.is_none())?;
        self.stock_top_poses(state)
    }

    fn stock_transport(&self, ui_state: &State) -> Option<StockTransportChrome> {
        let state = self.stock_top_state?;
        let held = self.stock_top_poses(ui_state)?;
        let first = held.buttons[0].0;
        let y = first.y + first.h + 30;
        (y + 24 <= self.footer_y).then_some(StockTransportChrome {
            state,
            buttons: [
                (
                    rect(14, y, 80, 24),
                    StockTransportAction::Play(StockTopLoop::Walk),
                ),
                (
                    rect(102, y, 80, 24),
                    StockTransportAction::Play(StockTopLoop::Run),
                ),
                (rect(190, y, 76, 24), StockTransportAction::Pause),
            ],
        })
    }

    fn timeline_regions(&self) -> Option<(Rect, Rect, Rect)> {
        let r = self.timeline?;
        let play = rect(r.x + 10, r.y + 7, 65, 29);
        let clip = rect(r.x + 83, r.y + 7, 112, 29);
        let track = rect(r.x + 208, r.y + 6, r.w.saturating_sub(308), 32);
        Some((play, clip, track))
    }

    fn terrain_control(&self) -> Option<Rect> {
        let v = self.viewport;
        (self.terrain && v.w >= 300 && v.h >= 76).then(|| rect(v.x + v.w - 142, v.y + 14, 128, 25))
    }

    pub(super) fn preview_hit(&self, (x, y): (usize, usize)) -> Option<PreviewAction> {
        if self.terrain_control().is_some_and(|r| r.has((x, y))) {
            return Some(PreviewAction::Terrain);
        }
        let (play, clip, track) = self.timeline_regions()?;
        if play.has((x, y)) {
            Some(PreviewAction::Play)
        } else if clip.has((x, y)) {
            Some(PreviewAction::Clip)
        } else if track.has((x, y)) {
            Some(PreviewAction::Seek(self.seek_at(x)?))
        } else {
            None
        }
    }

    pub(super) fn seek_at(&self, x: usize) -> Option<f32> {
        let (_, _, track) = self.timeline_regions()?;
        Some(x.saturating_sub(track.x).min(track.w) as f32 / track.w.max(1) as f32)
    }

    pub(super) fn in_list(&self, (x, y): (usize, usize)) -> bool {
        self.side > 0 && x < self.side && (self.top..self.inspector_y).contains(&y)
    }
    fn list_row(&self, n: usize) -> Rect {
        rect(12, self.list_y + n * 32, self.side.saturating_sub(24), 29)
    }
    fn object_tools(&self) -> impl Iterator<Item = (Rect, Action, &'static str)> {
        let step = self.side.saturating_sub(25) / 4;
        let y = self.top + 51;
        let compact = self.side < 240;
        [
            (Action::AddBox, "+ Box"),
            (Action::AddSphere, if compact { "Ball" } else { "Sphere" }),
            (Action::Duplicate, "Clone"),
            (Action::Delete, "Del"),
        ]
        .into_iter()
        .enumerate()
        .map(move |(i, (a, t))| (rect(12 + i * step, y, step.saturating_sub(3), 23), a, t))
    }
    fn page(&self, next: bool) -> Rect {
        rect(
            self.side.saturating_sub(if next { 36 } else { 64 }),
            self.top + 17,
            23,
            22,
        )
    }
    fn property(&self, index: usize) -> (Rect, Rect, Rect) {
        let w = self.side.saturating_sub(171);
        let y = self.inspector_y + 44 + index * 24 + usize::from(index >= 3) * 20;
        (
            rect(108, y, 24, 21),
            rect(133, y, w, 21),
            rect(self.side.saturating_sub(36), y, 24, 21),
        )
    }
    fn anchor_button(&self, object: Option<&Object>) -> Option<Rect> {
        let geometry = &object?.geometry;
        if geometry.point_bend().is_none() && geometry.static_point_bend().is_none() {
            return None;
        }
        let last = self.property(8).2;
        let r = rect(12, last.y + last.h + 8, self.side.saturating_sub(24), 24);
        (self.side > 0 && r.y + r.h <= self.footer_y).then_some(r)
    }
    fn static_add_button(&self, state: &State, object: Option<&Object>) -> Option<Rect> {
        if !state.static_add_input || !object?.can_add_static_bend() {
            return None;
        }
        let last = self.property(8).2;
        let r = rect(12, last.y + last.h + 8, self.side.saturating_sub(24), 24);
        (self.side > 0 && r.y + r.h <= self.footer_y).then_some(r)
    }
    fn static_clear_button(&self, object: Option<&Object>) -> Option<Rect> {
        let object = object?;
        object.geometry.static_point_bend()?;
        let anchor = self.anchor_button(Some(object))?;
        let r = rect(anchor.x, anchor.y + anchor.h + 5, anchor.w, anchor.h);
        (r.y + r.h <= self.footer_y).then_some(r)
    }
    fn properties<'a>(
        &'a self,
        object: Option<&'a Object>,
    ) -> impl DoubleEndedIterator<Item = (Field, f32, (Rect, Rect, Rect))> + 'a {
        Field::ALL
            .into_iter()
            .enumerate()
            .filter_map(move |(i, field)| {
                let value = field.get(object?)?;
                // Exactly one optional row: a bend on a human or yaw on a static mesh.
                let rects = self.property(i - usize::from(field == Field::Yaw));
                (self.side > 0 && rects.2.y + rects.2.h <= self.footer_y)
                    .then_some((field, value, rects))
            })
    }
    pub(super) fn shows_property(&self, object: Option<&Object>, field: Field) -> bool {
        self.properties(object).any(|row| row.0 == field)
    }
    pub(super) fn tab_field(
        &self,
        object: Option<&Object>,
        from: Option<Field>,
        reverse: bool,
    ) -> Option<Field> {
        fn cycle(mut fields: impl Iterator<Item = Field>, from: Option<Field>) -> Option<Field> {
            let first = fields.next()?;
            let Some(from) = from else {
                return Some(first);
            };
            if first != from {
                for field in fields.by_ref() {
                    if field == from {
                        break;
                    }
                }
            }
            fields.next().or(Some(first))
        }

        let fields = self.properties(object).map(|row| row.0);
        if reverse {
            cycle(fields.rev(), from)
        } else {
            cycle(fields, from)
        }
    }
    pub(super) fn shows_proposal_selection(&self, state: &State) -> bool {
        self.proposal_panel().is_some()
            && self.side > 0
            && state
                .selected
                .checked_sub(state.offset)
                .is_some_and(|row| row < self.rows)
    }
    fn proposal_panel_for(&self, state: &State) -> Option<Rect> {
        self.proposal_panel()
            .filter(|_| state.material_proposal.is_some())
    }
    pub(super) fn viewport_body_at(&self, pos: (usize, usize), state: &State) -> bool {
        self.viewport.has(pos) && !self.proposal_panel_for(state).is_some_and(|r| r.has(pos))
    }
    pub(super) fn monitor_panel(&self) -> Option<Rect> {
        let vp = self.viewport;
        let width = vp.w.saturating_sub(26).min(320);
        (width >= 200 && vp.h >= 180).then(|| rect(vp.x + 13, vp.y + vp.h - 109, width, 96))
    }
    fn proposal_panel(&self) -> Option<Rect> {
        let vp = self.viewport;
        let width = vp.w.saturating_sub(26).min(410);
        (width >= 210 && vp.h >= 150).then(|| rect(vp.x + 13, vp.y + vp.h - 94, width, 80))
    }
    fn proposal_buttons(&self, r: Rect) -> [(Rect, Action, &'static str); 2] {
        let width = (r.w - 24) / 2;
        [
            (
                rect(r.x + 8, r.y + 48, width, 26),
                Action::ApplyMaterial,
                "Apply / F6",
            ),
            (
                rect(r.x + 16 + width, r.y + 48, width, 26),
                Action::RejectMaterial,
                "Reject / Esc",
            ),
        ]
    }
    fn tools(&self) -> impl Iterator<Item = (Rect, Action, &'static str)> + '_ {
        let layout = [
            (95, Action::Studio, "Studio / F2"),
            (108, Action::ProposeMaterial, "Propose / F3"),
            (62, Action::Undo, "Undo"),
            (62, Action::Redo, "Redo"),
            (61, Action::Reset, "Reset"),
            (55, Action::Capture, "PNG"),
            (86, Action::Quality, "Quality / Q"),
            (55, Action::Help, "Help"),
            (76, Action::Save, "Save"),
        ];
        let mut right = self.width.saturating_sub(12);
        layout
            .into_iter()
            .rev()
            .map(move |(w, action, label)| {
                let x = right.saturating_sub(w);
                right = x.saturating_sub(6);
                (
                    rect(x, 11, w, 34.min(self.top.saturating_sub(12))),
                    action,
                    label,
                )
            })
            .filter(|(r, _, _)| {
                r.x >= if self.width >= 720 { 245 } else { 120 } && r.x + r.w <= self.width
            })
    }
    fn dialog(&self, close: bool) -> Rect {
        let w = self.width.saturating_sub(20).min(485);
        let h = self
            .height
            .saturating_sub(10)
            .min(if close { 170 } else { 310 });
        rect((self.width - w) / 2, (self.height - h) / 2, w, h)
    }
    fn modal_buttons(&self, close: bool) -> [(Rect, Action, &'static str); 3] {
        let r = self.dialog(close);
        let w = r.w.saturating_sub(36) / 3;
        let y = r.y + r.h.saturating_sub(43);
        if close {
            [
                (rect(r.x + 10, y, w, 32), Action::Cancel, "Keep editing"),
                (
                    rect(r.x + 16 + w, y, w, 32),
                    Action::Discard,
                    "Discard / close",
                ),
                (
                    rect(r.x + 22 + 2 * w, y, w, 32),
                    Action::SaveClose,
                    "Save / close",
                ),
            ]
        } else {
            [
                (rect(r.x + 10, y, w, 32), Action::SaveCopy, "Save as copy"),
                (rect(r.x + 16 + w, y, w, 32), Action::Reset, "Reset view"),
                (rect(r.x + 22 + 2 * w, y, w, 32), Action::Cancel, "Done"),
            ]
        }
    }
    pub(super) fn add_bend_controls(&self) -> Option<AddControls> {
        let d = self.dialog(false);
        if d.w < 340 || d.h < 275 {
            return None;
        }
        let buttons_y = d.y + d.h - 43;
        let width = (d.w - 30) / 2;
        Some(AddControls {
            dialog: d,
            axes: [0, 1, 2].map(|i| rect(d.x + 116 + i * 47, d.y + 100, 40, 27)),
            fields: [143, 180].map(|y| rect(d.x + 156, d.y + y, d.w - 172, 26)),
            cancel: rect(d.x + 10, buttons_y, width, 32),
            apply: rect(d.x + d.w - width - 10, buttons_y, width, 32),
        })
    }

    pub(super) fn clear_bend_dialog(&self) -> Option<Rect> {
        let dialog = self.dialog(true);
        (dialog.w >= 240 && dialog.h >= 155).then_some(dialog)
    }
    pub(super) fn clear_bend_buttons(&self) -> Option<[(Rect, Action, &'static str); 2]> {
        let d = self.clear_bend_dialog()?;
        let y = d.y + d.h - 43;
        let w = (d.w - 30) / 2;
        Some([
            (rect(d.x + 10, y, w, 32), Action::KeepBend, "Keep bend"),
            (
                rect(d.x + d.w - w - 10, y, w, 32),
                Action::ConfirmBendClear,
                "Clear bend",
            ),
        ])
    }
    pub(super) fn hit(
        &self,
        pos: (usize, usize),
        state: &State,
        objects: &[Object],
    ) -> Option<Action> {
        if state.studio.is_some() {
            return None;
        }
        let count = objects.len();
        if state.clear_bend.is_some() {
            return self
                .clear_bend_buttons()?
                .into_iter()
                .find_map(|(r, a, _)| r.has(pos).then_some(a));
        }
        if let Some(draft) = state.add_draft.as_ref().filter(|_| state.static_add_input) {
            let controls = self.add_bend_controls()?;
            if controls.cancel.has(pos) {
                return Some(Action::CancelStaticBendAdd);
            }
            if controls.apply.has(pos) && draft.complete() {
                return Some(Action::CommitStaticBendAdd);
            }
            return DraftAxis::ALL
                .into_iter()
                .zip(controls.axes)
                .find_map(|(axis, r)| r.has(pos).then_some(Action::SetDraftAxis(axis)))
                .or_else(|| {
                    DraftField::ALL
                        .into_iter()
                        .zip(controls.fields)
                        .find_map(|(field, r)| {
                            r.has(pos).then_some(Action::FocusDraftNumber(field))
                        })
                });
        }
        if state.quality.is_some() {
            let (button, cancel, _) = self.modal_buttons(false)[2];
            return button.has(pos).then_some(cancel);
        }
        if state.close || state.help {
            return self
                .modal_buttons(state.close)
                .into_iter()
                .find_map(|(r, a, _)| r.has(pos).then_some(a));
        }
        if let Some(panel) = self.proposal_panel_for(state).filter(|r| r.has(pos)) {
            return self
                .proposal_buttons(panel)
                .into_iter()
                .find_map(|(r, a, _)| r.has(pos).then_some(a));
        }
        self.tools()
            .find_map(|(r, a, _)| r.has(pos).then_some(a))
            .or_else(|| {
                if self.side == 0 || pos.0 >= self.side {
                    return None;
                }
                if count > self.rows && self.page(false).has(pos) {
                    return Some(Action::Previous);
                }
                if count > self.rows && self.page(true).has(pos) {
                    return Some(Action::Next);
                }
                if let Some(action) = self.object_tools().find_map(|(r, a, _)| {
                    (r.has(pos)
                        && (state.selected < count
                            || matches!(a, Action::AddBox | Action::AddSphere)))
                    .then_some(a)
                }) {
                    return Some(action);
                }
                for j in 0..self.rows {
                    if state.offset + j < count && self.list_row(j).has(pos) {
                        return Some(Action::Select(state.offset + j));
                    }
                }
                if let Some(swatch) = self
                    .stock_top_swatches(state)
                    .and_then(|buttons| buttons.into_iter().find(|(r, _)| r.has(pos)))
                {
                    return Some(Action::StockTopColor(swatch.1));
                }
                if let Some((_, pose)) = self
                    .held_stock_controls(state)
                    .and_then(|held| held.buttons.into_iter().find(|(r, _)| r.has(pos)))
                {
                    return Some(Action::StockTopPose(pose));
                }
                if let Some((_, action)) = self.stock_transport(state).and_then(|tools| {
                    tools
                        .buttons
                        .into_iter()
                        .find(|(r, action)| r.has(pos) && tools.enabled(*action))
                }) {
                    return Some(Action::StockTransport(action));
                }
                if state.number.is_none()
                    && self
                        .static_clear_button(objects.get(state.selected))
                        .is_some_and(|r| r.has(pos))
                {
                    return Some(Action::BeginBendClear);
                }
                if state.number.is_none()
                    && self
                        .static_add_button(state, objects.get(state.selected))
                        .is_some_and(|r| r.has(pos))
                {
                    return Some(Action::BeginStaticBendAdd);
                }
                if self
                    .anchor_button(objects.get(state.selected))
                    .is_some_and(|r| r.has(pos))
                {
                    return Some(Action::PickBendAnchor);
                }
                if self
                    .clear_base_color_button(state, objects.get(state.selected))
                    .is_some_and(|r| r.has(pos))
                {
                    return Some(Action::ClearBaseColor);
                }
                for (field, _, (less, value, more)) in self.properties(objects.get(state.selected))
                {
                    if less.has(pos) {
                        return Some(Action::Step(field, -1));
                    }
                    if more.has(pos) {
                        return Some(Action::Step(field, 1));
                    }
                    if value.has(pos) {
                        return Some(Action::Number(field));
                    }
                }
                None
            })
    }
}

fn x_step(width: usize, raster_width: usize) -> u64 {
    ((raster_width as u64) << 24) / width as u64
}

pub(super) fn viewport_pixel(
    viewport: Rect,
    (w, h): (u32, u32),
    point: (usize, usize),
) -> Option<(usize, usize)> {
    if w == 0 || h == 0 || !viewport.has(point) {
        return None;
    }
    let (x, y) = (point.0 - viewport.x, point.1 - viewport.y);
    let width = w as usize;
    let sx = if viewport.w == width {
        x
    } else {
        ((x as u64 * x_step(viewport.w, width)) >> 24) as usize
    };
    Some((sx, y * h as usize / viewport.h))
}

const GLYPHS: &[u8] = include_bytes!("desktop_glyphs.bin");
const NGLYPHS: usize = 95 + 96;
const STRIDE: usize = 181;
const PIXEL_W: usize = 18;
const PIXEL_H: usize = 20;

struct Canvas<'a> {
    data: &'a mut [u32],
    width: usize,
    height: usize,
}

#[cfg(test)]
mod initial_bg_stores {
    use std::cell::Cell;

    thread_local! {
        static STORES: Cell<Option<(bool, usize)>> = const { Cell::new(None) };
    }

    pub(super) fn count(paint: impl FnOnce()) -> usize {
        STORES.with(|s| assert!(s.replace(Some((false, 0))).is_none()));
        paint();
        STORES.with(|s| {
            let (active, written) = s.take().unwrap();
            assert!(!active);
            written
        })
    }

    pub(super) fn begin(active: bool) {
        STORES.with(|s| {
            if let Some((_, written)) = s.get() {
                s.set(Some((active, written)));
            }
        });
    }

    pub(super) fn observe_fill(elements: usize) {
        STORES.with(|s| {
            if let Some((true, written)) = s.get() {
                s.set(Some((true, written + elements)));
            }
        });
    }
}

impl Canvas<'_> {
    fn fill(&mut self, r: Rect, color: u32) {
        let x1 = (r.x + r.w).min(self.width);
        if r.x >= x1 {
            return;
        }
        for y in r.y..(r.y + r.h).min(self.height) {
            let row = &mut self.data[y * self.width + r.x..y * self.width + x1];
            row.fill(color);
            #[cfg(test)]
            initial_bg_stores::observe_fill(row.len());
        }
    }
    fn frame(&mut self, r: Rect, border: u32, fill: u32) {
        self.fill(r, border);
        if r.w > 2 && r.h > 2 {
            self.fill(rect(r.x + 1, r.y + 1, r.w - 2, r.h - 2), fill);
        }
    }
    fn label(&mut self, r: Rect, text: &str, color: u32, bold: bool) {
        let left = r.x;
        let end = (r.x + r.w).min(self.width);
        let mut x = left;
        let atlas = usize::from(bold) * NGLYPHS;
        for ch in text.chars() {
            let idx = match ch as u32 {
                32..=126 => ch as usize - 32,
                0x400..=0x45f => 95 + ch as usize - 0x400,
                _ => 31,
            };
            let glyph = (atlas + idx) * STRIDE;
            let advance = GLYPHS[glyph] as usize;
            if x + advance > end {
                break;
            }
            let w = PIXEL_W.min(end - x).min(advance + 2);
            for gy in 0..PIXEL_H.min(r.h).min(self.height.saturating_sub(r.y)) {
                let start = (r.y + gy) * self.width + x;
                for gx in 0..w {
                    let i = gy * PIXEL_W + gx;
                    let p = GLYPHS[glyph + 1 + i / 2];
                    let alpha = u32::from(if i & 1 == 0 { p >> 4 } else { p & 15 });
                    if alpha > 0 {
                        let dest = &mut self.data[start + gx];
                        *dest = blend(*dest, color, alpha);
                    }
                }
            }
            x += advance;
        }
    }
    fn button(&mut self, r: Rect, label: &str, accent: bool, enabled: bool) {
        let (stroke, fill, fore) = if accent && enabled {
            (TEAL, TEAL, INK)
        } else if enabled {
            (BORDER, RAISED, TEXT)
        } else {
            (PANEL, BG, MUTE)
        };
        self.frame(r, stroke, fill);
        self.label(
            rect(
                r.x + 6,
                r.y + r.h.saturating_sub(18) / 2,
                r.w.saturating_sub(10),
                18,
            ),
            label,
            fore,
            false,
        );
    }
    fn preview_size(r: Rect, frame_len: usize, (w, h): (u32, u32)) -> Option<(usize, usize)> {
        let (w, h) = (w as usize, h as usize);
        (w != 0 && h != 0 && r.w != 0 && r.h != 0 && w.checked_mul(h) == Some(frame_len))
            .then_some((w, h))
    }

    fn initial_background(&mut self, covered: Option<Rect>) {
        // Only omit pixels the validated preview fully overwrites. Keep the
        // original full clear for missing source, clipping or invalid extents.
        let bounds = covered.and_then(|r| Some((r, r.x.checked_add(r.w)?, r.y.checked_add(r.h)?)));
        if let Some((r, right, bottom)) = bounds.filter(|&(_, right, bottom)| {
            right <= self.width
                && bottom <= self.height
                && self.width.checked_mul(self.height) == Some(self.data.len())
        }) {
            self.fill(rect(0, 0, self.width, r.y), BG);
            self.fill(rect(0, r.y, r.x, r.h), BG);
            self.fill(rect(right, r.y, self.width - right, r.h), BG);
            self.fill(rect(0, bottom, self.width, self.height - bottom), BG);
        } else {
            self.fill(rect(0, 0, self.width, self.height), BG);
        }
    }

    fn preview(&mut self, r: Rect, frame: &[u32], (fw, fh): (usize, usize)) {
        if fw == r.w {
            for y in 0..r.h {
                let src = (y * fh / r.h) * fw;
                let dst = (r.y + y) * self.width + r.x;
                self.data[dst..dst + r.w].copy_from_slice(&frame[src..src + fw]);
            }
        } else {
            // Fixed point x stepping avoids an integer divide per pixel.
            let step = x_step(r.w, fw);
            for y in 0..r.h {
                let src = (y * fh / r.h) * fw;
                let dst = (r.y + y) * self.width + r.x;
                let mut x = 0u64;
                for pixel in &mut self.data[dst..dst + r.w] {
                    *pixel = frame[src + (x >> 24) as usize];
                    x += step;
                }
            }
        }
    }
}

fn blend(dst: u32, src: u32, a: u32) -> u32 {
    let channel = |shift: u32| {
        ((((dst >> shift) & 255) * (15 - a) + ((src >> shift) & 255) * a + 7) / 15) << shift
    };
    channel(16) | channel(8) | channel(0)
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(super) const INDEXED_PREVIOUS: Rect = rect(8, 6, 94, 28);
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(super) const INDEXED_NEXT: Rect = rect(108, 6, 72, 28);
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(super) const INDEXED_CAPTURE: Rect = rect(188, 6, 104, 28);
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(super) const INDEXED_BAR_HEIGHT: usize = 40;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(super) fn paint_indexed_bar(
    strip: &mut [u32],
    width: usize,
    previous: bool,
    next: bool,
    status: &str,
    failed: bool,
    capture: Option<(&'static str, bool)>,
) {
    let mut c = Canvas {
        data: strip,
        width,
        height: INDEXED_BAR_HEIGHT,
    };
    c.fill(rect(0, 0, width, INDEXED_BAR_HEIGHT), PANEL);
    c.button(INDEXED_PREVIOUS, "Previous", false, previous);
    c.button(INDEXED_NEXT, "Next", false, next);
    let status_x = if let Some((label, enabled)) = capture {
        c.button(INDEXED_CAPTURE, label, false, enabled);
        304
    } else {
        194
    };
    c.label(
        rect(status_x, 11, width.saturating_sub(status_x + 8), 20),
        status,
        if failed { RED } else { TEXT },
        false,
    );
}
fn srgb(rgb: Vec3) -> u32 {
    let [r, g, b] = rgb
        .to_array()
        .map(|v| (255. * v.clamp(0., 1.).powf(1. / 2.2)).round() as u32);
    r << 16 | g << 8 | b
}

#[derive(Clone, Copy)]
pub(super) enum AnchorOverlay {
    Armed,
    Candidate((usize, usize)),
}

pub(super) struct Screen<'a> {
    pub(super) layout: &'a Layout,
    pub(super) state: &'a State,
    pub(super) doc: &'a Document,
    pub(super) camera: &'a Camera,
    pub(super) viewport: &'a [u32],
    pub(super) viewport_size: (u32, u32),
    pub(super) stats: &'a str,
    pub(super) animation: Option<Timeline>,
    pub(super) terrain_live: bool,
    pub(super) terrain_text: Option<&'a str>,
    pub(super) anchor_overlay: Option<AnchorOverlay>,
}

/// Last compositor pass, deliberately outside the renderer's RGB/depth buffers.
pub(super) fn paint_monitor(frame: &mut [u32], l: &Layout, readout: &super::hud::Readout) {
    let Some(r) = l.monitor_panel() else { return };
    let mut c = Canvas {
        data: frame,
        width: l.width,
        height: l.height,
    };
    c.frame(r, TEAL, BG);
    for (i, line) in [
        "Scene monitor / F4",
        &readout.memory,
        &readout.pace,
        &readout.detail,
    ]
    .into_iter()
    .enumerate()
    {
        c.label(
            rect(r.x + 8, r.y + 5 + i * 22, r.w - 16, 20),
            line,
            if i == 0 { TEAL } else { TEXT },
            i == 0,
        );
    }
}

pub(super) fn paint(frame: &mut [u32], screen: &Screen<'_>) {
    paint_body(frame, screen, false);
}

#[cfg(feature = "gpu")]
pub(super) fn paint_gpu(frame: &mut [u32], screen: &Screen<'_>) {
    paint_body(frame, screen, true);
}

fn paint_body(frame: &mut [u32], screen: &Screen<'_>, gpu_scene: bool) {
    let Screen {
        layout: l,
        state: s,
        doc,
        camera,
        viewport,
        viewport_size,
        stats,
        ..
    } = *screen;
    let mut c = Canvas {
        data: frame,
        width: l.width,
        height: l.height,
    };
    let w = l.width;
    let vp = l.viewport;
    let preview_size = Canvas::preview_size(vp, viewport.len(), viewport_size);
    #[cfg(test)]
    initial_bg_stores::begin(true);
    c.initial_background((gpu_scene || preview_size.is_some()).then_some(vp));
    #[cfg(test)]
    initial_bg_stores::begin(false);
    if gpu_scene {
        // Reserved high-byte tag: local UI colors remain opaque in the
        // GPU compositor, while this native scene rectangle is a hole.
        c.fill(vp, 0xff00_0000);
    } else if let Some(size) = preview_size {
        c.preview(vp, viewport, size);
    }
    c.fill(rect(0, 0, w, l.top), PANEL);
    c.fill(rect(0, l.top.saturating_sub(1), w, 1), BORDER);
    c.fill(rect(0, 13, 4, 30), TEAL);
    c.label(
        rect(14, 8, w.saturating_sub(14).min(220), 21),
        "RozzModeling",
        TEXT,
        true,
    );
    let project = doc
        .path()
        .and_then(|path| path.file_name())
        .map(|name| name.to_string_lossy());
    let name = project.as_deref().unwrap_or("Untitled scene");
    let project_text = if doc.dirty() {
        format!("Unsaved  /  {name}")
    } else if project.is_some() {
        format!("Saved  /  {name}")
    } else {
        name.to_owned()
    };
    c.label(
        rect(
            14,
            31,
            w.saturating_sub(14).min(if w >= 720 { 220 } else { 98 }),
            17,
        ),
        &project_text,
        if doc.dirty() { AMBER } else { MUTE },
        false,
    );
    for (r, a, label) in l.tools() {
        c.button(
            r,
            label,
            a == Action::Save,
            match a {
                Action::Undo => doc.can_undo(),
                Action::Redo => doc.can_redo(),
                _ => true,
            },
        );
    }

    let picking = screen.anchor_overlay.is_some();
    if !picking && vp.w > 160 && vp.h > 60 {
        c.frame(rect(vp.x + 13, vp.y + 14, 155, 24), BORDER, BG);
        c.label(
            rect(vp.x + 22, vp.y + 17, 137, 18),
            if gpu_scene {
                "PERSPECTIVE  /  GPU"
            } else {
                "PERSPECTIVE  /  CPU"
            },
            TEXT,
            false,
        );
    }
    if let Some(actor) = doc.preview.active_actor().filter(|_| !picking) {
        let reserved = if l.terrain_control().is_some() {
            160
        } else {
            13
        };
        let width = vp.w.saturating_sub(13 + reserved).min(260);
        if vp.h >= 89 && width >= 112 {
            let badge = rect(vp.x + 13, vp.y + 42, width, 24);
            c.frame(badge, BORDER, BG);
            let pending = doc.preview.actor_waits_for_terrain();
            let caption = if pending { "Waiting: " } else { "Actor: " };
            c.label(
                rect(badge.x + 9, badge.y + 3, badge.w - 18, 18),
                &format!("{caption}{actor}"),
                if pending { AMBER } else { TEAL },
                false,
            );
        }
    }
    let object = doc.scene.objects.get(s.selected);
    if l.side > 0 {
        c.fill(rect(0, l.top, l.side, l.footer_y - l.top), PANEL);
        c.fill(rect(l.side, l.top, 1, l.footer_y - l.top), BORDER);
        c.label(rect(14, l.top + 10, 116, 20), "Scene", TEXT, true);
        c.label(
            rect(15, l.top + 31, 126, 18),
            &format!("{} objects", doc.scene.objects.len()),
            MUTE,
            false,
        );
        if doc.scene.objects.len() > l.rows {
            c.button(l.page(false), "<", false, s.offset > 0);
            c.button(
                l.page(true),
                ">",
                false,
                s.offset + l.rows < doc.scene.objects.len(),
            );
        }
        for (r, a, t) in l.object_tools() {
            c.button(
                r,
                t,
                false,
                match a {
                    Action::Duplicate => object.is_some(),
                    Action::Delete => object.is_some() && doc.scene.objects.len() > 1,
                    _ => true,
                },
            );
        }
        for (row, obj) in doc
            .scene
            .objects
            .iter()
            .skip(s.offset)
            .take(l.rows)
            .enumerate()
        {
            let rr = l.list_row(row);
            let selected = s.selected == s.offset + row;
            c.frame(
                rr,
                if selected { TEAL } else { BORDER },
                if selected { 0x183e46 } else { RAISED },
            );
            c.fill(
                rect(rr.x + 8, rr.y + 8, 12, 12),
                srgb(obj.material.base_color),
            );
            c.label(
                rect(rr.x + 28, rr.y + 5, rr.w.saturating_sub(108), 18),
                &obj.id,
                TEXT,
                false,
            );
            c.label(
                rect(rr.x + rr.w.saturating_sub(77), rr.y + 5, 73, 18),
                kind(obj),
                MUTE,
                false,
            );
        }
        let y = l.inspector_y;
        let clear_color = l.clear_base_color_button(s, object).filter(|_| !picking);
        c.fill(rect(12, y, l.side.saturating_sub(24), 1), BORDER);
        c.label(
            rect(
                14,
                y + 6,
                clear_color.map_or(l.side.saturating_sub(28), |r| r.x - 15),
                20,
            ),
            "Inspector",
            TEXT,
            true,
        );
        if let Some(object) = object {
            if let Some(button) = clear_color {
                c.button(button, "Clear base PNG", false, true);
            }
            c.label(
                rect(14, y + 27, l.side.saturating_sub(28), 17),
                "POSITION  /  METRES",
                MUTE,
                false,
            );
            c.label(
                rect(14, y + 119, l.side.saturating_sub(28), 17),
                "MATERIAL  /  LINEAR RGB",
                MUTE,
                false,
            );
            for (field, value, (less, edit, more)) in l.properties(Some(object)) {
                c.label(rect(14, edit.y + 1, 90, 18), field.name(), TEXT, false);
                c.button(less, "-", false, true);
                c.button(more, "+", false, true);
                let number = s.number.as_ref().filter(|n| n.field == field);
                c.frame(edit, if number.is_some() { TEAL } else { BORDER }, BG);
                if let Some(n) = number {
                    c.label(
                        rect(edit.x + 5, edit.y + 2, edit.w.saturating_sub(8), 18),
                        &n.text,
                        TEAL,
                        false,
                    );
                } else {
                    c.label(
                        rect(edit.x + 5, edit.y + 2, edit.w.saturating_sub(8), 18),
                        &format!("{value:.3}"),
                        TEXT,
                        false,
                    );
                }
            }
            if let (Some(buttons), Some((_, current, _))) = (l.stock_top_swatches(s), l.stock_top) {
                c.label(
                    rect(14, buttons[0].0.y + 2, 90, 18),
                    "Top color",
                    TEXT,
                    false,
                );
                for (r, swatch) in buttons {
                    let color = swatch.color();
                    c.frame(r, if color == current { TEAL } else { BORDER }, srgb(color));
                }
            }
            if let Some(held) = l.stock_top_poses(s) {
                c.label(
                    rect(14, held.buttons[0].0.y - 22, 128, 18),
                    "Held pose",
                    TEXT,
                    false,
                );
                for (r, pose) in held.buttons {
                    c.button(
                        r,
                        stock_top_pose_label(pose),
                        Some(pose) == held.view.sample.held(),
                        l.held_stock_controls(s).is_some(),
                    );
                }
            }
            if let Some(transport) = l.stock_transport(s) {
                c.label(
                    rect(
                        14,
                        transport.buttons[0].0.y - 22,
                        l.side.saturating_sub(28),
                        18,
                    ),
                    &transport.label(),
                    TEXT,
                    false,
                );
                for (r, action) in transport.buttons {
                    c.button(r, transport_text(action), false, transport.enabled(action));
                }
            }
            let anchor_button = l.anchor_button(Some(object));
            if let Some(button) = anchor_button {
                c.button(
                    button,
                    if picking {
                        "Cancel anchor pick"
                    } else {
                        "Pick bend anchor"
                    },
                    picking,
                    s.number.is_none(),
                );
            }
            let static_add = l.static_add_button(s, Some(object));
            if let Some(button) = static_add {
                c.button(
                    button,
                    if picking {
                        "Cancel bend pick"
                    } else {
                        "Add local bend..."
                    },
                    picking,
                    s.number.is_none(),
                );
            }
            let static_clear = l.static_clear_button(Some(object));
            if let Some(button) = static_clear {
                c.button(
                    button,
                    "Clear static bend...",
                    false,
                    !picking && s.number.is_none(),
                );
            }
            let hint_y = static_clear.map_or_else(
                || {
                    y + if anchor_button.is_some() || static_add.is_some() {
                        338
                    } else {
                        300
                    }
                },
                |button| button.y + button.h + 29,
            );
            if l.footer_y > hint_y {
                c.label(
                    rect(14, l.footer_y - 25, l.side.saturating_sub(22), 18),
                    "Click a value to edit  /  Shift: fine step",
                    MUTE,
                    false,
                );
            }
            if let Some((x, y)) = pivot(object.position, camera, vp).filter(|_| !picking) {
                c.fill(rect(x - 8, y, 17, 2), TEAL);
                c.fill(rect(x, y - 8, 2, 17), TEAL);
            }
        } else {
            c.label(
                rect(14, y + 29, l.side.saturating_sub(28), 18),
                "No objects. Add a box or sphere.",
                MUTE,
                false,
            );
        }
    }

    if let Some(AnchorOverlay::Candidate((x, y))) = screen.anchor_overlay {
        if vp.has((x, y)) {
            let left = x.saturating_sub(4).max(vp.x);
            let right = (x + 5).min(vp.x + vp.w);
            let top = y.saturating_sub(4).max(vp.y);
            let bottom = (y + 5).min(vp.y + vp.h);
            c.fill(rect(left, y, right - left, 1), TEAL);
            c.fill(rect(x, top, 1, bottom - top), TEAL);
        }
    }
    paint_previews(&mut c, l, screen);
    c.fill(rect(0, l.footer_y, w, l.height - l.footer_y), PANEL);
    c.fill(rect(0, l.footer_y, w, 1), BORDER);
    let stats_space = if w >= 650 { (w * 55 / 100).min(590) } else { 0 };
    let status = if l.side == 0 && !s.status.error {
        "Enlarge the window for inspector  /  H: Help"
    } else {
        &s.status.text
    };
    c.label(
        rect(13, l.footer_y + 7, w.saturating_sub(stats_space + 20), 19),
        status,
        if s.status.error { RED } else { TEXT },
        false,
    );
    c.label(
        rect(
            w.saturating_sub(stats_space),
            l.footer_y + 7,
            stats_space.saturating_sub(6),
            19,
        ),
        stats,
        MUTE,
        false,
    );

    if let Some(studio) = &s.studio {
        studio_chrome::paint(&mut c, l, doc, s, studio);
    } else if s.help || s.close || s.quality.is_some() || s.clear_bend.is_some() {
        c.modal(l, s);
    } else if let Some(draft) = s.add_draft.as_ref().filter(|_| s.static_add_input) {
        c.add_bend_modal(l, draft);
    } else if !picking {
        if let (Some(proposal), Some(panel)) = (&s.material_proposal, l.proposal_panel()) {
            let current = l.shows_proposal_selection(s)
                && doc.material_proposal_is_current(proposal, s.selected, s.selection_epoch);
            c.frame(panel, if current { TEAL } else { AMBER }, BG);
            c.label(
                rect(panel.x + 8, panel.y + 6, panel.w - 16, 17),
                &format!("Local proposal: {}", proposal.object_id),
                TEXT,
                true,
            );
            c.label(
                rect(panel.x + 8, panel.y + 26, panel.w - 16, 17),
                &if current {
                    format!("Roughness: {:.3} -> {:.3}", proposal.before, proposal.after)
                } else {
                    "Stale. Press F3 to refresh.".into()
                },
                if current { TEXT } else { AMBER },
                false,
            );
            for (r, action, label) in l.proposal_buttons(panel) {
                // A stale Apply still dismisses the proposal with a clear
                // stale status, without writing the document or its history.
                c.button(r, label, action == Action::ApplyMaterial && current, true);
            }
        }
    }
}

fn paint_previews(c: &mut Canvas<'_>, l: &Layout, screen: &Screen<'_>) {
    if let Some(r) = l
        .terrain_control()
        .filter(|_| screen.anchor_overlay.is_none())
    {
        let enabled = screen.terrain_live;
        c.button(
            r,
            if enabled {
                "Live terrain / L"
            } else {
                "Stream terrain / L"
            },
            enabled,
            true,
        );
        if let Some(info) = screen.terrain_text.filter(|_| l.viewport.w >= 545) {
            let left = r.x.saturating_sub(340);
            c.frame(rect(left, r.y, 330, r.h), BORDER, BG);
            c.label(rect(left + 8, r.y + 4, 314, 18), info, TEAL, false);
        }
        if enabled {
            let hint = rect(r.x.saturating_sub(12), r.y + 29, 140, 22);
            c.frame(hint, BORDER, BG);
            c.label(
                rect(hint.x + 6, hint.y + 3, hint.w - 12, 18),
                "WASD / Shift: fast",
                TEXT,
                false,
            );
        }
    }
    if let (Some(info), Some(row), Some((play, clip, track))) =
        (screen.animation, l.timeline, l.timeline_regions())
    {
        c.fill(row, PANEL);
        c.fill(rect(row.x, row.y, row.w, 1), BORDER);
        c.button(
            play,
            if info.playing { "Pause" } else { "Play" },
            true,
            true,
        );
        c.button(clip, &format!("{}  >", info.name), false, true);
        let middle = track.y + track.h / 2;
        let progress = ((info.seconds / info.duration).clamp(0., 1.) * track.w as f32) as usize;
        c.fill(rect(track.x, middle - 2, track.w, 4), BORDER);
        c.fill(rect(track.x, middle - 2, progress, 4), TEAL);
        c.fill(
            rect(track.x + progress.saturating_sub(4), middle - 7, 8, 14),
            TEAL,
        );
        c.label(
            rect(row.x + row.w - 87, row.y + 12, 80, 18),
            &format!("{:.2} / {:.2}s", info.seconds, info.duration),
            TEXT,
            false,
        );
    }
}

impl Canvas<'_> {
    fn quality_card(&mut self, l: &Layout, d: Rect, card: &QualityCard) {
        let x = d.x + 16;
        let w = d.w.saturating_sub(32);
        let (done, _, text) = l.modal_buttons(false)[2];
        let fits = |y| d.y + y + 20 <= done.y;
        if fits(15) {
            self.label(
                rect(x, d.y + 15, w, 20),
                "Mesh quality  /  viewport snapshot",
                TEXT,
                true,
            );
        }
        if fits(48) {
            self.label(rect(x, d.y + 48, w, 20), &card.caption, card.color, false);
        }
        if fits(76) {
            self.fill(rect(x, d.y + 76, w, 5), BORDER);
            let filled = (w as f64 * card.progress).round() as usize;
            self.fill(rect(x, d.y + 76, filled, 5), card.color);
        }
        for (i, row) in card.rows.iter().enumerate() {
            let y = 97 + i * 27;
            if fits(y) {
                let color = if i + 1 == card.rows.len() { MUTE } else { TEXT };
                self.label(rect(x, d.y + y, w, 19), row, color, false);
            }
        }
        self.button(done, text, true, true);
    }

    fn add_bend_modal(&mut self, l: &Layout, draft: &AddDraft) {
        let Some(controls) = l.add_bend_controls() else {
            return;
        };
        let d = controls.dialog;
        self.frame(d, BORDER, PANEL);
        self.fill(rect(d.x, d.y, d.w, 3), TEAL);
        let row = |y| rect(d.x + 14, d.y + y, d.w - 28, 20);
        self.label(row(13), "Add local bend", TEXT, true);
        self.label(
            row(42),
            &format!("Mesh: {}   Controller: bend", draft.owner),
            TEXT,
            false,
        );
        let [x, y, z] = draft.anchor.to_array();
        self.label(
            row(68),
            &format!("Local point: {x:.4}, {y:.4}, {z:.4} m"),
            TEXT,
            false,
        );
        self.label(row(103), "Local axis", MUTE, false);
        for (axis, r) in DraftAxis::ALL.into_iter().zip(controls.axes) {
            self.button(r, axis.label(), draft.axis == Some(axis), true);
        }
        for (field, r) in DraftField::ALL.into_iter().zip(controls.fields) {
            self.label(row(r.y - d.y + 3), field.label(), MUTE, false);
            self.frame(
                r,
                if draft.focus == Some(field) {
                    TEAL
                } else {
                    BORDER
                },
                BG,
            );
            self.label(
                rect(r.x + 5, r.y + 3, r.w - 10, 20),
                draft.text(field),
                TEXT,
                false,
            );
        }
        self.label(
            row(219),
            "Confirm separately: Add bend or F10 alone.",
            MUTE,
            false,
        );
        self.button(controls.cancel, "Cancel", false, true);
        self.button(controls.apply, "Add bend / F10", true, draft.complete());
    }

    fn modal(&mut self, l: &Layout, s: &State) {
        let d = if s.clear_bend.is_some() {
            let Some(d) = l.clear_bend_dialog() else {
                return;
            };
            d
        } else {
            l.dialog(s.close)
        };
        self.frame(
            rect(
                d.x.saturating_sub(3),
                d.y.saturating_sub(3),
                d.w + 6,
                d.h + 6,
            ),
            BG,
            BG,
        );
        self.frame(d, BORDER, PANEL);
        self.fill(
            rect(d.x, d.y, d.w, 3),
            if s.close || s.clear_bend.is_some() {
                AMBER
            } else {
                TEAL
            },
        );
        if let Some(clear) = &s.clear_bend {
            let row = |y| rect(d.x + 15, d.y + y, d.w - 30, 19);
            self.label(row(13), "Clear the authored bend?", TEXT, true);
            self.label(
                row(45),
                &format!("{}: {}", clear.owner_label(), clear.actor),
                TEXT,
                false,
            );
            self.label(row(66), &format!("Bend: {}", clear.bend.id), AMBER, false);
            self.label(
                row(88),
                "Enter: clear / Esc: keep / Undo restores",
                MUTE,
                false,
            );
            for (button, action, text) in l.clear_bend_buttons().expect("visible dialog") {
                self.button(button, text, action == Action::KeepBend, true);
            }
            return;
        }
        if let Some(card) = &s.quality {
            self.quality_card(l, d, card);
            return;
        }
        let title = if s.close {
            "Close this project?"
        } else {
            "Controls & shortcuts"
        };
        self.label(
            rect(d.x + 15, d.y + 12, d.w.saturating_sub(30), 20),
            title,
            TEXT,
            true,
        );
        let lines: &[&str] = if s.close {
            if s.status.error {
                &[
                    &s.status.text,
                    "Keep editing, or use Save as copy from Help.",
                ]
            } else {
                &[
                    "This project has unsaved edits.",
                    "Save it or discard the changes to close.",
                ]
            }
        } else {
            &[
                "Left drag / arrows: orbit    Right or middle drag: pan",
                "Wheel or +/-: zoom    Space: spin    R: reset view",
                "Tab: edit    Enter: apply    Q: check mesh quality",
                "Shift-click - or +: fine step    Alt+Up/Down: select",
                "Ctrl+Z: Undo    Ctrl+Y: Redo    Ctrl+S: Save",
                "Ctrl+Shift+S: Save as copy    P: Save viewport PNG",
                "Ctrl+D: Clone    Delete: Remove    H: Help    Esc: Exit",
                "Human: T / [ ]   Terrain: L / WASD   Shift+F9: clear bend",
                #[cfg(not(all(feature = "gpu", any(windows, target_os = "linux"))))]
                "F3: Local proposal    F6: Apply    F4: Scene monitor",
                #[cfg(all(feature = "gpu", any(windows, target_os = "linux")))]
                "F3: Propose  F6: Apply  F4: Stats  F7: GI  F11: Sculpt copy",
            ]
        };
        for (i, line) in lines.iter().enumerate() {
            let y = d.y + 45 + i * if s.close { 27 } else { 24 };
            if y + 19 < d.y + d.h.saturating_sub(46) {
                self.label(
                    rect(d.x + 15, y, d.w.saturating_sub(30), 19),
                    line,
                    if s.close && s.status.error && i == 0 {
                        RED
                    } else {
                        TEXT
                    },
                    false,
                );
            }
        }
        for (r, a, text) in l.modal_buttons(s.close) {
            self.button(
                r,
                text,
                matches!(a, Action::SaveClose | Action::Cancel),
                true,
            );
        }
    }
}

fn pivot(p: Vec3, camera: &Camera, v: Rect) -> Option<(usize, usize)> {
    let forward = (camera.target - camera.eye).try_normalize()?;
    let reference = if forward.y.abs() > 0.99999 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let right = forward.cross(reference).normalize();
    let up = right.cross(forward);
    let delta = p - camera.eye;
    let z = delta.dot(forward);
    if z <= 0.02 || v.w < 20 || v.h < 20 {
        return None;
    }
    let focal = 0.5 * v.h as f32 / (0.5 * camera.fov_y_deg.to_radians()).tan();
    let x = 0.5 * v.w as f32 + focal * delta.dot(right) / z;
    let y = 0.5 * v.h as f32 - focal * delta.dot(up) / z;
    if !(10.0..v.w.saturating_sub(10) as f32).contains(&x)
        || !(10.0..v.h.saturating_sub(10) as f32).contains(&y)
    {
        return None;
    }
    Some((v.x + x as usize, v.y + y as usize))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::Scene;

    #[test]
    fn monitor_only_changes_its_rectangle_never_logical_pixels_depth_or_document() {
        use crate::render::Renderer;
        let doc = Document::new(Scene::demo(), None).unwrap();
        let original = doc.scene.clone();
        let state = State::default();
        let layout = Layout::new((721, 513), original.objects.len());
        let mut renderer = Renderer::new();
        renderer.enable_replay_phases();
        let raster = (143, 97);
        renderer
            .render(&doc.world, &original.camera, raster.0, raster.1)
            .unwrap();
        let raw_depth = || {
            renderer
                .replay_frame()
                .1
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        };
        let depth = raw_depth();
        assert_eq!(depth.len(), 143 * 97);
        assert!(depth.iter().any(|bits| *bits != 0));
        let rgb = renderer.pixels().to_vec();
        let screen = Screen {
            layout: &layout,
            state: &state,
            doc: &doc,
            camera: &doc.scene.camera,
            viewport: renderer.pixels(),
            viewport_size: raster,
            stats: "unchanged chrome",
            animation: None,
            terrain_live: false,
            terrain_text: None,
            anchor_overlay: None,
        };
        let mut frame = vec![0; layout.width * layout.height];
        paint(&mut frame, &screen);
        let plain = frame.clone();
        let r = layout.monitor_panel().unwrap();
        let readout = super::super::hud::Readout {
            memory: "Process RSS: 12.3 MiB".into(),
            pace: "Scene submissions: 22.7/s".into(),
            detail: "Worst gap: 100.0 ms    Total: 4".into(),
        };
        paint_monitor(&mut frame, &layout, &readout);
        let mut changed = 0;
        for (i, (a, b)) in frame.iter().zip(&plain).enumerate() {
            if a != b {
                assert!(r.has((i % layout.width, i / layout.width)));
                changed += 1;
            }
        }
        assert!(changed > r.w * r.h / 2);
        paint(&mut frame, &screen);
        assert_eq!(frame, plain);
        assert_eq!(renderer.pixels(), rgb);
        assert_eq!(raw_depth(), depth);
        assert_eq!(doc.scene, original);
        assert!(!doc.dirty() && !doc.can_undo() && !doc.can_redo());
    }

    #[test]
    fn bg_overwrite_count_and_real_cpu_compositor_pixels() {
        use crate::render::Renderer;
        use std::{
            fs::OpenOptions,
            io::{BufWriter, Write},
            path::PathBuf,
        };

        #[derive(PartialEq, Eq)]
        enum Mode {
            Plain,
            Anchor,
            Help,
            Timeline,
            Inset,
            BadLength,
            ZeroSource,
            HugeSource,
            ZeroRectangle,
            Clipped,
        }

        let make_doc = |text| Document::new(Scene::parse(text).unwrap(), None).unwrap();
        let island = make_doc(include_str!("../examples/island.scene.json"));
        let forest = make_doc(include_str!("../examples/dense-forest.scene.json"));
        let mut human = make_doc(include_str!("../examples/human.scene.json"));
        human
            .preview
            .pose(&mut human.world, crate::rig::Clip::Walk, 0.3);
        let tiny = (641, 481);
        // Explicit odd combinations exercise both Q24 directions and an
        // equal-width vertical resize. Fixture pixels are actual CPU renders.
        let inputs = [
            (
                "island-equal",
                &island,
                (1280, 760),
                (1003, 670),
                Mode::Plain,
            ),
            ("forest-up-odd", &forest, tiny, (137, 89), Mode::Anchor),
            (
                "forest-down-odd-help",
                &forest,
                (643, 483),
                (527, 465),
                Mode::Help,
            ),
            (
                "human-timeline",
                &human,
                (645, 485),
                (424, 211),
                Mode::Timeline,
            ),
            ("inset-valid", &island, tiny, (243, 117), Mode::Inset),
            ("bad-length", &island, tiny, (13, 11), Mode::BadLength),
            ("zero-source", &island, tiny, (13, 11), Mode::ZeroSource),
            ("huge-source", &island, tiny, (13, 11), Mode::HugeSource),
            (
                "zero-rectangle",
                &island,
                tiny,
                (13, 11),
                Mode::ZeroRectangle,
            ),
            ("clipped-legacy", &island, tiny, (9, 12), Mode::Clipped),
        ];
        let mut renderer = Renderer::new();
        let mut held = Vec::with_capacity(1280 * 760);
        let mut differences = Vec::new();
        let witness = std::env::var_os("ROZZ_BG_WITNESS_DIR").map(PathBuf::from);
        if let Some(dir) = &witness {
            assert!(dir.is_dir());
        }
        for (name, doc, (w, h), raster, mode) in inputs {
            let timeline = (mode == Mode::Timeline).then_some(Timeline {
                name: "Walk",
                playing: true,
                seconds: 0.3,
                duration: 1.2,
            });
            let mut layout = Layout::new((w, h), doc.scene.objects.len())
                .with_previews(timeline.is_some(), false);
            let (w, h) = (w as usize, h as usize);
            match mode {
                Mode::Inset => layout.viewport = rect(247, 90, 303, 211),
                Mode::ZeroRectangle => layout.viewport = rect(241, 80, 9, 0),
                // Legacy writes over a row edge here, but all indices remain
                // in the backing slice. This is a fallback-only test layout.
                Mode::Clipped => layout.viewport = rect(w - 4, 60, 9, 12),
                _ => {}
            }
            let vp = layout.viewport;
            let state = State {
                help: mode == Mode::Help,
                ..State::default()
            };
            let camera = doc.scene.camera;
            let rendered = renderer
                .render(&doc.world, &camera, raster.0, raster.1)
                .unwrap();
            assert_eq!(rendered.len(), (raster.0 * raster.1) as usize);
            let (viewport, viewport_size) = match mode {
                Mode::BadLength => (&rendered[..rendered.len() - 1], raster),
                Mode::ZeroSource => (rendered, (0, raster.1)),
                Mode::HugeSource if usize::BITS >= 64 => (rendered, (u32::MAX, u32::MAX)),
                Mode::HugeSource => continue, // Legacy multiplies usize; target is Windows/Linux x64.
                _ => (rendered, raster),
            };
            let screen = Screen {
                layout: &layout,
                state: &state,
                doc,
                camera: &camera,
                viewport,
                viewport_size,
                stats: "fixed witness chrome",
                animation: timeline,
                terrain_live: false,
                terrain_text: None,
                anchor_overlay: (mode == Mode::Anchor)
                    .then_some(AnchorOverlay::Candidate((vp.x + 20, vp.y + 65))),
            };
            let cover = match mode {
                Mode::Plain | Mode::Anchor | Mode::Help | Mode::Timeline | Mode::Inset => {
                    vp.w * vp.h
                }
                _ => 0,
            };
            let expected = w * h - cover;
            held.resize(w * h, 0xdead_beef);
            for (i, pixel) in held.iter_mut().enumerate() {
                *pixel = (i as u32).wrapping_mul(0x9e37_79b9) ^ 0xdead_beef;
            }
            let (ptr, capacity) = (held.as_ptr(), held.capacity());
            let observed = initial_bg_stores::count(|| paint(&mut held, &screen));
            assert_eq!((held.as_ptr(), held.capacity()), (ptr, capacity), "{name}");
            let first_paint = held.clone();
            held.fill(0xcafe_babe);
            let repeated = initial_bg_stores::count(|| paint(&mut held, &screen));
            assert_eq!(
                observed, repeated,
                "{name} write count changed with stale colors"
            );
            assert_eq!((held.as_ptr(), held.capacity()), (ptr, capacity), "{name}");
            assert!(held == first_paint, "{name} depends on stale content");
            if let Some(dir) = &witness {
                let mut out = BufWriter::new(
                    OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .open(dir.join(format!("{name}.u32le")))
                        .unwrap(),
                );
                for pixel in &held {
                    out.write_all(&pixel.to_le_bytes()).unwrap();
                }
                out.flush().unwrap();
            }
            println!(
                "ROZZ_BG_CASE {name} {w} {h} {} {} {observed} {expected}",
                vp.w, vp.h
            );
            if expected != observed {
                differences.push((name, observed, expected));
            }
        }
        assert!(
            differences.is_empty(),
            "first BG wrote redundant viewport pixels: {differences:?}"
        );
    }

    #[test]
    fn bg_overwrite_bad_destination_bounds_keep_full_clear() {
        let mut pixels = [0xdead_beef; 36];
        for (covered, slice_len) in [
            (rect(usize::MAX - 2, 1, 4, 2), 35),
            (rect(1, usize::MAX - 2, 2, 4), 35),
            (rect(1, 1, 2, 2), 36), // Legacy accepts spare slice cells and leaves the tail alone.
        ] {
            pixels.fill(0xdead_beef);
            let count = initial_bg_stores::count(|| {
                initial_bg_stores::begin(true);
                Canvas {
                    data: &mut pixels[..slice_len],
                    width: 7,
                    height: 5,
                }
                .initial_background(Some(covered));
                initial_bg_stores::begin(false);
            });
            assert_eq!(count, 35);
            assert_eq!(pixels[..35], [BG; 35]);
            assert_eq!(pixels[35], 0xdead_beef);
        }
    }

    #[test]
    fn anchor_pixel_matches_every_presented_adaptive_texel() {
        let viewport = rect(6, 3, 120, 100);
        let dims = (141, 110);
        let (w, h) = (96, 80);
        let source = (1..=w * h).collect::<Vec<u32>>();
        let mut pixels = vec![0; dims.0 * dims.1];
        Canvas {
            data: &mut pixels,
            width: dims.0,
            height: dims.1,
        }
        .preview(
            viewport,
            &source,
            Canvas::preview_size(viewport, source.len(), (w, h)).unwrap(),
        );
        for y in viewport.y..viewport.y + viewport.h {
            for x in viewport.x..viewport.x + viewport.w {
                let (i, j) = viewport_pixel(viewport, (w, h), (x, y)).unwrap();
                assert_eq!(source[j * w as usize + i], pixels[y * dims.0 + x]);
            }
        }
        assert_eq!(viewport_pixel(viewport, (w, h), (11, 3)), Some((3, 0)));
        assert_eq!(viewport_pixel(viewport, (w, h), (126, 3)), None);
        assert_eq!(viewport_pixel(viewport, (w, h), (6, 103)), None);
    }

    #[test]
    fn quality_panel_retains_rare_failures_instead_of_rounding_to_perfect() {
        let report = serde_json::json!({
            "rating": {"percent": 99.99626419, "passed_triangles": 26767, "failed_triangles": 1},
            "triangles": 26768, "status": "review", "summary": {"welded_split_vertex_fans": 4},
            "meshes": [{"faces": {"fully_reversed_normals": 1}, "bad_normals": 0, "material_valid":true}]
        });
        let card = QualityCard::new(&report);
        assert!(card.caption.contains("99.9963%"));
        assert!(card.rows.iter().any(|row| row.contains("Reversed: 1")));
        assert!(card.rows.iter().any(|row| row.contains("Split fans: 4")));
    }

    #[test]
    fn hierarchy_and_numeric_controls_have_separate_hit_targets() {
        let scene = Scene::parse(include_str!("../examples/human.scene.json")).unwrap();
        let objects = &scene.objects;
        let layout = Layout::new((1280, 760), objects.len());
        let state = State::default();
        assert_eq!(
            layout.hit((30, 140), &state, objects),
            Some(Action::Select(0))
        );
        assert_eq!(
            layout.hit((30, 172), &state, objects),
            Some(Action::Select(1))
        );
        let (decrement, value, increment) = layout.property(7);
        for (r, a) in [
            (decrement, Action::Step(Field::Metal, -1)),
            (value, Action::Number(Field::Metal)),
            (increment, Action::Step(Field::Metal, 1)),
        ] {
            assert_eq!(layout.hit((r.x + 1, r.y + 1), &state, objects), Some(a));
        }
        assert!(layout.viewport.has((420, 120)));
        assert_eq!(layout.hit((420, 120), &state, objects), None);
    }

    #[test]
    fn modal_does_not_leak_clicks_to_scene_controls() {
        let scene = Scene::parse(include_str!("../examples/human.scene.json")).unwrap();
        let objects = &scene.objects;
        let layout = Layout::new((1280, 760), objects.len());
        let state = State {
            close: true,
            ..Default::default()
        };
        assert_eq!(layout.hit((30, 140), &state, objects), None);
        let (save, _, _) = layout.modal_buttons(true)[2];
        assert_eq!(
            layout.hit((save.x + 1, save.y + 1), &state, objects),
            Some(Action::SaveClose)
        );
    }

    #[test]
    fn typing_replaces_initial_value_and_ignores_non_numeric_characters() {
        let mut n = Number::new(Field::X, -42.);
        for ch in b"12.bad5" {
            n.insert(*ch);
        }
        assert_eq!(n.text, "12.5");
        n.backspace();
        assert_eq!(n.text, "12.");
    }
    #[test]
    fn timeline_excludes_picking_from_the_3d_viewport() {
        let plain = Layout::new((1280, 760), 2);
        let timeline = Layout::new((1280, 760), 2).with_previews(true, true);
        assert_eq!(plain.viewport.h - timeline.viewport.h, 45);
        let (play, _, track) = timeline.timeline_regions().unwrap();
        assert_eq!(
            timeline.preview_hit((play.x + 1, play.y + 1)),
            Some(PreviewAction::Play)
        );
        assert!(!timeline.viewport.has((play.x + 1, play.y + 1)));
        assert_eq!(timeline.seek_at(usize::MAX), Some(1.0));
        assert_eq!(timeline.seek_at(track.x), Some(0.0));
        let t = timeline.terrain_control().unwrap();
        assert_eq!(
            timeline.preview_hit((t.x + 2, t.y + 2)),
            Some(PreviewAction::Terrain)
        );
    }
}
