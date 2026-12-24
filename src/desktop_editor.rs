//! Routes editor actions to the scene transaction layer.
use super::{
    model::{Document, Field},
    ui::{Action, Label, Layout, Number, QualityCard, State},
};
use crate::scene::Geometry;
use std::error::Error;

#[derive(Default)]
pub(super) struct Effects {
    pub(super) motion_cursor: Option<(crate::rig::Clip, u16)>,
    pub(super) chrome: bool,
    pub(super) world: bool,
    pub(super) paint: bool,
    pub(super) pose_target: bool,
    pub(super) stock_transport: bool,
    pub(super) reset: bool,
    pub(super) capture: bool,
    pub(super) exit: bool,
}

pub(super) struct Editor {
    pub(super) doc: Document,
    pub(super) state: State,
}
impl Editor {
    pub(super) fn new(doc: Document) -> Self {
        Self {
            doc,
            state: State::default(),
        }
    }
    pub(super) fn status(&mut self, text: impl Into<String>, error: bool) {
        self.state.status = Label {
            text: text.into(),
            error,
        };
    }
    fn error(&mut self, error: Box<dyn Error>) {
        self.status(error.to_string(), true);
    }
    pub(super) fn layout(&self, extent: (u32, u32)) -> Layout {
        Layout::new(extent, self.doc.scene.objects.len())
            .with_previews(
                self.doc.preview.has_character(),
                self.doc.preview.terrain_available,
            )
            .with_base_color_clear(
                self.doc.base_color_stamp().is_some() && !self.doc.preview.has_character(),
            )
            .with_stock_top(
                self.doc.stock_top_controls(),
                self.doc.preview.stock_top_state(),
                self.doc.view_revision(),
            )
    }
    pub(super) fn set_selected(&mut self, row: usize) {
        if self.state.selected != row {
            self.state.selected = row;
            self.state.selection_epoch = self
                .state
                .selection_epoch
                .checked_add(1)
                .expect("editor selection epoch exhausted");
        }
    }
    pub(super) fn ensure_selected(&mut self, layout: &Layout) {
        let count = self.doc.scene.objects.len();
        if count == 0 {
            self.set_selected(0);
            self.state.offset = 0;
            self.state.number = None;
            return;
        }
        let selected = self.state.selected.min(count - 1);
        self.set_selected(selected);
        // Add/redo uses the layout from before that action, which may have
        // had no rows. Treat the new selection as the first visible row.
        let rows = layout.rows.max(1);
        self.state.offset = self
            .state
            .offset
            .clamp((selected + 1).saturating_sub(rows), selected)
            .min(count.saturating_sub(rows));
        if self.state.number.as_ref().is_some_and(|number| {
            number.field.confirms_on_enter()
                && !layout.shows_property(self.doc.scene.objects.get(selected), number.field)
        }) {
            let number = self.state.number.take().unwrap();
            let status = if number.field == Field::Yaw {
                "Yaw draft discarded: its inspector row is hidden."
            } else {
                "Bend angle draft discarded: its inspector row is hidden."
            };
            self.status(status, false);
        }
    }
    pub(super) fn scroll(&mut self, value: i32, rows: usize) -> bool {
        let former = self.state.offset;
        self.state.offset = self
            .state
            .offset
            .saturating_add_signed(value as isize)
            .min(self.doc.scene.objects.len().saturating_sub(rows));
        self.state.offset != former
    }

    pub(super) fn commit_on_blur(&mut self, effects: &mut Effects) -> bool {
        if let Some(number) = self
            .state
            .number
            .as_ref()
            .filter(|n| n.field.confirms_on_enter())
        {
            effects.chrome = true;
            let message = if number.field == Field::Yaw {
                "Press Enter to apply Yaw, or Esc to cancel."
            } else {
                "Press Enter to apply the bend angle, or Esc to cancel."
            };
            self.status(message, false);
            return false;
        }
        self.commit(effects)
    }
    pub(super) fn commit(&mut self, effects: &mut Effects) -> bool {
        let Some(number) = self.state.number.take() else {
            return true;
        };
        effects.chrome = true;
        if !number.matches_owner(self.doc.scene.objects.get(self.state.selected)) {
            let message = if number.field == Field::Yaw {
                "The mesh or its yaw changed. Open Yaw again."
            } else {
                "The bend owner changed. Open its angle again."
            };
            self.status(message, true);
            return false;
        }
        if self.state.selected >= self.doc.scene.objects.len() {
            return true;
        }
        let parsed = match number.text.parse::<f32>() {
            Ok(value) => value,
            Err(_) => {
                self.state.number = Some(number);
                self.status("Enter a number, then press Enter (or Esc to cancel).", true);
                return false;
            }
        };
        match self.doc.edit(self.state.selected, number.field, parsed) {
            Ok(changed) => {
                if changed {
                    self.status(format!("{} updated", number.field.name()), false);
                }
                effects.world |= changed;
                true
            }
            Err(e) => {
                self.state.number = Some(number);
                self.error(e);
                false
            }
        }
    }
    fn review_material(&mut self, action: Action, layout: &Layout, effects: &mut Effects) {
        if action == Action::RejectMaterial {
            if self.state.material_proposal.take().is_some() {
                self.status("Local proposal rejected. No changes made.", false);
            }
            return;
        }
        if !self.state.preview_enabled() {
            self.status(
                "Finish the current editor tool before reviewing a proposal.",
                true,
            );
            return;
        }
        let row = self.state.selected;
        let selection_epoch = self.state.selection_epoch;
        if action == Action::ProposeMaterial {
            if layout.shows_proposal_selection(&self.state) {
                if let Some(proposal) = self.doc.material_proposal(row, selection_epoch) {
                    self.status(
                        format!(
                            "Local proposal for {}: Roughness {:.3} -> {:.3} / F6 apply / Esc reject",
                            proposal.object_id, proposal.before, proposal.after
                        ),
                        false,
                    );
                    self.state.material_proposal = Some(proposal);
                    return;
                }
            }
            self.state.material_proposal = None;
            self.status(
                "Select a visible plain box or sphere in the static scene.",
                true,
            );
        } else {
            let Some(proposal) = self.state.material_proposal.take() else {
                self.status("No local proposal to apply. Press F3 to propose.", true);
                return;
            };
            if !layout.shows_proposal_selection(&self.state)
                || !self
                    .doc
                    .material_proposal_is_current(&proposal, row, selection_epoch)
            {
                self.status("Local proposal is stale. Press F3 to propose again.", true);
                return;
            }
            match self.doc.edit(row, Field::Roughness, proposal.after) {
                Ok(true) => {
                    effects.world = true;
                    self.status("Local proposal applied. Ctrl+Z to undo.", false);
                }
                Ok(false) => self.status("Local proposal made no change.", false),
                Err(error) => self.error(error),
            }
        }
    }

    pub(super) fn request_close(&mut self, effects: &mut Effects) {
        self.state.studio = None;
        self.state.material_proposal = None;
        self.state.clear_bend = None;
        self.state.add_draft = None;
        if self.state.number.take().is_some() {
            self.status("Unapplied number discarded", false);
        }
        if self.doc.dirty() {
            self.state.quality = None;
            self.state.close = true;
            self.state.help = false;
            self.status(
                "Save or discard unsaved project changes before closing.",
                false,
            );
            effects.chrome = true;
        } else {
            effects.exit = true;
        }
    }

    pub(super) fn action(&mut self, a: Action, fine: bool, layout: &Layout, effects: &mut Effects) {
        effects.chrome = true;
        if matches!(
            a,
            Action::ProposeMaterial | Action::ApplyMaterial | Action::RejectMaterial
        ) {
            // Review actions must not implicitly commit a numeric draft.
            self.review_material(a, layout, effects);
            return;
        }
        if matches!(
            a,
            Action::PickBendAnchor
                | Action::StockTopColor(_)
                | Action::StockTopPose(_)
                | Action::StockTransport(_)
                | Action::BeginStaticBendAdd
                | Action::SetDraftAxis(_)
                | Action::FocusDraftNumber(_)
                | Action::CommitStaticBendAdd
                | Action::CancelStaticBendAdd
                | Action::BeginBendClear
                | Action::ConfirmBendClear
                | Action::KeepBend
                | Action::ClearBaseColor
        ) {
            // The window dispatcher owns presentation-scoped tools.
            return;
        }
        // Do not implicitly edit a project to obtain a read-only snapshot.
        if a == Action::Quality && self.state.number.is_some() {
            self.status(
                "Apply or cancel the current value before checking quality.",
                false,
            );
            return;
        }
        let may_commit = !matches!(
            a,
            Action::Cancel
                | Action::Discard
                | Action::Undo
                | Action::Redo
                | Action::Previous
                | Action::Next
        );
        if may_commit && !self.commit_on_blur(effects) {
            return;
        }
        match a {
            Action::Cancel => {
                self.state.quality = None;
                self.state.close = false;
                self.state.help = false;
                self.state.number = None;
                self.status("Ready", false);
            }
            Action::Discard => effects.exit = true,
            Action::Previous | Action::Next => {
                self.scroll(if a == Action::Next { 1 } else { -1 }, layout.rows);
            }
            Action::Select(n) => {
                let Some(object) = self.doc.scene.objects.get(n) else {
                    return;
                };
                let id = object.id.clone();
                if matches!(
                    object.geometry,
                    Geometry::Human { .. } | Geometry::Creature(_)
                ) {
                    match self.doc.select_preview_actor(&id) {
                        Ok(changed) => effects.pose_target |= changed,
                        Err(error) => {
                            self.error(error);
                            return;
                        }
                    }
                }
                let status = format!("Selected {id}");
                self.set_selected(n);
                self.ensure_selected(layout);
                self.status(status, false);
            }
            Action::Number(field) => {
                let Some(object) = self.doc.scene.objects.get(self.state.selected) else {
                    return;
                };
                let Some(value) = field.get(object) else {
                    return;
                };
                let number = Number::new(field, value);
                self.state.number = Some(if field.confirms_on_enter() {
                    if !layout.shows_property(Some(object), field) {
                        return;
                    }
                    number.for_object(object)
                } else {
                    number
                });
                self.status("Type a number  /  Enter: apply  /  Esc: cancel", false);
            }
            Action::Step(field, direction) => {
                let Some(object) = self.doc.scene.objects.get(self.state.selected) else {
                    return;
                };
                let Some(current) = field.get(object) else {
                    return;
                };
                if field.confirms_on_enter() && !layout.shows_property(Some(object), field) {
                    return;
                }
                match self.doc.edit(
                    self.state.selected,
                    field,
                    field.step(current, direction as f32, fine),
                ) {
                    Ok(changed) => {
                        effects.world |= changed;
                        if changed {
                            self.status(format!("{} updated", field.name()), false);
                        }
                    }
                    Err(e) => self.error(e),
                }
            }
            Action::AddBox | Action::AddSphere | Action::Duplicate | Action::Delete => {
                let result = match a {
                    Action::Duplicate => self.doc.duplicate(self.state.selected),
                    Action::Delete => self.doc.delete(self.state.selected),
                    _ => self
                        .doc
                        .add_primitive(self.state.selected, a == Action::AddSphere),
                };
                match result {
                    Ok(index) => {
                        self.set_selected(index);
                        self.ensure_selected(layout);
                        effects.world = true;
                        self.status(
                            match a {
                                Action::AddBox => "Box added",
                                Action::AddSphere => "Sphere added",
                                Action::Duplicate => "Object cloned",
                                _ => "Object removed",
                            },
                            false,
                        );
                    }
                    Err(e) => self.error(e),
                }
            }
            Action::Undo | Action::Redo => {
                self.state.number = None;
                let old_camera = self.doc.scene.camera;
                let paint_only = self.doc.next_history_paint_only(a == Action::Undo);
                let result = if a == Action::Undo {
                    self.doc.undo()
                } else {
                    self.doc.redo()
                };
                match result {
                    Ok(changed) => {
                        effects.reset |= changed && self.doc.scene.camera != old_camera;
                        if paint_only {
                            effects.paint |= changed;
                        } else {
                            effects.world |= changed;
                        }
                        self.ensure_selected(layout);
                        self.status(
                            match (a, changed) {
                                (Action::Undo, true) => "Undid last edit",
                                (Action::Redo, true) => "Redid last edit",
                                (Action::Undo, false) => "Nothing to undo",
                                _ => "Nothing to redo",
                            },
                            false,
                        );
                    }
                    Err(e) => self.error(e),
                }
            }
            Action::Save | Action::SaveCopy | Action::SaveClose => {
                let result = if a == Action::SaveCopy {
                    self.doc.save_copy()
                } else {
                    self.doc.save()
                };
                match result {
                    Ok(path) => {
                        self.state.help = false;
                        self.status(format!("Saved {}", path.display()), false);
                        effects.exit = a == Action::SaveClose;
                    }
                    Err(e) => self.error(e),
                }
            }
            Action::Reset => {
                self.state.help = false;
                effects.reset = true;
                self.status("Restored scene camera", false);
            }
            Action::Quality => {
                let world = self.doc.preview.visible_world(&self.doc.world);
                match crate::quality::report(world) {
                    Ok(report) => {
                        let card = QualityCard::new(&report);
                        self.status(card.caption.clone(), false);
                        self.state.quality = Some(card);
                    }
                    Err(e) => self.error(Box::new(e)),
                }
            }
            Action::Studio
            | Action::PickBendAnchor
            | Action::StockTopColor(_)
            | Action::StockTopPose(_)
            | Action::StockTransport(_)
            | Action::BeginStaticBendAdd
            | Action::SetDraftAxis(_)
            | Action::FocusDraftNumber(_)
            | Action::CommitStaticBendAdd
            | Action::CancelStaticBendAdd
            | Action::BeginBendClear
            | Action::ConfirmBendClear
            | Action::KeepBend
            | Action::ClearBaseColor
            | Action::ProposeMaterial
            | Action::ApplyMaterial
            | Action::RejectMaterial => {} // Routed before generic actions.
            Action::Capture => effects.capture = true,
            Action::Help => self.state.help = !self.state.help,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{Geometry, Scene};

    #[test]
    fn native_bend_angle_hit_commits_an_existing_controller() {
        let mut scene = Scene::parse(include_str!("../examples/human.scene.json")).unwrap();
        scene
            .apply_json(include_str!("../examples/human-nose.commands.json"))
            .unwrap();
        let mut editor = Editor::new(Document::new(scene, None).unwrap());
        let layout = editor.layout((1280, 760));
        // The ordinary inspector layout, just below the eight stock properties.
        let action = layout
            .hit((150, 472), &editor.state, &editor.doc.scene.objects)
            .expect("missing angle hit on a direct human with an authored bend");
        assert!(matches!(action, Action::Number(_)));
        let mut effects = Effects::default();
        editor.action(action, false, &layout, &mut effects);
        let number = editor
            .state
            .number
            .as_mut()
            .expect("angle edit did not begin");
        for ch in b"-17" {
            assert!(number.insert(*ch));
        }
        assert_eq!(
            editor.doc.scene.objects[0]
                .geometry
                .point_bend()
                .unwrap()
                .angle_deg,
            -35.
        );
        assert!(editor.commit(&mut effects));
        assert!(effects.world);
        assert_eq!(
            editor.doc.scene.objects[0]
                .geometry
                .point_bend()
                .unwrap()
                .angle_deg,
            -17.
        );
    }

    fn cube_editor() -> Editor {
        let mut scene = Scene::demo();
        scene.objects.truncate(1);
        scene.objects[0].geometry = Geometry::Box {
            size: glam::Vec3::ONE,
        };
        Editor::new(Document::new(scene, None).unwrap())
    }

    #[test]
    fn empty_editor_add_undo_redo_and_no_selection_recovery() {
        use super::super::ui::{self, Screen};
        use crate::render::Renderer;

        let mut empty = Scene::demo();
        empty.objects.clear();
        empty.camera.target = glam::Vec3::ZERO;
        let saved = serde_json::to_string(&empty).unwrap();
        let reloaded = Scene::parse(&saved).unwrap();
        let mut editor = Editor::new(Document::new(reloaded, None).unwrap());
        assert!(editor.doc.world.meshes.is_empty());
        assert!(!editor.doc.preview.terrain_available && !editor.doc.preview.has_character());
        let extent = (1280, 760);
        let layout = editor.layout(extent);
        let mut renderer = Renderer::new();
        let camera = editor.doc.scene.camera;
        let viewport = renderer.render(&editor.doc.world, &camera, 64, 48).unwrap();
        let mut frame = vec![0xff11_2233; (extent.0 * extent.1) as usize];
        ui::paint(
            &mut frame,
            &Screen {
                layout: &layout,
                state: &editor.state,
                doc: &editor.doc,
                camera: &camera,
                viewport,
                viewport_size: (64, 48),
                stats: "",
                animation: None,
                terrain_live: false,
                terrain_text: None,
                anchor_overlay: None,
            },
        );
        assert!(frame.iter().all(|&pixel| pixel != 0xff11_2233));

        for action in [
            Action::Select(0),
            Action::Number(Field::X),
            Action::Duplicate,
            Action::Delete,
        ] {
            let mut effects = Effects::default();
            editor.action(action, false, &layout, &mut effects);
            assert!(!effects.world);
            assert!(editor.state.number.is_none());
        }
        assert!(!editor.doc.dirty());
        let add = layout.hit((30, 120), &editor.state, &editor.doc.scene.objects);
        assert_eq!(add, Some(Action::AddBox));
        let mut effects = Effects::default();
        editor.action(add.unwrap(), false, &layout, &mut effects);
        assert!(effects.world && editor.doc.dirty());
        assert_eq!(editor.doc.scene.objects[0].position, glam::Vec3::ZERO);
        assert_eq!(editor.doc.world.meshes.len(), 1);

        editor.action(
            Action::Undo,
            false,
            &editor.layout(extent),
            &mut Effects::default(),
        );
        assert_eq!(editor.doc.scene, empty);
        assert!(editor.doc.world.meshes.is_empty());
        assert!(!editor.doc.dirty());
        editor.action(
            Action::Redo,
            false,
            &editor.layout(extent),
            &mut Effects::default(),
        );
        assert_eq!(editor.doc.scene.objects[0].id, "box_1");
        assert_eq!(editor.doc.world.meshes.len(), 1);
    }

    #[test]
    fn quality_button_checks_visible_geometry_without_editing() {
        let mut editor = cube_editor();
        let layout = editor.layout((1280, 760));
        let button = layout
            .hit((1086, 23), &editor.state, &editor.doc.scene.objects)
            .unwrap();
        let mut effects = Effects::default();
        editor.action(button, false, &layout, &mut effects);
        assert!(editor
            .state
            .status
            .text
            .contains("Triangle checks: 100.00%"));
        assert!(editor.state.status.text.contains("12/12"));
        assert!(editor.state.status.text.contains("clean"));
        assert!(!editor.doc.dirty() && !effects.world && !effects.capture);
        assert_eq!(
            layout.hit((30, 120), &editor.state, &editor.doc.scene.objects),
            None
        );
        assert_eq!(
            layout.hit((789, 505), &editor.state, &editor.doc.scene.objects),
            Some(Action::Cancel)
        );
        editor.action(Action::Cancel, false, &layout, &mut effects);
        assert_eq!(
            layout.hit((30, 120), &editor.state, &editor.doc.scene.objects),
            Some(Action::AddBox)
        );
    }

    #[test]
    fn quality_reports_empty_and_invalid_meshes_without_false_perfect_score() {
        let mut editor = cube_editor();
        let layout = editor.layout((1280, 760));
        let button = layout
            .hit((1086, 23), &editor.state, &editor.doc.scene.objects)
            .unwrap();
        editor.doc.world.meshes[0].indices.clear();
        editor.action(button, false, &layout, &mut Effects::default());
        assert!(editor.state.status.text.contains("n/a"));
        assert!(editor.state.status.text.contains("invalid"));
    }
}

#[cfg(test)]
#[path = "desktop_bend_tests.rs"]
mod bend_tests;

#[cfg(test)]
#[path = "desktop_target_tests.rs"]
mod target_tests;

#[cfg(test)]
#[path = "desktop_yaw_tests.rs"]
mod yaw_tests;

#[cfg(test)]
#[path = "desktop_anchor_tests.rs"]
mod anchor_tests;

#[cfg(test)]
#[path = "desktop_static_anchor_tests.rs"]
mod static_anchor_tests;

#[cfg(test)]
#[path = "desktop_static_add_tests.rs"]
mod static_add_tests;

#[cfg(test)]
#[path = "desktop_stock_top_tests.rs"]
mod stock_top_tests;

#[cfg(test)]
#[path = "desktop_proposal_tests.rs"]
mod proposal_tests;

/// Binds the transport's monotonic external revision to the native owner's
/// instance and authored epoch, including ordinary undo/redo ABA transitions.
pub(super) struct EditorLive<'p> {
    checkpoint: Option<crate::stock_top_texture_command::ProjectSlot<'p>>,
    io: rozzmodeling_live::Live,
    observed: ((u64, u64), bool, bool),
    last_remote: Option<(u64, u64)>,
    revision: u64,
}

impl<'p> EditorLive<'p> {
    pub(super) fn new(
        mut config: crate::mcp::EditorBridgeConfig<'p>,
        editor: &Editor,
    ) -> std::io::Result<Self> {
        let observed = Self::observation(editor);
        Ok(Self {
            checkpoint: config.checkpoint.take(),
            io: config.start(Self::state(editor, 1, None))?,
            observed,
            last_remote: None,
            revision: 1,
        })
    }

    pub(super) fn active(&self) -> bool {
        self.io.active()
    }

    fn observation(editor: &Editor) -> ((u64, u64), bool, bool) {
        (
            editor.doc.authored_stamp(),
            editor.doc.dirty(),
            editor.state.bridge_editable(),
        )
    }

    fn state(
        editor: &Editor,
        revision: u64,
        last_remote: Option<(u64, u64)>,
    ) -> rozzmodeling_live::State {
        let (stamp, dirty, available) = Self::observation(editor);
        let objects = editor
            .doc
            .scene
            .objects
            .iter()
            .filter(|o| o.is_plain_proposal_primitive())
            .take(8)
            .map(|o| rozzmodeling_live::Material {
                id: o.id.clone(),
                roughness: o.material.roughness,
            })
            .collect();
        rozzmodeling_live::State {
            revision,
            dirty,
            editable: available && (!dirty || last_remote == Some(stamp)),
            objects,
        }
    }

    fn sync(&mut self, editor: &Editor) {
        let current = Self::observation(editor);
        if self.observed != current {
            self.observed = current;
            if let Some(revision) = self.revision.checked_add(1) {
                self.revision = revision;
                self.io
                    .publish(Self::state(editor, revision, self.last_remote));
            } else {
                self.io.peer().stop();
            }
        }
    }

    /// Call once after local actions, before selecting/rendering a new frame.
    /// No network I/O on the owner. An explicit local checkpoint uses bounded file I/O.
    pub(super) fn tick(&mut self, editor: &mut Editor, effects: &mut Effects) {
        use rozzmodeling_live::Reject;
        if !self.active() {
            return;
        }
        self.sync(editor);
        let Some(ticket) = self.io.take() else {
            return;
        };
        let request = ticket.request();
        let state = Self::state(editor, self.revision, self.last_remote);
        let result = if state.revision != request.revision() {
            Err(Reject::Stale)
        } else if editor.doc.dirty() && self.last_remote != Some(editor.doc.authored_stamp()) {
            Err(Reject::Dirty)
        } else if !state.editable || !self.active() || self.revision == u64::MAX {
            Err(Reject::Busy)
        } else {
            let changed = match request {
                rozzmodeling_live::Request::Commands(batch) => editor
                    .doc
                    .apply_bridge_batch(batch, self.checkpoint.as_mut()),
                rozzmodeling_live::Request::Roughness(edit) => {
                    let row = state
                        .objects
                        .iter()
                        .any(|o| o.id == edit.object_id)
                        .then(|| {
                            editor.doc.scene.objects.iter().position(|o| {
                                o.id == edit.object_id && o.is_plain_proposal_primitive()
                            })
                        })
                        .flatten();
                    row.ok_or(Reject::Unsupported).and_then(|row| {
                        match editor.doc.edit(row, Field::Roughness, edit.roughness) {
                            Ok(true) => Ok((true, true)),
                            Ok(false) => Err(Reject::Unchanged),
                            Err(_) => Err(Reject::Unsupported),
                        }
                    })
                }
            };
            changed.map(|(world, named)| {
                let stamp = editor.doc.authored_stamp();
                self.last_remote = Some(stamp);
                // Even a save-only transaction consumes exactly one revision.
                self.observed = Self::observation(editor);
                self.revision = self
                    .revision
                    .checked_add(1)
                    .expect("editor revision exhausted");
                let next = Self::state(editor, self.revision, self.last_remote);
                self.io.publish(next.clone());
                let message = if !named {
                    "Checkpoint committed; its name changed externally. Do not retry."
                } else if matches!(request,rozzmodeling_live::Request::Commands(b) if b.save) {
                    "Local bridge: checkpoint saved; the original project is untouched."
                } else {
                    "Local bridge: transaction applied. Ctrl+Z to undo."
                };
                editor.status(message, false);
                effects.world |= world;
                effects.chrome = true;
                next
            })
        };
        ticket.finish(result);
    }
}
