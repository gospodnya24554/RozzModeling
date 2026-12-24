//! Explicit one-shot viewport authoring for one existing named surface bend.
use super::{
    add::AddDraft,
    editor::{Editor, Effects},
    ui::{viewport_pixel, Action, AnchorOverlay, Layout, Rect},
    Keys,
};
use crate::{
    character,
    render::{opaque_pick_scope, PickError, Renderer},
    scene::{Camera, Geometry, Object, PointBend},
};
use glam::Vec3;
use minifb::Key;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct RasterStamp {
    pub(super) number: u64,
    pub(super) revision: (u64, u64),
    pub(super) camera: Camera,
    pub(super) canvas: (u32, u32),
    pub(super) viewport: Rect,
    pub(super) raster: (u32, u32),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct PresentedViewport {
    pub(super) frame: RasterStamp,
    pub(super) clean: bool,
}

pub(super) struct PickInput {
    pub(super) hit: Option<Action>,
    pub(super) click: Option<(usize, usize)>,
    pub(super) recorded_down: bool,
    pub(super) escape: bool,
    pub(super) enter: bool,
    pub(super) playing: bool,
    pub(super) dragging: bool,
    pub(super) presented: Option<PresentedViewport>,
    // A queued click can predate update_with_buffer. Accept it only if that
    // pump submitted the same clean raster/canvas as the preceding pump.
    pub(super) stable_pointer: bool,
}

#[derive(Clone, Copy)]
struct Candidate {
    local: Vec3,
    pixel: (usize, usize),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Owner {
    Human,
    Static,
    AddStatic,
}

impl Owner {
    fn controller(self, geometry: &Geometry) -> Option<&PointBend> {
        match self {
            Self::Human => geometry.point_bend(),
            Self::Static => geometry.static_point_bend(),
            Self::AddStatic => None,
        }
    }

    fn matches(self, object: &Object, expected: Option<&PointBend>) -> bool {
        match self {
            Self::AddStatic => object.can_add_static_bend(),
            _ => self.controller(&object.geometry) == expected && expected.is_some(),
        }
    }
}

struct Session {
    actor: String,
    owner: Owner,
    controller: Option<PointBend>,
    frame: RasterStamp,
    candidate: Option<Candidate>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct AddFrame {
    serial: u64,
    epoch: u64,
    raster_number: u64,
    canvas: (u32, u32),
    rect: Rect,
}

pub(super) struct AddInput<'a> {
    pub(super) hit: Option<Action>,
    /// True only for an actual button-down with queued event coordinates.
    pub(super) recorded_down: bool,
    /// Reported pointer intent, including blank area, a held/released button or wheel.
    pub(super) pointer_intent: bool,
    pub(super) keys: Keys,
    pub(super) chars: &'a [u8],
    pub(super) playing: bool,
    pub(super) presented: Option<PresentedViewport>,
    pub(super) native: (usize, usize),
}

#[derive(Default)]
pub(super) struct AnchorPicker {
    session: Option<Session>,
    add_serial: u64,
    add_shown: Option<AddFrame>,
    add_input: Option<AddFrame>,
}

fn message(error: PickError) -> &'static str {
    match error {
        PickError::StaleFrame => "The viewport changed. Reopen Pick bend anchor.",
        PickError::AlphaCutout => "Anchor picking requires a viewport without alpha cutouts.",
        PickError::UnstablePoint => "This edge is too close to call. Click inside the surface.",
    }
}

impl AnchorPicker {
    pub(super) fn active(&self) -> bool {
        self.session.is_some()
    }

    pub(super) fn overlay(&self) -> Option<AnchorOverlay> {
        self.session.as_ref().map(|s| match s.candidate {
            Some(c) => AnchorOverlay::Candidate(c.pixel),
            None => AnchorOverlay::Armed,
        })
    }

    pub(super) fn adding(&self) -> bool {
        self.session
            .as_ref()
            .is_some_and(|s| s.owner == Owner::AddStatic)
    }

    pub(super) fn clear(&mut self, editor: &mut Editor) {
        self.session = None;
        if editor.state.add_draft.take().is_some() || self.add_shown.is_some() {
            self.add_submitted(None);
        }
    }

    fn begin(
        &mut self,
        editor: &mut Editor,
        input: &PickInput,
        adding: bool,
    ) -> Result<(), &'static str> {
        if adding && (!editor.state.static_add_input || !input.recorded_down) {
            return Err("Add local bend requires a recorded button press on a supported window.");
        }
        if editor.state.number.is_some() {
            return Err("Apply or cancel the current value before picking a bend anchor.");
        }
        if input.playing || input.dragging {
            return Err("Pause animation and release the camera controls before picking.");
        }
        if editor.doc.preview.is_live() || editor.doc.preview.actor_waits_for_terrain() {
            return Err("Switch to finite preview before picking a bend anchor.");
        }
        const SELECT: &str = "Select a human or static mesh with an existing bend.";
        let selected = editor.state.selected;
        let object = editor.doc.scene.objects.get(selected).ok_or(SELECT)?;
        let (owner, controller) = if adding {
            if !object.can_add_static_bend() {
                return Err("Select an untextured mesh with one Rotate or nonuniform Scale first.");
            }
            (Owner::AddStatic, None)
        } else if let Some(bend) = object.geometry.point_bend() {
            if editor.doc.preview.active_actor() != Some(object.id.as_str()) {
                return Err("Select the human whose preview owns the bend.");
            }
            (Owner::Human, Some(bend.clone()))
        } else if let Some(bend) = object.geometry.static_point_bend() {
            (Owner::Static, Some(bend.clone()))
        } else {
            return Err(SELECT);
        };
        if owner != Owner::Human
            && editor
                .doc
                .preview
                .static_bend_mesh(selected, &editor.doc.world)
                .is_none()
        {
            return Err("The static mesh no longer matches the viewport.");
        }
        let frame = input
            .presented
            .filter(|p| p.frame.revision == editor.doc.view_revision())
            .ok_or("Wait for an unscaled, settled viewport before picking.")?
            .frame;
        if adding && editor.layout(frame.canvas).add_bend_controls().is_none() {
            return Err("Enlarge the settled window to show the Add bend form.");
        }
        opaque_pick_scope(&editor.doc.world).map_err(message)?;
        self.session = Some(Session {
            actor: object.id.clone(),
            owner,
            controller,
            frame,
            candidate: None,
        });
        Ok(())
    }

    pub(super) fn handle(
        &mut self,
        editor: &mut Editor,
        renderer: &Renderer,
        input: PickInput,
        effects: &mut Effects,
    ) -> bool {
        if editor.state.add_draft.is_some() {
            return true; // Only the distinct draft form receives these inputs.
        }
        let adding = input.hit == Some(Action::BeginStaticBendAdd);
        let moving = input.hit == Some(Action::PickBendAnchor);
        if self.active()
            && (input.escape
                || moving
                || adding && editor.state.static_add_input && input.recorded_down)
        {
            self.clear(editor);
            editor.status("Bend anchor selection cancelled.", false);
            effects.chrome = true;
            return true;
        }
        if moving || adding {
            if adding && input.escape {
                return true;
            }
            match self.begin(editor, &input, adding) {
                Ok(()) => {
                    let note = match self.session.as_ref().expect("armed session").owner {
                        Owner::Human => "Click a visible point on this human. Esc cancels.",
                        Owner::Static => "Click a visible point on this mesh. Esc cancels.",
                        Owner::AddStatic => "Click this mesh to choose a point for the new bend.",
                    };
                    editor.status(note, false);
                }
                Err(error) => editor.status(error, true),
            }
            effects.chrome = true;
            return true;
        }
        let Some(session) = self.session.as_ref() else {
            return false;
        };
        if !Self::current(session, editor, input.presented, input.playing) {
            self.clear(editor);
            editor.status(message(PickError::StaleFrame), true);
            effects.chrome = true;
            return true;
        }

        if let Some(candidate) = session.candidate {
            if input.enter && session.owner != Owner::AddStatic {
                let controller = session.controller.as_ref().expect("existing named bend");
                let result = match session.owner {
                    Owner::Human => editor.doc.edit_bend_anchor(
                        editor.state.selected,
                        &session.actor,
                        controller,
                        candidate.local,
                    ),
                    Owner::Static => editor.doc.edit_static_bend_anchor(
                        editor.state.selected,
                        &session.actor,
                        controller,
                        candidate.local,
                    ),
                    Owner::AddStatic => unreachable!("first bends require the draft form"),
                };
                match result {
                    Ok(changed) => {
                        effects.world |= changed;
                        editor.status(
                            if changed {
                                "Bend anchor updated."
                            } else {
                                "Bend anchor unchanged."
                            },
                            false,
                        );
                    }
                    Err(error) => editor.status(error.to_string(), true),
                }
                self.clear(editor);
                effects.chrome = true;
            }
        } else if let Some(pixel) = input.click.filter(|&xy| session.frame.viewport.has(xy)) {
            if !input.stable_pointer
                || !input.presented.is_some_and(|p| p.clean)
                || session.owner == Owner::AddStatic && !input.recorded_down
            {
                editor.status("Wait for the clean viewport and click again.", false);
            } else {
                match Self::resolve(session, editor, renderer, pixel) {
                    Ok(candidate) => {
                        if session.owner == Owner::AddStatic {
                            self.add_serial = self.add_serial.wrapping_add(1);
                            editor.state.add_draft =
                                Some(AddDraft::new(session.actor.clone(), candidate.local));
                            self.add_submitted(None);
                            editor.status(
                                "Choose axis, radius and angle. Click Add bend or press F10.",
                                false,
                            );
                        } else {
                            let [x, y, z] = candidate.local.to_array();
                            editor.status(
                                format!(
                                    "Anchor: {x:.4}, {y:.4}, {z:.4} m / Enter: apply / Esc: cancel"
                                ),
                                false,
                            );
                        }
                        self.session.as_mut().expect("active pick").candidate = Some(candidate);
                    }
                    Err(error) => editor.status(error, true),
                }
            }
            effects.chrome = true;
        }
        true
    }

    fn current(
        session: &Session,
        editor: &Editor,
        presented: Option<PresentedViewport>,
        playing: bool,
    ) -> bool {
        presented.map(|p| p.frame) == Some(session.frame)
            && (session.owner != Owner::AddStatic || editor.state.static_add_input)
            && editor.doc.view_revision() == session.frame.revision
            && (session.owner != Owner::Human
                || editor.doc.preview.active_actor() == Some(session.actor.as_str()))
            && editor
                .doc
                .scene
                .objects
                .get(editor.state.selected)
                .is_some_and(|o| {
                    o.id == session.actor && session.owner.matches(o, session.controller.as_ref())
                })
            && !editor.doc.preview.is_live()
            && !editor.doc.preview.actor_waits_for_terrain()
            && !playing
    }

    pub(super) fn add_frame(
        &self,
        editor: &Editor,
        layout: &Layout,
        native: (usize, usize),
    ) -> Option<AddFrame> {
        let session = self
            .session
            .as_ref()
            .filter(|s| s.owner == Owner::AddStatic && editor.state.static_add_input)?;
        session.candidate?;
        let raster = session.frame;
        if (raster.canvas.0 as usize, raster.canvas.1 as usize) != native
            || raster.viewport != layout.viewport
        {
            return None;
        }
        Some(AddFrame {
            serial: self.add_serial,
            epoch: editor.state.add_draft.as_ref()?.epoch,
            raster_number: raster.number,
            canvas: raster.canvas,
            rect: layout.add_bend_controls()?.dialog,
        })
    }

    pub(super) fn add_submitted(&mut self, frame: Option<AddFrame>) {
        self.add_input = frame.filter(|f| Some(*f) == self.add_shown);
        self.add_shown = frame;
    }

    pub(super) fn handle_add_draft(
        &mut self,
        editor: &mut Editor,
        layout: &Layout,
        input: AddInput<'_>,
        effects: &mut Effects,
    ) -> bool {
        let Some(draft) = editor.state.add_draft.as_ref() else {
            return false;
        };
        if input.keys.pressed(Key::Escape) {
            self.clear(editor);
            editor.status("Add bend cancelled.", false);
            effects.chrome = true;
            return true;
        }
        let Some(session) = self.session.as_ref().filter(|s| {
            s.owner == Owner::AddStatic
                && s.actor == draft.owner
                && s.candidate.is_some_and(|c| c.local == draft.anchor)
                && Self::current(s, editor, input.presented, input.playing)
        }) else {
            self.clear(editor);
            editor.status(message(PickError::StaleFrame), true);
            effects.chrome = true;
            return true;
        };
        let now = self.add_frame(editor, layout, input.native);
        if now.is_none() {
            self.clear(editor);
            editor.status(message(PickError::StaleFrame), true);
            effects.chrome = true;
            return true;
        }
        let fresh = now == self.add_input;
        if input.hit == Some(Action::CancelStaticBendAdd) && fresh && input.recorded_down {
            self.clear(editor);
            editor.status("Add bend cancelled.", false);
            effects.chrome = true;
            return true;
        }
        let click = input.hit == Some(Action::CommitStaticBendAdd);
        let attempted = click || input.keys.pressed(Key::F10);
        let key = input.keys.standalone_add_key()
            && !input.pointer_intent
            && input.hit.is_none()
            && input.chars.is_empty();
        let mouse = click
            && input.recorded_down
            && input.keys.add_mouse_keyboard_clean()
            && input.chars.is_empty();
        if attempted {
            if !(mouse || key) {
                editor.status("Use a separate Add click or press F10 alone.", false);
            } else if !fresh {
                editor.status("Wait for the updated Add form, then confirm again.", false);
            } else if let Some(controller) = draft.controller() {
                match editor
                    .doc
                    .add_static_bend(editor.state.selected, &session.actor, controller)
                {
                    Ok(()) => {
                        self.clear(editor);
                        effects.world = true;
                        editor.status("Local bend added. Undo removes it.", false);
                    }
                    Err(error) => {
                        // Keep parameters editable after a rejected transaction.
                        editor.status(error.to_string(), true);
                    }
                }
            }
            // A mixed confirmation batch cannot even edit the draft; the
            // eventual explicit Apply must see the separately painted values.
            effects.chrome = true;
            return true;
        }
        let typed = !input.keys.ctrl()
            && !input.keys.alt()
            && (!input.chars.is_empty() || input.keys.pressed(Key::Backspace));
        let draft = editor.state.add_draft.as_mut().expect("active form");
        match input.hit {
            Some(Action::SetDraftAxis(axis)) if fresh && input.recorded_down => {
                draft.select_axis(axis);
                effects.chrome = true;
            }
            Some(Action::FocusDraftNumber(field)) if fresh && input.recorded_down => {
                draft.focus(field);
                effects.chrome = true;
            }
            // A queued activation cannot accept an older or unseen form.
            Some(Action::CancelStaticBendAdd) if !fresh => {
                editor.status("Wait for the updated Add bend form and click again.", false);
                effects.chrome = true;
            }
            _ => {}
        }
        if typed {
            let draft = editor.state.add_draft.as_mut().expect("active form");
            effects.chrome |= draft.edit_text(input.keys.pressed(Key::Backspace), input.chars);
        }
        true
    }

    fn resolve(
        session: &Session,
        editor: &Editor,
        renderer: &Renderer,
        pixel: (usize, usize),
    ) -> Result<Candidate, &'static str> {
        let frame = session.frame;
        let raster_pixel = viewport_pixel(frame.viewport, frame.raster, pixel)
            .ok_or("Click inside the viewport.")?;
        let world = &editor.doc.world;
        let selected = editor.state.selected;
        let mesh_index = match session.owner {
            Owner::Human => editor
                .doc
                .preview
                .active_actor_mesh(&session.actor, world)
                .ok_or("The human no longer matches the viewport mesh.")?,
            Owner::Static | Owner::AddStatic => editor
                .doc
                .preview
                .static_bend_mesh(selected, world)
                .ok_or("The static mesh no longer matches the viewport.")?,
        };
        let hit = renderer
            .probe_triangle(world, &frame.camera, frame.raster, raster_pixel)
            .map_err(message)?
            .ok_or("This pixel has no visible surface.")?;
        if hit.mesh_index != mesh_index {
            return Err(match session.owner {
                Owner::Human => "This pixel does not show the selected human.",
                Owner::Static | Owner::AddStatic => "This pixel does not show the selected mesh.",
            });
        }
        let object = &editor.doc.scene.objects[selected];
        let mesh = &world.meshes[mesh_index];
        let vertices = match session.owner {
            Owner::Human => {
                let Geometry::Human {
                    height,
                    build,
                    shoulder_width,
                    age,
                    ..
                } = object.geometry
                else {
                    return Err("Select a direct human.");
                };
                if hit.triangle_index >= character::budget().1 {
                    return Err("The human triangle no longer matches its source mesh.");
                }
                let (canonical, vertices) = character::bind_triangle(
                    hit.triangle_index,
                    height,
                    build,
                    shoulder_width,
                    age,
                );
                let first = hit.triangle_index * 3;
                if mesh.indices.get(first..first + 3) != Some(canonical.map(u32::from).as_slice()) {
                    return Err("The human triangle no longer matches its source mesh.");
                }
                vertices
            }
            Owner::Static => object
                .geometry
                .static_bend_triangle(mesh, hit.triangle_index, object.position)
                .ok_or("The static triangle no longer matches its source mesh.")?,
            Owner::AddStatic => object
                .geometry
                .static_affine_surface_triangle(mesh, hit.triangle_index, object.position)
                .ok_or("The static triangle no longer matches its source mesh.")?,
        };
        let [a, b, c] = vertices.map(|vertex| vertex.as_dvec3());
        let [x, y, z] = hit.barycentric;
        let local = (a * x + b * y + c * z).as_vec3();
        if session.owner != Owner::Human
            && (!local.is_finite() || local.abs().max_element() > 8192.)
        {
            return Err("This point is outside the supported local bend coordinate range.");
        }
        Ok(Candidate { local, pixel })
    }
}
