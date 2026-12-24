//! A native-preview mesh list: stable actor slots, one active rig, and a
//! replaceable suffix of terrain tiles. Terrain generation belongs to its worker.
use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};

use super::stock_loop::{StockClock, StockTransportAction, StockTransportMode};
use crate::{
    creature::{self, DesktopTimeline},
    rig::{
        Animator, Clip, HeldStockTop, HeldStockTopError, HeldStockTopPose, StockTopKey,
        StockTopLoop,
    },
    scene::{
        Camera, Generated, Geometry, Material, NativePreviewScene, Object, ObjectMeshSpans,
        Placement, PreviewMeshSpans, Scene, SceneError, StockTopAttachment, StockTopTexture,
    },
    stock_garment::{self, Garment, StockTopMeshLayout},
    stream::TerrainStreamer,
};

struct HumanSlot {
    actor: String,
    mesh_index: usize,
}

struct Character {
    animator: Animator,
    slot: usize,
}

struct CreatureSlot {
    actor: String,
    object: usize,
    mesh_index: usize,
}

struct CreatureCharacter {
    timeline: DesktopTimeline,
    slot: usize,
}

// Exact live body/clothes samples, not persistent document state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StockTopSample {
    Bind,
    Key(StockTopKey),
}

impl StockTopSample {
    fn from_held(pose: HeldStockTopPose) -> Result<Self, HeldStockTopError> {
        let (kind, index) = match pose {
            HeldStockTopPose::Bind => return Ok(Self::Bind),
            HeldStockTopPose::Walk40 => (StockTopLoop::Walk, 40),
            HeldStockTopPose::Run45 => (StockTopLoop::Run, 45),
        };
        Ok(Self::Key(
            kind.grid()?.key(index).ok_or(HeldStockTopError::Pose)?,
        ))
    }

    pub(super) fn held(self) -> Option<HeldStockTopPose> {
        match self {
            Self::Bind => Some(HeldStockTopPose::Bind),
            Self::Key(key) => match (key.loop_kind(), key.index()) {
                (StockTopLoop::Walk, 40) => Some(HeldStockTopPose::Walk40),
                (StockTopLoop::Run, 45) => Some(HeldStockTopPose::Run45),
                _ => None,
            },
        }
    }

    fn key(self) -> Option<StockTopKey> {
        match self {
            Self::Bind => None,
            Self::Key(key) => Some(key),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StockTopView {
    number: u64,
    pub(super) sample: StockTopSample,
}

impl StockTopView {
    fn next(sample: StockTopSample) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self {
            number: NEXT.fetch_add(1, Ordering::Relaxed),
            sample,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StockTopState {
    pub(super) lifetime: u64,
    pub(super) raster: StockTopView,
    pub(super) transport: StockTransportMode,
}

#[derive(Clone, Copy)]
pub(super) struct StockStep {
    row: usize,
    from: StockTopView,
    to: StockTopView,
}

struct StockTopPreview {
    actor: String,
    actor_index: usize,
    body_index: usize,
    mesh_index: usize,
    asset: Garment<'static>,
    layout: StockTopMeshLayout,
    lifetime: u64,
    view: StockTopView,
    evaluator: Option<Box<HeldStockTop>>,
    clock: StockClock,
}

fn actor_error(code: &'static str, actor: &str, message: &'static str) -> SceneError {
    SceneError {
        code,
        path: actor.to_owned(),
        message: message.to_owned(),
    }
}

fn direct_human<'a>(scene: &'a Scene, id: &str) -> Result<&'a Object, SceneError> {
    scene
        .objects
        .iter()
        .find(|o| o.id == id && matches!(o.geometry, Geometry::Human { .. }))
        .ok_or_else(|| actor_error("not_human", id, "expected an existing direct human"))
}

fn human_rest(active: &Character, object: &Object) -> Option<crate::scene::Mesh> {
    if active.slot == 0 || object.geometry.motion_layer().is_some() {
        return Some(active.animator.bind_mesh());
    }
    // Keep the legacy world-coordinate path for the extra Human slots.
    let Geometry::Human {
        height,
        build,
        shoulder_width,
        age,
        ref point_bend,
        ..
    } = object.geometry
    else {
        return None;
    };
    if let Some(face) = object.geometry.facial_form() {
        return crate::character::generate_facial(
            &Placement::from(object),
            face,
            [height, build, shoulder_width, age],
            &object.id,
        )
        .ok();
    }
    Some(crate::character::generate_controlled(
        &Placement::from(object),
        height,
        build,
        shoulder_width,
        age,
        point_bend.as_ref(),
    ))
}

fn stock_owner_changed() -> SceneError {
    actor_error(
        "stock_top_owner",
        "stock_athletic_top.actor",
        "the selected stock top owner is no longer in this preview",
    )
}

fn stock_owner<'a>(
    top: &StockTopPreview,
    scene: &'a Scene,
    row: usize,
    shown: StockTopView,
) -> Result<(&'a Object, &'a StockTopAttachment), SceneError> {
    if top.actor_index != row || top.view != shown {
        return Err(stock_owner_changed());
    }
    let actor = scene
        .objects
        .get(row)
        .filter(|actor| actor.id == top.actor && HeldStockTop::supports(actor))
        .ok_or_else(stock_owner_changed)?;
    let attachment = scene
        .stock_athletic_top
        .as_ref()
        .filter(|attachment| attachment.actor == actor.id)
        .ok_or_else(stock_owner_changed)?;
    if !top.layout.matches_texture(attachment.texture.as_ref()) {
        return Err(actor_error(
            "stock_top_texture_owner",
            "stock_athletic_top.texture",
            "the current color atlas no longer belongs to this stock top preview",
        ));
    }
    Ok((actor, attachment))
}

fn stock_pose_error(actor: &Object, error: HeldStockTopError) -> SceneError {
    SceneError {
        code: "stock_top_pose",
        path: actor.id.clone(),
        message: error.to_string(),
    }
}

fn apply_stock_sample(
    top: &mut StockTopPreview,
    actor: &Object,
    attachment: &StockTopAttachment,
    world: &mut Generated,
    sample: StockTopSample,
) -> Result<bool, SceneError> {
    if top.view.sample == sample {
        return Ok(false);
    }
    let invalid_pair = || {
        actor_error(
            "stock_top_pose",
            &actor.id,
            "the retained body and stock top do not match their preview roles",
        )
    };
    if top.body_index.checked_add(1) != Some(top.mesh_index) {
        return Err(invalid_pair());
    }
    let [body, garment] = world
        .meshes
        .get_disjoint_mut([top.body_index, top.mesh_index])
        .map_err(|_| invalid_pair())?;
    let wanted_material = Material {
        base_color: attachment.base_color,
        metallic: 0.,
        roughness: 0.88,
    };
    if body.material != actor.material || garment.material != wanted_material {
        return Err(invalid_pair());
    }

    let layout = &top.layout;
    let mut apply = |held: &mut HeldStockTop| {
        match sample {
            StockTopSample::Bind => {
                held.apply_in_view(HeldStockTopPose::Bind, body, garment, layout)
            }
            StockTopSample::Key(key) => held.apply_loop_key_in_view(key, body, garment, layout),
        }
        .map_err(|e| stock_pose_error(actor, e))
    };
    if let Some(held) = &mut top.evaluator {
        apply(held)?;
    } else {
        let mut held =
            Box::new(HeldStockTop::new(actor, top.asset).map_err(|e| stock_pose_error(actor, e))?);
        apply(&mut held)?;
        top.evaluator = Some(held);
    }
    top.view = StockTopView::next(sample);
    Ok(true)
}

struct Landscape {
    streamer: TerrainStreamer,
    first: usize,
    chunk_size: f32,
    fallback: Option<Generated>,
    last_request: Option<Instant>,
}

pub(super) struct Preview {
    // The first record holds the legacy appended bind mesh. All others came
    // from actual scene generation spans, not hierarchy row positions.
    humans: Vec<HumanSlot>,
    creatures: Vec<CreatureSlot>,
    // Generated owner spans, not row guesses. Empty without an authored
    // supported static bend; no additional vertex/index storage.
    static_bends: ObjectMeshSpans,
    base_color: ObjectMeshSpans,
    // These are actual emitted static owner slots, not hierarchy row guesses.
    static_materials: Vec<(usize, usize)>,
    proposal_primitives: Vec<(usize, usize)>,
    base_color_generation: u64,
    character: Option<Character>,
    creature: Option<CreatureCharacter>,
    stock_top: Option<StockTopPreview>,
    landscape: Option<Landscape>,
    pub(super) terrain_available: bool,
}

// Only the immutable native-open proof amortizes the descriptor check. Both
// origins still use the same editor selection, exclusions and mesh layout.
#[derive(Clone, Copy)]
enum PreviewSource<'a> {
    Ordinary(&'a Scene),
    Loaded(&'a NativePreviewScene),
}

impl<'a> PreviewSource<'a> {
    fn scene(self) -> &'a Scene {
        match self {
            Self::Ordinary(scene) => scene,
            Self::Loaded(scene) => scene.scene(),
        }
    }

    fn generate_meshes(
        self,
        excluded: &[&str],
    ) -> Result<(Generated, PreviewMeshSpans), SceneError> {
        match self {
            Self::Ordinary(scene) => scene.generate_preview_meshes(excluded),
            Self::Loaded(scene) => scene.generate_preview_meshes(excluded),
        }
    }
}

impl Preview {
    fn next_base_color_generation() -> u64 {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let mut current = NEXT.load(Ordering::Relaxed);
        loop {
            let next = current
                .checked_add(1)
                .expect("base-color preview generation exhausted");
            match NEXT.compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return current,
                Err(observed) => current = observed,
            }
        }
    }

    #[cfg(all(feature = "gpu", any(windows, target_os = "linux")))]
    pub(super) fn can_use_editor_surface(&self, world: &Generated) -> bool {
        // The editor already prepared these exact mesh slots. Their generator
        // kind is irrelevant: a newly posed actor invalidates the GPU upload.
        // Tiled fallback/held stock garments and unsupported vertex profiles
        // still use the CPU instead of showing the wrong retained geometry.
        !self.is_live()
            && self.stock_top.is_none()
            && !world.has_double_sided()
            && !world.has_vertex_rgb()
    }

    #[cfg(all(feature = "gpu", any(windows, target_os = "linux")))]
    pub(super) fn surface_media_owners(&self) -> &[(usize, usize)] {
        &self.proposal_primitives
    }

    pub(super) fn base_color_generation(&self) -> u64 {
        self.base_color_generation
    }

    pub(super) fn base_color_mesh(&self, row: usize) -> Option<usize> {
        let (_, span) = self.base_color.iter().find(|(owner, _)| *owner == row)?;
        (span.len() == 1).then_some(span.start)
    }

    pub(super) fn proposal_primitive_mesh(&self, row: usize) -> Option<usize> {
        if self.is_live() || self.has_character() || self.stock_top.is_some() {
            return None;
        }
        self.proposal_primitives
            .iter()
            .find_map(|&(owner, slot)| (owner == row).then_some(slot))
    }

    pub(super) fn static_material_mesh(&self, row: usize) -> Option<usize> {
        if self.is_live() || self.has_character() || self.stock_top.is_some() {
            return None;
        }
        self.static_materials
            .iter()
            .find_map(|&(owner, slot)| (owner == row).then_some(slot))
    }

    pub(super) fn prepare(scene: &Scene, live: bool) -> Result<(Generated, Self), SceneError> {
        Self::prepare_for(scene, live, None)
    }

    pub(super) fn prepare_loaded(
        scene: &NativePreviewScene,
    ) -> Result<(Generated, Self), SceneError> {
        Self::prepare_source(PreviewSource::Loaded(scene), false, None)
    }

    pub(super) fn prepare_for(
        scene: &Scene,
        live: bool,
        preferred: Option<&str>,
    ) -> Result<(Generated, Self), SceneError> {
        Self::prepare_source(PreviewSource::Ordinary(scene), live, preferred)
    }

    fn prepare_source(
        source: PreviewSource<'_>,
        live: bool,
        preferred: Option<&str>,
    ) -> Result<(Generated, Self), SceneError> {
        let scene = source.scene();
        if let Some(top) = &scene.stock_athletic_top {
            if live {
                return Err(actor_error(
                    "stock_top_owner",
                    &top.actor,
                    "the stock top is supported only in the static editor view",
                ));
            }
            return Self::prepare_stock_top(source, top);
        }
        let human = scene
            .objects
            .iter()
            .find(|o| matches!(&o.geometry, Geometry::Human { .. }));
        let terrain = scene.objects.iter().find_map(|o| match &o.geometry {
            Geometry::Terrain(t) => Some((o, t)),
            _ => None,
        });
        let mut exclude = [""; 2];
        let mut len = 0;
        if let Some(h) = human {
            exclude[len] = &h.id;
            len += 1;
        }
        if let Some((o, _)) = terrain.filter(|_| live) {
            exclude[len] = &o.id;
            len += 1;
        }
        let (mut world, spans) = source.generate_meshes(&exclude[..len])?;
        let mut humans = Vec::with_capacity(spans.humans.len() + usize::from(human.is_some()));
        let mut first_animator = if let Some(object) = human {
            let animator = Animator::new(object)?;
            humans.push(HumanSlot {
                actor: object.id.clone(),
                mesh_index: world.meshes.len(),
            });
            world.meshes.push(animator.bind_mesh());
            Some(animator)
        } else {
            None
        };
        for (object, span) in spans.humans {
            let actor = &scene.objects[object].id;
            if span.len() != 1 || world.meshes.get(span.start).is_none() {
                return Err(actor_error(
                    "invalid_preview_mesh",
                    actor,
                    "expected one canonical actor mesh",
                ));
            }
            humans.push(HumanSlot {
                actor: actor.clone(),
                mesh_index: span.start,
            });
        }
        let mut creatures = Vec::with_capacity(spans.creatures.len());
        for (object, span) in spans.creatures {
            let actor = &scene.objects[object].id;
            if span.len() != 1 || world.meshes.get(span.start).is_none() {
                return Err(actor_error(
                    "invalid_preview_mesh",
                    actor,
                    "expected one native procedural creature mesh",
                ));
            }
            creatures.push(CreatureSlot {
                actor: actor.clone(),
                object,
                mesh_index: span.start,
            });
        }
        let chosen = preferred.or_else(|| scene.objects.first().map(|o| o.id.as_str()));
        let creature = if let Some(slot) =
            chosen.and_then(|id| creatures.iter().position(|known| known.actor == id))
        {
            let selected = &creatures[slot];
            Some(CreatureCharacter {
                slot,
                timeline: DesktopTimeline::new(
                    &scene.objects[selected.object],
                    &world.meshes[selected.mesh_index],
                )?,
            })
        } else {
            None
        };
        let character = if humans.is_empty() || creature.is_some() {
            None
        } else {
            let slot = preferred
                .and_then(|id| humans.iter().position(|known| known.actor == id))
                .unwrap_or(0);
            let animator = if slot == 0 {
                first_animator
                    .take()
                    .expect("first direct human supplied legacy preview")
            } else {
                drop(first_animator.take());
                Animator::new(direct_human(scene, &humans[slot].actor)?)?
            };
            Some(Character { animator, slot })
        };
        let landscape = if let Some((object, t)) = terrain.filter(|_| live) {
            Some(Landscape {
                streamer: TerrainStreamer::new(object, &world)?,
                first: world.meshes.len(),
                chunk_size: t.chunk_size,
                fallback: None,
                last_request: None,
            })
        } else {
            None
        };
        Ok((
            world,
            Self {
                humans,
                creatures,
                static_bends: spans.static_bends,
                base_color: spans.base_color,
                static_materials: spans.static_materials,
                proposal_primitives: spans.proposal_primitives,
                base_color_generation: Self::next_base_color_generation(),
                character,
                creature,
                stock_top: None,
                landscape,
                terrain_available: terrain.is_some(),
            },
        ))
    }

    fn prepare_stock_top(
        source: PreviewSource<'_>,
        top: &StockTopAttachment,
    ) -> Result<(Generated, Self), SceneError> {
        let scene = source.scene();
        let (actor_index, actor) = scene
            .objects
            .iter()
            .enumerate()
            .find(|(_, actor)| actor.id == top.actor)
            .ok_or_else(|| actor_error("stock_top_owner", &top.actor, "missing stock top owner"))?;
        let (mut world, spans) = source.generate_meshes(&[actor.id.as_str()])?;
        let Geometry::Human {
            height,
            build,
            shoulder_width,
            age,
            ..
        } = actor.geometry
        else {
            return Err(actor_error(
                "stock_top_owner",
                &top.actor,
                "expected stock human",
            ));
        };
        let asset = stock_garment::stock().map_err(|e| SceneError {
            code: "stock_top_asset",
            path: top.actor.clone(),
            message: e.to_string(),
        })?;
        let (garment, layout) =
            stock_garment::build_stock_top_view(asset, top.base_color, top.texture.as_ref())
                .map_err(|err| SceneError {
                    code: err.0,
                    path: "stock_athletic_top.texture".to_owned(),
                    message: err.1.to_owned(),
                })?;
        // The exact stock body at the origin is the same canonical bind that
        // the ordinary Animator copies. This route never owns a timeline
        // character or runs Idle; an explicit held sample lazily owns its
        // own evaluator after both original bind slots are checked.
        let body_index = world.meshes.len();
        let placement = Placement {
            position: glam::Vec3::ZERO,
            material: actor.material,
        };
        world.meshes.push(crate::character::generate_controlled(
            &placement,
            height,
            build,
            shoulder_width,
            age,
            None,
        ));
        let mesh_index = world.meshes.len();
        world.meshes.push(garment);
        let view = StockTopView::next(StockTopSample::Bind);
        Ok((
            world,
            Self {
                humans: Vec::new(),
                creatures: Vec::new(),
                static_bends: spans.static_bends,
                base_color: spans.base_color,
                static_materials: Vec::new(),
                proposal_primitives: Vec::new(),
                base_color_generation: Self::next_base_color_generation(),
                character: None,
                creature: None,
                stock_top: Some(StockTopPreview {
                    actor: actor.id.clone(),
                    actor_index,
                    body_index,
                    mesh_index,
                    asset,
                    layout,
                    lifetime: view.number,
                    view,
                    evaluator: None,
                    clock: StockClock::default(),
                }),
                landscape: None,
                terrain_available: false,
            },
        ))
    }

    pub(super) fn stock_top_row(&self, scene: &Scene) -> Option<usize> {
        let top = self.stock_top.as_ref()?;
        scene
            .objects
            .get(top.actor_index)
            .filter(|owner| owner.id == top.actor)?;
        let attachment = scene
            .stock_athletic_top
            .as_ref()
            .filter(|a| a.actor == top.actor)?;
        top.layout
            .matches_texture(attachment.texture.as_ref())
            .then_some(top.actor_index)
    }

    pub(super) fn stock_top_mesh(&self, world: &Generated, owner: usize) -> Option<usize> {
        let top = self.stock_top.as_ref().filter(|t| t.actor_index == owner)?;
        let body = world.meshes.get(top.body_index)?;
        let surface = world.meshes.get(top.mesh_index)?;
        let (vertices, triangles) = crate::character::budget();
        (top.body_index + 1 == top.mesh_index
            && body.vertices.len() == vertices
            && body.indices.len() == 3 * triangles
            && top.layout.check_mesh(top.asset, surface))
        .then_some(top.mesh_index)
    }

    pub(super) fn swap_stock_top_texture(
        &mut self,
        scene: &mut Scene,
        world: &mut Generated,
        row: usize,
        expected: &StockTopTexture,
        next: StockTopTexture,
    ) -> Result<(), SceneError> {
        let top = self.stock_top.as_mut().ok_or_else(stock_owner_changed)?;
        let (actor, attachment) = stock_owner(top, scene, row, top.view)?;
        let invalid_pair = || {
            actor_error(
                "stock_top_texture_owner",
                "stock_athletic_top.texture",
                "the retained body and stock top no longer match their painted preview roles",
            )
        };
        if top.body_index.checked_add(1) != Some(top.mesh_index) {
            return Err(invalid_pair());
        }
        let [body, garment] = world
            .meshes
            .get_disjoint_mut([top.body_index, top.mesh_index])
            .map_err(|_| invalid_pair())?;
        let (vertices, triangles) = crate::character::budget();
        let wanted = Material {
            base_color: attachment.base_color,
            metallic: 0.,
            roughness: 0.88,
        };
        if body.vertices.len() != vertices
            || body.indices.len() != 3 * triangles
            || body.material != actor.material
            || body.paint.is_some()
            || !body.uv.is_empty()
            || body.normal_paint.is_some()
            || body.metallic_roughness.is_some()
            || garment.material != wanted
        {
            return Err(invalid_pair());
        }
        let slot = top
            .layout
            .image_slot(top.asset, garment, expected)
            .ok_or_else(invalid_pair)?;
        scene.swap_stock_top_texture(&top.actor, expected, next.clone())?;
        // The scene transaction has charged all budgets and strictly decoded
        // this exact shared allocation. Reading it cannot decode again. Only
        // the two image handles change; pose, clock and viewport IDs stay put.
        slot.install(next.image().expect("validated texture is cached").clone());
        Ok(())
    }

    pub(super) fn stock_top_view(&self) -> Option<StockTopView> {
        self.stock_top.as_ref().map(|top| top.view)
    }

    pub(super) fn stock_top_state(&self) -> Option<StockTopState> {
        let top = self.stock_top.as_ref()?;
        Some(StockTopState {
            lifetime: top.lifetime,
            raster: top.view,
            transport: top.clock.mode(),
        })
    }

    pub(super) fn stock_playing(&self) -> bool {
        self.stock_top
            .as_ref()
            .and_then(|top| top.clock.mode().clip)
            .is_some()
    }

    pub(super) fn pause_stock(&mut self) -> bool {
        self.stock_top.as_mut().is_some_and(|top| top.clock.pause())
    }

    pub(super) fn stock_transport(
        &mut self,
        scene: &Scene,
        row: usize,
        shown: StockTopState,
        action: StockTransportAction,
        now: Instant,
    ) -> Result<bool, SceneError> {
        if self.stock_top_state() != Some(shown) {
            return Err(stock_owner_changed());
        }
        let top = self.stock_top.as_mut().ok_or_else(stock_owner_changed)?;
        let (actor, _) = stock_owner(top, scene, row, shown.raster)?;
        Ok(match action {
            StockTransportAction::Play(kind) => top
                .clock
                .start(kind, now)
                .map_err(|error| stock_pose_error(actor, error))?,
            StockTransportAction::Pause => top.clock.pause(),
        })
    }

    pub(super) fn hold_stock_top(
        &mut self,
        scene: &Scene,
        world: &mut Generated,
        row: usize,
        shown: StockTopView,
        pose: HeldStockTopPose,
    ) -> Result<bool, SceneError> {
        let top = self.stock_top.as_mut().ok_or_else(stock_owner_changed)?;
        let (actor, attachment) = stock_owner(top, scene, row, shown)?;
        if top.clock.mode().clip.is_some() {
            return Err(actor_error(
                "stock_top_pose",
                &actor.id,
                "pause the stock loop before holding a specific pose",
            ));
        }
        let sample = StockTopSample::from_held(pose).map_err(|e| stock_pose_error(actor, e))?;
        apply_stock_sample(top, actor, attachment, world, sample)
    }

    pub(super) fn tick_stock(
        &mut self,
        scene: &Scene,
        world: &mut Generated,
        row: usize,
        now: Instant,
    ) -> Result<Option<StockStep>, SceneError> {
        let Some(top) = self
            .stock_top
            .as_mut()
            .filter(|t| t.clock.mode().clip.is_some())
        else {
            return Ok(None);
        };
        let from = top.view;
        let (actor, attachment) = stock_owner(top, scene, row, from)?;
        let Some(key) = top
            .clock
            .request(now, from.sample.key())
            .map_err(|e| stock_pose_error(actor, e))?
        else {
            return Ok(None);
        };
        let changed = apply_stock_sample(top, actor, attachment, world, StockTopSample::Key(key))?;
        Ok(changed.then_some(StockStep {
            row,
            from,
            to: top.view,
        }))
    }

    pub(super) fn rollback_stock(
        &mut self,
        scene: &Scene,
        world: &mut Generated,
        step: StockStep,
    ) -> Result<(), SceneError> {
        let top = self.stock_top.as_mut().ok_or_else(stock_owner_changed)?;
        top.clock.pause();
        let (actor, attachment) = stock_owner(top, scene, step.row, step.to)?;
        apply_stock_sample(top, actor, attachment, world, step.from.sample)?;
        // No new raster certificate is emitted by this function. The exact
        // restored samples still back the last successful composition.
        top.view = step.from;
        Ok(())
    }

    pub(super) fn has_character(&self) -> bool {
        self.character.is_some() || self.creature.is_some()
    }

    pub(super) fn active_actor(&self) -> Option<&str> {
        self.creature_timeline()
            .map(|(actor, _)| actor)
            .or_else(|| {
                self.character
                    .as_ref()
                    .and_then(|c| self.humans.get(c.slot))
                    .map(|slot| slot.actor.as_str())
            })
    }

    pub(super) fn creature_timeline(&self) -> Option<(&str, [f32; 2])> {
        let current = self.creature.as_ref()?;
        let slot = self.creatures.get(current.slot)?;
        Some((slot.actor.as_str(), current.timeline.durations()))
    }

    pub(super) fn active_actor_mesh(&self, actor: &str, world: &Generated) -> Option<usize> {
        if self.actor_waits_for_terrain() {
            return None;
        }
        let character = self.character.as_ref()?;
        let slot = self.humans.get(character.slot)?;
        let mesh = world.meshes.get(slot.mesh_index)?;
        (slot.actor == actor && character.animator.has_bind_topology(mesh))
            .then_some(slot.mesh_index)
    }

    pub(super) fn static_bend_mesh(&self, object: usize, world: &Generated) -> Option<usize> {
        if self.is_live() {
            return None;
        }
        let (_, span) = self
            .static_bends
            .iter()
            .find(|(owner, _)| *owner == object)?;
        (span.len() == 1 && world.meshes.get(span.start).is_some()).then_some(span.start)
    }

    pub(super) fn actor_waits_for_terrain(&self) -> bool {
        self.landscape
            .as_ref()
            .is_some_and(|l| l.fallback.is_some())
    }

    /// Only the current permanent world is writable. Do not retarget into an
    /// older visible fallback: its actor and terrain slots describe another scene.
    pub(super) fn select_actor(
        &mut self,
        scene: &Scene,
        world: &mut Generated,
        actor: &str,
    ) -> Result<bool, SceneError> {
        if scene
            .objects
            .iter()
            .any(|o| o.id == actor && matches!(o.geometry, Geometry::Creature(_)))
        {
            return self.select_creature(scene, world, actor);
        }
        let next = direct_human(scene, actor)?;
        if let Some(top) = &self.stock_top {
            return if top.actor == actor && self.stock_top_row(scene).is_some() {
                Ok(false)
            } else {
                Err(actor_error(
                    "stock_top_owner",
                    actor,
                    "the static stock top does not have a playback target",
                ))
            };
        }
        let mismatch = || {
            actor_error(
                "invalid_preview_mesh",
                actor,
                "actor no longer matches a preview mesh",
            )
        };
        let slot = self
            .humans
            .iter()
            .position(|known| known.actor == actor)
            .ok_or_else(mismatch)?;
        let permanent = self
            .landscape
            .as_ref()
            .map_or(world.meshes.len(), |l| l.first);
        if let Some(current) = &self.creature {
            let old = self.creatures.get(current.slot).ok_or_else(mismatch)?;
            let next_index = self.humans[slot].mesh_index;
            let next_mesh = world
                .meshes
                .get(next_index)
                .filter(|_| next_index < permanent && next_index != old.mesh_index)
                .ok_or_else(mismatch)?;
            let animator = Animator::new(next)?;
            if !animator.has_bind_topology(next_mesh) {
                return Err(mismatch());
            }
            let old_mesh = world
                .meshes
                .get_mut(old.mesh_index)
                .filter(|_| old.mesh_index < permanent)
                .ok_or_else(mismatch)?;
            current.timeline.restore(old_mesh)?;
            self.creature = None;
            self.character = Some(Character { animator, slot });
            return Ok(true);
        }
        let current = self.character.as_ref().ok_or_else(mismatch)?;
        let old_slot = self.humans.get(current.slot).ok_or_else(mismatch)?;
        let old_object = direct_human(scene, &old_slot.actor)?;
        let old_index = old_slot.mesh_index;
        let next_index = self.humans[slot].mesh_index;
        let old_mesh = world
            .meshes
            .get(old_index)
            .filter(|_| old_index < permanent)
            .ok_or_else(mismatch)?;
        if !current.animator.has_bind_topology(old_mesh) {
            return Err(mismatch());
        }
        if current.slot == slot {
            return Ok(false);
        }
        let next_mesh = world
            .meshes
            .get(next_index)
            .filter(|_| next_index < permanent && next_index != old_index)
            .ok_or_else(mismatch)?;
        let animator = Animator::new(next)?;
        if !animator.has_bind_topology(next_mesh) {
            return Err(mismatch());
        }

        let rest = human_rest(current, old_object).ok_or_else(mismatch)?;
        world.meshes[old_index] = rest;
        self.character = Some(Character { animator, slot });
        Ok(true)
    }

    fn select_creature(
        &mut self,
        scene: &Scene,
        world: &mut Generated,
        actor: &str,
    ) -> Result<bool, SceneError> {
        let mismatch = || {
            actor_error(
                "invalid_preview_mesh",
                actor,
                "actor no longer matches a preview mesh",
            )
        };
        if self.stock_top.is_some() {
            return Err(actor_error(
                "stock_top_owner",
                actor,
                "the static stock top does not have a playback target",
            ));
        }
        let slot = self
            .creatures
            .iter()
            .position(|known| known.actor == actor)
            .ok_or_else(mismatch)?;
        let selected = &self.creatures[slot];
        let object = scene
            .objects
            .get(selected.object)
            .filter(|o| o.id == actor && matches!(o.geometry, Geometry::Creature(_)))
            .ok_or_else(mismatch)?;
        let permanent = self
            .landscape
            .as_ref()
            .map_or(world.meshes.len(), |l| l.first);
        let mesh = world
            .meshes
            .get(selected.mesh_index)
            .filter(|_| selected.mesh_index < permanent)
            .ok_or_else(mismatch)?;
        if let Some(current) = self
            .creature
            .as_ref()
            .filter(|current| current.slot == slot)
        {
            current.timeline.validate_slot(mesh)?;
            return Ok(false);
        }
        // Build and validate the replacement before changing either mesh.
        let timeline = DesktopTimeline::new(object, mesh)?;
        if let Some(current) = &self.character {
            let old = self.humans.get(current.slot).ok_or_else(mismatch)?;
            let old_object = direct_human(scene, &old.actor)?;
            let old_mesh = world
                .meshes
                .get_mut(old.mesh_index)
                .filter(|_| old.mesh_index < permanent && old.mesh_index != selected.mesh_index)
                .ok_or_else(mismatch)?;
            if !current.animator.has_bind_topology(old_mesh) {
                return Err(mismatch());
            }
            *old_mesh = human_rest(current, old_object).ok_or_else(mismatch)?;
        } else if let Some(current) = &self.creature {
            let old = self.creatures.get(current.slot).ok_or_else(mismatch)?;
            let old_mesh = world
                .meshes
                .get_mut(old.mesh_index)
                .filter(|_| old.mesh_index < permanent && old.mesh_index != selected.mesh_index)
                .ok_or_else(mismatch)?;
            current.timeline.restore(old_mesh)?;
        }
        self.character = None;
        self.creature = Some(CreatureCharacter { timeline, slot });
        Ok(true)
    }
    pub(super) fn is_live(&self) -> bool {
        self.landscape.is_some()
    }
    pub(super) fn chunk_size(&self) -> Option<f32> {
        self.landscape.as_ref().map(|x| x.chunk_size)
    }
    pub(super) fn pose(&self, world: &mut Generated, clip: Clip, seconds: f32) {
        if let Some(c) = &self.character {
            c.animator.pose_into(
                clip,
                seconds,
                &mut world.meshes[self.humans[c.slot].mesh_index],
            );
        }
    }

    pub(super) fn pose_timeline(
        &mut self,
        world: &mut Generated,
        clip: Clip,
        seconds: f32,
    ) -> Result<(), SceneError> {
        if let Some(c) = &mut self.creature {
            let slot = &self.creatures[c.slot];
            let motion = creature::Motion::from_clip(clip).ok_or_else(|| {
                actor_error(
                    "creature_clip",
                    &slot.actor,
                    "the native creature timeline uses only Idle or Walk",
                )
            })?;
            let mesh = world.meshes.get_mut(slot.mesh_index).ok_or_else(|| {
                actor_error(
                    "invalid_preview_mesh",
                    &slot.actor,
                    "the procedural creature mesh slot is missing",
                )
            })?;
            c.timeline.pose_into(motion, seconds, mesh)
        } else {
            self.pose(world, clip, seconds);
            Ok(())
        }
    }

    /// Keep the exact previous world on screen until a replacement tile
    /// window is ready. No repeated copy of the previous meshes.
    pub(super) fn retain_until_ready(&mut self, old: &mut Self, world: Generated) {
        if let Some(l) = &mut self.landscape {
            l.fallback = Some(
                old.landscape
                    .as_mut()
                    .and_then(|x| x.fallback.take())
                    .unwrap_or(world),
            );
        }
    }

    pub(super) fn visible_world<'a>(&'a self, base: &'a Generated) -> &'a Generated {
        self.landscape
            .as_ref()
            .and_then(|l| l.fallback.as_ref())
            .unwrap_or(base)
    }

    pub(super) fn update(&mut self, world: &mut Generated, camera: &Camera, height: u32) -> bool {
        let Some(l) = &mut self.landscape else {
            return false;
        };
        // Present an already completed window before dispatching a newer
        // demand, so continuous travel does not starve all presentation.
        let changed = l.streamer.poll_into(&mut world.meshes, l.first);
        if changed {
            l.fallback = None;
        }
        let now = Instant::now();
        let coalesce = l.streamer.stats().loading
            && l.last_request
                .is_some_and(|t| now - t < Duration::from_millis(120));
        if !coalesce && l.streamer.request_visible(camera, height.max(1)) {
            l.last_request = Some(now);
        }
        changed
    }

    pub(super) fn pending(&self) -> bool {
        self.landscape
            .as_ref()
            .is_some_and(|l| l.streamer.stats().loading)
    }

    pub(super) fn terrain_text(&self) -> Option<String> {
        self.landscape.as_ref().map(|l| {
            let s = l.streamer.stats();
            let [x, z] = s.center;
            if s.generation == 0 && !s.loading {
                return String::from("Terrain needs a nearby view / R: reset");
            }
            if s.loading {
                format!("Loading ({x}, {z})  /  {} tiles resident", s.chunks)
            } else {
                format!(
                    "Tile ({x}, {z})  /  {} tiles  /  {:.1}k tris",
                    s.chunks,
                    s.triangles as f32 / 1000.
                )
            }
        })
    }

    pub(super) fn memory_bytes(&self) -> usize {
        self.humans.capacity() * size_of::<HumanSlot>()
            + self.creatures.capacity() * size_of::<CreatureSlot>()
            + self
                .creatures
                .iter()
                .map(|c| c.actor.capacity())
                .sum::<usize>()
            + self
                .creature
                .as_ref()
                .map_or(0, |c| c.timeline.memory_bytes())
            + self.static_bends.capacity() * size_of::<(usize, std::ops::Range<usize>)>()
            + self.base_color.capacity() * size_of::<(usize, std::ops::Range<usize>)>()
            + self.static_materials.capacity() * size_of::<(usize, usize)>()
            + self.proposal_primitives.capacity() * size_of::<(usize, usize)>()
            + self
                .humans
                .iter()
                .map(|slot| slot.actor.capacity())
                .sum::<usize>()
            + self
                .character
                .as_ref()
                .map_or(0, |c| c.animator.memory_bytes())
            + self.stock_top.as_ref().map_or(0, |t| {
                t.actor.capacity()
                    + t.evaluator
                        .as_deref()
                        .map_or(0, |held| size_of::<HeldStockTop>() + held.memory_bytes())
            })
            + self.landscape.as_ref().map_or(0, |l| {
                l.fallback.as_ref().map_or(0, Generated::memory_bytes)
                    + l.streamer.stats().cache_bytes
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn animated_pose_reuses_its_mesh_and_does_not_change_static_geometry() {
        let scene = Scene::parse(include_str!("../examples/human.scene.json")).unwrap();
        let (mut world, preview) = Preview::prepare(&scene, false).unwrap();
        assert!(preview.has_character() && !preview.is_live());
        let static_mesh = world.meshes[0].clone();
        let rig_mesh = &world.meshes[1];
        let positions = rig_mesh.vertices.as_ptr();
        let indices = rig_mesh.indices.as_ptr();
        let prior = rig_mesh.vertices.clone();
        preview.pose(&mut world, Clip::Walk, 0.38);
        assert_eq!(world.meshes[0], static_mesh);
        assert_eq!(positions, world.meshes[1].vertices.as_ptr());
        assert_eq!(indices, world.meshes[1].indices.as_ptr());
        assert!(world.meshes[1]
            .vertices
            .iter()
            .zip(prior)
            .any(|(a, b)| a.position != b.position));
    }

    #[test]
    fn sole_actor_keeps_original_mesh_order_and_preview_pixels() {
        let mut scene = Scene::parse(include_str!("../examples/human.scene.json")).unwrap();
        scene.objects[0].position = glam::Vec3::new(0.43, 0.71, -0.19);
        scene.objects.swap(0, 1); // Default inspector focus is on ground.
        let actor = &scene.objects[1];
        let old = Animator::new(actor).unwrap();
        let mut legacy = scene.generate_excluding(&[actor.id.as_str()]).unwrap();
        legacy.meshes.push(old.bind_mesh());
        let (mut current, preview) = Preview::prepare(&scene, false).unwrap();
        assert_eq!(preview.active_actor(), Some(actor.id.as_str()));
        assert_eq!(legacy.meshes, current.meshes);
        old.pose_into(Clip::Wave, 0.79, legacy.meshes.last_mut().unwrap());
        preview.pose(&mut current, Clip::Wave, 0.79);
        let mut renderer = crate::render::Renderer::new();
        let reference = renderer
            .render(&legacy, &scene.camera, 72, 64)
            .unwrap()
            .to_vec();
        let observed = renderer.render(&current, &scene.camera, 72, 64).unwrap();
        assert_eq!(observed, reference.as_slice());
    }

    #[test]
    fn live_target_switch_leaves_queued_world_pending_and_resident_tiles_in_place() {
        let mut scene = Scene::parse(include_str!("../examples/human.scene.json")).unwrap();
        let mut second = scene.objects[0].clone();
        second.id = "live_second".to_owned();
        second.position = glam::Vec3::new(2., 0.2, -0.4);
        scene.objects.push(second);
        let mut terrain = Scene::parse(include_str!("../examples/terrain.scene.json")).unwrap();
        scene.objects.append(&mut terrain.objects);
        scene.camera = terrain.camera;

        let (finite, mut old) = Preview::prepare(&scene, false).unwrap();
        let finite_meshes = finite.meshes.clone();
        let (mut base, mut live) = Preview::prepare(&scene, true).unwrap();
        let first = live.landscape.as_ref().unwrap().first;
        live.retain_until_ready(&mut old, finite);
        assert!(live.actor_waits_for_terrain());
        // Schedule the real worker only once; it has no visible result yet.
        assert!(!live.update(&mut base, &scene.camera, 720));
        assert!(live.pending());
        let request = live.landscape.as_ref().unwrap().last_request.unwrap();
        assert!(live.select_actor(&scene, &mut base, "live_second").unwrap());
        assert!(live.actor_waits_for_terrain() && live.pending());
        assert_eq!(live.landscape.as_ref().unwrap().last_request, Some(request));
        assert_eq!(live.active_actor(), Some("live_second"));
        live.pose(&mut base, Clip::Wave, 0.79);
        assert_eq!(live.visible_world(&base).meshes, finite_meshes);

        let started = Instant::now();
        while !live.update(&mut base, &scene.camera, 720) {
            assert!(
                started.elapsed() < Duration::from_secs(5),
                "worker did not publish original request"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        let l = live.landscape.as_ref().unwrap();
        let stats = l.streamer.stats();
        assert_eq!(l.first, first);
        assert!(!live.actor_waits_for_terrain() && !stats.loading);
        let second_slot = live
            .humans
            .iter()
            .find(|s| s.actor == "live_second")
            .unwrap()
            .mesh_index;
        let model = Animator::new(&scene.objects[2])
            .unwrap()
            .mesh_at(Clip::Wave, 0.79);
        assert_eq!(live.visible_world(&base).meshes[second_slot], model);
        let tile_ptrs = base.meshes[first..]
            .iter()
            .map(|tile| (tile.vertices.as_ptr(), tile.indices.as_ptr()))
            .collect::<Vec<_>>();
        assert!(!tile_ptrs.is_empty());
        assert!(live
            .select_actor(&scene, &mut base, "adult_manikin")
            .unwrap());
        live.pose(&mut base, Clip::Idle, 0.21);
        let l = live.landscape.as_ref().unwrap();
        assert_eq!(l.first, first);
        let after = l.streamer.stats();
        assert_eq!(
            (after.generation, after.center, after.cache_bytes),
            (stats.generation, stats.center, stats.cache_bytes)
        );
        assert!(!after.loading);
        assert!(base.meshes[first..]
            .iter()
            .zip(tile_ptrs)
            .all(|(tile, p)| (tile.vertices.as_ptr(), tile.indices.as_ptr()) == p));
    }

    #[test]
    fn finished_terrain_swap_keeps_rig_prefix_valid() {
        let mut scene = Scene::parse(include_str!("../examples/human.scene.json")).unwrap();
        let mut terrain = Scene::parse(include_str!("../examples/terrain.scene.json")).unwrap();
        scene.objects.append(&mut terrain.objects);
        scene.camera = terrain.camera;
        let (authored, mut previous) = Preview::prepare(&scene, false).unwrap();
        let full_count = authored.meshes.len();
        let (mut base, mut preview) = Preview::prepare(&scene, true).unwrap();
        let permanent = base.meshes.len();
        assert_eq!(permanent, 2);
        preview.retain_until_ready(&mut previous, authored);
        assert_eq!(preview.visible_world(&base).meshes.len(), full_count);
        let start = Instant::now();
        while !preview.update(&mut base, &scene.camera, 720) {
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "terrain worker did not finish"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(!preview.pending());
        assert!(preview.visible_world(&base).meshes.len() > permanent);
        let old = base.meshes[1].vertices.as_ptr();
        let tile = base.meshes[permanent].vertices.as_ptr();
        preview.pose(&mut base, Clip::Run, 0.22);
        assert_eq!(old, base.meshes[1].vertices.as_ptr());
        assert_eq!(tile, base.meshes[permanent].vertices.as_ptr());
    }
}

#[cfg(test)]
#[path = "desktop_stock_view_tests.rs"]
mod stock_view_tests;

#[cfg(test)]
mod r147_head_cast {
    use super::*;
    use serde_json::{json, Value};
    #[test]
    fn ten_pigmented_heads_render_and_restore_their_own_shape_across_retargeting() {
        let mut doc: Value =
            serde_json::from_str(include_str!("../examples/human.scene.json")).unwrap();
        let base = doc["objects"][0].clone();
        doc["objects"]=json!((0..10).map(|k|{
            let mut o=base.clone();o["id"]=json!(format!("cast{k}"));
            o["position"]=json!([(k as f32-4.5)*0.43,0.,0.]);
            o["geometry"]["facial_form"]=json!({"jaw_width":0,"cheek_depth":0,"skull_width":(k as f32-4.5)/6.,"asymmetry":(k as f32-4.5)/7.,"hair_volume":0.92,"eye_size":0.78,"smile":k as f32/10.});
            o
        }).collect::<Vec<_>>());
        let scene = Scene::parse(&doc.to_string()).unwrap();
        let (mut world, mut preview) = Preview::prepare(&scene, false).unwrap();
        assert_eq!(10, preview.humans.len());
        let rgb: usize = world
            .meshes
            .iter()
            .map(|m| m.vertex_rgb.as_ref().map_or(0, |v| v.len()))
            .sum();
        assert_eq!(rgb, 10 * crate::character::budget().0);
        let mut r = crate::render::Renderer::new();
        assert!(
            r.render(&world, &world.camera, 64, 64).is_ok(),
            "ten procedural heads fit the scene vertex budget"
        );
        let index = preview.humans[4].mesh_index;
        let old = world.meshes[index].clone();
        assert!(preview.select_actor(&scene, &mut world, "cast4").unwrap());
        preview.pose(&mut world, Clip::Walk, 0.42);
        assert!(world.meshes[index].vertices != old.vertices);
        assert!(preview.select_actor(&scene, &mut world, "cast8").unwrap());
        assert_eq!(
            world.meshes[index], old,
            "switching animation focus must retain this actor's sculpt and color"
        );
    }
}
