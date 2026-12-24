//! One borrowed, fully checked external rig for all poses in a sequence.
use super::super::{
    actor_placement::Translation,
    actor_pose_scope::{self as saved, ArmJoint, ArmZ, Selection},
};
use super::{
    blend_two, check_bind_count, check_indices, check_posed_position, check_vertex, checked_bind,
    clip_infos, distinct, global_matrices, influences, invalid, joint_slots, pose_joint,
    pose_single, raw_vertex, resolve_frame, select_clip, validate_animations, ClipInfo,
    DirectLayout, DirectOpen, DirectProfile, Influence, OpenProfile, PortableProfile, RigSurface,
    Role, Sampling, Skeleton, Span, Tr, Track, ValidatedAnimation, WeightMode, WideInfluence,
    DIRECT_MAX_INPUT, DIRECT_MAX_JOINTS, DIRECT_MAX_NODES, MAX_NODES,
};
use crate::{
    error,
    scene::{static_mesh, Camera, Generated, Light, Mesh, Placement, Vertex},
    Result,
};
use glam::{DMat3, DMat4, DQuat, Vec3};
use std::sync::Arc;

#[cfg(all(test, feature = "desktop"))]
#[path = "skeletal_playback_buffer_tests.rs"]
pub(in super::super) mod buffer_tests;

#[path = "person_place_profile.rs"]
mod person_place_profile;

const ONE: u8 = u8::MAX;
const WIDE: u8 = u8::MAX - 1;
const _: () = assert!(DIRECT_MAX_JOINTS <= WIDE as usize);

// Store only the resolved slots and original float weights, not a second
// bind mesh or copies of the input's decoded animation rows.
struct PreparedInfluence {
    weights: [f32; 2],
    slots: [u8; 2],
}

struct PreparedMesh<'a> {
    surface: RigSurface,
    position: Span<'a>,
    normal: Span<'a>,
    indices: Vec<u32>,
    weights: Vec<PreparedInfluence>,
    // Only 3/4-lane rows have extra storage. The existing per-vertex
    // allocation and exact Single/Two math stay unchanged.
    wide: Vec<WideInfluence>,
    vertex_rgb: Option<Arc<Vec<Vec3>>>,
}

#[derive(Clone, Copy)]
enum PosedMeshPolicy {
    NativeCompatible,
    DirectAuthored,
}

pub(crate) struct PreparedClip<'a, const N: usize = MAX_NODES> {
    pub(crate) animation: String,
    pub(crate) blended_vertices: usize,
    pub(crate) wide_vertices: [usize; 2],
    pub(crate) validated_track_rows: usize,
    pub(crate) validated_timeline_rows: usize,
    pub(crate) material_order: Option<[usize; 2]>,
    pub(crate) mesh_root_order: Option<[usize; 2]>,
    pub(crate) clips: Option<[ClipInfo; 2]>,
    skeleton: Skeleton<N>,
    times: Span<'a>,
    tracks: Vec<Track<'a>>,
    joints_and_binds: Vec<(usize, DMat4)>,
    meshes: Vec<PreparedMesh<'a>>,
    mesh_policy: PosedMeshPolicy,
}

pub(in super::super) type DirectPreparedClip<'a> = PreparedClip<'a, DIRECT_MAX_NODES>;

// Two-clip review and actor placement retain an alternate validated timeline.
// It shares every prepared mesh, skin and bind with the initially named clip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in super::super) enum ViewClipSlot {
    Initial,
    Other,
}

pub(in super::super) struct ViewTimeline<'a> {
    pub(in super::super) name: &'a str,
    times: Span<'a>,
}

impl ViewTimeline<'_> {
    pub(in super::super) fn time(&self, key: usize) -> f64 {
        f64::from(self.times.float::<1>(key)[0])
    }

    #[cfg(feature = "desktop")]
    pub(in super::super) fn keys(&self) -> usize {
        self.times.count
    }

    #[cfg(feature = "desktop")]
    pub(in super::super) fn extent(&self) -> (f64, f64) {
        (self.time(0), self.time(self.keys() - 1))
    }
}

struct OtherViewClip<'a> {
    name: String,
    motion: ValidatedAnimation<'a>,
}

pub(in super::super) struct DirectViewRig<'a> {
    initial: DirectPreparedClip<'a>,
    other: Option<OtherViewClip<'a>>,
}

impl<'a> DirectViewRig<'a> {
    pub(in super::super) fn from_glb(bytes: &'a [u8], name: &str) -> Result<Self> {
        let parsed = DirectProfile::new_bounded(bytes, DIRECT_MAX_INPUT)?;
        let (open, _) = parsed.open_direct()?;
        Self::from_open(open, name)
    }

    fn from_open(open: DirectOpen<'_, 'a>, name: &str) -> Result<Self> {
        let mut other = None;
        let initial = PreparedClip::from_open_retaining(
            open,
            Some(name),
            WeightMode::BlendFour,
            PosedMeshPolicy::DirectAuthored,
            |name, motion| {
                other = Some(OtherViewClip {
                    name: name.into(),
                    motion,
                });
            },
        )?;
        Ok(Self { initial, other })
    }

    fn spans_for(&self, clip: &str) -> Option<(Span<'a>, &[Track<'a>])> {
        if self.initial.animation == clip {
            Some((self.initial.times, &self.initial.tracks))
        } else {
            self.other
                .as_ref()
                .filter(|other| other.name == clip)
                .map(|other| (other.motion.times, other.motion.tracks.as_slice()))
        }
    }

    pub(in super::super) fn base(&self) -> &DirectPreparedClip<'a> {
        &self.initial
    }

    pub(in super::super) fn timeline(&self, slot: ViewClipSlot) -> Option<ViewTimeline<'_>> {
        match slot {
            ViewClipSlot::Initial => Some(ViewTimeline {
                name: &self.initial.animation,
                times: self.initial.times,
            }),
            ViewClipSlot::Other => self.other.as_ref().map(|other| ViewTimeline {
                name: &other.name,
                times: other.motion.times,
            }),
        }
    }

    pub(in super::super) fn pose(
        &self,
        slot: ViewClipSlot,
        time: f64,
        scratch: &mut PoseScratch,
    ) -> Result<Pose> {
        match slot {
            ViewClipSlot::Initial => self.initial.pose(time, scratch),
            ViewClipSlot::Other => {
                let other = self.other.as_ref().ok_or_else(|| {
                    invalid("animations", "no other authored clip in this source")
                })?;
                self.initial.pose_spans(
                    Sampling::Time(time),
                    other.motion.times,
                    &other.motion.tracks,
                    scratch,
                    ArmZ::default(),
                )
            }
        }
    }
}

/// Construction checks the supported shape before any pose correction can
/// reach the generic evaluator.
pub(in super::super) struct SavedPoseRig<'a>(DirectViewRig<'a>, [bool; 2]);

impl<'a> SavedPoseRig<'a> {
    pub(in super::super) fn open(bytes: &'a [u8], name: &str) -> Result<(Self, DirectLayout)> {
        let parsed = DirectProfile::new_bounded(bytes, DIRECT_MAX_INPUT)?;
        let (open, layout) = parsed.open_direct()?;
        let nodes = &parsed.doc.nodes;
        let scope = || saved_scope("expected the bounded Bo in-place Walk/Run rig profile");
        if layout.nodes != 203
            || layout.mesh_root_order.len() != 40
            || open.skin.joints.len() != 163
            || open.skin.skeleton != 0
            || !open.skin.joints.iter().copied().eq(0..163)
        {
            return Err(scope());
        }
        // Confirm exact ownership and ancestry on the validated joint tree,
        // never infer the editable node from a user-supplied ordinal.
        let names = [
            (0, "root"),
            (ArmJoint::Upper.node(), ArmJoint::Upper.name()),
            (77, "upperarm02.R"),
            (ArmJoint::Lower.node(), ArmJoint::Lower.name()),
            (79, "lowerarm02.R"),
            (80, "wrist.R"),
        ];
        for (i, label) in names {
            if nodes[i].name.as_deref() != Some(label)
                || nodes
                    .iter()
                    .filter(|n| n.name.as_deref() == Some(label))
                    .count()
                    != 1
            {
                return Err(scope());
            }
        }
        for i in 76..80 {
            if !nodes[i].children.iter().copied().eq([i + 1]) {
                return Err(scope());
            }
        }
        let rig = DirectViewRig::from_open(open, name)?;
        if !rig.initial.is_walk_run_pair()
            || rig.initial.vertices() != 25_381
            || rig.initial.triangles() != 48_789
        {
            return Err(scope());
        }
        let (times, tracks) = rig.spans_for("Walk").ok_or_else(scope)?;
        if times.count != 48
            || times.float::<1>(saved::LEGACY.key)[0].to_bits() != saved::TIME_BITS
            || !bounded_in_place(tracks)
        {
            return Err(scope());
        }
        let (times, tracks) = rig.spans_for("Run").ok_or_else(scope)?;
        if times.count != 33 || !bounded_in_place(tracks) {
            return Err(scope());
        }
        let live = ArmJoint::ALL.map(|joint| {
            let slot = joint.node() as u8; // palette/node identity checked above
            rig.initial.meshes.iter().any(|m| {
                m.weights.iter().any(|r| r.slots.contains(&slot))
                    || m.wide.iter().any(|r| {
                        r.slots
                            .iter()
                            .zip(r.weights)
                            .any(|(&s, w)| s == slot && w > 0.)
                    })
            })
        });
        if !live[ArmJoint::Lower.slot()] {
            return Err(saved_scope(
                "lowerarm01.R must have a positive vertex weight",
            ));
        }
        Ok((Self(rig, live), layout))
    }

    pub(in super::super) fn view(&self) -> &DirectViewRig<'a> {
        &self.0
    }

    pub(in super::super) fn into_base(self) -> DirectPreparedClip<'a> {
        self.0.initial
    }

    pub(in super::super) fn time_word(&self, at: Selection) -> Result<u32> {
        let (times, _) = self
            .0
            .spans_for(at.clip.name())
            .expect("validated clip pair");
        if at.key >= times.count {
            return Err(error(
                "actor_pose_scope",
                "--key",
                "key is outside the validated authored clip",
            ));
        }
        Ok(times.float::<1>(at.key)[0].to_bits())
    }

    pub(in super::super) fn check_joint(&self, at: Selection, joint: ArmJoint) -> Result<()> {
        let (_, tracks) = self
            .0
            .spans_for(at.clip.name())
            .expect("validated clip pair");
        if !self.1[joint.slot()]
            || !tracks
                .iter()
                .any(|t| t.node == joint.node() && t.role == Role::Rotation)
        {
            return Err(saved_scope("requested arm joint has no positive weight or authored rotation in the selected clip"));
        }
        Ok(())
    }

    pub(in super::super) fn at_authored(
        &self,
        at: Selection,
        arm: ArmZ,
        scratch: &mut PoseScratch,
    ) -> Result<Pose> {
        self.time_word(at)?;
        for joint in ArmJoint::ALL {
            if arm.for_joint(joint).has_edit() {
                self.check_joint(at, joint)?;
            }
        }
        let (times, tracks) = self
            .0
            .spans_for(at.clip.name())
            .expect("validated clip pair");
        self.0
            .initial
            .pose_spans(Sampling::Key(at.key), times, tracks, scratch, arm)
    }
}

fn saved_scope(why: &'static str) -> crate::SceneError {
    error("actor_pose_scope", "--actor-project", why)
}

fn bounded_in_place(tracks: &[Track<'_>]) -> bool {
    if tracks.len() != 14
        || !tracks
            .iter()
            .any(|t| t.node == ArmJoint::Lower.node() && t.role == Role::Rotation)
    {
        return false;
    }
    let Some(root) = tracks
        .iter()
        .find(|t| t.node == 0 && t.role == Role::Translation)
    else {
        return false;
    };
    let origin = root.output.float::<3>(0);
    origin.map(f32::to_bits)
        == root
            .output
            .float::<3>(root.output.count - 1)
            .map(f32::to_bits)
        && (0..root.output.count).all(|key| {
            let at = root.output.float::<3>(key);
            (at[0] - origin[0]).abs().max((at[2] - origin[2]).abs()) <= 0.10
        })
}

pub(crate) struct PoseScratch {
    locals: Vec<Tr>,
    palette: Vec<(DMat4, DMat3)>,
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
}

#[cfg(all(test, feature = "desktop"))]
impl PoseScratch {
    pub(in super::super) fn joint_palette(&self) -> impl Iterator<Item = [f64; 16]> + '_ {
        self.palette
            .iter()
            .map(|(matrix, _)| matrix.to_cols_array())
    }
}

pub(crate) struct Pose {
    pub(crate) meshes: Vec<Mesh>,
    pub(crate) interval: [usize; 2],
    pub(crate) min: Vec3,
    pub(crate) max: Vec3,
}

struct PosedFrame {
    interval: [usize; 2],
    min: Vec3,
    max: Vec3,
}

enum PoseMeshes<'m> {
    Fresh(&'m mut Vec<Mesh>),
    ReuseDirect(&'m mut [Mesh]),
}

/// Private APNG draw state, tied to the exact clip and its already checked
/// first pose. The encoder can only borrow complete frames; no geometry from
/// this arena is published, nor can a different clip reuse its topology.
pub(in super::super) struct ApngPoseSequence<'clip, 'asset, const N: usize> {
    clip: &'clip PreparedClip<'asset, N>,
    scratch: PoseScratch,
    world: Generated,
    times: std::slice::Iter<'clip, f64>,
    first: Option<[usize; 2]>,
    translation: Translation,
    actor_start: usize,
}

impl<'clip, 'asset, const N: usize> ApngPoseSequence<'clip, 'asset, N> {
    pub(in super::super) fn new(
        clip: &'clip PreparedClip<'asset, N>,
        times: &'clip [f64],
        first_view: impl FnOnce(&Pose) -> (Camera, Light),
    ) -> Result<Self> {
        let mut times = times.iter();
        let time = *times.next().expect("validated nonempty APNG grid");
        let mut scratch = clip.scratch();
        #[cfg(all(test, feature = "desktop"))]
        let pose_start = buffer_tests::clock();
        let pose = clip.pose(time, &mut scratch)?;
        #[cfg(all(test, feature = "desktop"))]
        buffer_tests::pose_done(clip, &scratch, &pose.meshes, [0; 3], pose_start);
        let (camera, light) = first_view(&pose);
        Ok(Self {
            clip,
            scratch,
            world: Generated {
                meshes: pose.meshes,
                camera,
                light,
            },
            times,
            first: Some(pose.interval),
            translation: Translation::default(),
            actor_start: 0,
        })
    }

    pub(in super::super) fn placed(mut self, translation: Translation) -> Result<Self> {
        // The camera was framed above from the untouched first source pose.
        translation.apply(&mut self.world.meshes)?;
        self.translation = translation;
        Ok(self)
    }

    pub(in super::super) fn with_static_place(mut self, mut context: Generated) -> Result<Self> {
        if self.actor_start != 0
            || !matches!(self.clip.mesh_policy, PosedMeshPolicy::DirectAuthored)
        {
            return Err(error(
                "person_place_actor_scope",
                "--asset",
                "expected one checked direct actor sequence",
            ));
        }
        // Move the static and actor owners into one RenderWorld. Only the
        // dynamic suffix may be overwritten by skinning or translation.
        self.actor_start = context.meshes.len();
        context.meshes.append(&mut self.world.meshes);
        self.world = context;
        Ok(self)
    }

    pub(in super::super) fn view(&self) -> (Camera, Light) {
        (self.world.camera, self.world.light)
    }

    pub(in super::super) fn next_frame(
        &mut self,
        #[cfg(all(test, feature = "desktop"))] prior_raster: [usize; 2],
    ) -> Result<Option<(&Generated, [usize; 2])>> {
        if let Some(first) = self.first.take() {
            return Ok(Some((&self.world, first)));
        }
        let Some(&time) = self.times.next() else {
            return Ok(None);
        };
        let clip = self.clip;
        let scratch = &mut self.scratch;
        #[cfg(all(test, feature = "desktop"))]
        let pose_start = buffer_tests::clock();
        let interval = match clip.mesh_policy {
            PosedMeshPolicy::DirectAuthored => clip
                .pose_meshes(
                    Sampling::Time(time),
                    clip.times,
                    &clip.tracks,
                    scratch,
                    PoseMeshes::ReuseDirect(&mut self.world.meshes[self.actor_start..]),
                    ArmZ::default(),
                )
                .map(|frame| {
                    // The legacy pose-allocation probe accounts for the
                    // owning Vec's capacity; a combined shot has a different
                    // ownership shape and its own exact raw witness.
                    #[cfg(all(test, feature = "desktop"))]
                    if self.actor_start == 0 {
                        buffer_tests::pose_done(
                            clip,
                            scratch,
                            &self.world.meshes,
                            [0, prior_raster[0], prior_raster[1]],
                            pose_start,
                        );
                    }
                    frame.interval
                }),
            PosedMeshPolicy::NativeCompatible => {
                // The portable snapshot path retains its existing allocation
                // and validation lifetimes; reuse is for direct authored draws.
                self.world.meshes.clear();
                clip.pose(time, scratch).map(|pose| {
                    #[cfg(all(test, feature = "desktop"))]
                    buffer_tests::pose_done(
                        clip,
                        scratch,
                        &pose.meshes,
                        [
                            self.world.meshes.capacity() * std::mem::size_of::<Mesh>(),
                            prior_raster[0],
                            prior_raster[1],
                        ],
                        pose_start,
                    );
                    self.world.meshes = pose.meshes;
                    pose.interval
                })
            }
        };
        let interval = interval.and_then(|interval| {
            self.translation
                .apply(&mut self.world.meshes[self.actor_start..])?;
            Ok(interval)
        });
        match interval {
            Ok(interval) => Ok(Some((&self.world, interval))),
            Err(error) => {
                // A failed deformation may have overwritten private rows;
                // never return them, including if this sequence is polled again.
                self.times = [].iter();
                Err(error)
            }
        }
    }
}

impl<'a> PreparedClip<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Result<Self> {
        Self::with_name(bytes, None)
    }

    pub(crate) fn with_name(bytes: &'a [u8], name: Option<&str>) -> Result<Self> {
        Self::with_name_and_mode(bytes, name, WeightMode::BlendTwo)
    }

    pub(in super::super) fn with_name_and_mode(
        bytes: &'a [u8],
        name: Option<&str>,
        mode: WeightMode,
    ) -> Result<Self> {
        let parsed = PortableProfile::new(bytes)?;
        Self::from_open(
            parsed.open()?,
            name,
            mode,
            PosedMeshPolicy::NativeCompatible,
        )
    }
}

impl<'a> PreparedClip<'a, DIRECT_MAX_NODES> {
    pub(in super::super) fn from_glb(bytes: &'a [u8], name: &str) -> Result<(Self, DirectLayout)> {
        let parsed = DirectProfile::new_bounded(bytes, DIRECT_MAX_INPUT)?;
        let (open, layout) = parsed.open_direct()?;
        Ok((
            Self::from_open(
                open,
                Some(name),
                WeightMode::BlendFour,
                PosedMeshPolicy::DirectAuthored,
            )?,
            layout,
        ))
    }
}

impl<'a, const N: usize> PreparedClip<'a, N> {
    fn from_open<const J: usize, const T: usize>(
        open: OpenProfile<'_, 'a, J, T, N>,
        name: Option<&str>,
        mode: WeightMode,
        mesh_policy: PosedMeshPolicy,
    ) -> Result<Self> {
        Self::from_open_retaining(open, name, mode, mesh_policy, |_, _| {})
    }

    fn from_open_retaining<const J: usize, const T: usize>(
        open: OpenProfile<'_, 'a, J, T, N>,
        name: Option<&str>,
        mode: WeightMode,
        mesh_policy: PosedMeshPolicy,
        retain_other: impl FnOnce(&str, ValidatedAnimation<'a>),
    ) -> Result<Self> {
        let OpenProfile {
            skin,
            animations,
            mut skeleton,
            mut spans,
            meshes: source,
            inverse,
            material_order,
            mesh_root_order,
        } = open;
        let selected = select_clip(animations, name, false)?;
        let mut checked = validate_animations(animations, &mut skeleton, &mut spans)?;
        let clips = clip_infos(animations, &checked);
        let validated_track_rows = checked.iter().map(|clip| clip.track_rows).sum();
        let validated_timeline_rows = checked.iter().map(|clip| clip.times.count).sum();
        let ValidatedAnimation { times, tracks, .. } = checked.swap_remove(selected);
        if let Some(other) = checked.pop() {
            // The closed direct/portable profiles admit at most two clips.
            retain_other(&animations[1 - selected].name, other);
        }
        drop(checked);
        spans.complete()?;
        check_bind_count(skin, inverse)?;
        let joints_and_binds: Vec<_> = skin
            .joints
            .iter()
            .enumerate()
            .map(|(i, &joint)| Ok((joint, checked_bind(inverse, i)?)))
            .collect::<Result<_>>()?;
        let mut blended_vertices = 0;
        let mut wide_vertices = [0; 2];
        let mut meshes = Vec::with_capacity(source.len());
        for (ordinal, geometry) in source.into_iter().enumerate() {
            let mut weights = Vec::with_capacity(geometry.position.count);
            let mut wide = Vec::new();
            for i in 0..geometry.position.count {
                let values = geometry.weight.float::<4>(i);
                let influence = influences(values, mode)?;
                let slots = joint_slots(geometry.joint, i, joints_and_binds.len())?;
                check_vertex(raw_vertex(geometry.position, geometry.normal, i))?;
                let row = match influence {
                    Influence::Single(lane) => PreparedInfluence {
                        // Both profiles reserve 254 and 255 as private sentinels.
                        slots: [slots[lane] as u8, ONE],
                        weights: [1., 0.],
                    },
                    Influence::Two { lanes, weights, .. } => {
                        let [a, b] = lanes.map(|lane| slots[lane]);
                        distinct(a, b)?;
                        blended_vertices += 1;
                        PreparedInfluence {
                            slots: [a as u8, b as u8],
                            // These values were only promoted from f32, not changed.
                            weights: weights.map(|w| w as f32),
                        }
                    }
                    Influence::Wide { lanes, count } => {
                        wide.push(WideInfluence::new(lanes, count, slots, values)?);
                        blended_vertices += 1;
                        wide_vertices[count - 3] += 1;
                        PreparedInfluence {
                            slots: [WIDE, ONE],
                            weights: [0.; 2],
                        }
                    }
                };
                weights.push(row);
            }
            let indices = check_indices(geometry.index, geometry.position.count)?;
            if matches!(mesh_policy, PosedMeshPolicy::DirectAuthored) {
                // Both the ordered indices and parallel vertex count are
                // immutable after preparation. Every posed frame keeps them.
                let mut referenced = vec![false; geometry.position.count];
                for &index in &indices {
                    referenced[index as usize] = true; // bounded by check_indices
                }
                if let Some(row) = referenced.iter().position(|used| !used) {
                    return Err(error(
                        "invalid_mesh",
                        format!("objects[{ordinal}].geometry.positions[{row}]"),
                        "unreferenced vertex",
                    ));
                }
            }
            meshes.push(PreparedMesh {
                surface: geometry.surface,
                position: geometry.position,
                normal: geometry.normal,
                indices,
                weights,
                wide,
                vertex_rgb: geometry.vertex_rgb,
            });
        }
        Ok(Self {
            animation: animations[selected].name.clone(),
            blended_vertices,
            wide_vertices,
            validated_track_rows,
            validated_timeline_rows,
            material_order,
            mesh_root_order,
            clips,
            skeleton,
            times,
            tracks,
            joints_and_binds,
            meshes,
            mesh_policy,
        })
    }

    pub(crate) fn scratch(&self) -> PoseScratch {
        let longest = self
            .meshes
            .iter()
            .map(|mesh| mesh.position.count)
            .max()
            .unwrap_or(0);
        PoseScratch {
            locals: self.skeleton.locals.clone(),
            palette: Vec::with_capacity(self.joints_and_binds.len()),
            positions: Vec::with_capacity(longest),
            normals: Vec::with_capacity(longest),
        }
    }

    pub(in super::super) fn is_walk_run_pair(&self) -> bool {
        self.clips.as_ref().is_some_and(|[a, b]| {
            matches!(
                (a.name.as_str(), b.name.as_str()),
                ("Walk", "Run") | ("Run", "Walk")
            )
        })
    }

    pub(crate) fn extent(&self) -> (f64, f64) {
        (self.time(0), self.time(self.keys() - 1))
    }

    pub(in super::super) fn time(&self, key: usize) -> f64 {
        f64::from(self.times.float::<1>(key)[0])
    }

    pub(crate) fn keys(&self) -> usize {
        self.times.count
    }
    pub(crate) fn joints(&self) -> usize {
        self.joints_and_binds.len()
    }
    pub(crate) fn vertices(&self) -> usize {
        self.meshes.iter().map(|mesh| mesh.position.count).sum()
    }
    pub(crate) fn triangles(&self) -> usize {
        self.meshes.iter().map(|mesh| mesh.indices.len() / 3).sum()
    }

    pub(crate) fn double_sided_primitives(&self) -> usize {
        self.meshes
            .iter()
            .filter(|mesh| mesh.surface.double_sided)
            .count()
    }

    pub(crate) fn vertex_color_rows(&self) -> usize {
        self.meshes
            .iter()
            .filter_map(|m| m.vertex_rgb.as_ref())
            .map(|rgb| rgb.len())
            .sum()
    }

    pub(crate) fn pose(&self, time: f64, scratch: &mut PoseScratch) -> Result<Pose> {
        self.pose_spans(
            Sampling::Time(time),
            self.times,
            &self.tracks,
            scratch,
            ArmZ::default(),
        )
    }

    fn pose_spans(
        &self,
        sample: Sampling,
        times: Span<'a>,
        tracks: &[Track<'a>],
        scratch: &mut PoseScratch,
        arm: ArmZ,
    ) -> Result<Pose> {
        let mut meshes = Vec::new();
        let PosedFrame { interval, min, max } = self.pose_meshes(
            sample,
            times,
            tracks,
            scratch,
            PoseMeshes::Fresh(&mut meshes),
            arm,
        )?;
        Ok(Pose {
            meshes,
            interval,
            min,
            max,
        })
    }

    fn pose_meshes(
        &self,
        sample: Sampling,
        times: Span<'a>,
        tracks: &[Track<'a>],
        scratch: &mut PoseScratch,
        mut output: PoseMeshes<'_>,
        arm: ArmZ,
    ) -> Result<PosedFrame> {
        let frame = resolve_frame(times, sample)
            .ok_or_else(|| invalid("animations.time", "playback frame is outside the clip"))?;
        scratch.locals.copy_from_slice(&self.skeleton.locals);
        for &track in tracks {
            track.apply_checked(frame, &mut scratch.locals);
        }
        if arm.has_edit() {
            debug_assert_eq!(frame.interval[0], frame.interval[1]);
            for joint in ArmJoint::ALL {
                let edit = arm.for_joint(joint);
                if edit.has_edit() {
                    let current = &mut scratch.locals[joint.node()].rotation;
                    // Each local-axis delta postmultiplies its evaluated
                    // authored local rotation. FK below composes the adjusted
                    // upper arm before its descendants, including the forearm.
                    let delta = DQuat::from_rotation_z(f64::from(edit.degrees()).to_radians());
                    *current = (*current * delta).normalize();
                }
            }
        }
        let global = global_matrices(&self.skeleton, &scratch.locals);
        scratch.palette.clear();
        for &(joint, bind) in &self.joints_and_binds {
            scratch.palette.push(pose_joint(global[joint], bind)?);
        }
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        match &mut output {
            PoseMeshes::Fresh(meshes) => {
                meshes.reserve_exact(self.meshes.len());
                #[cfg(all(test, feature = "desktop"))]
                if matches!(self.mesh_policy, PosedMeshPolicy::DirectAuthored) {
                    buffer_tests::new_mesh_rows(meshes);
                }
            }
            PoseMeshes::ReuseDirect(meshes) => {
                debug_assert!(matches!(self.mesh_policy, PosedMeshPolicy::DirectAuthored));
                debug_assert_eq!(meshes.len(), self.meshes.len());
            }
        }
        for (ordinal, mesh) in self.meshes.iter().enumerate() {
            scratch.positions.clear();
            scratch.normals.clear();
            let mut wide = mesh.wide.iter();
            for (i, row) in mesh.weights.iter().enumerate() {
                let (p, n) = raw_vertex(mesh.position, mesh.normal, i);
                let (p, n) = match row.slots {
                    [WIDE, _] => wide.next().expect("validated wide row").pose(
                        &scratch.palette,
                        p,
                        n.as_dvec3(),
                    )?,
                    [a, ONE] => pose_single(scratch.palette[usize::from(a)], p, n)?,
                    [a, b] => {
                        let [a, b] = [a, b].map(|slot| scratch.palette[usize::from(slot)]);
                        let weights = row.weights.map(f64::from);
                        blend_two([a, b], weights, weights[0] + weights[1], p, n.as_dvec3())?
                    }
                };
                check_posed_position(p)?;
                min = min.min(p);
                max = max.max(p);
                scratch.positions.push(p);
                scratch.normals.push(n);
            }
            debug_assert!(wide.next().is_none());
            let placement = Placement {
                position: Vec3::ZERO,
                material: mesh.surface.material,
            };
            // Keep each local index array and material in original
            // primitive order under the input route's posed mesh policy.
            let extra_path;
            let path = match ordinal {
                0 => "objects[0].geometry",
                1 => "objects[1].geometry",
                _ => {
                    extra_path = format!("objects[{ordinal}].geometry");
                    &extra_path
                }
            };
            match &mut output {
                PoseMeshes::ReuseDirect(meshes) => {
                    let Mesh {
                        indices, vertices, ..
                    } = &mut meshes[ordinal];
                    debug_assert_eq!(vertices.len(), scratch.positions.len());
                    // The certified local topology and all material roles are
                    // from the same prepared clip, still in primitive order.
                    fill_direct_authored_vertices(
                        &placement,
                        &scratch.positions,
                        indices,
                        &scratch.normals,
                        path,
                        vertices,
                    )?;
                }
                PoseMeshes::Fresh(meshes) => {
                    let mut posed = match self.mesh_policy {
                        PosedMeshPolicy::NativeCompatible => static_mesh(
                            &placement,
                            &scratch.positions,
                            &mesh.indices,
                            &scratch.normals,
                            &[],
                            path,
                        )?,
                        PosedMeshPolicy::DirectAuthored => direct_authored_mesh(
                            &placement,
                            &scratch.positions,
                            &mesh.indices,
                            &scratch.normals,
                            path,
                        )?,
                    };
                    // Same opaque authored normals and winding as the saved object;
                    // only the CPU raster handles facing, not skinning or geometry.
                    posed.double_sided = mesh.surface.double_sided;
                    // Vertex order survives posing. The existing raster reads this
                    // authored linear color owner without re-decoding or recoloring it.
                    posed.vertex_rgb = mesh.vertex_rgb.clone();
                    meshes.push(posed);
                }
            }
        }
        Ok(PosedFrame {
            interval: frame.interval,
            min,
            max,
        })
    }
}

// This mesh goes only to the scoped direct CPU renderer. Procedural face
// normals would be overwritten by its already-required, posed authored
// normals, so their accumulated sum is not a draw validity condition.
// Index ownership/all-row use was certified when preparing this direct clip.
fn direct_authored_mesh(
    placement: &Placement,
    positions: &[Vec3],
    indices: &[u32],
    normals: &[Vec3],
    path: &str,
) -> Result<Mesh> {
    let mut vertices = Vec::new();
    fill_direct_authored_vertices(placement, positions, indices, normals, path, &mut vertices)?;
    let mesh = Mesh {
        material: placement.material,
        vertices,
        indices: indices.to_vec(),
        double_sided: false,
        vertex_rgb: None,
        paint: None,
        metallic_roughness: None,
        normal_paint: None,
        uv: Vec::new(),
    };
    #[cfg(all(test, feature = "desktop"))]
    buffer_tests::new_mesh(&mesh);
    Ok(mesh)
}

fn fill_direct_authored_vertices(
    placement: &Placement,
    positions: &[Vec3],
    indices: &[u32],
    normals: &[Vec3],
    path: &str,
    vertices: &mut Vec<Vertex>,
) -> Result<()> {
    if positions.len() < 3 || indices.is_empty() || !indices.len().is_multiple_of(3) {
        return Err(error(
            "invalid_mesh",
            path,
            "expected at least one complete indexed triangle",
        ));
    }
    if normals.len() != positions.len() {
        return Err(error(
            "invalid_mesh",
            format!("{path}.normals"),
            "expected one authored normal per position",
        ));
    }
    vertices.clear();
    vertices.reserve_exact(positions.len());
    for (row, (&position, &normal)) in positions.iter().zip(normals).enumerate() {
        if !position.is_finite() || position.abs().max_element() > 8192. {
            return Err(error(
                "invalid_range",
                format!("{path}.positions[{row}]"),
                "mesh position outside -8192..=8192",
            ));
        }
        if !normal.is_normalized() {
            return Err(error(
                "invalid_mesh",
                format!("{path}.normals[{row}]"),
                "expected a finite unit vector",
            ));
        }
        vertices.push(Vertex {
            position: placement.position + position,
            normal,
        });
    }
    for (row, triangle) in indices.as_chunks::<3>().0.iter().enumerate() {
        let [a, b, c] = triangle.map(|index| index as usize);
        if a >= vertices.len() || b >= vertices.len() || c >= vertices.len() {
            return Err(error(
                "invalid_mesh",
                format!("{path}.indices[{}]", row * 3),
                "vertex index out of bounds",
            ));
        }
        let p = vertices[a].position;
        let area = (vertices[b].position - p)
            .cross(vertices[c].position - p)
            .length_squared();
        if !area.is_finite() || area < 1e-24 {
            return Err(error(
                "invalid_mesh",
                format!("{path}.indices[{}]", row * 3),
                "degenerate triangle",
            ));
        }
    }
    Ok(())
}
