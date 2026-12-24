//! MakeHuman-derived CC0 armature and four-weight linear skinning, with procedural motion.
#[path = "rig_motion_layer.rs"]
mod motion_layer;
pub(crate) use motion_layer::{append_static_followers, split_motion_mesh};
#[path = "rig_inspect.rs"]
mod inspect;
pub(crate) use inspect::{direct_actor, inspect_scene};
#[path = "rig_manual.rs"]
mod manual;
#[path = "rig_surface.rs"]
pub(crate) mod surface;
pub(crate) use manual::{saved_pose_world, ManualPose};
#[path = "rig_wave_arm.rs"]
mod wave_arm;
pub(crate) use wave_arm::{WaveArm, WaveArmMode, STOCK_HUMAN_SHAPE};
#[path = "rig_custom_joint.rs"]
mod custom_joint;
pub(crate) use custom_joint::{CustomSkin, WaveKeyPreview};
#[cfg(any(feature = "desktop", test))]
#[path = "rig_held_stock_top.rs"]
mod held_stock_top;
#[cfg(any(feature = "desktop", test))]
pub(crate) use held_stock_top::{HeldStockTop, HeldStockTopError, HeldStockTopPose};
#[cfg(any(feature = "desktop", test))]
#[path = "rig_stock_top_grid.rs"]
mod stock_top_grid;
#[cfg(any(feature = "desktop", test))]
pub(crate) use stock_top_grid::{StockTopGrid, StockTopKey, StockTopLoop};

use crate::character;
use crate::scene::{Geometry, Mesh, Object, Placement, SceneError, Vertex};
use glam::{Quat, Vec3};
use std::{f32::consts::TAU, sync::OnceLock};

const RIG: &[u8] = include_bytes!("../assets/human-rig.rzg");
const CAP: usize = 192;
const NONE: u16 = u16::MAX;
const JAW_OPEN_DEG: f32 = 7.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Clip {
    Idle,
    Walk,
    Run,
    Wave,
    Jaw,
}

impl Clip {
    pub const ALL: [Self; 5] = [Self::Idle, Self::Walk, Self::Run, Self::Wave, Self::Jaw];
    pub const fn name(self) -> &'static str {
        match self {
            Self::Idle => "Idle",
            Self::Walk => "Walk",
            Self::Run => "Run",
            Self::Wave => "Wave",
            Self::Jaw => "Jaw",
        }
    }
    pub const fn duration(self) -> f32 {
        match self {
            Self::Idle => 3.2,
            Self::Walk => 1.14,
            Self::Run => 0.76,
            Self::Wave => 2.6,
            Self::Jaw => 1.6,
        }
    }
    /// Include the closing loop key and enough interior poses to represent
    /// alternate support legs even when the requested rate is very low.
    pub fn key_count(self, fps: u32) -> u32 {
        (self.duration() * fps as f32).ceil().max(4.) as u32 + 1
    }
    /// Only these sampled clips have a supported explicit frozen bind.
    pub(crate) const fn point_bend_bake_mode(self) -> Option<&'static str> {
        match self {
            Self::Wave => Some("animated_wave_bind"),
            Self::Jaw => Some("animated_jaw_bind"),
            _ => None,
        }
    }
    pub fn named(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|c| c.name().eq_ignore_ascii_case(name))
    }
}

#[derive(Clone, Copy, Debug)]
struct Bone {
    name: &'static str,
    parent: u16,
    head: Vec3,
    tail: Vec3,
}
#[derive(Clone, Copy, Debug)]
struct Influence {
    ids: [u8; 4],
    weights: [f32; 4],
}
#[derive(Clone, Copy, Debug)]
struct Limb {
    top: usize,
    hinge: usize,
    end: usize,
}
struct Asset {
    bones: Vec<Bone>,
    weights: Vec<Influence>,
    left_leg: Limb,
    right_leg: Limb,
    left_arm: Limb,
    right_arm: Limb,
    spine: usize,
    head: usize,
    jaw: usize,
}

fn asset() -> &'static Asset {
    static ASSET: OnceLock<Asset> = OnceLock::new();
    ASSET.get_or_init(|| {
        assert_eq!(&RIG[..4], b"RZG1");
        let nb = u16::from_le_bytes([RIG[4], RIG[5]]) as usize;
        let nv = u32::from_le_bytes(RIG[6..10].try_into().unwrap()) as usize;
        assert!((1..=CAP).contains(&nb));
        assert_eq!(nv, character::budget().0);
        let mut at = 10;
        let mut bones = Vec::with_capacity(nb);
        for i in 0..nb {
            let n = RIG[at] as usize;
            let parent = u16::from_le_bytes(RIG[at + 1..at + 3].try_into().unwrap());
            assert!(if i == 0 {
                parent == NONE
            } else {
                usize::from(parent) < i
            });
            let f = |k: usize| {
                f32::from_le_bytes(RIG[at + 3 + k * 4..at + 7 + k * 4].try_into().unwrap())
            };
            let head = Vec3::new(f(0), f(1), f(2));
            let tail = Vec3::new(f(3), f(4), f(5));
            let name = std::str::from_utf8(&RIG[at + 27..at + 27 + n]).unwrap();
            bones.push(Bone {
                name,
                parent,
                head,
                tail,
            });
            at += 27 + n;
        }
        let raw = &RIG[at..];
        assert_eq!(raw.len(), nv * 12);
        let weights = raw
            .as_chunks::<12>()
            .0
            .iter()
            .map(|r| {
                let ids = r[..4].try_into().unwrap();
                let values =
                    std::array::from_fn(|i| u16::from_le_bytes([r[4 + i * 2], r[5 + i * 2]]));
                let weights = values.map(|w| f32::from(w) / 65535.0);
                Influence { ids, weights }
            })
            .collect();
        let find = |n: &str| {
            bones
                .iter()
                .position(|b| b.name == n)
                .expect("generated armature joint")
        };
        let limb = |a, b, c| Limb {
            top: find(a),
            hinge: find(b),
            end: find(c),
        };
        Asset {
            left_leg: limb("upperleg01.L", "lowerleg01.L", "foot.L"),
            right_leg: limb("upperleg01.R", "lowerleg01.R", "foot.R"),
            left_arm: limb("upperarm01.L", "lowerarm01.L", "wrist.L"),
            right_arm: limb("upperarm01.R", "lowerarm01.R", "wrist.R"),
            spine: find("spine03"),
            head: find("head"),
            jaw: find("jaw"),
            bones,
            weights,
        }
    })
}

/// Keep the entire joint union of a source triangle, never truncate influences
/// to make a detail fit the four-slot glTF contract.
pub(crate) fn admissible_detail_triangle(ids: [u16; 3]) -> bool {
    let mut joints = [0; 4];
    let mut len = 0;
    for id in ids {
        let row = asset().weights[usize::from(id)];
        for (j, w) in row.ids.into_iter().zip(row.weights) {
            if w > 0. && !joints[..len].contains(&j) {
                if len == 4 {
                    return false;
                }
                joints[len] = j;
                len += 1;
            }
        }
    }
    true
}
fn interpolate_pore_skin((ids, bary): ([u16; 3], Vec3)) -> Influence {
    let mut joints = [0; 4];
    let mut weights = [0.; 4];
    let mut len = 0;
    for (id, mix) in ids.into_iter().zip(bary.to_array()) {
        let row = asset().weights[usize::from(id)];
        for (j, w) in row.ids.into_iter().zip(row.weights) {
            if w <= 0. {
                continue;
            }
            let i = joints[..len]
                .iter()
                .position(|&s| s == j)
                .unwrap_or_else(|| {
                    let i = len;
                    joints[i] = j;
                    len += 1;
                    i
                });
            weights[i] += mix * w;
        }
    }
    let sum: f32 = weights.iter().sum();
    for w in &mut weights {
        *w /= sum
    }
    Influence {
        ids: joints,
        weights,
    }
}
#[derive(Clone, Copy)]
struct Transform {
    p: Vec3,
    q: Quat,
}
const ZERO: Transform = Transform {
    p: Vec3::ZERO,
    q: Quat::IDENTITY,
};

struct BindJoints {
    heads: Vec<Vec3>,
    tails: Vec<Vec3>,
    locals: Vec<Vec3>,
}

// Shared by CPU skinning, GLB inverse binds, and read-only rig inspection.
fn bind_joints(
    height: f32,
    build: f32,
    shoulder_width: f32,
    age: f32,
    form: Option<character::FacialForm>,
) -> BindJoints {
    let rig = asset();
    let transform = |p| {
        let q = character::deform(p, build, shoulder_width, age);
        form.map_or(q, |f| f.identity_bind(p, q)) * height
    };
    let heads: Vec<_> = rig.bones.iter().map(|b| transform(b.head)).collect();
    let tails = rig.bones.iter().map(|b| transform(b.tail)).collect();
    let locals = rig
        .bones
        .iter()
        .enumerate()
        .map(|(i, b)| {
            if b.parent == NONE {
                heads[i]
            } else {
                heads[i] - heads[usize::from(b.parent)]
            }
        })
        .collect();
    BindJoints {
        heads,
        tails,
        locals,
    }
}

fn manual_layer_conflict() -> SceneError {
    crate::error(
        "motion_scope",
        "--pose-joint",
        "a transient or saved FK pose cannot overlay an authored motion layer",
    )
}

pub(crate) fn require_facial_clip(
    actor: &Object,
    clip: Clip,
    manual: bool,
) -> Result<(), SceneError> {
    if manual && actor.geometry.motion_layer().is_some() {
        return Err(manual_layer_conflict());
    }
    if actor.geometry.facial_form().is_some() && (manual || !matches!(clip, Clip::Walk | Clip::Run))
    {
        return Err(crate::error(
            "facial_form_scope",
            &actor.id,
            "facial form supports original Walk and Run without a manual joint override",
        ));
    }
    Ok(())
}

type ActorMotionWorld = ([Transform; CAP], [Transform; CAP]);
pub struct Animator {
    layer: Option<Box<rozz_motion::Layer>>,
    strands: Vec<motion_layer::Strand>,
    surface_start: usize,
    body_material: crate::scene::Material,
    pore_donors: Vec<Influence>,
    mesh: Mesh,
    has_point_bend: bool,
    has_facial_form: bool,
    face_export: Option<(character::FacialForm, [f32; 4], Placement)>,
    origin: Vec3,
    height: f32,
    heads: Vec<Vec3>,
    tails: Vec<Vec3>,
    locals: Vec<Vec3>,
}

impl Animator {
    pub fn new(object: &Object) -> Result<Self, SceneError> {
        let Geometry::Human {
            height,
            build,
            shoulder_width,
            age,
            ref point_bend,
            ..
        } = object.geometry
        else {
            return Err(SceneError {
                code: "not_human",
                path: object.id.clone(),
                message: "a direct human object is required".into(),
            });
        };
        let mut placement = Placement::from(object);
        placement.position = Vec3::ZERO;
        let facial_form = object.geometry.facial_form();
        let mesh = if let Some(form) = facial_form {
            form.validate_scope(
                [height, build, shoulder_width, age],
                object.position,
                point_bend.is_some()
                    || object.geometry.joint_pose().is_some()
                    || object.geometry.custom_joint().is_some(),
                &object.id,
            )?;
            character::generate_facial(
                &placement,
                form,
                [height, build, shoulder_width, age],
                &object.id,
            )?
        } else {
            character::generate_controlled(
                &placement,
                height,
                build,
                shoulder_width,
                age,
                point_bend.as_ref(),
            )
        };
        let BindJoints {
            heads,
            tails,
            locals,
        } = bind_joints(height, build, shoulder_width, age, facial_form);
        let mut animator = Self {
            layer: None,
            strands: Vec::new(),
            surface_start: 0,
            body_material: object.material,
            pore_donors: facial_form
                .filter(|f| f.has_detail())
                .map(|f| {
                    character::pore_donors(f)
                        .into_iter()
                        .map(interpolate_pore_skin)
                        .collect()
                })
                .unwrap_or_default(),
            mesh,
            has_point_bend: point_bend.is_some(),
            has_facial_form: facial_form.is_some(),
            face_export: facial_form
                .filter(|f| f.extended())
                .map(|f| (f, [height, build, shoulder_width, age], placement)),
            origin: object.position,
            height,
            heads,
            tails,
            locals,
        };
        animator.prepare_layer(object.geometry.motion_layer());
        Ok(animator)
    }
    #[cfg(any(feature = "desktop", test))]
    pub fn bind_mesh(&self) -> Mesh {
        let mut mesh = self.mesh.clone();
        if self.origin != Vec3::ZERO {
            for v in &mut mesh.vertices {
                v.position += self.origin;
            }
        }
        mesh
    }
    pub fn memory_bytes(&self) -> usize {
        self.layer
            .as_ref()
            .map_or(0, |l| size_of::<rozz_motion::Layer>() + l.heap_bytes())
            + self.strands.capacity() * size_of::<motion_layer::Strand>()
            + self.mesh.vertices.capacity() * size_of::<Vertex>()
            + self.mesh.indices.capacity() * size_of::<u32>()
            + (self.heads.capacity() + self.tails.capacity() + self.locals.capacity())
                * size_of::<Vec3>()
    }

    fn fk(&self, local: &[Transform; CAP], world: &mut [Transform; CAP]) {
        for (i, b) in asset().bones.iter().enumerate() {
            let t = local[i];
            world[i] = if b.parent == NONE {
                t
            } else {
                let p = world[usize::from(b.parent)];
                Transform {
                    p: p.p + p.q * t.p,
                    q: (p.q * t.q).normalize(),
                }
            };
        }
    }
    fn set_world_rotation(
        &self,
        index: usize,
        q: Quat,
        local: &mut [Transform; CAP],
        world: &mut [Transform; CAP],
    ) {
        let parent = asset().bones[index].parent;
        local[index].q = if parent == NONE {
            q
        } else {
            world[usize::from(parent)].q.conjugate() * q
        };
        self.fk(local, world);
    }
    fn aim(
        &self,
        bone: usize,
        child: usize,
        target: Vec3,
        local: &mut [Transform; CAP],
        world: &mut [Transform; CAP],
    ) {
        let current = (world[child].p - world[bone].p).normalize_or_zero();
        let desired = (target - world[bone].p).normalize_or_zero();
        if current.length_squared() > 0.9 && desired.length_squared() > 0.9 {
            self.set_world_rotation(
                bone,
                Quat::from_rotation_arc(current, desired) * world[bone].q,
                local,
                world,
            );
        }
    }
    fn solve_leg(
        &self,
        leg: Limb,
        desired: Vec3,
        toe: f32,
        local: &mut [Transform; CAP],
        world: &mut [Transform; CAP],
    ) {
        let thigh = (self.heads[leg.hinge] - self.heads[leg.top]).length();
        let shin = (self.heads[leg.end] - self.heads[leg.hinge]).length();
        let hip = world[leg.top].p;
        let diff = desired - hip;
        let dist = diff
            .length()
            .clamp((thigh - shin).abs() + 1e-4, thigh + shin - 1e-4);
        let ray = diff.normalize_or(Vec3::NEG_Y);
        let knee_axis = (Vec3::Z - ray * ray.z).normalize_or(Vec3::X);
        let along = (thigh * thigh - shin * shin + dist * dist) / (2.0 * dist);
        let extend = (thigh * thigh - along * along).max(0.0).sqrt();
        let knee = hip + ray * along + knee_axis * extend;
        self.aim(leg.top, leg.hinge, knee, local, world);
        self.aim(leg.hinge, leg.end, hip + ray * dist, local, world);
        self.set_world_rotation(leg.end, Quat::from_rotation_x(toe), local, world);
    }

    fn base_motion(&self, clip: Clip, seconds: f32) -> ([Transform; CAP], [Transform; CAP]) {
        let rig = asset();
        let t = if seconds.is_finite() {
            seconds.rem_euclid(clip.duration()) / clip.duration()
        } else {
            0.0
        };
        let a = t * TAU;
        let (s, c) = a.sin_cos();
        let mut local = [ZERO; CAP];
        for (v, p) in local.iter_mut().zip(&self.locals) {
            v.p = *p;
        }
        let mut world = [ZERO; CAP];
        if clip == Clip::Jaw {
            // An artwork demonstration using the existing head-local X hinge
            // and inherited lower-face weights; not a physiological model.
            let open = (1. - c) * 0.5;
            local[rig.jaw].q = Quat::from_rotation_x(JAW_OPEN_DEG.to_radians() * open);
            self.fk(&local, &mut world);
            return (local, world);
        }
        let faster = clip == Clip::Run;
        let moving = faster || clip == Clip::Walk;
        let duty = if faster { 0.43 } else { 0.64 };
        if moving {
            local[0].p += Vec3::new(
                0.014 * s,
                if faster {
                    -0.033 + 0.032 * (2.0 * a).cos()
                } else {
                    -0.030 - 0.009 * (2.0 * a).cos()
                },
                0.0,
            ) * self.height;
            local[0].q = Quat::from_rotation_y(0.095 * s)
                * Quat::from_rotation_z(0.037 * c)
                * Quat::from_rotation_x(if faster { 0.16 } else { 0.04 });
            local[rig.spine].q =
                Quat::from_rotation_y(-0.18 * s) * Quat::from_rotation_z(-0.040 * c);
            local[rig.head].q = Quat::from_rotation_y(0.045 * s)
                * Quat::from_rotation_x(if faster { -0.12 } else { -0.03 });
        } else {
            // Breathing raises the rib cage, never the planted feet.
            local[rig.spine].p.y += 0.0025 * self.height * s;
            local[rig.spine].q =
                Quat::from_rotation_x(0.013 * s) * Quat::from_rotation_z(0.012 * c);
            local[rig.head].q = Quat::from_rotation_y(0.06 * c);
        }
        self.fk(&local, &mut world);
        for (leg, shift) in [(rig.left_leg, 0.0), (rig.right_leg, 0.5)] {
            if moving {
                let phase = (t + shift).fract();
                let stride = if faster { 0.212 } else { 0.152 };
                let (longitudinal, lift, toe) = if phase < duty {
                    let p = phase / duty;
                    ((1.0 - 2.0 * p) * stride, 0.0, 0.0)
                } else {
                    let p = (phase - duty) / (1.0 - duty);
                    let h = (p * std::f32::consts::PI).sin();
                    let ease = p * p * (3.0 - 2.0 * p);
                    (
                        (-1.0 + 2.0 * ease) * stride,
                        h * h * if faster { 0.145 } else { 0.068 },
                        // Pitch follows lift, not its square root: near lift-off
                        // and touchdown the toe must not arc through the floor.
                        h * h
                            * if faster {
                                0.72 - 0.9 * p
                            } else {
                                0.42 - 0.67 * p
                            },
                    )
                };
                let mut goal =
                    self.heads[leg.end] + Vec3::new(0., lift, longitudinal) * self.height;
                // The source bind pose stands wide. Bring each stepping foot
                // under its hip instead of skating in two far-apart lanes.
                goal.x = self.heads[leg.top].x * if faster { 0.72 } else { 0.9 };
                self.solve_leg(leg, goal, toe, &mut local, &mut world);
            }
        }
        for (arm, side) in [(rig.left_arm, 1.0_f32), (rig.right_arm, -1.0)] {
            let wave = if clip == Clip::Wave && side < 0.0 {
                (1.0 - (a.cos())).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let swing = if moving {
                // At mid-stance the ankle passes under the hip; make the
                // opposite wrist pass the hip at the same instant.
                let counter = (a + (0.5 - duty) * std::f32::consts::PI).cos() * side;
                if faster {
                    0.46 + 0.88 * counter
                } else {
                    0.17 + 0.52 * counter
                }
            } else {
                0.06 * s * side
            };
            let rest = self.heads[arm.hinge] - self.heads[arm.top];
            let down = Quat::from_rotation_x(swing) * Quat::from_rotation_z(-side * 0.39) * rest;
            let raised = Vec3::new(side * 0.74, 0.62, 0.22).normalize() * rest.length();
            self.aim(
                arm.top,
                arm.hinge,
                world[arm.top].p + down.lerp(raised, wave),
                &mut local,
                &mut world,
            );
            let fore = world[arm.end].p - world[arm.hinge].p;
            let bend = if moving {
                // Control elbow flexion relative to the new upper-arm direction;
                // the bind pose already contains substantial elbow flexion.
                let forward = Quat::from_rotation_x(swing - if faster { 1.34 } else { 0.43 });
                forward * Vec3::new(-side * 0.055, -1., 0.).normalize() * fore.length()
            } else {
                Quat::from_rotation_x(-0.13) * fore
            };
            let palm = Vec3::new(side * (0.06 + 0.19 * (3.0 * a).sin()), 0.93, 0.34).normalize()
                * fore.length();
            self.aim(
                arm.hinge,
                arm.end,
                world[arm.hinge].p + bend.lerp(palm, wave),
                &mut local,
                &mut world,
            );
            if wave > 0.0 {
                local[arm.end].q = Quat::from_axis_angle(
                    (self.tails[arm.end] - self.heads[arm.end]).normalize_or(Vec3::Y),
                    wave * 0.38 * (4.0 * a).sin(),
                );
                self.fk(&local, &mut world);
            }
        }
        (local, world)
    }

    pub(crate) fn has_bind_topology(&self, dst: &Mesh) -> bool {
        dst.vertices.len() == self.mesh.vertices.len() && dst.indices == self.mesh.indices
    }

    pub fn pose_into(&self, clip: Clip, time_seconds: f32, dst: &mut Mesh) {
        if !self.has_bind_topology(dst) {
            dst.clone_from(&self.mesh);
        }
        dst.material = self.mesh.material;
        dst.vertex_rgb.clone_from(&self.mesh.vertex_rgb);
        let (_, world) = self.motion(clip, time_seconds);
        self.skin_from_world::<false>(&world, &mut dst.vertices, &[]);
        self.skin_followers(&world, &mut dst.vertices);
    }

    fn skin_from_world<const MASKED: bool>(
        &self,
        world: &[Transform; CAP],
        dst: &mut [Vertex],
        affected: &[bool],
    ) {
        let offset = self.skin_offsets(world);
        self.skin_from_palette::<MASKED>(world, &offset, dst, affected);
    }

    fn skin_offsets(&self, world: &[Transform; CAP]) -> [Vec3; CAP] {
        let mut offset = [Vec3::ZERO; CAP];
        for ((t, h), o) in world.iter().zip(&self.heads).zip(&mut offset) {
            *o = t.p - t.q * *h;
        }
        offset
    }

    fn skin_from_palette<const MASKED: bool>(
        &self,
        world: &[Transform; CAP],
        offset: &[Vec3; CAP],
        dst: &mut [Vertex],
        affected: &[bool],
    ) {
        for (i, ((out, in_vertex), skin)) in dst
            .iter_mut()
            .zip(&self.mesh.vertices)
            .zip(asset().weights.iter().chain(&self.pore_donors))
            .enumerate()
        {
            if MASKED && !affected[i] {
                continue;
            }
            *out = character::skin_weighted_vertex(
                *in_vertex,
                skin.ids,
                skin.weights,
                |j| (world[j].q, offset[j]),
                self.origin,
            );
        }
    }
    pub(crate) fn append_clip_meshes(&self, clip: Clip, time: f32, out: &mut Vec<Mesh>) {
        let mesh = self.mesh_at(clip, time);
        if !self.strands.is_empty() {
            split_motion_mesh(
                out,
                mesh,
                self.face_export.map(|f| f.0),
                self.body_material,
                &self.layer.as_ref().expect("followers have layer").followers,
            );
            return;
        }
        if let Some((form, _, place)) = self.face_export.filter(|(f, _, _)| f.has_pigment()) {
            character::split_static_head(out, mesh, form, place.material);
        } else {
            out.push(mesh);
        }
    }
    pub fn mesh_at(&self, clip: Clip, time_seconds: f32) -> Mesh {
        let mut dst = self.mesh.clone();
        self.pose_into(clip, time_seconds, &mut dst);
        dst
    }
    pub fn joint_count(&self) -> usize {
        self.heads.len() + self.strands.len() * rozz_motion::SEGMENTS
    }
}

// Preserve the existing uniform sampler and closing key for both writers.
fn animation_times(clip: Clip, fps: u32) -> std::io::Result<Vec<f32>> {
    use std::io::{Error, ErrorKind};
    if !(1..=120).contains(&fps) {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "animation fps must be in 1..=120",
        ));
    }
    let steps = (clip.key_count(fps) - 1) as usize;
    Ok((0..=steps)
        .map(|i| {
            if i == steps {
                clip.duration()
            } else {
                clip.duration() * (i as f32 / steps as f32)
            }
        })
        .collect())
}

fn glb_skin_rows() -> Vec<crate::glb_anim::SkinVertex> {
    asset()
        .weights
        .iter()
        .map(|w| crate::glb_anim::SkinVertex {
            joints: w.ids.map(u16::from),
            weights: w.weights,
        })
        .collect()
}

fn append_glb_sample(joints: &mut [crate::glb_anim::Joint], local: &[Transform; CAP]) {
    for (i, j) in joints.iter_mut().enumerate() {
        let mut q = local[i].q.normalize();
        if j.keys.last().is_some_and(|k| k.rotation.dot(q) < 0.0) {
            q = -q;
        }
        j.keys.push(crate::glb_anim::Key {
            translation: local[i].p,
            rotation: q,
        });
    }
}

impl Animator {
    fn glb_bind_joints(&self, keys: usize) -> Vec<crate::glb_anim::Joint> {
        asset()
            .bones
            .iter()
            .enumerate()
            .map(|(i, b)| crate::glb_anim::Joint {
                name: b.name.into(),
                parent: (b.parent != NONE).then_some(usize::from(b.parent)),
                translation: self.locals[i],
                rotation: Quat::IDENTITY,
                inverse_bind: glam::Mat4::from_translation(-self.heads[i]),
                keys: Vec::with_capacity(keys),
            })
            .collect()
    }

    pub fn write_clip_glb(
        &self,
        clip: Clip,
        fps: u32,
        out: impl std::io::Write,
    ) -> std::io::Result<()> {
        if self.has_point_bend {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput,
                "active point bend requires explicit baking (not supported); clear it before GLB export"));
        }
        if self.has_facial_form && !matches!(clip, Clip::Walk | Clip::Run) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "face form supports only the original Walk and Run clips",
            ));
        }
        self.write_bound_clip_glb(clip, fps, out)
    }

    pub(crate) fn prepare_stock_top_glb(
        &self,
        clip: Clip,
        top: crate::stock_garment::Garment<'static>,
    ) -> std::io::Result<crate::glb_anim::PreparedStockTop<'_>> {
        let (joints, times) = self.stock_top_glb_samples(clip)?;
        crate::glb_anim::PreparedStockTop::new(
            &self.mesh,
            glb_skin_rows(),
            joints,
            times,
            clip.name(),
            top,
        )
    }

    pub(crate) fn prepare_stock_textured_top_glb<'a>(
        &'a self,
        clip: Clip,
        top: crate::stock_garment::Garment<'static>,
        payload: crate::stock_garment::TexturedTop<'a>,
    ) -> std::io::Result<crate::glb_anim::PreparedStockTop<'a>> {
        let (joints, times) = self.stock_top_glb_samples(clip)?;
        crate::glb_anim::PreparedStockTop::new_textured(
            &self.mesh,
            glb_skin_rows(),
            joints,
            times,
            clip.name(),
            top,
            payload,
        )
    }

    // Both stock GLB profiles use the same validated 60 Hz skeleton samples.
    fn stock_top_glb_samples(
        &self,
        clip: Clip,
    ) -> std::io::Result<(Vec<crate::glb_anim::Joint>, Vec<f32>)> {
        if self.has_point_bend
            || self.has_facial_form
            || self.origin != Vec3::ZERO
            || !matches!(clip, Clip::Walk | Clip::Run)
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "stock top requires the unposed original bind at its origin, Walk or Run only",
            ));
        }
        let times = animation_times(clip, crate::stock_garment::FPS)?;
        let mut joints = self.glb_bind_joints(times.len());
        for &time in &times {
            append_glb_sample(&mut joints, &self.motion(clip, time).0);
        }
        Ok((joints, times))
    }

    /// CLI has checked that the named controller belongs to the selected actor.
    /// Keep the bend as fixed bind geometry; there is no new animation channel.
    pub(crate) fn write_baked_point_bend_glb(
        &self,
        clip: Clip,
        fps: u32,
        out: impl std::io::Write,
    ) -> std::io::Result<()> {
        if !self.has_point_bend || clip.point_bend_bake_mode().is_none() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "explicit bind bake requires an active point bend and Wave or Jaw",
            ));
        }
        self.write_bound_clip_glb(clip, fps, out)
    }

    fn write_bound_clip_glb(
        &self,
        clip: Clip,
        fps: u32,
        out: impl std::io::Write,
    ) -> std::io::Result<()> {
        let times = self.authored_times(clip, fps)?;
        self.write_sampled_glb(
            clip.name(),
            &times,
            times.iter().map(|&t| self.motion(clip, t).0),
            out,
        )
    }

    pub(crate) fn write_held_pose_glb(
        &self,
        pose: &manual::PreparedPose<'_>,
        out: impl std::io::Write,
    ) -> std::io::Result<()> {
        self.write_sampled_glb("EditorialPose", &[0., 1.], [pose.local; 2], out)
    }

    fn write_sampled_glb(
        &self,
        clip_name: &str,
        times: &[f32],
        samples: impl IntoIterator<Item = [Transform; CAP]>,
        out: impl std::io::Write,
    ) -> std::io::Result<()> {
        use crate::glb_anim::{self, SkeletonExport};
        let mut skin = glb_skin_rows();
        skin.extend(
            self.pore_donors
                .iter()
                .map(|w| crate::glb_anim::SkinVertex {
                    joints: w.ids.map(u16::from),
                    weights: w.weights,
                }),
        );
        self.append_follow_skin(&mut skin);
        let mut joints = self.glb_bind_joints(times.len());
        self.append_follow_binds(&mut joints, times.len());
        for local in samples {
            append_glb_sample(&mut joints, &local);
        }
        let mut authored = self
            .face_export
            .map(|(form, shape, placement)| character::face_targets(&placement, form, shape))
            .transpose()
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e.message))?;
        if let Some((mesh, targets)) = authored.as_mut() {
            self.extend_face_targets(mesh, targets);
        }
        let (mesh, targets) = match authored.as_ref() {
            Some((base, targets)) => (base, Some(targets)),
            None => (&self.mesh, None),
        };
        glb_anim::write_face_glb(
            &SkeletonExport {
                mesh,
                origin: self.origin,
                skin: &skin,
                joints: &joints,
                times,
                clip_name,
            },
            targets,
            self.layer
                .as_ref()
                .is_some_and(|l| !l.tracks.is_empty() && l.clip.label() == clip_name),
            out,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::Material;
    fn animator() -> Animator {
        Animator::new(&Object {
            double_sided: false,
            normal_texture: None,
            metallic_roughness_texture: None,
            base_color_texture: None,
            id: "rigged".into(),
            position: Vec3::new(1.0, 0.3, -1.0),
            material: Material {
                base_color: Vec3::new(0.4, 0.3, 0.2),
                roughness: 0.6,
                metallic: 0.,
            },
            geometry: Geometry::Human {
                height: 1.82,
                build: 0.2,
                shoulder_width: 0.1,
                age: 45.,
                point_bend: None,
                joint_pose: None,
                custom_joint: None,
                motion: None,
                facial_form: Default::default(),
            },
        })
        .unwrap()
    }
    #[test]
    fn rig_covers_every_vertex_with_valid_normalized_weights_and_rest_transforms() {
        let a = asset();
        let r = animator();
        assert_eq!(a.bones.len(), 163);
        assert_eq!(a.weights.len(), r.bind_mesh().vertices.len());
        assert!(a
            .weights
            .iter()
            .all(|v| (v.weights.iter().sum::<f32>() - 1.).abs() < 1e-6
                && v.ids.iter().all(|&j| usize::from(j) < a.bones.len())));
        let mut local = [ZERO; CAP];
        for (t, p) in local.iter_mut().zip(&r.locals) {
            t.p = *p;
        }
        let mut world = [ZERO; CAP];
        r.fk(&local, &mut world);
        assert!(world
            .iter()
            .zip(&r.heads)
            .all(|(w, h)| (w.p - *h).length() < 2e-6));
    }
    #[test]
    fn clips_animate_loop_and_reuse_buffers() {
        let a = animator();
        let mut buffer = a.bind_mesh();
        let ptr = buffer.vertices.as_ptr();
        for clip in Clip::ALL {
            a.pose_into(clip, 0., &mut buffer);
            let first = buffer.clone();
            a.pose_into(clip, clip.duration() * 0.32, &mut buffer);
            assert_eq!(ptr, buffer.vertices.as_ptr());
            assert_eq!(buffer.indices, first.indices);
            assert!(buffer
                .vertices
                .iter()
                .zip(&first.vertices)
                .any(|(a, b)| a.position.distance(b.position) > 0.003));
            assert!(buffer
                .vertices
                .iter()
                .all(|v| v.position.is_finite() && (v.normal.length() - 1.).abs() < 1e-5));
            a.pose_into(clip, clip.duration(), &mut buffer);
            assert_eq!(buffer.vertices, first.vertices);
        }
    }
    #[test]
    fn walk_solves_near_planar_foot_contact_in_stance() {
        let a = animator();
        let leg = asset().left_leg;
        let mut max_error = 0.0_f32;
        for i in 0..64 {
            let t = i as f32 / 100.0 * Clip::Walk.duration();
            let (_, w) = a.motion(Clip::Walk, t);
            max_error = max_error.max((w[leg.end].p.y - a.heads[leg.end].y).abs());
        }
        assert!(max_error < 0.016, "max ankle displacement: {max_error}");
    }
    #[test]
    fn animated_glb_contains_real_skin_channels_and_all_joints() {
        let a = animator();
        let mut output = Vec::new();
        a.write_clip_glb(Clip::Wave, 12, &mut output).unwrap();
        assert_eq!(&output[..4], b"glTF");
        let json_len = u32::from_le_bytes(output[12..16].try_into().unwrap()) as usize;
        let doc: serde_json::Value = serde_json::from_slice(&output[20..20 + json_len]).unwrap();
        assert_eq!(doc["skins"][0]["joints"].as_array().unwrap().len(), 163);
        assert_eq!(doc["animations"][0]["name"], "Wave");
        let channels = doc["animations"][0]["channels"].as_array().unwrap();
        assert!(channels.iter().any(|c| c["target"]["path"] == "rotation"));
        assert!(doc["meshes"][0]["primitives"][0]["attributes"]["WEIGHTS_0"].is_number());
    }
    #[test]
    fn standing_clips_breathe_without_moving_the_soles() {
        let a = animator();
        for clip in [Clip::Idle, Clip::Wave] {
            for phase in [0.25, 0.75] {
                let (_, w) = a.motion(clip, phase * clip.duration());
                for leg in [asset().left_leg, asset().right_leg] {
                    assert!(
                        w[leg.end].p.distance(a.heads[leg.end]) < 1e-5,
                        "{clip:?} must plant each foot"
                    );
                }
                assert!((w[asset().spine].p.y - a.heads[asset().spine].y).abs() > 0.001);
            }
        }
    }

    #[test]
    fn locomotion_swings_opposite_arms_and_avoids_floor_penetration() {
        let a = animator();
        let l = asset().left_leg;
        let arm = asset().left_arm;
        for clip in [Clip::Walk, Clip::Run] {
            let mut min_floor = f32::INFINITY;
            let mut max_floor = f32::NEG_INFINITY;
            let mut ankle_z = Vec::new();
            let mut hand_z = Vec::new();
            for i in 0..32 {
                let at = i as f32 * clip.duration() / 32.;
                let (_, w) = a.motion(clip, at);
                ankle_z.push(w[l.end].p.z);
                hand_z.push(w[arm.end].p.z);
                let mesh = a.mesh_at(clip, at);
                let floor = mesh
                    .vertices
                    .iter()
                    .map(|v| v.position.y - a.origin.y)
                    .fold(f32::INFINITY, f32::min);
                min_floor = min_floor.min(floor);
                max_floor = max_floor.max(floor);
            }
            assert!(
                min_floor > -0.003,
                "{clip:?}: sole goes below floor: {min_floor} m"
            );
            if clip == Clip::Walk {
                assert!(
                    max_floor < 0.003,
                    "walking must always have one planted foot: {max_floor} m"
                );
            } else {
                assert!(max_floor > 0.01, "running must have a flight phase");
            }
            let paired = |v: &[f32], u: &[f32]| {
                let mean = |x: &[f32]| x.iter().sum::<f32>() / x.len() as f32;
                let (x, y) = (mean(v), mean(u));
                v.iter().zip(u).map(|(i, j)| (i - x) * (j - y)).sum::<f32>()
            };
            let corr = paired(&ankle_z, &hand_z)
                / (paired(&ankle_z, &ankle_z) * paired(&hand_z, &hand_z)).sqrt();
            assert!(
                corr < -0.8,
                "{clip:?} wrist must swing against the same-side ankle, got correlation {corr}"
            );
        }
    }
}

#[cfg(test)]
#[path = "rig_point_bend_tests.rs"]
mod point_bend_tests;
