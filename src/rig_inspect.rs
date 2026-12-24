//! Typed, read-only canonical rig metadata. No mesh tessellation or pose sampling.
use super::{
    asset, bind_joints, custom_joint::CustomJointReport, Clip, CustomSkin, JAW_OPEN_DEG, NONE,
};
use crate::character::FacialForm;
use crate::scene::{Geometry, Object, PointBend, Scene, SceneError};
use glam::Vec3;
use serde::Serialize;

#[derive(Serialize)]
pub(crate) struct RigInspection<'a> {
    schema_version: u8,
    actor: &'a str,
    rig_kind: &'static str,
    space: &'static str,
    origin_world_m: Vec3,
    joint_count: usize,
    joints: Vec<InspectJoint<'a>>,
    joint_axes: JointAxes,
    clips: Vec<InspectClip>,
    point_bend: InspectPointBend<'a>,
    #[serde(skip_serializing_if = "Option::is_none")]
    joint_pose: Option<&'a crate::scene::SavedJointPose>,
    #[serde(skip_serializing_if = "Option::is_none")]
    custom_joint: Option<CustomJointReport<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    facial_form: Option<FacialForm>,
    #[serde(skip_serializing_if = "Option::is_none")]
    motion: Option<&'a rozz_motion::Layer>,
}

#[derive(Serialize)]
struct InspectJoint<'a> {
    index: usize,
    name: &'a str,
    parent_index: Option<u16>,
    bind_translation_to_parent_m: Vec3,
    bind_head_object_m: Vec3,
    bind_tail_object_m: Vec3,
    bind_bone_direction_object: Option<Vec3>,
}

#[derive(Serialize)]
struct JointAxes {
    bind_basis_xyz: [[i8; 3]; 3],
    shared_by_all_joints: bool,
    handedness: &'static str,
    up_axis: &'static str,
    anatomical_limits_available: bool,
}

#[derive(Serialize)]
struct InspectClip {
    name: &'static str,
    duration_seconds: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    driver: Option<JawDriver>,
}

#[derive(Serialize)]
struct JawDriver {
    joint_index: usize,
    rotation_axis_parent_local: [i8; 3],
    peak_degrees: f32,
    scope: &'static str,
    tongue_deformation: bool,
    separate_teeth: bool,
    physiological_simulation: bool,
}

#[derive(Serialize)]
struct InspectPointBend<'a> {
    owner: &'a str,
    controller: Option<&'a PointBend>,
    space: &'static str,
    stage: &'static str,
    max_controllers_per_actor: usize,
    adds_joint: bool,
    surface_placement: SurfacePlacement,
}

#[derive(Serialize)]
struct SurfacePlacement {
    sample_set: &'static str,
    state: &'static str,
    sample_method: &'static str,
    samples: [SurfaceSample; 2],
}

#[derive(Serialize)]
struct SurfaceSample {
    id: &'static str,
    triangle_index: usize,
    vertex_indices: [u16; 3],
    anchor_m: Vec3,
    example_radius_m: f32,
}

impl SurfacePlacement {
    fn for_human(
        height: f32,
        build: f32,
        shoulder_width: f32,
        age: f32,
        facial_form: Option<FacialForm>,
    ) -> Self {
        // The two curated CPU bend test examples, not anatomical labels in the asset.
        let samples = [("nose_demo", 346, 0.028), ("cheek_demo", 23291, 0.022)].map(
            |(id, triangle_index, reference_radius_m)| {
                let (vertex_indices, [a, b, c]) = if let Some(form) = facial_form {
                    crate::character::facial_triangle(
                        triangle_index,
                        form,
                        [height, build, shoulder_width, age],
                    )
                } else {
                    crate::character::bind_triangle(
                        triangle_index,
                        height,
                        build,
                        shoulder_width,
                        age,
                    )
                };
                SurfaceSample {
                    id,
                    triangle_index,
                    vertex_indices,
                    anchor_m: (a + b + c) / 3.,
                    example_radius_m: reference_radius_m * (height / 1.76),
                }
            },
        );
        Self {
            sample_set: "canonical_human_demo_v1",
            state: "unbent_morphed_bind",
            sample_method: "triangle_centroid",
            samples,
        }
    }
}

fn actor_error(code: &'static str, message: &'static str) -> SceneError {
    SceneError {
        code,
        path: "actor".into(),
        message: message.into(),
    }
}

pub(crate) fn direct_actor<'a>(
    scene: &'a Scene,
    actor: Option<&str>,
) -> Result<&'a Object, SceneError> {
    let mut actors = scene
        .objects
        .iter()
        .filter(|o| matches!(o.geometry, Geometry::Human { .. }));
    let missing = || actor_error("not_human", "expected a direct canonical human object");
    let object = if let Some(id) = actor {
        actors.find(|o| o.id == id).ok_or_else(missing)?
    } else {
        let one = actors.next().ok_or_else(missing)?;
        if actors.next().is_some() {
            return Err(actor_error(
                "ambiguous_actor",
                "several direct humans; supply an exact actor ID",
            ));
        }
        one
    };
    Ok(object)
}

pub(crate) fn inspect_scene<'a>(
    scene: &'a Scene,
    actor: Option<&str>,
) -> Result<RigInspection<'a>, SceneError> {
    let object = direct_actor(scene, actor)?;
    let Geometry::Human {
        height,
        build,
        shoulder_width,
        age,
        ref point_bend,
        ref joint_pose,
        ..
    } = object.geometry
    else {
        unreachable!("direct_actor selects only direct canonical humans");
    };
    let facial_form = object.geometry.facial_form();
    let frames = bind_joints(height, build, shoulder_width, age, facial_form);
    let mut joints = asset()
        .bones
        .iter()
        .enumerate()
        .map(|(index, bone)| {
            let head = frames.heads[index];
            let tail = frames.tails[index];
            InspectJoint {
                index,
                name: bone.name,
                parent_index: (bone.parent != NONE).then_some(bone.parent),
                bind_translation_to_parent_m: frames.locals[index],
                bind_head_object_m: head,
                bind_tail_object_m: tail,
                bind_bone_direction_object: (tail - head).try_normalize(),
            }
        })
        .collect::<Vec<_>>();
    let motion = object.geometry.motion_layer();
    if let Some(layer) = motion {
        for strand in super::motion_layer::strands(&frames.heads, height, &layer.followers) {
            for i in 0..rozz_motion::SEGMENTS {
                let index = strand.first + i;
                let p = strand.joint_parent(i);
                let parent = if i == 0 {
                    frames.heads[p]
                } else {
                    strand.centers[i - 1]
                };
                let h = strand.centers[i];
                let t = strand.centers[i + 1];
                joints.push(InspectJoint {
                    index,
                    name: strand.name(i),
                    parent_index: Some(p as u16),
                    bind_translation_to_parent_m: h - parent,
                    bind_head_object_m: h,
                    bind_tail_object_m: t,
                    bind_bone_direction_object: (t - h).try_normalize(),
                });
            }
        }
    }
    let custom_joint = if let Some(descriptor) = object.geometry.custom_joint() {
        let skin = CustomSkin::new(object)?;
        let anchor = skin.pivot();
        let parent = skin.parent_index();
        joints.push(InspectJoint {
            index: joints.len(),
            name: &descriptor.id,
            parent_index: Some(parent as u16),
            bind_translation_to_parent_m: anchor - frames.heads[parent],
            bind_head_object_m: anchor,
            // A display direction only; the true bind joint is a pivot.
            bind_tail_object_m: anchor + Vec3::X * 0.01,
            bind_bone_direction_object: Some(Vec3::X),
        });
        Some(skin.report())
    } else {
        None
    };
    Ok(RigInspection {
        motion,
        schema_version: 1,
        actor: &object.id,
        rig_kind: "canonical_human",
        space: "object_local_m",
        origin_world_m: object.position,
        joint_count: joints.len(),
        joints,
        joint_axes: JointAxes {
            // Bind rotations are identity; this is a coordinate basis, not
            // a claim about anatomical hinges or available rotation ranges.
            bind_basis_xyz: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            shared_by_all_joints: true,
            handedness: "right",
            up_axis: "+Y",
            anatomical_limits_available: false,
        },
        clips: Clip::ALL
            .into_iter()
            .filter(|clip| facial_form.is_none() || matches!(clip, Clip::Walk | Clip::Run))
            .map(|clip| InspectClip {
                name: clip.name(),
                duration_seconds: clip.duration(),
                driver: (clip == Clip::Jaw).then(|| JawDriver {
                    joint_index: asset().jaw,
                    rotation_axis_parent_local: [1, 0, 0],
                    peak_degrees: JAW_OPEN_DEG,
                    scope: "canonical_lower_face_skin",
                    tongue_deformation: false,
                    separate_teeth: false,
                    physiological_simulation: false,
                }),
            })
            .collect(),
        point_bend: InspectPointBend {
            owner: &object.id,
            controller: point_bend.as_ref(),
            space: "object_local_m",
            stage: "bind_surface_before_skinning",
            max_controllers_per_actor: usize::from(facial_form.is_none()),
            adds_joint: false,
            surface_placement: SurfacePlacement::for_human(
                height,
                build,
                shoulder_width,
                age,
                facial_form,
            ),
        },
        joint_pose: joint_pose.as_deref(),
        custom_joint,
        facial_form,
    })
}
