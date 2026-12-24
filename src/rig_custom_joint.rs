//! Dedicated sparse weighted leaf on the pinned canonical adult.
//! Neither the canonical asset nor the ordinary animation writers are mutated.
use super::{asset, glb_skin_rows, Animator, RIG};
use crate::{
    character,
    glb_anim::{self, Joint, Key, SkeletonExport, SkinVertex},
    scene::{CustomJoint, Generated, Geometry, Object, Scene, SceneError, STOCK_NOSE_SHAPE},
};
use glam::{Mat4, Quat, Vec3};
use serde::Serialize;
use std::{io, sync::OnceLock};

#[path = "rig_custom_wave_export.rs"]
mod wave_export;
#[path = "rig_custom_wave_key.rs"]
mod wave_key;
pub(crate) use wave_key::WaveKeyPreview;

const MAX_REGION: usize = 128;
const STOCK_JOINTS: usize = 163;
const HEAD: usize = 103;
const NOSE_CLIP: &str = "CustomNosePose";
const STOCK_LEAF_CLIP: &str = "CustomWeightedLeafPose";

#[derive(Clone, Copy)]
struct Split {
    vertex: u16,
    local: Vec3,
    donor_slot: usize,
    leaf_slot: usize,
    donor_units: u16,
    taken: u16,
}

pub(crate) struct CustomSkin<'a> {
    joint: &'a CustomJoint,
    parent: usize,
    pivot: Vec3,
    splits: Vec<Split>,
}

#[derive(Serialize)]
pub(crate) struct CustomJointReport<'a> {
    pub(crate) joint: &'a CustomJoint,
    pub(crate) joint_index: usize,
    parent_index: usize,
    anchor_m: Vec3,
    pub(crate) weighted_vertices: usize,
}

fn error(code: &'static str, path: &str, why: &str) -> SceneError {
    SceneError {
        code,
        path: path.into(),
        message: why.into(),
    }
}

fn unit_weight(units: u16) -> f32 {
    f32::from(units) / f32::from(u16::MAX)
}

fn profile_matches_assets() -> bool {
    static MATCHES: OnceLock<bool> = OnceLock::new();
    *MATCHES.get_or_init(|| {
        // Revision guard, not cryptographic authentication. Published SHA-256
        // provenance lives with the frozen assets.
        let fnv = |bytes: &[u8]| {
            bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |v, &b| {
                (v ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
            })
        };
        fnv(character::BODY) == 0xce55_379d_cac1_26e7 && fnv(RIG) == 0x18b5_ebf5_f6e0_24f7
    })
}

fn rows() -> &'static [[u8; 12]] {
    let start = RIG.len() - character::budget().0 * 12;
    RIG[start..].as_chunks::<12>().0
}

fn row_weights(row: &[u8; 12]) -> [u16; 4] {
    std::array::from_fn(|i| u16::from_le_bytes([row[4 + 2 * i], row[5 + 2 * i]]))
}

fn parent_chain(chain: &mut [usize], mut index: usize) -> usize {
    while chain[index] != index {
        chain[index] = chain[chain[index]];
        index = chain[index];
    }
    index
}

fn connected(region: &[u16], seed: [u16; 3]) -> bool {
    let indices = seed.map(|i| region.binary_search(&i));
    if indices.iter().any(Result::is_err) {
        return false;
    }
    let mut chain = (0..region.len()).collect::<Vec<_>>();
    for face in character::bind_triangles() {
        let r = face.map(|i| region.binary_search(&i).ok());
        let mut present = r.into_iter().flatten();
        if let Some(a) = present.next() {
            for b in present {
                let a = parent_chain(&mut chain, a);
                let b = parent_chain(&mut chain, b);
                chain[b] = a;
            }
        }
    }
    let reference = parent_chain(&mut chain, indices[0].as_ref().copied().unwrap());
    (0..region.len()).all(|i| parent_chain(&mut chain, i) == reference)
}

impl Split {
    fn fractions(self) -> (f32, f32) {
        let old = unit_weight(self.donor_units);
        if self.taken <= self.donor_units - self.taken {
            let keep = unit_weight(self.donor_units - self.taken);
            (keep, old - keep)
        } else {
            let take = unit_weight(self.taken);
            (old - take, take)
        }
    }

    fn leaf_weight(self) -> f32 {
        let units = row_weights(&rows()[usize::from(self.vertex)]);
        let sum: f64 = units.into_iter().map(|x| f64::from(unit_weight(x))).sum();
        (f64::from(self.fractions().1) / sum) as f32
    }
}

impl<'a> CustomSkin<'a> {
    pub(crate) fn named(
        actor: &'a Object,
        name: &str,
        argument_path: &str,
    ) -> Result<Self, SceneError> {
        if actor
            .geometry
            .custom_joint()
            .is_none_or(|joint| joint.id != name)
        {
            return Err(error(
                "unknown_custom_joint",
                argument_path,
                "the selected actor does not own that exact named custom joint",
            ));
        }
        Self::new(actor)
    }

    pub(crate) fn new(actor: &'a Object) -> Result<Self, SceneError> {
        let joint = actor.geometry.custom_joint().ok_or_else(|| {
            error(
                "unknown_custom_joint",
                &actor.id,
                "this actor owns no custom joint",
            )
        })?;
        joint.validate("custom_joint")?;
        let stock_leaf = joint.is_stock_weighted_leaf();
        let universal_leaf = joint.is_universal_leaf();
        let named_leaf = joint.uses_named_parent();
        let shape = match &actor.geometry {
            Geometry::Human {
                height,
                build,
                shoulder_width,
                age,
                point_bend: None,
                joint_pose: None,
                ..
            } if universal_leaf
                || ([*height, *build, *shoulder_width, *age] == STOCK_NOSE_SHAPE
                    && actor.geometry.facial_form().is_none()) =>
            {
                [*height, *build, *shoulder_width, *age]
            }
            _ => {
                return Err(error(
                    "custom_joint_conflict",
                    "custom_joint",
                    if universal_leaf {
                        "a universal leaf requires a direct human without a surface bend, saved pose or texture binding"
                    } else if stock_leaf {
                        "a weighted leaf requires the direct stock adult without a surface bend, saved pose or texture binding"
                    } else {
                        "stock nose requires the direct stock adult without a surface bend, saved pose or texture binding"
                    },
                ));
            }
        };
        if actor.normal_texture.is_some()
            || actor.base_color_texture.is_some()
            || actor.metallic_roughness_texture.is_some()
        {
            return Err(error(
                "custom_joint_conflict",
                "custom_joint",
                "custom joints cannot be combined with a texture binding",
            ));
        }
        let rig = asset();
        if !profile_matches_assets()
            || rig.bones.len() != STOCK_JOINTS
            || rig.bones[HEAD].name != "head"
        {
            return Err(error(
                "custom_joint_profile",
                "custom_joint.profile",
                joint.rig_mismatch_message(),
            ));
        }
        if rig.bones.iter().any(|bone| bone.name == joint.id) {
            return Err(error(
                "invalid_custom_joint",
                "custom_joint.id",
                "the name already belongs to a canonical joint",
            ));
        }
        let parent = if named_leaf {
            rig.bones
                .iter()
                .position(|bone| bone.name == joint.parent_name())
                .ok_or_else(|| {
                    error(
                        "unknown_custom_joint_parent",
                        "custom_joint.parent",
                        "select an exact existing canonical parent name from inspect-rig",
                    )
                })?
        } else {
            HEAD
        };
        let [height, build, shoulders, age] = shape;
        let positions: Vec<Vec3> = if let Some(face) = actor.geometry.facial_form() {
            character::facial_positions(face, shape).collect()
        } else {
            character::form_positions(height, build, shoulders, age).collect()
        };
        let seed = character::bind_triangles()
            .nth(joint.triangle_index)
            .ok_or_else(|| {
                error(
                    "invalid_custom_joint",
                    "custom_joint.triangle_index",
                    "out of range",
                )
            })?;
        let samples = seed.map(|i| positions[usize::from(i)]);
        let [x, y, z] = joint.barycentric;
        let [a, b, c] = samples.map(|v| v.as_dvec3());
        let centre = (a * x + b * y + c * z) / (x + y + z);
        let mut splits = Vec::with_capacity(MAX_REGION);
        let mut region = Vec::with_capacity(MAX_REGION);
        let mut no_slot = None;
        let mut exceeds_region = false;
        let mut no_donor_weight = false;
        let r2 = joint.radius_m.powi(2);
        for (i, (&p, raw)) in positions.iter().zip(rows()).enumerate() {
            let distance = (p.as_dvec3() - centre).length_squared();
            if distance >= r2 {
                continue;
            }
            if region.len() == MAX_REGION {
                exceeds_region = true;
            } else {
                region.push(i as u16);
            }
            let units = row_weights(raw);
            let Some(donor_slot) = units
                .iter()
                .enumerate()
                .position(|(s, &w)| w > 0 && usize::from(raw[s]) == parent)
            else {
                no_donor_weight = true;
                continue;
            };
            let donor_units = units[donor_slot];
            let falloff = (1. - distance / r2).powi(2);
            let taken = (f64::from(donor_units) * falloff).round() as u16;
            if taken == 0 {
                continue;
            }
            let leaf_slot = if taken == donor_units {
                donor_slot
            } else if let Some(slot) = units.iter().position(|&w| w == 0) {
                slot
            } else {
                no_slot.get_or_insert(i);
                continue;
            };
            if splits.len() < MAX_REGION {
                splits.push(Split {
                    vertex: i as u16,
                    local: p,
                    donor_slot,
                    leaf_slot,
                    donor_units,
                    taken,
                });
            }
        }
        if let Some(vertex) = no_slot {
            return Err(error(
                "custom_joint_weight_budget",
                "custom_joint.radius_m",
                &format!("canonical vertex {vertex} would need a fifth positive skin influence"),
            ));
        }
        if exceeds_region {
            return Err(error(
                "custom_joint_weight_budget",
                "custom_joint.radius_m",
                "support exceeds 128 stock vertices",
            ));
        }
        if no_donor_weight || splits.is_empty() || !connected(&region, seed) {
            return Err(error(
                "custom_joint_support",
                "custom_joint.radius_m",
                if stock_leaf {
                    "expected one seed-connected region with positive direct weights from the selected parent, not its subtree"
                } else {
                    "expected one connected region with stock head weights and a positive transfer"
                },
            ));
        }
        if named_leaf {
            // The raw neighborhood is connected, but rounding tiny weights
            // to zero must not leave disconnected positive-weight islands.
            let positive: Vec<_> = splits.iter().map(|s| s.vertex).collect();
            if !connected(&positive, seed) {
                return Err(error(
                    "custom_joint_support",
                    "custom_joint.radius_m",
                    "nonzero transfers must remain connected to the three seed vertices",
                ));
            }
            if splits.iter().any(|s| {
                let (keep, take) = s.fractions();
                f64::from(keep) + f64::from(take) != f64::from(unit_weight(s.donor_units))
            }) {
                return Err(error(
                    "custom_joint_weight_budget",
                    "custom_joint.radius_m",
                    "skin transfer would change the original donor row total",
                ));
            }
        }

        let plan = Self {
            joint,
            parent,
            pivot: centre.as_vec3(),
            splits,
        };
        plan.check_faces(&positions, actor.position)?;
        Ok(plan)
    }

    /// Resolve an arbitrary local 3D point on a human actor to the closest
    /// canonical triangle, clamped barycentric weights, and dominant parent bone.
    pub(crate) fn find_anchor(
        actor: &Object,
        point: Vec3,
        parent_override: Option<&str>,
    ) -> Result<(usize, [f64; 3], String, Vec3), SceneError> {
        let shape = match &actor.geometry {
            Geometry::Human {
                height,
                build,
                shoulder_width,
                age,
                ..
            } => [*height, *build, *shoulder_width, *age],
            _ => {
                return Err(error(
                    "custom_joint_conflict",
                    &actor.id,
                    "universal custom joints require a direct human object",
                ));
            }
        };
        let positions: Vec<Vec3> = if let Some(face) = actor.geometry.facial_form() {
            character::facial_positions(face, shape).collect()
        } else {
            character::form_positions(shape[0], shape[1], shape[2], shape[3]).collect()
        };
        let p = point.as_dvec3();
        let mut best = (
            f64::INFINITY,
            0usize,
            [1.0, 0.0, 0.0],
            [0u16; 3],
            Vec3::ZERO,
        );
        for (tri_idx, tri) in character::bind_triangles().enumerate() {
            let a = positions[usize::from(tri[0])].as_dvec3();
            let b = positions[usize::from(tri[1])].as_dvec3();
            let c = positions[usize::from(tri[2])].as_dvec3();
            let ab = b - a;
            let ac = c - a;
            let ap = p - a;
            let d1 = ab.dot(ap);
            let d2 = ac.dot(ap);
            let bary = if d1 <= 0.0 && d2 <= 0.0 {
                [1.0, 0.0, 0.0]
            } else {
                let bp = p - b;
                let d3 = ab.dot(bp);
                let d4 = ac.dot(bp);
                if d3 >= 0.0 && d4 <= d3 {
                    [0.0, 1.0, 0.0]
                } else {
                    let vc = d1 * d4 - d3 * d2;
                    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
                        let v = d1 / (d1 - d3);
                        [1.0 - v, v, 0.0]
                    } else {
                        let cp = p - c;
                        let d5 = ab.dot(cp);
                        let d6 = ac.dot(cp);
                        if d6 >= 0.0 && d5 <= d6 {
                            [0.0, 0.0, 1.0]
                        } else {
                            let vb = d5 * d2 - d1 * d6;
                            if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
                                let w = d2 / (d2 - d6);
                                [1.0 - w, 0.0, w]
                            } else {
                                let va = d3 * d6 - d5 * d4;
                                if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
                                    let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
                                    [0.0, 1.0 - w, w]
                                } else {
                                    let denom = 1.0 / (va + vb + vc);
                                    let v = vb * denom;
                                    let w = vc * denom;
                                    [1.0 - v - w, v, w]
                                }
                            }
                        }
                    }
                }
            };
            let hit = a * bary[0] + b * bary[1] + c * bary[2];
            let dist_sq = (hit - p).length_squared();
            if dist_sq < best.0 {
                best = (dist_sq, tri_idx, bary, tri, hit.as_vec3());
            }
        }
        let (_, tri_idx, bary, tri, anchor) = best;
        let rig = asset();
        let parent_name = if let Some(name) = parent_override {
            if !rig.bones.iter().any(|b| b.name == name) {
                return Err(error(
                    "unknown_custom_joint_parent",
                    "custom_joint.parent",
                    "parent bone name not found in the 163-bone canonical rig",
                ));
            }
            name.to_owned()
        } else {
            let skin_rows = rows();
            let mut votes = std::collections::BTreeMap::<usize, u64>::new();
            for &v in &tri {
                let raw = &skin_rows[usize::from(v)];
                let units = row_weights(raw);
                for (slot, &w) in units.iter().enumerate() {
                    if w > 0 {
                        *votes.entry(usize::from(raw[slot])).or_default() += u64::from(w);
                    }
                }
            }
            let bone_idx = votes
                .into_iter()
                .max_by_key(|&(_, weight)| weight)
                .map(|(idx, _)| idx)
                .unwrap_or(HEAD);
            rig.bones[bone_idx].name.to_owned()
        };
        // Normalize barycentric weights strictly to sum == 1.0 in f64.
        let sum = bary[0] + bary[1] + bary[2];
        let b0 = bary[0] / sum;
        let b1 = bary[1] / sum;
        let b2 = (1.0 - b0 - b1).clamp(0.0, 1.0);
        let s2 = b0 + b1 + b2;
        Ok((tri_idx, [b0 / s2, b1 / s2, b2 / s2], parent_name, anchor))
    }

    fn rotation(&self) -> Quat {
        let rad = self.joint.angle_deg.to_radians();
        match self.joint.axis {
            crate::scene::CustomJointAxis::X => Quat::from_rotation_x(rad),
            crate::scene::CustomJointAxis::Y => Quat::from_rotation_y(rad),
            crate::scene::CustomJointAxis::Z => Quat::from_rotation_z(rad),
        }
    }

    fn position(&self, local: Vec3, rotation: Quat, w: f32) -> Vec3 {
        let d = local - self.pivot;
        local + (rotation * d - d) * w
    }

    fn check_faces(&self, positions: &[Vec3], origin: Vec3) -> Result<(), SceneError> {
        if self.joint.angle_deg == 0. {
            return Ok(());
        }
        let rotation = self.rotation();
        for (i, face) in character::bind_triangles().enumerate() {
            let split = face.map(|v| self.splits.binary_search_by_key(&v, |s| s.vertex).ok());
            if split.iter().all(Option::is_none) {
                continue;
            }
            let reference = face.map(|v| (positions[usize::from(v)] + origin).as_dvec3());
            let new = std::array::from_fn(|k| {
                let p = positions[usize::from(face[k])];
                let p = split[k].map_or(p, |j| {
                    self.position(p, rotation, self.splits[j].leaf_weight())
                });
                (p + origin).as_dvec3()
            });
            let [a, b, c] = reference;
            let [p, q, r] = new;
            let n = (b - a).cross(c - a);
            let m = (q - p).cross(r - p);
            let area = n.length_squared();
            if !n.is_finite()
                || !m.is_finite()
                || area <= 0.
                || m.length_squared() < area * 0.0001
                || n.dot(m) <= 0.
            {
                return Err(error(
                    "custom_joint_geometry",
                    &format!("custom_joint.triangles[{i}]"),
                    "the sampled rotation folds or collapses an affected face",
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn report(&self) -> CustomJointReport<'a> {
        CustomJointReport {
            joint: self.joint,
            joint_index: STOCK_JOINTS,
            parent_index: self.parent,
            anchor_m: self.pivot,
            weighted_vertices: self.splits.len(),
        }
    }

    pub(crate) fn pivot(&self) -> Vec3 {
        self.pivot
    }

    pub(crate) fn parent_index(&self) -> usize {
        self.parent
    }

    pub(crate) fn clip_name(&self) -> &'static str {
        if self.joint.uses_named_parent() {
            STOCK_LEAF_CLIP
        } else {
            NOSE_CLIP
        }
    }

    pub(crate) fn preview(&self, scene: &Scene, actor: &Object) -> Result<Generated, SceneError> {
        let (mut world, index) = scene.generate_for_custom_joint(&actor.id)?;
        if self.joint.angle_deg != 0. {
            let rotation = self.rotation();
            let mesh = &mut world.meshes[index];
            for s in &self.splits {
                let vertex = &mut mesh.vertices[usize::from(s.vertex)];
                let w = s.leaf_weight();
                vertex.position = self.position(s.local, rotation, w) + actor.position;
                let n = vertex.normal;
                vertex.normal = (n + (rotation * n - n) * w).normalize_or(n);
            }
        }
        Ok(world)
    }

    fn split_glb_skin(&self) -> Vec<SkinVertex> {
        // Identical inputs to the existing writer, except on explicitly
        // qualified rows. Split the larger f32 share off exactly from the
        // donor (Sterbenz), so normalization cannot perturb other weights.
        let mut skin = glb_skin_rows();
        for s in &self.splits {
            let v = &mut skin[usize::from(s.vertex)];
            let (keep, take) = s.fractions();
            v.weights[s.donor_slot] = keep;
            v.weights[s.leaf_slot] = take;
            v.joints[s.leaf_slot] = STOCK_JOINTS as u16;
        }
        skin
    }

    fn saved_leaf_glb_joint(&self, animator: &Animator, keys: usize) -> Joint {
        let translation = self.pivot - animator.heads[self.parent];
        Joint {
            name: self.joint.id.clone(),
            parent: Some(self.parent),
            translation,
            rotation: Quat::IDENTITY,
            inverse_bind: Mat4::from_translation(-self.pivot),
            keys: vec![
                Key {
                    translation,
                    rotation: self.rotation()
                };
                keys
            ],
        }
    }

    pub(crate) fn export_glb(&self, actor: &Object, out: impl io::Write) -> io::Result<()> {
        let animator = Animator::new(actor).map_err(io::Error::other)?;
        let skin = self.split_glb_skin();
        let mut joints = animator.glb_bind_joints(2);
        for joint in &mut joints {
            joint.keys.resize(
                2,
                Key {
                    translation: joint.translation,
                    rotation: Quat::IDENTITY,
                },
            );
        }
        joints.push(self.saved_leaf_glb_joint(&animator, 2));
        glb_anim::write_glb(
            &SkeletonExport {
                mesh: &animator.mesh,
                origin: actor.position,
                skin: &skin,
                joints: &joints,
                times: &[0., 1.],
                clip_name: self.clip_name(),
            },
            out,
        )
    }
}

#[cfg(test)]
#[path = "rig_custom_joint_tests.rs"]
mod tests;
