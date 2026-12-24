//! User-authored attachment tree in normalized object coordinates. Only
//! walkable, bounded two-link foot chains are admitted. Torso and appendage
//! branching are NOT chosen from a predefined family.
use super::{ancestor, link, Blueprint, Bone, Leg, Params, Shell, HI, LO, SMOOTH};
use crate::{glb_anim::Key, scene::SceneError};
use glam::{Quat, Vec3};
use serde::{
    de::{Error as _, SeqAccess, Visitor},
    Deserialize, Deserializer, Serialize,
};
use std::collections::BTreeSet;
const MAX: usize = 32;
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Tree {
    #[serde(deserialize_with = "read_joints")]
    joints: Vec<Node>,
}
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Node {
    name: String,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::scene::present"
    )]
    parent: Option<u8>,
    point: Vec3,
    radius: f32,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    contact: bool,
}
fn read_joints<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<Node>, D::Error> {
    struct Nodes;
    impl<'de> Visitor<'de> for Nodes {
        type Value = Vec<Node>;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("at most 32 authored joints")
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> Result<Vec<Node>, A::Error> {
            let mut v = Vec::with_capacity(a.size_hint().unwrap_or(8).min(MAX));
            while let Some(node) = a.next_element()? {
                if v.len() == MAX {
                    return Err(A::Error::custom("skeleton.joints exceeds 32"));
                }
                v.push(node);
            }
            Ok(v)
        }
    }
    d.deserialize_seq(Nodes)
}
fn invalid(path: &str, msg: &str) -> SceneError {
    crate::error("creature_skeleton", path, msg)
}
pub(super) struct Gait {
    pub(super) stride: f32,
    pub(super) lift: f32,
    pub(super) seconds: f32,
    // Passive offshoots (never an ancestor of a planted chain).
    free: Vec<(usize, f32)>,
    ground: f32,
}
impl Gait {
    pub(super) fn sway(&self, keys: &mut [Key], angle: f32, pulse: f32) {
        for &(id, offset) in &self.free {
            keys[id].rotation = Quat::from_rotation_y(0.055 * pulse * (angle + offset).sin())
                * Quat::from_rotation_z(0.023 * pulse * (angle + 0.67 * offset).cos());
        }
    }
}
#[cfg(feature = "desktop")]
impl Tree {
    pub(super) fn retained_bytes(&self) -> usize {
        size_of::<Self>()
            + self.joints.capacity() * size_of::<Node>()
            + self.joints.iter().map(|n| n.name.capacity()).sum::<usize>()
    }
}
#[cfg(feature = "desktop")]
impl Gait {
    pub(super) fn retained_bytes(&self) -> usize {
        self.free.capacity() * size_of::<(usize, f32)>()
    }
}
impl Tree {
    pub(super) fn blueprint(&self, g: &Params, path: &str) -> Result<Blueprint, SceneError> {
        let nodes = &self.joints;
        let n = nodes.len();
        if !(7..=MAX).contains(&n) {
            return Err(invalid(
                path,
                "expected 7..=32 named joints and 2..=8 contact leaves",
            ));
        }
        let mut names = BTreeSet::new();
        let mut children = vec![0u8; n];
        let mut nb = Vec::with_capacity(n);
        for (i, v) in nodes.iter().enumerate() {
            let bad = |s| invalid(&format!("{path}.joints[{i}]"), s);
            if v.name.is_empty()
                || v.name.len() > 32
                || !v
                    .name
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || b"_.-".contains(&c))
                || !names.insert(&v.name)
            {
                return Err(bad(
                    "joint names must be unique ASCII identifiers of 1..=32 bytes",
                ));
            }
            let parent = v.parent.map(usize::from);
            if (i == 0) != parent.is_none() || parent.is_some_and(|p| p >= i) {
                return Err(bad(
                    "one root at index zero; every other parent must be an earlier joint",
                ));
            }
            if let Some(p) = parent {
                children[p] += 1;
            }
            if !v.point.is_finite() || !(0.024..=0.14).contains(&v.radius) {
                return Err(bad(
                    "expected finite joint coordinates and radius in 0.024..=0.14",
                ));
            }
            nb.push(Bone {
                name: v.name.clone(),
                parent,
                head: v.point,
            });
        }
        let mut legs = Vec::new();
        let mut chain = BTreeSet::new();
        let mut support = BTreeSet::new();
        for (paw, _) in nodes.iter().enumerate().filter(|(_, v)| v.contact) {
            let knee = nb[paw]
                .parent
                .ok_or_else(|| invalid(path, "root cannot be a paw"))?;
            let hip = nb[knee]
                .parent
                .ok_or_else(|| invalid(path, "a paw must have a knee and non-root hip"))?;
            if hip == 0
                || children[paw] != 0
                || children[knee] != 1
                || children[hip] != 1
                || [hip, knee, paw].into_iter().any(|id| !chain.insert(id))
            {
                return Err(invalid(
                    path,
                    "each contact must end its own unbranched hip/knee/paw chain",
                ));
            }
            let mut a = Some(paw);
            while let Some(i) = a {
                support.insert(i);
                a = nb[i].parent;
            }
            legs.push(Leg {
                hip,
                knee,
                paw,
                phase: 0.,
            });
        }
        if !(2..=8).contains(&legs.len()) {
            return Err(invalid(
                path,
                "authored walking requires 2..=8 separate contact leaves",
            ));
        }
        let radii = nodes
            .iter()
            .map(|j| j.radius * (1. + 0.10 * g.build))
            .collect::<Vec<_>>();
        let mut free = Vec::new();
        let mut body = Vec::with_capacity(n);
        for (i, b) in nb.iter_mut().enumerate() {
            let mut v = nodes[i].point;
            v.x *= g.limb_span;
            if !support.contains(&i) {
                let j = b.parent.expect("validated non-root");
                let mut parent = nodes[j].point;
                parent.x *= g.limb_span;
                v = body[j] + (v - parent) * g.tail_ratio;
                free.push((i, 0.72 * i as f32 + 0.9 * super::variation(g.seed)[3]));
            }
            if !(v.cmpgt(LO + Vec3::splat(radii[i] * 1.4 + SMOOTH)).all()
                && v.cmplt(HI - Vec3::splat(radii[i] * 1.4 + SMOOTH)).all())
            {
                return Err(invalid(
                    path,
                    "scaled branch or attachment crosses the finite extraction margin",
                ));
            }
            if let Some(j) = b.parent {
                let d = v.distance(body[j]);
                if !(0.042..=0.56).contains(&d) {
                    return Err(invalid(
                        path,
                        "scaled links must have lengths in 0.042..=0.56",
                    ));
                }
            }
            b.head = v;
            body.push(v);
        }
        let ground = body[legs[0].paw].y - radii[legs[0].paw];
        let mut mean = 0.;
        let mut max_stride = 0.116f32;
        let mut max_lift = 0.042f32;
        let mut center = Vec3::ZERO;
        for (idx, leg) in legs.iter().enumerate() {
            let [h, k, p] = [leg.hip, leg.knee, leg.paw].map(|i| body[i]);
            let (upper, lower) = (h.distance(k), k.distance(p));
            let ray = p - h;
            let reach = (upper + lower) * 0.992;
            let spare = reach * reach - ray.x * ray.x - ray.y * ray.y;
            let slack = spare.max(0.).sqrt() - ray.z.abs();
            // The stance offset is +/- .33 stride. A factor below 2.0
            // leaves room for swing tangent and conservative float error.
            if slack < 0.010
                || h.y - k.y < 0.035
                || k.y - p.y < 0.046
                || (p.y - radii[leg.paw] - ground).abs() > 1e-4
                || upper.min(lower) < 0.065
                || (k - h).cross(p - k).length() < 0.087 * upper * lower
            {
                return Err(invalid(
                    path,
                    "contact heights, bent reach or knee plane do not admit an automatic gait",
                ));
            }
            if legs[..idx]
                .iter()
                .any(|s| body[s.paw].distance(p) < radii[leg.paw] + radii[s.paw] + 0.050)
            {
                return Err(invalid(
                    path,
                    "contact pads overlap or have insufficient separation",
                ));
            }
            max_stride = max_stride.min(1.75 * slack).min(0.28 * (upper + lower));
            max_lift = max_lift.min(0.19 * upper.min(lower));
            mean += upper + lower;
            center += p;
        }
        mean /= legs.len() as f32;
        center /= legs.len() as f32;
        for (i, p) in body.iter().enumerate() {
            if !nodes[i].contact && p.y - radii[i] < ground + 0.048 {
                return Err(invalid(
                    path,
                    "only a named paw may reach the support floor",
                ));
            }
        }
        let mut order = (0..legs.len()).collect::<Vec<_>>();
        order.sort_by(|&a, &b| {
            let polar = |i: usize| {
                let v = body[legs[i].paw] - center;
                v.x.atan2(v.z)
            };
            polar(a).total_cmp(&polar(b)).then(a.cmp(&b))
        });
        let l = legs.len();
        let bias = (super::variation(g.seed)[0] + 0.5) * 0.16;
        // Even temporal distribution around the footprint, with alternating
        // tracks for 4..8 supports. Select a coprime permutation, no duplicates.
        let hop = match l {
            4 => 3,
            5 => 2,
            6 => 5,
            7 => 3,
            8 => 3,
            _ => 1,
        };
        for (rank, i) in order.into_iter().enumerate() {
            legs[i].phase = (((rank * hop) % l) as f32 / l as f32 + bias).fract();
        }
        let gait = Gait {
            stride: max_stride,
            lift: max_lift,
            seconds: (0.80 + mean * 1.35 + 0.025 * l as f32).clamp(0.9, 1.95),
            free,
            ground,
        };
        let mut b = Blueprint {
            bones: nb,
            lobes: Vec::with_capacity(2 * n),
            legs,
            tail: [0; 3],
            wings: Vec::new(),
            authored: Some(gait),
        };
        for (i, node) in nodes.iter().enumerate() {
            let r = radii[i];
            let p = body[i];
            if let Some(parent) = b.bones[i].parent {
                b.tube(
                    body[parent],
                    p,
                    [radii[parent] * 0.85, r * 0.76],
                    [parent, i],
                );
            }
            b.ell(
                p,
                if node.contact {
                    Vec3::new(r * 1.12, r, r * 1.32)
                } else {
                    Vec3::splat(r)
                },
                i,
            );
        }
        Ok(b)
    }
}
impl Blueprint {
    // At the sole the entire material surface shares exactly the paw frame,
    // not a residual shin influence that could drag a planted vertex.
    pub(super) fn sole_donor(&self, p: Vec3) -> Option<usize> {
        let g = self.authored.as_ref()?;
        if p.y > g.ground + 0.017 {
            return None;
        }
        self.legs
            .iter()
            .min_by(|a, b| {
                let d = |id: usize| p.distance_squared(self.bones[id].head);
                d(a.paw).total_cmp(&d(b.paw))
            })
            .map(|l| l.paw)
    }
    pub(super) fn verify_tree_shell(&self, s: &Shell, path: &str) -> Result<(), SceneError> {
        if self.authored.is_none() {
            return Ok(());
        }
        // Count separate real support pads, not only names. Require every
        // visible branch to actually influence at least some emitted skin.
        let ceiling = s.sole_y() + 0.022;
        let mut links = (0..s.points.len()).collect::<Vec<_>>();
        let mut weight = vec![0.; self.bones.len()];
        for tr in s.indices.as_chunks::<3>().0 {
            for (a, b) in [(tr[0], tr[1]), (tr[1], tr[2]), (tr[2], tr[0])] {
                let (a, b) = (a as usize, b as usize);
                if s.points[a].y <= ceiling && s.points[b].y <= ceiling {
                    link(&mut links, a, b)
                }
            }
        }
        let mut parts = BTreeSet::new();
        let mut donors = std::collections::BTreeMap::new();
        for (i, &p) in s.points.iter().enumerate() {
            if p.y <= ceiling {
                let island = ancestor(&mut links, i);
                parts.insert(island);
                if let Some(j) = self.sole_donor(p) {
                    if donors.insert(island, j).is_some_and(|prior| prior != j) {
                        return Err(invalid(
                            path,
                            "distinct contact pads fuse into one extracted ground island",
                        ));
                    }
                }
            }
            let row = self.weights(p);
            for (j, w) in row.joints.into_iter().zip(row.weights) {
                weight[usize::from(j)] += w;
            }
        }
        if parts.len() != self.legs.len()
            || donors.len() != self.legs.len()
            || donors.values().copied().collect::<BTreeSet<_>>().len() != self.legs.len()
        {
            return Err(invalid(
                path,
                "extracted skin does not have one distinct grounded pad per contact",
            ));
        }
        if weight.iter().any(|&w| w < 0.5) {
            return Err(invalid(
                path,
                "an authored joint is buried or has no effective skin influence",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        creature::{motion::CreatureRig, Motion},
        scene::Scene,
    };
    use serde_json::{json, Value};
    fn source() -> Value {
        serde_json::from_str(include_str!("../examples/r148-tree-walker.scene.json")).unwrap()
    }
    #[test]
    fn r148_authored_tree_changes_topology_mass_and_generates_staggered_walk_explicitly() {
        let s = Scene::parse(&source().to_string()).unwrap();
        let actor = &s.objects[0];
        let rig = CreatureRig::new(actor).unwrap();
        let info = rig.report("Tern");
        assert_eq!(info["rig_kind"], "authored_creature_tree_v1");
        assert_eq!(info["legs"], 3);
        assert_eq!(info["joints"][17]["parent_index"], 16);
        assert_eq!(info["joints"][18]["parent_index"], 16);
        let duration = info["clips"][0]["seconds"].as_f64().unwrap() as f32;
        let f = rig.pose(Motion::Walk, 0.).unwrap();
        let g = rig.pose(Motion::Walk, duration * 0.47).unwrap();
        assert_eq!(f.indices, g.indices);
        assert!(
            g.vertices
                .iter()
                .zip(&f.vertices)
                .filter(|(p, q)| p.position.distance(q.position) > 0.03)
                .count()
                > 150
        );
        let phases = info["gait"]["contacts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["phase"].as_f64().unwrap())
            .collect::<Vec<_>>();
        let mut min = phases.len();
        let mut max = 0;
        for i in 0..180 {
            let count = phases
                .iter()
                .filter(|&&p| (p + i as f64 / 180.).fract() < 0.66)
                .count();
            min = min.min(count);
            max = max.max(count);
        }
        assert!(min >= 1 && max < phases.len());
        let mut v = source();
        let ns = v["objects"][0]["geometry"]["skeleton"]["joints"]
            .as_array_mut()
            .unwrap();
        ns.truncate(16);
        let alt = Scene::parse(&v.to_string()).unwrap();
        let q = CreatureRig::new(&alt.objects[0]).unwrap();
        assert_eq!(q.report("Tern")["joint_count"], 16);
        let removed = q.pose(Motion::Walk, duration * 0.1).unwrap();
        assert_ne!(removed.indices.len(), f.indices.len());
    }
    #[test]
    fn r148_bad_authored_trees_refuse_cycles_buried_pads_and_conflicting_controls() {
        for tag in [
            "cycle",
            "orphan",
            "repeat_name",
            "not_leaf",
            "few_feet",
            "unequal_floor",
            "unreachable",
            "fourier",
            "oversized",
        ] {
            let mut s = source();
            let g = &mut s["objects"][0]["geometry"];
            let j = &mut g["skeleton"]["joints"];
            match tag {
                "cycle" => j[1]["parent"] = json!(1),
                "orphan" => j[2]
                    .as_object_mut()
                    .unwrap()
                    .remove("parent")
                    .map(|_| ())
                    .unwrap(),
                "repeat_name" => j[1]["name"] = j[0]["name"].clone(),
                "not_leaf" => j[1]["contact"] = json!(true),
                "few_feet" => {
                    j[9]["contact"] = json!(false);
                    j[12]["contact"] = json!(false);
                }
                "unequal_floor" => j[9]["point"][1] = json!(0.08),
                "unreachable" => j[8]["point"] = json!([0., 0.19, 0.158]),
                "fourier" => g["wings"] = json!(false),
                _ => {
                    let node = j[1].clone();
                    j.as_array_mut().unwrap().resize(33, node);
                }
            }
            assert!(Scene::parse(&s.to_string()).is_err(), "accepted {tag}");
        }
    }
}
