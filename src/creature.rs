//! Two bounded native procedural anatomies; one welded scalar-material skin.
#[path = "creature_motion.rs"]
mod motion;
#[path = "creature_scales.rs"]
mod scales;
#[path = "creature_tree.rs"]
mod tree;

use crate::{
    glb_anim::SkinVertex,
    scene::{static_mesh, Geometry, Mesh, Object, Placement, Scene, SceneError},
};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

const NX: usize = 36;
const NY: usize = 34;
const NZ: usize = 56;
const LO: Vec3 = Vec3::new(-0.48, -0.10, -0.83);
const HI: Vec3 = Vec3::new(0.48, 0.76, 0.62);
const GRID: usize = (NX + 1) * (NY + 1) * (NZ + 1);
const FACES: usize = 32_768;
const VERTICES: usize = 16_384;
const SMOOTH: f32 = 0.024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Family {
    DuneRunner,
    RidgeStalker,
    Authored,
}

#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ScaleRelief {
    pub(crate) frequency: f32,
    pub(crate) amplitude: f32,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Params {
    family: Family,
    seed: u32,
    length: f32,
    build: f32,
    limb_span: f32,
    tail_ratio: f32,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::scene::present"
    )]
    legs: Option<u8>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::scene::present"
    )]
    eyes: Option<u8>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::scene::present"
    )]
    wings: Option<bool>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::scene::present"
    )]
    horns: Option<bool>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::scene::present"
    )]
    skeleton: Option<Box<tree::Tree>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::scene::present"
    )]
    scales: Option<ScaleRelief>,
}

fn bounds_error(path: &str, message: &'static str) -> SceneError {
    crate::error("creature_geometry", path, message)
}

impl Params {
    #[cfg(feature = "desktop")]
    pub(crate) fn retained_tree_bytes(&self) -> usize {
        self.skeleton
            .as_deref()
            .map_or(0, tree::Tree::retained_bytes)
    }

    pub(crate) fn budget(&self, origin: Vec3, path: &str) -> Result<(usize, usize), SceneError> {
        for (key, value, lo, hi) in [
            ("length", self.length, 0.8, 4.0),
            ("build", self.build, -1.0, 1.0),
            ("limb_span", self.limb_span, 0.8, 1.2),
            ("tail_ratio", self.tail_ratio, 0.8, 1.2),
        ] {
            if !(lo..=hi).contains(&value) {
                return Err(crate::error(
                    "invalid_range",
                    format!("{path}.{key}"),
                    format!("expected a finite value in {lo}..={hi}"),
                ));
            }
        }
        for (name, value, max) in [("legs", self.legs, 12), ("eyes", self.eyes, 4)] {
            if value.is_some_and(|v| v > max) {
                return Err(crate::error(
                    "invalid_range",
                    format!("{path}.{name}"),
                    format!("expected 0..={max}"),
                ));
            }
        }
        if !origin.is_finite() || origin.abs().max_element() > 8. {
            return Err(crate::error(
                "creature_precision",
                path,
                "creature translation must be within -8..=8 m on each axis",
            ));
        }
        if (self.family == Family::Authored) != self.skeleton.is_some() {
            return Err(crate::error(
                "creature_skeleton",
                path,
                "skeleton requires family authored, and authored requires a complete skeleton",
            ));
        }
        if let Some(tree) = &self.skeleton {
            if self.legs.is_some()
                || self.eyes.is_some()
                || self.wings.is_some()
                || self.horns.is_some()
            {
                return Err(crate::error(
                    "creature_skeleton",
                    path,
                    "authored graph cannot also request family-generated eyes/legs/wings/horns",
                ));
            }
            tree.blueprint(self, path)?;
        }
        Ok((VERTICES, FACES))
    }

    fn blueprint(&self, path: &str) -> Result<Blueprint, SceneError> {
        match &self.skeleton {
            Some(t) => t.blueprint(self, path),
            None => Ok(Blueprint::new(self.clone())),
        }
    }
    pub(crate) fn mesh(&self, placement: &Placement, path: &str) -> Result<Mesh, SceneError> {
        self.budget(placement.position, path)?;
        let plan = self.blueprint(path)?;
        let shell = Shell::build(&plan, path)?;
        let pivot_y = shell.sole_y();
        let local = shell
            .points
            .iter()
            .map(|&p| normalize(p, self.length, pivot_y))
            .collect::<Vec<_>>();
        let mut mesh = static_mesh(placement, &local, &shell.indices, &[], &[], path)?;
        if let Some(s) = self.scales {
            if !s.frequency.is_finite()
                || !(1.0..=120.0).contains(&s.frequency)
                || !s.amplitude.is_finite()
                || !(0.0..=0.05).contains(&s.amplitude)
            {
                return Err(bounds_error(
                    path,
                    "scales require frequency in 1..=120 and amplitude in 0..=0.05",
                ));
            }
            scales::apply_scale_relief(&mut mesh, self.seed, s.frequency, s.amplitude);
        }
        Ok(mesh)
    }
}

#[derive(Clone, Debug)]
struct Bone {
    name: String,
    parent: Option<usize>,
    head: Vec3,
}

#[derive(Clone, Copy)]
struct Leg {
    hip: usize,
    knee: usize,
    paw: usize,
    phase: f32,
}

#[derive(Clone, Copy)]
enum Shape {
    Ellipsoid {
        center: Vec3,
        inv_radius: Vec3,
        min_radius: f32,
    },
    Taper {
        a: Vec3,
        axis: Vec3,
        inv_len_sq: f32,
        radius: f32,
        change: f32,
    },
}

#[derive(Clone, Copy)]
struct Lobe {
    shape: Shape,
    start: usize,
    end: usize,
}

impl Lobe {
    fn sample(self, p: Vec3) -> (f32, f32) {
        match self.shape {
            Shape::Ellipsoid {
                center,
                inv_radius,
                min_radius,
            } => ((((p - center) * inv_radius).length() - 1.) * min_radius, 0.),
            Shape::Taper {
                a,
                axis,
                inv_len_sq,
                radius,
                change,
            } => {
                let from_a = p - a;
                let t = (from_a.dot(axis) * inv_len_sq).clamp(0., 1.);
                ((from_a - axis * t).length() - (radius + change * t), t)
            }
        }
    }
}

struct Blueprint {
    authored: Option<tree::Gait>,
    bones: Vec<Bone>,
    lobes: Vec<Lobe>,
    legs: Vec<Leg>,
    tail: [usize; 3],
    wings: Vec<(usize, f32)>,
}

fn variation(seed: u32) -> [f32; 7] {
    let mut state = seed;
    std::array::from_fn(|_| {
        state = state.wrapping_add(0x9e37_79b9);
        let z = (state ^ (state >> 16)).wrapping_mul(0x85eb_ca6b);
        let z = (z ^ (z >> 13)).wrapping_mul(0xc2b2_ae35);
        ((z ^ (z >> 16)) >> 8) as f32 * (1. / 16_777_216.) - 0.5
    })
}

impl Blueprint {
    fn bone(&mut self, name: String, parent: Option<usize>, head: Vec3) -> usize {
        let id = self.bones.len();
        self.bones.push(Bone { name, parent, head });
        id
    }

    fn ell(&mut self, center: Vec3, radius: Vec3, joint: usize) {
        self.lobes.push(Lobe {
            shape: Shape::Ellipsoid {
                center,
                inv_radius: radius.recip(),
                min_radius: radius.min_element(),
            },
            start: joint,
            end: joint,
        });
    }

    fn tube(&mut self, a: Vec3, b: Vec3, radii: [f32; 2], joints: [usize; 2]) {
        let axis = b - a;
        self.lobes.push(Lobe {
            shape: Shape::Taper {
                a,
                axis,
                inv_len_sq: axis.length_squared().recip(),
                radius: radii[0],
                change: radii[1] - radii[0],
            },
            start: joints[0],
            end: joints[1],
        });
    }

    fn new(g: Params) -> Self {
        let mut b = Self {
            authored: None,
            bones: Vec::with_capacity(23),
            lobes: Vec::with_capacity(35),
            legs: Vec::with_capacity(6),
            tail: [0; 3],
            wings: Vec::new(),
        };
        let ridge = g.family == Family::RidgeStalker;
        let u = variation(g.seed);
        let y = if ridge { 0.352 } else { 0.388 } + 0.045 * u[1];
        let width = if ridge { 0.144 } else { 0.112 } * (1. + 0.23 * g.build + 0.34 * u[0]);
        let depth = if ridge { 0.295 } else { 0.259 } * (1. + 0.13 * u[2]);
        let height = if ridge { 0.119 } else { 0.112 } * (1. + 0.12 * g.build + 0.14 * u[4]);
        let root = Vec3::new(0., y, -0.035);
        let head = Vec3::new(
            0.,
            y + if ridge { 0.048 } else { 0.090 } + 0.034 * u[3],
            0.320 + 0.034 * u[2],
        );
        b.bone("root".into(), None, root);
        b.bone("head".into(), Some(0), head);
        b.ell(root, Vec3::new(width, height, depth), 0);
        b.ell(
            Vec3::new(0., y + 0.010, if ridge { 0.126 } else { 0.114 }),
            Vec3::new(width * 1.14, height * 1.13, 0.151),
            0,
        );
        b.ell(
            Vec3::new(0., y - 0.014, -0.180),
            Vec3::new(width * 0.94, height * 0.93, 0.132),
            0,
        );
        b.tube(
            Vec3::new(0., y + 0.018, 0.161),
            head,
            if ridge {
                [0.081, 0.061]
            } else {
                [0.069, 0.056]
            },
            [0, 1],
        );
        b.ell(
            head,
            if ridge {
                Vec3::new(0.078 * (1. + 0.30 * u[4]), 0.068, 0.105)
            } else {
                Vec3::new(0.058 * (1. + 0.30 * u[4]), 0.063, 0.083)
            },
            1,
        );
        b.ell(
            Vec3::new(
                0.,
                head.y - 0.024,
                head.z + if ridge { 0.113 } else { 0.107 },
            ),
            Vec3::new(
                0.045 + 0.009 * u[5],
                0.032,
                if ridge { 0.073 } else { 0.062 },
            ),
            1,
        );
        for side in [-1., 1.] {
            if g.eyes.is_none() {
                b.ell(
                    Vec3::new(
                        side * if ridge { 0.064 } else { 0.046 },
                        head.y + 0.018,
                        head.z + 0.025,
                    ),
                    Vec3::new(0.032, 0.033, 0.049),
                    1,
                );
            }
            let start = Vec3::new(
                side * if ridge { 0.059 } else { 0.044 },
                head.y + 0.037,
                head.z - 0.014,
            );
            let tip = Vec3::new(
                side * if ridge { 0.105 } else { 0.081 },
                head.y + if ridge { 0.124 } else { 0.144 } + 0.043 * u[5],
                head.z - if ridge { 0.064 } else { 0.033 },
            );
            b.tube(
                start,
                tip,
                [if ridge { 0.031 } else { 0.028 }, 0.024],
                [1, 1],
            );
        }
        if let Some(eyes) = g.eyes {
            for i in 0..eyes {
                let t = if eyes == 1 {
                    0.
                } else {
                    2. * f32::from(i) / f32::from(eyes - 1) - 1.
                };
                // Place distinct orbital lobes on an arc, attached to the head.
                let a = t * 1.12;
                let center = head
                    + Vec3::new(
                        a.sin() * if ridge { 0.073 } else { 0.058 },
                        0.031 + 0.009 * (1. - t.abs()),
                        a.cos() * if ridge { 0.090 } else { 0.075 },
                    );
                b.ell(center, Vec3::new(0.026, 0.025, 0.030), 1);
            }
        }
        if g.horns == Some(true) {
            for side in [-1., 1.] {
                let root = head + Vec3::new(side * 0.032, 0.044, 0.019);
                let tip = root + Vec3::new(side * 0.030, 0.130, 0.049);
                b.tube(root, tip, [0.037, 0.012], [1, 1]);
            }
        }
        if g.wings == Some(true) {
            for side in [-1., 1.] {
                let root = Vec3::new(side * width * 0.62, y + height * 0.63, 0.060);
                let tip = Vec3::new(side * 0.386, root.y + 0.046, -0.085);
                let wing = b.bone(
                    format!("wing.{}", if side < 0. { 'R' } else { 'L' }),
                    Some(0),
                    root,
                );
                b.wings.push((wing, side));
                b.tube(root, tip, [0.053, 0.021], [0, wing]);
                let mid = root.lerp(tip, 0.56);
                b.ell(mid, Vec3::new(0.138, 0.027, 0.088), wing);
            }
        }
        if ridge {
            for (k, z) in [-0.174, -0.086, 0.008, 0.102].into_iter().enumerate() {
                let y = y + height * if k == 0 { 0.73 } else { 0.92 };
                b.tube(
                    Vec3::new(0., y, z),
                    Vec3::new(0.02 * u[6], y + 0.068 + 0.027 * u[5], z - 0.051),
                    [0.043, 0.024],
                    [0, 0],
                );
            }
        }
        let generated;
        let stations: &[f32] = if let Some(legs) = g.legs {
            let count = usize::from(legs).div_ceil(2);
            generated = (0..count)
                .map(|k| {
                    if count == 1 {
                        0.0
                    } else {
                        -0.21 + 0.40 * k as f32 / (count - 1) as f32
                    }
                })
                .collect::<Vec<_>>();
            &generated
        } else if ridge {
            &[-0.207, 0., 0.192]
        } else {
            &[-0.183, 0.168]
        };
        for (station, &z) in stations.iter().enumerate() {
            let front = station + 1 == stations.len();
            let single = front && g.legs.is_some_and(|n| n % 2 == 1);
            let sides: &[f32] = if single { &[0.] } else { &[-1., 1.] };
            for (side_index, &side) in sides.iter().enumerate() {
                let sign = if single {
                    'C'
                } else if side < 0. {
                    'R'
                } else {
                    'L'
                };
                let x = width * 0.70;
                let hip = Vec3::new(side * x, y - 0.048, z);
                let dense = g.legs.is_some() && stations.len() >= 4;
                let knee = Vec3::new(
                    side * (x + 0.059 * g.limb_span),
                    y * 0.52,
                    z + if front { 0.061 } else { -0.073 } + 0.014 * u[4],
                );
                let paw = Vec3::new(
                    side * (x + 0.103 * g.limb_span),
                    0.038,
                    z + if front { 0.044 } else { -0.056 } + 0.014 * u[5],
                );
                // Six pairs cannot fit in the two/four-legged footprint.
                // Fan out the contact stations and stagger alternate tracks;
                // separate toes and shins stay connected only at the torso.
                let (knee, paw, thickness) = if dense {
                    let contact_z = -0.300
                        + 0.605 * station as f32 / (stations.len() - 1) as f32
                        + 0.008 * u[5];
                    let lateral = 0.105 + 0.082 * (station % 2) as f32;
                    (
                        Vec3::new(
                            side * (x + (lateral * 0.62) * g.limb_span),
                            y * 0.52,
                            (z + contact_z) * 0.5
                                + if front { 0.078 } else { -0.080 }
                                + 0.008 * u[4],
                        ),
                        Vec3::new(side * (x + lateral * g.limb_span), 0.038, contact_z),
                        0.74,
                    )
                } else {
                    (knee, paw, 1.)
                };
                let h = b.bone(format!("hip{}.{sign}", station + 1), Some(0), hip);
                let k = b.bone(format!("knee{}.{sign}", station + 1), Some(h), knee);
                let a = b.bone(format!("paw{}.{sign}", station + 1), Some(k), paw);
                let phase = if g.legs.is_some() {
                    (0.5 * side_index as f32 + station as f32 / stations.len() as f32).fract()
                } else if ridge {
                    ((side_index + station) % 2) as f32 * 0.5
                } else {
                    [[0., 0.5], [0.75, 0.25]][station][side_index]
                };
                b.legs.push(Leg {
                    hip: h,
                    knee: k,
                    paw: a,
                    phase,
                });
                b.tube(
                    hip,
                    knee,
                    [
                        if ridge { 0.068 } else { 0.071 } * (1. + 0.15 * g.build) * thickness,
                        0.040 * thickness,
                    ],
                    [h, k],
                );
                b.tube(
                    knee,
                    paw,
                    [0.044 * thickness, 0.024 * thickness.max(0.86)],
                    [k, a],
                );
                b.ell(
                    Vec3::new(paw.x, 0.027, paw.z + 0.022),
                    Vec3::new(
                        0.041 * thickness,
                        0.032,
                        (if ridge { 0.069 } else { 0.060 }) * thickness,
                    ),
                    a,
                );
            }
        }
        let back = Vec3::new(0., y + 0.006, if ridge { -0.260 } else { -0.238 });
        let mut prev = back;
        let mut parent = 0;
        for k in 0..3 {
            let t = (k + 1) as f32 / 3.;
            let f = if ridge { 0.38 } else { 0.34 } * g.tail_ratio;
            let tip = Vec3::new(
                (0.091 + u[6] * 0.14) * t * t,
                y + 0.020 + 0.083 * t * t - 0.049 * t,
                back.z - f * t,
            );
            let id = b.bone(format!("tail{}", k + 1), Some(parent), prev);
            b.tube(
                prev,
                tip,
                [[0.068, 0.048], [0.048, 0.036], [0.036, 0.025]][k],
                [parent, id],
            );
            b.tail[k] = id;
            parent = id;
            prev = tip;
        }
        b
    }

    fn field(&self, p: Vec3) -> f32 {
        let mut field = 100.0;
        for lobe in &self.lobes {
            let (d, _) = lobe.sample(p);
            let h = (SMOOTH - (field - d).abs()).max(0.) / SMOOTH;
            field = field.min(d) - h * h * (SMOOTH * 0.25);
        }
        if field.abs() < 0.00005 {
            0.00005_f32.copysign(field)
        } else {
            field
        }
    }

    fn weights(&self, p: Vec3) -> SkinVertex {
        if let Some(id) = self.sole_donor(p) {
            return SkinVertex {
                joints: [id as u16, 0, 0, 0],
                weights: [1., 0., 0., 0.],
            };
        }
        let mut nearest = [(f32::INFINITY, 0, 0.0); 2];
        for (i, &lobe) in self.lobes.iter().enumerate() {
            let (d, t) = lobe.sample(p);
            if d < nearest[0].0 {
                nearest[1] = nearest[0];
                nearest[0] = (d, i, t);
            } else if d < nearest[1].0 {
                nearest[1] = (d, i, t);
            }
        }
        let other = ((SMOOTH - (nearest[1].0 - nearest[0].0)) / (2. * SMOOTH)).clamp(0., 0.5);
        let mut s = SkinVertex {
            joints: [0; 4],
            weights: [0.; 4],
        };
        let mut used = 0;
        for ((_, i, t), w) in nearest.into_iter().zip([1. - other, other]) {
            let lobe = self.lobes[i];
            let t = t * t * (3. - 2. * t);
            for (id, value) in [(lobe.start, w * (1. - t)), (lobe.end, w * t)] {
                if value == 0. {
                    continue;
                }
                let id = id as u16;
                if let Some(at) = s.joints[..used].iter().position(|&n| n == id) {
                    s.weights[at] += value;
                } else {
                    s.joints[used] = id;
                    s.weights[used] = value;
                    used += 1;
                }
            }
        }
        s
    }
}

fn normalize(p: Vec3, length: f32, sole: f32) -> Vec3 {
    Vec3::new(p.x, p.y - sole, p.z) * length
}

fn index(x: usize, y: usize, z: usize) -> usize {
    (z * (NY + 1) + y) * (NX + 1) + x
}

fn layer_point(i: usize) -> Vec3 {
    let (a, x) = (i / (NX + 1), i % (NX + 1));
    let (z, y) = (a / (NY + 1), a % (NY + 1));
    LO + (HI - LO)
        * Vec3::new(
            x as f32 / NX as f32,
            y as f32 / NY as f32,
            z as f32 / NZ as f32,
        )
}

const TETS: [[usize; 4]; 6] = [
    [0, 1, 3, 7],
    [0, 1, 5, 7],
    [0, 2, 3, 7],
    [0, 2, 6, 7],
    [0, 4, 5, 7],
    [0, 4, 6, 7],
];

struct Shell {
    points: Vec<Vec3>,
    indices: Vec<u32>,
}

impl Shell {
    fn sole_y(&self) -> f32 {
        self.points
            .iter()
            .map(|p| p.y)
            .fold(f32::INFINITY, f32::min)
    }

    fn build(plan: &Blueprint, path: &str) -> Result<Self, SceneError> {
        let values = (0..GRID)
            .map(|p| plan.field(layer_point(p)))
            .collect::<Vec<_>>();
        let mut builder = IsoSurface {
            shell: Self {
                points: Vec::new(),
                indices: Vec::new(),
            },
            edge_indices: BTreeMap::new(),
            values: &values,
            path,
        };
        for z in 0..NZ {
            for y in 0..NY {
                for x in 0..NX {
                    let ids: [usize; 8] = std::array::from_fn(|i| {
                        index(x + (i & 1), y + ((i >> 1) & 1), z + ((i >> 2) & 1))
                    });
                    if ids.iter().all(|&id| {
                        values[id].is_sign_positive() == values[ids[0]].is_sign_positive()
                    }) {
                        continue;
                    }
                    if (x == 0 || y == 0 || z == 0 || x + 1 == NX || y + 1 == NY || z + 1 == NZ)
                        && ids.iter().any(|&id| {
                            let p = layer_point(id);
                            values[id] < 0.
                                && (p.x <= LO.x
                                    || p.x >= HI.x
                                    || p.y <= LO.y
                                    || p.y >= HI.y
                                    || p.z <= LO.z
                                    || p.z >= HI.z)
                        })
                    {
                        return Err(bounds_error(
                            path,
                            "procedural contour touches its finite sampling boundary",
                        ));
                    }
                    for tet in TETS {
                        builder.tetra(tet.map(|i| ids[i]))?;
                    }
                }
            }
        }
        builder.shell.check(path)?;
        plan.verify_tree_shell(&builder.shell, path)?;
        builder.shell.smooth_and_subdivide();
        Ok(builder.shell)
    }

    /// Bounded 1->4 midpoint subdivision + 3-pass Taubin volume-preserving smoothing
    /// eliminates marching-tetrahedra faceting while keeping exact closed manifold topology.
    fn smooth_and_subdivide(&mut self) {
        if self.points.is_empty() || self.indices.len() < 3 {
            return;
        }
        // Check if 1->4 subdivision fits within existing creature budgets.
        let tri_count = self.indices.len() / 3;
        if tri_count * 4 <= FACES && self.points.len() + tri_count * 3 / 2 <= VERTICES {
            let mut mid_cache = BTreeMap::<[u32; 2], u32>::new();
            let mut new_indices = Vec::with_capacity(self.indices.len() * 4);
            let mut mid = |pts: &mut Vec<Vec3>, a: u32, b: u32| -> u32 {
                let key = [a.min(b), a.max(b)];
                if let Some(&id) = mid_cache.get(&key) {
                    return id;
                }
                let id = pts.len() as u32;
                pts.push((pts[a as usize] + pts[b as usize]) * 0.5);
                mid_cache.insert(key, id);
                id
            };
            for &[a, b, c] in self.indices.as_chunks::<3>().0 {
                let ab = mid(&mut self.points, a, b);
                let bc = mid(&mut self.points, b, c);
                let ca = mid(&mut self.points, c, a);
                new_indices.extend_from_slice(&[a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca]);
            }
            self.indices = new_indices;
        }
        // Build unique undirected edge list once for fast Taubin passes.
        let mut adj_sum = vec![Vec3::ZERO; self.points.len()];
        let mut adj_cnt = vec![0u32; self.points.len()];
        let mut edges = std::collections::BTreeSet::<[u32; 2]>::new();
        for &[a, b, c] in self.indices.as_chunks::<3>().0 {
            edges.insert([a.min(b), a.max(b)]);
            edges.insert([b.min(c), b.max(c)]);
            edges.insert([c.min(a), c.max(a)]);
        }
        let edge_list: Vec<[u32; 2]> = edges.into_iter().collect();
        let step = |pts: &mut [Vec3], sum: &mut [Vec3], cnt: &mut [u32], factor: f32| {
            sum.fill(Vec3::ZERO);
            cnt.fill(0);
            for &[u, v] in &edge_list {
                let (ui, vi) = (u as usize, v as usize);
                sum[ui] += pts[vi];
                cnt[ui] += 1;
                sum[vi] += pts[ui];
                cnt[vi] += 1;
            }
            for i in 0..pts.len() {
                if cnt[i] > 0 {
                    let avg = sum[i] / cnt[i] as f32;
                    pts[i] += (avg - pts[i]) * factor;
                }
            }
        };
        // 3 iterations of Taubin (lambda=0.50, mu=-0.53) smooth facets without shrinking limbs/horns.
        for _ in 0..3 {
            step(&mut self.points, &mut adj_sum, &mut adj_cnt, 0.50);
            step(&mut self.points, &mut adj_sum, &mut adj_cnt, -0.53);
        }
    }

    fn check(&self, path: &str) -> Result<(), SceneError> {
        if self.points.is_empty() || self.indices.is_empty() {
            return Err(bounds_error(path, "procedural contour is empty"));
        }
        let mut edges = BTreeMap::<[u32; 2], (u8, i8)>::new();
        let mut links = (0..self.points.len()).collect::<Vec<_>>();
        for &[a, b, c] in self.indices.as_chunks::<3>().0 {
            for (a, b) in [(a, b), (b, c), (c, a)] {
                let e = edges.entry([a.min(b), a.max(b)]).or_default();
                if e.0 >= 2 {
                    return Err(bounds_error(
                        path,
                        "procedural shell has a non-manifold edge",
                    ));
                }
                e.0 += 1;
                e.1 += if a < b { 1 } else { -1 };
                link(&mut links, a as usize, b as usize);
            }
        }
        let first = ancestor(&mut links, 0);
        if edges.values().any(|&v| v != (2, 0))
            || (0..links.len()).any(|i| ancestor(&mut links, i) != first)
        {
            return Err(bounds_error(
                path,
                "procedural shell is open, inconsistent, or disconnected",
            ));
        }
        Ok(())
    }
}

fn ancestor(links: &mut [usize], mut at: usize) -> usize {
    while at != links[at] {
        links[at] = links[links[at]];
        at = links[at];
    }
    at
}

fn link(links: &mut [usize], a: usize, b: usize) {
    let (a, b) = (ancestor(links, a), ancestor(links, b));
    links[a.max(b)] = a.min(b);
}

struct IsoSurface<'a> {
    shell: Shell,
    edge_indices: BTreeMap<[usize; 2], u32>,
    values: &'a [f32],
    path: &'a str,
}

impl IsoSurface<'_> {
    fn edge(&mut self, a: usize, b: usize) -> Result<u32, SceneError> {
        let [a, b] = [a.min(b), a.max(b)];
        if let Some(&v) = self.edge_indices.get(&[a, b]) {
            return Ok(v);
        }
        if self.shell.points.len() == VERTICES {
            return Err(crate::error(
                "budget_exceeded",
                self.path,
                "creature contour exceeds its vertex budget",
            ));
        }
        let t = self.values[a] / (self.values[a] - self.values[b]);
        let p = layer_point(a).lerp(layer_point(b), t);
        let id = self.shell.points.len() as u32;
        self.shell.points.push(p);
        self.edge_indices.insert([a, b], id);
        Ok(id)
    }

    fn tri(&mut self, mut ids: [u32; 3], outward: Vec3) -> Result<(), SceneError> {
        if self.shell.indices.len() == FACES * 3 {
            return Err(crate::error(
                "budget_exceeded",
                self.path,
                "creature contour exceeds its triangle budget",
            ));
        }
        let [a, b, c] = ids.map(|id| self.shell.points[id as usize]);
        let n = (b - a).cross(c - a);
        if !n.is_finite() || n.length_squared() < 1e-24 {
            return Err(bounds_error(
                self.path,
                "degenerate procedural contour triangle",
            ));
        }
        if n.dot(outward) < 0. {
            ids.swap(1, 2);
        }
        self.shell.indices.extend(ids);
        Ok(())
    }

    fn tetra(&mut self, points: [usize; 4]) -> Result<(), SceneError> {
        let (mut inside, mut outside) = ([0; 4], [0; 4]);
        let (mut fi, mut fo) = (0, 0);
        let (mut pi, mut po) = (Vec3::ZERO, Vec3::ZERO);
        for p in points {
            if self.values[p] < 0. {
                inside[fi] = p;
                fi += 1;
                pi += layer_point(p);
            } else {
                outside[fo] = p;
                fo += 1;
                po += layer_point(p);
            }
        }
        if fi == 0 || fo == 0 {
            return Ok(());
        }
        let outward = po / fo as f32 - pi / fi as f32;
        if fi == 1 || fo == 1 {
            let (root, other) = if fi == 1 {
                (inside[0], outside)
            } else {
                (outside[0], inside)
            };
            let tri = [
                self.edge(root, other[0])?,
                self.edge(root, other[1])?,
                self.edge(root, other[2])?,
            ];
            self.tri(tri, outward)
        } else {
            let [a, b] = [inside[0], inside[1]];
            let [c, d] = [outside[0], outside[1]];
            let [u, v, w, x] = [
                self.edge(a, c)?,
                self.edge(a, d)?,
                self.edge(b, d)?,
                self.edge(b, c)?,
            ];
            self.tri([u, v, w], outward)?;
            self.tri([u, w, x], outward)
        }
    }
}

use motion::CreatureRig;
#[cfg(feature = "desktop")]
pub(crate) use motion::DesktopTimeline;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Motion {
    Walk,
    Idle,
}

impl Motion {
    pub(crate) fn from_clip(clip: crate::rig::Clip) -> Option<Self> {
        match clip {
            crate::rig::Clip::Walk => Some(Self::Walk),
            crate::rig::Clip::Idle => Some(Self::Idle),
            _ => None,
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Self::Walk => "Walk",
            Self::Idle => "Idle",
        }
    }
}

pub(crate) fn selected<'a>(
    scene: &'a Scene,
    name: Option<&str>,
) -> Result<Option<&'a Object>, SceneError> {
    if let Some(name) = name {
        return Ok(scene
            .objects
            .iter()
            .find(|o| o.id == name && matches!(o.geometry, Geometry::Creature(_))));
    }
    let mut actors = scene
        .objects
        .iter()
        .filter(|o| matches!(o.geometry, Geometry::Creature(_)));
    let Some(actor) = actors.next() else {
        return Ok(None);
    };
    if actors.next().is_some()
        || scene
            .objects
            .iter()
            .any(|o| matches!(o.geometry, Geometry::Human { .. }))
    {
        return Err(crate::error(
            "ambiguous_actor",
            "actor",
            "multiple native actors; select an exact actor ID",
        ));
    }
    Ok(Some(actor))
}

pub(crate) fn inspect(actor: &Object) -> Result<serde_json::Value, SceneError> {
    Ok(CreatureRig::new(actor)?.report(&actor.id))
}

pub(crate) fn pose(actor: &Object, motion: Motion, seconds: f32) -> Result<Mesh, SceneError> {
    CreatureRig::new(actor)?.pose(motion, seconds)
}

pub(crate) fn export(
    actor: &Object,
    motion: Motion,
    fps: u32,
    out: &std::path::Path,
) -> Result<serde_json::Value, SceneError> {
    CreatureRig::new(actor)?.export(motion, fps, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn recipe(family: &str, seed: u32) -> Params {
        serde_json::from_value(serde_json::json!({"family":family,"seed":seed,
            "length":2.4,"build":0,"limb_span":1,"tail_ratio":1}))
        .unwrap()
    }

    #[test]
    fn connected_shell_and_weighted_anatomy_repeat_by_seed_and_vary_by_family() {
        let mut baseline = None;
        for (family, limbs) in [("dune_runner", 4), ("ridge_stalker", 6)] {
            let g = recipe(family, 48291);
            let spec = Blueprint::new(g);
            assert_eq!(spec.legs.len(), limbs);
            assert_eq!(spec.bones.len(), 5 + limbs * 3);
            let mesh = Shell::build(&spec, "geometry").unwrap();
            let copy = Shell::build(&spec, "geometry").unwrap();
            assert_eq!(mesh.points, copy.points);
            assert_eq!(mesh.indices, copy.indices);
            assert!(mesh.indices.len() / 3 <= FACES);
            assert!(mesh.points.len() <= VERTICES);
            for &p in &mesh.points {
                let weights = spec.weights(p);
                assert!(weights.weights.iter().all(|w| w.is_finite() && *w >= 0.));
                assert!((weights.weights.iter().sum::<f32>() - 1.).abs() < 2e-6);
                assert!(weights
                    .joints
                    .iter()
                    .all(|&id| usize::from(id) < spec.bones.len()));
            }
            let second = Shell::build(&Blueprint::new(recipe(family, 81537)), "geometry").unwrap();
            assert_ne!(mesh.points, second.points);
            if let Some(ref other) = baseline {
                assert_ne!(mesh.points, *other);
            } else {
                baseline = Some(mesh.points);
            }
        }
    }
}

#[cfg(test)]
mod authored_tests {
    use super::*;
    use serde_json::json;
    // Number of disconnected pieces of actual emitted triangles below a plane:
    // each component must be a physical foot, not just a named skin chain.
    fn foot_islands(shell: &Shell, height: f32) -> usize {
        let below = shell.sole_y() + height;
        let mut parents = (0..shell.points.len()).collect::<Vec<_>>();
        fn root(p: &mut [usize], mut i: usize) -> usize {
            while p[i] != i {
                p[i] = p[p[i]];
                i = p[i];
            }
            i
        }
        for f in shell.indices.as_chunks::<3>().0 {
            for (a, b) in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
                let (a, b) = (a as usize, b as usize);
                if shell.points[a].y <= below && shell.points[b].y <= below {
                    let a = root(&mut parents, a);
                    let b = root(&mut parents, b);
                    parents[a] = b;
                }
            }
        }
        shell
            .points
            .iter()
            .enumerate()
            .filter(|(_, p)| p.y <= below)
            .map(|(i, _)| root(&mut parents, i))
            .collect::<std::collections::BTreeSet<_>>()
            .len()
    }
    #[test]
    fn r147_distinct_emitted_lower_legs_at_every_count_in_both_compact_families() {
        for family in ["dune_runner", "ridge_stalker"] {
            for n in 1..=12 {
                let p:Params=serde_json::from_value(json!({"family":family,"seed":7,"length":0.8,"build":-1,"limb_span":0.8,"tail_ratio":0.8,"legs":n,"eyes":3,"wings":true,"horns":true})).unwrap();
                let shell = Shell::build(&Blueprint::new(p), "foot-profile").unwrap();
                for plane in [0.025, 0.08, 0.13] {
                    assert_eq!(
                        foot_islands(&shell, plane),
                        n,
                        "{family} {n} actual ground components at {plane}"
                    );
                }
            }
        }
    }
    #[test]
    fn r147_authored_odd_zero_and_twelve_legs_have_exactly_the_requested_independent_chains() {
        for legs in 0..=12 {
            let src = json!({"family":"dune_runner","seed":7,"length":1.6,"build":0,"limb_span":1,"tail_ratio":1,"legs":legs,"eyes":3,"wings":true,"horns":true});
            let p = serde_json::from_value::<Params>(src.clone());
            assert!(p.is_ok(), "anatomy must deserialize: {p:?}");
            let p = p.unwrap();
            p.budget(Vec3::ZERO, "obj").unwrap();
            let b = Blueprint::new(p.clone());
            assert_eq!(b.legs.len(), legs);
            assert_eq!(
                b.bones
                    .iter()
                    .filter(|v| v.name.starts_with("wing"))
                    .count(),
                2
            );
            let d = serde_json::to_value(&p).unwrap();
            assert_eq!(serde_json::from_value::<Params>(d.clone()).unwrap(), p);
            for k in ["legs", "eyes", "wings", "horns"] {
                assert_eq!(d[k], src[k]);
            }
            if legs == 5 {
                let mesh = Shell::build(&b, "authored").unwrap();
                for &v in &mesh.points {
                    let s = b.weights(v);
                    assert!(s.weights.iter().all(|x| x.is_finite() && *x >= 0.));
                    assert!((s.weights.iter().sum::<f32>() - 1.).abs() < 3e-6);
                    assert!(s.joints.iter().all(|&id| usize::from(id) < b.bones.len()));
                }
            }
        }
        let p=serde_json::from_value::<Params>(json!({"family":"dune_runner","seed":7,"length":1.6,"build":0,"limb_span":1,"tail_ratio":1,"legs":13})).unwrap();
        assert_eq!(p.budget(Vec3::ZERO, "g").unwrap_err().code, "invalid_range");
    }
}
