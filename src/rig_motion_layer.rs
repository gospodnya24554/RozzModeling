//! Native human tracks and three small authored accessories. All transforms and skins
//! used by the viewport also drive the ordinary glTF skeleton writer.
use super::{asset, ActorMotionWorld, Animator, Clip, Limb as Chain, Transform, CAP};
use crate::{
    character::FacialForm,
    glb_anim::{Joint, SkinVertex},
    scene::{Geometry, Material, Mesh, Placement, Vertex},
};
use glam::{Mat4, Quat, Vec3};
use rozz_motion::{Base, Kind, Layer, Limb, SEGMENTS, SIDES, STRAND_TRIANGLES, STRAND_VERTICES};
use std::sync::Arc;

impl From<Clip> for Base {
    fn from(c: Clip) -> Self {
        match c {
            Clip::Idle => Self::Idle,
            Clip::Walk => Self::Walk,
            Clip::Run => Self::Run,
            Clip::Wave => Self::Wave,
            Clip::Jaw => Self::Jaw,
        }
    }
}
impl From<Base> for Clip {
    fn from(c: Base) -> Self {
        match c {
            Base::Idle => Self::Idle,
            Base::Walk => Self::Walk,
            Base::Run => Self::Run,
            Base::Wave => Self::Wave,
            Base::Jaw => Self::Jaw,
        }
    }
}

const NAMES: [[&str; SEGMENTS]; 3] = [
    ["cloth.01", "cloth.02", "cloth.03", "cloth.04", "cloth.05"],
    ["hair.01", "hair.02", "hair.03", "hair.04", "hair.05"],
    ["tail.01", "tail.02", "tail.03", "tail.04", "tail.05"],
];
#[derive(Clone, Copy)]
pub(super) struct Strand {
    pub(super) kind: Kind,
    pub(super) parent: usize,
    pub(super) first: usize,
    pub(super) centers: [Vec3; SEGMENTS + 1],
}
impl Strand {
    pub(super) fn name(self, i: usize) -> &'static str {
        NAMES[self.kind as usize][i]
    }
    fn lens(self, t: f32) -> (f32, f32) {
        match self.kind {
            Kind::Cloth => (0.070 + 0.026 * t, 0.006 + 0.002 * t),
            Kind::Hair => (0.022 * (1. - 0.68 * t), 0.019 * (1. - 0.66 * t)),
            Kind::Tail => (0.031 * (1. - 0.76 * t), 0.032 * (1. - 0.77 * t)),
        }
    }
    fn colour(self) -> Vec3 {
        match self.kind {
            Kind::Cloth => Vec3::new(0.035, 0.14, 0.36),
            Kind::Hair => Vec3::new(0.070, 0.033, 0.016),
            Kind::Tail => Vec3::new(0.31, 0.12, 0.055),
        }
    }
    pub(super) fn joint_parent(self, i: usize) -> usize {
        if i == 0 {
            self.parent
        } else {
            self.first + i - 1
        }
    }
    fn deform_driver(self, t: Transform, height: f32) -> Vec3 {
        // Observed anchor, in actor units, plus orientation measured by a
        // physical lever arm. Translation and turning both create inertial lag.
        let lever = match self.kind {
            Kind::Hair => Vec3::new(0., 0.35, -0.52),
            Kind::Cloth => Vec3::new(0.22, -0.32, -0.35),
            Kind::Tail => Vec3::new(0.12, 0.14, -0.55),
        };
        t.p / height + t.q * lever
    }
    fn row_joint(self, row: usize) -> usize {
        if row == 0 {
            self.parent
        } else {
            self.first + row - 1
        }
    }
    fn append(self, mesh: &mut Mesh, origin: Vec3, height: f32) {
        let start = mesh.vertices.len() as u32;
        // A capped elliptical tube, flattened into a broad flexible cloth panel
        // or narrowed to a lock/tail. No zero-width rings or duplicate seam rows.
        let mut pts = Vec::with_capacity(STRAND_VERTICES);
        for row in 0..=SEGMENTS {
            let at = self.centers[row];
            let tangent = (self.centers[(row + 1).min(SEGMENTS)]
                - self.centers[row.saturating_sub(1)])
            .normalize();
            let radial = tangent.cross(Vec3::X).normalize();
            let (w, h) = self.lens(row as f32 / SEGMENTS as f32);
            for j in 0..SIDES {
                let (s, c) = (std::f32::consts::TAU * j as f32 / SIDES as f32).sin_cos();
                pts.push(at + height * (Vec3::X * (w * c) + radial * (h * s)));
            }
        }
        pts.push(self.centers[0]);
        pts.push(self.centers[SEGMENTS]);
        let mut tri = Vec::with_capacity(STRAND_TRIANGLES * 3);
        for j in 0..SIDES {
            let k = (j + 1) % SIDES;
            for i in 0..SEGMENTS {
                let (a, b, c, d) = (
                    i * SIDES + j,
                    i * SIDES + k,
                    (i + 1) * SIDES + j,
                    (i + 1) * SIDES + k,
                );
                tri.extend([a, b, c, b, d, c]);
            }
            tri.extend([
                (SEGMENTS + 1) * SIDES,
                k,
                j,
                (SEGMENTS + 1) * SIDES + 1,
                SEGMENTS * SIDES + j,
                SEGMENTS * SIDES + k,
            ]);
        }
        let mut normals = vec![Vec3::ZERO; pts.len()];
        for &[a, b, c] in tri.as_chunks::<3>().0 {
            let n = (pts[b] - pts[a]).cross(pts[c] - pts[a]);
            for i in [a, b, c] {
                normals[i] += n;
            }
        }
        mesh.vertices
            .extend(pts.iter().zip(normals).map(|(&at, n)| Vertex {
                position: origin + at,
                normal: n.normalize_or(Vec3::Z),
            }));
        mesh.indices
            .extend(tri.into_iter().map(|i| start + i as u32));
    }
}
pub(super) fn strands(heads: &[Vec3], height: f32, followers: &[Kind]) -> Vec<Strand> {
    let a = asset();
    let mut out = Vec::with_capacity(followers.len());
    for (i, &kind) in followers.iter().enumerate() {
        let (parent, offset, path) = match kind {
            Kind::Hair => (
                a.head,
                Vec3::new(0., 0.083, -0.060),
                Vec3::new(0., -0.166, -0.066),
            ),
            Kind::Cloth => (
                a.spine,
                Vec3::new(0., 0.060, -0.078),
                Vec3::new(0., -0.31, -0.080),
            ),
            Kind::Tail => (0, Vec3::new(0., 0., -0.080), Vec3::new(0., -0.14, -0.32)),
        };
        let centers = std::array::from_fn(|i| {
            let t = i as f32 / SEGMENTS as f32;
            heads[parent] + height * (offset + path * t + Vec3::Z * (0.012 * t * t))
        });
        out.push(Strand {
            kind,
            parent,
            first: a.bones.len() + i * SEGMENTS,
            centers,
        });
    }
    out
}
fn append_surface(mesh: &mut Mesh, items: &[Strand], height: f32, origin: Vec3) {
    if items.is_empty() {
        return;
    }
    let mut rgb = mesh.vertex_rgb.take().map_or_else(
        || vec![mesh.material.base_color; mesh.vertices.len()],
        Arc::unwrap_or_clone,
    );
    mesh.material.base_color = Vec3::ONE;
    for s in items {
        s.append(mesh, origin, height);
        rgb.extend(std::iter::repeat_n(s.colour(), STRAND_VERTICES));
    }
    mesh.vertex_rgb = Some(Arc::new(rgb));
}
/// Legacy static and trace routes receive ordinary scalar surfaces; neither loses
/// the existing skin materials nor silently drops the attachments from the scene.
pub(crate) fn split_motion_mesh(
    out: &mut Vec<Mesh>,
    mut mesh: Mesh,
    face: Option<FacialForm>,
    material: Material,
    kinds: &[Kind],
) {
    let mut pieces = Vec::with_capacity(kinds.len());
    for _ in kinds.iter().rev() {
        let at = mesh.vertices.len() - STRAND_VERTICES;
        let vertices = mesh.vertices.split_off(at);
        let mut indices = mesh
            .indices
            .split_off(mesh.indices.len() - 3 * STRAND_TRIANGLES);
        for j in &mut indices {
            *j -= at as u32;
        }
        let c = mesh.vertex_rgb.as_ref().expect("attached colour")[at];
        pieces.push(Mesh {
            vertices,
            indices,
            material: Material {
                base_color: c,
                ..material
            },
            vertex_rgb: None,
            paint: None,
            normal_paint: None,
            metallic_roughness: None,
            double_sided: false,
            uv: Vec::new(),
        });
    }
    mesh.vertex_rgb = None;
    mesh.material = material;
    if let Some(face) = face.filter(|f| f.has_pigment()) {
        crate::character::split_static_head(out, mesh, face, material);
    } else {
        out.push(mesh);
    }
    out.extend(pieces.into_iter().rev());
}
pub(crate) fn append_static_followers(place: &Placement, g: &Geometry, mesh: &mut Mesh) {
    let Geometry::Human {
        height,
        build,
        shoulder_width,
        age,
        motion: Some(m),
        ..
    } = g
    else {
        return;
    };
    if m.followers.is_empty() {
        return;
    }
    let b = super::bind_joints(*height, *build, *shoulder_width, *age, g.facial_form());
    append_surface(
        mesh,
        &strands(&b.heads, *height, &m.followers),
        *height,
        place.position,
    );
}
impl Animator {
    pub(super) fn prepare_layer(&mut self, layer: Option<&Layer>) {
        let Some(layer) = layer else {
            return;
        };
        self.layer = Some(Box::new(layer.clone()));
        self.strands = strands(&self.heads, self.height, &layer.followers);
        self.surface_start = self.mesh.vertices.len();
        append_surface(&mut self.mesh, &self.strands, self.height, Vec3::ZERO);
    }
    fn author_limb(
        &self,
        which: Limb,
        offset: Vec3,
        local: &mut [Transform; CAP],
        world: &mut [Transform; CAP],
    ) {
        let a = asset();
        let Chain { top, hinge, end } = match which {
            Limb::ArmL => a.left_arm,
            Limb::ArmR => a.right_arm,
            Limb::LegL => a.left_leg,
            Limb::LegR => a.right_leg,
        };
        // Actual posed segment lengths, including the canonical intervening twist joints.
        let upper = world[hinge].p.distance(world[top].p);
        let lower = world[end].p.distance(world[hinge].p);
        let desired = rozz_motion::bend(offset * (upper + lower), which.pole(), upper, lower);
        let root = world[top].p;
        for (bone, child, goal) in [
            (top, hinge, root + desired.hinge),
            (hinge, end, root + desired.end),
        ] {
            let q =
                rozz_motion::direction_arc(world[child].p - world[bone].p, goal - world[bone].p)
                    * world[bone].q;
            self.set_world_rotation(bone, q.normalize(), local, world);
        }
    }
    pub(super) fn motion(&self, clip: Clip, seconds: f32) -> ActorMotionWorld {
        let (mut local, mut world) = self.base_motion(clip, seconds);
        let Some(layer) = &self.layer else {
            return (local, world);
        };
        let active = layer.clip == Base::from(clip);
        let time = if seconds.is_finite() {
            seconds.rem_euclid(clip.duration())
        } else {
            0.
        };
        if active {
            let tick = time / clip.duration() * 1000.;
            for t in &layer.tracks {
                self.author_limb(t.limb, t.sample(tick), &mut local, &mut world);
            }
        }
        // Unrestricted random access and exact loop endpoints. The ordinary bind
        // attachments follow the respective parent even on other, unedited clips.
        if !self.strands.is_empty() {
            let past = if active {
                Some(rozz_motion::HISTORY_SECONDS.map(|d| {
                    self.base_motion(clip, (time - d).rem_euclid(clip.duration()))
                        .1
                }))
            } else {
                None
            };
            for &s in &self.strands {
                let src = world[s.parent];
                let now = s.deform_driver(src, self.height);
                let old = past.as_ref().map(|sets| {
                    std::array::from_fn(|i| s.deform_driver(sets[i][s.parent], self.height))
                });
                for i in 0..SEGMENTS {
                    let p = s.joint_parent(i);
                    let rest_parent = if i == 0 {
                        self.heads[p]
                    } else {
                        s.centers[i - 1]
                    };
                    let delta = old.map_or(Vec3::ZERO, |h| {
                        src.q.conjugate()
                            * rozz_motion::lag(s.kind, now, h, (i + 1) as f32 / SEGMENTS as f32)
                    });
                    // Clamp per-segment rotation rather than stretching spring links.
                    let rest = (s.centers[i + 1] - s.centers[i]).normalize();
                    let q = rozz_motion::direction_arc(rest, (rest + delta).normalize_or(rest));
                    let t = Transform {
                        p: s.centers[i] - rest_parent,
                        q,
                    };
                    let parent = world[p];
                    let j = s.first + i;
                    local[j] = t;
                    world[j] = Transform {
                        p: parent.p + parent.q * t.p,
                        q: (parent.q * t.q).normalize(),
                    };
                }
            }
        }
        (local, world)
    }
    pub(super) fn skin_followers(&self, world: &[Transform; CAP], dst: &mut [Vertex]) {
        for (n, &s) in self.strands.iter().enumerate() {
            let at = self.surface_start + n * STRAND_VERTICES;
            for i in 0..STRAND_VERTICES {
                let row = if i < (SEGMENTS + 1) * SIDES {
                    i / SIDES
                } else if i == STRAND_VERTICES - 2 {
                    0
                } else {
                    SEGMENTS
                };
                let id = s.row_joint(row);
                let head = if id == s.parent {
                    self.heads[id]
                } else {
                    s.centers[id - s.first]
                };
                let k = world[id];
                let v = self.mesh.vertices[at + i];
                dst[at + i] = Vertex {
                    position: self.origin + k.p + k.q * (v.position - head),
                    normal: (k.q * v.normal).normalize_or(v.normal),
                };
            }
        }
    }
    pub(super) fn append_follow_binds(&self, joints: &mut Vec<Joint>, keys: usize) {
        for &s in &self.strands {
            for i in 0..SEGMENTS {
                let p = s.joint_parent(i);
                joints.push(Joint {
                    name: s.name(i).into(),
                    parent: Some(p),
                    translation: s.centers[i]
                        - if i == 0 {
                            self.heads[p]
                        } else {
                            s.centers[i - 1]
                        },
                    rotation: Quat::IDENTITY,
                    inverse_bind: Mat4::from_translation(-s.centers[i]),
                    keys: Vec::with_capacity(keys),
                });
            }
        }
    }
    pub(super) fn append_follow_skin(&self, skin: &mut Vec<SkinVertex>) {
        for &s in &self.strands {
            for i in 0..STRAND_VERTICES {
                let row = if i < (SEGMENTS + 1) * SIDES {
                    i / SIDES
                } else if i == STRAND_VERTICES - 2 {
                    0
                } else {
                    SEGMENTS
                };
                skin.push(SkinVertex {
                    joints: [s.row_joint(row) as u16, 0, 0, 0],
                    weights: [1., 0., 0., 0.],
                });
            }
        }
    }
    pub(super) fn extend_face_targets(
        &self,
        mesh: &mut Mesh,
        targets: &mut crate::glb_anim::FaceTargets,
    ) {
        if self.strands.is_empty() {
            return;
        }
        append_surface(mesh, &self.strands, self.height, Vec3::ZERO);
        for rows in &mut targets.deltas {
            rows.resize(
                mesh.vertices.len(),
                Vertex {
                    position: Vec3::ZERO,
                    normal: Vec3::ZERO,
                },
            );
        }
    }
    pub(super) fn authored_times(&self, clip: Clip, fps: u32) -> std::io::Result<Vec<f32>> {
        let old = super::animation_times(clip, fps)?;
        let Some(l) = self
            .layer
            .as_ref()
            .filter(|l| l.clip == Base::from(clip) && !l.tracks.is_empty())
        else {
            return Ok(old);
        };
        let steps = old.len() - 1;
        // Compare rational times, not approximate differences at near-coincident keys.
        let mut ticks: Vec<u16> = l
            .tracks
            .iter()
            .flat_map(|t| t.keys.iter().map(|k| k.tick))
            .collect();
        ticks.sort_unstable();
        ticks.dedup();
        let mut times = old;
        for t in ticks {
            if !(usize::from(t) * steps).is_multiple_of(1000) {
                times.push(clip.duration() * (f32::from(t) / 1000.));
            }
        }
        times.sort_by(f32::total_cmp);
        Ok(times)
    }
}
const _: () = assert!(3 * SEGMENTS + 163 <= CAP);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{Generated, Scene};
    use serde_json::{json, Value};

    fn base() -> Value {
        serde_json::from_str(include_str!("../examples/human.scene.json")).unwrap()
    }
    fn authored() -> Scene {
        Scene::parse(include_str!("../examples/authored-motion.scene.json")).unwrap()
    }

    #[test]
    fn native_four_effector_fk_hits_interpolated_points_with_unstretched_segments() {
        let mut v = base();
        let names = ["arm_l", "arm_r", "leg_l", "leg_r"];
        v["objects"][0]["geometry"]["motion"] = json!({"clip":"walk","tracks":names.into_iter().map(|n|json!({"limb":n,"keys":[{"tick":100,"target":[0.05,-0.65,0.27]},{"tick":700,"target":[-0.18,-0.33,0.54]}]})).collect::<Vec<_>>()});
        let s = Scene::parse(&v.to_string()).unwrap();
        let a = Animator::new(&s.objects[0]).unwrap();
        let aa = asset();
        for tick in [0., 100., 250., 400., 700., 850., 999.] {
            let sec = Clip::Walk.duration() * tick / 1000.;
            let (_, base) = a.base_motion(Clip::Walk, sec);
            let (_, w) = a.motion(Clip::Walk, sec);
            let lerp = if (100. ..=700.).contains(&tick) {
                (tick - 100.) / 600.
            } else {
                (400. - (tick - 700.0_f32).rem_euclid(1000.)) / 400.
            };
            let fraction = Vec3::new(0.05, -0.65, 0.27).lerp(Vec3::new(-0.18, -0.33, 0.54), lerp);
            for l in [aa.left_arm, aa.right_arm, aa.left_leg, aa.right_leg] {
                let lengths = |q: &[Transform; CAP]| {
                    [
                        q[l.top].p.distance(q[l.hinge].p),
                        q[l.hinge].p.distance(q[l.end].p),
                    ]
                };
                let [u, d] = lengths(&base);
                for (x, y) in lengths(&w).into_iter().zip([u, d]) {
                    assert!((x - y).abs() < 2e-6);
                }
                let expected = w[l.top].p + fraction * (u + d);
                assert!(
                    expected.distance(w[l.end].p) < 2e-5,
                    "tick {tick}: {}",
                    expected.distance(w[l.end].p)
                );
            }
        }
        let (_, expected) = a.base_motion(Clip::Run, 0.2);
        let (_, actual) = a.motion(Clip::Run, 0.2);
        for (x, y) in expected.iter().zip(actual) {
            assert_eq!(x.p, y.p);
            assert_eq!(x.q, y.q);
        }
    }
    #[test]
    fn native_followers_are_pinned_length_preserving_seek_stable_and_visible() {
        let s = authored();
        let a = Animator::new(&s.objects[0]).unwrap();
        let mut got_max = [0.0_f32; 3];
        for t in (0..20).map(|i| i as f32 * Clip::Walk.duration() / 20.) {
            let (_, w) = a.motion(Clip::Walk, t);
            let posed = a.mesh_at(Clip::Walk, t);
            for (n, &f) in a.strands.iter().enumerate() {
                let at = a.surface_start + n * STRAND_VERTICES;
                let origin = w[f.parent].p + w[f.parent].q * (f.centers[0] - a.heads[f.parent]);
                assert!(origin.distance(w[f.first].p) < 2e-6);
                for j in 0..SEGMENTS - 1 {
                    let len = w[f.first + j].p.distance(w[f.first + j + 1].p);
                    assert!((len - f.centers[j].distance(f.centers[j + 1])).abs() < 1e-6);
                }
                assert!(
                    posed.vertices[at + STRAND_VERTICES - 2]
                        .position
                        .distance(origin + a.origin)
                        < 2e-6
                );
                let free = posed.vertices[at + STRAND_VERTICES - 1].position;
                let rigid = w[f.parent].p
                    + w[f.parent].q * (f.centers[SEGMENTS] - a.heads[f.parent])
                    + a.origin;
                got_max[n] = got_max[n].max(free.distance(rigid));
            }
        }
        eprintln!("maximum accessory tip deviation from rigid parent: {got_max:?} m");
        assert!(got_max.iter().all(|v| *v > 0.002 && *v < 0.7));
        let m = a.mesh_at(Clip::Walk, 0.37);
        let _seek = a.mesh_at(Clip::Walk, 0.089);
        assert_eq!(m, a.mesh_at(Clip::Walk, 0.37));
        assert_eq!(
            a.mesh_at(Clip::Walk, 0.),
            a.mesh_at(Clip::Walk, Clip::Walk.duration())
        );
        let mut api = Vec::new();
        a.append_clip_meshes(Clip::Walk, 0.37, &mut api);
        assert_eq!(api.len(), 4);
        let mut render = crate::render::Renderer::new();
        let mut view = |meshes| {
            render
                .render(
                    &Generated {
                        meshes,
                        camera: s.camera,
                        light: s.light,
                    },
                    &s.camera,
                    128,
                    112,
                )
                .unwrap()
                .to_vec()
        };
        let rgb = view(vec![m]);
        let separate = view(api);
        assert_eq!(rgb, separate);
    }
    #[test]
    fn native_rejects_bad_authorship_without_installing_a_partial_atomic_batch() {
        let mut s = authored();
        let before = s.clone();
        let motion = &serde_json::to_value(&s.objects[0].geometry).unwrap()["motion"];
        let mut bad = Vec::new();
        for (p, value) in [
            ("/tracks/0/keys/1/tick", json!(0)),
            ("/tracks/0/keys/2/tick", json!(1000)),
            ("/tracks/0/keys/1/target", json!([4, 0, 0])),
            ("/tracks/0/limb", json!("leg_r")),
            ("/followers/0", json!("tail")),
            ("/tracks/0/keys", json!([])),
            (
                "/tracks/0",
                json!(["arm_l",[{"tick":100,"target":[0,0,0]}]]),
            ),
            ("/tracks/0/keys/0", json!([0, [0, 0, 0]])),
            ("/tracks/0/limb", json!({"arm_l":null})),
            ("/clip", json!({"walk":null})),
            ("/followers/0", json!({"cloth":null})),
        ] {
            let mut m = motion.clone();
            *m.pointer_mut(p).unwrap() = value;
            bad.push(m);
        }
        bad.extend([json!({"clip":"walk"}),json!(null),json!({"clip":"walk","tracks":[{"limb":"arm_l","keys":[{"tick":5,"target":[0,0,0],"unknown":1}]}]}),json!({"clip":"walk","tracks":[{"limb":"leg_l","keys":(0..33).map(|i|json!({"tick":i,"target":[0,0,0]})).collect::<Vec<_>>()}]})]);
        for m in bad {
            let mut g = serde_json::to_value(&s.objects[0].geometry).unwrap();
            g["motion"] = m;
            let batch = json!({"version":1,"commands":[{"op":"modify_object","id":"adult_manikin","position":[0.1,0,0]},{"op":"modify_object","id":"adult_manikin","geometry":g}]});
            assert!(s.apply_json(&batch.to_string()).is_err());
            assert_eq!(s, before);
        }
    }
}
