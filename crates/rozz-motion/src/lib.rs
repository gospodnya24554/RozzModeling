//! Portable native animation data. Ticks are thousandths of one looping clip.
//! No elapsed-frame accumulator: an arbitrary seek replays the same bounded input history.
use glam::{Quat, Vec3};
use serde::{
    de::{Error, SeqAccess, Visitor},
    Deserialize, Deserializer, Serialize,
};
use std::fmt;

pub const MAX_KEYS: usize = 32;
pub const SEGMENTS: usize = 5;
pub const SIDES: usize = 8;
pub const STRAND_VERTICES: usize = (SEGMENTS + 1) * SIDES + 2;
pub const STRAND_TRIANGLES: usize = 2 * SIDES * (SEGMENTS + 1);

fn cap<'de, D: Deserializer<'de>, T: Deserialize<'de>, const N: usize>(
    d: D,
) -> Result<Vec<T>, D::Error> {
    struct Bounded<T, const N: usize>(std::marker::PhantomData<T>);
    impl<'de, T: Deserialize<'de>, const N: usize> Visitor<'de> for Bounded<T, N> {
        type Value = Vec<T>;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "at most {N} items")
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Vec<T>, A::Error> {
            let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(N));
            while let Some(value) = seq.next_element()? {
                if out.len() == N {
                    return Err(Error::custom("motion list exceeds its bound"));
                }
                out.push(value);
            }
            Ok(out)
        }
    }
    d.deserialize_seq(Bounded::<T, N>(std::marker::PhantomData))
}
// A derived Rust struct also accepts a positional array. The native JSON
// contract requires named records and literal enum strings even inside lists.
fn named<'de, D: Deserializer<'de>, T: Deserialize<'de>>(d: D) -> Result<T, D::Error> {
    struct Object<T>(std::marker::PhantomData<T>);
    impl<'de, T: Deserialize<'de>> Visitor<'de> for Object<T> {
        type Value = T;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a named motion record")
        }
        fn visit_map<A: serde::de::MapAccess<'de>>(self, map: A) -> Result<T, A::Error> {
            T::deserialize(serde::de::value::MapAccessDeserializer::new(map))
        }
    }
    d.deserialize_map(Object(std::marker::PhantomData))
}
#[derive(Deserialize)]
#[serde(bound(deserialize = "T:Deserialize<'de>"))]
struct Named<T>(#[serde(deserialize_with = "named")] T);
fn records<'de, D: Deserializer<'de>, T: Deserialize<'de>, const N: usize>(
    d: D,
) -> Result<Vec<T>, D::Error> {
    Ok(cap::<D, Named<T>, N>(d)?.into_iter().map(|v| v.0).collect())
}
fn text_enum<'de, D: Deserializer<'de>, T: serde::de::DeserializeOwned>(
    d: D,
) -> Result<T, D::Error> {
    struct Label<T>(std::marker::PhantomData<T>);
    impl<T: serde::de::DeserializeOwned> Visitor<'_> for Label<T> {
        type Value = T;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a motion enum string")
        }
        fn visit_str<E: serde::de::Error>(self, s: &str) -> Result<T, E> {
            T::deserialize(serde::de::value::StrDeserializer::new(s))
        }
    }
    d.deserialize_str(Label(std::marker::PhantomData))
}
fn kinds<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<Kind>, D::Error> {
    #[derive(Deserialize)]
    struct Label(#[serde(deserialize_with = "text_enum")] Kind);
    Ok(cap::<D, Label, 3>(d)?.into_iter().map(|v| v.0).collect())
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Base {
    Idle,
    Walk,
    Run,
    Wave,
    Jaw,
}
impl Base {
    pub const ALL: [Self; 5] = [Self::Idle, Self::Walk, Self::Run, Self::Wave, Self::Jaw];
    pub fn label(self) -> &'static str {
        match self {
            Self::Idle => "Idle",
            Self::Walk => "Walk",
            Self::Run => "Run",
            Self::Wave => "Wave",
            Self::Jaw => "Jaw",
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Limb {
    ArmL,
    ArmR,
    LegL,
    LegR,
}
impl Limb {
    pub const ALL: [Self; 4] = [Self::ArmL, Self::ArmR, Self::LegL, Self::LegR];
    pub fn label(self) -> &'static str {
        match self {
            Self::ArmL => "Arm L",
            Self::ArmR => "Arm R",
            Self::LegL => "Leg L",
            Self::LegR => "Leg R",
        }
    }
    /// Each limb has a stable anatomical bend preference, in actor space.
    pub fn pole(self) -> Vec3 {
        match self {
            Self::ArmL => Vec3::new(0.35, 0., -1.),
            Self::ArmR => Vec3::new(-0.35, 0., -1.),
            _ => Vec3::Z,
        }
    }
    pub fn initial(self) -> Vec3 {
        match self {
            Self::ArmL => Vec3::new(0.30, -0.65, 0.28),
            Self::ArmR => Vec3::new(-0.30, -0.65, 0.28),
            Self::LegL => Vec3::new(0.08, -0.88, 0.13),
            Self::LegR => Vec3::new(-0.08, -0.88, 0.13),
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Cloth,
    Hair,
    Tail,
}
impl Kind {
    pub const ALL: [Self; 3] = [Self::Cloth, Self::Hair, Self::Tail];
    pub fn label(self) -> &'static str {
        match self {
            Self::Cloth => "Cloth",
            Self::Hair => "Hair",
            Self::Tail => "Tail",
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Key {
    pub tick: u16,
    pub target: Vec3,
}
impl Key {
    fn check(&self) -> Result<(), &'static str> {
        if self.tick >= 1000 {
            return Err("key tick must be an integer in 0..999");
        }
        if !self.target.is_finite() || self.target.abs().max_element() > 1. {
            return Err("target must contain three finite reach fractions in -1..1");
        }
        Ok(())
    }
}
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Track {
    #[serde(deserialize_with = "text_enum")]
    pub limb: Limb,
    #[serde(deserialize_with = "records::<_,_,MAX_KEYS>")]
    pub keys: Vec<Key>,
}
impl Track {
    /// Linear in Cartesian target coordinates (not Euler angles), including wrap to the first key.
    pub fn sample(&self, tick: f32) -> Vec3 {
        let t = tick.rem_euclid(1000.);
        let at = self.keys.partition_point(|k| f32::from(k.tick) <= t);
        let a = self.keys[(at + self.keys.len() - 1) % self.keys.len()];
        let b = self.keys[at % self.keys.len()];
        if a.tick == b.tick {
            return a.target;
        }
        let elapsed = (t - f32::from(a.tick)).rem_euclid(1000.);
        let span = (f32::from(b.tick) - f32::from(a.tick)).rem_euclid(1000.);
        a.target.lerp(b.target, (elapsed / span).clamp(0., 1.))
    }
}
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Layer {
    #[serde(deserialize_with = "text_enum")]
    pub clip: Base,
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "records::<_,_,4>"
    )]
    pub tracks: Vec<Track>,
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "kinds"
    )]
    pub followers: Vec<Kind>,
}
impl Layer {
    pub fn new(clip: Base) -> Self {
        Self {
            clip,
            tracks: Vec::new(),
            followers: Vec::new(),
        }
    }
    pub fn empty(&self) -> bool {
        self.tracks.is_empty() && self.followers.is_empty()
    }
    pub fn check(&self) -> Result<(), &'static str> {
        if self.empty() {
            return Err("empty motion layer must be removed");
        }
        if self.tracks.len() > 4 || self.followers.len() > 3 {
            return Err("motion has too many tracks or followers");
        }
        for (i, t) in self.tracks.iter().enumerate() {
            if self.tracks[..i].iter().any(|k| k.limb == t.limb) {
                return Err("duplicate limb track");
            }
            if t.keys.is_empty() || t.keys.len() > MAX_KEYS {
                return Err("expected 1..32 keys per limb");
            }
            for (j, key) in t.keys.iter().enumerate() {
                key.check()?;
                if j > 0 && key.tick <= t.keys[j - 1].tick {
                    return Err("ticks must be strictly increasing");
                }
            }
        }
        for (i, k) in self.followers.iter().enumerate() {
            if self.followers[..i].contains(k) {
                return Err("duplicate follower");
            }
        }
        Ok(())
    }
    pub fn put(&mut self, limb: Limb, key: Key) -> Result<(), &'static str> {
        key.check()?;
        if let Some(t) = self.tracks.iter_mut().find(|t| t.limb == limb) {
            match t.keys.binary_search_by_key(&key.tick, |x| x.tick) {
                Ok(i) => t.keys[i] = key,
                Err(i) if t.keys.len() < MAX_KEYS => t.keys.insert(i, key),
                Err(_) => return Err("limb already has 32 keys"),
            }
        } else {
            self.tracks.push(Track {
                limb,
                keys: vec![key],
            });
        }
        Ok(())
    }
    pub fn remove(&mut self, limb: Limb, tick: u16) -> bool {
        let Some(i) = self.tracks.iter().position(|t| t.limb == limb) else {
            return false;
        };
        let Ok(at) = self.tracks[i].keys.binary_search_by_key(&tick, |k| k.tick) else {
            return false;
        };
        self.tracks[i].keys.remove(at);
        if self.tracks[i].keys.is_empty() {
            self.tracks.remove(i);
        }
        true
    }
    pub fn retime(&mut self, limb: Limb, from: u16, to: u16) -> Result<(), &'static str> {
        if to >= 1000 {
            return Err("tick outside 0..999");
        }
        let t = self
            .tracks
            .iter_mut()
            .find(|t| t.limb == limb)
            .ok_or("limb has no keys")?;
        let ix = t
            .keys
            .binary_search_by_key(&from, |k| k.tick)
            .map_err(|_| "selected key no longer exists")?;
        if from == to {
            return Ok(());
        }
        if t.keys.binary_search_by_key(&to, |k| k.tick).is_ok() {
            return Err("another key already occupies the destination");
        }
        let mut key = t.keys.remove(ix);
        key.tick = to;
        let dest = t.keys.partition_point(|k| k.tick < to);
        t.keys.insert(dest, key);
        Ok(())
    }
    pub fn flip(&mut self, kind: Kind) {
        if let Some(i) = self.followers.iter().position(|&e| e == kind) {
            self.followers.remove(i);
        } else {
            self.followers.push(kind);
        }
    }
    pub fn heap_bytes(&self) -> usize {
        self.tracks.capacity() * size_of::<Track>()
            + self
                .tracks
                .iter()
                .map(|t| t.keys.capacity() * size_of::<Key>())
                .sum::<usize>()
            + self.followers.capacity() * size_of::<Kind>()
    }
}
pub struct Bend {
    pub hinge: Vec3,
    pub end: Vec3,
}
/// Root-relative end target and bend pole; signed inner/outer annulus saturation.
pub fn bend(target: Vec3, pole: Vec3, upper: f32, lower: f32) -> Bend {
    let dir = target.normalize_or(Vec3::NEG_Y);
    let margin = (upper.min(lower) * 1e-4).max(1e-7);
    let d = target
        .length()
        .clamp((upper - lower).abs() + margin, upper + lower - margin);
    let cross = pole - dir * pole.dot(dir);
    let normal = if cross.length_squared() > 1e-8 {
        cross.normalize()
    } else {
        dir.any_orthonormal_vector()
    };
    let along = (upper * upper - lower * lower + d * d) / (2. * d);
    let radius = ((upper - along) * (upper + along)).max(0.).sqrt();
    Bend {
        hinge: dir * along + normal * radius,
        end: dir * d,
    }
}
/// Retain small arcs (ordinary from_rotation_arc treats very close axes as identical).
pub fn direction_arc(from: Vec3, to: Vec3) -> Quat {
    let a = from.normalize_or(Vec3::X);
    let b = to.normalize_or(a);
    let cross = a.cross(b);
    let sin = cross.length();
    let cos = a.dot(b).clamp(-1., 1.);
    if sin > 1e-7 {
        Quat::from_axis_angle(cross / sin, sin.atan2(cos))
    } else if cos < 0. {
        Quat::from_axis_angle(a.any_orthonormal_vector(), std::f32::consts::PI)
    } else {
        Quat::IDENTITY
    }
}
/// Three causal frame samples at 45, 90, 135 ms. The newest contributes most;
/// lag grows toward the free end. Inputs are in the same normalized anchor space.
pub const HISTORY_SECONDS: [f32; 3] = [0.045, 0.090, 0.135];
pub fn lag(kind: Kind, now: Vec3, history: [Vec3; 3], depth: f32) -> Vec3 {
    let deflection =
        (history[0] - now) * 0.48 + (history[1] - now) * 0.34 + (history[2] - now) * 0.18;
    let gain = match kind {
        Kind::Cloth => 0.62,
        Kind::Hair => 0.88,
        Kind::Tail => 1.15,
    };
    (deflection * gain * depth).clamp_length_max(0.22)
}
#[cfg(test)]
mod tests;
