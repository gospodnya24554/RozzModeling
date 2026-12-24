//! Closed saved-pose slot for two right-arm joints on one authored Bo key.
use crate::{error, Result};

pub(super) const TIME_BITS: u32 = 0x3e9a_40ed;
pub(super) const LEGACY: Selection = Selection {
    clip: ActorClip::Walk,
    key: 12,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ActorClip {
    Walk,
    Run,
}

impl ActorClip {
    pub(super) fn parse(text: &str) -> Result<Self> {
        match text {
            "Walk" => Ok(Self::Walk),
            "Run" => Ok(Self::Run),
            _ => Err(error(
                "actor_pose_scope",
                "--clip",
                "expected the exact Walk or Run clip",
            )),
        }
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Walk => "Walk",
            Self::Run => "Run",
        }
    }

    pub(super) fn tag(self) -> u32 {
        match self {
            Self::Walk => 0,
            Self::Run => 1,
        }
    }

    pub(super) fn from_tag(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Walk),
            1 => Some(Self::Run),
            _ => None,
        }
    }

    pub(super) fn keys(self) -> usize {
        match self {
            Self::Walk => 48,
            Self::Run => 33,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Selection {
    pub(super) clip: ActorClip,
    pub(super) key: usize,
}

impl Selection {
    pub(super) fn new(clip: ActorClip, key: usize) -> Result<Self> {
        if key >= clip.keys() {
            return Err(error(
                "actor_pose_scope",
                "--key",
                "key is outside the authored clip",
            ));
        }
        Ok(Self { clip, key })
    }

    pub(super) fn key_arg(word: &str) -> Result<usize> {
        word.parse::<usize>()
            .ok()
            .filter(|v| {
                *v < 256
                    && word.len() <= 3
                    && word.bytes().all(|b| b.is_ascii_digit())
                    && (word == "0" || !word.starts_with('0'))
            })
            .ok_or_else(|| {
                error(
                    "actor_pose_scope",
                    "--key",
                    "expected a canonical nonnegative authored key ordinal",
                )
            })
    }
}

#[derive(Clone, Copy)]
pub(super) enum ArmJoint {
    Upper,
    Lower,
}
impl ArmJoint {
    pub(super) const ALL: [Self; 2] = [Self::Upper, Self::Lower];

    pub(super) fn slot(self) -> usize {
        match self {
            Self::Upper => 0,
            Self::Lower => 1,
        }
    }
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Upper => "upperarm01.R",
            Self::Lower => "lowerarm01.R",
        }
    }
    pub(super) fn node(self) -> usize {
        match self {
            Self::Upper => 76,
            Self::Lower => 78,
        }
    }
    pub(super) fn parse(text: &str, flag: &'static str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|j| j.name() == text)
            .ok_or_else(|| {
                error(
                    "actor_pose_scope",
                    flag,
                    "expected the exact upperarm01.R or lowerarm01.R joint",
                )
            })
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct LocalZ(f32);

impl LocalZ {
    pub(super) fn parse(text: &str, flag: &'static str) -> Result<Self> {
        let invalid = || {
            error(
                "actor_pose_angle",
                flag,
                "expected finite signed degrees in -10..=10",
            )
        };
        if text.len() > 64 {
            return Err(invalid());
        }
        let n = text.parse::<f64>().map_err(|_| invalid())?;
        if !n.is_finite() || n.abs() > 10. {
            return Err(invalid());
        }
        let narrowed = n as f32;
        // Don't silently turn a positive/negative edit into clear.
        if narrowed == 0. {
            if text
                .split(['e', 'E'])
                .next()
                .unwrap_or("")
                .bytes()
                .any(|b| (b'1'..=b'9').contains(&b))
            {
                return Err(invalid());
            }
            return Ok(Self(0.));
        }
        Ok(Self(narrowed))
    }

    pub(super) fn from_word(word: u32, allow_zero: bool) -> Result<Self> {
        let n = f32::from_bits(word);
        if !n.is_finite() || (n == 0. && (!allow_zero || word != 0)) || n.abs() > 10. {
            return Err(error(
                "invalid_actor_project",
                "--actor-project",
                "expected canonical finite arm angles in -10..=10",
            ));
        }
        Ok(Self(n))
    }
    pub(super) fn degrees(self) -> f32 {
        self.0
    }
    pub(super) fn has_edit(self) -> bool {
        self.0 != 0.
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct ArmZ {
    pub(super) angles: [LocalZ; 2],
}

impl ArmZ {
    pub(super) fn for_joint(self, j: ArmJoint) -> LocalZ {
        self.angles[j.slot()]
    }
    pub(super) fn has_edit(self) -> bool {
        self.angles.iter().any(|a| a.has_edit())
    }
}

#[derive(Clone, Copy)]
pub(super) struct SavedPose {
    pub(super) selection: Selection,
    pub(super) time_bits: u32,
    pub(super) arm: ArmZ,
}

impl SavedPose {
    pub(super) fn legacy_v2(self) -> bool {
        self.selection == LEGACY
            && !self.arm.for_joint(ArmJoint::Upper).has_edit()
            && self.arm.for_joint(ArmJoint::Lower).has_edit()
    }
}
