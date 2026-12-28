//! Calibrated facial form on the existing canonical adult bind mesh.
use crate::scene::SceneError;
use glam::Vec3;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum HairStyle {
    #[default]
    Classic,
    Swept,
    Short,
    Long,
    Parted,
    Bob,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FacialForm {
    jaw_width: f32,
    cheek_depth: f32,
    #[serde(default, skip_serializing_if = "zero")]
    skull_width: f32,
    #[serde(default, skip_serializing_if = "zero")]
    nose_length: f32,
    #[serde(default, skip_serializing_if = "zero")]
    asymmetry: f32,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::scene::present"
    )]
    smile: Option<f32>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::scene::present"
    )]
    brow_raise: Option<f32>,
    #[serde(default, skip_serializing_if = "zero")]
    eye_size: f32,
    #[serde(default, skip_serializing_if = "zero")]
    hair_volume: f32,
    #[serde(default, skip_serializing_if = "zero")]
    hair_length: f32,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::scene::present"
    )]
    eye_color: Option<[f32; 3]>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::scene::present"
    )]
    hair_color: Option<[f32; 3]>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::scene::present"
    )]
    hair_style: Option<HairStyle>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::scene::present"
    )]
    pub(super) identity: Option<super::identity::Identity>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::scene::present"
    )]
    pub(super) skin_detail: Option<super::pores::SkinDetail>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::scene::present"
    )]
    pub(super) expression: Option<super::identity::Expression>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::scene::present"
    )]
    pub(super) frown: Option<f32>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::scene::present"
    )]
    pub(super) squint: Option<f32>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::scene::present"
    )]
    lip_color: Option<[f32; 3]>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::scene::present"
    )]
    facial_hair: Option<super::clothing::FacialHairStyle>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::scene::present"
    )]
    outfit: Option<super::clothing::Outfit>,
}

pub(super) fn zero(v: &f32) -> bool {
    *v == 0.
}
pub(super) fn smooth(lo: f32, hi: f32, x: f32) -> f32 {
    let v = ((x - lo) / (hi - lo)).clamp(0., 1.);
    v * v * (3. - 2. * v)
}
impl FacialForm {
    pub(crate) fn extended(self) -> bool {
        self.identity.is_some()
            || self.skin_detail.is_some()
            || self.wide_targets()
            || self.skull_width != 0.
            || self.nose_length != 0.
            || self.asymmetry != 0.
            || self.smile.is_some()
            || self.brow_raise.is_some()
            || self.eye_color.is_some()
            || self.hair_color.is_some()
            || self.hair_style.is_some()
            || self.lip_color.is_some()
            || self.facial_hair.is_some()
            || self.outfit.is_some()
            || self.hair_length != 0.
            || self.has_pigment()
    }
    pub(crate) fn has_pigment(self) -> bool {
        self.eye_size != 0.
            || self.hair_volume != 0.
            || self.hair_length != 0.
            || self
                .facial_hair
                .is_some_and(|f| !matches!(f, super::clothing::FacialHairStyle::None))
            || self.outfit.is_some_and(|o| !o.is_empty())
    }
    pub(crate) fn facial_hair(self) -> super::clothing::FacialHairStyle {
        self.facial_hair.unwrap_or_default()
    }
    pub(crate) fn outfit(self) -> Option<super::clothing::Outfit> {
        self.outfit.filter(|o| !o.is_empty())
    }
    pub(crate) fn resolved_lip_color(self, skin_color: Vec3) -> Vec3 {
        if let Some(c) = self.lip_color {
            return Vec3::from_array(c);
        }
        Vec3::new(
            skin_color.x * 0.94 + 0.06,
            skin_color.y * 0.56 + 0.02,
            skin_color.z * 0.56 + 0.02,
        )
        .clamp(Vec3::splat(0.06), Vec3::splat(0.88))
    }
    pub(crate) fn has_eyes(self) -> bool {
        self.eye_size > 0.
    }
    pub(super) fn eye_size(self) -> f32 {
        self.eye_size
    }
    pub(crate) fn hair_length(self) -> f32 {
        self.hair_length
    }
    pub(crate) fn hair_volume_amount(self) -> f32 {
        self.hair_volume
    }
    pub(crate) fn hair_style(self) -> HairStyle {
        self.hair_style.unwrap_or_default()
    }
    pub(crate) fn resolved_eye_color(self) -> Vec3 {
        self.eye_color
            .map(Vec3::from_array)
            .unwrap_or(Vec3::new(0.095, 0.215, 0.175))
    }
    pub(crate) fn resolved_hair_color(self) -> Vec3 {
        self.hair_color
            .map(Vec3::from_array)
            .unwrap_or(Vec3::new(0.033, 0.015, 0.008))
    }
    pub(super) fn wide_targets(self) -> bool {
        self.expression.is_some() || self.frown.is_some() || self.squint.is_some()
    }
    pub(crate) fn identity_bind(self, p: Vec3, deformed: Vec3) -> Vec3 {
        self.identity
            .map_or(deformed, |profile| profile.apply(p, deformed))
    }
    pub(crate) fn has_detail(self) -> bool {
        self.skin_detail.is_some()
    }
    pub(super) fn weights(self) -> [f32; 4] {
        let v = self.expression.map_or([0.; 4], |e| e.weights());
        [
            self.smile.unwrap_or(v[0]),
            self.brow_raise.unwrap_or(v[1]),
            self.frown.unwrap_or(v[2]),
            self.squint.unwrap_or(v[3]),
        ]
    }
    pub(super) fn with_weights(mut self, w: [f32; 4]) -> Self {
        self.smile = Some(w[0]);
        self.brow_raise = Some(w[1]);
        if self.wide_targets() {
            self.frown = Some(w[2]);
            self.squint = Some(w[3]);
        }
        self
    }
    pub(crate) fn has_hair(self) -> bool {
        self.hair_volume > 0. || self.hair_length > 0.
    }
    // Same head landmarks drive pigmentation and sculpting; coordinates are
    // normalized bind space so displacement follows height, build and skin.
    pub(super) fn hairline(p: Vec3) -> f32 {
        0.929 + 0.034 * smooth(-0.027, 0.023, p.z) + 0.003 * (1. - smooth(0.005, 0.032, p.x.abs()))
    }
    pub(super) fn surface_zone(self, p: Vec3) -> usize {
        if self.has_hair() && p.y > Self::hairline(p) {
            return 1;
        }
        0
    }
    pub(super) fn pigment(self, zone: usize, skin: Vec3) -> Vec3 {
        match zone {
            1 => {
                let target = self.resolved_hair_color();
                let weight = if self.hair_length > 0. {
                    1.0
                } else {
                    self.hair_volume.sqrt()
                };
                skin.lerp(target, weight)
            }
            _ => skin,
        }
    }

    pub(crate) fn is_neutral(&self) -> bool {
        self.jaw_width == 0. && self.cheek_depth == 0. && !self.extended()
    }

    pub(crate) fn validate_scope(
        self,
        shape: [f32; 4],
        origin: Vec3,
        has_controller: bool,
        path: &str,
    ) -> Result<(), SceneError> {
        for (field, value) in [
            ("jaw_width", self.jaw_width),
            ("cheek_depth", self.cheek_depth),
            ("skull_width", self.skull_width),
            ("nose_length", self.nose_length),
            ("asymmetry", self.asymmetry),
        ] {
            if !(-1.0..=1.0).contains(&value) {
                return Err(crate::error(
                    "invalid_range",
                    format!("{path}.{field}"),
                    "expected a finite value in -1..=1",
                ));
            }
        }
        let [smile, brow, frown, squint] = self.weights();
        for (field, v) in [
            ("smile", smile),
            ("brow_raise", brow),
            ("frown", frown),
            ("squint", squint),
            ("eye_size", self.eye_size),
            ("hair_volume", self.hair_volume),
            ("hair_length", self.hair_length),
        ] {
            if !(0. ..=1.).contains(&v) {
                return Err(crate::error(
                    "invalid_range",
                    format!("{path}.{field}"),
                    "expected a finite weight in 0..=1",
                ));
            }
        }
        for (field, rgb) in [
            ("eye_color", self.eye_color),
            ("hair_color", self.hair_color),
            ("lip_color", self.lip_color),
        ] {
            if let Some(c) = rgb {
                if c.iter().any(|&v| !(0. ..=1.).contains(&v)) {
                    return Err(crate::error(
                        "invalid_range",
                        format!("{path}.{field}"),
                        "expected finite linear RGB components in 0..=1",
                    ));
                }
            }
        }
        if let Some(o) = self.outfit {
            o.validate(path)?;
        }
        if let Some(i) = self.identity {
            i.validate(path)?;
        }
        if let Some(d) = self.skin_detail {
            d.validate(path)?;
        }
        if self.is_neutral() {
            return Ok(());
        }
        if has_controller || (!self.extended() && shape != crate::rig::STOCK_HUMAN_SHAPE) {
            let why = if self.extended() {
                "extended head form cannot share a local bend, saved pose or custom joint"
            } else {
                "face form requires the exact canonical adult body shape without a local bend, saved pose or custom joint"
            };
            return Err(crate::error("facial_form_scope", path, why));
        }
        if !origin.is_finite() || origin.abs().max_element() > 8. {
            return Err(crate::error(
                "facial_form_precision",
                path,
                "face form requires object translation within -8..=8 m on each axis",
            ));
        }
        Ok(())
    }

    pub(super) fn prepare(self) -> PreparedFacialForm {
        PreparedFacialForm {
            form: self,
            identity: self.identity.map(super::identity::Identity::prepare),
            extended: self.extended(),
            weights: self.weights(),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct PreparedFacialForm {
    form: FacialForm,
    identity: Option<super::identity::PreparedIdentity>,
    extended: bool,
    weights: [f32; 4],
}

impl PreparedFacialForm {
    #[inline]
    pub(super) fn apply(&self, local: Vec3, mut deformed: Vec3) -> Vec3 {
        if let Some(id) = &self.identity {
            deformed = id.apply(local, deformed);
        }
        let f = self.form;
        let x = local.x.abs();
        if f.jaw_width != 0. {
            let weight = 0.0034
                * super::bell(x, 0.023, 0.017)
                * super::bell(local.y, 0.884, 0.013)
                * super::bell(local.z, 0.014, 0.011);
            if weight != 0. {
                deformed.x += weight.copysign(local.x) * f.jaw_width;
            }
        }
        if f.cheek_depth != 0. {
            let weight = 0.0028
                * super::bell(x, 0.029, 0.016)
                * super::bell(local.y, 0.908, 0.015)
                * super::bell(local.z, 0.014, 0.025);
            if weight != 0. {
                deformed.z += weight * f.cheek_depth;
            }
        }
        if !self.extended || local.y < 0.858 {
            return deformed;
        }
        let front = smooth(0.003, 0.023, local.z);
        let y = local.y;
        deformed.x += local.x * (0.13 * f.skull_width * smooth(0.913, 0.970, y));
        deformed.z += f.nose_length
            * 0.0061
            * super::bell(x, 0., 0.015)
            * super::bell(y, 0.907, 0.019)
            * front;
        let cheek = super::bell(y, 0.901, 0.037)
            * super::bell(x, 0.027, 0.026)
            * smooth(-0.017, 0.018, local.z);
        deformed.y += f.asymmetry * 0.0028 * (local.x / 0.015).clamp(-1., 1.) * cheek;
        deformed.x += f.asymmetry * 0.0015 * cheek;
        let [smile, brow, frown, squint] = self.weights;
        let lip = super::bell(x, 0.012, 0.013) * super::bell(y, 0.892, 0.012) * front;
        deformed.y += 0.0035 * smile * lip;
        deformed.x += (0.0016 * smile * lip).copysign(local.x);
        let brow_band = super::bell(x, 0.020, 0.019) * super::bell(y, 0.938, 0.012) * front;
        deformed.y += 0.0040 * brow * brow_band;
        let lid = super::bell(x, 0.019, 0.016) * super::bell(y, 0.925, 0.010) * front;
        if frown != 0. {
            deformed.y -= 0.0019 * frown * lip;
            deformed.z +=
                0.00055 * frown * super::bell(x, 0., 0.017) * super::bell(y, 0.889, 0.011) * front;
        }
        if squint != 0. {
            deformed.y -= (y - 0.9252) * 0.44 * squint * lid;
            deformed.y -= 0.0014 * squint * brow_band;
        }
        deformed.z += 0.0023 * f.eye_size * lid;
        deformed.y += (y - 0.925) * 0.20 * f.eye_size * lid;
        let line = FacialForm::hairline(local);
        let hair = f.hair_volume * smooth(line - 0.006, line + 0.013, y);
        deformed.x += hair * 0.10 * local.x;
        deformed.y += hair * 0.0075 * smooth(0.934, 0.996, y);
        deformed.z += hair * 0.09 * (local.z + 0.033);
        deformed
    }
}
