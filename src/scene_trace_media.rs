//! Authored finite CPU trace media. Scene persistence is independent of the renderer.
use super::{error, patch, Checked, Geometry, Named, Scene};
use glam::{Vec3, Vec3A};
use rozz_trace_medium::{Bounds, Fog, Interior, Medium, Subsurface};
use serde::{
    de::{self, SeqAccess, Visitor},
    Deserialize, Deserializer, Serialize,
};

const MAX_SSS: usize = 8;

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TraceMedia {
    #[serde(
        default,
        deserialize_with = "patch",
        skip_serializing_if = "Option::is_none"
    )]
    pub(crate) fog: Option<FogSpec>,
    #[serde(
        default,
        deserialize_with = "subsurface_list",
        skip_serializing_if = "Option::is_none"
    )]
    pub(crate) subsurface: Option<Vec<SubsurfaceSpec>>,
}

fn subsurface_list<'de, D: Deserializer<'de>>(
    d: D,
) -> Result<Option<Vec<SubsurfaceSpec>>, D::Error> {
    struct Bindings;
    impl<'de> Visitor<'de> for Bindings {
        type Value = Option<Vec<SubsurfaceSpec>>;
        fn expecting(&self, out: &mut std::fmt::Formatter) -> std::fmt::Result {
            out.write_str("a list of up to eight named subsurface bindings")
        }
        fn visit_seq<S: SeqAccess<'de>>(self, mut seq: S) -> Result<Self::Value, S::Error> {
            let mut bindings = Vec::new();
            while let Some(Named(next)) = seq.next_element()? {
                if bindings.len() == MAX_SSS {
                    return Err(de::Error::custom("at most eight subsurface bindings"));
                }
                bindings.push(next);
            }
            Ok(Some(bindings))
        }
    }
    d.deserialize_seq(Bindings)
}

#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FogSpec {
    min: Vec3,
    max: Vec3,
    extinction: f32,
    albedo: Vec3,
}

impl FogSpec {
    pub(crate) fn prepare(self, anchor: Vec3) -> Option<Fog> {
        let min = self.min - anchor;
        let max = self.max - anchor;
        min.cmplt(max).all().then_some(Fog {
            bounds: Bounds {
                min: min.into(),
                max: max.into(),
            },
            medium: Medium {
                extinction: self.extinction,
                albedo: self.albedo.into(),
            },
        })
    }
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SubsurfaceSpec {
    pub(crate) object: String,
    strength: f32,
    extinction: f32,
    albedo: Vec3,
}

impl SubsurfaceSpec {
    pub(crate) fn prepare(&self, geometry: &Geometry, center: Vec3A) -> Option<Subsurface> {
        let interior = match geometry {
            Geometry::Box { size } => {
                let half: Vec3A = (*size * 0.5).into();
                Interior::Box(Bounds {
                    min: center - half,
                    max: center + half,
                })
            }
            Geometry::Sphere { radius, .. } => Interior::Sphere {
                center,
                radius: *radius,
            },
            _ => return None,
        };
        Some(Subsurface {
            interior,
            medium: Medium {
                extinction: self.extinction,
                albedo: self.albedo.into(),
            },
            strength: self.strength,
        })
    }
}

fn color_ok(color: Vec3) -> bool {
    color.is_finite() && color.cmpge(Vec3::ZERO).all() && color.cmple(Vec3::ONE).all()
}

impl Scene {
    pub(super) fn validate_trace_media(&self) -> Checked<()> {
        let Some(media) = &self.trace_media else {
            return Ok(());
        };
        if media.fog.is_none() && media.subsurface.is_none() {
            return Err(error(
                "trace_medium_profile",
                "trace_media",
                "expected fog or one or more subsurface owners",
            ));
        }
        if let Some(fog) = media.fog {
            if !fog.min.is_finite()
                || !fog.max.is_finite()
                || !fog.min.cmpge(Vec3::splat(-8192.)).all()
                || !fog.max.cmple(Vec3::splat(8192.)).all()
                || !fog.min.cmplt(fog.max).all()
            {
                return Err(error(
                    "trace_medium_bounds",
                    "trace_media.fog",
                    "expected finite positive bounds within scene coordinates",
                ));
            }
            if !(0.001..=16.).contains(&fog.extinction) || !color_ok(fog.albedo) {
                return Err(error(
                    "trace_medium_value",
                    "trace_media.fog",
                    "expected extinction 0.001..=16 and linear albedo in 0..=1",
                ));
            }
        }
        if let Some(sss) = &media.subsurface {
            if !(1..=MAX_SSS).contains(&sss.len()) {
                return Err(error(
                    "trace_medium_profile",
                    "trace_media.subsurface",
                    "expected 1..=8 subsurface bindings",
                ));
            }
            for (i, spec) in sss.iter().enumerate() {
                let path = format!("trace_media.subsurface[{i}]");
                if !(0.001..=1.).contains(&spec.strength)
                    || !(0.001..=64.).contains(&spec.extinction)
                    || !color_ok(spec.albedo)
                {
                    return Err(error("trace_medium_value", &path, "expected strength 0.001..=1, extinction 0.001..=64 and linear albedo in 0..=1"));
                }
                if sss[..i]
                    .iter()
                    .any(|previous| previous.object == spec.object)
                {
                    return Err(error(
                        "trace_medium_owner",
                        &path,
                        "a primitive may own only one subsurface binding",
                    ));
                }
                let admitted = self.objects.iter().any(|object| {
                    object.id == spec.object
                        && matches!(
                            object.geometry,
                            Geometry::Box { .. } | Geometry::Sphere { .. }
                        )
                        && !object.double_sided
                        && object.material.metallic == 0.
                        && object.base_color_texture.is_none()
                        && object.normal_texture.is_none()
                        && object.metallic_roughness_texture.is_none()
                });
                if !admitted {
                    return Err(error(
                        "trace_medium_owner",
                        &path,
                        "expected one named direct, untextured, nonmetallic box or sphere",
                    ));
                }
            }
        }
        Ok(())
    }
}
