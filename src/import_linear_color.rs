//! The legacy reader maps missing and null optional metadata to the same
//! Option. The opt-in sampler must not replace an explicitly null wrap,
//! coordinate set or alpha mode with a valid glTF default. This bounded
//! overlay checks presence only; normal parsing still validates the values.
use serde::de::{Error as _, IgnoredAny};
use serde::{Deserialize, Deserializer};

fn not_null<'de, D: Deserializer<'de>>(d: D) -> Result<(), D::Error> {
    Option::<IgnoredAny>::deserialize(d)?
        .map(|_| ())
        .ok_or_else(|| D::Error::custom("a glTF sampling property may be absent, not null"))
}

#[derive(Default, Deserialize)]
struct Wrap {
    #[serde(rename = "wrapS", default, deserialize_with = "not_null")]
    _s: (),
    #[serde(rename = "wrapT", default, deserialize_with = "not_null")]
    _t: (),
    #[serde(rename = "extensions", default, deserialize_with = "not_null")]
    _extensions: (),
}

#[derive(Default, Deserialize)]
struct Uv {
    #[serde(rename = "texCoord", default, deserialize_with = "not_null")]
    _coord: (),
    #[serde(rename = "extensions", default, deserialize_with = "not_null")]
    _extensions: (),
}

#[derive(Default, Deserialize)]
struct Factors {
    #[serde(default, rename = "baseColorTexture")]
    _base: Uv,
}

#[derive(Deserialize)]
struct Material {
    #[serde(rename = "alphaMode", default, deserialize_with = "not_null")]
    _alpha: (),
    #[serde(rename = "alphaCutoff", default, deserialize_with = "not_null")]
    _cutoff: (),
    #[serde(default, rename = "pbrMetallicRoughness")]
    _factors: Factors,
}

#[derive(Deserialize)]
struct Properties {
    #[serde(default, rename = "samplers")]
    _samplers: Vec<Wrap>,
    #[serde(default, rename = "materials")]
    _materials: Vec<Material>,
}

/// These structs and their elements are zero-sized, not copies of PNG or
/// mesh data. Document::validate already bounded the declared material rows.
pub(super) fn declared_defaults(json: &[u8]) -> super::Result<()> {
    serde_json::from_slice::<Properties>(json)
        .map(|_| ())
        .map_err(|_| super::texture_error(crate::texture::LINEAR_PROFILE))
}
