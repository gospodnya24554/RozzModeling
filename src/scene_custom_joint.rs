//! Authored profile for the first real, weighted custom leaf.
use super::{error, Checked};
use serde::{Deserialize, Serialize};

const STOCK_NOSE_TRIANGLE: usize = 346;
const STOCK_NOSE_PATCH_TRIANGLES: [usize; 3] = [STOCK_NOSE_TRIANGLE, 347, 9051];
const STOCK_NOSE_PATCH_RADIUS_M: f64 = 0.018;
pub(crate) const STOCK_NOSE_SHAPE: [f32; 4] = [1.76, 0.12, 0.16, 38.0];

#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CustomJointProfile {
    StockNoseV1,
    StockNosePatchV1,
    StockWeightedLeafV1,
    UniversalLeafV1,
}

#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum LegacyParent {
    Head,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(untagged)]
enum CustomJointParent {
    Named(String),
    Legacy(LegacyParent),
}

#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CustomJointAxis {
    X,
    Y,
    Z,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(try_from = "CustomJointWire")]
pub struct CustomJoint {
    pub(crate) id: String,
    pub(crate) profile: CustomJointProfile,
    parent: CustomJointParent,
    pub(crate) triangle_index: usize,
    pub(crate) barycentric: [f64; 3],
    pub(crate) radius_m: f64,
    pub(crate) axis: CustomJointAxis,
    pub(crate) angle_deg: f32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CustomJointWire {
    id: String,
    profile: CustomJointProfile,
    parent: CustomJointParent,
    triangle_index: usize,
    barycentric: [f64; 3],
    radius_m: f64,
    axis: CustomJointAxis,
    angle_deg: f32,
}

impl TryFrom<CustomJointWire> for CustomJoint {
    type Error = serde::de::value::Error;

    fn try_from(raw: CustomJointWire) -> Result<Self, Self::Error> {
        use serde::de::Error;
        let parent = match (raw.profile, raw.parent) {
            (
                CustomJointProfile::StockWeightedLeafV1 | CustomJointProfile::UniversalLeafV1,
                p @ CustomJointParent::Named(_),
            ) => p,
            (CustomJointProfile::StockWeightedLeafV1 | CustomJointProfile::UniversalLeafV1, _) => {
                return Err(Self::Error::custom(
                    "expected an exact canonical parent name string",
                ));
            }
            // Preserve the old head enum's string and unit-variant object
            // decoding, and canonicalize both to the original JSON string.
            (_, CustomJointParent::Legacy(LegacyParent::Head)) => {
                CustomJointParent::Legacy(LegacyParent::Head)
            }
            (_, CustomJointParent::Named(name)) if name == "head" => {
                CustomJointParent::Legacy(LegacyParent::Head)
            }
            (_, CustomJointParent::Named(name)) => {
                return Err(Self::Error::unknown_variant(&name, &["head"]));
            }
        };
        Ok(Self {
            id: raw.id,
            profile: raw.profile,
            parent,
            triangle_index: raw.triangle_index,
            barycentric: raw.barycentric,
            radius_m: raw.radius_m,
            axis: raw.axis,
            angle_deg: raw.angle_deg,
        })
    }
}

impl CustomJoint {
    pub(crate) const fn is_stock_weighted_leaf(&self) -> bool {
        matches!(self.profile, CustomJointProfile::StockWeightedLeafV1)
    }

    pub(crate) const fn is_universal_leaf(&self) -> bool {
        matches!(self.profile, CustomJointProfile::UniversalLeafV1)
    }

    pub(crate) const fn uses_named_parent(&self) -> bool {
        matches!(
            self.profile,
            CustomJointProfile::StockWeightedLeafV1 | CustomJointProfile::UniversalLeafV1
        )
    }

    pub(crate) fn parent_name(&self) -> &str {
        match &self.parent {
            CustomJointParent::Named(name) => name,
            CustomJointParent::Legacy(LegacyParent::Head) => "head",
        }
    }

    pub(crate) fn validate(&self, path: &str) -> Checked<()> {
        let fail =
            |field: &str, why: &str| error("invalid_custom_joint", &format!("{path}.{field}"), why);
        if !(1..=48).contains(&self.id.len())
            || !self
                .id
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.' | b'-'))
        {
            return Err(fail("id", "use 1..=48 ASCII letters, digits, _, . or -"));
        }
        if self.uses_named_parent() {
            let name = self.parent_name();
            if !(1..=64).contains(&name.len())
                || !name
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.' | b'-'))
            {
                return Err(fail(
                    "parent",
                    "use an exact canonical name in 1..=64 ASCII bytes",
                ));
            }
        }
        let triangle_error = match self.profile {
            CustomJointProfile::StockNoseV1 if self.triangle_index != STOCK_NOSE_TRIANGLE => {
                Some("stock_nose_v1 uses nose_demo triangle 346")
            }
            CustomJointProfile::StockNosePatchV1
                if !STOCK_NOSE_PATCH_TRIANGLES.contains(&self.triangle_index) =>
            {
                Some("stock_nose_patch_v1 requires canonical triangle 346, 347 or 9051")
            }
            CustomJointProfile::StockWeightedLeafV1 | CustomJointProfile::UniversalLeafV1
                if self.triangle_index >= crate::character::budget().1 =>
            {
                Some("expected a triangle index from the unchanged canonical human mesh")
            }
            _ => None,
        };
        if let Some(why) = triangle_error {
            return Err(fail("triangle_index", why));
        }
        if !self.barycentric.iter().all(|v| (0. ..=1.).contains(v))
            || (self.barycentric.iter().sum::<f64>() - 1.).abs() > 1e-8
        {
            return Err(fail(
                "barycentric",
                "use three finite barycentric values summing to one",
            ));
        }
        let radius_error = match self.profile {
            CustomJointProfile::StockNoseV1 | CustomJointProfile::StockWeightedLeafV1
                if !(0.012..=0.028).contains(&self.radius_m) =>
            {
                Some("expected a finite radius of 0.012..=0.028 m")
            }
            CustomJointProfile::StockNosePatchV1 if self.radius_m != STOCK_NOSE_PATCH_RADIUS_M => {
                Some("stock_nose_patch_v1 requires radius_m exactly 0.018")
            }
            CustomJointProfile::UniversalLeafV1 if !(0.008..=0.080).contains(&self.radius_m) => {
                Some("universal_leaf_v1 expects a finite radius in 0.008..=0.080 m")
            }
            _ => None,
        };
        if let Some(why) = radius_error {
            return Err(fail("radius_m", why));
        }
        let max_angle = if self.is_universal_leaf() { 45. } else { 10. };
        if !(-max_angle..=max_angle).contains(&self.angle_deg) {
            return Err(fail(
                "angle_deg",
                if self.is_universal_leaf() {
                    "expected finite degrees in -45..=45"
                } else {
                    "expected finite degrees in -10..=10"
                },
            ));
        }
        Ok(())
    }

    pub(crate) const fn rig_mismatch_message(&self) -> &'static str {
        match self.profile {
            CustomJointProfile::StockNoseV1 => "canonical rig does not match stock_nose_v1",
            CustomJointProfile::StockNosePatchV1 => {
                "canonical rig does not match stock_nose_patch_v1"
            }
            CustomJointProfile::StockWeightedLeafV1 => {
                "canonical rig does not match stock_weighted_leaf_v1"
            }
            CustomJointProfile::UniversalLeafV1 => "canonical rig does not match universal_leaf_v1",
        }
    }
}
