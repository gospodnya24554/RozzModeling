//! Single source of truth for AI-friendly declarative presets in RozzModeling.
//! Zero heavy dependencies so CLI, MCP, and scripts share identical catalogs.

pub const MATERIAL_LIST: &[&str] = &[
    "gold", "silver", "chrome", "copper", "bronze", "brass", "iron", "titanium", "stone",
    "concrete", "brick", "wood", "oak", "sand", "grass", "leaf", "snow", "ceramic", "clay",
    "rubber", "plastic", "fabric", "leather", "velvet",
];

pub const MOOD_LIST: &[&str] = &[
    "daylight",
    "golden_hour",
    "sunset",
    "overcast",
    "studio",
    "dramatic",
    "moonlit",
];

pub const EYE_COLOR_LIST: &[&str] = &[
    "dark_brown",
    "brown",
    "hazel",
    "amber",
    "green",
    "blue",
    "gray",
    "violet",
];

pub const HAIR_COLOR_LIST: &[&str] = &[
    "black",
    "dark_brown",
    "brown",
    "chestnut",
    "auburn",
    "red",
    "blonde",
    "gray",
    "silver",
    "white",
];

pub const HAIR_STYLE_LIST: &[&str] = &["classic", "swept", "short", "long", "parted", "bob"];

pub const SKIN_COLOR_LIST: &[&str] = &[
    "porcelain",
    "ivory",
    "fair",
    "warm",
    "olive",
    "tan",
    "bronze",
    "deep",
];

pub const BUILD_LIST: &[&str] = &["slim", "average", "athletic", "muscular", "heavy"];
pub const BODY_TYPE_LIST: &[&str] = &["rangy", "compact", "powerful", "lanky", "stocky"];
pub const FACE_SHAPE_LIST: &[&str] = &["oval", "angular", "round", "heart", "square"];
pub const EXPRESSION_LIST: &[&str] = &["neutral", "joy", "concern", "surprise", "focus"];

pub const BODY_TYPE_NAMES: &str = "rangy, compact, powerful, lanky, or stocky";
pub const FACE_SHAPE_NAMES: &str = "oval, angular, round, heart, or square";
pub const EXPRESSION_NAMES: &str = "neutral, joy, concern, surprise, or focus";

pub const MATERIAL_NAMES: &str = "gold, silver, chrome, copper, bronze, brass, iron, titanium, stone, concrete, brick, wood, oak, sand, grass, leaf, snow, ceramic, clay, rubber, plastic, fabric, leather, or velvet";
pub const MOOD_NAMES: &str =
    "daylight, golden_hour, sunset, overcast, studio, dramatic, or moonlit";
pub const HAIR_STYLE_NAMES: &str = "classic, swept, short, long, parted, or bob";

/// Returns `(base_color_linear_rgb, roughness, metallic)`.
pub fn named_material(name: &str) -> Option<([f32; 3], f32, f32)> {
    Some(match name.to_ascii_lowercase().as_str() {
        "gold" => ([0.95, 0.72, 0.28], 0.20, 1.0),
        "silver" => ([0.92, 0.91, 0.89], 0.16, 1.0),
        "chrome" => ([0.88, 0.90, 0.92], 0.06, 1.0),
        "copper" => ([0.86, 0.45, 0.30], 0.24, 1.0),
        "bronze" => ([0.58, 0.40, 0.22], 0.32, 1.0),
        "brass" => ([0.82, 0.66, 0.30], 0.24, 1.0),
        "iron" => ([0.36, 0.37, 0.39], 0.42, 1.0),
        "titanium" => ([0.56, 0.54, 0.52], 0.30, 1.0),
        "stone" => ([0.44, 0.43, 0.41], 0.84, 0.0),
        "concrete" => ([0.56, 0.55, 0.53], 0.88, 0.0),
        "brick" => ([0.48, 0.20, 0.14], 0.86, 0.0),
        "wood" => ([0.34, 0.21, 0.11], 0.68, 0.0),
        "oak" => ([0.48, 0.33, 0.18], 0.64, 0.0),
        "sand" => ([0.78, 0.70, 0.50], 0.90, 0.0),
        "grass" => ([0.18, 0.38, 0.12], 0.86, 0.0),
        "leaf" => ([0.20, 0.44, 0.14], 0.72, 0.0),
        "snow" => ([0.88, 0.90, 0.94], 0.78, 0.0),
        "ceramic" => ([0.84, 0.82, 0.78], 0.18, 0.0),
        "clay" => ([0.58, 0.34, 0.22], 0.85, 0.0),
        "rubber" => ([0.08, 0.08, 0.09], 0.82, 0.0),
        "plastic" => ([0.58, 0.18, 0.16], 0.32, 0.0),
        "fabric" => ([0.32, 0.36, 0.44], 0.92, 0.0),
        "leather" => ([0.22, 0.12, 0.07], 0.56, 0.0),
        "velvet" => ([0.28, 0.08, 0.12], 0.94, 0.0),
        _ => return None,
    })
}

/// Returns `(sun_direction, color_linear_rgb, intensity)`.
pub fn named_light_mood(name: &str) -> Option<([f32; 3], [f32; 3], f32)> {
    Some(match name.to_ascii_lowercase().as_str() {
        "daylight" => ([-0.48, 0.76, 0.44], [1.0, 0.96, 0.90], 3.1),
        "golden_hour" => ([-0.78, 0.28, 0.56], [1.0, 0.72, 0.42], 3.4),
        "sunset" => ([-0.84, 0.16, 0.52], [1.0, 0.54, 0.32], 2.8),
        "overcast" => ([0.15, 0.96, 0.22], [0.84, 0.89, 0.96], 1.8),
        "studio" => ([-0.52, 0.68, 0.52], [1.0, 0.97, 0.93], 2.9),
        "dramatic" => ([-0.86, 0.36, 0.34], [1.0, 0.88, 0.72], 3.8),
        "moonlit" => ([0.45, 0.72, -0.52], [0.46, 0.60, 0.88], 1.15),
        _ => return None,
    })
}

pub fn named_eye_color(name: &str) -> Option<[f32; 3]> {
    Some(match name.to_ascii_lowercase().as_str() {
        "dark_brown" => [0.055, 0.032, 0.020],
        "brown" => [0.11, 0.062, 0.030],
        "hazel" => [0.16, 0.145, 0.065],
        "amber" => [0.32, 0.175, 0.045],
        "green" => [0.095, 0.235, 0.145],
        "blue" => [0.12, 0.28, 0.46],
        "gray" | "grey" => [0.22, 0.24, 0.27],
        "violet" => [0.20, 0.12, 0.34],
        _ => return None,
    })
}

pub fn named_hair_color(name: &str) -> Option<[f32; 3]> {
    Some(match name.to_ascii_lowercase().as_str() {
        "black" => [0.014, 0.012, 0.012],
        "dark_brown" => [0.042, 0.022, 0.012],
        "brown" => [0.105, 0.052, 0.026],
        "chestnut" => [0.145, 0.062, 0.026],
        "auburn" => [0.22, 0.065, 0.022],
        "red" => [0.30, 0.085, 0.024],
        "blonde" => [0.56, 0.41, 0.20],
        "gray" | "grey" => [0.36, 0.36, 0.37],
        "silver" => [0.60, 0.62, 0.65],
        "white" => [0.80, 0.80, 0.78],
        _ => return None,
    })
}

pub fn named_skin_color(name: &str) -> Option<[f32; 3]> {
    Some(match name.to_ascii_lowercase().as_str() {
        "porcelain" => [0.78, 0.62, 0.54],
        "ivory" => [0.72, 0.53, 0.43],
        "fair" => [0.66, 0.47, 0.36],
        "warm" => [0.56, 0.36, 0.25],
        "olive" => [0.46, 0.33, 0.22],
        "tan" => [0.42, 0.26, 0.17],
        "bronze" => [0.30, 0.17, 0.11],
        "deep" => [0.16, 0.09, 0.06],
        _ => return None,
    })
}

pub fn named_build(name: &str) -> Option<f32> {
    Some(match name.to_ascii_lowercase().as_str() {
        "slim" => -0.45,
        "average" => 0.0,
        "athletic" => 0.35,
        "muscular" => 0.72,
        "heavy" => 0.90,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_catalog_entry_resolves_to_finite_bounded_values() {
        for &m in MATERIAL_LIST {
            let (rgb, rough, metal) = named_material(m).expect(m);
            assert!(rgb.iter().all(|c| (0.0..=1.0).contains(c)), "{m}");
            assert!((0.0..=1.0).contains(&rough), "{m}");
            assert!((0.0..=1.0).contains(&metal), "{m}");
        }
        for &mood in MOOD_LIST {
            let (dir, rgb, intensity) = named_light_mood(mood).expect(mood);
            assert!(dir.iter().all(|c| c.is_finite()), "{mood}");
            assert!(rgb.iter().all(|c| (0.0..=1.0).contains(c)), "{mood}");
            assert!(intensity > 0.0 && intensity.is_finite(), "{mood}");
        }
        for &c in EYE_COLOR_LIST {
            assert!(named_eye_color(c).is_some(), "{c}");
        }
        for &c in HAIR_COLOR_LIST {
            assert!(named_hair_color(c).is_some(), "{c}");
        }
        for &c in SKIN_COLOR_LIST {
            assert!(named_skin_color(c).is_some(), "{c}");
        }
        for &b in BUILD_LIST {
            assert!(named_build(b).is_some(), "{b}");
        }
        assert_eq!(HAIR_STYLE_LIST.len(), 6);
    }
}
