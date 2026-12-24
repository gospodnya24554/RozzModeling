//! Spatial climate classification feeds actual surface material partitions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Climate {
    Temperate,
    Arid,
    Alpine,
}

/// Linear RGB: shore, dry/low, moist/mid and exposed/high classes.
pub fn biome_palette(climate: Climate) -> [[f32; 3]; 4] {
    match climate {
        Climate::Temperate => [
            [0.59, 0.47, 0.25],
            [0.25, 0.30, 0.095],
            [0.057, 0.19, 0.073],
            [0.22, 0.22, 0.20],
        ],
        Climate::Arid => [
            [0.84, 0.64, 0.34],
            [0.65, 0.36, 0.13],
            [0.32, 0.28, 0.09],
            [0.43, 0.19, 0.09],
        ],
        Climate::Alpine => [
            [0.37, 0.38, 0.35],
            [0.19, 0.25, 0.13],
            [0.23, 0.25, 0.27],
            [0.78, 0.84, 0.87],
        ],
    }
}

/// The thresholds combine altitude, inclination and locally varying moisture;
/// changing climate can move zone boundaries rather than just recolor a single material.
pub fn biome_zone(
    climate: Climate,
    moisture: f32,
    elevation: f32,
    normal_y: f32,
    variation: f32,
) -> usize {
    if elevation < 0.05 {
        return 0;
    }
    let slope = 1. - normal_y.clamp(0., 1.);
    let wet = moisture + 0.35 * (variation - 0.5) - 0.3 * slope;
    match climate {
        Climate::Temperate if slope + 0.55 * elevation > 0.66 => 3,
        Climate::Temperate if wet > 0.42 && elevation > 0.10 => 2,
        Climate::Arid if slope + 0.6 * elevation > 0.52 => 3,
        Climate::Arid if wet > 0.62 && elevation < 0.43 => 2,
        Climate::Alpine if elevation > 0.42 + 0.22 * (1. - wet) && slope < 0.7 => 3,
        Climate::Alpine if elevation > 0.30 || slope > 0.37 => 2,
        _ => 1,
    }
}
