//! Deliberate typed refusal on platforms with no checked local-file adapter.
use crate::{error, Result};
pub(crate) fn run(_: &[String]) -> Result<String> {
    Err(error("stock_top_texture_platform", "stock-top-texture", "checked stock-top PNG attachment: requires x86_64 Linux or Windows x64 on fixed local NTFS"))
}
pub(crate) fn run_base_color(_: &[String]) -> Result<String> {
    Err(error("base_color_texture_platform", "texture-base-color", "checked base-color PNG attachment: requires x86_64 Linux or Windows x64 on fixed local NTFS"))
}
pub(crate) fn run_metallic_roughness(_: &[String]) -> Result<String> {
    Err(error("metallic_roughness_texture_platform", "texture-metallic-roughness", "checked metallic-roughness PNG attachment: requires x86_64 Linux or Windows x64 on fixed local NTFS"))
}
pub(crate) fn run_normal(_: &[String]) -> Result<String> {
    Err(error("normal_texture_platform", "texture-normal", "checked normal-map PNG replacement: requires x86_64 Linux or Windows x64 on fixed local NTFS"))
}
pub(crate) fn run_stock_animation(_: &[String]) -> Result<String> {
    Err(error(
        "stock_animation_platform",
        "import-stock-animation",
        "checked stock animation import: requires x86_64 Linux or Windows x64 on fixed local NTFS",
    ))
}
pub(crate) fn run_skeletal_snapshot(_: &[String]) -> Result<String> {
    Err(error(
        "skeletal_snapshot_platform",
        "import-skeletal-snapshot",
        "checked skeletal snapshots: requires x86_64 Linux or Windows x64 on fixed local NTFS",
    ))
}
pub(crate) fn run_terrain_placement(_: &[String]) -> Result<String> {
    Err(error(
        "terrain_placement_platform",
        "place-on-terrain",
        "checked terrain placement: requires x86_64 Linux or Windows x64 on fixed local NTFS",
    ))
}
