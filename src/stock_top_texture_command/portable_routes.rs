//! Shared entry points over the enclosing checked host adapter.
use crate::Result;
pub(crate) fn run(args: &[String]) -> Result<String> {
    super::stock_texture::run(args)
}
pub(crate) fn run_base_color(args: &[String]) -> Result<String> {
    super::base_color::run(args)
}
pub(crate) fn run_metallic_roughness(args: &[String]) -> Result<String> {
    super::base_color::run_metallic_roughness(args)
}
pub(crate) fn run_normal(args: &[String]) -> Result<String> {
    super::base_color::run_normal(args)
}
pub(crate) fn run_stock_animation(args: &[String]) -> Result<String> {
    super::stock_animation::run(args)
}
pub(crate) fn run_skeletal_snapshot(args: &[String]) -> Result<String> {
    super::skeletal_snapshot::run(args)
}
pub(crate) fn run_terrain_placement(args: &[String]) -> Result<String> {
    super::terrain_placement::run(args)
}
