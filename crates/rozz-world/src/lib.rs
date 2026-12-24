//! CPU-only finite authoring kernels. No scene parser, renderer, file I/O or platform hooks.
mod climate;
mod hydraulic;
// Compatibility for callers of the R147 public API.
pub use climate::{biome_palette, biome_zone, Climate};
pub use hydraulic::hydraulic;
pub use rozz_modeling::triangle_chart;
#[cfg(test)]
mod tests;

mod drainage;
pub use drainage::{drainage, Drainage};
