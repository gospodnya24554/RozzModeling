//! Desktop X11 input/file grants: only this backend can certify a standalone F8 event.
use super::{linux, Result};
use crate::texture::Image;
pub(super) use linux::base_color_reload_map::{Grant, Map};
pub(super) use linux::{read_base_color_attach_png as fixed_png, ColorWitness as Witness};

pub(super) fn mapped_png(grant: Grant) -> Result<(Image, Witness)> {
    grant
        .read()
        .map(|(image, checked)| (image, Witness::Mapped(checked)))
}
pub(crate) fn check_base_color_reload_map_path(path: &str) -> Result<()> {
    linux::base_color_reload_map::check_path(path)
}
pub(crate) fn check_base_color_reload_png_path(path: &str) -> Result<()> {
    linux::check_base_color_reload_png_path(path)
}
pub(crate) fn check_reload_png_path(path: &str) -> Result<()> {
    linux::check_reload_png_path(path)
}
pub(crate) fn read_base_color_reload_png(path: &str) -> Result<Image> {
    linux::read_base_color_reload_png(path)
}
pub(crate) fn read_reload_png(path: &str) -> Result<crate::scene::StockTopTexture> {
    linux::read_reload_png(path)
}
