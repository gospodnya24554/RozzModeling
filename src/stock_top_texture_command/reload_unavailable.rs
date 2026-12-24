//! Fail before arming a file read when standalone native reload events cannot be certified.
use super::{
    error, Result, BASE_COLOR_RELOAD_MAP_FLAG, BASE_COLOR_RELOAD_PNG_FLAG, RELOAD_PNG_FLAG,
};

fn unsupported(flag: &'static str) -> crate::SceneError {
    let (code, message) = match flag {
        BASE_COLOR_RELOAD_MAP_FLAG => (
            "base_color_reload_platform",
            "mapped base-color reload requires the native X11 editor on 64-bit Linux x86_64",
        ),
        BASE_COLOR_RELOAD_PNG_FLAG => (
            "base_color_reload_platform",
            "base-color PNG reload requires the native X11 editor on 64-bit Linux x86_64",
        ),
        _ => (
            "stock_top_texture_platform",
            "stock top PNG reload requires the native X11 editor on 64-bit Linux x86_64",
        ),
    };
    error(code, flag, message)
}
pub(crate) fn check_base_color_reload_map_path(_: &str) -> Result<()> {
    Err(unsupported(BASE_COLOR_RELOAD_MAP_FLAG))
}
pub(crate) fn check_base_color_reload_png_path(_: &str) -> Result<()> {
    Err(unsupported(BASE_COLOR_RELOAD_PNG_FLAG))
}
pub(crate) fn check_reload_png_path(_: &str) -> Result<()> {
    Err(unsupported(RELOAD_PNG_FLAG))
}

#[cfg(feature = "desktop")]
pub(crate) fn read_base_color_reload_png(_: &str) -> Result<crate::texture::Image> {
    Err(unsupported(BASE_COLOR_RELOAD_PNG_FLAG))
}
#[cfg(feature = "desktop")]
pub(crate) fn read_reload_png(_: &str) -> Result<crate::scene::StockTopTexture> {
    Err(unsupported(RELOAD_PNG_FLAG))
}
#[cfg(feature = "desktop")]
pub(super) use absent::{fixed_png, mapped_png, Grant, Map, Witness};
#[cfg(feature = "desktop")]
mod absent {
    use super::*;
    use crate::texture::Image;

    // Unconstructible: neither opening a map nor attaching a single file can
    // manufacture a read grant outside the native backend.
    pub(crate) enum Map {}
    pub(crate) enum Grant {}
    pub(in super::super) enum Witness {}
    impl Map {
        pub(in super::super) fn open(_: &str) -> Result<Self> {
            Err(unsupported(BASE_COLOR_RELOAD_MAP_FLAG))
        }
        pub(in super::super) fn grant(&self, _: &str) -> Option<Grant> {
            match *self {}
        }
    }
    #[cfg(test)]
    impl Grant {
        pub(in super::super) fn relative_name(&self) -> &str {
            match *self {}
        }
    }
    impl Witness {
        pub(in super::super) fn check(&self) -> Result<()> {
            match *self {}
        }
    }
    pub(in super::super) fn fixed_png(_: &str) -> Result<(Image, Witness)> {
        Err(unsupported(BASE_COLOR_RELOAD_PNG_FLAG))
    }
    pub(in super::super) fn mapped_png(grant: Grant) -> Result<(Image, Witness)> {
        match grant {}
    }
}
