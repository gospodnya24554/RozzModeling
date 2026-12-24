//! Selection and grant lifecycle are independent of native file or window mechanics.
use super::{error, reload_io as io, Result, BASE_COLOR_RELOAD_MAP_FLAG};
use crate::texture::Image;

pub(crate) enum BaseColorReloadConfig {
    Single(String),
    Map(io::Map),
}
impl BaseColorReloadConfig {
    pub(crate) fn mapped(path: &str) -> Result<Self> {
        io::Map::open(path).map(Self::Map)
    }
    pub(crate) fn grant(&self, owner: Option<&str>) -> Result<BaseColorReloadGrant> {
        match self {
            Self::Single(path) => Ok(BaseColorReloadGrant::Single(path.clone())),
            Self::Map(map) => owner
                .and_then(|id| map.grant(id))
                .map(BaseColorReloadGrant::Mapped)
                .ok_or_else(|| {
                    error(
                        "base_color_reload_unmapped",
                        BASE_COLOR_RELOAD_MAP_FLAG,
                        "the selected object has no explicit PNG in this map",
                    )
                }),
        }
    }
}

pub(crate) enum BaseColorReloadGrant {
    Single(String),
    Mapped(io::Grant),
}
impl BaseColorReloadGrant {
    #[cfg(test)]
    pub(crate) fn fixed_name(&self) -> Option<&str> {
        match self {
            Self::Single(path) => Some(path),
            Self::Mapped(_) => None,
        }
    }
    #[cfg(test)]
    pub(crate) fn relative_name(&self) -> Option<&str> {
        match self {
            Self::Single(_) => None,
            Self::Mapped(g) => Some(g.relative_name()),
        }
    }
    pub(crate) fn read(
        self,
        single: impl FnOnce(&str) -> Result<Image>,
    ) -> Result<(Image, Option<BaseColorReloadWitness>)> {
        match self {
            Self::Single(path) => single(&path).map(|image| (image, None)),
            Self::Mapped(grant) => io::mapped_png(grant)
                .map(|(image, checked)| (image, Some(BaseColorReloadWitness(checked)))),
        }
    }
    pub(crate) fn read_for_attach(self) -> Result<(Image, BaseColorReloadWitness)> {
        let (image, checked) = match self {
            Self::Single(path) => io::fixed_png(&path),
            Self::Mapped(grant) => io::mapped_png(grant),
        }?;
        Ok((image, BaseColorReloadWitness(checked)))
    }
}
pub(crate) struct BaseColorReloadWitness(io::Witness);
impl BaseColorReloadWitness {
    pub(crate) fn check(&self) -> Result<()> {
        self.0.check()
    }
}
