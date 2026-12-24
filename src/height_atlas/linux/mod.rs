//! Existing Linux-only consumers of the pinned positioned reader.
use super::{
    grid, read_grid, AtlasPin, HeightWindow, Source, Stamp, BLOCK_BYTES, HEADER_BYTES,
    SAMPLES_PER_BLOCK,
};

#[cfg(all(feature = "desktop", test))]
pub(super) mod read_probe;
pub(crate) mod view;
