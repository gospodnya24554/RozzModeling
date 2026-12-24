//! Only fixed local NTFS + synchronous RZIMT1 is admitted. No Unix imports,
//! worker/prefetch handle, viewer, packer or existing-file replacement.
use super::{
    sync::{self, Args, Route, HEIGHT, WIDTH},
    wire::{Catalog, Source},
};
use crate::{error, stock_top_texture_command::IndexedPngOutput, Result};

pub(crate) fn run(args: &[String]) -> Result<String> {
    let args = Args::parse(args, false)?;
    debug_assert!(!args.prefetch && args.cancel.is_none() && args.context.is_none());
    let output = IndexedPngOutput::open(args.out)?;
    let mut atlas = Source::open_named(args.atlas, "--atlas")?;
    let mut route_file = Source::open_named(args.route, "--route")?;
    if atlas.same_file(&route_file) {
        return Err(error(
            "output_conflict",
            args.out.display(),
            "atlas, route and output must be distinct, unaliased files",
        ));
    }
    let catalog = Catalog::read(&mut atlas)?;
    let route = Route::read(&mut route_file, catalog.entries.len())?;
    sync::execute(
        atlas,
        route_file,
        catalog,
        route,
        args.out,
        |pixels, atlas, route_file| {
            output.publish_png(WIDTH, HEIGHT, pixels, || {
                atlas.check()?;
                route_file.check()
            })
        },
    )
}
