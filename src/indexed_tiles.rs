//! Separate, synchronous indexed static tile CLI; not the height atlas or live terrain.
#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
#[path = "indexed_tile_wire.rs"]
mod wire;

#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
#[path = "indexed_tile_sync.rs"]
mod sync;

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
#[path = "indexed_tile_windows.rs"]
mod windows;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[path = "indexed_tile_command.rs"]
mod command;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[path = "indexed_tile_context.rs"]
mod context;

#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
#[path = "indexed_tile_extract.rs"]
mod extract;

#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
#[path = "indexed_tile_publish.rs"]
mod publish;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[path = "indexed_tile_prefetch.rs"]
mod prefetch;

#[cfg(all(feature = "desktop", target_os = "linux", target_arch = "x86_64"))]
#[path = "indexed_tile_view.rs"]
pub(crate) mod view;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) use command::run;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub(crate) use windows::run;

#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
pub(crate) use wire::pack::run as pack;

#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
pub(crate) use extract::run as extract;

#[cfg(not(all(
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
)))]
pub(crate) fn extract(_: &[String]) -> crate::Result<String> {
    Err(crate::error(
        "unsupported_indexed_platform",
        "extract-indexed",
        "the finite indexed CPU profile requires Linux x86_64 or Windows x64 on fixed local NTFS",
    ))
}

#[cfg(not(all(
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
)))]
pub(crate) fn run(_: &[String]) -> crate::Result<String> {
    Err(crate::error(
        "unsupported_indexed_platform",
        "render-indexed",
        "the finite indexed CPU profile requires Linux x86_64 or Windows x64 on fixed local NTFS",
    ))
}

#[cfg(not(all(
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
)))]
pub(crate) fn pack(_: &[String]) -> crate::Result<String> {
    Err(crate::error(
        "unsupported_indexed_platform",
        "pack-indexed",
        "the finite indexed CPU profile requires Linux x86_64 or Windows x64 on fixed local NTFS",
    ))
}

pub(crate) const CAPTURE_ROUTE_FLAG: &str = "--indexed-capture-route";
pub(crate) const CONTEXT_WINDOW_FLAG: &str = "--indexed-context";

pub(crate) fn window(args: &[String]) -> crate::Result<String> {
    use std::path::Path;
    let (mut atlas, mut route, mut orbit, mut capture, mut playback, mut context) =
        (None, None, false, None, false, None);
    let mut it = args.iter().map(String::as_str);
    while let Some(flag) = it.next() {
        if flag == "--indexed-orbit" {
            if std::mem::replace(&mut orbit, true) {
                return Err(crate::error("usage", flag, "duplicate option"));
            }
            continue;
        }
        if flag == "--indexed-playback" {
            if std::mem::replace(&mut playback, true) {
                return Err(crate::error("usage", flag, "duplicate option"));
            }
            continue;
        }
        if flag == CAPTURE_ROUTE_FLAG {
            if capture.is_some() {
                return Err(crate::error("usage", flag, "duplicate option"));
            }
            capture = Some(
                it.next()
                    .filter(|value| !value.is_empty() && !value.starts_with("--"))
                    .ok_or_else(|| {
                        crate::error("usage", flag, "expected a new .route.json path")
                    })?,
            );
            continue;
        }
        let (slot, suffix) = match flag {
            "--indexed-atlas" => (&mut atlas, "rzim"),
            "--indexed-route" => (&mut route, "json"),
            CONTEXT_WINDOW_FLAG => (&mut context, "json"),
            _ => return Err(crate::error(
                "usage",
                flag,
                "indexed window accepts only --indexed-atlas, --indexed-route, --indexed-orbit, --indexed-capture-route and --indexed-playback",
            )),
        };
        if slot.is_some() {
            return Err(crate::error("usage", flag, "duplicate option"));
        }
        let value = it
            .next()
            .filter(|v| !v.is_empty() && !v.starts_with("--"))
            .ok_or_else(|| crate::error("usage", flag, "expected a named path"))?;
        let path = Path::new(value);
        if !path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case(suffix))
        {
            return Err(crate::error(
                "indexed_path",
                flag,
                format!("expected a .{suffix} path"),
            ));
        }
        *slot = Some(path);
    }
    let atlas =
        atlas.ok_or_else(|| crate::error("usage", "--indexed-atlas", "provide a .rzim file"))?;
    let route = route
        .ok_or_else(|| crate::error("usage", "--indexed-route", "provide a route .json file"))?;
    if capture.is_some() && !orbit {
        return Err(crate::error(
            "usage",
            CAPTURE_ROUTE_FLAG,
            "route capture requires --indexed-orbit",
        ));
    }
    if capture.is_some() && context.is_some() {
        return Err(crate::error(
            "usage",
            CAPTURE_ROUTE_FLAG,
            "a v1 route cannot capture the static context",
        ));
    }
    #[cfg(all(feature = "desktop", target_os = "linux", target_arch = "x86_64"))]
    {
        crate::desktop::run_indexed_view(atlas, route, orbit, capture, playback, context)
    }
    #[cfg(not(all(feature = "desktop", target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (atlas, route, orbit, capture, playback, context);
        Err(crate::error(
            "unsupported_indexed_platform",
            "window",
            "the indexed route viewer requires the Linux x86_64 X11 desktop",
        ))
    }
}
