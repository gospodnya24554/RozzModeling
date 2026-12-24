//! Private, finite CPU terrain reader. It does not map assets or open paths
//! from a scene descriptor; only the CLI can explicitly supply the file.
use crate::{
    error,
    scene::{Generated, Scene},
    Result,
};
use std::path::Path;

#[derive(serde::Serialize)]
pub(crate) struct Stats {
    pub(crate) file_bytes: u64,
    pub(crate) logical_bytes: usize,
    pub(crate) read_requests: usize,
    pub(crate) retained_sample_bytes: usize,
    pub(crate) staging_bytes: usize,
}

#[cfg(not(all(
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
)))]
pub(crate) fn render_world(_: &Scene, _: &Path, _: &Path) -> Result<(Generated, Stats)> {
    Err(error(
        "unsupported_atlas_platform",
        "--height-atlas",
        "height-atlas CPU rendering requires Linux x86_64 or Windows x64 on fixed local NTFS",
    ))
}

#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
mod reader;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) use linux::view::person_place;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use reader::linux;
#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
pub(crate) use reader::HeightWindow;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) use reader::{render_world, render_world_pinned};
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub(crate) use reader::{render_world_pinned, AtlasPin};

#[cfg(all(feature = "desktop", target_os = "linux", target_arch = "x86_64"))]
pub(crate) use linux::view;

/// This explicitly selected *window* form has no path to the ordinary editor,
/// edits, output files, procedural terrain or the indexed route player.
pub(crate) fn window(args: &[String]) -> Result<String> {
    let (mut scene, mut atlas) = (None, None);
    let mut args = args.iter().map(String::as_str);
    while let Some(flag) = args.next() {
        let (slot, suffix) = match flag {
            "--scene" => (&mut scene, "json"),
            "--height-atlas" => (&mut atlas, "rzhf"),
            _ => {
                return Err(error(
                    "usage",
                    flag,
                    "height-atlas window accepts only --scene and --height-atlas",
                ))
            }
        };
        if slot.is_some() {
            return Err(error("usage", flag, "duplicate option"));
        }
        let path = Path::new(
            args.next()
                .filter(|v| !v.is_empty() && !v.starts_with("--"))
                .ok_or_else(|| error("usage", flag, "expected an explicit file path"))?,
        );
        if !path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case(suffix))
        {
            return Err(error("usage", flag, format!("expected a .{suffix} path")));
        }
        *slot = Some(path);
    }
    let scene = scene.ok_or_else(|| {
        error(
            "usage",
            "--scene",
            "provide one saved finite terrain .json file",
        )
    })?;
    let atlas =
        atlas.ok_or_else(|| error("usage", "--height-atlas", "provide one finite .rzhf file"))?;
    #[cfg(all(feature = "desktop", target_os = "linux", target_arch = "x86_64"))]
    {
        crate::desktop::run_height_atlas_view(scene, atlas)
    }
    #[cfg(not(all(feature = "desktop", target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (scene, atlas);
        Err(error(
            "unsupported_atlas_platform",
            "window",
            "the finite height-atlas viewer requires Linux x86_64 X11 desktop",
        ))
    }
}

// Windows FileExt exposes a single positioned operation, not read_exact_at.
// The handle's cursor is intentionally never used by any other operation.
#[cfg(any(test, all(target_os = "windows", target_arch = "x86_64")))]
fn read_exact_positioned(
    mut at: u64,
    mut bytes: &mut [u8],
    mut read_at: impl FnMut(u64, &mut [u8]) -> std::io::Result<usize>,
) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind};
    at.checked_add(bytes.len() as u64)
        .ok_or_else(|| Error::from(ErrorKind::InvalidInput))?;
    while !bytes.is_empty() {
        match read_at(at, bytes) {
            Ok(0) => return Err(ErrorKind::UnexpectedEof.into()),
            Ok(n) => {
                let (_, remaining) = bytes
                    .split_at_mut_checked(n)
                    .ok_or_else(|| Error::from(ErrorKind::InvalidData))?;
                bytes = remaining;
                at = at
                    .checked_add(n as u64)
                    .ok_or_else(|| Error::from(ErrorKind::InvalidInput))?;
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => (),
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(test)]
mod positioned_read_tests {
    use super::*;
    use std::io;

    #[test]
    fn exact_positioned_read_handles_interrupted_and_short_reads() {
        let mut bytes = [0; 5];
        let mut calls = Vec::new();
        read_exact_positioned(40, &mut bytes, |at, rest| {
            calls.push((at, rest.len()));
            match calls.len() {
                1 => Err(io::ErrorKind::Interrupted.into()),
                2 => {
                    rest[..2].copy_from_slice(b"ab");
                    Ok(2)
                }
                3 => {
                    rest.copy_from_slice(b"cde");
                    Ok(3)
                }
                _ => panic!("read after filling the buffer"),
            }
        })
        .unwrap();
        assert_eq!(&bytes, b"abcde");
        assert_eq!(calls, [(40, 5), (40, 5), (42, 3)]);
    }

    #[test]
    fn exact_positioned_read_refuses_zero_progress_and_overflow() {
        let mut bytes = [0; 2];
        assert_eq!(
            read_exact_positioned(40, &mut bytes, |_, _| Ok(0))
                .unwrap_err()
                .kind(),
            io::ErrorKind::UnexpectedEof,
        );
        assert_eq!(
            read_exact_positioned(u64::MAX - 1, &mut bytes, |_, _| panic!("out of range I/O"))
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput,
        );
    }
}
