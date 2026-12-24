//! Shared file output for the headless renderer and desktop captures.
use std::{
    error::Error,
    fs::{self, File},
    io::{self, BufWriter, Write},
    path::Path,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[cfg(windows)]
pub(crate) mod windows_file;

/// Compare an existing destination with one named input. Unlike equal
/// canonical paths, these filesystem identities also detect hard links.
/// This is only an ordinary path check, not an opened-directory publisher.
pub(crate) fn same_file(input: &Path, destination: &Path) -> io::Result<bool> {
    let destination = match destination.canonicalize() {
        Ok(path) => path,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e),
    };
    let input = match input.canonicalize() {
        Ok(path) => path,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e),
    };
    if input == destination {
        return Ok(true);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let a = fs::metadata(input)?;
        let b = fs::metadata(destination)?;
        Ok(a.is_file() && b.is_file() && a.dev() == b.dev() && a.ino() == b.ino())
    }
    #[cfg(windows)]
    {
        if !fs::metadata(&input)?.is_file() || !fs::metadata(&destination)?.is_file() {
            return Ok(false);
        }
        // Do not assume different files if the volume cannot give an ID.
        let a = windows_file::open_attributes(&input)?;
        let b = windows_file::open_attributes(&destination)?;
        Ok(windows_file::identity(&a)? == windows_file::identity(&b)?)
    }
    #[cfg(not(any(unix, windows)))]
    Ok(false)
}

/// Publish only a finished file, including for an in-place scene edit.
/// Same-directory rename avoids cross-volume copies. Never take ownership
/// of another writer's temporary file, even after a process ID is reused.
pub(crate) fn write_atomic(path: &Path, write: impl FnOnce(&mut File) -> Result<()>) -> Result<()> {
    write_atomic_mode(path, false, write)
}

/// Select publication policy independently of the image encoder.
pub(crate) fn write_atomic_mode(
    path: &Path,
    new_only: bool,
    write: impl FnOnce(&mut File) -> Result<()>,
) -> Result<()> {
    write_atomic_guarded(path, write, new_only, || Ok(()))
}

/// Publish a synced new file without replacing an existing destination.
/// The caller can recheck the selected source immediately before commit.
pub(crate) fn write_new_atomic(
    path: &Path,
    write: impl FnOnce(&mut File) -> Result<()>,
    before_publish: impl FnOnce() -> Result<()>,
) -> Result<()> {
    write_atomic_guarded(path, write, true, before_publish)
}

fn write_atomic_guarded(
    path: &Path,
    write: impl FnOnce(&mut File) -> Result<()>,
    new_only: bool,
    before_publish: impl FnOnce() -> Result<()>,
) -> Result<()> {
    if path.file_name().is_none() {
        return Err("output path must name a file".into());
    }
    match fs::symlink_metadata(path) {
        Ok(_) if new_only => return Err(io::Error::from(io::ErrorKind::AlreadyExists).into()),
        Ok(meta) if !meta.is_file() || meta.permissions().readonly() => {
            return Err("refusing to replace a symlink, non-file or read-only file".into());
        }
        Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e.into()),
        _ => {}
    }
    let mut options = File::options();
    options.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    for suffix in 0..64 {
        let name = format!(".rozz-{}-{suffix}.tmp", std::process::id());
        let temporary = path.with_file_name(name);
        if temporary == path {
            continue;
        }
        let mut file = match options.open(&temporary) {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        };
        let result = write(&mut file).and_then(|()| Ok(file.sync_all()?));
        drop(file); // Also allow rename on Windows.
        let result = result.and_then(|()| before_publish()).and_then(|()| {
            if new_only {
                // Atomic no-clobber publish on the same filesystem. A second
                // writer's leaf is never replaced, even after the preflight.
                fs::hard_link(&temporary, path)?;
                fs::remove_file(&temporary)?;
            } else {
                fs::rename(&temporary, path)?;
            }
            Ok(())
        });
        if result.is_err() {
            let _ = fs::remove_file(temporary);
        }
        return result;
    }
    Err("temporary output names are busy; retry later".into())
}

/// Stream a packed 0x00RRGGBB frame one RGB row at a time.
pub(crate) fn write_png(path: &Path, width: u32, height: u32, pixels: &[u32]) -> Result<()> {
    write_png_guarded(path, width, height, pixels, false, || Ok(()))
}

pub(crate) fn write_png_guarded(
    path: &Path,
    width: u32,
    height: u32,
    pixels: &[u32],
    new_only: bool,
    before_publish: impl FnOnce() -> Result<()>,
) -> Result<()> {
    if width == 0 || height == 0 || u64::from(width) * u64::from(height) != pixels.len() as u64 {
        return Err("pixel count does not match image dimensions".into());
    }
    write_atomic_guarded(
        path,
        |file| encode_png(file, width, height, pixels),
        new_only,
        before_publish,
    )
}

// Held-directory publishers encode the same PNG into their private handle.
pub(crate) fn encode_png(file: &mut File, width: u32, height: u32, pixels: &[u32]) -> Result<()> {
    if width == 0 || height == 0 || u64::from(width) * u64::from(height) != pixels.len() as u64 {
        return Err("pixel count does not match image dimensions".into());
    }
    let mut encoder = png::Encoder::new(file, width, height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    let mut writer = encoder.write_header()?;
    let mut stream = writer.stream_writer()?;
    let mut row = vec![0; width as usize * 3];
    for line in pixels.chunks_exact(width as usize) {
        for (src, dst) in line.iter().zip(row.as_chunks_mut::<3>().0) {
            dst.copy_from_slice(&src.to_be_bytes()[1..]);
        }
        stream.write_all(&row)?;
    }
    stream.finish()?;
    writer.finish()?;
    Ok(())
}

/// Stream already packed sRGB RGBA8 without another full-frame buffer.
pub(crate) fn write_rgba_png(path: &Path, width: u32, height: u32, pixels: &[u8]) -> Result<()> {
    write_rgba_png_mode(path, width, height, pixels, false)
}

pub(crate) fn write_rgba_png_mode(
    path: &Path,
    width: u32,
    height: u32,
    pixels: &[u8],
    new_only: bool,
) -> Result<()> {
    if width == 0
        || height == 0
        || u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|n| n.checked_mul(4))
            != Some(pixels.len() as u64)
    {
        return Err("RGBA pixel count does not match image dimensions".into());
    }
    write_atomic_mode(path, new_only, |file| {
        let mut encoder = png::Encoder::new(file, width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
        let mut writer = encoder.write_header()?;
        let mut stream = writer.stream_writer()?;
        stream.write_all(pixels)?;
        stream.finish()?;
        writer.finish()?;
        Ok(())
    })
}

pub(crate) fn is_jpeg_path(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("jpg") || ext.eq_ignore_ascii_case("jpeg"))
}

/// Read rows directly from the renderer's packed pixels, without another
/// full-frame allocation. Sequential 4:4:4 needs only one eight-row strip
/// of YCbCr in the encoder and retains full chroma resolution.
pub(crate) fn write_jpeg(
    path: &Path,
    width: u32,
    height: u32,
    pixels: &[u32],
    new_only: bool,
) -> Result<()> {
    let width = u16::try_from(width)?;
    let height = u16::try_from(height)?;
    if width == 0 || height == 0 || usize::from(width) * usize::from(height) != pixels.len() {
        return Err("pixel count does not match image dimensions".into());
    }
    write_atomic_mode(path, new_only, |file| {
        use jpeg_encoder::{Encoder, SamplingFactor};
        let mut writer = BufWriter::new(file);
        let mut encoder = Encoder::new(&mut writer, 92);
        encoder.set_sampling_factor(SamplingFactor::F_1_1);
        encoder.set_progressive(false);
        encoder.set_optimized_huffman_tables(false);
        encoder.encode_image(JpegRows {
            width,
            height,
            pixels,
        })?;
        writer.flush()?;
        Ok(())
    })
}

struct JpegRows<'a> {
    width: u16,
    height: u16,
    pixels: &'a [u32],
}

impl jpeg_encoder::ImageBuffer for JpegRows<'_> {
    fn get_jpeg_color_type(&self) -> jpeg_encoder::JpegColorType {
        jpeg_encoder::JpegColorType::Ycbcr
    }

    fn width(&self) -> u16 {
        self.width
    }

    fn height(&self) -> u16 {
        self.height
    }

    fn fill_buffers(&self, y: u16, buffers: &mut [Vec<u8>; 4]) {
        let width = usize::from(self.width);
        let start = usize::from(y) * width;
        for &pixel in &self.pixels[start..start + width] {
            let [_, r, g, b] = pixel.to_be_bytes();
            let (y, cb, cr) = jpeg_encoder::rgb_to_ycbcr(r, g, b);
            buffers[0].push(y);
            buffers[1].push(cb);
            buffers[2].push(cr);
        }
    }
}

// Current process resident memory, not peak usage or private heap size.
// Unsupported platforms and unavailable counters intentionally return None.
#[cfg(target_os = "linux")]
pub(crate) fn rss_bytes() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    let rss = status.lines().find_map(|s| s.strip_prefix("VmRSS:"))?;
    rss.split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()?
        .checked_mul(1024)
}

#[cfg(windows)]
pub(crate) fn rss_bytes() -> Option<u64> {
    use std::ffi::c_void;

    // PROCESS_MEMORY_COUNTERS (psapi.h): DWORD header, eight SIZE_T counters.
    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        size: u32,
        faults: u32,
        peak: usize,
        working_set: usize,
        other: [usize; 6],
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn K32GetProcessMemoryInfo(process: *mut c_void, counters: *mut Counters, size: u32)
            -> i32;
    }
    let size = size_of::<Counters>() as u32;
    let mut counters = Counters {
        size,
        ..Default::default()
    };
    // SAFETY: GetCurrentProcess returns a borrowed pseudo-handle. Counters is
    // C-layout, initialized and writable for exactly the supplied byte count.
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, size) };
    (ok != 0).then_some(counters.working_set as u64)
}

#[cfg(target_os = "macos")]
pub(crate) fn rss_bytes() -> Option<u64> {
    const MACH_TASK_BASIC_INFO: u32 = 20;
    unsafe extern "C" {
        static mach_task_self_: u32;
        fn task_info(task: u32, flavor: u32, out: *mut i32, count: *mut u32) -> i32;
    }
    // mach_task_basic_info is 12 natural_t words. Its first two u64 fields
    // are virtual and resident size in bytes, on both x86_64 and Apple silicon.
    let mut words = [0_u64; 6];
    let mut count = 12;
    // SAFETY: this process's own task port; the aligned output slice has
    // exactly count 32-bit words and lives across the entire system call.
    let status = unsafe {
        task_info(
            mach_task_self_,
            MACH_TASK_BASIC_INFO,
            words.as_mut_ptr().cast(),
            &mut count,
        )
    };
    (status == 0 && count >= 4).then_some(words[1])
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
pub(crate) fn rss_bytes() -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn new_output_does_not_replace_a_competing_final_after_stage_sync() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "rozz-output-no-clobber-{}-{stamp}",
            std::process::id()
        ));
        fs::create_dir(&dir).unwrap();
        let out = dir.join("archive.rzim");
        let fault = write_new_atomic(
            &out,
            |file| Ok(file.write_all(b"complete stage")?),
            || {
                let mut competitor = File::options().create_new(true).write(true).open(&out)?;
                Ok(competitor.write_all(b"competing final")?)
            },
        )
        .unwrap_err();
        assert_eq!(
            fault.downcast_ref::<io::Error>().unwrap().kind(),
            io::ErrorKind::AlreadyExists
        );
        assert_eq!(fs::read(&out).unwrap(), b"competing final");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn fresh_asset_image_output_cannot_replace_existing_jpeg_or_rgba_png() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "rozz-asset-picture-no-clobber-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir(&dir).unwrap();
        let jpeg = dir.join("held.jpeg");
        let png = dir.join("held.png");
        fs::write(&jpeg, b"existing jpeg sentinel").unwrap();
        fs::write(&png, b"existing png sentinel").unwrap();
        assert!(write_jpeg(&jpeg, 1, 1, &[0x112233], true).is_err());
        assert!(write_rgba_png_mode(&png, 1, 1, &[17, 34, 51, 255], true).is_err());
        assert_eq!(fs::read(&jpeg).unwrap(), b"existing jpeg sentinel");
        assert_eq!(fs::read(&png).unwrap(), b"existing png sentinel");
        assert!(write_jpeg(&dir.join("new.jpeg"), 1, 1, &[0x112233], true).is_ok());
        assert!(write_rgba_png_mode(&dir.join("new.png"), 1, 1, &[17, 34, 51, 255], true).is_ok());
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 4);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn output_survives_short_writes_and_temp_name_collisions() {
        let pid = std::process::id();
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("rozz-output-{pid}-{nonce}"));
        fs::create_dir(&dir).unwrap();
        let target = dir.join("capture.png");
        let stale = dir.join(format!(".rozz-{pid}-0.tmp"));
        fs::write(&stale, "unrelated").unwrap();
        fs::write(&target, "previous").unwrap();

        let result = write_atomic(&target, |file| {
            file.write_all(b"partial")?;
            Err("interrupted".into())
        });
        assert!(result.is_err());
        assert!(write_png(&target, 2, 1, &[0]).is_err());
        assert_eq!(fs::read(&target).unwrap(), b"previous");

        write_png(&target, 2, 1, &[0x00ff0000, 0x000080ff]).unwrap();
        let bytes = fs::read(&target).unwrap();
        let mut reader = png::Decoder::new(bytes.as_slice()).read_info().unwrap();
        let mut row = [0; 6];
        reader.next_frame(&mut row).unwrap();
        assert_eq!(row, [255, 0, 0, 0, 128, 255]);
        assert!(reader.info().srgb.is_some());
        assert_eq!(fs::read(&stale).unwrap(), b"unrelated");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 2);
        fs::remove_dir_all(dir).unwrap();
    }
}
