//! Shared bounds, layout, and selected-record loading for the pinned RZHF1 reader.
use super::{error, Generated, Path, Result, Scene, Stats};
use crate::scene::{Geometry, Light, Placement, SceneError, Terrain};
use std::{io, mem::size_of};

#[cfg(target_os = "windows")]
use crate::stock_top_texture_command::AtlasSource;
#[cfg(target_os = "linux")]
use std::{
    fs::{self, File, Metadata, OpenOptions},
    os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt},
};

const HEADER_BYTES: usize = 64;
const SAMPLES_PER_BLOCK: usize = 64;
const BLOCK_BYTES: usize = 4 + 4 * SAMPLES_PER_BLOCK;
const MAX_FILE_BYTES: u64 = 256 * 1024 * 1024;
// x86_64 Linux fcntl ABI. NOFOLLOW is for the leaf; after open we also
// compare the path and descriptor identities. NONBLOCK prevents a racing
// FIFO from hanging before the post-open regular-file check.
#[cfg(target_os = "linux")]
const O_NOFOLLOW: i32 = 0o400000;
#[cfg(target_os = "linux")]
const O_NONBLOCK: i32 = 0o4000;

fn fail(code: &'static str, why: impl std::fmt::Display) -> SceneError {
    error(code, "--height-atlas", why)
}

fn layout(why: &'static str) -> SceneError {
    fail("atlas_format", why)
}

const fn crc_table() -> [u32; 256] {
    let mut table = [0; 256];
    let mut i = 0;
    while i < table.len() {
        let mut v = i as u32;
        let mut bit = 0;
        while bit < 8 {
            v = (v >> 1) ^ if v & 1 != 0 { 0xedb88320 } else { 0 };
            bit += 1;
        }
        table[i] = v;
        i += 1;
    }
    table
}

const CRC: [u32; 256] = crc_table();

fn crc32(data: &[u8]) -> u32 {
    !data.iter().fold(u32::MAX, |acc, &b| {
        (acc >> 8) ^ CRC[((acc as u8) ^ b) as usize]
    })
}

fn word(bytes: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(
        bytes[i..i + 4]
            .try_into()
            .expect("bounded fixed-width field"),
    )
}

#[cfg(target_os = "linux")]
#[derive(Clone, Copy, PartialEq, Eq)]
struct Stamp {
    dev: u64,
    ino: u64,
    size: u64,
    mode: u32,
    m: [i64; 2],
    c: [i64; 2],
}

#[cfg(target_os = "linux")]
impl Stamp {
    fn regular(m: Metadata) -> Option<Self> {
        m.is_file().then(|| Self {
            dev: m.dev(),
            ino: m.ino(),
            size: m.len(),
            mode: m.mode(),
            m: [m.mtime(), m.mtime_nsec()],
            c: [m.ctime(), m.ctime_nsec()],
        })
    }
}

struct Source<'a> {
    #[cfg(target_os = "linux")]
    file: File,
    #[cfg(target_os = "linux")]
    path: &'a Path,
    #[cfg(target_os = "linux")]
    stamp: Stamp,
    #[cfg(target_os = "windows")]
    file: AtlasSource<'a>,
    logical: usize,
    reads: usize,
}

impl<'a> Source<'a> {
    #[cfg(target_os = "linux")]
    fn open_read_only(path: &'a Path) -> Result<Self> {
        let initial = fs::symlink_metadata(path)
            .map_err(|e| fail("atlas_source", e))
            .and_then(|m| {
                Stamp::regular(m).ok_or_else(|| {
                    fail(
                        "atlas_source",
                        "expected an explicit regular file, not a link or special file",
                    )
                })
            })?;
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(O_NOFOLLOW | O_NONBLOCK)
            .open(path)
            .map_err(|e| fail("atlas_source", e))?;
        let source = Self {
            file,
            path,
            stamp: initial,
            logical: 0,
            reads: 0,
        };
        source.check()?;
        Ok(source)
    }

    #[cfg(target_os = "linux")]
    fn open(path: &'a Path, output: &Path) -> Result<Self> {
        let source = Self::open_read_only(path)?;
        if let Ok(target) = fs::metadata(output) {
            if target.dev() == source.stamp.dev && target.ino() == source.stamp.ino {
                return Err(error(
                    "output_conflict",
                    output.display(),
                    "output would replace the height atlas or one of its aliases",
                ));
            }
        }
        Ok(source)
    }

    #[cfg(target_os = "linux")]
    fn check(&self) -> Result<()> {
        let handle = self.file.metadata().ok().and_then(Stamp::regular);
        let pathname = fs::symlink_metadata(self.path)
            .ok()
            .and_then(Stamp::regular);
        if handle != Some(self.stamp) || pathname != Some(self.stamp) {
            return Err(fail(
                "atlas_changed",
                "height atlas was replaced or modified during the read",
            ));
        }
        Ok(())
    }

    #[cfg(target_os = "windows")]
    fn open(path: &'a Path) -> Result<Self> {
        Ok(Self {
            file: AtlasSource::open(path)?,
            logical: 0,
            reads: 0,
        })
    }

    #[cfg(target_os = "windows")]
    fn check(&self) -> Result<()> {
        self.file.check()
    }

    fn len(&self) -> u64 {
        #[cfg(target_os = "linux")]
        return self.stamp.size;
        #[cfg(target_os = "windows")]
        return self.file.len();
    }

    fn read(&mut self, at: u64, bytes: &mut [u8]) -> Result<()> {
        if at
            .checked_add(bytes.len() as u64)
            .is_none_or(|end| end > self.len())
        {
            return Err(layout(
                "height atlas read would exceed its declared file length",
            ));
        }
        #[cfg(target_os = "linux")]
        let read = self.file.read_exact_at(bytes, at);
        #[cfg(target_os = "windows")]
        let read =
            super::read_exact_positioned(at, bytes, |offset, rest| self.file.read_at(rest, offset));
        read.map_err(|e| {
            self.check().err().unwrap_or_else(|| {
                let code = if e.kind() == io::ErrorKind::UnexpectedEof {
                    "atlas_format"
                } else {
                    "atlas_source"
                };
                fail(code, e)
            })
        })?;
        #[cfg(all(target_os = "linux", feature = "desktop", test))]
        linux::read_probe::observe(self.path, at, bytes.len());
        self.logical += bytes.len();
        self.reads += 1;
        Ok(())
    }
}

struct Grid {
    blocks: usize,
    columns: usize,
    relative: [usize; 2],
    window: [usize; 2],
}

fn grid(h: &[u8; HEADER_BYTES], size: u64, terrain: &Terrain) -> Result<Grid> {
    if &h[..8] != b"RZHF1\0\0\0"
        || word(h, 8) != HEADER_BYTES as u32
        || word(h, 12) != 0
        || h[40..60].iter().any(|&b| b != 0)
        || crc32(&h[..60]) != word(h, 60)
    {
        return Err(layout("invalid RZHF1 header or header checksum"));
    }
    let min = [word(h, 16) as i32, word(h, 20) as i32];
    let ext = [word(h, 24), word(h, 28)];
    let n = word(h, 32);
    if !matches!(n, 8 | 16 | 32 | 64)
        || n != terrain.resolution
        || word(h, 36) != terrain.chunk_size.to_bits()
    {
        return Err(layout(
            "atlas cells per tile and chunk scale must match the scene terrain",
        ));
    }
    if ext.iter().any(|e| !(1..=256).contains(e)) || min.iter().any(|x| !(-8192..=8192).contains(x))
    {
        return Err(layout("atlas extent is outside the supported tile range"));
    }
    let [cols, rows] = ext.map(|d| (d * n + 3) as usize);
    let blocks = cols.div_ceil(SAMPLES_PER_BLOCK);
    let expected = (rows as u64)
        .checked_mul(blocks as u64)
        .and_then(|v| v.checked_mul(BLOCK_BYTES as u64))
        .and_then(|v| v.checked_add(HEADER_BYTES as u64))
        .ok_or_else(|| layout("height atlas layout overflows"))?;
    if expected != size || expected > MAX_FILE_BYTES {
        return Err(layout(
            "height atlas file length does not match its bounded layout",
        ));
    }
    let mut relative = [0; 2];
    let mut window = [0; 2];
    for i in 0..2 {
        let offset = i64::from(terrain.min_chunk[i]) - i64::from(min[i]);
        let tiles = terrain.chunks[i];
        if offset < 0 || offset + i64::from(tiles) > i64::from(ext[i]) {
            return Err(fail(
                "atlas_window",
                "finite terrain scene window is outside the atlas",
            ));
        }
        relative[i] = offset as usize * n as usize;
        window[i] = (tiles * n + 3) as usize;
    }
    Ok(Grid {
        blocks,
        columns: cols,
        relative,
        window,
    })
}

pub(crate) struct HeightWindow {
    start: [i32; 2],
    stride: usize,
    samples: Vec<f32>,
}

impl HeightWindow {
    pub(crate) fn height(&self, x: i32, z: i32) -> f32 {
        // Only the existing bounded tessellator uses this view. Its full
        // interior and derivative halo were covered and validated above.
        self.samples[(z - self.start[1]) as usize * self.stride + (x - self.start[0]) as usize]
    }
}

fn read_grid(source: &mut Source<'_>, terrain: &Terrain) -> Result<Grid> {
    if source.len() > MAX_FILE_BYTES {
        return Err(layout("height atlas exceeds the 256 MiB source limit"));
    }
    let mut header = [0; HEADER_BYTES];
    source.read(0, &mut header)?;
    grid(&header, source.len(), terrain)
}

impl Grid {
    fn append_samples(
        &self,
        col: usize,
        block: &[u8; BLOCK_BYTES],
        origin_y: f32,
        samples: &mut Vec<f32>,
    ) -> Result<()> {
        let data = &block[4..];
        if crc32(data) != word(block, 0) {
            return Err(fail(
                "atlas_checksum",
                "height atlas block checksum mismatch",
            ));
        }
        let x = self.relative[0];
        let w = self.window[0];
        for (i, bytes) in data.as_chunks::<4>().0.iter().enumerate() {
            let sample = col * SAMPLES_PER_BLOCK + i;
            let bits = u32::from_le_bytes(*bytes);
            if sample >= self.columns {
                if bits != 0 {
                    return Err(layout("nonzero padding after the last height sample"));
                }
                continue;
            }
            let scalar = f32::from_bits(bits);
            if !scalar.is_finite() || (origin_y + scalar).abs() > 8192.0 {
                return Err(fail(
                    "atlas_sample",
                    "height sample must be finite and in the editable world range",
                ));
            }
            if (x..x + w).contains(&sample) {
                samples.push(scalar);
            }
        }
        Ok(())
    }

    fn height_window(&self, terrain: &Terrain, samples: Vec<f32>) -> HeightWindow {
        debug_assert_eq!(samples.len(), self.window[0] * self.window[1]);
        HeightWindow {
            start: terrain.min_chunk.map(|x| x * terrain.resolution as i32 - 1),
            stride: self.window[0],
            samples,
        }
    }
}

fn load(source: &mut Source<'_>, terrain: &Terrain, origin_y: f32) -> Result<HeightWindow> {
    let grid = read_grid(source, terrain)?;
    let [x, z] = grid.relative;
    let [w, h] = grid.window;
    let first = x / SAMPLES_PER_BLOCK;
    let last = (x + w - 1) / SAMPLES_PER_BLOCK;
    let mut samples = Vec::with_capacity(w * h);
    let mut block = [0; BLOCK_BYTES];
    for row in z..z + h {
        for col in first..=last {
            let slot = (row as u64) * grid.blocks as u64 + col as u64;
            source.read(HEADER_BYTES as u64 + slot * BLOCK_BYTES as u64, &mut block)?;
            grid.append_samples(col, &block, origin_y, &mut samples)?;
        }
    }
    source.check()?;
    Ok(grid.height_window(terrain, samples))
}

/// Keep the same opened, checked atlas through a new-only staged publication.
/// Callers never get the raw file or another path lookup for sample bytes.
pub(crate) struct AtlasPin<'a>(Source<'a>);

impl AtlasPin<'_> {
    #[cfg(target_os = "windows")]
    pub(crate) fn write_png(
        &self,
        output: &Path,
        width: u32,
        height: u32,
        pixels: &[u32],
    ) -> Result<()> {
        self.0.file.write_png(output, width, height, pixels)
    }

    pub(crate) fn check(&self) -> Result<()> {
        self.0.check()
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn render_world(scene: &Scene, path: &Path, out: &Path) -> Result<(Generated, Stats)> {
    let (world, stats, _) = render_world_pinned(scene, path, out)?;
    Ok((world, stats))
}

pub(crate) fn render_world_pinned<'a>(
    scene: &Scene,
    path: &'a Path,
    #[cfg(target_os = "linux")] out: &Path,
) -> Result<(Generated, Stats, AtlasPin<'a>)> {
    let [object] = scene.objects.as_slice() else {
        return Err(fail(
            "atlas_scene",
            "expected a saved scene with exactly one finite terrain object",
        ));
    };
    let Geometry::Terrain(terrain) = &object.geometry else {
        return Err(fail(
            "atlas_scene",
            "expected a saved scene with exactly one finite terrain object",
        ));
    };
    #[cfg(target_os = "linux")]
    let mut source = Source::open(path, out)?;
    #[cfg(target_os = "windows")]
    let mut source = Source::open(path)?;
    let window = load(&mut source, terrain, object.position.y)?;
    let meshes = terrain.generate_from_atlas(&Placement::from(object), &scene.camera, &window);
    // The renderer sees only owned vertices, never live file pages.
    source.check()?;
    let stats = Stats {
        file_bytes: source.len(),
        logical_bytes: source.logical,
        read_requests: source.reads,
        retained_sample_bytes: window.samples.capacity() * size_of::<f32>(),
        staging_bytes: HEADER_BYTES + BLOCK_BYTES,
    };
    let world = Generated {
        meshes,
        camera: scene.camera,
        light: Light {
            direction: scene.light.direction.normalize(),
            ..scene.light
        },
    };
    Ok((world, stats, AtlasPin(source)))
}

#[cfg(target_os = "linux")]
#[path = "linux/mod.rs"]
pub(super) mod linux;

#[cfg(all(target_os = "linux", test))]
mod tests {
    use super::*;
    #[test]
    fn open_snapshot_detects_real_replacement_and_truncate() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root =
            std::env::temp_dir().join(format!("rozz-atlas-source-{}-{nonce}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let path = root.join("atlas.rzhf");
        fs::write(&path, [0; 64]).unwrap();
        let first = Source::open(&path, &root.join("out.png")).unwrap();
        fs::write(root.join("next.rzhf"), [0; 64]).unwrap();
        fs::rename(root.join("next.rzhf"), &path).unwrap();
        assert_eq!(first.check().unwrap_err().code, "atlas_changed");
        let mut second = Source::open(&path, &root.join("out.png")).unwrap();
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(0)
            .unwrap();
        let mut row = [0; 64];
        assert_eq!(second.read(0, &mut row).unwrap_err().code, "atlas_changed");
        fs::remove_dir_all(root).unwrap();
    }
}
