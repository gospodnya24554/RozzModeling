//! One explicitly loaded, immutable local F8 map. Payload grants are lazy.
use super::{
    direct_path, error, has_literal_suffix, identity, open_at, DescriptorFiles, Fault, LocalLeaf,
    PinnedInput, Result, Stamp, DIRECT, O_DIRECTORY, O_NONBLOCK,
};
use crate::stock_top_texture_command::BASE_COLOR_RELOAD_MAP_FLAG as FLAG;
use crate::texture::Image;
use serde::{de, Deserialize};
use std::{
    ffi::CString,
    fs::File,
    os::unix::ffi::OsStrExt,
    path::{Component, Path, PathBuf},
    sync::Arc,
};

const MAX_BYTES: usize = 16 * 1024;
const MAX_ENTRIES: usize = 16;
const MAX_RELATIVE_BYTES: usize = 512;

pub(crate) fn check_path(value: &str) -> Result<()> {
    if value.contains(':') || !has_literal_suffix(direct_path(value, FLAG)?, value, ".json") {
        return Err(error("usage", FLAG, "expected a local map .json file"));
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    id: String,
    png: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    version: u32,
    #[serde(deserialize_with = "bounded_rows")]
    objects: Vec<Row>,
}

fn bounded_rows<'de, D: de::Deserializer<'de>>(d: D) -> std::result::Result<Vec<Row>, D::Error> {
    struct Rows;
    impl<'de> de::Visitor<'de> for Rows {
        type Value = Vec<Row>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("one to sixteen explicit object and PNG pairs")
        }

        fn visit_seq<A: de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> std::result::Result<Self::Value, A::Error> {
            let mut rows = Vec::new();
            while rows.len() < MAX_ENTRIES {
                let Some(raw) = seq.next_element::<&serde_json::value::RawValue>()? else {
                    return Ok(rows);
                };
                if !raw.get().starts_with('{') {
                    return Err(de::Error::custom("a map row must be a named object"));
                }
                rows.push(serde_json::from_str(raw.get()).map_err(de::Error::custom)?);
            }
            if seq.next_element::<de::IgnoredAny>()?.is_some() {
                return Err(de::Error::custom("a map allows at most sixteen objects"));
            }
            Ok(rows)
        }
    }
    d.deserialize_seq(Rows)
}

fn format(why: impl std::fmt::Display) -> crate::SceneError {
    error("base_color_reload_map_format", FLAG, why)
}

fn path_error() -> crate::SceneError {
    error(
        "base_color_reload_map_path",
        FLAG,
        "use a direct relative .png path within the approved map directory (at most 512 bytes)",
    )
}

fn relative_png(value: &str) -> Result<&Path> {
    let path = direct_path(value, FLAG).map_err(|_| path_error())?;
    if value.len() > MAX_RELATIVE_BYTES
        || value.contains(':')
        || value.split('/').any(|p| matches!(p, "" | "." | ".."))
        || !has_literal_suffix(path, value, ".png")
    {
        return Err(path_error());
    }
    Ok(path)
}

pub(in super::super) struct Snapshot {
    path: PathBuf,
    parent: File,
    file: File,
    stamp: Stamp,
}

impl Snapshot {
    pub(super) fn split(leaf: LocalLeaf<'_>, input: PinnedInput) -> (Self, Vec<u8>) {
        (
            Self {
                path: leaf.requested.to_path_buf(),
                parent: leaf.parent,
                file: input.file,
                stamp: input.stamp,
            },
            input.bytes,
        )
    }

    fn check(&self, code: &'static str, message: &'static str) -> Result<()> {
        self.check_for(FLAG, code, message)
    }

    pub(super) fn check_for(
        &self,
        flag: &'static str,
        code: &'static str,
        message: &'static str,
    ) -> Result<()> {
        let changed = || error(code, flag, message);
        let named = LocalLeaf::pin(&self.path, flag).map_err(|_| changed())?;
        let hold = self.parent.metadata().map_err(|_| changed())?;
        let now = named.parent.metadata().map_err(|_| changed())?;
        if identity(&hold) != identity(&now)
            || named
                .verify_snapshot(&self.file, self.stamp, self.stamp.len as usize)
                .is_err()
        {
            return Err(changed());
        }
        Ok(())
    }

    fn check_map(&self) -> Result<()> {
        self.check(
            "base_color_reload_map_changed",
            "the map changed; reopen the window to load a new map",
        )
    }
}

struct Data {
    manifest: Snapshot,
    objects: Vec<Row>,
}

pub(crate) struct Map(Arc<Data>);

impl Map {
    pub(crate) fn open(value: &str) -> Result<Self> {
        check_path(value)?;
        let path = Path::new(value);
        let absolute = if path.is_absolute() {
            path.to_path_buf()
        } else {
            std::env::current_dir()
                .map_err(|why| error("local_path", FLAG, why))?
                .join(path)
        };
        check_path(absolute.to_str().ok_or_else(path_error)?)?;
        let fd = DescriptorFiles::open()
            .map_err(|why| error("base_color_reload_descriptor_support", FLAG, why))?;
        let leaf = LocalLeaf::pin(&absolute, FLAG)?;
        let input = leaf.read_pinned(&fd, MAX_BYTES)?;
        let (manifest, bytes) = Snapshot::split(leaf, input);
        if bytes.iter().find(|b| !b.is_ascii_whitespace()) != Some(&b'{') {
            return Err(format("the map must be a versioned JSON object"));
        }
        let wire: Wire = serde_json::from_slice(&bytes).map_err(format)?;
        if wire.version != 1 || wire.objects.is_empty() {
            return Err(format(
                "expected version 1 and one to sixteen addressed objects",
            ));
        }
        let parent = absolute.parent().ok_or_else(path_error)?;
        for (i, row) in wire.objects.iter().enumerate() {
            if row.id.is_empty()
                || row.id.len() > 64
                || !row
                    .id
                    .chars()
                    .all(|c| c.is_alphanumeric() || matches!(c, '_' | '.' | '-'))
                || wire.objects[..i].iter().any(|prior| prior.id == row.id)
            {
                return Err(format(
                    "expected unique exact object IDs with 1..=64 UTF-8 bytes",
                ));
            }
            // Lexical validation only. Not a single target is opened or
            // passed to filesystem metadata while parsing this map.
            let joined = parent.join(relative_png(&row.png)?);
            direct_path(joined.to_str().ok_or_else(path_error)?, FLAG).map_err(|_| path_error())?;
        }
        manifest.check_map()?;
        Ok(Self(Arc::new(Data {
            manifest,
            objects: wire.objects,
        })))
    }

    pub(crate) fn grant(&self, owner: &str) -> Option<Grant> {
        let index = self.0.objects.iter().position(|row| row.id == owner)?;
        Some(Grant {
            map: Arc::clone(&self.0),
            index,
        })
    }
}

pub(crate) struct Grant {
    map: Arc<Data>,
    index: usize,
}

impl Grant {
    #[cfg(test)]
    pub(crate) fn relative_name(&self) -> &str {
        &self.map.objects[self.index].png
    }

    pub(crate) fn read(self) -> Result<(Image, Witness)> {
        self.map.manifest.check_map()?;
        let relative = Path::new(&self.map.objects[self.index].png);
        let requested = self
            .map
            .manifest
            .path
            .parent()
            .ok_or_else(path_error)?
            .join(relative);
        let io = |why| error("local_path", FLAG, why);
        // Never start from a newly resolved directory. A same-name parent
        // replacement cannot redirect an authorized read to a different root.
        let mut parent = self.map.manifest.parent.try_clone().map_err(io)?;
        for component in relative.parent().ok_or_else(path_error)?.components() {
            let Component::Normal(name) = component else {
                return Err(path_error());
            };
            let name = CString::new(name.as_bytes()).map_err(|_| path_error())?;
            parent = open_at(&parent, &name, DIRECT | O_DIRECTORY | O_NONBLOCK, 0).map_err(io)?;
        }
        let leaf = CString::new(relative.file_name().ok_or_else(path_error)?.as_bytes())
            .map_err(|_| path_error())?;
        let leaf = LocalLeaf {
            requested: &requested,
            parent,
            leaf,
            flag: FLAG,
        };
        let fd = DescriptorFiles::open()
            .map_err(|why| error("base_color_reload_descriptor_support", FLAG, why))?;
        let input = leaf.read_pinned(&fd, crate::texture::MAX_BYTES)?;
        let (source, bytes) = Snapshot::split(leaf, input);
        let witness = Witness {
            map: self.map,
            source,
        };
        witness.check()?;
        let image = Image::new(bytes).map_err(|Fault(code, why)| error(code, FLAG, why))?;
        Ok((image, witness))
    }
}

pub(crate) struct Witness {
    map: Arc<Data>,
    source: Snapshot,
}

impl Witness {
    pub(crate) fn check(&self) -> Result<()> {
        self.map.manifest.check_map()?;
        self.source.check(
            "input_changed",
            "the selected PNG changed during its reload",
        )
    }
}
