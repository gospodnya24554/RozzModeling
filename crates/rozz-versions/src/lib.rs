//! Lightweight immutable project snapshot / version history (§13).
//! Stores bounded named revisions using CRC32 checksums and never overwrites
//! existing snapshot files (`create_new(true)`).
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::Path,
};

pub const MAX_SNAPSHOTS: usize = 32;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VersionError {
    pub code: &'static str,
    pub path: String,
    pub message: String,
}

fn err(code: &'static str, path: &str, message: impl ToString) -> VersionError {
    VersionError {
        code,
        path: path.to_owned(),
        message: message.to_string(),
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotEntry {
    pub index: u32,
    pub label: String,
    pub file: String,
    pub bytes: u64,
    pub crc32: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VersionManifest {
    pub entries: Vec<SnapshotEntry>,
}

impl VersionManifest {
    pub fn record(
        &mut self,
        label: impl Into<String>,
        file: impl Into<String>,
        data: &[u8],
    ) -> Result<SnapshotEntry, VersionError> {
        if self.entries.len() >= MAX_SNAPSHOTS {
            return Err(err(
                "budget_exceeded",
                "versions",
                "snapshot manifest reached 32 version limit",
            ));
        }
        let entry = SnapshotEntry {
            index: (self.entries.len() + 1) as u32,
            label: label.into(),
            file: file.into(),
            bytes: data.len() as u64,
            crc32: crc32fast::hash(data),
        };
        self.entries.push(entry.clone());
        Ok(entry)
    }
}

pub fn create_snapshot(
    scene: &Path,
    dir: &Path,
    label: &str,
) -> Result<(SnapshotEntry, String), VersionError> {
    let data =
        fs::read(scene).map_err(|e| err("input_io", scene.display().to_string().as_str(), e))?;
    fs::create_dir_all(dir).map_err(|e| err("output_io", dir.display().to_string().as_str(), e))?;
    let manifest_path = dir.join("versions.json");
    let mut manifest = if manifest_path.exists() {
        let raw = fs::read_to_string(&manifest_path)
            .map_err(|e| err("input_io", manifest_path.display().to_string().as_str(), e))?;
        serde_json::from_str(&raw).map_err(|e| err("invalid_json", "versions.json", e))?
    } else {
        VersionManifest::default()
    };
    let next_idx = manifest.entries.len() + 1;
    let file_name = format!("v{next_idx:03}.scene.json");
    let entry = manifest.record(label, file_name.clone(), &data)?;
    let out_file = dir.join(&file_name);
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&out_file)
        .map_err(|e| {
            err(
                "output_conflict",
                out_file.display().to_string().as_str(),
                e,
            )
        })?;
    f.write_all(&data)
        .map_err(|e| err("output_io", out_file.display().to_string().as_str(), e))?;
    let manifest_json =
        serde_json::to_string_pretty(&manifest).map_err(|e| err("encoding", "versions.json", e))?;
    fs::write(&manifest_path, manifest_json)
        .map_err(|e| err("output_io", manifest_path.display().to_string().as_str(), e))?;
    Ok((entry, out_file.display().to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_records_checksums_and_enforces_limit() {
        let mut m = VersionManifest::default();
        let e = m.record("init", "v001.scene.json", b"{}").unwrap();
        assert_eq!((e.index, e.bytes), (1, 2));
        assert_eq!(e.crc32, crc32fast::hash(b"{}"));
        for i in 1..MAX_SNAPSHOTS {
            m.record(format!("s{i}"), format!("v{i:03}.json"), b"{}")
                .unwrap();
        }
        assert!(m.record("overflow", "x.json", b"{}").is_err());
    }
}
