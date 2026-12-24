//! Run unchanged on Linux and on x64 Windows with a fixed local NTFS temp dir.
use super::{Source, MAX_RECEIPT_READS};
use std::{
    fs::{self, File},
    io::Write,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

struct Temporary(PathBuf);

impl Drop for Temporary {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn absolute_reads_and_refusals_preserve_exact_logical_receipt() {
    let dir = std::env::temp_dir().join(format!(
        "rozz-indexed-wire-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&dir).unwrap();
    let dir = Temporary(dir);
    let path = dir.0.join("extent.rzim");
    let stored: Vec<u8> = (0..64).collect();
    File::create_new(&path).unwrap().write_all(&stored).unwrap();

    #[cfg(target_os = "linux")]
    let mut source = Source::open(&path).unwrap();
    #[cfg(windows)]
    let mut source = Source::open_named(&path, "--atlas").unwrap();
    assert_eq!(source.len(), 64);

    let mut bytes = [0; 3];
    for at in [61u64, 1, 21, 0] {
        source.read(at, &mut bytes).unwrap();
        assert_eq!(&bytes, &stored[at as usize..at as usize + 3]);
    }
    assert_eq!(
        source.receipt.read_ranges,
        [[61, 3], [1, 3], [21, 3], [0, 3]]
    );
    assert_eq!(source.receipt.logical_bytes, 12);
    assert_eq!(source.receipt.positioned_bytes, 12);
    let old_calls = source.receipt.positioned_read_calls;
    // Refuse the overflowing sum as well as a non-overflowing read one byte past EOF.
    for at in [u64::MAX, 62] {
        bytes.fill(0xff);
        assert_eq!(
            source.read(at, &mut bytes).unwrap_err().code,
            "indexed_format"
        );
        assert_eq!(bytes, [0xff; 3]);
    }
    assert_eq!(source.receipt.logical_reads, 4);
    assert_eq!(source.receipt.positioned_read_calls, old_calls);

    for _ in 4..MAX_RECEIPT_READS {
        source.read(18, &mut bytes).unwrap();
        assert_eq!(bytes, [18, 19, 20]);
    }
    let full_calls = source.receipt.positioned_read_calls;
    assert_eq!(
        source.read(1, &mut bytes).unwrap_err().code,
        "indexed_budget"
    );
    assert_eq!(source.receipt.read_ranges.len(), MAX_RECEIPT_READS);
    assert_eq!(source.receipt.logical_reads, MAX_RECEIPT_READS);
    assert_eq!(source.receipt.logical_bytes, 3 * MAX_RECEIPT_READS as u64);
    assert_eq!(
        source.receipt.positioned_bytes,
        source.receipt.logical_bytes
    );
    assert_eq!(source.receipt.positioned_read_calls, full_calls);
}
