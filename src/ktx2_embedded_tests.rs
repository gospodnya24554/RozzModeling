use super::*;
const FILE: &[u8] = include_bytes!("../tests/fixtures/ktx2-rgba8-srgb-5x3.ktx2");
fn u32at(b: &mut [u8], i: usize, v: u32) {
    b[i..i + 4].copy_from_slice(&v.to_le_bytes());
}
fn u64at(b: &mut [u8], i: usize, v: u64) {
    b[i..i + 8].copy_from_slice(&v.to_le_bytes());
}
fn metadata(pairs: &[(&[u8], &[u8])]) -> Vec<u8> {
    let mut meta = vec![];
    for (k, v) in pairs {
        let n = k.len() + 1 + v.len();
        meta.extend_from_slice(&(n as u32).to_le_bytes());
        meta.extend_from_slice(k);
        meta.push(0);
        meta.extend_from_slice(v);
        while !meta.len().is_multiple_of(4) {
            meta.push(0);
        }
    }
    let mut b = FILE.to_vec();
    for (p, offset) in [(80, 256), (104, 248), (128, 244)] {
        u64at(&mut b, p, offset + meta.len() as u64);
    }
    u32at(&mut b, 56, 244);
    u32at(&mut b, 60, meta.len() as u32);
    b.splice(244..244, meta);
    b
}
fn base_only(width: u32, height: u32) -> Vec<u8> {
    let mut b = FILE[..104].to_vec();
    b.extend_from_slice(&FILE[152..244]);
    u32at(&mut b, 20, width);
    u32at(&mut b, 24, height);
    u32at(&mut b, 40, 1);
    u32at(&mut b, 48, 104);
    let pixels = width.checked_mul(height).expect("small fixture") as usize * 4;
    u64at(&mut b, 80, 196);
    u64at(&mut b, 88, pixels as u64);
    u64at(&mut b, 96, pixels as u64);
    b.resize(196 + pixels, 0x7e);
    b
}
fn expect_file_with_u32(at: usize, val: u32, err: Error) {
    let mut b = FILE.to_vec();
    u32at(&mut b, at, val);
    assert_eq!(parse(&b).unwrap_err(), err, "offset={at}, value={val}");
}
fn expect_file_with_u64(at: usize, val: u64, err: Error) {
    let mut b = FILE.to_vec();
    u64at(&mut b, at, val);
    assert_eq!(parse(&b).unwrap_err(), err, "offset={at}, value={val}");
}
#[test]
fn npot_full_chain_retains_every_authored_byte_in_logical_order() {
    let t = parse(FILE).unwrap();
    let m = t.mips();
    assert_eq!(m.len(), 3);
    assert_eq!(
        m.iter().map(|v| (v.width, v.height)).collect::<Vec<_>>(),
        [(5, 3), (2, 1), (1, 1)]
    );
    let base = &[
        0x12, 0x34, 0x56, 0, 0xaa, 0xbb, 0xcc, 1, 0xff, 0x0d, 0x42, 0x7f, 8, 0xff, 0, 0xfe, 0x1f,
        0x2f, 0x3f, 0xff, 0x10, 0x20, 0x30, 0x40, 0x13, 0x57, 0x9b, 0xdf, 0, 0, 0, 0x11, 0x22,
        0x33, 0x44, 0x55, 0x9c, 0x8b, 0x7a, 0x69, 1, 0x23, 0x45, 0x67, 0x98, 0x76, 0x54, 0x32, 1,
        0xf1, 0x7d, 0x88, 0x55, 0x66, 0x77, 3, 0x12, 0x34, 0x56, 0xf0,
    ];
    assert_eq!(m[0].rgba, base);
    assert_eq!(m[1].rgba, [0xef, 0xdd, 0xbb, 2, 0x3a, 0xb5, 0x71, 0xa5]);
    assert_eq!(m[2].rgba, [0xde, 0xad, 0xbe, 0x42]);
    assert!(!t.explicit_rd);
    assert!(t.metadata.is_empty());
    for (level, at) in m.iter().zip([256, 248, 244]) {
        assert_eq!(level.rgba.as_ptr(), FILE[at..].as_ptr());
    }
}
#[test]
fn supported_metadata_is_retained_byte_for_byte_without_altering_pixels() {
    let b = metadata(&[
        (b"KTXorientation", b"rd\0"),
        (b"KTXswizzle", b"rgba\0"),
        (b"KTXwriter", b"test v1\0"),
    ]);
    let t = parse(&b).unwrap();
    assert!(t.explicit_rd);
    assert_eq!(t.metadata, &b[244..b.len() - 72]);
    assert_eq!(t.mips(), parse(FILE).unwrap().mips());
}
#[test]
fn alternate_orientation_swizzle_and_unknown_metadata_are_not_ignored() {
    for (k, v, reason) in [
        (
            b"KTXorientation".as_slice(),
            b"ru\0".as_slice(),
            "orientation",
        ),
        (b"KTXswizzle", b"rgb1\0", "swizzle"),
        (b"unknown", b"hello\0", "metadata key"),
    ] {
        assert_eq!(
            parse(&metadata(&[(k, v)])).unwrap_err(),
            Error::Unsupported(reason)
        );
    }
}
#[test]
fn malformed_metadata_cannot_hide_in_padding_or_duplicate_keys() {
    for b in [
        metadata(&[(b"KTXwriter", b"ok\0"), (b"KTXwriter", b"ok\0")]),
        metadata(&[(b"KTXwriter", b"ok\0"), (b"KTXorientation", b"rd\0")]),
    ] {
        assert_eq!(parse(&b).unwrap_err(), Error::Invalid("metadata key order"));
    }
    for v in [b"no-nul".as_slice(), b"a\0b\0", b"\xff\0", b"\0"] {
        assert_eq!(
            parse(&metadata(&[(b"KTXwriter", v)])).unwrap_err(),
            Error::Invalid("writer")
        );
    }
    // A single-entry test with 13 payload bytes needs three pad bytes.
    let mut pad = metadata(&[(b"KTXwriter", b"ab\0")]);
    pad[244 + 4 + 13] = 1;
    assert_eq!(parse(&pad).unwrap_err(), Error::Invalid("metadata padding"));
    let mut len = metadata(&[(b"KTXwriter", b"x\0")]);
    u32at(&mut len, 244, u32::MAX);
    assert_eq!(parse(&len).unwrap_err(), Error::Invalid("metadata record"));
}
#[test]
fn bounds_accept_edge_and_base_area_boundary() {
    let b = base_only(1024, 256);
    let t = parse(&b).unwrap();
    assert_eq!(t.mips()[0].rgba.len(), 1024 * 256 * 4);
    assert_eq!(t.mips().len(), 1);
    for &(w, h) in &[(1025, 1), (1, 1025), (513, 512), (u32::MAX, 1)] {
        let mut b = FILE.to_vec();
        u32at(&mut b, 20, w);
        u32at(&mut b, 24, h);
        assert_eq!(parse(&b).unwrap_err(), Error::Limit("dimensions"));
    }
    let b = vec![0; 2 * 1024 * 1024 + 1];
    assert_eq!(parse(&b).unwrap_err(), Error::Limit("file bytes"));
    let v = vec![0; 16385];
    assert_eq!(
        parse(&metadata(&[(b"unknown", &v)])).unwrap_err(),
        Error::Limit("metadata bytes")
    );
}
#[test]
fn rejects_other_formats_supercompression_and_shapes() {
    for v in [0, 37, 44, 145] {
        expect_file_with_u32(12, v, Error::Unsupported("vkFormat"));
    }
    for v in [1, 2, 3] {
        expect_file_with_u32(44, v, Error::Unsupported("supercompression"));
    }
    expect_file_with_u32(16, 2, Error::Invalid("typeSize"));
    for (at, v) in [(24, 0), (28, 1), (32, 1), (36, 6)] {
        expect_file_with_u32(at, v, Error::Unsupported("texture shape"));
    }
    expect_file_with_u32(20, 0, Error::Invalid("width"));
    expect_file_with_u32(40, 0, Error::Unsupported("generate mipmaps"));
    for v in [4, u32::MAX] {
        expect_file_with_u32(40, v, Error::Invalid("mip count"));
    }
}
#[test]
fn descriptor_cannot_reinterpret_color_alpha_or_endianness() {
    for d in [
        4, 8, 10, 12, 13, 14, 15, 16, 20, 24, 28, 30, 31, 32, 36, 40, 47, 63, 79, 91,
    ] {
        let mut b = FILE.to_vec();
        b[152 + d] ^= 1;
        assert_eq!(
            parse(&b).unwrap_err(),
            Error::Unsupported("noncanonical DFD"),
            "DFD byte {d}"
        );
    }
    expect_file_with_u32(152, 88, Error::Invalid("DFD size"));
    expect_file_with_u32(52, 88, Error::Invalid("DFD size"));
}
#[test]
fn offsets_overflow_overlap_and_lengths_do_not_alias_other_sections() {
    for (p, x, reason) in [
        (80, u64::MAX, "level layout"),
        (104, 244, "level layout"),
        (128, 80, "level layout"),
        (80, 257, "level layout"),
        (80, 248, "level layout"),
        (88, 4, "level size"),
        (96, 61, "level size"),
        (112, u64::MAX, "level size"),
        (136, 8, "level size"),
        (64, 8, "unexpected global data"),
        (72, 16, "unexpected global data"),
    ] {
        expect_file_with_u64(p, x, Error::Invalid(reason));
    }
    expect_file_with_u32(48, 148, Error::Invalid("DFD offset"));
    expect_file_with_u32(56, 240, Error::Invalid("metadata offset"));
    let mut b = FILE.to_vec();
    b.push(0);
    assert_eq!(parse(&b).unwrap_err(), Error::Invalid("trailing data"));
}
#[test]
fn truncation_at_every_position_is_rejected() {
    for n in 0..FILE.len() {
        assert!(parse(&FILE[..n]).is_err(), "prefix {n}");
    }
    assert!(parse(FILE).is_ok());
    let mut b = FILE.to_vec();
    b[6] = 0x31;
    assert_eq!(parse(&b).unwrap_err(), Error::Invalid("identifier"));
}

#[test]
fn khronos_4_4_2_writer_fixture_matches_all_authored_levels() {
    let reference = parse(FILE).unwrap();
    let official = include_bytes!("../tests/fixtures/ktx2-khronos-4.4.2-rgba8-srgb-5x3.ktx2");
    let t = parse(official).unwrap();
    assert_eq!(t.mips(), reference.mips());
    assert!(t.explicit_rd);
    assert!(t
        .metadata
        .windows(b"libktx v4.4.2".len())
        .any(|w| w == b"libktx v4.4.2"));
}
#[test]
fn partial_authored_pyramid_and_portrait_levels_are_read_without_generation() {
    let mut b = FILE[..128].to_vec();
    b.extend_from_slice(&FILE[152..244]);
    b.extend_from_slice(&FILE[248..]);
    u32at(&mut b, 40, 2);
    u32at(&mut b, 48, 128);
    u64at(&mut b, 80, 228);
    u64at(&mut b, 104, 220);
    u32at(&mut b, 20, 3);
    u32at(&mut b, 24, 5);
    let t = parse(&b).unwrap();
    assert_eq!(t.mips().len(), 2);
    assert_eq!((t.mips()[0].width, t.mips()[0].height), (3, 5));
    assert_eq!((t.mips()[1].width, t.mips()[1].height), (1, 2));
    assert_eq!(t.mips()[1].rgba, &FILE[248..256]);
}
