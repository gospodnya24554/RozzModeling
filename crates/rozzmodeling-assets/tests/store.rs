use rozzmodeling_assets::{PackReader, PackWriter};
use std::io::Cursor;

#[test]
fn large_logical_store_reads_no_payload_on_open_and_only_one_page_on_selection() {
    let mut file = Cursor::new(Vec::new());
    let mut writer = PackWriter::new(&mut file).unwrap();
    let shared = b"shared".as_slice();
    for i in 0u8..24 {
        let encoded = vec![i; 4096];
        writer
            .add_page(&[b'{', i, b'}'], 24, &[shared, encoded.as_slice()])
            .unwrap();
    }
    let stats = writer.finish().unwrap();
    assert_eq!(
        (stats.pages, stats.objects, stats.unique_images),
        (24, 576, 25)
    );
    let mut reader = PackReader::open(file).unwrap();
    assert_eq!(reader.stats(), stats);
    let opened = reader.io();
    assert_eq!(opened.payload_bytes, 0);
    assert!(opened.catalog_bytes < 2048);
    assert_eq!(opened.reads, 2);
    let page = reader.page(19).unwrap();
    assert_eq!(page.descriptor, [b'{', 19, b'}']);
    assert_eq!(page.images, [shared.to_vec(), vec![19; 4096]]);
    assert_eq!(page.objects, 24);
    assert_eq!(reader.io().payload_bytes, (3 + 6 + 4096) as u64);
    assert_eq!(reader.io().reads, opened.reads + 3);
    assert!(reader.page(24).is_err());
    assert_eq!(reader.io().reads, opened.reads + 3);
}

#[test]
fn corruption_outside_active_page_is_lazy_but_never_used_unchecked() {
    let mut file = Cursor::new(Vec::new());
    let mut w = PackWriter::new(&mut file).unwrap();
    w.add_page(b"first", 1, &[b"unique-r147-published"])
        .unwrap();
    w.add_page(b"second", 2, &[b"other"]).unwrap();
    w.finish().unwrap();
    let offset = file
        .get_ref()
        .windows(b"unique-r147-published".len())
        .position(|v| v == b"unique-r147-published")
        .unwrap();
    file.get_mut()[offset + 2] ^= 1;
    let mut r = PackReader::open(file).unwrap();
    assert_eq!(r.page(1).unwrap().descriptor, b"second");
    assert!(r.page(0).is_err());
}

#[test]
fn aliases_within_selected_page_read_one_blob_and_keep_both_logical_slots() {
    let mut f = Cursor::new(Vec::new());
    let mut w = PackWriter::new(&mut f).unwrap();
    w.add_page(b"page", 2, &[b"same", b"same"]).unwrap();
    let stats = w.finish().unwrap();
    assert_eq!(stats.unique_images, 1);
    assert_eq!(stats.image_refs, 2);
    let mut r = PackReader::open(f).unwrap();
    let p = r.page(0).unwrap();
    assert_eq!(r.io().payload_bytes, 8);
    assert_eq!(p.images.len(), 1);
    assert_eq!(p.image_slots, [0, 0]);
}
