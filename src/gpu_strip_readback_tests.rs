use super::*;

#[test]
fn gpu_strip_readback_plan_is_bounded_and_covers_each_row() {
    for (width, height, pitch, rows, count, tail) in [
        (1, 1, 256, 1, 1, 1),
        (64, 37, 256, 37, 1, 37),
        (65, 37, 512, 37, 1, 37),
        (1, 4096, 256, 4096, 1, 4096),
        (511, 1025, 2048, 512, 3, 1),
        (513, 456, 2304, 455, 2, 1),
        (1920, 1080, 7680, 136, 8, 128),
        (4096, 65, 16384, 64, 2, 1),
        (4096, 2160, 16384, 64, 34, 48),
    ] {
        let plan = Plan::new([width, height]).unwrap();
        assert_eq!((plan.pitch, plan.rows), (pitch, rows));
        assert_eq!(plan.bytes(), u64::from(pitch) * u64::from(rows));
        assert!(plan.bytes() <= 1_048_576);
        assert!(pitch >= width * 4 && pitch - width * 4 < 256);
        let mut next_origin = 0;
        for (i, (origin, extent)) in plan.strips().enumerate() {
            assert_eq!(origin, next_origin);
            assert_eq!(extent, if i == count - 1 { tail } else { rows });
            next_origin += extent;
        }
        assert_eq!(next_origin, height);
        assert_eq!(plan.strips().count(), count);
    }
    let hd = Plan::new([1920, 1080]).unwrap();
    assert_eq!(hd.bytes(), 1_044_480);
    assert_eq!(u64::from(hd.pitch) * 1080 - hd.bytes(), 7_249_920);
    for extent in [
        [0, 5],
        [5, 0],
        [4097, 1],
        [1, 4097],
        [4096, 2161],
        [u32::MAX, u32::MAX],
    ] {
        assert!(Plan::new(extent).is_err());
    }
}
