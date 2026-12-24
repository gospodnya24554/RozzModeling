//! Bit fixtures were decoded from the issued stock-top GLB input accessors.
//! The independent offline verifier hashes these literal LE-f32 words and
//! the actual pinned GLB time bytes; no Rust dependency or runtime asset.
use super::*;

#[test]
fn stock_top_grid_exact_pinned_times_and_closings() {
    for (kind, words, closing) in [
        (StockTopLoop::Walk, WALK_BITS.as_slice(), 0x3f91eb85),
        (StockTopLoop::Run, RUN_BITS.as_slice(), 0x3f428f5c),
    ] {
        let grid = kind.grid().unwrap();
        assert_eq!(grid.duration().to_bits(), closing);
        assert_eq!(grid.times().len(), words.len());
        assert!(grid
            .times()
            .iter()
            .map(|t| t.to_bits())
            .eq(words.iter().copied()));
        assert_eq!(grid.key(0).unwrap().loop_kind(), kind);
        assert_eq!(grid.key(words.len() - 1).unwrap().index(), words.len() - 1);
        assert!(
            grid.key(words.len()).is_none(),
            "closing pose is not selectable"
        );
        assert!(grid.key(usize::MAX).is_none());
        assert!(std::ptr::eq(grid, kind.grid().unwrap()));
    }
}

#[test]
fn stock_top_grid_selects_on_exact_boundaries_and_wrap_has_no_extra_key() {
    for kind in [StockTopLoop::Walk, StockTopLoop::Run] {
        let grid = kind.grid().unwrap();
        let period = f64::from(grid.duration());
        for (i, &seconds) in grid.times().iter().enumerate() {
            let t = f64::from(seconds);
            assert_eq!(grid.key_at_phase(t), grid.key(i));
            assert_eq!(grid.key_at_phase(t.next_up()), grid.key(i));
            if i > 0 {
                assert_eq!(grid.key_at_phase(t.next_down()), grid.key(i - 1));
            }
        }
        let n = grid.times().len();
        assert_eq!(grid.key_at_phase(period.next_down()), grid.key(n - 1));
        assert!(grid.key_at_phase(period).is_none());
        assert_eq!(grid.key_at_phase(period.rem_euclid(period)), grid.key(0));
        let last_center = (f64::from(grid.times()[n - 1]) + period) / 2.;
        assert_eq!(
            grid.key_at_phase((4. * period + last_center).rem_euclid(period)),
            grid.key(n - 1)
        );
        for invalid in [f64::NAN, f64::INFINITY, -f64::EPSILON, f64::MAX] {
            assert!(grid.key_at_phase(invalid).is_none());
        }
    }
}

#[test]
fn stock_top_grid_rejects_bad_key_owner_and_malformed_source_grid() {
    let walk = StockTopLoop::Walk.grid().unwrap();
    let run = StockTopLoop::Run.grid().unwrap();
    assert_eq!(
        walk.seconds_for(run.key(0).unwrap()),
        Err(HeldStockTopError::Key)
    );
    assert_eq!(
        walk.seconds_for(walk.key(0).unwrap().invalid_for_test()),
        Err(HeldStockTopError::Key)
    );
    // Only built-in authored times reach production; this proves a future
    // invalid provider cannot create an apparently valid typed schedule.
    let mut source = walk.times().to_vec();
    source.push(walk.duration());
    for mutation in [0, 1, 2, 3, 4] {
        let mut times = source.clone();
        match mutation {
            0 => times[0] = -0.,
            1 => times[8] = times[7],
            2 => times[28] = f32::NAN,
            3 => *times.last_mut().unwrap() = walk.duration().next_up(),
            4 => {
                let _ = times.pop();
            }
            _ => unreachable!(),
        }
        assert!(matches!(
            StockTopGrid::validate(StockTopLoop::Walk, times),
            Err(HeldStockTopError::Profile)
        ));
    }
}

// Exact LE-f32 times SHA-256: c7a7ccd80a9684525bc7b0e610c42ba823303595615798b0c0ab2293c9b55aa3.
const WALK_BITS: [u32; 69] = [
    0x00000000, 0x3c875899, 0x3d075899, 0x3d4b04e6, 0x3d875899, 0x3da92ebf, 0x3dcb04e6, 0x3decdb0c,
    0x3e075899, 0x3e1843ac, 0x3e292ebf, 0x3e3a19d3, 0x3e4b04e6, 0x3e5beff9, 0x3e6cdb0c, 0x3e7dc61e,
    0x3e875899, 0x3e8fce23, 0x3e9843ac, 0x3ea0b936, 0x3ea92ebf, 0x3eb1a448, 0x3eba19d3, 0x3ec28f5c,
    0x3ecb04e6, 0x3ed37a6f, 0x3edbeff9, 0x3ee46582, 0x3eecdb0c, 0x3ef55095, 0x3efdc61e, 0x3f031dd4,
    0x3f075899, 0x3f0b935e, 0x3f0fce23, 0x3f1408e7, 0x3f1843ac, 0x3f1c7e71, 0x3f20b936, 0x3f24f3fa,
    0x3f292ebf, 0x3f2d6984, 0x3f31a448, 0x3f35df0d, 0x3f3a19d3, 0x3f3e5498, 0x3f428f5c, 0x3f46ca21,
    0x3f4b04e6, 0x3f4f3fab, 0x3f537a6f, 0x3f57b534, 0x3f5beff9, 0x3f602abd, 0x3f646582, 0x3f68a047,
    0x3f6cdb0c, 0x3f7115d0, 0x3f755095, 0x3f798b5a, 0x3f7dc61e, 0x3f810072, 0x3f831dd4, 0x3f853b37,
    0x3f875899, 0x3f8975fc, 0x3f8b935e, 0x3f8db0c0, 0x3f8fce23,
];

// Exact LE-f32 times SHA-256: a80bad769d1ff1e918d9c8d5df9e800c0654a0941743e116bcdafb352a129c26.
const RUN_BITS: [u32; 46] = [
    0x00000000, 0x3c875899, 0x3d075899, 0x3d4b04e5, 0x3d875899, 0x3da92ebf, 0x3dcb04e5, 0x3decdb0b,
    0x3e075899, 0x3e1843ac, 0x3e292ebf, 0x3e3a19d3, 0x3e4b04e5, 0x3e5beff8, 0x3e6cdb0b, 0x3e7dc620,
    0x3e875899, 0x3e8fce23, 0x3e9843ac, 0x3ea0b936, 0x3ea92ebf, 0x3eb1a449, 0x3eba19d3, 0x3ec28f5c,
    0x3ecb04e5, 0x3ed37a6f, 0x3edbeff8, 0x3ee46582, 0x3eecdb0b, 0x3ef55096, 0x3efdc620, 0x3f031dd4,
    0x3f075899, 0x3f0b935e, 0x3f0fce23, 0x3f1408e7, 0x3f1843ac, 0x3f1c7e71, 0x3f20b936, 0x3f24f3fa,
    0x3f292ebf, 0x3f2d6984, 0x3f31a449, 0x3f35df0e, 0x3f3a19d3, 0x3f3e5497,
];
