//! Thread-local counters for actual native startup reads, parses and validation.
//! This module is not compiled into a product build.
use std::cell::Cell;

#[derive(Debug, Default, Copy, Clone, PartialEq, Eq)]
pub(crate) struct Counts {
    pub files: usize,
    pub bytes: usize,
    pub parses: usize,
    pub descriptors: usize,
}

thread_local! {
    static ACTIVE: Cell<Option<Counts>> = const { Cell::new(None) };
}

fn update(f: impl FnOnce(&mut Counts)) {
    ACTIVE.with(|cell| {
        if let Some(mut counts) = cell.get() {
            f(&mut counts);
            cell.set(Some(counts));
        }
    });
}

pub(crate) fn completed_read(bytes: usize) {
    update(|counts| {
        counts.files += 1;
        counts.bytes += bytes;
    });
}

pub(crate) fn parse_called() {
    update(|counts| counts.parses += 1);
}

pub(crate) fn descriptors_called() {
    update(|counts| counts.descriptors += 1);
}

pub(crate) fn measure<T>(action: impl FnOnce() -> T) -> (T, Counts) {
    struct Reset<'a>(&'a Cell<Option<Counts>>);
    impl Drop for Reset<'_> {
        fn drop(&mut self) {
            self.0.set(None);
        }
    }
    ACTIVE.with(|cell| {
        assert!(cell.replace(Some(Counts::default())).is_none());
        let _reset = Reset(cell);
        (action(), cell.take().expect("active measurement"))
    })
}
