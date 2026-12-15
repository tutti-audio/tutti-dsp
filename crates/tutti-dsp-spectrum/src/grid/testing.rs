//! The shapes and values the tests of the grid types share.

use crate::{Bin, ColumnCount, ColumnIndex, FrameCount, FrameIndex, Grid};

pub(super) fn frames(n: usize) -> FrameCount {
    FrameCount::new(n)
}

pub(super) fn bins(n: usize) -> ColumnCount<Bin> {
    ColumnCount::new(n)
}

pub(super) fn f(n: usize) -> FrameIndex {
    FrameIndex::new(n)
}

pub(super) fn b(n: usize) -> ColumnIndex<Bin> {
    ColumnIndex::new(n)
}

/// 3 frames x 4 bins, values encode (frame, bin) as frame*10 + bin.
pub(super) fn grid() -> Grid<i32> {
    let data = (0..3)
        .flat_map(|f| (0..4).map(move |b| f * 10 + b))
        .collect();
    Grid::new(data, bins(4)).unwrap()
}
