use crate::Grid;
use crate::grid::testing::{b, bins, f, frames, grid};

#[test]
fn indexing_is_row_major_by_frame_then_bin() {
    let owned = grid();
    let g = owned.as_view();
    assert_eq!(*g.at(f(0), b(0)), 0);
    assert_eq!(*g.at(f(2), b(3)), 23);
    assert_eq!(g.row(f(1)).as_slice(), &[10, 11, 12, 13]);
    // Flat layout is part of the contract: consumers index it directly.
    assert_eq!(g.as_slice()[4 + 2], 12);
}

#[test]
fn get_bounds_checks_both_axes_independently() {
    let owned = grid();
    let g = owned.as_view();
    assert_eq!(g.get(f(2), b(3)), Some(&23));
    assert_eq!(g.get(f(3), b(0)), None, "frame past end");
    assert_eq!(g.get(f(0), b(4)), None, "bin past end");
    // Without the per-axis check a flat bounds test would accept this: frame 1, bin 4 flattens
    // to offset 8, which is in range but wrong.
    assert_eq!(g.get(f(1), b(4)), None);
}

/// `at` must panic on an out-of-axis bin rather than return a neighbour's value. The offset
/// `1 * 4 + 4 == 8` is inside the backing buffer, so a flat bounds check accepts it and hands back
/// frame 2's first value.
#[test]
#[should_panic(expected = "outside 3x4")]
fn at_panics_on_a_bin_past_the_end_of_its_frame() {
    let owned = grid();
    let g = owned.as_view();
    let _ = g.at(f(1), b(4));
}

#[test]
#[should_panic(expected = "outside 3x4")]
fn at_panics_on_a_frame_past_the_end() {
    let owned = grid();
    let g = owned.as_view();
    let _ = g.at(f(3), b(0));
}

#[test]
#[should_panic(expected = "frame 3 is out of bounds for 3 frames")]
fn row_panics_past_the_last_frame() {
    let _ = grid().row(f(3));
}

/// A zero-bin grid still reports its frames, and `rows` agrees.
#[test]
fn rows_agrees_with_the_frame_count_even_with_no_bins() {
    let g: Grid<f32> = Grid::with_frames(Vec::new(), frames(5), bins(0)).unwrap();
    assert_eq!(g.frames(), frames(5));
    assert_eq!(g.rows().count(), 5, "rows must not disagree with frames()");
    assert!(g.rows().all(|r| r.is_empty()));
    assert_eq!(g.as_view().rows().rev().count(), 5);
}

#[test]
fn rows_enumerate_every_frame_from_either_end() {
    let owned = grid();
    let g = owned.as_view();
    assert_eq!(g.rows().len(), 3);
    let rows: Vec<_> = g.rows().map(|r| r.as_slice().to_vec()).collect();
    assert_eq!(rows[2], [20, 21, 22, 23]);
    let back: Vec<_> = g.rows().rev().map(|r| r.as_slice()[0]).collect();
    assert_eq!(back, [20, 10, 0]);
    let mut rows = g.rows();
    assert_eq!(rows.next().unwrap().as_slice()[0], 0);
    assert_eq!(rows.next_back().unwrap().as_slice()[0], 20);
    assert_eq!(rows.len(), 1);
}

/// A slice of frames is the grid's rows over that range, whatever the axis's width.
#[test]
fn a_slice_of_frames_is_those_rows() {
    let owned = grid();
    let g = owned.as_view();
    let part = g.slice(1..);
    assert_eq!(part.frames(), frames(2));
    assert_eq!(part.as_slice(), &[10, 11, 12, 13, 20, 21, 22, 23]);
    assert_eq!(g.slice(..0).frames(), frames(0));
}

#[test]
#[should_panic(expected = "out of bounds")]
fn a_slice_past_the_last_frame_panics() {
    let owned = grid();
    let _ = owned.as_view().slice(2..4);
}
