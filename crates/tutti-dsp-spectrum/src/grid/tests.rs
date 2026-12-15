use super::*;
use crate::{Bin, Coefficient, PitchClass};
use tutti_units::Samples;

fn frames(n: usize) -> FrameCount {
    FrameCount::new(n)
}

fn bins(n: usize) -> ColumnCount<Bin> {
    ColumnCount::new(n)
}

fn f(n: usize) -> FrameIndex {
    FrameIndex::new(n)
}

fn b(n: usize) -> ColumnIndex<Bin> {
    ColumnIndex::new(n)
}

fn grid() -> Grid<i32> {
    // 3 frames x 4 bins, values encode (frame, bin) as frame*10 + bin.
    let data = (0..3)
        .flat_map(|f| (0..4).map(move |b| f * 10 + b))
        .collect();
    Grid::new(data, bins(4)).unwrap()
}

#[test]
fn counts_enumerate_their_indices() {
    assert_eq!(
        frames(3).indices().collect::<Vec<_>>(),
        vec![f(0), f(1), f(2)]
    );
    assert_eq!(bins(0).indices().count(), 0);
    assert_eq!(
        bins(3).indices().rev().collect::<Vec<_>>(),
        [b(2), b(1), b(0)]
    );
}

/// The invariant private fields exist to hold.
#[test]
fn a_length_that_disagrees_with_the_shape_is_rejected() {
    assert_eq!(
        Grid::with_frames(vec![0u8; 10], frames(3), bins(4)),
        Err(GridError::Shape {
            len: 10,
            frames: 3,
            columns: 4,
        })
    );
    assert!(Grid::with_frames(vec![0u8; 12], frames(3), bins(4)).is_ok());
    assert!(Grid::<u8>::with_frames(Vec::new(), frames(0), bins(4)).is_ok());
}

/// A length that is not whole frames is refused by `new`, which reads the frames from it, and
/// nothing is truncated.
#[test]
fn a_partial_frame_is_rejected_and_the_frames_are_read_from_the_length() {
    assert_eq!(
        Grid::new(vec![0u8; 10], bins(4)),
        Err(GridError::PartialFrame {
            len: 10,
            columns: 4
        })
    );
    assert_eq!(
        Grid::new(vec![0u8; 12], bins(4)).unwrap().frames(),
        frames(3)
    );
    assert_eq!(
        Grid::<u8>::new(Vec::new(), bins(4)).unwrap().frames(),
        frames(0)
    );
    // No columns hold no values, and any values at all are not whole frames of none.
    assert_eq!(
        Grid::<u8>::new(Vec::new(), bins(0)).unwrap().frames(),
        frames(0)
    );
    assert_eq!(
        Grid::new(vec![0u8; 3], bins(0)),
        Err(GridError::PartialFrame { len: 3, columns: 0 })
    );
}

#[test]
fn indexing_is_row_major_by_frame_then_bin() {
    let g = grid();
    assert_eq!(*g.at(f(0), b(0)), 0);
    assert_eq!(*g.at(f(2), b(3)), 23);
    assert_eq!(g.row(f(1)).as_slice(), &[10, 11, 12, 13]);
    // Flat layout is part of the contract: consumers index it directly.
    assert_eq!(g.as_slice()[4 + 2], 12);
}

#[test]
fn get_bounds_checks_both_axes_independently() {
    let g = grid();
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
    let g = grid();
    let _ = g.at(f(1), b(4));
}

#[test]
#[should_panic(expected = "outside 3x4")]
fn at_panics_on_a_frame_past_the_end() {
    let g = grid();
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
    let g = grid();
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

#[test]
fn mutation_goes_through_the_same_coordinates() {
    let mut g = grid();
    *g.get_mut(f(1), b(2)).unwrap() = 99;
    assert_eq!(*g.at(f(1), b(2)), 99);
    assert!(g.get_mut(f(1), b(4)).is_none());
    assert!(g.get_mut(f(3), b(0)).is_none());

    g.row_mut(f(0)).fill(7);
    assert_eq!(g.row(f(0)).as_slice(), &[7, 7, 7, 7]);
}

/// The writable rows are disjoint, in order, and walk from either end.
#[test]
fn writable_rows_are_each_frame_once() {
    let mut g = grid();
    for (n, mut row) in g.rows_mut().enumerate() {
        row.fill(n as i32);
    }
    assert_eq!(g.as_slice(), &[0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]);
    let mut view = g.as_view_mut();
    let mut rows = view.rows_mut();
    rows.next_back().unwrap().fill(9);
    assert_eq!(rows.len(), 2);
    assert_eq!(&g.as_slice()[8..], &[9; 4]);
}

#[test]
fn shape_agreement_is_checkable_before_elementwise_work() {
    let g = grid();
    let same = Grid::filled(0i32, frames(3), bins(4));
    let different = Grid::filled(0i32, frames(4), bins(3));

    assert!(g.has_same_shape(&same));
    assert!(
        !g.has_same_shape(&different),
        "same length, different shape"
    );
    assert!(g.as_view().has_same_shape(same.as_view()));
}

/// A map keeps the shape, and its values are the function of each, in order.
#[test]
fn a_map_keeps_the_shape() {
    let g = grid();
    let doubled = g.map(|&v| f64::from(v) * 2.0);
    assert!(g.has_same_shape(&doubled));
    assert_eq!(*doubled.at(f(2), b(3)), 46.0);
}

/// A frame appended must be as wide as the grid; the grid is unchanged by a refusal.
#[test]
fn a_pushed_row_must_have_the_grids_width() {
    let mut g = grid();
    assert_eq!(
        g.push_row(Spectrum::new(&[1, 2, 3])),
        Err(GridError::Width {
            axis: "bin",
            expected: 4,
            found: 3
        })
    );
    assert_eq!(g.frames(), frames(3));
    g.push_row(Spectrum::new(&[30, 31, 32, 33])).unwrap();
    assert_eq!(g.frames(), frames(4));
    assert_eq!(*g.at(f(3), b(3)), 33);
}

/// A slice of frames is the grid's rows over that range, whatever the axis's width.
#[test]
fn a_slice_of_frames_is_those_rows() {
    let g = grid();
    let part = g.as_view().slice(1..);
    assert_eq!(part.frames(), frames(2));
    assert_eq!(part.as_slice(), &[10, 11, 12, 13, 20, 21, 22, 23]);
    assert_eq!(g.as_view().slice(..0).frames(), frames(0));
}

#[test]
#[should_panic(expected = "out of bounds")]
fn a_slice_past_the_last_frame_panics() {
    let _ = grid().as_view().slice(2..4);
}

/// A view borrows what a grid owns and reads the same values; a writable view writes the owner's.
#[test]
fn views_borrow_the_values_of_the_owner() {
    let mut g = grid();
    {
        let mut view = g.as_view_mut();
        assert_eq!((view.frames(), view.columns()), (frames(3), bins(4)));
        *view.get_mut(f(0), b(0)).unwrap() = -1;
        view.row_mut(f(2)).fill(5);
        view.reborrow().as_mut_slice()[4] = 4;
        assert_eq!(view.as_view().as_slice()[0], -1);
    }
    assert_eq!(g.as_slice(), &[-1, 1, 2, 3, 4, 11, 12, 13, 5, 5, 5, 5]);
    let data = [1, 2, 3, 4, 5, 6];
    let view = GridView::<_, Coefficient>::new(&data, ColumnCount::new(3)).unwrap();
    assert_eq!(view.frames(), frames(2));
    assert!(GridView::with_frames(&data, frames(2), ColumnCount::<Coefficient>::new(2)).is_err());
}

/// A chroma grid's width is the type's: twelve columns, or the grid is refused. A count of
/// another width cannot be made, and data that is not whole frames of twelve is refused.
#[test]
fn a_chroma_grid_is_twelve_columns_wide_or_it_is_refused() {
    let twelve = ColumnCount::<PitchClass>::TWELVE;
    assert!(Grid::<f64, PitchClass>::new(vec![0.0; 24], twelve).is_ok());
    assert_eq!(
        Grid::<f64, PitchClass>::new(vec![0.0; 25], twelve),
        Err(GridError::PartialFrame {
            len: 25,
            columns: 12
        })
    );
    assert_eq!(
        ColumnCount::<PitchClass>::try_new(11),
        Err(GridError::Width {
            axis: "pitch class",
            expected: 12,
            found: 11
        })
    );
    let chroma = Grid::<f64, PitchClass>::filled(0.0, frames(2), twelve);
    assert_eq!(chroma.row(f(1)).len(), twelve);
    assert_eq!(chroma.rows().map(|row| row.len().get()).sum::<usize>(), 24);
}

/// Frames of 4 every 2 over 9 samples: (9 - 4) / 2 + 1 = 3. Under one window none fit, and a zero
/// window or hop fits none rather than dividing by zero.
#[test]
fn whole_frames_fit_by_the_closed_form_and_a_zero_window_or_hop_fits_none() {
    let fit = |len, window, hop| {
        FrameCount::fitting(Samples::new(len), Samples::new(window), Samples::new(hop))
    };
    assert_eq!(fit(9, 4, 2), frames(3));
    assert_eq!(fit(3, 4, 2), frames(0));
    assert_eq!(fit(9, 4, 0), frames(0));
    assert_eq!(fit(9, 0, 2), frames(0));
    assert_eq!(fit(4, 4, 2), frames(1), "a signal of exactly one window");
}
