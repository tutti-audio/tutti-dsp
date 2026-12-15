use super::*;
use crate::PitchClass;
use crate::grid::testing::{b, bins, f, frames, grid};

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
    assert_eq!(doubled[(f(2), b(3))], 46.0);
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
    assert_eq!(g[(f(3), b(3))], 33);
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

/// A shape whose value count overflows `usize` is refused, where an unchecked product would wrap
/// in a release build and allocate the wrong size.
#[test]
#[should_panic(expected = "frames * columns fits in a usize")]
fn filled_refuses_a_shape_whose_product_overflows() {
    let _ = Grid::filled(0u8, frames(usize::MAX), bins(2));
}

/// A grid is indexed by `(frame, column)` as a slice is by a number: a value out of range on its
/// own axis panics, though its flat offset is inside the data.
#[test]
fn a_grid_is_indexed_by_a_frame_and_a_column() {
    let mut g = grid();
    assert_eq!(g[(f(2), b(3))], 23);
    g[(f(1), b(2))] = 99;
    assert_eq!(g.as_slice()[6], 99);
    let caught = std::panic::catch_unwind(|| grid()[(f(1), b(4))]);
    assert!(caught.is_err(), "bin 4 of 4 is not frame 2's first value");
    let caught = std::panic::catch_unwind(|| {
        let mut g = grid();
        g[(f(3), b(0))] = 0;
    });
    assert!(caught.is_err());
}

/// `for row in &grid` walks the frames, and `for row in &mut grid` writes them.
#[test]
fn a_grid_walks_its_frames_in_a_for_loop() {
    let mut g = grid();
    let firsts: Vec<i32> = (&g).into_iter().map(|row| row.as_slice()[0]).collect();
    assert_eq!(firsts, [0, 10, 20]);
    for (n, mut row) in (&mut g).into_iter().enumerate() {
        row.fill(n as i32);
    }
    assert_eq!(g.as_slice(), &[0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]);
}

/// Equal grids hash equal, so a grid can key a map.
#[test]
fn equal_grids_hash_equal() {
    use std::hash::{BuildHasher, RandomState};
    let state = RandomState::new();
    let (a, c) = (grid(), grid());
    assert_eq!(state.hash_one(&a), state.hash_one(&c));
    let mut d = grid();
    d[(f(0), b(0))] = -1;
    assert_ne!(state.hash_one(&a), state.hash_one(&d));
}
