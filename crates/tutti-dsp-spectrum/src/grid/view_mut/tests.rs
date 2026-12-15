use super::*;
use crate::Coefficient;
use crate::grid::testing::{b, bins, f, frames, grid};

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
