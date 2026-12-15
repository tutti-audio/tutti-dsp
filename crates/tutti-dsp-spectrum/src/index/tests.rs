use super::*;
use crate::{Band, Coefficient};

#[test]
fn an_index_and_a_count_read_back_what_they_were_made_with() {
    assert_eq!(FrameIndex::new(7).get(), 7);
    assert_eq!(FrameCount::new(3).get(), 3);
    assert_eq!(ColumnIndex::<Bin>::new(9).get(), 9);
    assert_eq!(ColumnCount::<Band>::new(40).get(), 40);
    assert_eq!(ColumnCount::<Coefficient>::default(), ColumnCount::ZERO);
    assert_eq!(FrameCount::new(2).to_string(), "2");
    assert_eq!(ColumnIndex::<Bin>::new(5).to_string(), "5");
}

/// The bins of a real transform of `n` samples are `n / 2 + 1`: the even sizes include Nyquist,
/// the odd ones stop short of it, and no samples have no bins.
#[test]
fn a_real_transform_has_half_its_size_plus_one_bins() {
    let bins = |n| ColumnCount::of_real_dft(Samples::new(n)).get();
    assert_eq!(bins(2048), 1025);
    assert_eq!(bins(2), 2);
    assert_eq!(bins(1), 1);
    assert_eq!(bins(7), 4);
    assert_eq!(bins(0), 0);
}

/// Only the axis that fixes its width refuses another: the count of twelve pitch classes cannot
/// be anything else, and the counts of the open axes take any.
#[test]
fn only_a_fixed_axis_refuses_a_width() {
    assert_eq!(
        ColumnCount::<PitchClass>::try_new(12),
        Ok(ColumnCount::TWELVE)
    );
    assert!(ColumnCount::<PitchClass>::try_new(13).is_err());
    assert!(ColumnCount::<PitchClass>::try_new(0).is_err());
    assert_eq!(ColumnCount::<Bin>::try_new(0), Ok(ColumnCount::ZERO));
    assert_eq!(
        ColumnCount::<Band>::try_new(1_000_000).unwrap().get(),
        1_000_000
    );
}

#[test]
fn indices_run_from_zero_to_the_count_from_either_end() {
    let count = ColumnCount::<Coefficient>::new(3);
    let gets: Vec<usize> = count.indices().map(ColumnIndex::get).collect();
    assert_eq!(gets, [0, 1, 2]);
    assert_eq!(count.indices().len(), 3);
    assert_eq!(
        FrameCount::new(4).indices().next_back(),
        Some(FrameIndex::new(3))
    );
}
