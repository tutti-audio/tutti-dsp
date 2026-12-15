use super::*;
use crate::{Band, Bin, Coefficient};

fn c<A: Axis>(n: usize) -> ColumnIndex<A> {
    ColumnIndex::new(n)
}

#[test]
fn a_frame_reads_its_columns_by_typed_index() {
    let data = [10, 20, 30];
    let frame = Spectrum::<_, Bin>::new(&data);
    assert_eq!(frame.len(), ColumnCount::new(3));
    assert_eq!(frame[c(1)], 20);
    assert_eq!(frame.get(c(2)), Some(&30));
    assert_eq!(frame.get(c(3)), None);
    assert!(!frame.is_empty());
    assert!(Spectrum::<u8, Band>::new(&[]).is_empty());
}

#[test]
#[should_panic(expected = "index out of bounds")]
fn indexing_past_the_last_column_panics() {
    let data = [1];
    let _ = Spectrum::<_, Bin>::new(&data)[c(1)];
}

#[test]
fn iteration_pairs_each_value_with_its_column() {
    let data = [5, 6, 7];
    let frame = Spectrum::<_, Bin>::new(&data);
    assert_eq!(frame.iter().sum::<i32>(), 18);
    let pairs: Vec<_> = frame
        .enumerate()
        .map(|(column, &v)| (column.get(), v))
        .collect();
    assert_eq!(pairs, [(0, 5), (1, 6), (2, 7)]);
    assert_eq!(
        frame.enumerate().next_back().map(|(column, _)| column),
        Some(c(2))
    );
    assert_eq!(frame.into_iter().count(), 3);
}

/// A part of a frame of an open axis is a frame of it: a band of a spectrum.
#[test]
fn a_slice_of_an_open_axis_is_a_frame_of_it() {
    let data = [0, 1, 2, 3, 4, 5];
    let frame = Spectrum::<_, Coefficient>::new(&data);
    assert_eq!(frame.slice(2..5).as_slice(), &[2, 3, 4]);
    assert_eq!(frame.slice(..).len().get(), 6);
    assert!(frame.slice(3..3).is_empty());
}

#[test]
#[should_panic(expected = "out of bounds")]
fn a_slice_past_the_end_panics() {
    let data = [0, 1];
    let _ = Spectrum::<_, Bin>::new(&data).slice(1..3);
}

/// The twelve pitch classes are one frame of twelve; a slice of another length is refused.
#[test]
fn a_pitch_class_frame_is_twelve_or_it_is_refused() {
    let classes = [0.5f64; 12];
    assert_eq!(Spectrum::of_classes(&classes).len(), ColumnCount::TWELVE);
    assert!(Spectrum::<f64, PitchClass>::try_new(&classes).is_ok());
    assert_eq!(
        Spectrum::<f64, PitchClass>::try_new(&classes[..7]),
        Err(GridError::Width {
            axis: "pitch class",
            expected: 12,
            found: 7
        })
    );
    // An open axis takes any length through `try_new` too.
    assert!(Spectrum::<f64, Bin>::try_new(&classes[..7]).is_ok());
    let mut out = [0.0f64; 12];
    assert!(SpectrumMut::<f64, PitchClass>::try_new(&mut out[..3]).is_err());
    assert_eq!(SpectrumMut::of_classes(&mut out).len(), ColumnCount::TWELVE);
}

#[test]
fn a_writable_frame_writes_through_its_indices() {
    let mut data = [0, 0, 0, 0];
    let mut frame = SpectrumMut::<_, Bin>::new(&mut data);
    frame[c(1)] = 4;
    *frame.get_mut(c(2)).unwrap() = 5;
    assert!(frame.get_mut(c(4)).is_none());
    for v in frame.iter_mut() {
        *v += 1;
    }
    assert_eq!(frame.as_spectrum().as_slice(), &[1, 5, 6, 1]);
    assert_eq!(frame[c(1)], 5);
    assert_eq!(frame.len().get(), 4);
    {
        let mut again = frame.reborrow();
        again.as_mut_slice()[0] = 9;
    }
    frame.fill(2);
    assert_eq!(data, [2; 4]);
}

/// A copy of another width copies nothing.
#[test]
fn a_copy_must_have_the_frames_width() {
    let mut data = [0; 3];
    let mut frame = SpectrumMut::<_, Bin>::new(&mut data);
    let short = [1, 2];
    assert_eq!(
        frame.copy_from(Spectrum::new(&short)),
        Err(GridError::Width {
            axis: "bin",
            expected: 3,
            found: 2
        })
    );
    assert_eq!(frame.as_spectrum().as_slice(), &[0, 0, 0]);
    let long = [7, 8, 9];
    frame.copy_from(Spectrum::new(&long)).unwrap();
    assert_eq!(data, [7, 8, 9]);
}
