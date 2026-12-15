use super::*;

#[test]
fn a_frame_index_and_count_read_back_what_they_were_made_with() {
    assert_eq!(FrameIndex::new(7).get(), 7);
    assert_eq!(FrameCount::new(3).get(), 3);
    assert_eq!(FrameCount::new(2).to_string(), "2");
}

#[test]
fn frame_counts_enumerate_their_indices() {
    assert_eq!(
        FrameCount::new(3).indices().collect::<Vec<_>>(),
        vec![FrameIndex::new(0), FrameIndex::new(1), FrameIndex::new(2)]
    );
    assert_eq!(
        FrameCount::new(4).indices().next_back(),
        Some(FrameIndex::new(3))
    );
}

/// Frames of 4 every 2 over 9 samples: (9 - 4) / 2 + 1 = 3. Under one window none fit, and a zero
/// window or hop fits none rather than dividing by zero.
#[test]
fn whole_frames_fit_by_the_closed_form_and_a_zero_window_or_hop_fits_none() {
    let fit = |len, window, hop| {
        FrameCount::fitting(Samples::new(len), Samples::new(window), Samples::new(hop))
    };
    assert_eq!(fit(9, 4, 2), FrameCount::new(3));
    assert_eq!(fit(3, 4, 2), FrameCount::new(0));
    assert_eq!(fit(9, 4, 0), FrameCount::new(0));
    assert_eq!(fit(9, 0, 2), FrameCount::new(0));
    assert_eq!(
        fit(4, 4, 2),
        FrameCount::new(1),
        "a signal of exactly one window"
    );
}
