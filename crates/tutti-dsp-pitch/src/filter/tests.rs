use super::*;
use tutti_dsp_fixtures::noise;

fn voiced(hz: f64, certainty: f64) -> PitchReading {
    PitchReading::Voiced {
        frequency: Hz::new(hz),
        certainty: Normalized::new(certainty).unwrap(),
    }
}

fn track_of(frequencies: &[f64]) -> Vec<PitchReading> {
    frequencies
        .iter()
        .enumerate()
        .map(|(i, &f)| {
            if f == 0.0 {
                PitchReading::Unvoiced
            } else {
                // A certainty of its own, so a reading that moves is told from one that was copied.
                voiced(f, 0.5 + 0.001 * i as f64)
            }
        })
        .collect()
}

fn filtered(window: usize, track: &[PitchReading]) -> Vec<PitchReading> {
    median_filter(FrameCount::new(window), Series::new(track))
}

/// A frame outside the first and last `window / 2` is the reading, of those within `window / 2`
/// of it, that has the median frequency: the oracle is the sorted middle, written out.
#[test]
fn each_frame_takes_the_median_of_its_window_whole() {
    let frequencies: Vec<f64> = noise(60, 5)
        .iter()
        .map(|v| {
            if *v < -0.7 {
                0.0
            } else {
                100.0 + 400.0 * v.abs()
            }
        })
        .collect();
    let track = track_of(&frequencies);
    for window in [2, 3, 4, 5, 7, 11] {
        let half = window / 2;
        let out = filtered(window, &track);
        assert_eq!(out.len(), track.len());
        for i in 0..track.len() {
            if i < half || i + half >= track.len() {
                assert_eq!(out[i], track[i], "window {window}, edge frame {i}");
                continue;
            }
            let mut keys: Vec<f64> = (i - half..=i + half).map(|j| frequencies[j]).collect();
            keys.sort_by(f64::total_cmp);
            let middle = keys[half];
            assert_eq!(
                out[i].frequency().map_or(0.0, Hz::get),
                middle,
                "window {window}, frame {i}"
            );
            assert!(
                track[i - half..=i + half].contains(&out[i]),
                "a reading is moved whole"
            );
        }
    }
}

/// A window of `w` removes an outlier run of fewer than `w / 2 + 1` frames and keeps a longer one.
#[test]
fn a_window_removes_a_lone_octave_error_and_a_group_shorter_than_half_of_it() {
    let one = track_of(&[220.0, 220.0, 220.0, 440.0, 220.0, 220.0, 220.0]);
    assert_eq!(filtered(3, &one)[3], one[2]);
    let two = track_of(&[220.0, 220.0, 220.0, 440.0, 440.0, 220.0, 220.0, 220.0]);
    // A window of 3 keeps a run of 2; a window of 5 removes it.
    assert_eq!(filtered(3, &two)[3].frequency(), Some(Hz::new(440.0)));
    let out = filtered(5, &two);
    assert_eq!(out[3].frequency(), Some(Hz::new(220.0)));
    assert_eq!(out[4].frequency(), Some(Hz::new(220.0)));
    // Three frames of 440 are the majority of a window of 5, and stay.
    let three = track_of(&[
        220.0, 220.0, 220.0, 440.0, 440.0, 440.0, 220.0, 220.0, 220.0,
    ]);
    assert_eq!(filtered(5, &three)[4].frequency(), Some(Hz::new(440.0)));
}

/// An unvoiced frame is 0 Hz: a lone voiced blip in silence is removed, and a lone gap in a note
/// is filled by its neighbour.
#[test]
fn unvoiced_frames_vote_as_zero_hertz() {
    let blip = track_of(&[0.0, 0.0, 300.0, 0.0, 0.0]);
    assert_eq!(filtered(3, &blip)[2], PitchReading::Unvoiced);
    let gap = track_of(&[300.0, 300.0, 0.0, 300.0, 300.0]);
    assert_eq!(filtered(3, &gap)[2], gap[1]);
}

/// A monotone track is its own median at every frame, so it is unchanged.
#[test]
fn a_rising_track_is_unchanged() {
    let rising = track_of(&(0..30).map(|i| 100.0 + 7.0 * i as f64).collect::<Vec<_>>());
    for window in [3, 5, 9] {
        assert_eq!(filtered(window, &rising), rising);
    }
}

/// A window of 0 or 1 frame, or one longer than the track, leaves it alone.
#[test]
fn a_window_that_does_nothing_returns_the_track() {
    let track = track_of(&[220.0, 440.0, 220.0, 440.0]);
    for window in [0, 1, 5, 100, 1 << 40, usize::MAX - 1, usize::MAX] {
        assert_eq!(filtered(window, &track), track, "window {window}");
    }
    assert_eq!(filtered(3, &[]), []);
}

/// An octave, up or down, costs `exp(-2 p)`: `ln 2 / ln 2^(1/3) - 1 = 2`.
#[test]
fn an_octave_jump_costs_exp_minus_two_penalty() {
    for penalty in [0.1, 0.5, 1.0] {
        for (from, to) in [(220.0, 440.0), (440.0, 220.0)] {
            let track = [voiced(from, 0.9), voiced(to, 0.8)];
            let out = penalize_jumps(Normalized::new(penalty).unwrap(), Series::new(&track));
            assert_eq!(out[0], track[0]);
            assert_eq!(out[1].frequency(), Some(Hz::new(to)));
            let want = 0.8 * (-2.0 * penalty).exp();
            assert!(
                (out[1].certainty().get() - want).abs() < 1e-12,
                "{from} to {to} at {penalty}: {} against {want}",
                out[1].certainty().get()
            );
        }
    }
}

/// Up to a major third either way costs nothing; past it the cost is `|ln r| / ln 2^(1/3) - 1`,
/// 1 at 800 cents and `ln 1.5 / ln 2^(1/3) - 1` at a fifth.
#[test]
fn a_jump_within_a_major_third_is_free_and_past_it_costs_by_the_log_ratio() {
    let penalty = Normalized::new(0.5).unwrap();
    let certainty_after = |ratio: f64| {
        let track = [voiced(200.0, 1.0), voiced(200.0 * ratio, 1.0)];
        penalize_jumps(penalty, Series::new(&track))[1]
            .certainty()
            .get()
    };
    let third = 2.0f64.powf(1.0 / 3.0);
    // The edge itself is a rounding step either way.
    assert!(certainty_after(third) > 1.0 - 1e-12);
    for ratio in [
        1.0,
        1.05,
        1.2,
        third * (1.0 - 1e-9),
        1.0 / third * (1.0 + 1e-9),
        0.9,
    ] {
        assert_eq!(certainty_after(ratio), 1.0, "ratio {ratio}");
    }
    let sixth = 2.0f64.powf(2.0 / 3.0);
    assert!((certainty_after(sixth) - (-0.5f64).exp()).abs() < 1e-12);
    assert!((certainty_after(1.0 / sixth) - (-0.5f64).exp()).abs() < 1e-12);
    let cost = 1.5f64.ln() / (2.0f64.ln() / 3.0) - 1.0;
    assert!((cost - 0.7549).abs() < 1e-3);
    assert!((certainty_after(1.5) - (-0.5 * cost).exp()).abs() < 1e-12);
}

/// The first frame, a frame after an unvoiced one and an unvoiced frame have no jump to judge; a
/// penalty of 0 changes nothing; the jump is from the frame before, not from the first.
#[test]
fn only_a_voiced_frame_after_a_voiced_one_is_judged() {
    let track = [
        voiced(220.0, 0.9),
        PitchReading::Unvoiced,
        voiced(880.0, 0.9),
        voiced(1760.0, 0.9),
    ];
    let out = penalize_jumps(Normalized::new(1.0).unwrap(), Series::new(&track));
    assert_eq!(&out[..3], &track[..3]);
    assert!((out[3].certainty().get() - 0.9 * (-2.0f64).exp()).abs() < 1e-12);
    let zero = penalize_jumps(
        Normalized::new(0.0).unwrap(),
        Series::new(&[voiced(100.0, 0.9), voiced(800.0, 0.9)]),
    );
    assert_eq!(zero[1], voiced(800.0, 0.9));
    assert_eq!(
        penalize_jumps(Normalized::new(1.0).unwrap(), Series::new(&[])),
        []
    );
}

/// A frame whose median is not a number keeps its own reading.
#[test]
fn a_frame_with_no_number_for_a_median_keeps_itself() {
    let nan = voiced(f64::NAN, 0.7);
    let track = [voiced(100.0, 0.9), nan, nan];
    let out = filtered(3, &track);
    assert_eq!(out[0], track[0]);
    assert!(out[1].frequency().unwrap().get().is_nan());
    assert_eq!(out[1].certainty(), nan.certainty());
}
