use super::*;

/// With an odd count of maxima the threshold is half the middle score:
/// scores 12, 10, 2 have median 10, so the last beat is the one scoring 10.
#[test]
fn the_tail_threshold_is_half_the_median_of_an_odd_count_of_maxima() {
    let cumulative = [0.0, 12.0, 0.0, 10.0, 0.0, 2.0, 0.0];
    assert_eq!(last_beat(&cumulative), 3);
}

/// With an even count the median is the mean of the middle two: scores 2,
/// 10, 12, 4 have median (4 + 10) / 2 = 7, a threshold of 3.5, which the
/// last maximum (4) reaches. The upper middle score (10) would put it at 5.
#[test]
fn the_tail_threshold_is_half_the_mean_median_of_an_even_count_of_maxima() {
    let cumulative = [0.0, 2.0, 0.0, 10.0, 0.0, 12.0, 0.0, 4.0, 0.0];
    assert_eq!(last_beat(&cumulative), 7);
}

/// A period far past the curve sizes no table past the curve.
#[test]
fn tables_never_outgrow_the_curve() {
    let (lo, hi) = gap_bounds(1e12, 1000);
    assert!(hi <= 1000 && lo > hi, "{lo} {hi}");
    assert_eq!(kernel_half(1e11, 1000), 1000);
    assert_eq!(gap_bounds(20.0, 1000), (10, 40));
    assert_eq!(kernel_half(2.0, 1000), 6);
    // And a period too long for any gap tracks without a beat chain.
    let mut curve = vec![0.0f64; 1000];
    curve[10] = 1.0;
    assert!(track_beat_frames(&curve, 1e12, 100.0).len() <= 1);
}

/// A click train of period `period` frames from frame `phase`, `count` clicks, one frame each.
fn clicks(len: usize, phase: usize, period: usize) -> Vec<f64> {
    let mut v = vec![0.0; len];
    for at in (phase..len).step_by(period) {
        v[at] = 1.0;
    }
    v
}

/// A click train at a known tempo, ending on its last click, is tracked to its tempo and phase:
/// the beats are the clicks, frame for frame, whether the period given is the true one, a few
/// frames off or held tightly.
#[test]
fn a_click_train_gives_its_tempo_and_phase() {
    let (phase, period, count) = (17usize, 43usize, 20usize);
    let len = phase + period * (count - 1) + 1;
    let novelty = clicks(len, phase, period);
    let want: Vec<FrameIndex> = (0..count)
        .map(|k| FrameIndex::new(phase + k * period))
        .collect();
    for (given, tightness) in [(43.0, 100.0), (41.0, 100.0), (45.0, 400.0), (43.0, 1.0)] {
        let beats = track_beat_frames(&novelty, given, tightness);
        assert_eq!(beats, want, "period {given} tightness {tightness}");
    }
}

/// With silence after the last click the tempo and phase are still the train's: every gap is the
/// period and the first beat is the first click, up to the last two beats, where the end of the
/// curve is a candidate for the final beat (the chain ends on the curve's last frame, as the
/// final-candidate rule allows).
#[test]
fn a_click_train_with_trailing_silence_keeps_its_tempo_and_phase() {
    let (phase, period, len) = (17usize, 43usize, 900usize);
    let beats = track_beat_frames(&clicks(len, phase, period), 43.0, 100.0);
    let at: Vec<usize> = beats.iter().map(|b| b.get()).collect();
    assert_eq!(at[0], phase);
    let steady = &at[..at.len() - 2];
    assert!(steady.windows(2).all(|w| w[1] - w[0] == period), "{at:?}");
    assert!(
        at.len() >= 19
            && at
                .windows(2)
                .all(|w| w[1] - w[0] >= period - 2 && w[1] - w[0] <= period + 2),
        "{at:?}"
    );
}

/// The same train in `f32` and at another phase and period.
#[test]
fn a_click_train_in_f32_at_another_tempo() {
    let (phase, period, count) = (5usize, 28usize, 25usize);
    let len = phase + period * (count - 1) + 1;
    let novelty: Vec<f32> = clicks(len, phase, period)
        .iter()
        .map(|&v| v as f32)
        .collect();
    let beats = track_beat_frames(&novelty, 28.0, 100.0);
    let want: Vec<usize> = (0..count).map(|k| phase + k * period).collect();
    assert_eq!(beats.iter().map(|b| b.get()).collect::<Vec<_>>(), want);
}

/// A flat curve, an empty one and a period under two frames have no beats.
#[test]
fn no_structure_has_no_beats() {
    assert!(track_beat_frames(&[0.0f64; 200], 20.0, 100.0).is_empty());
    assert!(track_beat_frames::<f64>(&[], 20.0, 100.0).is_empty());
    assert!(track_beat_frames(&clicks(200, 3, 20), 1.0, 100.0).is_empty());
    assert!(track_beat_frames(&clicks(200, 3, 20), f64::NAN, 100.0).is_empty());
}
