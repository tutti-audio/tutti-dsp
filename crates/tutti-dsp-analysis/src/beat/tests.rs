use super::*;
use tutti_spectrum::Series;

/// The backtrace starts at the largest cumulative score, and at the earliest of equal ones: a
/// chain that goes on at one period a step adds nothing after the last click.
#[test]
fn the_backtrace_starts_at_the_earliest_largest_cumulative_score() {
    assert_eq!(last_beat(&[0.0, 12.0, 0.0, 10.0, 0.0, 2.0, 0.0]), 1);
    assert_eq!(last_beat(&[0.0, 2.0, 5.0, 10.0, 10.0, 10.0, 9.0]), 3);
    assert_eq!(last_beat(&[1.0, 1.0, 1.0]), 0);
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
    assert!(
        track_beat_frames(Series::new(&curve), 1e12, 100.0)
            .unwrap()
            .len()
            <= 1
    );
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
/// frames off or kept tight.
#[test]
fn a_click_train_gives_its_tempo_and_phase() {
    let (phase, period, count) = (17usize, 43usize, 20usize);
    let len = phase + period * (count - 1) + 1;
    let novelty = clicks(len, phase, period);
    let want: Vec<FrameIndex> = (0..count)
        .map(|k| FrameIndex::new(phase + k * period))
        .collect();
    for (given, tightness) in [(43.0, 100.0), (41.0, 100.0), (45.0, 400.0), (43.0, 1.0)] {
        let beats = track_beat_frames(Series::new(&novelty), given, tightness).unwrap();
        assert_eq!(beats, want, "period {given} tightness {tightness}");
    }
}

/// With any length of silence after the last click, from none to several periods, every click is
/// returned on its frame and nothing else: the tail of less than a period (where the old rule took
/// the curve's last frame, returning the click at 834 as 833 and dropping the one at 877), exactly
/// one period, and longer. The train has `count` clicks and is padded with zeros. The tempo given is the train's, a few frames off, and a loose and a tight
/// penalty.
#[test]
fn a_click_train_with_any_silence_after_it_returns_every_click_on_its_frame() {
    let (phase, period, count) = (17usize, 43usize, 20usize);
    let want: Vec<FrameIndex> = (0..count)
        .map(|k| FrameIndex::new(phase + k * period))
        .collect();
    let last = phase + (count - 1) * period;
    for (given, tightness) in [(43.0, 100.0), (42.0, 100.0), (44.0, 400.0), (43.0, 10.0)] {
        for tail in 0..=3 * period + 5 {
            let mut novelty = clicks(last + 1, phase, period);
            novelty.resize(last + 1 + tail, 0.0);
            let beats = track_beat_frames(Series::new(&novelty), given, tightness).unwrap();
            assert_eq!(
                beats, want,
                "period {given} tightness {tightness} tail {tail}"
            );
        }
    }
}

/// The failing case itself: 900 frames, clicks every 43 from 17, the last at 877 with 22 frames
/// after it.
#[test]
fn the_last_two_clicks_of_the_padded_train_are_834_and_877() {
    let beats = track_beat_frames(Series::new(&clicks(900, 17, 43)), 43.0, 100.0).unwrap();
    let at: Vec<usize> = beats.iter().map(|b| b.get()).collect();
    assert_eq!(&at[at.len() - 2..], [834, 877]);
    assert_eq!(at.len(), 21);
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
    let beats = track_beat_frames(Series::new(&novelty), 28.0, 100.0).unwrap();
    let want: Vec<usize> = (0..count).map(|k| phase + k * period).collect();
    assert_eq!(beats.iter().map(|b| b.get()).collect::<Vec<_>>(), want);
}

/// A flat curve and an empty one have no beats.
#[test]
fn no_structure_has_no_beats() {
    assert!(
        track_beat_frames(Series::new(&[0.0f64; 200]), 20.0, 100.0)
            .unwrap()
            .is_empty()
    );
    assert!(
        track_beat_frames::<f64>(Series::new(&[]), 20.0, 100.0)
            .unwrap()
            .is_empty()
    );
}

/// A period that is not finite or is under two frames, and a tightness that is not finite or is
/// negative, are refused by name and not read as "no beats"; a tightness of 0 turns the period off.
#[test]
fn a_period_or_tightness_that_is_no_value_is_refused_by_name() {
    let curve = clicks(200, 3, 20);
    for period in [1.0, 1.99, f64::NAN, f64::INFINITY, -20.0] {
        let got = track_beat_frames(Series::new(&curve), period, 100.0);
        assert!(matches!(got, Err(BeatError::Period(p)) if p.to_bits() == period.to_bits()));
    }
    for tightness in [-1.0, f64::NAN, f64::INFINITY] {
        let got = track_beat_frames(Series::new(&curve), 20.0, tightness);
        assert!(matches!(got, Err(BeatError::Tightness(t)) if t.to_bits() == tightness.to_bits()));
    }
    assert!(track_beat_frames(Series::new(&curve), 2.0, 0.0).is_ok());
}
