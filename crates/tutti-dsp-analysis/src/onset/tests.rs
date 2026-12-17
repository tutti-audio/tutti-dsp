use super::*;
use crate::spectral_flux;
use tutti_spectrum::{Bin, Complex, Spectrum};
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

fn onset(frame: usize, strength: f64) -> Onset {
    Onset {
        frame: FrameIndex::new(frame),
        strength: Normalized::new(strength).unwrap(),
    }
}

fn sigmas(k: f64) -> Sigmas {
    Sigmas::new(k).unwrap()
}

fn frames(onsets: &[Onset]) -> Vec<usize> {
    onsets.iter().map(|o| o.frame.get()).collect()
}

/// Four peaks on 40 frames: 4 at frames 5 and 15, 1 at 25 and 35. By hand: sum 10, mean 0.25, sum
/// of squares 34, variance `34 / 40 - 0.25^2 = 0.7875`, sigma 0.88741. The peaks of 1 stand
/// `0.75 / sigma = 0.8452` sigmas above the mean, the peaks of 4 `3.75 / sigma = 4.2258`.
fn four_peaks() -> Vec<f64> {
    let mut v = vec![0.0; 40];
    v[5] = 4.0;
    v[15] = 4.0;
    v[25] = 1.0;
    v[35] = 1.0;
    v
}

/// The threshold is `mean + k sigma`: a multiplier under 0.8452 keeps the peaks of 1, one over it
/// drops them, and one over 4.2258 drops the rest.
#[test]
fn the_threshold_is_the_mean_plus_k_sigma() {
    let curve = four_peaks();
    let pick = |k| frames(&pick_onsets(Series::new(&curve), sigmas(k)).unwrap());
    assert_eq!(pick(0.0), [5, 15, 25, 35]);
    assert_eq!(pick(0.84), [5, 15, 25, 35]);
    assert_eq!(pick(0.85), [5, 15]);
    assert_eq!(pick(4.22), [5, 15]);
    assert_eq!(pick(4.23), Vec::<usize>::new());
}

/// A shift of the curve shifts the mean and not the spread, so the picks stay; a gain scales both,
/// so they stay too.
#[test]
fn the_picks_follow_the_curves_own_level_and_spread() {
    let curve = four_peaks();
    let want = frames(&pick_onsets(Series::new(&curve), sigmas(0.85)).unwrap());
    let changed: Vec<f64> = curve.iter().map(|v| 7.0 * v + 100.0).collect();
    assert_eq!(
        frames(&pick_onsets(Series::new(&changed), sigmas(0.85)).unwrap()),
        want
    );
}

/// The strength is the peak's value over the curve's largest.
#[test]
fn the_strength_is_the_value_over_the_largest() {
    let onsets = pick_onsets(Series::new(&four_peaks()), sigmas(0.0)).unwrap();
    let strengths: Vec<f64> = onsets.iter().map(|o| o.strength.get()).collect();
    assert_eq!(strengths, [1.0, 1.0, 0.25, 0.25]);
}

/// The first and the last frame are never peaks, a plateau reports its first frame, and a flat or
/// short curve has no onsets.
#[test]
fn the_ends_a_plateau_and_a_flat_curve() {
    let mut curve = vec![0.0f64; 20];
    curve[0] = 9.0;
    curve[19] = 9.0;
    curve[8] = 3.0;
    curve[9] = 3.0;
    let onsets = pick_onsets(Series::new(&curve), sigmas(0.0)).unwrap();
    assert_eq!(frames(&onsets), [8]);
    assert!(
        pick_onsets(Series::new(&[2.0f64; 30]), sigmas(0.0))
            .unwrap()
            .is_empty()
    );
    assert!(
        pick_onsets(Series::new(&[0.0f64, 5.0]), sigmas(0.0))
            .unwrap()
            .is_empty()
    );
    assert!(
        pick_onsets(Series::<f64>::new(&[]), sigmas(0.0))
            .unwrap()
            .is_empty()
    );
}

/// An offline decode names a non-finite value.
#[test]
fn a_non_finite_curve_is_a_named_error() {
    let mut curve = four_peaks();
    curve[12] = f64::NAN;
    curve[20] = f64::INFINITY;
    assert_eq!(
        pick_onsets(Series::new(&curve), sigmas(1.0)),
        Err(OnsetError::NonFinite {
            frame: FrameIndex::new(12)
        })
    );
}

/// A multiplier is finite and not negative; none clamps.
#[test]
fn a_multiplier_is_finite_and_not_negative() {
    check_range_contract(&RangeContract {
        new: Sigmas::new,
        get: Sigmas::get,
        valid: &[0.0, 0.85, 4.0, f64::MAX],
        invalid: &[
            -0.5,
            -f64::MIN_POSITIVE,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ],
    });
}

/// Of a close pair the stronger stays, the earlier on a tie; a pair at the gap is not close.
#[test]
fn the_stronger_of_a_close_pair_stays() {
    let gap = FrameCount::new(5);
    let run = |mut v: Vec<Onset>| {
        suppress_close_onsets(gap, &mut v);
        v
    };
    assert_eq!(run(vec![onset(10, 0.5), onset(12, 0.9)]), [onset(12, 0.9)]);
    assert_eq!(run(vec![onset(10, 0.9), onset(12, 0.5)]), [onset(10, 0.9)]);
    assert_eq!(run(vec![onset(10, 0.5), onset(12, 0.5)]), [onset(10, 0.5)]);
    assert_eq!(
        run(vec![onset(10, 0.5), onset(15, 0.5)]),
        [onset(10, 0.5), onset(15, 0.5)]
    );
    // A chain: 10 is replaced by 12, which then drops 16 (4 away) and is left beside 20.
    assert_eq!(
        run(vec![
            onset(10, 0.2),
            onset(12, 0.6),
            onset(16, 0.4),
            onset(20, 0.3)
        ]),
        [onset(12, 0.6), onset(20, 0.3)]
    );
}

/// The kept onsets are all at least the gap apart, the strongest of the list is kept, and an
/// unsorted list reads the same distances.
#[test]
fn the_kept_onsets_are_a_gap_apart() {
    let mut x = 12345u64;
    let mut next = move || {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (x >> 33) as usize
    };
    for gap in [2usize, 5, 9] {
        let mut onsets: Vec<Onset> = (0..60)
            .map(|i| onset(i * 3 + next() % 3, (next() % 1000) as f64 / 1000.0))
            .collect();
        let strongest = onsets
            .iter()
            .map(|o| o.strength.get())
            .fold(0.0f64, f64::max);
        suppress_close_onsets(FrameCount::new(gap), &mut onsets);
        assert!(onsets.iter().any(|o| o.strength.get() == strongest));
        for pair in onsets.windows(2) {
            assert!(
                pair[1].frame.get() - pair[0].frame.get() >= gap,
                "{gap}: {pair:?}"
            );
        }
    }
    let mut backwards = vec![onset(12, 0.9), onset(10, 0.5)];
    suppress_close_onsets(FrameCount::new(5), &mut backwards);
    assert_eq!(backwards, [onset(12, 0.9)]);
}

/// `3 W / 4 - hop / 2`: `W / 2` at a half-window hop, and zero when the hop is so long that the
/// subtraction would pass zero.
#[test]
fn the_lag_is_three_quarters_of_a_window_less_half_a_hop() {
    assert_eq!(
        onset_lag(Samples::new(1024), Samples::new(512)),
        Samples::new(512)
    );
    assert_eq!(
        onset_lag(Samples::new(2048), Samples::new(512)),
        Samples::new(1280)
    );
    assert_eq!(onset_lag(Samples::new(8), Samples::new(100)), Samples::ZERO);
}

/// A click at a known sample, framed by a Hann window every `hop`: each frame's magnitude is the
/// window's value where the click falls, so [`spectral_flux`] of the frames is the rise of the
/// Hann window between frames. The picked frame plus [`onset_lag`] lands within half a hop of the
/// click, at every click position.
#[test]
fn the_picked_frame_plus_the_lag_lands_on_the_click() {
    let (window, hop) = (1024usize, 256usize);
    let hann =
        |n: f64| 0.5 * (1.0 - <f64 as Real>::cos(core::f64::consts::TAU * n / window as f64));
    let frame_count = 40;
    for click in (5000..5000 + hop).step_by(16) {
        let magnitude = |frame: usize| {
            let at = click as f64 - (frame * hop) as f64;
            if (0.0..window as f64).contains(&at) {
                hann(at)
            } else {
                0.0
            }
        };
        let mut novelty = vec![0.0f64; frame_count];
        for (i, slot) in novelty.iter_mut().enumerate().skip(1) {
            let previous = [magnitude(i - 1)];
            let current = [Complex::new(magnitude(i), 0.0)];
            *slot = spectral_flux(
                Spectrum::<f64, Bin>::new(&previous),
                Spectrum::new(&current),
            )
            .unwrap();
        }
        let onsets = pick_onsets(Series::new(&novelty), sigmas(1.0)).unwrap();
        let strongest = onsets
            .iter()
            .max_by(|a, b| a.strength.get().total_cmp(&b.strength.get()))
            .unwrap();
        let marked =
            strongest.frame.get() * hop + onset_lag(Samples::new(window), Samples::new(hop)).get();
        assert!(
            marked.abs_diff(click) <= hop / 2,
            "click {click}: marked {marked}"
        );
    }
}

/// A peak that equals the threshold is not above it: `[0, 2, 0, 2]` has mean 1 and sigma 1, so at
/// `k = 1` the threshold is exactly 2, and at `k = 0.99` it is under it.
#[test]
fn a_peak_at_the_threshold_is_not_picked() {
    let curve = [0.0f64, 2.0, 0.0, 2.0];
    assert!(
        pick_onsets(Series::new(&curve), sigmas(1.0))
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        frames(&pick_onsets(Series::new(&curve), sigmas(0.99)).unwrap()),
        [1]
    );
}
