use core::f64::consts::PI;

use tutti_test_support::range_contract::{RangeContract, check_range_contract};

use super::*;

const RATE: SampleRate = SampleRate::HZ_48000;

fn threshold(raw: f64) -> TransientThreshold {
    TransientThreshold::new(Amplitude::new(raw).unwrap()).unwrap()
}

fn time(raw: f64) -> TransientTime {
    TransientTime::new(Seconds::new(raw)).unwrap()
}

fn controls(min_gap: f64) -> TransientDetectorControls {
    TransientDetectorControls {
        min_gap: Seconds::new(min_gap),
        ..TransientDetectorControls::default()
    }
}

fn detector<F: Float>(controls: &TransientDetectorControls) -> TransientDetector<F> {
    TransientDetector::new(RATE, controls).unwrap()
}

/// Every detection of `signal` as (the frame that confirmed it, the position it reports).
fn detections<F: Float>(
    d: &mut TransientDetector<F>,
    signal: impl IntoIterator<Item = f64>,
) -> Vec<(usize, usize)> {
    signal
        .into_iter()
        .enumerate()
        .filter_map(|(n, x)| d.push(F::from_design(x)).map(|p| (n, p.get())))
        .collect()
}

/// `0` before `start` and `level` from it to `end`.
fn burst(frames: usize, start: usize, end: usize, level: f64) -> Vec<f64> {
    (0..frames)
        .map(|n| {
            if (start..end).contains(&n) {
                level
            } else {
                0.0
            }
        })
        .collect()
}

/// The coefficient of a one-pole of time constant `tau` at 48 kHz: `1 - e^(-1 / (tau rate))`, which
/// leaves `(1 - c)^k` of a step's distance after `k` frames.
fn coefficient(tau: f64) -> f64 {
    1.0 - (-1.0 / (tau * 48_000.0)).exp()
}

/// The rule written out for a step from silence to `level` at frame 0: the first frame `m` at which
/// both conditions hold, or `None`. With the envelopes `f_k = A (1 - (1 - c_f)^k)` and
/// `s_k = A (1 - (1 - c_s)^k)` after `k = m + 1` frames of a constant level `A`, the difference is
/// `A ((1 - c_s)^k - (1 - c_f)^k)`, and the lowest fast envelope of the lookback is the 0 before the
/// step, so the second condition is `f_k > T`.
fn first_frame_over(level: f64, threshold: f64) -> Option<usize> {
    let (cf, cs) = (coefficient(0.001), coefficient(0.03));
    (0..5_000).find(|&m| {
        let k = (m + 1) as f64;
        let fast = level * (1.0 - (1.0 - cf).powf(k));
        let excess = level * ((1.0 - cs).powf(k) - (1.0 - cf).powf(k));
        excess > threshold && fast > threshold
    })
}

/// A step from silence is reported at the frame it began, at the frame the rule's formula says the
/// two conditions first hold, for levels over and under what the threshold can find.
#[test]
fn a_step_is_found_where_the_rule_says_and_positioned_at_its_first_frame() {
    let start = 1_000;
    for level in [0.05, 0.08, 0.1, 0.5, 1.0, 4.0] {
        let want = first_frame_over(level, 0.05);
        let mut d = detector::<f64>(&controls(0.0));
        let found = detections(&mut d, burst(6_000, start, 6_000, level));
        match want {
            Some(m) => assert_eq!(found, [(start + m, start)], "level {level}"),
            None => assert_eq!(found, [], "level {level}"),
        }
    }
    // The two ends of that table: 0.05 is under what a threshold of 0.05 can find, and 0.5 is found
    // five frames after it began (`(1 - c_s)^6 - (1 - c_f)^6` is 0.113, over 0.1).
    assert_eq!(first_frame_over(0.05, 0.05), None);
    assert_eq!(first_frame_over(0.5, 0.05), Some(5));
}

/// The same step in `f32` is found at the same frame and position.
#[test]
fn a_step_is_found_at_the_same_frame_in_f32() {
    let mut d = detector::<f32>(&controls(0.0));
    let found = detections(&mut d, burst(6_000, 1_000, 6_000, 0.5));
    assert_eq!(found, [(1_005, 1_000)]);
}

/// Two bursts far apart are two attacks, each at its own first frame.
#[test]
fn two_attacks_are_two_positions() {
    let mut x = burst(30_000, 1_000, 1_500, 0.5);
    for (n, v) in burst(30_000, 12_345, 12_900, 0.8).into_iter().enumerate() {
        x[n] += v;
    }
    let mut d = detector::<f64>(&controls(0.0));
    let found = detections(&mut d, x);
    let first = first_frame_over(0.5, 0.05).unwrap();
    let second = first_frame_over(0.8, 0.05).unwrap();
    assert_eq!(found, [(1_000 + first, 1_000), (12_345 + second, 12_345)]);
}

/// An attack inside the gap of the last position is consumed, not reported later; one past the gap
/// is reported. Three bursts of 100 frames, the second 960 frames (20 ms) after the first and the
/// third far past both.
#[test]
fn an_attack_inside_the_minimum_gap_is_consumed() {
    let mut x = burst(40_000, 1_000, 1_100, 0.5);
    for (start, level) in [(1_960, 0.5), (11_000, 0.5)] {
        for (n, v) in burst(40_000, start, start + 100, level)
            .into_iter()
            .enumerate()
        {
            x[n] += v;
        }
    }
    let positions = |gap: f64| -> Vec<usize> {
        let mut d = detector::<f64>(&controls(gap));
        detections(&mut d, x.iter().copied())
            .into_iter()
            .map(|(_, p)| p)
            .collect()
    };
    // 50 ms is 2400 frames: the second attack is 960 after the first and is dropped.
    assert_eq!(positions(0.05), [1_000, 11_000]);
    // 10 ms is 480 frames: all three.
    assert_eq!(positions(0.01), [1_000, 1_960, 11_000]);
}

/// A position is never before the last detection: two clicks of 6 frames at 0.5, 150 frames apart (a
/// second attack closer than the lookback of 242 frames), are positioned at their own first frames.
/// The first click's first-frame rise of the fast envelope, `0.5 c_f`, is larger than the second's,
/// `(0.5 - f) c_f` with `f` what is left of the first, so a search that looked back past the first
/// detection would report the first click again.
#[test]
fn a_second_attack_inside_the_lookback_is_positioned_at_its_own_onset() {
    let mut x = burst(3_000, 1_000, 1_006, 0.5);
    for (n, v) in burst(3_000, 1_150, 1_156, 0.5).into_iter().enumerate() {
        x[n] += v;
    }
    let mut d = detector::<f64>(&controls(0.0));
    let positions: Vec<usize> = detections(&mut d, x).into_iter().map(|(_, p)| p).collect();
    assert_eq!(positions, [1_000, 1_150]);
}

/// A detection disarms the detector until the difference falls under half the threshold: a second,
/// louder step while the slow envelope still trails the fast one is not a second attack, even with
/// no minimum gap. After the first step's 100 frames the fast envelope is 0.2 (1 - e^(-100/48)) =
/// 0.175 and the slow one 0.2 (1 - e^(-100/1440)) = 0.013, a difference of 0.16, far over 0.025
/// and growing through the second step.
#[test]
fn a_detection_disarms_until_the_difference_falls() {
    let x: Vec<f64> = (0..6_000)
        .map(|n| match n {
            ..1_000 => 0.0,
            1_000..1_100 => 0.2,
            _ => 1.0,
        })
        .collect();
    let mut d = detector::<f64>(&controls(0.0));
    let found = detections(&mut d, x);
    assert_eq!(found.iter().map(|&(_, p)| p).collect::<Vec<_>>(), [1_000]);
}

/// The fast envelope's ripple on a steady tone is not an attack while it stays under the threshold:
/// the ripple of a rectified sine of amplitude `A` and frequency `f` is, in its fundamental,
/// `8 A / (3 pi sqrt(1 + (4 pi f tau)^2))` peak to peak, here 0.034 for 1 kHz at 0.5 and `tau` 1 ms,
/// under 0.05: the one attack is the tone's start.
#[test]
fn the_ripple_of_a_steady_tone_is_not_an_attack_under_the_threshold() {
    let ripple = 8.0 * 0.5 / (3.0 * PI * (1.0 + (4.0 * PI * 1_000.0 * 0.001).powi(2)).sqrt());
    assert!(ripple < 0.05, "{ripple}");
    let tone = (0..48_000).map(|n| 0.5 * (2.0 * PI * 1_000.0 * n as f64 / 48_000.0).sin());
    let mut d = detector::<f64>(&controls(0.0));
    let found = detections(&mut d, tone);
    assert_eq!(found.len(), 1, "{found:?}");
    // The start: the position is within the lookback of the first frame.
    assert!(found[0].1 < 242, "{found:?}");
}

/// Where the ripple is over the threshold, each hump of the rectified tone is an attack: 20 Hz at
/// 0.5 has a ripple of about its amplitude, 40 humps a second.
#[test]
fn a_ripple_over_the_threshold_is_an_attack_a_hump() {
    let tone = (0..48_000).map(|n| 0.5 * (2.0 * PI * 20.0 * n as f64 / 48_000.0).sin());
    let mut d = detector::<f64>(&controls(0.0));
    let found = detections(&mut d, tone);
    assert!((38..=40).contains(&found.len()), "{}", found.len());
}

/// A ramp is not an attack. A ramp of slope `g` a frame keeps the difference at
/// `g (tau_slow - tau_fast) rate` once settled (0.0145 for `g` = 0.5 / 48000) and moves the fast
/// envelope by `g L` in the lookback of `L` = 242 frames. The steeper ramp (`g` = 2 / 48000) has its
/// difference, 0.058, over the threshold, and is left alone only by the second condition, its rise
/// in the lookback being 0.0101.
#[test]
fn a_ramp_is_not_an_attack() {
    for g in [0.5 / 48_000.0, 2.0 / 48_000.0] {
        let ramp = (0..48_000).map(|n| g * n as f64);
        let mut d = detector::<f64>(&controls(0.0));
        let found = detections(&mut d, ramp);
        assert_eq!(found, [], "slope {g}");
    }
    let steep = 2.0 / 48_000.0;
    assert!(steep * 0.029 * 48_000.0 > 0.05 && steep * 242.0 < 0.05);
}

/// A NaN reads as quiet and does not hide or move the attack after it; an infinity is an attack at
/// the largest `f32` level and is reported at its own frame.
#[test]
fn a_non_finite_sample_does_not_latch() {
    let mut x = burst(6_000, 1_000, 6_000, 0.5);
    x[500] = f64::NAN;
    let mut d = detector::<f64>(&controls(0.0));
    let found = detections(&mut d, x);
    assert_eq!(found, [(1_005, 1_000)]);

    let mut x = vec![0.0; 3_000];
    x[500] = f64::INFINITY;
    let mut d = detector::<f64>(&controls(0.0));
    let found = detections(&mut d, x);
    assert_eq!(found.iter().map(|&(_, p)| p).collect::<Vec<_>>(), [500]);
}

/// A reset is a fresh detector: the frames count from 0 again and a half-armed state is gone.
#[test]
fn a_reset_is_a_fresh_detector() {
    let mut d = detector::<f64>(&controls(0.05));
    detections(&mut d, burst(3_000, 1_000, 3_000, 0.9));
    d.reset();
    let x = burst(6_000, 700, 6_000, 0.5);
    let again = detections(&mut d, x.iter().copied());
    let fresh = detections(&mut detector::<f64>(&controls(0.05)), x);
    assert_eq!(again, fresh);
    assert_eq!(again, [(705, 700)]);
}

/// The threshold is above 0; a time is 0.1 ms to 1 s.
#[test]
fn the_range_checked_types_keep_the_shape() {
    check_range_contract(&RangeContract {
        new: TransientThreshold::new,
        get: TransientThreshold::get,
        valid: &[
            Amplitude::new(f64::MIN_POSITIVE).unwrap(),
            Amplitude::new(0.05).unwrap(),
            Amplitude::MAX,
        ],
        invalid: &[Amplitude::new(0.0).unwrap()],
    });
    check_range_contract(&RangeContract {
        new: TransientTime::new,
        get: TransientTime::get,
        valid: &[Seconds::new(1e-4), Seconds::new(0.001), Seconds::new(1.0)],
        invalid: &[
            Seconds::new(0.0),
            Seconds::new(9.9e-5),
            Seconds::new(1.001),
            Seconds::new(-0.5),
            Seconds::new(f64::NAN),
            Seconds::new(f64::INFINITY),
        ],
    });
}

/// A pair is built only with the fast time below the slow one, and the error names both.
#[test]
fn a_pair_needs_the_fast_time_below_the_slow_one() {
    assert!(TransientTimes::new(time(0.001), time(0.03)).is_ok());
    for (fast, slow) in [(0.05, 0.01), (0.01, 0.01)] {
        let err = TransientTimes::new(time(fast), time(slow)).unwrap_err();
        assert_eq!(
            err,
            TransientTimesError {
                fast: Seconds::new(fast),
                slow: Seconds::new(slow)
            }
        );
    }
    let default = TransientTimes::default();
    assert_eq!(default.fast().get(), Seconds::new(0.001));
    assert_eq!(default.slow().get(), Seconds::new(0.03));
}

/// A minimum gap that is negative or not a number is refused by name; a threshold of the smallest
/// above 0 builds.
#[test]
fn a_gap_that_cannot_be_kept_is_refused() {
    for gap in [-0.001, f64::NAN, f64::INFINITY] {
        let refused = TransientDetector::<f32>::new(RATE, &controls(gap)).unwrap_err();
        assert!(
            matches!(
                refused,
                ControlsError::NotFinite {
                    control: "min_gap",
                    ..
                } | ControlsError::OutOfRange {
                    control: "min_gap",
                    ..
                }
            ),
            "{gap}: {refused:?}"
        );
    }
    let tiny = TransientDetectorControls {
        threshold: threshold(f64::MIN_POSITIVE),
        ..TransientDetectorControls::default()
    };
    assert!(TransientDetector::<f32>::new(RATE, &tiny).is_ok());
}
