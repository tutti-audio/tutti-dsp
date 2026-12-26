use tutti_dsp_fixtures::noise;
use tutti_spectrum::{ColumnCount, Complex, GridError};
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

use super::log_spectral::log_spectral_gain;
use super::*;

fn rule(over: f64, floor: f64) -> SpectralSubtraction {
    SpectralSubtraction::new(
        OverSubtraction::new(over).unwrap(),
        SpectralFloor::new(floor).unwrap(),
    )
}

/// Boll's gain `1 - alpha N / X` at chosen ratios of signal to noise, by hand.
#[test]
fn the_gain_is_bolls_at_chosen_snrs() {
    // alpha = 1: X/N = 2 -> 1/2, 4 -> 3/4, 10 -> 9/10.
    let plain = rule(1.0, 0.0);
    for (ratio, gain) in [(2.0, 0.5), (4.0, 0.75), (10.0, 0.9), (1.0, 0.0)] {
        assert!(
            (plain.gain(ratio * 3.0, 3.0) - gain).abs() < 1e-12,
            "ratio {ratio}"
        );
    }
    // alpha = 2: X/N = 4 -> 1/2, 10 -> 4/5; at X/N = 2 the subtraction takes it all.
    let twice = rule(2.0, 0.0);
    for (ratio, gain) in [(4.0, 0.5), (10.0, 0.8), (2.0, 0.0), (1.0, 0.0)] {
        assert!(
            (twice.gain(ratio * 0.5, 0.5) - gain).abs() < 1e-12,
            "ratio {ratio}"
        );
    }
}

/// The gain is never below the floor, whatever the noise and signal, and never above 1.
#[test]
fn the_floor_is_never_crossed_and_the_gain_stays_in_0_to_1() {
    let draws = noise(2 * 512, 9);
    for (over, floor) in [(1.0, 0.0), (2.0, 0.1), (5.0, 0.5), (20.0, 1.0), (3.0, 0.02)] {
        let rule = rule(over, floor);
        for pair in draws.as_chunks::<2>().0 {
            let (x, n) = (pair[0].abs() * 4.0, pair[1].abs());
            let gain = rule.gain(x, n);
            assert!(
                (floor..=1.0).contains(&gain),
                "{over} {floor}: {gain} at {x}, {n}"
            );
        }
        // The extremes: no signal sits on the floor, no noise is untouched.
        assert_eq!(rule.gain(0.0, 1.0), floor);
        assert_eq!(rule.gain(1e300, 1.0), 1.0 - 0.0f64.max(over * 1e-300));
    }
}

/// With no noise every gain is 1, a silent bin included.
#[test]
fn no_noise_is_unit_gain() {
    let mut rule = rule(4.0, 0.3);
    let noisy = [0.0f32, 0.5, 3.0, 1e6];
    let mut gains = [0.0f32; 4];
    rule.gains(
        Spectrum::new(&noisy),
        NoiseProfile::<f32>::silent(ColumnCount::new(4)).as_spectrum(),
        SpectrumMut::new(&mut gains),
    )
    .unwrap();
    assert_eq!(gains, [1.0; 4]);
}

/// The frame call is the scalar gain at each bin, in both floats.
#[test]
fn a_frame_of_gains_is_the_gain_of_each_bin() {
    let mut r = rule(1.5, 0.05);
    let (noisy, noise) = ([4.0f64, 0.3, 0.0, 9.0], [1.0f64, 1.0, 1.0, 0.0]);
    let mut gains = [0.0f64; 4];
    r.gains(
        Spectrum::new(&noisy),
        Spectrum::new(&noise),
        SpectrumMut::new(&mut gains),
    )
    .unwrap();
    assert_eq!(gains, [1.0 - 1.5 / 4.0, 0.05, 0.05, 1.0]);
    let (noisy, noise) = ([4.0f32, 0.3], [1.0f32, 1.0]);
    let mut gains = [0.0f32; 2];
    r.gains(
        Spectrum::new(&noisy),
        Spectrum::new(&noise),
        SpectrumMut::new(&mut gains),
    )
    .unwrap();
    assert_eq!(gains, [0.625, 0.05]);
}

/// A wrong shape or a value that is no magnitude is a named error, and nothing is written.
#[test]
fn a_bad_frame_is_a_named_error() {
    let mut r = SpectralSubtraction::default();
    let mut gains = [7.0f64; 3];
    let wrong = r.gains(
        Spectrum::new(&[1.0; 3]),
        Spectrum::new(&[1.0; 2]),
        SpectrumMut::new(&mut gains),
    );
    assert!(matches!(
        wrong,
        Err(MaskError::Shape(GridError::Width {
            expected: 3,
            found: 2,
            ..
        }))
    ));
    let nan = r.gains(
        Spectrum::new(&[1.0, f64::NAN, 1.0]),
        Spectrum::new(&[1.0; 3]),
        SpectrumMut::new(&mut gains),
    );
    assert_eq!(nan, Err(MaskError::NotAMagnitude { frame: 0, bin: 1 }));
    let negative = r.gains(
        Spectrum::new(&[1.0; 3]),
        Spectrum::new(&[1.0, 1.0, -1.0]),
        SpectrumMut::new(&mut gains),
    );
    assert_eq!(negative, Err(MaskError::NotAMagnitude { frame: 0, bin: 2 }));
    assert_eq!(gains, [7.0; 3]);
}

/// The factor is at least 1, the floor is a share, and neither clamps.
#[test]
fn the_factor_and_the_floor_refuse_what_they_cannot_hold() {
    check_range_contract(&RangeContract {
        new: OverSubtraction::new,
        get: OverSubtraction::get,
        valid: &[1.0, 2.5, 20.0],
        invalid: &[0.999, 0.0, 20.001, f64::NAN, f64::INFINITY],
    });
    check_range_contract(&RangeContract {
        new: SpectralFloor::new,
        get: SpectralFloor::get,
        valid: &[0.0, 0.05, 1.0],
        invalid: &[-0.001, 1.001, f64::NAN, f64::NEG_INFINITY],
    });
}

/// The profile is the mean magnitude of each bin: the mean of 1 and 3 is 2, and the magnitude of
/// the bin 3 + 4i is 5.
#[test]
fn the_averager_takes_the_mean_magnitude_of_each_bin() {
    let mut averager = NoiseAverager::<f64>::new(ColumnCount::new(3));
    assert_eq!(averager.frames().get(), 0);
    assert!(
        averager
            .to_profile()
            .as_spectrum()
            .iter()
            .all(|&m| m == 0.0)
    );
    averager.add(Spectrum::new(&[1.0, 0.0, 6.0])).unwrap();
    averager.add(Spectrum::new(&[3.0, 2.0, 0.0])).unwrap();
    assert_eq!(averager.frames().get(), 2);
    assert_eq!(
        averager.to_profile().as_spectrum().as_slice(),
        [2.0, 1.0, 3.0]
    );
    let mut averager = NoiseAverager::<f32>::new(ColumnCount::new(2));
    averager
        .add_spectrum(Spectrum::new(&[
            Complex::new(3.0, 4.0),
            Complex::new(0.0, -2.0),
        ]))
        .unwrap();
    assert_eq!(averager.to_profile().as_spectrum().as_slice(), [5.0, 2.0]);
    averager.reset();
    assert_eq!(averager.frames().get(), 0);
}

/// A bad frame is refused whole: the average is what it was.
#[test]
fn the_averager_refuses_a_bad_frame_whole() {
    let mut averager = NoiseAverager::<f64>::new(ColumnCount::new(2));
    averager.add(Spectrum::new(&[2.0, 2.0])).unwrap();
    assert_eq!(
        averager.add(Spectrum::new(&[1.0, f64::NAN])),
        Err(MaskError::NotAMagnitude { frame: 0, bin: 1 })
    );
    assert_eq!(
        averager.add(Spectrum::new(&[-1.0, 1.0])),
        Err(MaskError::NotAMagnitude { frame: 0, bin: 0 })
    );
    assert!(matches!(
        averager.add(Spectrum::new(&[1.0])),
        Err(MaskError::Shape(GridError::Width {
            expected: 2,
            found: 1,
            ..
        }))
    ));
    assert_eq!(
        averager.add_spectrum(Spectrum::new(&[
            Complex::new(1.0, f64::INFINITY),
            Complex::new(0.0, 0.0)
        ])),
        Err(MaskError::NotAMagnitude { frame: 0, bin: 0 })
    );
    assert_eq!(averager.frames().get(), 1);
    assert_eq!(averager.to_profile().as_spectrum().as_slice(), [2.0, 2.0]);
}

/// A profile is copied over another of the same width only.
#[test]
fn a_profile_is_copied_over_one_of_its_width() {
    let a = NoiseProfile::from_magnitudes(Spectrum::new(&[1.0f64, 2.0])).unwrap();
    let mut b = NoiseProfile::silent(ColumnCount::new(2));
    b.copy_from(&a).unwrap();
    assert_eq!(a, b);
    let mut c = NoiseProfile::<f64>::silent(ColumnCount::new(3));
    assert!(matches!(c.copy_from(&a), Err(MaskError::Shape(_))));
    assert_eq!(c.bins().get(), 3);
    assert_eq!(
        NoiseProfile::from_magnitudes(Spectrum::new(&[1.0f64, -2.0])),
        Err(MaskError::NotAMagnitude { frame: 0, bin: 1 })
    );
    let averager = NoiseAverager::<f64>::new(ColumnCount::new(2));
    assert!(averager.write_profile(&mut c).is_err());
}

fn wiener(bins: usize, smoothing: f64, floor: f64) -> Wiener {
    Wiener::new(
        ColumnCount::new(bins),
        Smoothing::new(smoothing).unwrap(),
        SpectralFloor::new(floor).unwrap(),
    )
}

/// One frame of one bin through `rule`.
fn gain_of(rule: &mut Wiener, noisy: f64, noise: f64) -> f64 {
    let mut gain = [0.0f64];
    rule.gains(
        Spectrum::new(&[noisy]),
        Spectrum::new(&[noise]),
        SpectrumMut::new(&mut gain),
    )
    .unwrap();
    gain[0]
}

/// With no smoothing the a-priori SNR is `gamma - 1` for `gamma = (X / N)^2`, and the gain is
/// `xi / (1 + xi)`: X/N = 2 gives xi = 3 and 3/4, X/N = sqrt 2 gives xi = 1 and 1/2, X/N = 3
/// gives xi = 8 and 8/9 (by hand); at or under the noise the gain is 0.
#[test]
fn the_plain_wiener_gain_is_snr_over_one_plus_snr() {
    let mut rule = wiener(1, 0.0, 0.0);
    for (ratio, gain) in [
        (2.0, 0.75),
        (2.0f64.sqrt(), 0.5),
        (3.0, 8.0 / 9.0),
        (1.0, 0.0),
        (0.5, 0.0),
    ] {
        assert!(
            (gain_of(&mut rule, ratio * 5.0, 5.0) - gain).abs() < 1e-12,
            "ratio {ratio}"
        );
    }
    // It is the gain of a power subtraction: (X^2 - N^2) / X^2.
    for (x, n) in [(3.0f64, 1.0f64), (10.0, 4.0), (1.5, 1.0)] {
        let want = (x * x - n * n) / (x * x);
        assert!((gain_of(&mut rule, x, n) - want).abs() < 1e-12);
    }
}

/// Decision-directed, by hand at alpha = 1/2. Frame 1 (nothing before it) at X/N = 2: xi =
/// 0.5 * 3 = 1.5, gain 0.6, and the estimate it leaves is 0.6^2 * 4 = 1.44. Frame 2 at X/N = 1:
/// xi = 0.5 * 1.44 = 0.72 and the gain is 0.72 / 1.72, where the plain gain would be 0.
#[test]
fn the_decision_directed_estimate_carries_the_last_frame() {
    let mut rule = wiener(1, 0.5, 0.0);
    assert!((gain_of(&mut rule, 2.0, 1.0) - 0.6).abs() < 1e-12);
    assert!((gain_of(&mut rule, 1.0, 1.0) - 0.72 / 1.72).abs() < 1e-12);
    // A reset forgets it: the same frame is the plain one again.
    rule.reset();
    assert_eq!(gain_of(&mut rule, 1.0, 1.0), 0.0);
    // A bin under the noise does not count against the estimate: X/N = 1/2 gives xi = 0.5 * 1.44
    // + 0.5 * max(1/4 - 1, 0) = 0.72.
    let mut rule = wiener(1, 0.5, 0.0);
    gain_of(&mut rule, 2.0, 1.0);
    assert!((gain_of(&mut rule, 0.5, 1.0) - 0.72 / 1.72).abs() < 1e-12);
}

/// The gain stays between the floor and 1 at every SNR and smoothing, and a bin with no noise has
/// gain 1 and leaves no estimate behind.
#[test]
fn the_wiener_gain_stays_between_the_floor_and_1() {
    let draws = noise(2 * 400, 5);
    for (alpha, floor) in [(0.0, 0.0), (0.9, 0.1), (0.999, 0.5), (0.5, 1.0)] {
        let mut rule = wiener(1, alpha, floor);
        for pair in draws.as_chunks::<2>().0 {
            let gain = gain_of(&mut rule, pair[0].abs() * 6.0, pair[1].abs() + 1e-3);
            assert!((floor..=1.0).contains(&gain), "{alpha} {floor}: {gain}");
        }
    }
    let mut rule = wiener(1, 0.9, 0.2);
    gain_of(&mut rule, 5.0, 1.0);
    assert_eq!(gain_of(&mut rule, 5.0, 0.0), 1.0);
    // The estimate was cleared: the next frame is as if it were the first.
    assert_eq!(gain_of(&mut rule, 1.0, 1.0), 0.2);
}

/// A refused frame moves no state, and a frame of the wrong width is named.
#[test]
fn a_refused_frame_leaves_the_wiener_state_alone() {
    let mut rule = wiener(2, 0.5, 0.0);
    let mut gains = [0.0f64; 2];
    rule.gains(
        Spectrum::new(&[2.0, 2.0]),
        Spectrum::new(&[1.0, 1.0]),
        SpectrumMut::new(&mut gains),
    )
    .unwrap();
    let before = rule.clone();
    assert_eq!(
        rule.gains(
            Spectrum::new(&[1.0, f64::NAN]),
            Spectrum::new(&[1.0, 1.0]),
            SpectrumMut::new(&mut gains)
        ),
        Err(MaskError::NotAMagnitude { frame: 0, bin: 1 })
    );
    let mut three = [0.0f64; 3];
    assert!(matches!(
        rule.gains(
            Spectrum::new(&[1.0; 3]),
            Spectrum::new(&[1.0; 3]),
            SpectrumMut::new(&mut three)
        ),
        Err(MaskError::Shape(GridError::Width {
            expected: 2,
            found: 3,
            ..
        }))
    ));
    assert_eq!(rule, before);
    assert_eq!(rule.bins().get(), 2);
}

/// The smoothing is a weight below 1; it does not clamp.
#[test]
fn the_smoothing_refuses_what_it_cannot_hold() {
    check_range_contract(&RangeContract {
        new: Smoothing::new,
        get: Smoothing::get,
        valid: &[0.0, 0.5, 0.98, 0.999],
        invalid: &[-0.001, 0.9991, 1.0, f64::NAN, f64::INFINITY],
    });
}

fn lsa(smoothing: f64, floor: f64) -> LogSpectralAmplitude {
    LogSpectralAmplitude::new(
        ColumnCount::new(1),
        Smoothing::new(smoothing).unwrap(),
        SpectralFloor::new(floor).unwrap(),
    )
}

fn lsa_gain_of(rule: &mut LogSpectralAmplitude, noisy: f64, noise: f64) -> f64 {
    let mut gain = [0.0f64];
    rule.gains(
        Spectrum::new(&[noisy]),
        Spectrum::new(&[noise]),
        SpectrumMut::new(&mut gain),
    )
    .unwrap();
    gain[0]
}

/// `G = xi / (1 + xi) exp(E1(v) / 2)` at chosen `(xi, gamma)`, by hand from the tabulated `E1`
/// (A&S 5.1): `(1, 1)` has `v = 1/2`, `E1 = 0.5597735948`, `G = 0.5 exp(0.2798868) = 0.66149002`;
/// `(1, 2)` has `v = 1`, `E1 = 0.2193839344`, `G = 0.5 exp(0.1096920) = 0.55796714`; `(3, 4)` has
/// `v = 3`, `E1 = 0.0130483811`, `G = 0.75 exp(0.0065242) = 0.75490914`; `(4, 5)` has `v = 4`,
/// `E1 = 0.0037793524`, `G = 0.8 exp(0.0018897) = 0.80151317`. The last two are the values of
/// an evaluation in 40-digit arithmetic, which the hand figures agree with.
#[test]
fn the_log_spectral_gain_is_the_papers_at_chosen_points() {
    for (xi, gamma, want) in [
        (1.0, 1.0, 0.661_490_019_5),
        (1.0, 2.0, 0.557_967_136_6),
        (3.0, 4.0, 0.754_909_139_6),
        (4.0, 5.0, 0.801_513_170_2),
        (0.5, 1.0, 0.504_509_597_3),
        (0.1, 0.5, 0.326_766_221_2),
        (10.0, 10.0, 0.909_096_028_0),
    ] {
        let got = log_spectral_gain(xi, gamma);
        assert!(
            (got - want).abs() < 1e-9,
            "({xi}, {gamma}): {got} against {want}"
        );
    }
}

/// Through the rule with no smoothing `xi = gamma - 1`: a bin at `X/N = sqrt 2` has `gamma = 2`,
/// `xi = 1` and the gain of the point `(1, 2)`; `X/N = sqrt 5` the point `(4, 5)`.
#[test]
fn the_rule_reads_the_a_priori_snr_as_the_wiener_rule_does() {
    let mut rule = lsa(0.0, 0.0);
    for (gamma, want) in [(2.0f64, 0.557_967_136_6), (5.0, 0.801_513_170_2)] {
        let got = lsa_gain_of(&mut rule, 3.0 * gamma.sqrt(), 3.0);
        assert!((got - want).abs() < 1e-9, "gamma {gamma}: {got}");
    }
    // At or under the noise `xi = 0` and the gain is 0, with no floor.
    assert_eq!(lsa_gain_of(&mut rule, 3.0, 3.0), 0.0);
    assert_eq!(lsa_gain_of(&mut rule, 1.0, 3.0), 0.0);
}

/// The decision-directed memory: two frames at weight 1/2, by hand. Frame 1 has `gamma = 4`,
/// `xi = 1.5`, `v = 2.4` and the gain 0.60859303; it leaves `G^2 gamma = 1.48152`. Frame 2 at `gamma = 1`
/// has `xi = 0.5 * 1.48152 = 0.74077095`, `v = 0.4252`, and the gain 0.59233209 (40-digit
/// evaluation of the formula).
#[test]
fn the_decision_directed_memory_carries_the_last_frames_estimate() {
    let mut rule = lsa(0.5, 0.0);
    let first = lsa_gain_of(&mut rule, 2.0, 1.0);
    assert!((first - 0.608_593_030_5).abs() < 1e-9, "{first}");
    let second = lsa_gain_of(&mut rule, 1.0, 1.0);
    assert!((second - 0.592_332_085_0).abs() < 1e-9, "{second}");
    // A reset forgets it: the same bin alone has xi = 0 and a gain of 0.
    rule.reset();
    assert_eq!(lsa_gain_of(&mut rule, 1.0, 1.0), 0.0);
}

/// As the SNR grows the gain tends to 1: `1 - G` is under `1/xi` once `v` is large (`xi / (1 + xi)`
/// is `1 - 1/(1 + xi)` and `exp(E1(v) / 2)` is above 1 by about `e^-v / (2v)`).
#[test]
fn the_gain_tends_to_one_at_high_snr() {
    for gamma_over_xi in [1.0, 2.0] {
        let mut previous = 0.0;
        for xi in [10.0, 100.0, 1e3, 1e4, 1e6] {
            let g = log_spectral_gain(xi, xi * gamma_over_xi);
            assert!((1.0 - g).abs() < 1.0 / xi, "xi {xi}: {g}");
            assert!(g > previous);
            previous = g;
        }
    }
}

/// At a fixed `gamma` the gain rises with `xi` (Ephraim and Malah 1985, fig. 2), and the weak bin's
/// gain is above the Wiener gain `xi / (1 + xi)`, as `exp(E1 / 2) > 1` (equal once `E1` is under the float's resolution of 1).
#[test]
fn the_gain_is_monotone_in_the_a_priori_snr_and_above_the_wiener_gain() {
    for gamma in [0.05, 0.5, 1.0, 4.0, 25.0, 400.0] {
        let mut previous = 0.0;
        let mut xi = 1e-4;
        while xi < 1e4 {
            let g = log_spectral_gain(xi, gamma);
            assert!(
                g >= previous,
                "gamma {gamma}, xi {xi}: {g} after {previous}"
            );
            assert!(g >= xi / (1.0 + xi), "gamma {gamma}, xi {xi}");
            previous = g;
            xi *= 1.2;
        }
    }
}

/// The gain stays between the floor and 1 for any magnitudes, and a bin with no noise has gain 1.
#[test]
fn the_log_spectral_gain_stays_between_the_floor_and_1() {
    let draws = noise(2 * 512, 13);
    for (smoothing, floor) in [(0.0, 0.0), (0.9, 0.1), (0.99, 0.3), (0.5, 1.0)] {
        let mut rule = lsa(smoothing, floor);
        for pair in draws.as_chunks::<2>().0 {
            let (x, n) = (pair[0].abs() * 4.0, pair[1].abs() + 1e-3);
            let g = lsa_gain_of(&mut rule, x, n);
            assert!(
                (floor..=1.0).contains(&g),
                "{smoothing} {floor}: {g} at {x}, {n}"
            );
        }
    }
    assert_eq!(lsa_gain_of(&mut lsa(0.5, 0.2), 3.0, 0.0), 1.0);
}

/// A refused frame leaves the rule's state alone, and a frame of another width is refused.
#[test]
fn a_refused_frame_leaves_the_log_spectral_state_alone() {
    let mut rule = lsa(0.9, 0.0);
    lsa_gain_of(&mut rule, 3.0, 1.0);
    let before = rule.clone();
    let mut gain = [0.0f64];
    assert!(
        rule.gains(
            Spectrum::new(&[f64::NAN]),
            Spectrum::new(&[1.0]),
            SpectrumMut::new(&mut gain)
        )
        .is_err()
    );
    assert!(
        rule.gains(
            Spectrum::new(&[1.0, 2.0]),
            Spectrum::new(&[1.0, 1.0]),
            SpectrumMut::new(&mut [0.0, 0.0])
        )
        .is_err()
    );
    assert_eq!(rule, before);
}

/// In both floats.
#[test]
fn the_log_spectral_rule_runs_in_f32() {
    let mut rule = lsa(0.0, 0.0);
    let mut gain = [0.0f32];
    rule.gains(
        Spectrum::new(&[3.0f32 * 2.0f32.sqrt()]),
        Spectrum::new(&[3.0f32]),
        SpectrumMut::new(&mut gain),
    )
    .unwrap();
    assert!((f64::from(gain[0]) - 0.557_967_136_6).abs() < 1e-6);
}

/// A setting changed on a subtraction is in the gains of the next frame: `1 - alpha N / X`.
#[test]
fn a_subtraction_takes_new_settings() {
    let mut changed = rule(1.0, 0.0);
    changed.set_over_subtraction(OverSubtraction::new(2.0).unwrap());
    assert!((changed.gain(4.0, 1.0) - 0.5).abs() < 1e-12);
    changed.set_floor(SpectralFloor::new(0.75).unwrap());
    assert_eq!(changed.gain(4.0, 1.0), 0.75);
    assert_eq!(changed, rule(2.0, 0.75));
}

/// A new smoothing and floor apply from the next frame, to the a-priori SNR the rule carries from
/// the frame before. With the noise at 1, a bin of 3 (`gamma = 9`) under smoothing 0.5 has
/// `xi = 4`, so the Wiener gain is 0.8 and `0.64 * 9 = 5.76` is kept; a bin of 1 (`gamma = 1`)
/// under smoothing 0.9 then has `xi = 0.9 * 5.76`.
#[test]
fn a_decision_directed_rule_keeps_its_state_across_new_settings() {
    let bins = ColumnCount::new(1);
    let smoothing = |v| Smoothing::new(v).unwrap();
    let floor = |v| SpectralFloor::new(v).unwrap();
    macro_rules! gain {
        ($rule:ident, $noisy:expr) => {{
            let (noisy, noise, mut gains) = ([$noisy], [1.0f64], [0.0f64]);
            $rule
                .gains(
                    Spectrum::new(&noisy),
                    Spectrum::new(&noise),
                    SpectrumMut::new(&mut gains),
                )
                .unwrap();
            gains[0]
        }};
    }
    let mut wiener = Wiener::new(bins, smoothing(0.5), floor(0.0));
    assert!((gain!(wiener, 3.0) - 0.8).abs() < 1e-12);
    wiener.set_smoothing(smoothing(0.9));
    assert_eq!(wiener.smoothing(), smoothing(0.9));
    let priori = 0.9 * 5.76;
    assert!((gain!(wiener, 1.0) - priori / (1.0 + priori)).abs() < 1e-12);
    wiener.set_floor(floor(0.95));
    assert_eq!(gain!(wiener, 1.0), 0.95);

    // The log-spectral rule against one built with the new settings and fed the same first frame.
    let mut changed = LogSpectralAmplitude::new(bins, smoothing(0.5), floor(0.0));
    let mut kept = changed.clone();
    let mut fresh = LogSpectralAmplitude::new(bins, smoothing(0.9), floor(0.0));
    let first = gain!(changed, 3.0);
    assert_eq!(gain!(kept, 3.0), first);
    changed.set_smoothing(smoothing(0.9));
    let after = gain!(changed, 1.0);
    assert_ne!(after, gain!(kept, 1.0), "the new smoothing is in force");
    assert_ne!(after, gain!(fresh, 1.0), "the state before it stays");
    changed.set_floor(floor(0.95));
    assert_eq!(gain!(changed, 1.0), 0.95);
}

/// A `Param` of each gain-rule setting holds its number: a clone reads what was stored, and a write
/// outside the range is refused.
#[cfg(feature = "param")]
#[test]
fn the_gain_rule_settings_are_param_values_with_their_own_ranges() {
    use tutti_param::{Param, ParamValue};

    /// `edge` is the upper end of the range and `past` the first number checked beyond it.
    fn check<P: ParamValue + core::fmt::Debug>(start: P, next: P, edge: f64, past: f64) {
        let control = Param::new(start);
        let reader = control.clone();
        control.store(next);
        assert_eq!(reader.load(), next);
        assert_eq!(P::checked_from_cell(next.to_cell()), Some(next));
        assert!(P::checked_from_cell(edge).is_some());
        assert_eq!(P::checked_from_cell(past), None);
        assert_eq!(P::checked_from_cell(f64::NAN), None);
        assert_eq!(P::from_cell(past).to_cell(), edge);
    }

    let over = |v| OverSubtraction::new(v).unwrap();
    check(over(1.0), over(5.0), 20.0, 21.0);
    let floor = |v| SpectralFloor::new(v).unwrap();
    check(floor(0.0), floor(0.25), 1.0, 1.5);
    let smoothing = |v| Smoothing::new(v).unwrap();
    check(smoothing(0.0), smoothing(0.98), 0.999, 1.0);
}

/// A bin whose size is not finite in `F`, or takes a sum out of range, is refused and nothing is
/// added, so a profile stays finite.
#[test]
fn a_size_the_profile_cannot_hold_is_refused() {
    let mut narrow = NoiseAverager::<f32>::new(ColumnCount::new(2));
    let bins = [Complex::new(1.0f32, 0.0), Complex::new(3e38, 3e38)];
    assert_eq!(
        narrow.add_spectrum(Spectrum::new(&bins)),
        Err(MaskError::NotAMagnitude { frame: 0, bin: 1 })
    );
    assert_eq!(narrow.to_profile().as_spectrum().as_slice(), [0.0, 0.0]);

    let mut wide = NoiseAverager::<f64>::new(ColumnCount::new(1));
    let bins = [Complex::new(f64::MAX, f64::MAX)];
    assert_eq!(
        wide.add_spectrum(Spectrum::new(&bins)),
        Err(MaskError::NotAMagnitude { frame: 0, bin: 0 })
    );
    wide.add(Spectrum::new(&[f64::MAX])).unwrap();
    assert_eq!(
        wide.add(Spectrum::new(&[f64::MAX])),
        Err(MaskError::NotAMagnitude { frame: 0, bin: 0 })
    );
    assert_eq!(wide.to_profile().as_spectrum().as_slice(), [f64::MAX]);
}
