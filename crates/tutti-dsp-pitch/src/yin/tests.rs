use super::*;
use core::f64::consts::TAU;
use tutti_dsp_fixtures::noise;

const RATE: f64 = 48_000.0;

fn rate(hz: f64) -> SampleRate {
    SampleRate::new(hz).unwrap()
}

fn detector() -> Yin {
    Yin::new(YinConfig::new(rate(RATE))).unwrap()
}

/// `len` samples of `amplitude * sin(2 pi f n / rate)`.
fn sine(frequency: f64, amplitude: f64, rate: f64, len: usize) -> Vec<f64> {
    (0..len)
        .map(|n| amplitude * (TAU * frequency * n as f64 / rate).sin())
        .collect()
}

/// `a1 cos(w n) + cos(2 w n)`: a second harmonic of unit amplitude and a fundamental of `a1`.
fn two_harmonics(f0: f64, a1: f64, len: usize) -> Vec<f64> {
    let w = TAU * f0 / RATE;
    (0..len)
        .map(|n| 0.4 * (a1 * (w * n as f64).cos() + (2.0 * w * n as f64).cos()))
        .collect()
}

fn voiced(reading: PitchReading) -> (f64, f64) {
    match reading {
        PitchReading::Voiced {
            frequency,
            certainty,
        } => (frequency.get(), certainty.get()),
        PitchReading::Unvoiced => panic!("an unvoiced frame"),
    }
}

fn cents(a: f64, b: f64) -> f64 {
    1200.0 * (a / b).log2()
}

/// The two definitions, written out with no FFT and no running sums: `d(tau)` over a window of
/// `window` samples, and `d'(tau)` from it.
fn definition(x: &[f64], window: usize) -> (Vec<f64>, Vec<f64>) {
    let d: Vec<f64> = (0..=window)
        .map(|tau| {
            (0..window)
                .map(|j| (x[j] - x[j + tau]) * (x[j] - x[j + tau]))
                .sum()
        })
        .collect();
    let mut cumulative = vec![1.0; window + 1];
    let mut sum = 0.0;
    for tau in 1..=window {
        sum += d[tau];
        cumulative[tau] = d[tau] * tau as f64 / sum;
    }
    (d, cumulative)
}

/// The difference function is its definition `d(tau) = sum_{j<W} (x[j] - x[j+tau])^2`, and for a
/// sine of amplitude `A` it is `2 A^2 sin^2(w tau / 2) (W + C)` where `C = sum_j cos(2 w j + w tau)`
/// is bounded by `1 / |sin w|`: near 0 at whole periods and near `W A^2 (1 - cos w tau)`.
#[test]
fn the_difference_function_is_its_definition_and_a_sines_closed_form() {
    // 480 Hz at 48 kHz: exactly 100 samples a period.
    let mut yin = detector();
    let x = sine(480.0, 0.8, RATE, 1920);
    assert_eq!(yin.load(&x).unwrap(), None);
    yin.compute();
    let window = yin.max_period;
    let (d, cumulative) = definition(&x, window);
    for tau in [1, 17, 50, 100, 200, window] {
        assert!(
            (yin.difference[tau] - d[tau]).abs() < 1e-9 * d[tau].max(1.0),
            "d({tau}): {} against {}",
            yin.difference[tau],
            d[tau]
        );
        let w = TAU * 480.0 / RATE;
        let closed = 2.0 * 0.64 * (w * tau as f64 / 2.0).sin().powi(2) * window as f64;
        let edge = 2.0 * 0.64 * (w * tau as f64 / 2.0).sin().powi(2) / w.sin();
        assert!(
            (d[tau] - closed).abs() <= edge + 1e-9,
            "d({tau}) = {} against {closed} +- {edge}",
            d[tau]
        );
    }
    assert!(yin.difference[100] < 1e-9 && yin.difference[50] > 100.0);
    for tau in 1..=window {
        assert!(
            (yin.cumulative[tau] - cumulative[tau]).abs() < 1e-9,
            "d'({tau}): {} against {}",
            yin.cumulative[tau],
            cumulative[tau]
        );
    }
}

/// `d'(0)` is 1 by definition.
#[test]
fn the_normalized_difference_is_one_at_lag_zero() {
    let mut yin = detector();
    yin.load(&sine(440.0, 1.0, RATE, 1920)).unwrap();
    yin.compute();
    assert_eq!(yin.cumulative[0], 1.0);
}

/// A sine reads its frequency within the bias of the parabola through `d'`, whose `1 / tau`
/// weight tilts a dip by at most half a sample over `tau`, `1731 * 0.5 / tau^2` cents, from the
/// band's low end (a tenth above it: a period equal to the longest searched is the one lag the
/// search leaves out) to a fifth of Nyquist, at three rates.
#[test]
fn a_sine_reads_its_frequency_from_the_bands_low_end_to_a_fifth_of_nyquist() {
    for sample_rate in [16_000.0, 44_100.0, 48_000.0] {
        let mut config = YinConfig::new(rate(sample_rate));
        config.highest = Hz::new(sample_rate / 2.0);
        let mut yin = Yin::new(config).unwrap();
        for f0 in [55.0, 110.0, 261.6, 440.0, 1000.0, sample_rate / 10.0] {
            let frame = sine(f0, 0.5, sample_rate, yin.frame_len().get());
            let (got, certainty) = voiced(yin.process(&frame).unwrap());
            let tau = sample_rate / f0;
            let bound = 1731.2 * 0.5 / (tau * tau);
            assert!(
                cents(got, f0).abs() <= bound,
                "{f0} Hz at {sample_rate}: {got} ({} cents, bound {bound})",
                cents(got, f0)
            );
            assert!(certainty > 0.99, "{f0} Hz at {sample_rate}: {certainty}");
        }
    }
}

/// The first lag under the threshold wins, though a later dip is deeper: a 110 Hz saw is periodic
/// at `T` and `2T`, and `d'` is lower at `2T`, but the dip at `T` is under the threshold.
#[test]
fn the_first_dip_under_the_threshold_beats_a_deeper_later_one() {
    let period = RATE / 110.0;
    let saw: Vec<f64> = (0..1920)
        .map(|n| 0.5 * (2.0 * (110.0 * n as f64 / RATE).fract() - 1.0))
        .collect();
    let mut yin = detector();
    yin.load(&saw).unwrap();
    yin.compute();
    let (t, t2) = (period.round() as usize, (2.0 * period).round() as usize);
    let (dip, later) = (yin.cumulative[t], yin.cumulative[t2]);
    assert!(later < dip, "precondition: {later} is not under {dip}");
    assert!(dip < yin.threshold, "precondition: {dip}");
    let (lag, _) = yin.best_lag().unwrap();
    assert!(
        (lag as f64 - period).abs() < 2.0,
        "lag {lag}, period {period}"
    );
    let (got, _) = voiced(yin.process(&saw).unwrap());
    assert!((got - 110.0).abs() < 1.0, "{got}");
}

/// The octave error is the threshold's to decide. A fundamental of amplitude `a` against a unit
/// second harmonic has `d'(T/2) = 2 a^2 / (1 + a^2)`: the mean of `d` over half a period is
/// `W (a^2 + 1)` and `d(T/2) = 2 a^2 W` (the mean of `cos` and `cos 2` over half a period is 0).
/// Under that value the first dip is at `T/2` and the frame reads `2 f0`; over it, `f0`.
#[test]
fn a_weak_fundamental_reads_the_octave_only_under_the_threshold_the_ratio_gives() {
    let f0 = 480.0;
    let ratio = |a: f64| 2.0 * a * a / (1.0 + a * a);
    let mut yin = detector();
    let len = yin.frame_len().get();

    let strong = two_harmonics(f0, 0.5, len);
    yin.load(&strong).unwrap();
    yin.compute();
    let measured = yin.cumulative[50];
    assert!(
        (measured - ratio(0.5)).abs() < 0.02,
        "d'(T/2) = {measured}, not {}",
        ratio(0.5)
    );
    // 0.4 against the threshold of 0.1: the paper's case, read as `f0`.
    let (got, _) = voiced(yin.process(&strong).unwrap());
    assert!((got - f0).abs() < 1.0, "{got}");

    let weak = two_harmonics(f0, 0.2, len);
    assert!(ratio(0.2) < 0.1 && ratio(0.2) > 0.05);
    // Under the threshold of 0.1 the dip at `T/2` is the first.
    let (got, _) = voiced(yin.process(&weak).unwrap());
    assert!(cents(got, 2.0 * f0).abs() < 10.0, "{got}");
    // A threshold under the ratio passes it by and reads `f0`.
    let mut config = YinConfig::new(rate(RATE));
    config.threshold = Normalized::new(0.05).unwrap();
    let (got, _) = voiced(Yin::new(config).unwrap().process(&weak).unwrap());
    assert!((got - f0).abs() < 1.0, "{got}");
}

/// The certainty is `1 - d'` at the chosen lag, with `d'` from the definition.
#[test]
fn the_certainty_is_one_minus_the_normalized_difference_at_the_lag() {
    let mut yin = detector();
    // A sine with a little noise: a certainty visibly under 1.
    let x: Vec<f64> = sine(300.0, 0.5, RATE, 1920)
        .iter()
        .zip(noise(1920, 7))
        .map(|(s, n)| s + 0.1 * n)
        .collect();
    let (_, cumulative) = definition(&x, yin.max_period);
    let (got, certainty) = voiced(yin.process(&x).unwrap());
    let lag = (RATE / got).round() as usize;
    let want = 1.0 - cumulative[lag];
    assert!(want < 0.99 && want > 0.5, "precondition {want}");
    assert!(
        (certainty - want).abs() < 1e-9,
        "{certainty} against {want}"
    );
}

/// A half-sample period is recovered by the parabola; the integer lag is half a sample off.
#[test]
fn parabolic_interpolation_recovers_a_half_sample_period() {
    let period = 100.5;
    let mut yin = detector();
    let x = sine(RATE / period, 1.0, RATE, 1920);
    yin.load(&x).unwrap();
    yin.compute();
    let (lag, _) = yin.best_lag().unwrap();
    assert!((lag as f64 - period).abs() > 0.4, "lag {lag}");
    assert!(
        (yin.refined_period(lag) - period).abs() < 0.05,
        "{}",
        yin.refined_period(lag)
    );
}

/// Silence, a constant and seeded white noise have no dip under the threshold, and none under
/// the global fallback's 0.5: no pitch is invented.
#[test]
fn silence_a_constant_and_white_noise_are_unvoiced() {
    let mut yin = detector();
    let len = yin.frame_len().get();
    for (name, x) in [
        ("silence", vec![0.0f64; len]),
        ("constant", vec![0.5; len]),
        ("small constant", vec![0.1; len]),
        ("large constant", vec![1234.567; len]),
        ("negative constant", vec![-0.3; len]),
        ("noise", noise(len, 1).iter().map(|v| v * 0.5).collect()),
    ] {
        assert_eq!(yin.process(&x).unwrap(), PitchReading::Unvoiced, "{name}");
    }
}

/// `d'` is a ratio: 160 dB of amplitude does not move the reading, the silence floor being
/// relative to the frame's energy.
#[test]
fn the_reading_does_not_depend_on_the_amplitude() {
    let mut yin = detector();
    let len = yin.frame_len().get();
    let loud = voiced(yin.process(&sine(440.0, 1.0, RATE, len)).unwrap());
    for amplitude in [1e-2, 1e-9] {
        let quiet = voiced(yin.process(&sine(440.0, amplitude, RATE, len)).unwrap());
        assert!((quiet.0 - loud.0).abs() < 1e-6, "{amplitude}: {quiet:?}");
        assert!((quiet.1 - loud.1).abs() < 1e-6, "{amplitude}: {quiet:?}");
    }
}

/// A detector reused over a sweep gives what a fresh one gives per frame: nothing is carried.
#[test]
fn a_reused_detector_equals_fresh_ones() {
    let mut reused = detector();
    let len = reused.frame_len().get();
    let sweep: Vec<f64> = (0..6 * len)
        .map(|n| {
            let t = n as f64 / RATE;
            0.5 * (TAU * (220.0 * t + 4_000.0 * t * t)).sin()
        })
        .collect();
    for (i, frame) in sweep.chunks(len).enumerate() {
        let fresh = detector().process(frame).unwrap();
        assert!(fresh.is_voiced(), "frame {i} precondition");
        assert_eq!(reused.process(frame).unwrap(), fresh, "frame {i}");
    }
}

/// A NaN or an infinity in a frame reads unvoiced, and the frame after it reads as it does alone.
#[test]
fn a_non_finite_frame_reads_unvoiced_and_leaves_nothing_behind() {
    let mut yin = detector();
    let len = yin.frame_len().get();
    let clean = sine(440.0, 0.5, RATE, len);
    let alone = detector().process(&clean).unwrap();
    assert!(alone.is_voiced());
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for at in [0, len / 2, len - 1] {
            let mut frame = clean.clone();
            frame[at] = bad;
            assert_eq!(yin.process(&frame).unwrap(), PitchReading::Unvoiced);
            assert_eq!(yin.process(&clean).unwrap(), alone, "{bad} at {at}");
        }
    }
    // Samples so large their squares overflow have no difference to measure either.
    let huge = vec![1e200f64; len];
    assert_eq!(yin.process(&huge).unwrap(), PitchReading::Unvoiced);
    // A tone that turns into them after its first window: the later energies overflow, the first
    // does not.
    let mut turns = clean.clone();
    turns[len / 2..].fill(1e160);
    assert_eq!(yin.process(&turns).unwrap(), PitchReading::Unvoiced);
    assert_eq!(yin.process(&clean).unwrap(), alone);
}

/// A reading is the same at `f32` and `f64`, to the float's rounding.
#[test]
fn a_frame_of_f32_reads_as_its_f64_widening() {
    let mut yin = detector();
    let x: Vec<f32> = sine(330.0, 0.5, RATE, 1920)
        .iter()
        .map(|&s| s as f32)
        .collect();
    let wide: Vec<f64> = x.iter().map(|&s| f64::from(s)).collect();
    assert_eq!(yin.process(&x).unwrap(), yin.process(&wide).unwrap());
}

#[test]
fn the_frame_is_twice_the_longest_period() {
    assert_eq!(detector().frame_len(), Samples::new(2 * 960));
    let mut config = YinConfig::new(rate(44_100.0));
    config.lowest = Hz::new(100.0);
    assert_eq!(Yin::new(config).unwrap().frame_len(), Samples::new(2 * 441));
}

#[test]
fn a_frame_of_another_length_is_refused() {
    let mut yin = detector();
    assert_eq!(
        yin.process(&[0.0f32; 100]),
        Err(YinError::FrameLength {
            expected: 1920,
            got: 100
        })
    );
    assert_eq!(
        yin.process(&[0.0f32; 1921]),
        Err(YinError::FrameLength {
            expected: 1920,
            got: 1921
        })
    );
}

#[test]
fn a_config_that_cannot_be_a_detector_is_refused() {
    let base = YinConfig::new(rate(RATE));
    let with = |edit: fn(&mut YinConfig)| {
        let mut config = base;
        edit(&mut config);
        Yin::new(config).unwrap_err()
    };
    let band = |lowest: f64, highest: f64| YinError::Band {
        lowest: Hz::new(lowest),
        highest: Hz::new(highest),
    };
    assert_eq!(
        with(|c| (c.lowest, c.highest) = (Hz::new(2000.0), Hz::new(50.0))),
        band(2000.0, 50.0)
    );
    assert_eq!(with(|c| c.lowest = Hz::new(0.0)), band(0.0, 2000.0));
    assert_eq!(with(|c| c.lowest = Hz::new(-5.0)), band(-5.0, 2000.0));
    assert!(matches!(
        with(|c| c.lowest = Hz::new(f64::NAN)),
        YinError::Band { lowest, .. } if lowest.get().is_nan()
    ));
    assert_eq!(
        with(|c| c.highest = Hz::new(f64::INFINITY)),
        band(50.0, f64::INFINITY)
    );
    // Both periods are 48 samples (48.5 and 48.05, rounded down): no lag between them.
    assert_eq!(
        with(|c| (c.lowest, c.highest) = (Hz::new(990.0), Hz::new(999.0))),
        band(990.0, 999.0)
    );
    assert_eq!(
        with(|c| c.highest = Hz::new(30_000.0)),
        YinError::AboveNyquist {
            highest: Hz::new(30_000.0),
            nyquist: Hz::new(24_000.0)
        }
    );
    assert_eq!(
        with(|c| c.lowest = Hz::new(0.5)),
        YinError::Period { samples: 96_000 }
    );
    for threshold in [0.005, 0.6] {
        let threshold = Normalized::new(threshold).unwrap();
        assert_eq!(
            with_threshold(base, threshold),
            YinError::Threshold(threshold)
        );
    }
    // The ends of the thresholds are taken.
    for threshold in [0.01, 0.5] {
        let mut config = base;
        config.threshold = Normalized::new(threshold).unwrap();
        assert!(Yin::new(config).is_ok());
    }
}

fn with_threshold(mut config: YinConfig, threshold: Normalized) -> YinError {
    config.threshold = threshold;
    Yin::new(config).unwrap_err()
}
