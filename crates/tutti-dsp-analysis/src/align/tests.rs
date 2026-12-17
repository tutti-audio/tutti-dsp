use super::*;
use realfft::RealFftPlanner;
use tutti_dsp_fixtures::noise;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

/// `x` delayed by `delay` samples (negative: advanced), same length.
fn shifted(x: &[f64], delay: isize) -> Vec<f64> {
    (0..x.len() as isize)
        .map(|n| {
            usize::try_from(n - delay)
                .ok()
                .and_then(|i| x.get(i))
                .copied()
                .unwrap_or(0.0)
        })
        .collect()
}

fn find(reference: &[f64], take: &[f64], max_lag: usize) -> Alignment {
    let config = AlignConfig::new(Samples::new(max_lag));
    align(reference, take, SampleRate::HZ_48000, &config).unwrap()
}

/// The lag plain cross-correlation picks for the same pair.
fn plain_lag(reference: &[f64], take: &[f64], max_lag: usize) -> isize {
    let size = (reference.len() + take.len() - 1).next_power_of_two();
    let mut out = vec![0.0; size];
    Correlator::<f64>::new(size)
        .unwrap()
        .correlate(take, reference, &mut out)
        .unwrap();
    LagView::new(
        &out,
        Samples::new(reference.len() - 1),
        Samples::new(take.len() - 1),
    )
    .unwrap()
    .peak_within(Samples::new(max_lag))
    .unwrap()
    .lag
}

fn band(low: f64, high: f64) -> Option<LineRange<NonNegativeHz>> {
    LineRange::new(NonNegativeHz::new(low)?, NonNegativeHz::new(high)?)
}

/// A uniform value in `lo..hi` from a splitmix sample in `-1..1`.
fn between(sample: f64, lo: f64, hi: f64) -> f64 {
    lo + (sample + 1.0) / 2.0 * (hi - lo)
}

/// A signal that fills the band, evaluable at fractional times: four hundred sines with seeded
/// frequencies below 0.4 cycles per sample.
fn sines(len: usize, delay: f64) -> Vec<f64> {
    let draws = noise(1200, 9);
    let partials: Vec<(f64, f64, f64)> = draws
        .chunks(3)
        .map(|d| {
            (
                between(d[0], 0.02, 0.4),
                between(d[1], 0.0, core::f64::consts::TAU),
                between(d[2], 0.5, 1.0),
            )
        })
        .collect();
    (0..len)
        .map(|n| {
            let t = n as f64 - delay;
            partials
                .iter()
                .map(|&(f, p, a)| a * (core::f64::consts::TAU * f * t + p).sin())
                .sum()
        })
        .collect()
}

/// A sine of `amp` and the given period, in samples, added to `x`.
fn with_tone(mut x: Vec<f64>, amp: f64, period: f64, phase: f64) -> Vec<f64> {
    for (n, v) in x.iter_mut().enumerate() {
        *v += amp * (core::f64::consts::TAU * n as f64 / period + phase).sin();
    }
    x
}

/// White noise with everything outside `low..high` (cycles per sample) removed in the frequency
/// domain.
fn band_noise(len: usize, seed: u64, low: f64, high: f64) -> Vec<f64> {
    let mut planner = RealFftPlanner::<f64>::new();
    let (forward, inverse) = (planner.plan_fft_forward(len), planner.plan_fft_inverse(len));
    let mut input = noise(len, seed);
    let mut bins = forward.make_output_vec();
    forward.process(&mut input, &mut bins).unwrap();
    for (k, b) in bins.iter_mut().enumerate() {
        let f = k as f64 / len as f64;
        if f < low || f > high {
            *b = Complex::new(0.0, 0.0);
        }
    }
    let mut out = vec![0.0; len];
    inverse.process(&mut bins, &mut out).unwrap();
    out
}

/// Noise through two one-pole lowpasses: a spectrum falling 12 dB per octave, some 70 dB from the
/// lowest bins to the highest.
fn tilted_noise(len: usize, seed: u64) -> Vec<f64> {
    let (mut a, mut b) = (0.0f64, 0.0f64);
    noise(len, seed)
        .into_iter()
        .map(|x| {
            a = 0.95 * a + x;
            b = 0.95 * b + a;
            b
        })
        .collect()
}

/// A take delayed by a whole number of samples is found at exactly that lag, either sign, short or
/// long, with a distinct peak.
#[test]
fn a_delayed_copy_is_found_at_exactly_its_delay() {
    let x = noise(4096, 1);
    for delay in [0isize, 1, -1, 123, -123, 1500, -1500] {
        let found = find(&x, &shifted(&x, delay), 2000);
        assert_eq!(found.lag, delay, "delay {delay}");
        assert!(
            found.offset.abs() < 0.05,
            "delay {delay}: offset {}",
            found.offset
        );
        assert!(
            found.confidence.get() > 0.8,
            "delay {delay}: {:?}",
            found.confidence
        );
    }
}

/// The phase of a pure delay `d` is `e^{-j w d}`, so the phase-transformed correlation is a unit
/// impulse at `d`: with the floor, a bin of magnitude `m` is cut to `m / (m + floor)`, and the
/// impulse's height is the mean of that over the bins, at least `1 - epsilon`, with no other lag
/// above a few hundredths. The take is the reference preceded by `d` zeros, so the delay is exactly
/// circular on the padded transform.
#[test]
fn the_phase_transform_of_a_pure_delay_is_a_unit_impulse() {
    let reference = noise(1000, 3);
    for delay in [0usize, 17, 250] {
        let mut take = vec![0.0; delay];
        take.extend_from_slice(&reference);
        let circular =
            phase_transform_correlation(&reference, &take, SampleRate::HZ_48000, None).unwrap();
        assert!(
            circular[delay] > 0.97 && circular[delay] <= 1.0 + 1e-9,
            "delay {delay}: height {}",
            circular[delay]
        );
        let side = circular
            .iter()
            .enumerate()
            .filter(|&(k, _)| k != delay)
            .map(|(_, v)| v.abs())
            .fold(0.0f64, f64::max);
        assert!(side < 0.05, "delay {delay}: sidelobe {side}");
    }
}

/// A band-limited signal delayed by a fraction of a sample is recovered to within a tenth of a
/// sample by the parabolic refinement.
#[test]
fn a_fractional_delay_is_recovered_within_a_tenth_of_a_sample() {
    for delay in [10.5f64, 3.25, -7.75, 100.5] {
        let found = find(&sines(4096, 0.0), &sines(4096, delay), 300);
        let err = (found.delay_samples() - delay).abs();
        assert!(err < 0.1, "delay {delay}: found {}", found.delay_samples());
    }
}

/// Scaling either input by a large or tiny gain changes neither lag nor confidence: the floor is
/// relative to the spectrum's own level. The inputs carry a hum, so that a weighting that falls
/// back to energy at low level (plain correlation) would follow the hum, not the delay.
#[test]
fn scaling_an_input_changes_nothing() {
    let x = noise(8192, 2);
    let reference = with_tone(x.clone(), 3.0, 480.0, 0.0);
    let take = with_tone(shifted(&x, 77), 3.0, 480.0, 1.3);
    let base = find(&reference, &take, 1000);
    assert_eq!(base.lag, 77);
    let scaled = |v: &[f64], g: f64| v.iter().map(|s| s * g).collect::<Vec<f64>>();
    for (gr, gt) in [
        (1000.0f64, 1.0f64),
        (1.0, 1000.0),
        (1e-6, 1.0),
        (1.0, 1e-6),
        (1e-6, 1e-6),
    ] {
        let found = find(&scaled(&reference, gr), &scaled(&take, gt), 1000);
        assert_eq!(found.lag, 77, "gains {gr}, {gt}");
        let drift = (found.confidence.get() - base.confidence.get()).abs();
        assert!(drift < 0.02, "gains {gr}, {gt}: drift {drift}");
    }
}

/// A loud interferer (a tone with its own phase in each take) steals plain cross-correlation; the
/// phase transform weights every bin alike and keeps the delay.
#[test]
fn phat_keeps_the_delay_where_plain_correlation_follows_a_hum() {
    let x = noise(8192, 2);
    let reference = with_tone(x.clone(), 10.0, 480.0, 0.0);
    let take = with_tone(shifted(&x, 77), 10.0, 480.0, 1.3);
    assert_ne!(
        plain_lag(&reference, &take, 1000),
        77,
        "plain no longer fails"
    );
    let found = find(&reference, &take, 1000);
    assert_eq!(found.lag, 77);
    assert!(found.confidence.get() > 0.3, "{:?}", found.confidence);
}

/// The same on a source whose spectrum falls 12 dB per octave, with a hum well above it:
/// whitening has to span the source's own dynamic range.
#[test]
fn phat_keeps_the_delay_of_a_steeply_tilted_source_under_a_hum() {
    let x = tilted_noise(8192, 21);
    let reference = with_tone(x.clone(), 100.0, 480.0, 0.0);
    let take = with_tone(shifted(&x, 77), 100.0, 480.0, 1.3);
    assert_ne!(
        plain_lag(&reference, &take, 1000),
        77,
        "plain no longer fails"
    );
    let found = find(&reference, &take, 1000);
    assert_eq!(found.lag, 77);
    assert!(found.confidence.get() > 0.5, "{:?}", found.confidence);
}

/// A band keeps what two takes share: a narrow common signal under independent broadband noise is
/// sharper within the band than outside it.
#[test]
fn a_band_limit_leaves_out_what_does_not_correlate() {
    let n = 2048;
    let draws = noise(24, 31);
    let partials: Vec<(f64, f64)> = draws
        .chunks(2)
        .map(|d| {
            (
                between(d[0], 0.04, 0.08),
                between(d[1], 0.0, core::f64::consts::TAU),
            )
        })
        .collect();
    let common = |t: f64| -> f64 {
        partials
            .iter()
            .map(|&(f, p)| (core::f64::consts::TAU * f * t + p).sin())
            .sum()
    };
    let (a, b) = (noise(n, 41), noise(n, 42));
    let reference: Vec<f64> = (0..n).map(|i| 3.0 * a[i] + common(i as f64)).collect();
    let take: Vec<f64> = (0..n)
        .map(|i| 3.0 * b[i] + common(i as f64 - 77.0))
        .collect();

    let open = AlignConfig::new(Samples::new(500));
    let banded = AlignConfig {
        band: band(0.03, 0.09),
        ..open
    };
    // A rate of one sample per second: the band is cycles per sample.
    let rate = SampleRate::new(1.0).unwrap();
    let open = align(&reference, &take, rate, &open).unwrap();
    let banded = align(&reference, &take, rate, &banded).unwrap();
    assert_eq!(banded.lag, 77);
    assert!(
        banded.confidence.get() > 2.0 * open.confidence.get(),
        "banded {:?}, open {:?}",
        banded.confidence,
        open.confidence
    );
}

/// Out-of-band energy does not set the level: with a bin a million times stronger outside the
/// band, the in-band bins still come out at unit magnitude (to the floor), and out-of-band bins
/// are zero.
#[test]
fn out_of_band_energy_does_not_set_the_level() {
    // 9 bins of a 16-point transform; at rate 16, bin `k` is `k` Hz.
    let mut bins = vec![Complex::new(3.0f64, -4.0); 9];
    bins[1] = Complex::new(5.0e6, 0.0);
    let rate = SampleRate::new(16.0).unwrap();
    assert!(phase_transform(
        SpectrumMut::new(&mut bins),
        band(4.0, 6.0),
        rate
    ));
    for (k, bin) in bins.iter().enumerate() {
        if (4..=6).contains(&k) {
            assert!((magnitude(*bin) - 1.0).abs() < 1e-3, "bin {k}: {bin}");
            assert!((bin.re - 0.6).abs() < 1e-3 && (bin.im + 0.8).abs() < 1e-3);
        } else {
            assert_eq!(*bin, Complex::new(0.0, 0.0), "bin {k}");
        }
    }
}

/// A bin of magnitude `m` is cut to `m / (m + floor)`, the floor being 1e-4 of the strongest
/// in-band bin: a bin at the floor reads one half and a bin far below it stays far below, damped
/// and not boosted.
#[test]
fn a_bin_below_the_floor_is_damped_not_boosted() {
    let mut bins = vec![
        Complex::new(1.0f64, 0.0),
        Complex::new(1e-4, 0.0),
        Complex::new(1e-8, 0.0),
    ];
    let rate = SampleRate::new(4.0).unwrap();
    assert!(phase_transform(SpectrumMut::new(&mut bins), None, rate));
    // floor = 1e-4 of 1: m / (m + 1e-4).
    assert!((bins[0].re - 1.0 / (1.0 + 1e-4)).abs() < 1e-12);
    assert!((bins[1].re - 0.5).abs() < 1e-12);
    assert!((bins[2].re - 1e-8 / (1e-8 + 1e-4)).abs() < 1e-12);
}

/// A decaying, reverb-like filter on the take leaves the lag where it was.
#[test]
fn a_decaying_filter_on_the_take_keeps_the_lag() {
    let x = noise(8192, 4);
    let delayed = shifted(&x, 77);
    let taps: Vec<f64> = (0..64).map(|k| 0.9f64.powi(k)).collect();
    let take: Vec<f64> = (0..delayed.len())
        .map(|n| {
            taps.iter()
                .enumerate()
                .filter(|&(k, _)| k <= n)
                .map(|(k, h)| h * delayed[n - k])
                .sum()
        })
        .collect();
    let found = find(&x, &take, 1000);
    assert_eq!(found.lag, 77);
    assert!(found.confidence.get() > 0.5, "{:?}", found.confidence);
}

/// Only lags within the bound are chosen, the bound itself included; a window of one lag has no
/// competitor and reads no confidence.
#[test]
fn the_max_lag_bound_is_respected() {
    let x = noise(2048, 6);
    let take = shifted(&x, 200);
    assert_eq!(find(&x, &take, 200).lag, 200);
    let found = find(&x, &take, 150);
    assert!(found.lag.abs() <= 150, "lag {}", found.lag);
    let one = find(&x, &x, 0);
    assert_eq!(one.lag, 0);
    assert_eq!(one.confidence.get(), 0.0);
}

/// A peak that spans several lags (a band-limited signal, a perfect delay) still reads as clear:
/// the flanks of its lobe are not a second peak.
#[test]
fn a_wide_peak_is_not_its_own_runner_up() {
    let config = AlignConfig {
        max_lag: Samples::new(300),
        band: band(1000.0, 4000.0),
    };
    let x = band_noise(4096, 5, 1000.0 / 48_000.0, 4000.0 / 48_000.0);
    let rate = SampleRate::HZ_48000;
    let clean = align(&x, &shifted(&x, 40), rate, &config).unwrap();
    assert_eq!(clean.lag, 40);
    assert!(clean.confidence.get() > 0.7, "{:?}", clean.confidence);

    let (n1, n2) = (noise(4096, 6), noise(4096, 7));
    let reference: Vec<f64> = x.iter().zip(&n1).map(|(a, b)| a + 0.5 * b).collect();
    let take: Vec<f64> = shifted(&x, 40)
        .iter()
        .zip(&n2)
        .map(|(a, b)| a + 0.5 * b)
        .collect();
    let noisy = align(&reference, &take, rate, &config).unwrap();
    assert_eq!(noisy.lag, 40);
    assert!(noisy.confidence.get() > 0.7, "{:?}", noisy.confidence);
}

/// The lobe rule on hand-made profiles (peak at index 5, lag = index): ripple above half height
/// stays in the lobe, the flank beyond half height is walked down before the runner-up is read, an
/// exact tie at the top does not read as zero, and a lobe that fills the window has no runner-up.
#[test]
fn the_lobe_rule_on_made_up_profiles() {
    let read = |profile: &[f64], lag: isize| {
        let hi = profile.len() as isize - 1;
        distinctness(
            |l| {
                profile
                    .get(l as usize)
                    .copied()
                    .unwrap_or(f64::NEG_INFINITY)
            },
            lag,
            profile[lag as usize],
            (0, hi),
        )
        .get()
    };
    let ripple = [
        0.0, 0.0, 0.1, 0.5, 0.9, 1.0, 0.9, 0.95, 0.7, 0.3, 0.1, 0.35, 0.1,
    ];
    assert!((read(&ripple, 5) - 0.65).abs() < 1e-12);
    let flank = [0.0, 0.0, 0.1, 0.4, 0.8, 1.0, 0.8, 0.45, 0.3, 0.1, 0.25, 0.1];
    assert!((read(&flank, 5) - 0.75).abs() < 1e-12);
    let tie = [0.0, 0.1, 0.6, 1.0, 1.0, 0.6, 0.1, 0.0, 0.2, 0.0];
    assert!((read(&tie, 3) - 0.8).abs() < 1e-12);
    assert_eq!(read(&[1.0, 0.9, 0.8], 0), 0.0);
    // The lobe ends where the values fall under half the peak: 0.7 and 0.75 are inside it, and
    // the runner-up is the 0.2 beyond the 0.3 that ends it.
    let shoulder = [0.0, 0.0, 0.1, 0.4, 0.8, 1.0, 0.7, 0.75, 0.3, 0.1, 0.2, 0.1];
    assert!((read(&shoulder, 5) - 0.8).abs() < 1e-12);
    // Under half the peak the lobe is over: the 0.45 after the 0.4 is the runner-up.
    assert!((read(&[1.0, 0.4, 0.45, 0.2], 0) - 0.55).abs() < 1e-12);
    // The walk down a flank stops at a level stretch, which is the runner-up.
    assert!((read(&[1.0, 0.3, 0.3, 0.2, 0.1], 0) - 0.7).abs() < 1e-12);
    // A peak of zero is no peak, though every other value is under it.
    assert_eq!(read(&[-1.0, 0.0, -3.0, -0.5], 1), 0.0);
    // A value at exactly half the peak is still inside the lobe.
    assert_eq!(read(&[1.0, 0.5, 0.6, 0.2], 0), 0.0);
    // No peak above zero is no distinct peak, and a negative runner-up reads as zero.
    assert_eq!(read(&[-1.0, -2.0], 0), 0.0);
    assert_eq!(read(&[0.5, 0.1, -3.0, 0.0, -0.4], 0), 1.0);
}

/// Unrelated noise has no distinct peak. Over the roughly 2000 lags of the window the top two of
/// that many Gaussian-like values differ by about `1 / sqrt(2 ln n)` of a deviation against a
/// maximum near `3.5` deviations, so confidence sits near 0.07; the bound allows four times that.
#[test]
fn unrelated_noise_has_low_confidence() {
    for seed in 10..14 {
        let found = find(&noise(8192, seed), &noise(8192, seed + 100), 1000);
        assert!(
            found.confidence.get() < 0.3,
            "seed {seed}: {:?}",
            found.confidence
        );
    }
}

/// The offset is the parabola's only where three points around the peak lie inside the overlap: a
/// peak at the last lag the take can be late has no neighbour after it and reads zero.
#[test]
fn the_offset_is_zero_at_the_edge_of_the_overlap() {
    let found = find(&[1.0], &[0.0, 0.0, 0.0, 5.0], 10);
    assert_eq!(found.lag, 3);
    assert_eq!(found.offset, 0.0);
}

/// Two signals of one sample each have a correlation of one point, which the transform pads to two.
#[test]
fn two_single_samples_align_at_lag_zero() {
    let config = AlignConfig::new(Samples::new(4));
    let found = align(&[2.0f64], &[3.0], SampleRate::HZ_48000, &config).unwrap();
    assert_eq!((found.lag, found.offset), (0, 0.0));
}

/// An `f32` pair is found at the same lag.
#[test]
fn an_f32_pair_is_found_at_its_delay() {
    let x: Vec<f32> = noise(4096, 1).into_iter().map(|v| v as f32).collect();
    let mut take = vec![0.0f32; 123];
    take.extend_from_slice(&x);
    let config = AlignConfig::new(Samples::new(500));
    let found = align(&x, &take, SampleRate::HZ_48000, &config).unwrap();
    assert_eq!(found.lag, 123);
    assert!(found.confidence.get() > 0.8);
}

/// The delay in samples and seconds.
#[test]
fn the_delay_converts_to_samples_and_seconds() {
    let found = Alignment {
        lag: 48,
        offset: 0.25,
        confidence: Normalized::clamped(1.0),
    };
    assert_eq!(found.delay_samples(), 48.25);
    assert!((found.delay(SampleRate::HZ_48000).get() - 48.25 / 48_000.0).abs() < 1e-12);
    assert_eq!(
        Alignment {
            lag: -3,
            offset: -0.5,
            ..found
        }
        .delay_samples(),
        -3.5
    );
}

/// An offline call refuses what it cannot read, by name.
#[test]
fn bad_inputs_are_named_errors() {
    let x = noise(64, 1);
    let config = AlignConfig::new(Samples::new(10));
    let rate = SampleRate::HZ_48000;
    assert_eq!(
        align(&[], &x, rate, &config),
        Err(AlignError::Empty(AlignInput::Reference))
    );
    assert_eq!(
        align(&x, &[], rate, &config),
        Err(AlignError::Empty(AlignInput::Take))
    );
    let mut bad = x.clone();
    bad[5] = f64::NAN;
    let mut worse = x.clone();
    worse[2] = f64::INFINITY;
    assert_eq!(
        align(&bad, &worse, rate, &config),
        Err(AlignError::NonFinite {
            input: AlignInput::Reference,
            index: 5
        })
    );
    assert_eq!(
        align(&x, &worse, rate, &config),
        Err(AlignError::NonFinite {
            input: AlignInput::Take,
            index: 2
        })
    );
    let high = AlignConfig {
        band: band(100.0, 24_001.0),
        ..config
    };
    assert!(matches!(
        align(&x, &x, rate, &high),
        Err(AlignError::AboveNyquist { .. })
    ));
    let edge = AlignConfig {
        band: band(100.0, 24_000.0),
        ..config
    };
    assert!(align(&x, &x, rate, &edge).is_ok());
    assert_eq!(
        align(&[0.0; 16], &x, rate, &config),
        Err(AlignError::NoSignal)
    );
    // Bins of a 128-point transform at 1 Hz are 1/128 Hz apart: 0.003..0.004 holds none.
    let none = AlignConfig {
        band: band(0.003, 0.004),
        ..config
    };
    assert_eq!(
        align(&x, &x, SampleRate::new(1.0).unwrap(), &none),
        Err(AlignError::NoSignal)
    );
}

/// A band edge is a frequency from 0 up that is finite; none clamps.
#[test]
fn a_band_edge_is_finite_and_not_negative() {
    check_range_contract(&RangeContract {
        new: NonNegativeHz::new,
        get: NonNegativeHz::get,
        valid: &[0.0, 0.5, 24_000.0, f64::MAX],
        invalid: &[
            -1.0,
            -f64::MIN_POSITIVE,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ],
    });
    assert_eq!(NonNegativeHz::new(440.0).unwrap().hz(), Hz::new(440.0));
}
