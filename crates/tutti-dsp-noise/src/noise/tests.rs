use tutti_dsp_fixtures::{moments, welch};

use super::*;

/// The length of one Welch segment, a power of two.
const SEGMENT: usize = 1 << 14;
/// The segments averaged: 512 of them, 8.4 million samples.
const SEGMENTS: usize = 512;
/// The standard deviations a tolerance spans.
const SIGMAS: f64 = 5.0;
/// The variance of the white stream, uniform in `[-1, 1)`.
const WHITE_VARIANCE: f64 = 1.0 / 3.0;

/// The Hann-windowed periodogram of `SEGMENTS` consecutive segments of `noise`, averaged per bin
/// and normalised by the window's energy, so a white stream of variance `v` reads `v` in every
/// interior bin.
fn spectrum(noise: &mut Noise<f64>) -> Vec<f64> {
    let mut x = vec![0.0; SEGMENT * SEGMENTS];
    noise.process(&mut x);
    welch(&x, SEGMENT, SEGMENT)
}

/// The mean of `psd` over the bins `lo..hi`.
fn band(psd: &[f64], lo: usize, hi: usize) -> f64 {
    psd[lo..hi].iter().sum::<f64>() / (hi - lo) as f64
}

/// The standard deviation, relative, of a band mean of `bins` bins over `SEGMENTS` segments.
///
/// Each periodogram bin is exponentially distributed about its expectation (a chi-squared of
/// two degrees of freedom), a relative standard deviation of 1 over each segment. A band mean
/// over a spectrum that varies as a power law across the octave is at most 1.2 times the
/// variance of a flat one (`1.04` for `1/f`, `1.17` for `1/f^2`). The Hann window correlates
/// the power of bins 1 and 2 apart by `(2/3)^2` and `(1/6)^2`, which inflates the variance of a
/// sum of bins by `1 + 2 (4/9) + 2 (1/36) < 2`.
fn relative_deviation(bins: usize) -> f64 {
    (1.2 * 2.0 / (bins * SEGMENTS) as f64).sqrt()
}

/// A tolerance in dB for the ratio of two band means of `bins` bins each, `SIGMAS` deviations
/// wide: the ratio's relative deviation is the two bands' in quadrature.
fn ratio_tolerance_db(bins: usize) -> f64 {
    let relative = SIGMAS * 2.0f64.sqrt() * relative_deviation(bins);
    10.0 * (1.0 + relative).log10()
}

fn decibels(ratio: f64) -> f64 {
    10.0 * ratio.log10()
}

/// `(re, im)` of `a b`.
fn times(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

/// `(re, im)` of `1 / (1 - pole z^-1)` at the angular frequency `w`, with `z^-1 = e^{-jw}`.
fn one_pole(pole: f64, w: f64) -> (f64, f64) {
    let (re, im) = (1.0 - pole * w.cos(), pole * w.sin());
    let norm = re * re + im * im;
    (re / norm, -im / norm)
}

/// The squared magnitude of Kellet's refined pink filter at `w` radians a sample, from its
/// published coefficients: the white sample times 0.5362 plus the six one-pole sections
/// `g / (1 - p z^-1)` and a term of 0.115926, each of those delayed by a sample, all times 0.11.
fn pink_power(w: f64) -> f64 {
    const POLES: [f64; 6] = [0.99886, 0.99332, 0.969, 0.8665, 0.55, -0.7616];
    const GAINS: [f64; 6] = [
        0.055_517_9,
        0.075_075_9,
        0.153_852,
        0.310_485_6,
        0.532_952_2,
        -0.016_898,
    ];
    let delay = (w.cos(), -w.sin());
    let mut sum = (0.5362, 0.0);
    for (pole, gain) in POLES.into_iter().zip(GAINS) {
        let section = times(delay, one_pole(pole, w));
        sum = (sum.0 + gain * section.0, sum.1 + gain * section.1);
    }
    sum = (sum.0 + 0.115_926 * delay.0, sum.1 + 0.115_926 * delay.1);
    0.11 * 0.11 * (sum.0 * sum.0 + sum.1 * sum.1)
}

/// The squared magnitude of the brown integrator at `w`: `0.02 / (1 - (1 - 2^-9) z^-1)`.
fn brown_power(w: f64) -> f64 {
    let (re, im) = one_pole(1.0 - 1.0 / 512.0, w);
    0.02 * 0.02 * (re * re + im * im)
}

/// The squared magnitude of the first difference `1 - z^-1` at `w`: `4 sin^2(w/2)`.
fn difference_power(w: f64) -> f64 {
    let s = (w / 2.0).sin();
    4.0 * s * s
}

/// Blue is the first difference of pink: the pink filter's power times the difference's.
fn blue_power(w: f64) -> f64 {
    pink_power(w) * difference_power(w)
}

/// Violet is half the first difference of white: a quarter of the difference's power.
fn violet_power(w: f64) -> f64 {
    0.25 * difference_power(w)
}

/// Asserts that the power of `psd` in each octave band between the bin `edges` is `SIGMAS`
/// statistical deviations of the band's expected power, which is the white variance times the
/// filter's `power` at the bin frequencies.
#[track_caller]
fn assert_levels(psd: &[f64], edges: &[usize], power: impl Fn(f64) -> f64) {
    for pair in edges.windows(2) {
        let (lo, hi) = (pair[0], pair[1]);
        let expected = (lo..hi)
            .map(|k| WHITE_VARIANCE * power(core::f64::consts::TAU * k as f64 / SEGMENT as f64))
            .sum::<f64>()
            / (hi - lo) as f64;
        let got = band(psd, lo, hi);
        let relative = (got / expected - 1.0).abs();
        let bound = SIGMAS * relative_deviation(hi - lo);
        assert!(
            relative < bound,
            "bins {lo}..{hi}: {got:e} against {expected:e}, off by {relative}, bound {bound}"
        );
    }
}

/// White noise is uniform in `[-1, 1)`, so its mean over `N` samples has a standard deviation
/// of `sqrt(1 / (3 N))`; the mean over 2^20 samples is within `SIGMAS` of 0.
#[test]
fn white_has_a_mean_of_zero_within_its_standard_error() {
    let n = 1 << 20;
    let mut noise = Noise::<f64>::new(NoiseColour::White, 1);
    let mean = (0..n).map(|_| noise.tick()).sum::<f64>() / n as f64;
    let bound = SIGMAS * (1.0 / (3.0 * n as f64)).sqrt();
    assert!(mean.abs() < bound, "{mean} against {bound}");
}

/// White noise is bounded by `[-1, 1)`.
#[test]
fn white_stays_in_the_open_unit_interval() {
    let mut noise = Noise::<f32>::new(NoiseColour::White, 2);
    for _ in 0..100_000 {
        let w = noise.tick();
        assert!((-1.0..1.0).contains(&w), "{w}");
    }
}

/// The band power of white noise is its variance, 1/3, in every eighth of the spectrum.
#[test]
fn white_band_power_is_flat_at_one_third() {
    let psd = spectrum(&mut Noise::new(NoiseColour::White, 3));
    let bins = SEGMENT / 2 / 8;
    let bound = SIGMAS * relative_deviation(bins) / 3.0;
    for k in 0..8 {
        let p = band(&psd, k * bins + 1, (k + 1) * bins);
        assert!(
            (p - 1.0 / 3.0).abs() < bound,
            "band {k}: {p} against {bound}"
        );
    }
}

/// The ratio of the power in adjacent octaves between bins `first` and `last` of the
/// periodogram of `noise`, in dB, with the tolerance the run's length allows.
fn octave_slopes(noise: &mut Noise<f64>, first: usize, last: usize) -> (Vec<f64>, f64) {
    let psd = spectrum(noise);
    let mut edges = vec![first];
    while *edges.last().unwrap() < last {
        edges.push(edges.last().unwrap() * 2);
    }
    let powers: Vec<f64> = edges.windows(2).map(|w| band(&psd, w[0], w[1])).collect();
    let slopes = powers.windows(2).map(|p| decibels(p[1] / p[0])).collect();
    (slopes, ratio_tolerance_db(first))
}

/// Pink noise's power per bin falls by `10 log10(2)` = 3.01 dB each octave from bin 32 (94 Hz
/// at 48 kHz) to bin 512 (1.5 kHz). The tolerance is the run's statistical bound for the
/// narrowest band plus 0.1 dB, the most the filter's own transfer function departs from the
/// slope over these octaves (0.09 dB at the worst, evaluated at the bins); above 3 kHz it
/// departs by more, by 0.27 dB in the octave to 3 kHz and 1.8 dB in the last, which this
/// test does not claim.
#[test]
fn pink_power_falls_three_db_an_octave() {
    let (slopes, tolerance) = octave_slopes(&mut Noise::new(NoiseColour::Pink, 4), 32, 512);
    assert_eq!(slopes.len(), 3);
    for (k, s) in slopes.iter().enumerate() {
        assert!(
            (s + decibels(2.0)).abs() < tolerance + 0.1,
            "octave {k}: {s} dB, tolerance {tolerance}"
        );
    }
}

/// Brown noise's power per bin falls by `10 log10(4)` = 6.02 dB each octave from bin 64 (188 Hz)
/// to bin 1024 (3 kHz). Beside the statistical bound, the integrator departs from `1/w^2` by
/// its leak, a relative `(2^-9)^2 / w^2` at the lowest edge (`w = 2 pi 64 / 16384`) and by its
/// sampling, a relative `w^2 / 12` at the highest (`w = 2 pi 1024 / 16384`); the bound adds
/// both.
#[test]
fn brown_power_falls_six_db_an_octave() {
    let (slopes, tolerance) = octave_slopes(&mut Noise::new(NoiseColour::Brown, 5), 64, 1024);
    assert_eq!(slopes.len(), 3);
    let w = |bin: f64| core::f64::consts::TAU * bin / SEGMENT as f64;
    let leak = (1.0 / 512.0f64).powi(2) / w(64.0).powi(2);
    let sampling = w(1024.0).powi(2) / 12.0;
    let bend = decibels(1.0 + leak + sampling);
    for (k, s) in slopes.iter().enumerate() {
        assert!(
            (s + decibels(4.0)).abs() < tolerance + bend,
            "octave {k}: {s} dB, tolerance {tolerance} + {bend}"
        );
    }
}

/// The leak bounds the integrator: `|y| <= 0.02 / 2^-9` for white of magnitude at most 1, so a
/// long run never leaves `[-10.24, 10.24]`, and its mean is within `SIGMAS` standard errors of
/// 0. The mean's standard error uses the integrator's correlation time `1 / (1 - a)` = 512
/// samples: an effective count of `N / (2 * 512)`, over the stationary variance
/// `0.02^2 / 3 / (1 - a^2)`.
#[test]
fn brown_is_bounded_and_does_not_drift() {
    let n = 1 << 22;
    let mut noise = Noise::<f64>::new(NoiseColour::Brown, 6);
    let (mut sum, mut peak) = (0.0f64, 0.0f64);
    for _ in 0..n {
        let y = noise.tick();
        sum += y;
        peak = peak.max(y.abs());
    }
    assert!(peak < 10.24, "{peak}");
    let a = 1.0 - 1.0 / 512.0;
    let variance = 0.02 * 0.02 / 3.0 / (1.0 - a * a);
    let bound = SIGMAS * (variance * 2.0 * 512.0 / n as f64).sqrt();
    assert!(
        (sum / n as f64).abs() < bound,
        "{} against {bound}",
        sum / n as f64
    );
}

/// The same seed is the same stream, and `restart` replays it from the start; another seed is
/// another stream.
#[test]
fn the_same_seed_gives_the_same_samples() {
    for colour in COLOURS {
        let take = |noise: &mut Noise<f32>| (0..256).map(|_| noise.tick()).collect::<Vec<_>>();
        let mut a = Noise::<f32>::new(colour, 77);
        let first = take(&mut a);
        assert_eq!(first, take(&mut Noise::<f32>::new(colour, 77)));
        a.restart();
        assert_eq!(first, take(&mut a));
        assert_ne!(first, take(&mut Noise::<f32>::new(colour, 78)));
    }
}

/// Pink power in every octave from bin 32 to the Nyquist rate is the white variance times the
/// published filter's response there, within the run's statistical bound: this pins the level and
/// the six poles, which the slope tests do not (a pole moved from 0.8665 to 0.84 keeps the slope
/// within their tolerance).
#[test]
fn pink_power_is_the_published_filters_level_in_every_octave() {
    let psd = spectrum(&mut Noise::new(NoiseColour::Pink, 4));
    assert_levels(
        &psd,
        &[32, 64, 128, 256, 512, 1024, 2048, 4096, 8192],
        pink_power,
    );
}

/// The published response falls 3.01 dB an octave to within 0.16 dB of a straight line from 47 Hz
/// to 1.5 kHz at 48 kHz, as the docs of `NoiseColour::Pink` say.
#[test]
fn the_pink_filter_is_a_three_db_slope_within_the_stated_band() {
    let w = |hz: f64| core::f64::consts::TAU * hz / 48_000.0;
    let line: Vec<(f64, f64)> = (0..=200)
        .map(|i| {
            let octaves = i as f64 / 200.0 * (1_500.0f64 / 47.0).log2();
            (
                octaves,
                decibels(pink_power(w(47.0 * 2.0f64.powf(octaves)))) + 3.0103 * octaves,
            )
        })
        .collect();
    let mean = line.iter().map(|p| p.1).sum::<f64>() / line.len() as f64;
    let worst = line.iter().map(|p| (p.1 - mean).abs()).fold(0.0, f64::max);
    assert!(worst < 0.16, "{worst} dB");
}

/// Brown power from bin 64 to the Nyquist rate is the white variance times `0.02^2 / |1 - a
/// z^-1|^2`, `a = 1 - 2^-9`, within the run's statistical bound: this pins the gain, which the
/// slope tests do not (0.02 to 0.05 keeps the slope).
#[test]
fn brown_power_is_the_leaky_integrators_level_in_every_octave() {
    let psd = spectrum(&mut Noise::new(NoiseColour::Brown, 5));
    assert_levels(
        &psd,
        &[64, 128, 256, 512, 1024, 2048, 4096, 8192],
        brown_power,
    );
}

/// The leaky integrator's variance is `0.02^2 / 3 / (1 - a^2)` for white of variance 1/3, a
/// standard deviation of 0.185, and it pins the pole `a` (the corner at 15 Hz): a pole of 0.99
/// has a variance five times smaller. The sample variance of `N` samples of a process of
/// correlation time `(1 + a^2) / (1 - a^2)` has a relative standard deviation of
/// `sqrt(2 (1 + a^2) / (1 - a^2) / N)`.
#[test]
fn brown_has_the_variance_of_the_leaky_integrator() {
    let n = 1 << 22;
    let mut noise = Noise::<f64>::new(NoiseColour::Brown, 8);
    let x: Vec<f64> = (0..n).map(|_| noise.tick()).collect();
    let (_, variance) = moments(&x);
    let a = 1.0 - 1.0 / 512.0;
    let want = 0.02 * 0.02 * WHITE_VARIANCE / (1.0 - a * a);
    assert!(
        (want.sqrt() - 0.185).abs() < 1e-3,
        "the doc's 0.18: {}",
        want.sqrt()
    );
    let bound = SIGMAS * (2.0 * (1.0 + a * a) / (1.0 - a * a) / n as f64).sqrt();
    assert!(
        (variance / want - 1.0).abs() < bound,
        "{variance} against {want}, bound {bound}"
    );
}

const COLOURS: [NoiseColour; 5] = [
    NoiseColour::White,
    NoiseColour::Pink,
    NoiseColour::Brown,
    NoiseColour::Blue,
    NoiseColour::Violet,
];

/// The stream is the same stream however it is cut into blocks, and `process` is `tick` in order,
/// bit for bit: pink and brown carry filter state across a cut. In both widths.
fn cuts_give_one_stream<F: Real + core::fmt::Debug>() {
    const FRAMES: usize = 1000;
    for colour in COLOURS {
        let mut ticked = Noise::<F>::new(colour, 11);
        let want: Vec<F> = (0..FRAMES).map(|_| ticked.tick()).collect();
        for cut in [1, 7, 256, 999, FRAMES, 4096] {
            let mut noise = Noise::<F>::new(colour, 11);
            let mut got = vec![F::ZERO; FRAMES];
            for block in got.chunks_mut(cut) {
                noise.process(block);
            }
            assert_eq!(got, want, "{colour:?} cut at {cut}");
            // The source is where the ticks left it, whichever way it was run.
            assert_eq!(
                noise.tick(),
                ticked.clone().tick(),
                "{colour:?} cut at {cut}"
            );
        }
    }
}

#[test]
fn process_is_tick_in_order_and_any_cut_gives_the_same_samples_in_f32() {
    cuts_give_one_stream::<f32>();
}

#[test]
fn process_is_tick_in_order_and_any_cut_gives_the_same_samples_in_f64() {
    cuts_give_one_stream::<f64>();
}

/// A block of no frames takes nothing from the stream.
#[test]
fn an_empty_block_leaves_the_stream_where_it_was() {
    for colour in COLOURS {
        let mut a = Noise::<f64>::new(colour, 3);
        let mut b = a.clone();
        a.process(&mut []);
        assert_eq!(a.tick(), b.tick());
    }
}

/// `restart` is a new source: the next samples are the first ones, from any point, in both widths,
/// and a clone continues where its source was, not from the start.
#[test]
fn a_restarted_source_and_a_new_one_are_the_same_stream() {
    for colour in COLOURS {
        let mut noise = Noise::<f32>::new(colour, 5);
        let mut burn = [0.0f32; 333];
        noise.process(&mut burn);
        let clone = noise.clone();
        noise.restart();
        let mut fresh = Noise::<f32>::new(colour, 5);
        for n in 0..500 {
            assert_eq!(noise.tick(), fresh.tick(), "{colour:?} sample {n}");
        }
        let (mut continued, mut again) = (clone.clone(), clone);
        assert_eq!(continued.tick(), again.tick());
        let mut start = Noise::<f32>::new(colour, 5);
        assert_ne!(again.tick(), start.tick(), "a clone is not a restart");
    }
}

/// The output is finite for every colour, width and seed, over a long run; white stays under 1 and
/// brown under its bound `0.02 / 2^-9`.
#[test]
fn the_output_is_always_finite_and_bounded() {
    for seed in [0, 1, u64::MAX, 0x9E37_79B9_7F4A_7C15] {
        for colour in COLOURS {
            let mut single = Noise::<f32>::new(colour, seed);
            let mut double = Noise::<f64>::new(colour, seed);
            for _ in 0..200_000 {
                let (s, d) = (single.tick(), double.tick());
                assert!(s.is_finite() && d.is_finite(), "{colour:?} seed {seed}");
                let bound = if colour == NoiseColour::Brown {
                    10.24
                } else {
                    4.0
                };
                assert!(f64::from(s).abs() < bound && d.abs() < bound);
            }
        }
    }
}

/// Blue noise's power per bin rises by `10 log10(2)` = 3.01 dB each octave from bin 32 (94 Hz at 48
/// kHz) to bin 512 (1.5 kHz). Beside the statistical bound the run allows, the response departs from
/// the slope by the pink filter's bend (0.1 dB at the worst there, as for pink) and by the
/// difference's, a relative `w^2 / 12` of `4 sin^2(w / 2)` against `w^2`, at the highest edge
/// (`w = 2 pi 512 / 16384`).
#[test]
fn blue_power_rises_three_db_an_octave() {
    let (slopes, tolerance) = octave_slopes(&mut Noise::new(NoiseColour::Blue, 12), 32, 512);
    assert_eq!(slopes.len(), 3);
    let w = |bin: f64| core::f64::consts::TAU * bin / SEGMENT as f64;
    let bend = decibels(1.0 + w(512.0).powi(2) / 12.0);
    for (k, s) in slopes.iter().enumerate() {
        assert!(
            (s - decibels(2.0)).abs() < tolerance + 0.1 + bend,
            "octave {k}: {s} dB, tolerance {tolerance} + 0.1 + {bend}"
        );
    }
}

/// Violet noise's power per bin rises by `10 log10(4)` = 6.02 dB each octave from bin 64 (188 Hz) to
/// bin 1024 (3 kHz), within the run's statistical bound and the difference's bend, a relative
/// `w^2 / 12` of `4 sin^2(w / 2)` against `w^2` at the highest edge.
#[test]
fn violet_power_rises_six_db_an_octave() {
    let (slopes, tolerance) = octave_slopes(&mut Noise::new(NoiseColour::Violet, 13), 64, 1024);
    assert_eq!(slopes.len(), 3);
    let w = |bin: f64| core::f64::consts::TAU * bin / SEGMENT as f64;
    let bend = decibels(1.0 + w(1024.0).powi(2) / 12.0);
    for (k, s) in slopes.iter().enumerate() {
        assert!(
            (s - decibels(4.0)).abs() < tolerance + bend,
            "octave {k}: {s} dB, tolerance {tolerance} + {bend}"
        );
    }
}

/// The level and the shape to the Nyquist rate, not only the slope: blue and violet power in every
/// octave from bin 32 and 64 is the white variance times the response of the construction (the
/// pink filter's, the difference's and the half), within the run's statistical bound.
#[test]
fn blue_and_violet_power_are_their_constructions_level_in_every_octave() {
    let psd = spectrum(&mut Noise::new(NoiseColour::Blue, 12));
    assert_levels(
        &psd,
        &[32, 64, 128, 256, 512, 1024, 2048, 4096, 8192],
        blue_power,
    );
    let psd = spectrum(&mut Noise::new(NoiseColour::Violet, 13));
    assert_levels(
        &psd,
        &[32, 64, 128, 256, 512, 1024, 2048, 4096, 8192],
        violet_power,
    );
}

/// The responses are the slopes of the docs: blue's falls within 0.2 dB of a straight line rising
/// 3.01 dB an octave from 94 Hz to 1.5 kHz at 48 kHz, and violet's is within 0.1 dB of one rising
/// 6.02 dB an octave from 94 Hz to 1.5 kHz (the difference's bend).
#[test]
fn the_responses_have_the_slopes_the_docs_state() {
    let w = |hz: f64| core::f64::consts::TAU * hz / 48_000.0;
    let worst = |power: fn(f64) -> f64, slope: f64| {
        let line: Vec<f64> = (0..=200)
            .map(|i| {
                let octaves = i as f64 / 200.0 * (1_500.0f64 / 94.0).log2();
                decibels(power(w(94.0 * 2.0f64.powf(octaves)))) - slope * octaves
            })
            .collect();
        let mean = line.iter().sum::<f64>() / line.len() as f64;
        line.iter().map(|y| (y - mean).abs()).fold(0.0, f64::max)
    };
    assert!(
        worst(blue_power, 3.0103) < 0.2,
        "{}",
        worst(blue_power, 3.0103)
    );
    assert!(
        worst(violet_power, 6.0206) < 0.1,
        "{}",
        worst(violet_power, 6.0206)
    );
}

/// Violet is half the first difference of the white stream of the same seed and blue is the first
/// difference of the pink one, from the first sample (the sample before it is 0).
#[test]
fn violet_and_blue_are_the_differences_of_white_and_pink() {
    let take = |colour| {
        let mut noise = Noise::<f64>::new(colour, 21);
        (0..2_000).map(|_| noise.tick()).collect::<Vec<_>>()
    };
    let (white, pink) = (take(NoiseColour::White), take(NoiseColour::Pink));
    let (violet, blue) = (take(NoiseColour::Violet), take(NoiseColour::Blue));
    for n in 0..2_000 {
        let (w0, p0) = if n == 0 {
            (0.0, 0.0)
        } else {
            (white[n - 1], pink[n - 1])
        };
        assert!(
            (violet[n] - 0.5 * (white[n] - w0)).abs() < 1e-15,
            "violet {n}"
        );
        assert!((blue[n] - (pink[n] - p0)).abs() < 1e-15, "blue {n}");
    }
}

/// The figures of the docs: violet has variance `(1/3) (2/4)` = 1/6 and stays under 1, and blue,
/// whose variance is the white variance times the mean over the band of its response, has a
/// standard deviation of 0.06 and stays under 1.
#[test]
fn blue_and_violet_have_the_documented_levels() {
    let n = 1 << 22;
    let a = 1.0 / 6.0;
    let mut violet = Noise::<f64>::new(NoiseColour::Violet, 31);
    let x: Vec<f64> = (0..n).map(|_| violet.tick()).collect();
    let (_, variance) = moments(&x);
    // The samples are correlated over 2, so the variance's relative deviation is that of white's
    // with a factor of at most 2 in its variance.
    let bound = SIGMAS * (2.0 * 1.6 / n as f64).sqrt();
    assert!((variance / a - 1.0).abs() < bound, "{variance}");
    assert!(x.iter().all(|y| y.abs() < 1.0));

    let mut blue = Noise::<f64>::new(NoiseColour::Blue, 32);
    let y: Vec<f64> = (0..n).map(|_| blue.tick()).collect();
    let (_, variance) = moments(&y);
    // The mean of the response over `0..pi`, by the midpoint rule.
    let mean_power = (0..20_000)
        .map(|k| blue_power(core::f64::consts::PI * (k as f64 + 0.5) / 20_000.0))
        .sum::<f64>()
        / 20_000.0;
    let want = WHITE_VARIANCE * mean_power;
    assert!(
        (want.sqrt() - 0.06).abs() < 0.005,
        "the doc's 0.06: {}",
        want.sqrt()
    );
    // Blue's correlation is short (the pink filter's poles near 1 cancel under the difference).
    assert!(
        (variance / want - 1.0).abs() < 0.05,
        "{variance} against {want}"
    );
    assert!(y.iter().all(|y| y.abs() < 1.0));
}
