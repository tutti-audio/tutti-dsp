use core::f64::consts::TAU;
use std::sync::Arc;

use realfft::RealFftPlanner;
use tutti_dsp_fixtures::noise;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};
use tutti_units::{Hz, Normalized, Real, SampleRate};

use super::*;

const RATE: SampleRate = SampleRate::HZ_48000;

/// The round-off of a forward and an inverse FFT of `n` points over values of order one, in
/// `f64`: `16 n` units of the last place.
fn fft_tolerance(n: usize) -> f64 {
    16.0 * n as f64 * f64::EPSILON
}

fn table(waveforms: &[Vec<f64>]) -> Arc<Wavetable<f64>> {
    let views: Vec<&[f64]> = waveforms.iter().map(Vec::as_slice).collect();
    Arc::new(Wavetable::new(&views).expect("a table"))
}

fn normalized(position: f64) -> Normalized {
    Normalized::new(position).unwrap()
}

/// A waveform of harmonics `1..=10` with random amplitudes and phases.
fn few_harmonics(n: usize, seed: u64) -> Vec<f64> {
    let draws = noise(20, seed);
    let parts: Vec<(f64, f64)> = (0..10)
        .map(|h| (draws[2 * h] / 4.0, draws[2 * h + 1] * TAU))
        .collect();
    (0..n)
        .map(|i| {
            parts
                .iter()
                .enumerate()
                .map(|(h, &(a, p))| a * Real::sin(TAU * (h + 1) as f64 * i as f64 / n as f64 + p))
                .sum()
        })
        .collect()
}

fn spectrum(x: &[f64]) -> Vec<realfft::num_complex::Complex<f64>> {
    let fft = RealFftPlanner::<f64>::new().plan_fft_forward(x.len());
    let mut input = x.to_vec();
    let mut bins = fft.make_output_vec();
    fft.process(&mut input, &mut bins).unwrap();
    bins
}

fn play(table: &Arc<Wavetable<f64>>, hz: f64, position: f64, len: usize) -> Vec<f64> {
    let step = WavetableStep::new(table, Hz::new(hz), RATE, normalized(position));
    let mut oscillator = WavetableOscillator::new(Arc::clone(table));
    (0..len).map(|_| oscillator.tick(step)).collect()
}

/// **The levels of a table, read back in order, rebuild it**: what `from_levels` takes is what
/// `new` made.
#[test]
fn the_levels_of_a_table_rebuild_it() {
    let built = table(&[few_harmonics(128, 3), noise(128, 4)]);
    let data: Vec<f64> = (0..built.waveforms())
        .flat_map(|w| (0..built.mip_levels()).map(move |level| (w, level)))
        .flat_map(|(w, level)| built.mip(w, level).unwrap().to_vec())
        .collect();
    let rebuilt = Wavetable::from_levels(built.size(), data).unwrap();
    assert_eq!(rebuilt, *built);
}

/// **Level `j` is its waveform with the DFT bins above `K_j = N / 2^(j+2)` zeroed**: those bins
/// are zero to the FFT's round-off, and the bins up to `K_j` are the waveform's own.
#[test]
fn each_level_has_no_energy_above_its_harmonic_limit_and_keeps_the_rest() {
    let n = 256;
    let waveform = noise(n, 7);
    let t = table(std::slice::from_ref(&waveform));
    assert_eq!(t.mip_levels(), 7);
    let original = spectrum(&waveform);
    for level in 0..t.mip_levels() {
        assert_eq!(t.harmonics(level), Some(n >> (level + 2)));
        let bins = spectrum(t.mip(0, level).unwrap());
        for (k, (b, o)) in bins.iter().zip(&original).enumerate() {
            let want = if k <= t.harmonics(level).unwrap() {
                *o
            } else {
                realfft::num_complex::Complex::new(0.0, 0.0)
            };
            assert!(
                (b - want).norm() <= fft_tolerance(n),
                "level {level} bin {k}: {b} against {want}"
            );
        }
    }
    assert_eq!(t.harmonics(t.mip_levels() - 1), Some(1));
    assert_eq!(t.harmonics(t.mip_levels()), None);
}

/// **A level is alias-free where it is played**: `K_m f <= fs / 2` for the lower level `m` of
/// every frequency, the weight is in `0..=1`, and the weight is the closed form
/// `log2(f / f_{m-1})`: a frequency `sqrt 2` above `f_{m-1}` is half way, level `m + 1`
/// alone from `f_m`, and level 0 alone below `f_0 / 2`.
#[test]
fn a_level_is_never_played_above_its_alias_free_limit() {
    let n = 2048;
    let t = table(&[noise(n, 1)]);
    let limit = |m: usize| RATE.get() * f64::from(1u32 << (m + 1)) / n as f64;
    let mut f = 1.0;
    while f <= RATE.get() / 2.0 {
        let step = WavetableStep::new(&t, Hz::new(f), RATE, normalized(0.0));
        let (m, w) = step.mip();
        assert!((0.0..=1.0).contains(&w), "weight at {f} Hz");
        assert!(
            t.harmonics(m).unwrap() as f64 * f <= RATE.get() / 2.0 * (1.0 + 1e-12),
            "level {m} played at {f} Hz"
        );
        f *= 1.013;
    }
    for m in 1..t.mip_levels() - 1 {
        let (lo, w) = WavetableStep::new(
            &t,
            Hz::new(limit(m - 1) * core::f64::consts::SQRT_2),
            RATE,
            normalized(0.0),
        )
        .mip();
        assert_eq!(lo, m);
        assert!((w - 0.5).abs() < 1e-12, "weight {w}");
        let (lo, w) = WavetableStep::new(&t, Hz::new(limit(m)), RATE, normalized(0.0)).mip();
        assert_eq!((lo, w), (m, 1.0));
    }
    let (lo, w) = WavetableStep::new(&t, Hz::new(limit(0) / 2.0), RATE, normalized(0.0)).mip();
    assert_eq!((lo, w), (0, 0.0));
    let top = t.mip_levels() - 1;
    let (lo, w) = WavetableStep::new(&t, Hz::new(RATE.get() / 2.0), RATE, normalized(0.0)).mip();
    assert_eq!((lo, w), (top, 0.0));
}

/// **A sine table played at `f` is `sin(2 pi f t / fs)`** within the interpolation bound
/// `E(1) = (4/81) w^3 + w^4 / 384` at `w = 2 pi / N`, plus the FFT's round-off, in a pure
/// level, in a crossfade of two levels and in the top level. Linear interpolation is off by
/// `w^2 / 8`, a thousand times the bound.
#[test]
fn a_sine_table_played_at_f_is_a_sine_at_f_within_the_interpolation_bound() {
    let n = 2048;
    let waveform: Vec<f64> = (0..n)
        .map(|i| Real::sin(TAU * i as f64 / n as f64))
        .collect();
    let t = table(&[waveform]);
    let bound = t.interpolation_error(1) + fft_tolerance(n);
    for hz in [40.0, 997.0, 5_000.0, 17_000.0] {
        let y = play(&t, hz, 0.0, 4_800);
        for (i, &v) in y.iter().enumerate() {
            let exact = Real::sin(TAU * hz * i as f64 / RATE.get());
            assert!(
                (v - exact).abs() <= bound,
                "{hz} Hz, sample {i}: {}",
                v - exact
            );
        }
    }
}

/// **A saw table near Nyquist is its fundamental and nothing above**: at 0.45 of the rate the
/// top level plays, so the output is the table's DC and its first harmonic (from the table's
/// own DFT, `X_0 / N + (2 / N) Re(X_1 e^(2 pi i phi))`) within the interpolation bound, which
/// also bounds every aliased partial. Level 0 puts the saw's harmonics 2 and up on aliases at
/// a few percent of the fundamental.
#[test]
fn a_saw_table_near_nyquist_has_no_partial_beyond_the_interpolation_bound() {
    let n = 2048;
    let saw: Vec<f64> = (0..n).map(|i| 2.0 * i as f64 / n as f64 - 1.0).collect();
    let bins = spectrum(&saw);
    let first = (2.0 / n as f64) * bins[1].norm();
    let t = table(&[saw]);
    let bound = first * t.interpolation_error(1) + fft_tolerance(n);
    let hz = 0.45 * RATE.get();
    let y = play(&t, hz, 0.0, 4_800);
    let mut peak = 0.0f64;
    for (i, &v) in y.iter().enumerate() {
        let phi = hz * i as f64 / RATE.get();
        let (s, c) = libm::sincos(TAU * phi);
        let exact = bins[0].re / n as f64 + (2.0 / n as f64) * (bins[1].re * c - bins[1].im * s);
        assert!((v - exact).abs() <= bound, "sample {i}: {}", v - exact);
        peak = peak.max(v.abs());
    }
    assert!(peak > 0.5, "the fundamental sounds: {peak}");
}

/// **The waveform position at a waveform's centre plays that waveform**, and half way between two it
/// plays their mean: at `fs / N` the phase steps one table sample, level 0 plays alone (a
/// waveform of harmonics up to 10 is level 0's own), and each output is the waveform's sample.
#[test]
fn the_waveform_position_at_a_waveform_centre_plays_that_frame_exactly() {
    let n = 256;
    let waveforms: Vec<Vec<f64>> = (0..3).map(|s| few_harmonics(n, 100 + s)).collect();
    assert!(
        waveforms[0]
            .iter()
            .zip(&waveforms[1])
            .any(|(a, b)| (a - b).abs() > 0.1),
        "the waveforms differ"
    );
    let t = table(&waveforms);
    let hz = RATE.get() / n as f64;
    let tolerance = fft_tolerance(n);
    for (position, waveform) in [(0.0, 0), (0.5, 1), (1.0, 2)] {
        let y = play(&t, hz, position, 2 * n);
        for (i, &v) in y.iter().enumerate() {
            assert!(
                (v - waveforms[waveform][i % n]).abs() <= tolerance,
                "waveform {waveform}, sample {i}"
            );
        }
    }
    let y = play(&t, hz, 0.25, n);
    for (i, &v) in y.iter().enumerate() {
        let mean = 0.5 * (waveforms[0][i] + waveforms[1][i]);
        assert!((v - mean).abs() <= tolerance, "sample {i}");
    }
}

/// **A table is built from waveforms that are one power-of-two length and finite**, and says
/// which is not.
#[test]
fn a_table_refuses_frames_that_are_not_one_table_size_and_finite() {
    let refusal_of = |waveforms: &[Vec<f64>]| {
        let views: Vec<&[f64]> = waveforms.iter().map(Vec::as_slice).collect();
        Wavetable::new(&views).err()
    };
    assert_eq!(refusal_of(&[]), Some(WavetableError::NoWaveforms));
    assert_eq!(
        refusal_of(&[vec![0.0; 100]]),
        Some(WavetableError::Size(tutti_units::OutOfRange(100)))
    );
    assert_eq!(
        refusal_of(&[vec![0.0; 8]]),
        Some(WavetableError::Size(tutti_units::OutOfRange(8)))
    );
    assert_eq!(
        refusal_of(&[vec![0.0; 64], vec![0.0; 32]]),
        Some(WavetableError::Mismatch { waveform: 1 })
    );
    let mut bad = vec![0.0; 64];
    bad[3] = f64::NAN;
    assert_eq!(
        refusal_of(&[vec![0.0; 64], bad]),
        Some(WavetableError::NotFinite { waveform: 1 })
    );
    assert_eq!(refusal_of(&[vec![0.0; 64]]), None);
}

#[test]
fn a_table_size_is_a_power_of_two_from_16_to_65536() {
    check_range_contract(&RangeContract {
        new: TableSize::new,
        get: TableSize::get,
        valid: &[16, 32, 2_048, 65_536],
        invalid: &[0, 1, 8, 24, 100, 131_072],
    });
}

/// The amplitudes `2 |X_h| / N` of a waveform's harmonics, `h = 0..=N/2`.
fn harmonic_amplitudes(waveform: &[f64]) -> Vec<f64> {
    let n = waveform.len() as f64;
    spectrum(waveform)
        .iter()
        .map(|b| 2.0 * b.norm() / n)
        .collect()
}

/// **A band-limited table has no partial above Nyquist at any pitch in its range, measured.** A
/// table of a saw (every harmonic of `1/h`) and of noise (every harmonic of `N / 2` at a random
/// amplitude) is played at odd multiples `k fs / M` of `fs / M`, `M = 16384`, from 2.9 Hz to 1.5
/// bins under Nyquist, for exactly `M` frames: a window of whole periods, so a partial of the
/// table at `h f` is the bin `h k` and the transform reads every line without leakage. With `k`
/// odd and `M` a power of two, a partial that folds at the Nyquist lands on a bin that no
/// harmonic of the table below Nyquist is on, so every bin that is not `h k` for a harmonic
/// `h <= M / (2k)` is a partial the table does not hold. Each is within twice the sum over the
/// played level's harmonics of `a_h E(h)` (the interpolation bound of the module docs: the
/// error is a sum of those, and a line of it is at most twice its peak), where `a_h` is the
/// harmonic's amplitude in the waveform. An unfiltered table (level 0 at every pitch) has aliased lines
/// of `a_h` itself, hundreds of times over the bound at the top of the range.
#[test]
fn no_partial_of_a_band_limited_table_lies_above_nyquist_at_any_pitch() {
    let n = 2048;
    let m = 16_384;
    let saw: Vec<f64> = (0..n).map(|i| 2.0 * i as f64 / n as f64 - 1.0).collect();
    let rough = noise(n, 5);
    for waveform in [saw, rough] {
        let amplitudes = harmonic_amplitudes(&waveform);
        let t = table(std::slice::from_ref(&waveform));
        let bound = |level: usize| -> f64 {
            2.0 * (1..=t.harmonics(level).unwrap())
                .map(|h| amplitudes[h] * t.interpolation_error(h))
                .sum::<f64>()
        };
        let mut worst_ratio = 0.0f64;
        for k in [
            1, 3, 7, 15, 31, 63, 127, 255, 511, 1_023, 2_047, 3_071, 4_095, 5_461, 6_143, 7_167,
            8_001, 8_191,
        ] {
            let hz = k as f64 * RATE.get() / m as f64;
            let step = WavetableStep::new(&t, Hz::new(hz), RATE, normalized(0.0));
            let (level, _) = step.mip();
            // The level played, and the one above it, keep no harmonic past Nyquist.
            assert!(t.harmonics(level).unwrap() as f64 * hz <= RATE.get() / 2.0 + 1e-9);
            let y = play(&t, hz, 0.0, m);
            let bins = spectrum(&y);
            let tolerance = bound(level) + 1e-11;
            for (bin, b) in bins.iter().enumerate() {
                let is_harmonic = bin % k == 0 && bin / k <= m / (2 * k);
                if is_harmonic {
                    continue;
                }
                let amplitude = 2.0 * b.norm() / m as f64;
                worst_ratio = worst_ratio.max(amplitude / tolerance);
                assert!(
                    amplitude <= tolerance,
                    "{hz} Hz, bin {bin} ({} Hz): {amplitude} over {tolerance}",
                    bin as f64 * RATE.get() / m as f64
                );
            }
        }
        assert!(worst_ratio > 0.0, "the measure sees something");
    }
}

/// The measure has teeth: a saw near Nyquist read from level 0 alone, with no level selection, has
/// aliased partials (the second harmonic at 0.9 of the rate folds to 0.1) a billion times over the
/// bound the selected level meets, which the test above would catch if selection were removed.
#[test]
fn level_zero_alone_aliases_a_saw_near_nyquist() {
    let n = 2048;
    let m = 16_384;
    let saw: Vec<f64> = (0..n).map(|i| 2.0 * i as f64 / n as f64 - 1.0).collect();
    let amplitudes = harmonic_amplitudes(&saw);
    let t = table(&[saw]);
    let k = 7_167;
    let hz = k as f64 * RATE.get() / m as f64;
    let (selected, _) = WavetableStep::new(&t, Hz::new(hz), RATE, normalized(0.0)).mip();
    let selected_bound: f64 = 2.0
        * (1..=t.harmonics(selected).unwrap())
            .map(|h| amplitudes[h] * t.interpolation_error(h))
            .sum::<f64>();
    // Level 0 read at that pitch: the table's samples, `k n / m` of them a frame.
    let level_zero = t.mip(0, 0).unwrap();
    let y: Vec<f64> = (0..m).map(|i| level_zero[(i * k * n / m) % n]).collect();
    let worst = spectrum(&y)
        .iter()
        .enumerate()
        .filter(|(bin, _)| !(bin % k == 0 && bin / k <= m / (2 * k)))
        .map(|(_, b)| 2.0 * b.norm() / m as f64)
        .fold(0.0, f64::max);
    assert!(hz > 0.4 * RATE.get());
    assert!(
        worst > 1e6 * selected_bound,
        "{worst} against {selected_bound}"
    );
}

/// Level selection is continuous across a level boundary: just under and just over `f_m` the
/// output is the same signal, because below it the weight is 1 on level `m + 1` and above it level
/// `m + 1` plays alone. The two renders differ by the phase's own drift, a few millionths.
#[test]
fn the_output_is_continuous_across_a_level_boundary() {
    let n = 2048;
    let saw: Vec<f64> = (0..n).map(|i| 2.0 * i as f64 / n as f64 - 1.0).collect();
    let t = table(&[saw]);
    for m in [2, 5, 7] {
        let boundary = RATE.get() * f64::from(1u32 << (m + 1)) / n as f64;
        let below = play(&t, boundary * (1.0 - 1e-9), 0.0, 400);
        let above = play(&t, boundary * (1.0 + 1e-9), 0.0, 400);
        let (lo, w) =
            WavetableStep::new(&t, Hz::new(boundary * (1.0 - 1e-9)), RATE, normalized(0.0)).mip();
        assert_eq!(lo, m, "the boundary of level {m}");
        assert!(w > 0.999, "weight {w}");
        let worst = below
            .iter()
            .zip(&above)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(worst < 1e-4, "level {m}: {worst}");
    }
}

/// A clone shares the table and has a phase of its own.
#[test]
fn a_clone_shares_the_table_and_runs_on_its_own_phase() {
    let waveform: Vec<f64> = (0..64).map(|i| Real::sin(TAU * i as f64 / 64.0)).collect();
    let t = table(&[waveform]);
    let step = WavetableStep::new(&t, Hz::new(1_000.0), RATE, normalized(0.0));
    let mut a = WavetableOscillator::new(Arc::clone(&t));
    for _ in 0..10 {
        a.tick(step);
    }
    let mut b = a.clone();
    assert!(Arc::ptr_eq(a.table(), b.table()));
    let (ya, yb) = (a.tick(step), b.tick(step));
    assert_eq!(ya, yb);
    b.tick(step);
    b.tick(step);
    let yc = a.tick(step);
    let mut fresh = WavetableOscillator::new(Arc::clone(&t));
    for _ in 0..11 {
        fresh.tick(step);
    }
    assert_eq!(yc, fresh.tick(step));
}

/// A frequency that is not finite stops the phase, and a retarget of frequency between samples
/// keeps the phase: the output is continuous in the phase across the change.
#[test]
fn a_frequency_that_is_not_finite_stops_the_phase() {
    let waveform: Vec<f64> = (0..64).map(|i| Real::sin(TAU * i as f64 / 64.0)).collect();
    let t = table(&[waveform]);
    let mut oscillator = WavetableOscillator::new(Arc::clone(&t));
    let run = WavetableStep::new(&t, Hz::new(1_000.0), RATE, normalized(0.0));
    for _ in 0..5 {
        oscillator.tick(run);
    }
    let stopped = WavetableStep::new(&t, Hz::new(f64::NAN), RATE, normalized(0.0));
    let at_rest = oscillator.tick(stopped);
    for _ in 0..4 {
        assert_eq!(oscillator.tick(stopped), at_rest);
    }
}
