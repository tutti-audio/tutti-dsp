//! A table made of ready levels, which needs no FFT: these run with and without the `fft` feature.

use core::f64::consts::TAU;
use std::sync::Arc;

use tutti_dsp_interpolation::cubic_hermite;
use tutti_units::{Hz, Normalized, Phase, PhaseIncrement, Real, SampleRate};

use super::*;

const RATE: SampleRate = SampleRate::HZ_48000;
/// The table's samples, its levels and the harmonics of each: `64 / 2^(j + 2)`.
const N: usize = 64;
const HARMONICS: [usize; 5] = [16, 8, 4, 2, 1];

fn size() -> TableSize {
    TableSize::new(N).unwrap()
}

/// The saw's first `harmonics` partials at `phase` cycles, summed exactly.
fn saw(phase: f64, harmonics: usize) -> f64 {
    (1..=harmonics)
        .map(|h| Real::sin(TAU * h as f64 * phase) / h as f64)
        .sum()
}

/// Two waveforms: the saw, and a cosine, which is every level's alike.
fn levels() -> Vec<f64> {
    let saws = HARMONICS
        .iter()
        .flat_map(|&k| (0..N).map(move |i| saw(i as f64 / N as f64, k)));
    let cosines = HARMONICS
        .iter()
        .flat_map(|_| (0..N).map(|i| Real::sin(TAU * (i as f64 / N as f64 + 0.25))));
    saws.chain(cosines).collect()
}

/// **A table of ready levels plays them**: low down the saw's sixteen partials and near the
/// Nyquist its fundamental alone, and at the last position the second waveform, each within the
/// interpolation bound of the exact sum.
#[test]
fn a_table_of_ready_levels_plays_the_level_of_the_pitch_and_the_waveform_of_the_position() {
    let table = Arc::new(Wavetable::from_levels(size(), levels()).unwrap());
    assert_eq!((table.waveforms(), table.mip_levels()), (2, 5));
    let bound = |k: usize| -> f64 {
        (1..=k)
            .map(|h| table.interpolation_error(h) / h as f64)
            .sum::<f64>()
            + 1e-12
    };
    // 300 Hz is below half of level 0's top, 48000 / 64 = 750 Hz; 13 kHz is above 48000 * 16 / 64.
    for (hz, harmonics, position, shift) in [
        (300.0, 16, Normalized::MIN, None),
        (13_000.0, 1, Normalized::MIN, None),
        (300.0, 1, Normalized::MAX, Some(0.25)),
    ] {
        let step = WavetableStep::new(&table, Hz::new(hz), RATE, position);
        let mut oscillator = WavetableOscillator::new(Arc::clone(&table));
        for n in 0..500 {
            let phase = (hz / 48_000.0 * f64::from(n)).fract();
            let want = match shift {
                None => saw(phase, harmonics),
                Some(shift) => Real::sin(TAU * (phase + shift)),
            };
            let got = oscillator.tick(step);
            assert!(
                (got - want).abs() <= bound(harmonics),
                "{hz} Hz frame {n}: {got} against {want}"
            );
        }
    }
}

/// **Levels that are no whole number of waveforms, or that are not finite, are refused**, by name.
#[test]
fn ready_levels_of_a_wrong_count_or_not_finite_are_refused() {
    let refused = |data: Vec<f64>| Wavetable::from_levels(size(), data).unwrap_err();
    assert_eq!(refused(Vec::new()), WavetableError::NoWaveforms);
    assert_eq!(
        refused(vec![0.0; 7 * N]),
        WavetableError::Levels { samples: 7 * N }
    );
    let mut data = levels();
    data[5 * N + 7] = f64::INFINITY;
    assert_eq!(refused(data), WavetableError::NotFinite { waveform: 1 });
}

/// The two waveforms of [`levels`].
fn saw_table() -> Arc<Wavetable<f64>> {
    Arc::new(Wavetable::from_levels(size(), levels()).unwrap())
}

fn step(table: &Wavetable<f64>, hz: f64) -> WavetableStep<f64> {
    WavetableStep::signed(table, Hz::new(hz), RATE, Normalized::MIN)
}

/// The second waveform, a cosine at every level: a sine read a quarter cycle on.
fn cosine(table: &Wavetable<f64>, hz: f64) -> WavetableStep<f64> {
    WavetableStep::signed(table, Hz::new(hz), RATE, Normalized::MAX)
}

/// **A starting phase starts there**, on an oscillator and on a phase of its own, which render
/// alike; `restart` goes back to 0.
#[test]
fn a_table_is_read_from_a_starting_phase() {
    let table = saw_table();
    let quarter = Phase::wrapped(0.25).unwrap();
    let mut alone = WavetablePhase::with_phase(quarter);
    let mut shared = WavetableOscillator::with_phase(Arc::clone(&table), quarter);
    let bound = table.interpolation_error(1) + 1e-12;
    for n in 0..300 {
        let got = alone.tick(&table, cosine(&table, 300.0));
        assert_eq!(got, shared.tick(cosine(&table, 300.0)));
        let want = Real::sin(TAU * (300.0 / 48_000.0 * f64::from(n) + 0.5));
        assert!((got - want).abs() <= bound, "frame {n}: {got} {want}");
    }
    alone.restart();
    assert_eq!(alone, WavetablePhase::new());
    // An offset with none before it is a phase to start at, not a move across it.
    let at = PhaseIncrement::new(0.3);
    let mut placed = WavetablePhase::with_phase(Phase::wrapped(0.3).unwrap());
    let got = alone.tick_modulated(&table, step(&table, 750.0), at);
    let want = placed.tick(&table, step(&table, 750.0));
    assert!((got - want).abs() < 1e-12, "{got} {want}");
}

/// **A signed step from 0 Hz up is the plain step, and below it reads backwards**.
#[test]
fn a_table_runs_backwards_below_zero_hertz() {
    let table = saw_table();
    for hz in [0.0, 440.0, 13_000.0, 30_000.0, f64::NAN] {
        let plain = WavetableStep::new(&table, Hz::new(hz), RATE, Normalized::MIN);
        assert_eq!(step(&table, hz), plain, "{hz}");
    }
    assert_eq!(step(&table, -30_000.0), step(&table, -24_000.0));
    let mut phase = WavetablePhase::new();
    for n in 0..500 {
        let got = phase.tick(&table, step(&table, -13_000.0));
        // The fundamental alone, so near the Nyquist and odd in time.
        let want = Real::sin(TAU * -13_000.0 / 48_000.0 * f64::from(n));
        let bound = table.interpolation_error(1) + 1e-12;
        assert!((got - want).abs() <= bound, "frame {n}: {got} {want}");
    }
}

/// **A phase offset is phase modulation**, on an oscillator and on a phase of its own.
#[test]
fn an_offset_on_a_table_is_phase_modulation() {
    let table = saw_table();
    let mut alone = WavetablePhase::new();
    let mut shared = WavetableOscillator::new(Arc::clone(&table));
    let bound = table.interpolation_error(1) + 1e-12;
    for n in 0..1_000 {
        let t = f64::from(n) / 48_000.0;
        let offset = PhaseIncrement::new(0.4 * Real::sin(TAU * 300.0 * t));
        let got = alone.tick_modulated(&table, cosine(&table, 1_000.0), offset);
        assert_eq!(got, shared.tick_modulated(cosine(&table, 1_000.0), offset));
        let want = Real::sin(TAU * (1_000.0 * t + offset.get() + 0.25));
        assert!((got - want).abs() <= bound, "frame {n}: {got} {want}");
    }
}

/// **An offset that ramps is a change of frequency**, the mip levels with it, through 0 Hz too.
/// The frequencies are binary fractions of the rate, and 6 kHz is two levels above 750 Hz. The
/// first sample, which has no offset before it, is left out.
#[test]
fn a_ramped_offset_on_a_table_chooses_the_levels_of_its_frequency() {
    let table = saw_table();
    for g in [5_250.0, -6_750.0] {
        let mut modulated = WavetablePhase::new();
        let mut plain = WavetablePhase::new();
        for n in 0..200 {
            let offset = PhaseIncrement::new(f64::from(n) * g / 48_000.0);
            let got = modulated.tick_modulated(&table, step(&table, 750.0), offset);
            let want = plain.tick(&table, step(&table, 750.0 + g));
            if n > 0 {
                assert_eq!(got, want, "ramp {g} frame {n}");
            }
        }
    }
}

/// **One level reads the lower of the two** a step blends, still under its own limit: 1 kHz
/// blends sixteen partials with eight, and one level is the sixteen. An offset that moves keeps
/// to one level.
#[test]
fn one_level_reads_no_blend() {
    let table = saw_table();
    let blended = step(&table, 1_000.0);
    let one = blended.with_one_level();
    assert!(blended.mip().1 > 0.0);
    assert_eq!(one.mip(), (0, 0.0));
    let bound: f64 = (1..=16)
        .map(|h| table.interpolation_error(h) / h as f64)
        .sum();
    let mut phase = WavetablePhase::new();
    let mut moved = WavetablePhase::new();
    let mut ahead = WavetablePhase::new();
    for n in 0..200 {
        let p = 1_000.0 / 48_000.0 * f64::from(n);
        let got = phase.tick(&table, one);
        assert!(
            (got - saw(p.fract(), 16)).abs() <= bound,
            "frame {n}: {got}"
        );
        // 750 Hz ramped up by 750 Hz is level 0 alone at 1.5 kHz, where the blend is level 1.
        let offset = PhaseIncrement::new(f64::from(n) / 64.0);
        let got = moved.tick_modulated(&table, step(&table, 750.0).with_one_level(), offset);
        let want = ahead.tick(&table, step(&table, 1_500.0).with_one_level());
        if n > 0 {
            assert_eq!(got, want, "frame {n}");
        }
    }
}

/// **A table is read by the sample nearest, by a line or by a cubic**: a quarter of a sample a
/// frame, against the table's own samples.
#[test]
fn a_table_is_read_as_its_interpolation_says() {
    let table = saw_table();
    let samples = table.mip(0, 0).unwrap().to_vec();
    let quarter_sample = step(&table, 48_000.0 / 256.0);
    let mut nearest = WavetablePhase::new();
    let mut linear = WavetablePhase::new();
    let mut cubic = WavetablePhase::new();
    for n in 0..256 {
        let (i, t) = (n / 4, (n % 4) as f64 / 4.0);
        let (a, b) = (samples[i % N], samples[(i + 1) % N]);
        let got = nearest.tick(
            &table,
            quarter_sample.with_interpolation(WavetableInterpolation::Nearest),
        );
        assert_eq!(got, if t < 0.5 { a } else { b }, "frame {n}");
        let got = linear.tick(
            &table,
            quarter_sample.with_interpolation(WavetableInterpolation::Linear),
        );
        assert!((got - (a + t * (b - a))).abs() < 1e-12, "frame {n}");
        let got = cubic.tick(&table, quarter_sample);
        let want = cubic_hermite(samples[(i + N - 1) % N], a, b, samples[(i + 2) % N], t);
        assert_eq!(got, want, "frame {n}");
    }
}
