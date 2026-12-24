//! A table made of ready levels, which needs no FFT: these run with and without the `fft` feature.

use core::f64::consts::TAU;
use std::sync::Arc;

use tutti_units::{Hz, Normalized, Real, SampleRate};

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
