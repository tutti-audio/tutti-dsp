use core::f64::consts::TAU;

use tutti_dsp_fixtures::dtft_magnitude;
use tutti_units::{Hz, SampleRate, Seconds};

use super::*;
use crate::testing::peak_near;
use crate::{Inharmonicity, LowestPitch, WaveguideControls, WaveguideString};

const FS: f64 = 48_000.0;

/// The magnitude of `k (1 - b) / (1 - b z^-1)` at `w`.
fn magnitude(b: f64, k: f64, w: f64) -> f64 {
    k * (1.0 - b) / (1.0 - 2.0 * b * w.cos() + b * b).sqrt()
}

/// The one-pole has both gains asked of it, to rounding.
#[test]
fn the_filter_goes_through_its_two_points() {
    for (w1, g1, w2, g2) in [
        (0.0086, 0.989, 0.52, 0.93),
        (0.034, 0.9974, 0.52, 0.985),
        (0.137, 0.9993, 0.79, 0.994),
        (0.01, 0.5, 1.5, 0.1),
    ] {
        let (b, k) = one_pole_through((w1, g1), (w2, g2), 0.9);
        assert!(k <= 1.0 && (0.0..0.9).contains(&b), "{b} {k}");
        for (w, g) in [(w1, g1), (w2, g2)] {
            let got = magnitude(b, k, w);
            assert!((got / g - 1.0).abs() < 1e-9, "{w}: {got} against {g}");
        }
    }
}

/// Where the two gains would need more at 0 Hz than the square root of the fundamental's, the
/// fundamental's is met, the higher one is kept more of, and 0 Hz still loses. A higher point that
/// loses no more gives a flat loss.
#[test]
fn the_filter_never_gains() {
    let (b, k) = one_pole_through((0.2, 0.999), (1.0, 0.9), 0.9);
    assert_eq!(k, 0.999f64.sqrt());
    assert!((magnitude(b, k, 0.2) / 0.999 - 1.0).abs() < 1e-9);
    assert!(magnitude(b, k, 1.0) > 0.9);
    assert_eq!(one_pole_through((0.1, 0.9), (1.0, 0.95), 0.9), (0.0, 0.9));
}

/// The T60 of the partial at `f` Hz in `y`, by its level in two Hann windows.
fn t60(y: &[f64], f: f64) -> f64 {
    let len = 9_600;
    let level = |start: usize| {
        let x: Vec<f64> = y[start..start + len]
            .iter()
            .enumerate()
            .map(|(n, &v)| v * (0.5 - 0.5 * (TAU * n as f64 / len as f64).cos()))
            .collect();
        dtft_magnitude(&x, TAU * f / FS)
    };
    let (from, to) = (4_800, 28_800);
    -60.0 * (to - from) as f64 / FS / (20.0 * (level(to) / level(from)).log10())
}

/// A string's fundamental and its partial near 4 kHz fall 60 dB in the two times asked, stiff
/// string or not: a stiff one's high partials go round sooner than a period, which the design
/// counts.
#[test]
fn a_string_decays_by_the_times_at_its_two_frequencies() {
    let (low, high) = (4.0, 1.5);
    let f0 = 130.81;
    for b in [0.0, 1e-3] {
        let ring = |at: f64| {
            let mut s = WaveguideString::<f64>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
            s.retarget(&WaveguideControls {
                frequency: Hz::new(f0),
                decay: Some(Seconds::new(low)),
                inharmonicity: Inharmonicity::new(b).unwrap(),
                loss: StringLoss::Fitted {
                    high: DecayPoint {
                        frequency: Hz::new(at),
                        time: Seconds::new(high),
                    },
                },
                ..WaveguideControls::DEFAULT
            });
            (0..38_400)
                .map(|n| s.tick(f64::from(n == 0)))
                .collect::<Vec<_>>()
        };
        // Where the partial near 4 kHz is, which the loss filter's delay hardly moves.
        let y = ring(4_000.0);
        let w = (15..60)
            .map(|n| {
                let n = f64::from(n);
                TAU * n * f0 * ((1.0 + b * n * n) / (1.0 + b)).sqrt() / FS
            })
            .find(|w| *w > TAU * 4_000.0 / FS)
            .unwrap();
        let partial = peak_near(&y[..9_600], w) * FS / TAU;
        let y = ring(partial);
        let fundamental = peak_near(&y[..9_600], TAU * f0 / FS) * FS / TAU;
        for (f, want) in [(fundamental, low), (partial, high)] {
            let got = t60(&y, f);
            assert!(
                (got / want - 1.0).abs() < 0.02,
                "B {b}, {f:.0} Hz: {got} s against {want}"
            );
        }
    }
}
