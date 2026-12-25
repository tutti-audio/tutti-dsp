use crate::testing::PLAIN_WAVEGUIDE;
use core::f64::consts::{PI, TAU};

use tutti_dsp_fixtures::dtft_magnitude;
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_units::{Hz, Normalized, SampleRate, Samples, Seconds};

use super::*;
use crate::testing::{assert_covers_worst_input, peak_near, t60};
use crate::{
    Inharmonicity, KarplusStrong, KarplusStrongControls, LowestPitch, WaveguideControls,
    WaveguideString,
};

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
fn window_t60(y: &[f64], f: f64) -> f64 {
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
                ..PLAIN_WAVEGUIDE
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
            let got = window_t60(&y, f);
            assert!(
                (got / want - 1.0).abs() < 0.02,
                "B {b}, {f:.0} Hz: {got} s against {want}"
            );
        }
    }
}

/// The note, its rate and its figures.
struct Note {
    f0: f64,
    decay: f64,
    /// The T60 at the upper point the design states: Woodhouse's figures for the guitar
    /// (`guitar_strings::tests` holds the design to them).
    upper: (f64, f64),
}

/// Equation 4 of Woodhouse et al. 2012 on the nylon string of open pitch `open`, row (a) of its
/// Table I, in nepers a second at `f`.
fn nylon(open: f64, b: f64, eta_f: f64, eta_b: f64, eta_a: f64, f: f64) -> f64 {
    let w = TAU * f;
    let stiff = b * (f / open) * (f / open);
    w * (eta_f + eta_a / w + eta_b * stiff) / (1.0 + stiff) / 2.0
}

/// The note of an open nylon string with a `decay` of 4 s.
fn open_note(row: [f64; 5]) -> Note {
    let [f0, b, eta_f, eta_b, eta_a] = row;
    let at = |f| nylon(f0, b, eta_f, eta_b, eta_a, f);
    let ln1000 = 1_000f64.ln();
    Note {
        f0,
        decay: 4.0,
        upper: (4_000.0, ln1000 / (ln1000 / 4.0 + at(4_000.0) - at(f0))),
    }
}

/// The T60 the design of `note` states for a partial at `f` Hz, at `rate`, on a loop whose other
/// parts delay every frequency alike.
///
/// The filter is `k (1 - b) / (1 - b z^-1)`, so `1 / |H|^2` is a straight line in
/// `s = 4 sin^2(w / 2)`; the two stated points, each a gain `10^(-3 tau / (T60 fs))` for the
/// loop's group delay `tau` there, fix it. `tau` is the period with the one-pole's phase delay at
/// the fundamental replaced by its group delay at `w`.
fn stated_t60(note: &Note, f: f64, rate: f64) -> f64 {
    let period = rate / note.f0;
    let s = |f: f64| 4.0 * (PI * f / rate).sin().powi(2);
    let (f1, t1) = (note.f0, note.decay);
    let (f2, t2) = note.upper;
    // The pole, from the two points, with the group delay it then gives: six rounds are more than it needs.
    let mut b: f64 = 0.0;
    let mut line = (0.0, 0.0);
    let delay = |b: f64, f: f64| {
        let w = TAU * f / rate;
        let w1 = TAU * f1 / rate;
        let group = b * (w.cos() - b) / (1.0 - 2.0 * b * w.cos() + b * b);
        let phase = (b * w1.sin()).atan2(1.0 - b * w1.cos()) / w1;
        period - phase + group
    };
    for _ in 0..6 {
        let u = |f: f64, t: f64| 10f64.powf(6.0 * delay(b, f) / (t * rate));
        let slope = (u(f2, t2) - u(f1, t1)) / (s(f2) - s(f1));
        line = (u(f1, t1) - slope * s(f1), slope);
        // `1 / |H|^2 = (1 + p s) / k^2`, `p = b / (1 - b)^2`.
        let p = line.1 / line.0;
        b = 2.0 * p / (2.0 * p + 1.0 + (4.0 * p + 1.0).sqrt());
    }
    let loses = 0.5 * (line.0 + line.1 * s(f)).ln();
    3.0 * 10f64.ln() * delay(b, f) / rate / loses
}

/// Renders `note` on both strings at `rate` for a second and a half.
fn renders(note: &Note, rate: f64) -> [Vec<f64>; 2] {
    let fs = SampleRate::new(rate).unwrap();
    let frames = (1.5 * rate) as usize;
    let mut karplus = KarplusStrong::<f64>::new(LowestPitch::DEFAULT, fs);
    karplus.retarget(&KarplusStrongControls {
        frequency: Hz::new(note.f0),
        decay: Some(Seconds::new(note.decay)),
        ..KarplusStrongControls::DEFAULT
    });
    let mut string = WaveguideString::<f64>::new(LowestPitch::DEFAULT, fs);
    string.retarget(&WaveguideControls {
        frequency: Hz::new(note.f0),
        decay: Some(Seconds::new(note.decay)),
        excitation: Normalized::new(0.13).unwrap(),
        pickup: Normalized::new(0.93).unwrap(),
        ..WaveguideControls::DEFAULT
    });
    [
        (0..frames)
            .map(|n| karplus.tick(f64::from(n == 0)))
            .collect(),
        (0..frames)
            .map(|n| string.tick(f64::from(n == 0)))
            .collect(),
    ]
}

/// A plucked string's partials fall 60 dB in the times its design states, on both strings, at
/// 44.1, 48, 96 and 192 kHz, and so alike at all four.
///
/// The tolerance on the stated time is 2%: the group delay of the tuning all-pass and of a
/// waveguide string's rails moves a trip by under a frame of the 67 that the shortest note here
/// has at 44.1 kHz (1.5%), and the two windows read an exponential's decay exactly. Between the
/// rates the stated times themselves differ by what `sin^2(pi f / fs)` bends from `f^2`: its
/// ratio to the value at 4 kHz is high by at most `((x / sin x)^2 - 1)`, `x = pi 4000 / 44100`,
/// which is 2.7% of the rate under 4 kHz, so two rates read within 5%.
#[test]
fn a_guitar_string_decays_alike_at_every_sample_rate() {
    let low_e = open_note([82.4, 19e-6, 2e-5, 2.0e-2, 1.2]);
    let high_e = open_note([329.6, 43e-6, 40e-5, 2.4e-2, 1.5]);
    for (note, partials) in [(low_e, [1, 6, 12, 24, 48]), (high_e, [1, 2, 3, 6, 12])] {
        let mut first: Vec<Vec<f64>> = Vec::new();
        for rate in [44_100.0, 48_000.0, 96_000.0, 192_000.0] {
            for (string, y) in renders(&note, rate).iter().enumerate() {
                let times: Vec<f64> = partials
                    .iter()
                    .map(|&n| {
                        let near = TAU * f64::from(n) * note.f0 / rate;
                        let head = &y[(0.02 * rate) as usize..(0.12 * rate) as usize];
                        let w = peak_near(head, near);
                        let got = t60(y, w, rate, 0.02, 0.22, 0.1);
                        let want = stated_t60(&note, w * rate / TAU, rate);
                        assert!(
                            (got / want - 1.0).abs() < 0.02,
                            "{} Hz partial {n}, string {string} at {rate}: {got} s against {want}",
                            note.f0
                        );
                        got
                    })
                    .collect();
                if first.len() <= string {
                    first.push(times);
                } else {
                    for (a, b) in times.iter().zip(&first[string]) {
                        assert!(
                            (a / b - 1.0).abs() < 0.05,
                            "{} Hz at {rate}, string {string}: {times:?} against {:?}",
                            note.f0,
                            first[string]
                        );
                    }
                }
            }
        }
    }
}

/// With a guitar's losses the tail of each string still covers the worst input of peak 1, within
/// three times the least that does.
#[test]
fn the_tail_covers_the_worst_input_with_a_guitar_strings_losses() {
    for (f0, decay, rate) in [(82.4, 0.3, 48_000.0), (329.6, 0.5, 192_000.0)] {
        let fs = SampleRate::new(rate).unwrap();
        let mut karplus = KarplusStrong::<f64>::new(LowestPitch::DEFAULT, fs);
        karplus.retarget(&KarplusStrongControls {
            frequency: Hz::new(f0),
            decay: Some(Seconds::new(decay)),
            ..KarplusStrongControls::DEFAULT
        });
        assert_covers_worst_input(
            "karplus",
            3.0,
            |floor| karplus.tail(floor),
            |x| {
                let mut y = x.to_vec();
                karplus.clone().process(&mut y);
                y
            },
        );
        let mut string = WaveguideString::<f64>::new(LowestPitch::DEFAULT, fs);
        string.retarget(&WaveguideControls {
            frequency: Hz::new(f0),
            decay: Some(Seconds::new(decay)),
            ..WaveguideControls::DEFAULT
        });
        assert_covers_worst_input(
            "waveguide",
            3.0,
            |floor| string.tail(floor),
            |x| {
                let mut y = x.to_vec();
                string.clone().process(&mut y);
                y
            },
        );
    }
}

/// Designing a guitar string, at once or over a glide, and running it allocates nothing.
#[test]
fn a_guitar_string_allocates_nothing_after_it_is_built() {
    let fs = SampleRate::HZ_48000;
    let mut karplus = KarplusStrong::<f32>::new(LowestPitch::DEFAULT, fs);
    let mut string = WaveguideString::<f32>::new(LowestPitch::DEFAULT, fs);
    assert_no_alloc::assert_no_alloc(|| {
        for f0 in [82.4, 659.3] {
            let (k, w) = (
                KarplusStrongControls {
                    frequency: Hz::new(f0),
                    ..KarplusStrongControls::DEFAULT
                },
                WaveguideControls {
                    frequency: Hz::new(f0),
                    ..WaveguideControls::DEFAULT
                },
            );
            karplus.retarget_in(&k, Samples::new(100));
            string.retarget_in(&w, Samples::new(100));
            for _ in 0..200 {
                karplus.tick(0.1);
                string.tick(0.1);
            }
            let _ = (karplus.tail(TAIL_FLOOR), string.tail(TAIL_FLOOR));
            karplus.retarget(&k);
            string.retarget(&w);
        }
    });
}
