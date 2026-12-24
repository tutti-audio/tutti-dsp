use core::f64::consts::TAU;

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_fixtures::{dtft_magnitude, noise};
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

use super::*;
use crate::hammer::tests::{energy as hammer_energy, force};
use crate::hammer::{FeltExponent, FeltHysteresis, FeltStiffness, HammerMass};
use crate::testing::{cents, peak_near};
use crate::waveguide_string::tests::wave_energy;
use crate::{DecayPoint, StringDecay};

const FS: f64 = 48_000.0;

fn hz(f: f64) -> HighestPitch {
    HighestPitch::new(Hz::new(f)).unwrap()
}

fn speed(v: f64) -> StrikeSpeed {
    StrikeSpeed::new(v).unwrap()
}

/// A note of `count` strings whose range ends at `highest`, at `controls`.
fn note_with(count: StringCount, highest: f64, controls: &StruckControls) -> StruckString<f64> {
    let mut s = StruckString::new(
        LowestPitch::DEFAULT,
        hz(highest),
        count,
        SampleRate::HZ_48000,
    );
    s.retarget(controls);
    s
}

/// The T60 `t60` at the fundamental and at every frequency above it.
fn flat(t60: f64) -> StringDecay {
    ringing(t60, t60)
}

/// The T60 `low` at the fundamental and `high` at 4 kHz.
fn ringing(low: f64, high: f64) -> StringDecay {
    StringDecay::Times {
        fundamental: Seconds::new(low),
        high: DecayPoint {
            frequency: Hz::new(4_000.0),
            time: Seconds::new(high),
        },
    }
}

/// One string at `f` with no stiffness, on a rigid bridge.
fn plain(f: f64) -> StruckControls {
    StruckControls {
        frequency: Hz::new(f),
        inharmonicity: Inharmonicity::NONE,
        detune: [Cents::new(0.0); 3],
        bridge: admittance(0.0),
        ..StruckControls::DEFAULT
    }
}

fn admittance(y: f64) -> Bridge {
    Bridge::Admittance(BridgeAdmittance::new(y).unwrap())
}

/// The bridge whose junction with `count` strings of [`StringImpedance::NEUTRAL`] has `kappa`:
/// `kappa = N Z Y / (1 + N Z Y)`.
fn bridge(kappa: f64, count: StringCount) -> Bridge {
    let strings = count.get() as f64 * StringImpedance::NEUTRAL.get();
    admittance(kappa / ((1.0 - kappa) * strings))
}

fn render(s: &mut StruckString<f64>, frames: usize) -> Vec<f64> {
    let mut out = vec![0.0; frames];
    s.process(&mut out);
    out
}

fn struck(s: &mut StruckString<f64>, v: f64, frames: usize) -> Vec<f64> {
    s.strike(&HammerControls::DEFAULT, speed(v));
    render(s, frames)
}

fn hann(x: &[f64]) -> Vec<f64> {
    let len = x.len() as f64;
    x.iter()
        .enumerate()
        .map(|(n, &v)| v * (0.5 - 0.5 * (TAU * n as f64 / len).cos()))
        .collect()
}

/// The level of the partial at `f` Hz in the `len` frames of `x` around `at` seconds.
fn level(x: &[f64], f: f64, at: f64, len: usize) -> f64 {
    let start = (at * FS) as usize - len / 2;
    dtft_magnitude(&hann(&x[start..start + len]), TAU * f / FS)
}

#[test]
fn the_values_keep_the_range_checked_shape() {
    check_range_contract(&RangeContract {
        new: StrikePosition::new,
        get: StrikePosition::get,
        valid: &[0.0625, 0.12, 0.5],
        invalid: &[0.062, 0.501, f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
    });
    check_range_contract(&RangeContract {
        new: BridgeAdmittance::new,
        get: BridgeAdmittance::get,
        valid: &[0.0, 0.001, 1.0],
        invalid: &[-0.001, 1.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
    });
}

/// A strike at `1 / n` leaves out the partials `n` and `2 n`, stiff string or not: each is 30 dB
/// or more under the two beside it (their geometric mean).
#[test]
fn a_strike_at_a_node_leaves_out_its_partials() {
    let f = 110.0;
    for b in [0.0, 4e-4] {
        for n in [7usize, 8] {
            let c = StruckControls {
                inharmonicity: Inharmonicity::new(b).unwrap(),
                strike: StrikePosition::new(1.0 / n as f64).unwrap(),
                decay: StringDecay::Unbounded,
                ..plain(f)
            };
            let y = hann(&struck(
                &mut note_with(StringCount::One, 500.0, &c),
                2.0,
                32_768,
            ));
            let w = |m: usize| {
                let m = m as f64;
                TAU * m * f * ((1.0 + b * m * m) / (1.0 + b)).sqrt() / FS
            };
            // The partials above the eighth are not fitted: take the peak near each.
            let near = |m: usize| dtft_magnitude(&y, peak_near(&y, w(m)));
            for node in [n, 2 * n] {
                let beside = (near(node - 1) * near(node + 1)).sqrt();
                let got = dtft_magnitude(&y, w(node));
                assert!(
                    got < beside / 31.6,
                    "B {b}, n {n}, partial {node}: {:.1} dB",
                    20.0 * (got / beside).log10()
                );
            }
        }
    }
}

/// The fundamental of a note is at its pitch at every factor, and the factor is the least that
/// gives the highest pitch 48 frames a period.
#[test]
fn the_pitch_is_kept_at_every_factor() {
    for (highest, factor, f) in [
        (500.0, 1, 261.63),
        (1_500.0, 2, 1_000.0),
        (3_000.0, 4, 2_093.0),
        (6_000.0, 8, 4_186.0),
    ] {
        let c = StruckControls {
            inharmonicity: Inharmonicity::new(3.8e-4).unwrap(),
            decay: flat(4.0),
            ..plain(f)
        };
        let mut s = note_with(StringCount::One, highest, &c);
        assert_eq!(s.oversampling().map_or(1, OversamplingFactor::get), factor);
        assert_eq!(s.latency() == Latency::ZERO, factor == 1);
        let y = struck(&mut s, 2.0, 24_000);
        let w = TAU * f / FS;
        let got = peak_near(&y[4_800..], w);
        assert!(
            cents(got, w).abs() < 2.0,
            "{f} at {factor}: {} cents",
            cents(got, w)
        );
    }
}

/// A harder blow is a brighter note: the felt stiffens and the contact is shorter.
#[test]
fn a_harder_blow_is_a_brighter_note() {
    let f = 220.0;
    let centroid = |v: f64| {
        let y = hann(&struck(
            &mut note_with(StringCount::One, 500.0, &plain(f)),
            v,
            16_384,
        ));
        let (mut weighted, mut total) = (0.0, 0.0);
        for m in 1..=40 {
            let a = dtft_magnitude(&y, TAU * m as f64 * f / FS);
            weighted += m as f64 * a;
            total += a;
        }
        weighted / total
    };
    let (soft, mid, hard) = (centroid(0.5), centroid(2.0), centroid(8.0));
    assert!(
        mid > 1.15 * soft && hard > 1.04 * mid,
        "{soft} {mid} {hard}"
    );
}

/// The horizontal motion's share of the force on the bridge, beside the vertical's share of 1 at
/// the strike: a tenth of the motion (G. Weinreich, "The coupled motions of piano strings",
/// *Scientific American* 240, 1979) on a rigid end, where the vertical wave's is `1 - kappa`.
fn across(kappa: f64) -> f64 {
    0.1 / (1.0 - kappa)
}

/// A force of 1 N on the hammer's blow, put on every string of `s` in both its planes.
fn push(s: &mut StruckString<f64>) {
    let share = s.share;
    s.strings
        .iter_mut()
        .flatten()
        .for_each(|t| t.inject(UPRIGHT * share));
    s.horizontal
        .iter_mut()
        .flatten()
        .for_each(|t| t.inject(ACROSS * share));
}

/// A blow moves a string a tenth as far across as down (Weinreich: vertical "stronger ...
/// probably by at least a factor of 10"), and its force is split so that the two planes' squares
/// add to its own.
#[test]
fn a_blow_moves_a_string_a_tenth_as_far_across() {
    let c = StruckControls {
        decay: StringDecay::Unbounded,
        ..plain(220.0)
    };
    let mut s = note_with(StringCount::Three, 500.0, &c);
    struck(&mut s, 2.0, 1_000);
    for (vertical, horizontal) in s.strings.iter().zip(&s.horizontal) {
        let got =
            wave_energy(horizontal.as_ref().unwrap()) / wave_energy(vertical.as_ref().unwrap());
        assert!((got / 0.01 - 1.0).abs() < 1e-9, "{got}");
    }
    assert!((UPRIGHT * UPRIGHT + ACROSS * ACROSS - 1.0).abs() < 1e-15);
}

/// The fundamental of one string that loses nothing of its own decays vertically by
/// `1 - 2 kappa` a trip on its bridge, and horizontally, where the bridge is rigid, not at all:
/// the force goes as `e^(-g t) + h`, `g = -f ln(1 - 2 kappa)` and `h` the horizontal share.
#[test]
fn a_bridge_takes_its_part_of_every_trip() {
    let (f, kappa) = (200.0, 0.005);
    let c = StruckControls {
        decay: StringDecay::Unbounded,
        bridge: bridge(kappa, StringCount::One),
        ..plain(f)
    };
    let y = struck(&mut note_with(StringCount::One, 500.0, &c), 2.0, 48_000);
    let g = -f * (1.0 - 2.0 * kappa).ln();
    let want = |t: f64| (-g * t).exp() + across(kappa);
    let at = |t: f64| level(&y, f, t, 4_800);
    for t in [0.5, 0.8, 0.9] {
        let (got, figure) = (at(t) / at(0.2), want(t) / want(0.2));
        assert!(
            (got / figure - 1.0).abs() < 0.02,
            "{t}: {got} against {figure}"
        );
    }
}

/// The strings' decay times are their own: struck together on a bridge they fall by those and,
/// vertically, by what the bridge takes of every trip, `-f ln(1 - 2 kappa)`, beside them.
#[test]
fn a_bridge_takes_beside_the_strings_own_times() {
    let (f, t60, kappa) = (1_000.0, 2.0, 1e-3);
    let c = StruckControls {
        decay: flat(t60),
        bridge: bridge(kappa, StringCount::Three),
        ..plain(f)
    };
    let mut s = note_with(StringCount::Three, 1_500.0, &c);
    assert!(s.tail(Db::new(-60.0)).samples().is_some());
    let y = struck(&mut s, 2.0, 48_000);
    let g = -f * (1.0 - 2.0 * kappa).ln();
    let want = |t: f64| (-1000f64.ln() / t60 * t).exp() * ((-g * t).exp() + across(kappa));
    let got = level(&y, f, 0.6, 4_800) / level(&y, f, 0.1, 4_800);
    let figure = want(0.6) / want(0.1);
    assert!((got / figure - 1.0).abs() < 0.02, "{got} {figure}");
}

/// A piano's times end every note, the treble's too, where the two times would leave 0 Hz with no
/// loss.
#[test]
fn every_note_of_a_piano_has_an_end() {
    for midi in [21, 36, 60, 84, 96, 108] {
        let f = 440.0 * 2f64.powf((f64::from(midi) - 69.0) / 12.0);
        let c = StruckControls {
            frequency: Hz::new(f),
            ..StruckControls::DEFAULT
        };
        let s = note_with(StringCount::Three, 4_200.0, &c);
        let tail = s.tail(Db::new(-60.0)).samples();
        assert!(tail.is_some(), "{midi}");
    }
}

/// Over the note's controls the ceiling errs long and never short: after a unit force on the
/// strings, what the note puts out past [`tail`](StruckString::tail) sums to no more than the
/// floor. After a blow the ring is over within the ceiling and within the reading of the strings as
/// the hammer leaves them ([`tail_now`](StruckString::tail_now)); no reading is above the ceiling,
/// and the note reads its end by it.
#[test]
fn the_ceiling_is_never_short_whatever_the_controls() {
    let floor = Db::new(-40.0);
    let draw = noise(4_000, 33);
    let mut i = 0;
    let mut next = |lo: f64, hi: f64| {
        i += 1;
        lo + (hi - lo) * 0.5 * (draw[i % draw.len()] + 1.0)
    };
    // A high stiff note, oversampled: its strings fall under the level long before the half-bands
    // above them hold exact zeros.
    let high = StruckControls {
        frequency: Hz::new(3_070.45),
        inharmonicity: Inharmonicity::new(0.009_2).unwrap(),
        detune: [Cents::new(8.86), Cents::new(-10.09), Cents::new(-19.04)],
        impedance: StringImpedance::new(0.948).unwrap(),
        decay: ringing(0.136, 0.143),
        strike: StrikePosition::new(0.15).unwrap(),
        bridge: admittance(0.006),
    };
    for case in 0..19 {
        let count = [StringCount::One, StringCount::Two, StringCount::Three][case % 3];
        let count = if case == 18 {
            StringCount::Three
        } else {
            count
        };
        let (highest, lo, hi) = if case % 6 == 5 {
            (4_200.0, 1_000.0, 4_200.0)
        } else {
            (1_000.0, 60.0, 1_000.0)
        };
        let drawn = StruckControls {
            frequency: Hz::new(next(lo, hi)),
            inharmonicity: Inharmonicity::new(if case % 2 == 0 { 0.0 } else { next(1e-5, 0.01) })
                .unwrap(),
            detune: [
                Cents::new(next(-20.0, 20.0)),
                Cents::new(next(-20.0, 20.0)),
                Cents::new(next(-20.0, 20.0)),
            ],
            impedance: StringImpedance::new(10f64.powf(next(-1.0, 1.0))).unwrap(),
            decay: ringing(next(0.05, 1.0), next(0.02, 1.0)),
            strike: StrikePosition::new(next(0.0625, 0.5)).unwrap(),
            bridge: admittance(next(0.0, 0.02)),
        };
        let (highest, c) = if case == 18 {
            (4_200.0, high)
        } else {
            (highest, drawn)
        };
        let mut s = note_with(count, highest, &c);
        let ceiling = s.tail(floor).samples().unwrap().get();
        push(&mut s);
        let y = render(&mut s, ceiling + 12_000);
        let past: f64 = y[ceiling + 1..].iter().map(|v| v.abs()).sum();
        let level = floor.to_amplitude().get();
        assert!(past <= level, "{case} {c:?}: {past} past {ceiling}");

        s.reset();
        s.strike(&HammerControls::DEFAULT, speed(next(0.5, 8.0)));
        let mut most = 0.0f64;
        while !s.hammer.is_free() {
            s.tick();
            most = most.max(force(&s.hammer));
        }
        let level = Amplitude::new(level * most).unwrap();
        let reading = s.tail_now(level);
        // The reading once a block, and the frame the note first reads its end.
        let mut end = None;
        let y: Vec<f64> = (0..ceiling + 12_000)
            .map(|frame| {
                if frame % 64 == 0 {
                    match s.tail_now(level) {
                        Tail::None => {
                            end.get_or_insert(frame);
                        }
                        Tail::Finite(n) => assert!(
                            n.get() <= ceiling,
                            "{case} {c:?}: read {n:?} at {frame}, past {ceiling}"
                        ),
                        other => panic!("{case} {c:?}: read {other:?} at {frame}"),
                    }
                }
                s.tick()
            })
            .collect();
        assert!(
            end.is_some_and(|end| end <= ceiling),
            "{case} {c:?}: read its end at {end:?}, past {ceiling}"
        );
        let ring = y
            .iter()
            .rposition(|v| v.abs() > level.get())
            .map_or(0, |n| n + 1);
        assert!(ring > 0, "{case}: the blow is under the level");
        assert!(
            ring <= ceiling,
            "{case} {c:?}: a ring to {ring}, past {ceiling}"
        );
        match reading {
            Tail::Finite(n) => {
                assert!(
                    ring <= n.get(),
                    "{case} {c:?}: a ring to {ring}, read as {n:?}"
                );
            }
            other => assert_eq!(other, Tail::Unbounded, "{case} {c:?}"),
        }
    }
}

/// The bridge does not enter the ceiling, since what the strings do against each other does not
/// move it; the strings' own times do, at other controls as at the note's.
#[test]
fn the_tail_at_other_controls_takes_their_times_and_not_their_bridge() {
    let floor = Db::new(-60.0);
    let rigid = StruckControls {
        decay: flat(1.0),
        bridge: admittance(0.0),
        ..StruckControls::DEFAULT
    };
    let moving = StruckControls {
        bridge: admittance(0.01),
        ..rigid
    };
    let longer = StruckControls {
        decay: flat(2.0),
        ..rigid
    };
    let note = note_with(StringCount::Three, 500.0, &rigid);
    assert_eq!(note.tail_at(&moving, floor), note.tail(floor));
    assert_eq!(
        note.tail_at(&longer, floor),
        note_with(StringCount::Three, 500.0, &longer).tail(floor)
    );
    assert_ne!(note.tail_at(&longer, floor), note.tail(floor));
}

/// Two strings a few cents apart on a rigid bridge beat: the fundamental is at its least half a
/// beat after the strike.
#[test]
fn two_strings_on_a_rigid_bridge_beat_at_their_difference() {
    let f = 400.0;
    let c = StruckControls {
        detune: [Cents::new(-3.0), Cents::new(3.0), Cents::new(0.0)],
        decay: StringDecay::Unbounded,
        ..plain(f)
    };
    let y = struck(&mut note_with(StringCount::Two, 500.0, &c), 2.0, 36_000);
    let beat = f * (2f64.powf(3.0 / 1200.0) - 2f64.powf(-3.0 / 1200.0));
    let least = (0..400)
        .map(|i| 0.15 + 0.001 * f64::from(i))
        .min_by(|a, b| level(&y, f, *a, 2_400).total_cmp(&level(&y, f, *b, 2_400)))
        .unwrap();
    assert!(
        (least / (0.5 / beat) - 1.0).abs() < 0.05,
        "{least} {}",
        0.5 / beat
    );
    assert!(level(&y, f, least, 2_400) < 0.1 * level(&y, f, 0.05, 2_400));
}

/// Two strings on one bridge decay in two stages (Weinreich): with `g = -f ln(1 - 2 kappa)` and
/// `d` their difference in rad/s, under `g`, the fundamental of a strike's vertical motion goes
/// as `e^(-g t / 2) (cosh(b t) - g / (2 b) sinh(b t))`, `b = sqrt(g^2 - d^2) / 2`: fast at first,
/// through a null, then at the slow rate `g / 2 - b`. The horizontal motion, on a rigid end,
/// beats at its difference beside it: `h cos(d t / 2)`, `h` its share.
#[test]
fn two_strings_on_a_moving_bridge_decay_in_two_stages() {
    let (f, kappa, cent) = (400.0, 0.01, 1.5);
    let c = StruckControls {
        detune: [
            Cents::new(-cent / 2.0),
            Cents::new(cent / 2.0),
            Cents::new(0.0),
        ],
        bridge: bridge(kappa, StringCount::Two),
        decay: StringDecay::Unbounded,
        ..plain(f)
    };
    let y = struck(&mut note_with(StringCount::Two, 500.0, &c), 2.0, 96_000);
    let g = -f * (1.0 - 2.0 * kappa).ln();
    let d = TAU * f * (2f64.powf(cent / 2400.0) - 2f64.powf(-cent / 2400.0));
    let b = (g * g - d * d).sqrt() / 2.0;
    let want = |t: f64| {
        let vertical = (-g / 2.0 * t).exp() * ((b * t).cosh() - g / (2.0 * b) * (b * t).sinh());
        (vertical + across(kappa) * (d / 2.0 * t).cos()).abs()
    };
    let at = |t: f64| level(&y, f, t, 2_400);
    for t in [0.1, 0.2, 0.8, 1.2, 1.8] {
        let (got, figure) = (at(t) / at(0.05), want(t) / want(0.05));
        assert!(
            (got / figure - 1.0).abs() < 0.12,
            "{t}: {got} against {figure}"
        );
    }
}

/// A blow leaves the note with its hammer caught after it, and a hard one on a stiff felt with
/// hysteresis, again and again on a ringing low note or a high one, never grows the sound past
/// what the hammer's energy can be.
#[test]
fn repeated_blows_leave_the_hammer_free_and_the_sound_bounded() {
    let felts = [
        (1e2, 1.0, 0.0),
        (1.35e10, 2.5, 0.0),
        (1e16, 5.0, 0.0),
        (1e12, 3.5, 0.999),
    ];
    for (f, highest) in [(65.4, 500.0), (261.63, 500.0), (2_093.0, 3_000.0)] {
        for (k, p, eps) in felts {
            let mut hammer = HammerControls::DEFAULT;
            hammer.mass = HammerMass::new(0.01).unwrap();
            hammer.felt.stiffness = FeltStiffness::new(k).unwrap();
            hammer.felt.exponent = FeltExponent::new(p).unwrap();
            hammer.felt.hysteresis = FeltHysteresis::new(eps).unwrap();
            let c = StruckControls {
                frequency: Hz::new(f),
                decay: StringDecay::Unbounded,
                ..StruckControls::DEFAULT
            };
            let mut s = note_with(StringCount::Three, highest, &c);
            // The force of a wave on the bridge: the hammer's energy in one period's waves.
            let energy = 0.5 * 0.01 * 100.0;
            for blow in 1..=6 {
                s.strike(&hammer, speed(10.0));
                let y = render(&mut s, 4_000);
                assert!(s.hammer.is_free(), "{f} {k}: blow {blow}");
                // All `n` strings' energy at once in the few frames at the bridge.
                let most = y.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
                let bound = 2.0
                    * (3.0
                        * s.controls.impedance.get()
                        * f64::from(blow)
                        * energy
                        * (FS * s.decimator.as_ref().map_or(1, |d| d.factor().get()) as f64))
                        .sqrt();
                assert!(most.is_finite() && most <= bound, "{f} {k}: {most} {bound}");
            }
        }
    }
}

#[test]
fn a_note_that_is_not_struck_is_at_rest_and_silent() {
    let mut s = note_with(StringCount::Three, 500.0, &StruckControls::DEFAULT);
    assert!(s.is_at_rest());
    assert!(struck(&mut s, 0.0, 2_000).iter().all(|&y| y == 0.0));
    assert!(s.is_at_rest());
    assert!(struck(&mut s, 2.0, 2_000).iter().any(|&y| y.abs() > 1.0));
    assert!(!s.is_at_rest());
    s.strike(&HammerControls::DEFAULT, speed(2.0));
    s.reset();
    assert!(s.is_at_rest());
    assert!(render(&mut s, 2_000).iter().all(|&y| y == 0.0));
}

/// Horizontal motion alone is a note that rings: not at rest, and its reading is that of its
/// ring, never short.
#[test]
fn horizontal_motion_alone_is_read_to_its_end() {
    let c = StruckControls {
        decay: flat(0.5),
        ..StruckControls::DEFAULT
    };
    let mut s = note_with(StringCount::Two, 500.0, &c);
    let share = s.share;
    s.horizontal
        .iter_mut()
        .flatten()
        .for_each(|t| t.inject(share));
    assert!(!s.is_at_rest());
    let level = Db::new(-60.0).to_amplitude();
    let reading = s.tail_now(level).samples().unwrap().get();
    let y = render(&mut s, reading + 12_000);
    let ring = y
        .iter()
        .rposition(|v| v.abs() > level.get())
        .map_or(0, |n| n + 1);
    assert!(ring > 12_000 && ring <= reading, "{ring} {reading}");
}

/// A rail that is not finite is reset after the block that wrote it.
#[test]
fn a_note_that_is_not_finite_is_reset_after_its_block() {
    let mut s = note_with(StringCount::Two, 500.0, &StruckControls::DEFAULT);
    struck(&mut s, 2.0, 100);
    s.strings[0].as_mut().unwrap().inject(f64::NAN);
    render(&mut s, 2_000);
    assert!(s.is_finite() && s.is_at_rest());
    struck(&mut s, 2.0, 100);
    s.horizontal[1].as_mut().unwrap().inject(f64::NAN);
    render(&mut s, 2_000);
    assert!(s.is_finite() && s.is_at_rest());
}

/// While a hammer is on its way the tail is not known. After it, a force of 1 N on the strings
/// leaves at most `floor` of output past the tail, coupled, mistuned, stiff and oversampled, and
/// the figure is at most 6 times the ring.
#[test]
fn the_tail_covers_the_note_once_the_hammer_has_gone() {
    let floor = Db::new(-60.0);
    let cases = [
        (
            500.0,
            StringCount::Three,
            StruckControls {
                decay: ringing(1.0, 0.2),
                ..StruckControls::DEFAULT
            },
        ),
        (
            500.0,
            StringCount::Two,
            StruckControls {
                frequency: Hz::new(110.0),
                decay: ringing(0.8, 0.5),
                bridge: admittance(0.02),
                ..StruckControls::DEFAULT
            },
        ),
        (
            6_000.0,
            StringCount::Three,
            StruckControls {
                frequency: Hz::new(3_000.0),
                decay: ringing(0.5, 0.4),
                ..StruckControls::DEFAULT
            },
        ),
    ];
    for (highest, count, c) in cases {
        let mut s = note_with(count, highest, &c);
        let ahead = s.tail_at(&c, floor);
        s.strike(&HammerControls::DEFAULT, speed(2.0));
        assert_eq!(s.tail(floor), Tail::Unknown);
        render(&mut s, 4_000);
        assert_eq!(s.tail(floor), ahead);
        let tail = ahead.samples().unwrap().get();
        s.reset();
        push(&mut s);
        let y = render(&mut s, tail + 48_000);
        let past: f64 = y[tail + 1..].iter().map(|v| v.abs()).sum();
        let level = floor.to_amplitude().get();
        assert!(past <= level, "{c:?}: {past} past {tail}");
        let early: f64 = y[tail / 6..].iter().map(|v| v.abs()).sum();
        assert!(early > level, "{c:?}: {tail} is far past the ring");
    }
}

#[test]
fn a_note_with_no_decay_has_no_end() {
    let c = StruckControls {
        decay: StringDecay::Unbounded,
        ..StruckControls::DEFAULT
    };
    let s = note_with(StringCount::Three, 500.0, &c);
    assert_eq!(s.tail(Db::new(-60.0)), Tail::Unbounded);
}

#[test]
fn strikes_blocks_retargets_and_tails_do_not_allocate() {
    let mut s = note_with(StringCount::Three, 3_000.0, &StruckControls::DEFAULT);
    let mut block = vec![0.0; 512];
    assert_no_alloc(|| {
        s.strike(&HammerControls::DEFAULT, speed(3.0));
        s.process(&mut block);
        s.retarget(&plain(880.0));
        s.process(&mut block);
        let _ = s.tail(Db::new(-60.0));
        let _ = s.tail_at(&StruckControls::DEFAULT, Db::new(-90.0));
        s.reset();
    });
}

/// Controls outside what the note plays are limited: a pitch to the range's top, a detune to 50
/// cents, and a pitch or a detune that is not a number to the string's own reading of it.
#[test]
fn controls_outside_the_range_are_limited() {
    let y = |c: StruckControls| struck(&mut note_with(StringCount::Two, 500.0, &c), 2.0, 2_000);
    assert_eq!(y(plain(20_000.0)), y(plain(500.0)));
    let wide = |cents: f64| StruckControls {
        detune: [Cents::new(cents), Cents::new(0.0), Cents::new(0.0)],
        ..plain(220.0)
    };
    assert_eq!(y(wide(900.0)), y(wide(50.0)));
    assert_eq!(y(wide(f64::NAN)), y(wide(0.0)));
}

/// A `Param` of the strike's position and of the bridge's admittance holds its number.
#[cfg(feature = "param")]
#[test]
fn the_position_and_the_admittance_are_params_with_their_own_ranges() {
    use tutti_param::{Param, ParamValue};

    fn check<P: ParamValue + core::fmt::Debug>(start: P, next: P, edge: f64, past: f64) {
        let control = Param::new(start);
        let reader = control.clone();
        control.store(next);
        assert_eq!(reader.load(), next);
        assert!(P::checked_from_cell(edge).is_some());
        assert_eq!(P::checked_from_cell(past), None);
        assert_eq!(P::from_cell(past).to_cell(), edge);
    }

    let at = |v| StrikePosition::new(v).unwrap();
    check(at(0.1), at(0.2), 0.5, 0.6);
    let y = |v| BridgeAdmittance::new(v).unwrap();
    check(y(0.01), y(0.02), 1.0, 1.5);
}

/// The energy of a note: its hammer's, and each string's waves, of both planes, at `Z` a frame
/// of the loop.
fn energy(s: &StruckString<f64>) -> f64 {
    let fs = FS * s.oversampling().map_or(1, OversamplingFactor::get) as f64;
    let waves: f64 = s.planes().map(wave_energy).sum();
    hammer_energy(&s.hammer) + s.controls.impedance.get() * waves / fs
}

/// With string controls that stay put, a note's energy never grows but by the `m v^2 / 2` of a
/// strike: hammer, strings and bridge, stiff or not, at every frame of the loop, whatever the
/// controls and however often it is struck.
#[test]
fn no_frame_of_a_note_adds_energy() {
    let draw = noise(4_000, 21);
    let mut i = 0;
    let mut next = |lo: f64, hi: f64| {
        i += 1;
        lo + (hi - lo) * 0.5 * (draw[i % draw.len()] + 1.0)
    };
    for case in 0..24 {
        let count = [StringCount::One, StringCount::Two, StringCount::Three][case % 3];
        let (highest, lo, hi) = if case % 4 == 3 {
            (3_000.0, 1_000.0, 3_000.0)
        } else {
            (500.0, 60.0, 500.0)
        };
        let decays = case % 8 < 4;
        let c = StruckControls {
            frequency: Hz::new(next(lo, hi)),
            inharmonicity: Inharmonicity::new(if case % 2 == 0 { 0.0 } else { next(1e-5, 0.01) })
                .unwrap(),
            detune: [
                Cents::new(next(-20.0, 20.0)),
                Cents::new(next(-20.0, 20.0)),
                Cents::new(next(-20.0, 20.0)),
            ],
            impedance: StringImpedance::new(10f64.powf(next(-1.0, 1.0))).unwrap(),
            decay: if decays {
                ringing(next(0.1, 8.0), next(0.05, 1.0))
            } else {
                StringDecay::Unbounded
            },
            strike: StrikePosition::new(next(0.0625, 0.5)).unwrap(),
            bridge: admittance(next(0.0, 0.02)),
        };
        let mut s = note_with(count, highest, &c);
        let mut given = 0.0;
        let mut before = 0.0;
        let mut most = 0.0f64;
        for n in 0..2_400 {
            if n % 600 == 0 {
                let p = next(1.0, 5.0);
                let mut hammer = HammerControls::DEFAULT;
                hammer.mass = HammerMass::new(10f64.powf(next(-3.3, -1.0))).unwrap();
                hammer.felt.exponent = FeltExponent::new(p).unwrap();
                let k = (10.0 / 10f64.powf(next(-5.0, -2.0)).powf(p)).clamp(1e2, 1e16);
                hammer.felt.stiffness = FeltStiffness::new(k).unwrap();
                hammer.felt.hysteresis = FeltHysteresis::new(next(0.0, 0.999)).unwrap();
                let v = next(0.1, 10.0);
                let blow = 0.5 * hammer.mass.get() * v * v;
                s.strike(&hammer, speed(v));
                let now = energy(&s);
                assert!(
                    now <= before + blow * (1.0 + 1e-9),
                    "{case} {n}: {before} to {now}"
                );
                given += blow;
                before = now;
            }
            s.frame();
            let now = energy(&s);
            assert!(
                now <= before + 1e-9 * given,
                "{case} {n} {c:?}: {before} to {now}"
            );
            before = now;
            most = most.max(now - hammer_energy(&s.hammer));
        }
        // The blows reach the strings: the sum is not of silence.
        assert!(most > 0.02 * given / 4.0, "{case}: {most} of {given}");
    }
}
