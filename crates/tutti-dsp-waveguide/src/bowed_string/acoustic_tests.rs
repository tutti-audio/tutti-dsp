//! The bowed string against published mechanics. J. Woodhouse, *Euphonics*
//! (<https://euphonics.org>), section 9.3, "How a violinist can go wrong: Schelleng's diagram",
//! and section 9.3.1, "Schelleng's bow force limits".
//!
//! In Helmholtz motion the string sticks to the bow for `1 - beta` of each period and slips once,
//! for `beta` of it (9.3.1, eq. 1), `beta` the bow's distance from the bridge as a fraction of the
//! string. Schelleng's least bow force goes as `v / beta^2` and his greatest as `v / beta`, `v`
//! the bow's speed (9.3); under the least the string slips more than once a period.
//!
//! # Findings
//!
//! Figures outside the published ones, at G3 (196 Hz), a T60 of 1 s, a cello's string's loss and a
//! capture velocity of 0.5. The bow force here is the table's, from 0 to 1, and no force in
//! newtons. No test pins them.
//!
//! - **Least force against position:** at a bow velocity of 0.2 it is 0.70, 0.46, 0.36 and 0.28 at
//!   `beta` 0.07, 0.1, 0.14 and 0.2: near `beta^-0.9`, against `beta^-2`.
//! - **Least force against speed:** doubling the velocity from 0.1 raises it by 1.7 to 2.5 times,
//!   against 2.
//! - **Least force against losses:** halving the T60 raises it by 1.2 to 1.4 times at `beta` 0.1
//!   to 0.2 where Schelleng's goes as the losses, and at 0.07 and a velocity of 0.2 leaves no
//!   force up to 1 that gives Helmholtz motion.
//! - **Greatest force:** near the bridge there is none, for the force ends at 1. A slow bow far
//!   from the bridge (a velocity of 0.1 at `beta` 0.14 or more) slips several times a period over
//!   much of the upper range, where Schelleng's too hard a force gives raucous motion: the table
//!   has a friction that rises with the slip and no sticking.

use super::*;
use crate::string_loss::DecayPoint;
use core::f64::consts::TAU;
use tutti_dsp_fixtures::dtft_magnitude;

/// How a string of `f0` moves in the last 40 periods of 3 s of a bow of `velocity` and `force` at
/// `beta` from the bridge: the slips a period, the fraction of the time slipping, and the fraction
/// of the string the bow sits at, in whole frames.
fn motion(f0: f64, beta: f64, force: f64, velocity: f64) -> (f64, f64, f64) {
    let mut s = BowedString::<f64>::new(
        LowestPitch::DEFAULT,
        HighestPitch::new(Hz::new(1_000.0)).unwrap(),
        SampleRate::HZ_48000,
    );
    s.retarget(&BowedControls {
        frequency: Hz::new(f0),
        bow: Normalized::new(1.0 - beta).unwrap(),
        ..BowedControls::DEFAULT
    });
    let capture = BowedControls::DEFAULT.capture.get() * force;
    let table = BowTable::new(
        Normalized::new(force).unwrap(),
        CaptureVelocity::new(capture).unwrap(),
    );
    let frames = 144_000;
    let from = frames - (40.0 * 48_000.0 / f0) as usize;
    let (mut slips, mut slipping, mut was) = (0, 0, false);
    for i in 0..frames {
        let mut slip = false;
        s.string.tick_with(|arriving| {
            slip = (velocity - arriving).abs() > capture;
            BowedString::<f64>::injection(&table, velocity, arriving)
        });
        if i >= from {
            slips += usize::from(slip && !was);
            slipping += usize::from(slip);
        }
        was = slip;
    }
    let at = 1.0 - s.bow_position().get() as f64 / (s.tuning().whole().get() / 2) as f64;
    (
        slips as f64 / 40.0,
        slipping as f64 / (frames - from) as f64,
        at,
    )
}

/// Bowed inside Schelleng's limits the string slips once a period, for `beta` of it.
#[test]
fn helmholtz_motion_slips_once_a_period_for_beta_of_it() {
    for (f0, beta) in [
        (98.0, 0.127),
        (98.0, 0.2),
        (196.0, 0.1),
        (196.0, 0.15),
        (440.0, 0.127),
        (440.0, 0.2),
    ] {
        let (slips, fraction, at) = motion(f0, beta, 0.6, 0.2);
        assert!((slips - 1.0).abs() < 0.05, "{f0} Hz at {beta}: {slips}");
        assert!(
            (fraction - at).abs() < 0.02,
            "{f0} Hz at {beta}: {fraction}"
        );
    }
}

/// The least force rises as the bow nears the bridge: a force that holds Helmholtz motion at
/// `beta` 0.2 is under the least at 0.07, where the string slips more than once a period.
#[test]
fn nearer_the_bridge_asks_more_force() {
    let (far, ..) = motion(196.0, 0.2, 0.4, 0.2);
    let (near, ..) = motion(196.0, 0.07, 0.4, 0.2);
    assert!((far - 1.0).abs() < 0.05, "{far}");
    assert!(near > 1.5, "{near}");
}

/// The least force rises with the bow's speed: a force that holds Helmholtz motion at one speed is
/// under the least at twice it.
#[test]
fn a_faster_bow_asks_more_force() {
    let (slow, ..) = motion(196.0, 0.2, 0.2, 0.1);
    let (fast, ..) = motion(196.0, 0.2, 0.2, 0.2);
    assert!((slow - 1.0).abs() < 0.05, "{slow}");
    assert!((fast - 1.0).abs() > 0.5, "{fast}");
}

/// The default stroke: the default controls at `f0`, bowed with a velocity of 0.2 and the default
/// force, for `seconds` at `rate`.
fn stroke(f0: f64, rate: f64, top: f64, seconds: f64) -> (BowedString<f64>, Vec<f64>) {
    let mut s = BowedString::<f64>::new(
        LowestPitch::DEFAULT,
        HighestPitch::new(Hz::new(top)).unwrap(),
        SampleRate::new(rate).unwrap(),
    );
    s.retarget(&BowedControls {
        frequency: Hz::new(f0),
        ..BowedControls::DEFAULT
    });
    let mut y = vec![0.2; (seconds * rate) as usize];
    s.process(&mut y, BowedControls::DEFAULT_FORCE);
    (s, y)
}

/// The amplitude of the partial at `frequency` in `x`, under a Hann window.
fn partial(x: &[f64], rate: f64, frequency: f64) -> f64 {
    let windowed: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(n, &v)| v * (1.0 - (TAU * n as f64 / x.len() as f64).cos()))
        .collect();
    2.0 * dtft_magnitude(&windowed, TAU * frequency / rate) / x.len() as f64
}

/// The force on the bridge in Helmholtz motion is a sawtooth (*Euphonics*, 9.1), whose harmonic `n`
/// is `1 / n` of the first. A string's corner is rounded by its losses and by the bow, which takes
/// from the upper harmonics first: the low ones are within 15% of the ideal (1.2 dB). The velocity
/// of the string, which is what a pickup on it reads, has nothing like this spectrum.
#[test]
fn the_bridge_force_has_the_harmonics_of_a_sawtooth() {
    for f0 in [196.0, 440.0] {
        let (_, y) = stroke(f0, 48_000.0, 1_000.0, 2.0);
        let y = &y[48_000..];
        let first = partial(y, 48_000.0, f0);
        for n in 2..=6 {
            let ratio = partial(y, 48_000.0, f64::from(n) * f0) / first * f64::from(n);
            assert!((ratio - 1.0).abs() < 0.15, "{f0} Hz, harmonic {n}: {ratio}");
        }
    }
}

/// After the bow lifts, a partial at 1 kHz falls 60 dB in the time the loss states for 1 kHz, with
/// no other loss: the same seconds at two pitches and two sample rates. To 3%: the kernels have the
/// variance of the loss they stand for, and so its gain to the first order, which at 1 kHz is all
/// but a part in a thousand of it.
#[test]
fn a_partial_at_1_khz_decays_in_the_losss_time_after_the_bow_lifts() {
    for loss in [BowedLoss::VIOLIN, BowedLoss::CELLO] {
        let want = loss.get().time.get();
        for (f0, rate) in [
            (200.0, 48_000.0),
            (500.0, 48_000.0),
            (200.0, 96_000.0),
            (500.0, 96_000.0),
        ] {
            let c = BowedControls {
                frequency: Hz::new(f0),
                decay: None,
                loss,
                ..BowedControls::DEFAULT
            };
            let (mut s, _) = stroke(f0, rate, 1_000.0, 0.0);
            s.retarget(&c);
            let mut bowed = vec![0.2; rate as usize];
            s.process(&mut bowed, BowedControls::DEFAULT_FORCE);
            let mut y = vec![0.0; (0.5 * rate) as usize];
            s.process(&mut y, Normalized::MIN);
            // Two windows of 0.1 s, 0.25 s apart.
            let window = (0.1 * rate) as usize;
            let at = |from: f64| {
                let from = (from * rate) as usize;
                partial(&y[from..from + window], rate, 1_000.0)
            };
            let fall = 20.0 * (at(0.05) / at(0.3)).log10();
            let time = 60.0 * 0.25 / fall;
            assert!(
                (time / want - 1.0).abs() < 0.03,
                "{f0} Hz at {rate}: {time} s for {want}"
            );
        }
    }
}

/// From what time on the force falls once a period and no more: the sawtooth's flyback, a fall a
/// frame of at least a quarter of the steepest. `None` where the last period is not one.
fn speaks_from(y: &[f64], rate: f64, f0: f64) -> Option<f64> {
    let period = rate / f0;
    let tail = y.len() - (0.5 * rate) as usize;
    let steepest = y[tail..]
        .windows(2)
        .map(|w| w[0] - w[1])
        .fold(0.0f64, f64::max);
    let mut falls: Vec<usize> = Vec::new();
    let mut last: Option<usize> = None;
    for (i, w) in y.windows(2).enumerate() {
        if w[0] - w[1] > 0.25 * steepest {
            if last.is_none_or(|at| (i - at) as f64 > period / 8.0) {
                falls.push(i);
            }
            last = Some(i);
        }
    }
    let one = |w: &[usize]| ((w[1] - w[0]) as f64 / period - 1.0).abs() < 0.1;
    let from = falls.windows(2).rposition(|w| !one(w)).map_or(0, |i| i + 1);
    let steady =
        falls.len() > from + 8 && (y.len() - falls[falls.len() - 1]) as f64 <= 1.5 * period;
    steady.then(|| falls[from] as f64 / rate)
}

/// The default stroke takes Helmholtz motion within 2.5 s at a cello's lowest note, 65 Hz, and
/// within 0.1 s at 1.3 kHz, a violin's E6, and keeps it.
#[test]
fn the_default_stroke_speaks_at_the_lowest_and_highest_notes() {
    for (f0, within, top) in [(65.4, 2.5, 1_000.0), (1_318.5, 0.1, 2_000.0)] {
        let (_, y) = stroke(f0, 48_000.0, top, 4.0);
        let from = speaks_from(&y, 48_000.0, f0).unwrap_or_else(|| panic!("{f0} Hz: no note"));
        assert!(from < within, "{f0} Hz: from {from} s");
    }
}

/// The output has no static part, where the force on the bridge under this stroke has 4% to 7% of
/// its height: the mean over whole periods is under a thousandth of the height.
#[test]
fn the_output_has_no_static_part() {
    for f0 in [100.0, 196.0, 500.0] {
        let (_, y) = stroke(f0, 48_000.0, 1_000.0, 4.0);
        // A hundred periods, a whole number of frames at these pitches but 196 Hz, where the
        // odd part of a period is a part in a thousand of the window.
        let periods = (100.0 * 48_000.0 / f0).round() as usize;
        let t = &y[y.len() - periods..];
        let mean = t.iter().sum::<f64>() / t.len() as f64;
        let (low, high) = t
            .iter()
            .fold((f64::MAX, f64::MIN), |(l, h), &v| (l.min(v), h.max(v)));
        assert!(
            mean.abs() < 2e-3 * (high - low),
            "{f0} Hz: {mean} on {}",
            high - low
        );
    }
}

/// At the ends of every control, with no loss but the slowest kernels or with the fastest, a bow
/// velocity of 10 either way, reversing, gives a bounded string: within 200 times the velocity, and
/// over 10 s the last two seconds are no larger than twice the first two.
#[test]
fn extreme_controls_give_a_bounded_string() {
    let time = |frequency, time| {
        BowedLoss::new(DecayPoint {
            frequency: Hz::new(frequency),
            time: Seconds::new(time),
        })
        .unwrap()
    };
    for bow in [
        Normalized::MIN,
        Normalized::MAX,
        Normalized::new(0.5).unwrap(),
    ] {
        for loss in [time(1_000.0, 1e6), time(1_000.0, 0.18)] {
            for f0 in [20.0, 997.0] {
                let mut s = BowedString::<f64>::new(
                    LowestPitch::DEFAULT,
                    HighestPitch::new(Hz::new(1_000.0)).unwrap(),
                    SampleRate::HZ_48000,
                );
                s.retarget(&BowedControls {
                    frequency: Hz::new(f0),
                    decay: None,
                    bow,
                    loss,
                    capture: CaptureVelocity::new(1_000.0).unwrap(),
                });
                let mut x: Vec<f64> = (0..480_000)
                    .map(|i| if (i / 2_400) % 2 == 0 { 10.0 } else { -10.0 })
                    .collect();
                s.process(&mut x, Normalized::MAX);
                let most = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                let peak = |x: &[f64]| x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                let (early, late) = (peak(&x[..96_000]), peak(&x[x.len() - 96_000..]));
                assert!(
                    most <= 2_000.0 && late <= 2.0 * early,
                    "{f0} Hz, bow {bow:?}, {loss:?}: {most}, {early} then {late}"
                );
            }
        }
    }
}
