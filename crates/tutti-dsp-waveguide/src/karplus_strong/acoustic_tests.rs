//! The plucked strings against the mechanics of a string. J. Woodhouse, *Euphonics*
//! (<https://euphonics.org>), section 5.4.1, "Motion of a plucked string as a modal sum", and
//! sections 5.4.4 and 5.4.5, the losses of a string by bending and in air.
//!
//! A string plucked at `a` of its length `L` has its mode `n` in proportion to
//! `sin(n pi a / L)` (5.4.1, eq. 12), so none where `n a / L` is whole. The loss factor of a mode
//! rises with `n^2` by bending and falls only as the square root of the frequency in air, so the
//! higher modes die sooner (5.4.4, 5.4.5).
//!
//! # Findings
//!
//! Figures outside the law, with the default controls. No test pins them.
//!
//! - **Low strings:** by the measured nylon string (`GuitarStrings::Nylon`), the 12th partial of
//!   the low E dies only 0.22 nepers a second faster than its fundamental, so with a `decay` of 2 s
//!   the two ring not far apart (1.6 s on the model's one-pole, 1.9 s by the string's law, against
//!   2.0 s); the losses bite above 2 kHz. The guitar's body, which takes more at some frequencies
//!   than others, is not modelled.
//! - **The pluck point of a `WaveguideString`:** it is rounded to a whole frame of the rail, so the
//!   harmonic at `n = L / a` is a dip and no null: a fifth of the way along, the fifth is 12 to
//!   27 dB under its neighbours up to 147 Hz, under 10 at 220 Hz and none to see at 440 Hz, and
//!   the tenth is down as little as 7.

use core::f64::consts::TAU;

use tutti_dsp_acoustics::partials;
use tutti_units::{Hz, Normalized, SampleRate, Seconds};

use super::*;
use crate::testing::{AVERAGE, amplitude};
use crate::{PickComb, StringLoss, WaveguideControls, WaveguideString};

/// A fifth of the string from its end, `WaveguideControls`' own excitation.
const PLUCK: f64 = 0.2;

/// The levels of harmonics 1 to 11 of `y` at the pitch `f0`, in dB.
fn harmonics(y: &[f64], f0: f64) -> Vec<f64> {
    (1..=11)
        .map(|n| 20.0 * amplitude(y, TAU * f0 * f64::from(n) / 48_000.0).log10())
        .collect()
}

/// An impulse into a Karplus-Strong string of `f0` through `comb`, `seconds` long.
fn karplus(f0: f64, loss: StringLoss, comb: Option<&mut PickComb<f64>>, seconds: f64) -> Vec<f64> {
    let mut s = KarplusStrong::<f64>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    s.retarget(&KarplusStrongControls {
        frequency: Hz::new(f0),
        loss,
        ..KarplusStrongControls::DEFAULT
    });
    let mut x = vec![0.0; (48_000.0 * seconds) as usize];
    x[0] = 1.0;
    if let Some(comb) = comb {
        comb.process(&mut x);
    }
    s.process(&mut x);
    x
}

/// An impulse on a `WaveguideString` of `f0` at [`PLUCK`], `seconds` long.
fn waveguide(f0: f64, seconds: f64) -> Vec<f64> {
    let mut s = WaveguideString::<f64>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    s.retarget(&WaveguideControls {
        frequency: Hz::new(f0),
        excitation: Normalized::new(PLUCK).unwrap(),
        pickup: Normalized::new(0.93).unwrap(),
        ..WaveguideControls::DEFAULT
    });
    let mut x = vec![0.0; (48_000.0 * seconds) as usize];
    x[0] = 1.0;
    s.process(&mut x);
    x
}

/// Asserts that `harmonics`, those with a node where the string is plucked, are `depth` dB under
/// both their neighbours.
#[track_caller]
fn assert_missing(db: &[f64], harmonics: &[usize], depth: f64) {
    for &n in harmonics {
        let (below, at, above) = (db[n - 2], db[n - 1], db[n]);
        assert!(at < below - depth && at < above - depth, "H{n}: {db:?}");
    }
}

/// The pick comb takes out the harmonics with a node at the pick.
#[test]
fn a_pick_a_fifth_along_leaves_out_every_fifth_harmonic() {
    for f0 in [110.0, 220.0, 440.0] {
        let mut comb = PickComb::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
        comb.retarget(Normalized::new(PLUCK).unwrap(), Hz::new(f0));
        let y = karplus(f0, AVERAGE, Some(&mut comb), 0.35);
        assert_missing(&harmonics(&y, f0), &[5, 10], 15.0);
    }
}

/// So does the point a `WaveguideString` is excited at, at the fifth harmonic of a low string.
#[test]
fn an_excitation_a_fifth_along_dips_the_fifth_harmonic_of_a_low_string() {
    for f0 in [98.0, 110.0, 146.83] {
        assert_missing(&harmonics(&waveguide(f0, 0.35), f0), &[5], 10.0);
    }
}

/// Each partial of a plucked string dies sooner than the one below it, on both models at their
/// default loss.
#[test]
fn a_higher_partial_dies_sooner() {
    let guitar = StringLoss::default();
    for y in [karplus(220.0, guitar, None, 1.5), waveguide(220.0, 1.5)] {
        let found = partials(&y, SampleRate::HZ_48000, Hz::new(220.0), 8);
        assert!(found.len() >= 6, "{} partials", found.len());
        let times: Vec<f64> = found
            .iter()
            .map(|p| p.t60_over(Seconds::new(1.0)).unwrap().get())
            .collect();
        assert!(times.windows(2).all(|t| t[1] < t[0]), "{times:?}");
        // By a fifth over the series: more than the reader's error of a few percent.
        assert!(times[times.len() - 1] < 0.8 * times[0], "{times:?}");
    }
}
