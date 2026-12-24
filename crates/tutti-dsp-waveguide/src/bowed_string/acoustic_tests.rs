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
//! Figures outside the published ones, at G3 (196 Hz), a T60 of 1 s and a capture velocity of 0.5.
//! The bow force here is the table's, from 0 to 1, and no force in newtons. No test pins them.
//!
//! - **Least force against position:** at a bow velocity of 0.2 it is 0.64, 0.46, 0.35 and 0.28 at
//!   `beta` 0.07, 0.1, 0.14 and 0.2: near `beta^-0.8`, against `beta^-2`.
//! - **Least force against speed:** doubling the velocity from 0.1 raises it by 1.7 to 2.4 times,
//!   against 2.
//! - **Least force against losses:** halving the T60 raises it by 1.1 to 1.35 times at `beta` 0.1
//!   to 0.2 where Schelleng's goes as the losses, and at 0.07 and a velocity of 0.2 leaves no
//!   force up to 1 that gives Helmholtz motion.
//! - **Greatest force:** near the bridge there is none, for the force ends at 1. What lies over
//!   the Helmholtz region where it ends first is in places a string at rest, the bow sliding
//!   steadily on it, not the raucous motion of a bow pressed too hard: the table's flat centre
//!   is a finite reflection, a friction that rises with the slip, and no sticking.

use super::*;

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
    let at = 1.0 - s.taps().excitation.get() as f64 / (s.tuning().whole().get() / 2) as f64;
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
