use super::*;
use crate::VibratoError;

#[test]
fn a_vibrato_depth_is_the_closed_form_of_its_swing() {
    // The peak pitch ratio of `d(t) = centre + D sin(2 pi r t)` is `1 + 2 pi r D`, which is `2^(swing /
    // 1200)` for the depth `D` of the sweep.
    for (cents, hz) in [(10.0, 0.5), (50.0, 5.0), (100.0, 6.5), (200.0, 4.0)] {
        let sweep = Sweep::vibrato(Seconds::new(0.01), Cents::new(cents), Hz::new(hz)).unwrap();
        let peak_rise = core::f64::consts::TAU * hz * sweep.depth.get();
        let want = 2f64.powf(cents / 1200.0) - 1.0;
        assert!((peak_rise - want).abs() < 1e-12, "{cents} cents at {hz} Hz");
        assert_eq!(sweep.feedback, Feedback::NEUTRAL);
        assert_eq!(
            (sweep.centre, sweep.rate),
            (Seconds::new(0.01), Hz::new(hz))
        );
    }
}

/// A vibrato of zero swing or zero rate is a plain delay (no depth), valid and the same under the
/// clamped form; a rate or a swing below zero or not finite is refused by name by the checked
/// form.
#[test]
fn a_vibrato_of_zero_swing_or_rate_is_a_plain_delay_and_the_rest_is_refused() {
    let centre = Seconds::new(0.01);
    let vibrato = |cents: f64, hz: f64| Sweep::vibrato(centre, Cents::new(cents), Hz::new(hz));
    assert!(vibrato(50.0, 5.0).is_ok());
    for (cents, hz) in [(0.0, 5.0), (50.0, 0.0), (0.0, 0.0)] {
        let sweep = vibrato(cents, hz).unwrap();
        assert_eq!(sweep.depth, Seconds::ZERO, "{cents} cents at {hz} Hz");
        assert_eq!(sweep.centre, centre);
        assert_eq!(sweep.rate, Hz::new(hz));
        assert_eq!(sweep.feedback, Feedback::NEUTRAL);
    }
    for hz in [-1.0, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            vibrato(50.0, hz),
            Err(VibratoError::Rate(Hz::new(hz))),
            "{hz} Hz"
        );
    }
    // A NaN is not equal to itself: the variant says what was refused.
    assert!(matches!(vibrato(50.0, f64::NAN), Err(VibratoError::Rate(r)) if r.get().is_nan()));
    for cents in [-10.0, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            vibrato(cents, 5.0),
            Err(VibratoError::Swing(Cents::new(cents))),
            "{cents} cents"
        );
    }
    assert!(matches!(vibrato(f64::NAN, 5.0), Err(VibratoError::Swing(s)) if s.get().is_nan()));
    // The rate is the first refusal when both are wrong.
    assert!(matches!(vibrato(-1.0, -1.0), Err(VibratoError::Rate(_))));
}

/// The clamped vibrato takes every swing and rate, gives the checked form's sweep where that is
/// taken, and a depth that is finite whatever the pair.
#[test]
fn the_clamped_vibrato_takes_every_swing_and_rate() {
    let centre = Seconds::new(0.01);
    let clamped =
        |cents: f64, hz: f64| Sweep::vibrato_clamped(centre, Cents::new(cents), Hz::new(hz));
    for (cents, hz) in [
        (10.0, 0.5),
        (50.0, 5.0),
        (0.0, 5.0),
        (50.0, 0.0),
        (1.0e6, 1.0e-300),
    ] {
        assert_eq!(
            Ok(clamped(cents, hz)),
            Sweep::vibrato(centre, Cents::new(cents), Hz::new(hz)),
            "{cents} cents at {hz} Hz"
        );
    }
    for (cents, hz) in [
        (f64::NAN, 5.0),
        (-3.0, 5.0),
        (f64::NEG_INFINITY, 5.0),
        (50.0, f64::NAN),
        (50.0, -5.0),
        (50.0, f64::NEG_INFINITY),
    ] {
        let sweep = clamped(cents, hz);
        assert_eq!(sweep.depth, Seconds::ZERO, "{cents} cents at {hz} Hz");
        assert!(sweep.rate.get() >= 0.0);
    }
    for (cents, hz) in [
        (f64::INFINITY, 5.0),
        (1.0e9, 5.0),
        (50.0, f64::INFINITY),
        (50.0, 1.0e-320),
        (f64::MAX, 1.0e-320),
    ] {
        let sweep = clamped(cents, hz);
        assert!(
            sweep.depth.get().is_finite() && sweep.rate.get().is_finite(),
            "{cents} cents at {hz} Hz: {sweep:?}"
        );
    }
    assert_eq!(clamped(f64::INFINITY, 5.0).depth.get(), f64::MAX);
    assert_eq!(clamped(50.0, 1.0e-320).depth.get(), f64::MAX);
    assert!(clamped(50.0, f64::INFINITY).depth.get() < 1e-300);
}

#[test]
fn the_default_sweeps_nothing() {
    assert_eq!(Sweep::default(), Sweep::DEFAULT);
    assert_eq!(Sweep::DEFAULT.depth, Seconds::ZERO);
    assert_eq!(Sweep::DEFAULT.feedback, Feedback::NEUTRAL);
}
