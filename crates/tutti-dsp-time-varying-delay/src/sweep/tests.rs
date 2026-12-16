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

#[test]
fn a_vibrato_needs_a_rate_and_a_swing_above_zero() {
    let at =
        |cents: f64, hz: f64| Sweep::vibrato(Seconds::new(0.01), Cents::new(cents), Hz::new(hz));
    assert!(at(50.0, 5.0).is_ok());
    for hz in [0.0, -1.0, f64::INFINITY] {
        assert_eq!(
            at(50.0, hz),
            Err(VibratoError::Rate(Hz::new(hz))),
            "{hz} Hz"
        );
    }
    // A NaN is not equal to itself: the variant says what was refused.
    assert!(matches!(at(50.0, f64::NAN), Err(VibratoError::Rate(r)) if r.get().is_nan()));
    for cents in [0.0, -10.0, f64::INFINITY] {
        assert_eq!(
            at(cents, 5.0),
            Err(VibratoError::Swing(Cents::new(cents))),
            "{cents} cents"
        );
    }
    assert!(matches!(at(f64::NAN, 5.0), Err(VibratoError::Swing(s)) if s.get().is_nan()));
    // The rate is the first refusal when both are wrong.
    assert!(matches!(at(0.0, 0.0), Err(VibratoError::Rate(_))));
}

#[test]
fn the_default_sweeps_nothing() {
    assert_eq!(Sweep::default(), Sweep::DEFAULT);
    assert_eq!(Sweep::DEFAULT.depth, Seconds::ZERO);
    assert_eq!(Sweep::DEFAULT.feedback, Feedback::NEUTRAL);
}
