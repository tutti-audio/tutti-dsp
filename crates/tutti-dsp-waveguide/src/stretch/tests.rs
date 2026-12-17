use super::*;
use core::f64::consts::PI;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};
use tutti_units::{Hz, SampleRate};

/// `DecayStretch` keeps the range-checked shape: `new` refuses a weight outside `[0, 1]` and one
/// that is not finite, and never clamps.
#[test]
fn a_decay_stretch_keeps_the_range_checked_shape() {
    check_range_contract(&RangeContract {
        new: DecayStretch::new,
        get: DecayStretch::get,
        valid: &[0.0, 0.1, 0.5, 1.0],
        invalid: &[-0.001, 1.001, f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
    });
}

/// The filter's gain is `sqrt(1 - 2 S (1 - S) (1 - cos w))`, the magnitude of `(1 - S) + S e^-jw`
/// worked out by hand, and its phase delay is `atan2(S sin w, 1 - S + S cos w) / w`: both equal the
/// section's own response, and the average's is exactly half a frame.
#[test]
fn the_filter_has_the_closed_form_gain_and_phase_delay() {
    let rate = SampleRate::HZ_48000;
    for s in [0.0, 0.05, 0.25, 0.5, 0.8, 1.0] {
        let stretch = DecayStretch::new(s).unwrap();
        let filter = stretch.filter::<f64>();
        for f in [30.0, 400.0, 3_000.0, 11_000.0, 20_000.0] {
            let w = 2.0 * PI * f / 48_000.0;
            let h = filter.response(Hz::new(f), rate);
            let gain = (1.0 - 2.0 * s * (1.0 - s) * (1.0 - w.cos())).sqrt();
            assert!((h.norm() - gain).abs() < 1e-12, "S {s} at {f} Hz");
            let delay = -h.im.atan2(h.re) / w;
            assert!(
                (delay - stretch.phase_delay(w)).abs() < 1e-12,
                "S {s} at {f} Hz: {delay} against {}",
                stretch.phase_delay(w)
            );
        }
    }
    assert_eq!(DecayStretch::AVERAGE.phase_delay(1.234), 0.5);
}
