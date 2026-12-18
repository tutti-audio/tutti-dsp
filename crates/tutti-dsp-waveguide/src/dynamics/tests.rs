use super::*;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

/// `DynamicsBandwidth` keeps the range-checked shape: `new` refuses a bandwidth that is zero,
/// negative, NaN or infinite, and never clamps.
#[test]
fn a_dynamics_bandwidth_keeps_the_range_checked_shape() {
    check_range_contract(&RangeContract {
        new: DynamicsBandwidth::new,
        get: DynamicsBandwidth::get,
        valid: &[
            Hz::new(f64::MIN_POSITIVE),
            Hz::new(1.0),
            Hz::new(2_000.0),
            Hz::new(f64::MAX),
        ],
        invalid: &[
            Hz::ZERO,
            Hz::new(f64::INFINITY),
            Hz::new(-1.0),
            Hz::new(f64::NAN),
            Hz::new(f64::NEG_INFINITY),
        ],
    });
}

/// The pole is `exp(-pi L / fs)`: 0.5 at the bandwidth `fs ln 2 / pi`, and zero for `None`, no
/// bandwidth limit, which makes the section the identity as a bandwidth of infinity would.
#[test]
fn the_pole_is_the_closed_form_and_no_bandwidth_is_the_identity() {
    let rate = SampleRate::HZ_48000;
    let half = DynamicsBandwidth::new(Hz::new(48_000.0 * core::f64::consts::LN_2 / PI)).unwrap();
    assert!((DynamicsBandwidth::pole(Some(half), rate) - 0.5).abs() < 1e-15);
    assert_eq!(DynamicsBandwidth::pole(None, rate), 0.0);
    // The limit of the pole as the bandwidth grows is the `None` pole, exactly.
    let wide = DynamicsBandwidth::new(Hz::new(f64::MAX)).unwrap();
    assert_eq!(DynamicsBandwidth::pole(Some(wide), rate), 0.0);
    let identity = DynamicsBandwidth::filter::<f64>(None, rate);
    assert_eq!(
        (identity.b0, identity.b1, identity.a1.abs()),
        (1.0, 0.0, 0.0)
    );
}
