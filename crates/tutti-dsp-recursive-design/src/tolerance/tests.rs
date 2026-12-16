use super::*;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

/// `PassbandRipple` keeps the range-checked shape: above 0 dB up to 20 dB builds, anything else,
/// NaN and the infinities included, is refused.
#[test]
fn a_passband_ripple_keeps_the_range_checked_shape() {
    check_range_contract(&RangeContract {
        new: PassbandRipple::new,
        get: PassbandRipple::get,
        valid: &[Db::new(1e-9), Db::new(0.1), Db::new(3.0), Db::new(20.0)],
        invalid: &[
            Db::new(0.0),
            Db::new(-0.1),
            Db::new(20.000_001),
            Db::new(f64::NAN),
            Db::new(f64::INFINITY),
            Db::new(f64::NEG_INFINITY),
        ],
    });
}

/// `StopbandAttenuation` keeps the range-checked shape: above 0 dB up to 150 dB.
#[test]
fn a_stopband_attenuation_keeps_the_range_checked_shape() {
    check_range_contract(&RangeContract {
        new: StopbandAttenuation::new,
        get: StopbandAttenuation::get,
        valid: &[Db::new(1e-9), Db::new(40.0), Db::new(150.0)],
        invalid: &[
            Db::new(0.0),
            Db::new(-60.0),
            Db::new(150.000_1),
            Db::new(f64::NAN),
            Db::new(f64::INFINITY),
            Db::new(f64::NEG_INFINITY),
        ],
    });
}

/// The ripple factor is `sqrt(10^(db / 10) - 1)`: 1 at the 3.0103 dB of half power, and the
/// closed value `sqrt(10^0.1 - 1)` at 1 dB.
#[test]
fn the_ripple_factor_is_the_power_ratio_minus_one() {
    assert!((epsilon(Db::new(10.0 * libm::log10(2.0))) - 1.0).abs() < 1e-12);
    assert!((epsilon(Db::new(1.0)) - libm::sqrt(libm::pow(10.0, 0.1) - 1.0)).abs() < 1e-12);
}
