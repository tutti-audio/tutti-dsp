use tutti_test_support::range_contract::{RangeContract, check_range_contract};

use super::*;

/// The range is `2^-16..=2^16`, closed at both ends, and NaN and the infinities are no rate.
#[test]
fn a_rate_is_within_sixteen_octaves() {
    let (low, high) = (2f64.powi(-16), 2f64.powi(16));
    check_range_contract(&RangeContract {
        new: ReadRate::new,
        get: ReadRate::get,
        valid: &[low, 0.5, 1.0, 1534.0, high],
        invalid: &[
            0.0,
            -1.0,
            low.next_down(),
            high.next_up(),
            f64::INFINITY,
            f64::NEG_INFINITY,
        ],
    });
    assert_eq!(ReadRate::new(f64::NAN), None);
    assert!(ReadRate::try_from(f64::NAN).is_err());
}
