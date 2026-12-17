use tutti_test_support::range_contract::{RangeContract, check_range_contract};

use super::*;

/// A pole is in `0..1`: 0 is in, 1 is out, and `new` refuses what is not a number.
#[test]
fn a_pole_is_from_zero_up_to_but_not_including_one() {
    check_range_contract(&RangeContract {
        new: Pole::new,
        get: Pole::get,
        valid: &[0.0, 1e-9, 0.5, 1.0 - 1.0 / 16_777_216.0, 0.999_999_999_999],
        invalid: &[
            1.0,
            1.000_000_1,
            -1e-9,
            -0.5,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ],
    });
    assert_eq!(Pole::ZERO.get(), 0.0);
}
