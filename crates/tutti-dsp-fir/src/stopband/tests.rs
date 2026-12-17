use tutti_test_support::range_contract::{RangeContract, check_range_contract};

use super::*;

/// A stopband is above 0 dB and at most 300 dB, finite, and `new` refuses the rest.
#[test]
fn a_stopband_is_above_zero_and_at_most_300_db() {
    check_range_contract(&RangeContract {
        new: Stopband::new,
        get: Stopband::get,
        valid: &[Db::new(1e-9), Db::new(60.0), Db::new(100.0), Db::new(300.0)],
        invalid: &[
            Db::new(0.0),
            Db::new(-60.0),
            Db::new(300.1),
            Db::new(301.0),
            Db::new(f64::NAN),
            Db::new(f64::INFINITY),
            Db::new(f64::NEG_INFINITY),
        ],
    });
    assert_eq!(Stopband::MAX.get(), Db::new(300.0));
}
