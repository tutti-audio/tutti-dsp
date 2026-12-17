use super::*;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

/// `Inharmonicity` keeps the range-checked shape: `new` refuses a value outside `[0, 0.05]` and
/// one that is not finite, and never clamps.
#[test]
fn an_inharmonicity_keeps_the_range_checked_shape() {
    check_range_contract(&RangeContract {
        new: Inharmonicity::new,
        get: Inharmonicity::get,
        valid: &[0.0, 1e-4, 4e-3, 0.05],
        invalid: &[
            -1e-9,
            0.050_000_1,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ],
    });
}
