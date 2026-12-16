use tutti_units::Seconds;

use super::*;

/// `MaxDecay` has the shape of a range-checked type: it refuses what is outside (NaN, an infinity,
/// under 50 ms, over 60 s) and never clamps, and `Seconds` round-trips.
#[test]
fn a_max_decay_keeps_the_range_checked_shape() {
    tutti_test_support::range_contract::check_range_contract(
        &tutti_test_support::range_contract::RangeContract {
            new: MaxDecay::new,
            get: MaxDecay::get,
            valid: &[MaxDecay::MIN, Seconds::new(2.0), MaxDecay::CAP],
            invalid: &[
                Seconds::ZERO,
                Seconds::new(0.049),
                Seconds::new(60.001),
                Seconds::new(f64::INFINITY),
                Seconds::new(f64::NAN),
                Seconds::new(-8.0),
            ],
        },
    );
}
