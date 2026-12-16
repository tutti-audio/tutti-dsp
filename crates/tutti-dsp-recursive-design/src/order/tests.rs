use super::*;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

/// `Order` keeps the range-checked shape of `tutti_units::Unit`: `1..=16` build, everything
/// outside is refused and nothing clamps.
#[test]
fn an_order_keeps_the_range_checked_shape() {
    check_range_contract(&RangeContract {
        new: Order::new,
        get: Order::get,
        valid: &[1, 2, 7, 15, 16],
        invalid: &[0, 17, 18, 255],
    });
}

/// An order makes `ceil(N / 2)` sections: a pair of poles each, and a first-order one for an odd
/// order.
#[test]
fn an_order_makes_a_section_for_each_pair_of_poles() {
    for n in 1..=16u8 {
        let order = Order::new(n).unwrap();
        assert_eq!(order.sections(), usize::from(n).div_ceil(2));
        assert!(order.sections() * 2 >= usize::from(n));
        assert!((order.sections() - 1) * 2 < usize::from(n));
    }
}
