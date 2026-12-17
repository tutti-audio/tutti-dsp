use super::*;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

/// `LagrangeOrder` keeps the range-checked shape of `tutti_units::Unit`: `1..=7` build,
/// everything outside is refused and nothing clamps.
#[test]
fn an_order_keeps_the_range_checked_shape() {
    check_range_contract(&RangeContract {
        new: LagrangeOrder::new,
        get: LagrangeOrder::get,
        valid: &[1, 2, 4, 6, 7],
        invalid: &[0, 8, 9, 255],
    });
}

/// The nodes of order `N` start `(N - 1) / 2` before the whole frame and end `N - reach` after
/// it, which is `spread + 1` past the next frame's slot: the counts a delay's tail and the
/// buffer's spare room rely on, and the highest order fits the spare room.
#[test]
fn the_reach_and_the_spread_count_the_nodes_either_side() {
    for n in 1..=7u8 {
        let order = LagrangeOrder::new(n).unwrap();
        let last_after_whole = usize::from(n) - order.reach();
        assert_eq!(order.spread() + 1, last_after_whole);
        assert!(usize::from(n) < LagrangeOrder::MAX_FRAMES);
    }
    assert_eq!(LagrangeOrder::new(3).unwrap().spread(), 1);
}
