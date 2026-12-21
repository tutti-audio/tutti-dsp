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

/// The weights of the read of order `order` at `x` frames from its first node, summed in magnitude.
fn weight_magnitude(order: u8, x: f64) -> f64 {
    let sum = |w: &[f64]| w.iter().map(|w| w.abs()).sum();
    match order {
        1 => sum(&tutti_dsp_interpolation::lagrange::<f64, 2>(x)),
        2 => sum(&tutti_dsp_interpolation::lagrange::<f64, 3>(x)),
        3 => sum(&tutti_dsp_interpolation::lagrange::<f64, 4>(x)),
        4 => sum(&tutti_dsp_interpolation::lagrange::<f64, 5>(x)),
        5 => sum(&tutti_dsp_interpolation::lagrange::<f64, 6>(x)),
        6 => sum(&tutti_dsp_interpolation::lagrange::<f64, 7>(x)),
        _ => sum(&tutti_dsp_interpolation::lagrange::<f64, 8>(x)),
    }
}

/// The most an order weighs the frames it reads, over every fraction of the interval it centres on, is
/// the figure `weight_sum` gives: the sum is `1 + 2 N`, `N` the weights below zero, a polynomial
/// of the fraction that rises to the middle of the interval and falls from it, where it is exactly the
/// figure (`1`, `5/4`, `5/4`, `89/64`, `89/64`, `381/256`, `381/256`).
#[test]
fn the_weight_sum_is_the_most_the_weights_add_to_in_magnitude_inside_the_centred_interval() {
    let exact = [
        1.0,
        5.0 / 4.0,
        5.0 / 4.0,
        89.0 / 64.0,
        89.0 / 64.0,
        381.0 / 256.0,
        381.0 / 256.0,
    ];
    for (order, want) in (1u8..=7).zip(exact) {
        let order_type = LagrangeOrder::new(order).unwrap();
        assert_eq!(order_type.weight_sum(), want, "order {order}");
        let reach = LagrangeOrder::reach_of(order) as f64;
        let steps = 4096;
        let sums: Vec<f64> = (0..=steps)
            .map(|i| weight_magnitude(order, reach + f64::from(i) / f64::from(steps)))
            .collect();
        let (middle, most) = (
            sums[steps as usize / 2],
            sums.iter().copied().fold(0.0, f64::max),
        );
        assert!((middle - want).abs() < 1e-12, "order {order}: {middle}");
        assert!(most <= want + 1e-12, "order {order}: {most}");
        // Rises to the middle and falls from it.
        let half = steps as usize / 2;
        assert!(
            sums[..=half].windows(2).all(|w| w[1] >= w[0] - 1e-15),
            "order {order}"
        );
        assert!(
            sums[half..].windows(2).all(|w| w[1] <= w[0] + 1e-15),
            "order {order}"
        );
    }
}
