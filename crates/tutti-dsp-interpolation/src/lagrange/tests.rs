use super::*;

/// The value of `sum_k w_k p(k)` for the polynomial `p` with coefficients `c` (lowest degree first).
fn read<const M: usize>(c: &[f64], x: f64) -> f64 {
    let p = |t: f64| c.iter().rev().fold(0.0, |acc, &ck| acc * t + ck);
    let w = lagrange::<f64, M>(x);
    (0..M).map(|k| w[k] * p(k as f64)).sum()
}

/// A polynomial of degree at most `M - 1` sampled at the `M` nodes is read back at any offset
/// (Smith: the samples determine a unique polynomial of that order): the value of
/// `p(x) = 1 - 2x + 3x^2 - x^3 + 0.5x^4 - 0.25x^5 + 0.125x^6` at each `x` is the read, for every
/// `M` from 2 (degree 1) to 8 (degree 7), the polynomial truncated to degree `M - 1`.
#[test]
fn every_polynomial_up_to_the_order_is_reproduced_at_any_offset() {
    let full = [1.0, -2.0, 3.0, -1.0, 0.5, -0.25, 0.125, 0.0625];
    macro_rules! check {
        ($($m:literal),*) => {$(
            let c = &full[..$m];
            for step in -8..=($m * 8 + 8) {
                let x = f64::from(step) / 8.0 + 0.0123;
                let want = c.iter().rev().fold(0.0, |acc, &ck| acc * x + ck);
                let got = read::<$m>(c, x);
                assert!((got - want).abs() <= 1e-9 * want.abs().max(1.0), "M = {}, x = {x}: {got} vs {want}", $m);
            }
        )*};
    }
    check!(2, 3, 4, 5, 6, 7, 8);
}

/// A polynomial one degree above the order is not reproduced: the read of `x^M` through `M` nodes
/// at the midpoint of the first interval is off by the interpolation error
/// `prod_k (x - k)` (the Lagrange remainder of `x^M`, whose `M`th derivative over `M!` is 1).
#[test]
fn a_polynomial_one_degree_too_high_misses_by_the_remainder() {
    // M = 3 nodes, p = x^3, x = 0.5: error = p(x) - read = (0.5)(0.5 - 1)(0.5 - 2) = 0.375.
    let w = lagrange::<f64, 3>(0.5);
    let got: f64 = (0..3).map(|k| w[k] * (k as f64).powi(3)).sum();
    assert!((0.125 - got - 0.375).abs() < 1e-15);
}

/// The weights sum to 1 (the constant polynomial) and the first moment is `x` (the line).
#[test]
fn the_weights_sum_to_one_and_their_first_moment_is_the_offset() {
    for step in 0..40 {
        let x = f64::from(step) * 0.173 - 1.0;
        let w = lagrange::<f64, 6>(x);
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        let m1: f64 = w.iter().enumerate().map(|(k, w)| k as f64 * w).sum();
        assert!((m1 - x).abs() < 1e-11);
    }
}

/// At an integer offset the weight of that node is exactly 1 and every other is exactly 0, in
/// `f32` too (`l_k(j) = delta_kj`).
#[test]
fn an_integer_offset_is_a_unit_vector_to_the_bit() {
    for j in 0..5usize {
        let w = lagrange::<f32, 5>(j as f32);
        let w64 = lagrange::<f64, 5>(j as f64);
        for k in 0..5 {
            assert_eq!(w[k], f32::from(k == j));
            assert_eq!(w64[k], f64::from(u8::from(k == j)));
        }
    }
}

/// Order 1 is linear interpolation, `(1 - x, x)`; order 3 at `x = 1.5` has the weights
/// `(-1, 9, 9, -1) / 16`, the textbook four-point midpoint weights.
#[test]
fn the_low_orders_have_their_closed_forms() {
    assert_eq!(lagrange::<f64, 2>(0.375), [0.625, 0.375]);
    let w = lagrange::<f64, 4>(1.5);
    for (got, want) in w.iter().zip([-1.0, 9.0, 9.0, -1.0]) {
        assert!((got - want / 16.0).abs() < 1e-15);
    }
}
