//! The exponential integral `E1(x)` for `x > 0`, by the series and the continued fraction of
//! Abramowitz and Stegun, "Handbook of Mathematical Functions", section 5.1.

/// The Euler-Mascheroni constant (A&S 6.1.3).
const EULER_GAMMA: f64 = core::f64::consts::EULER_GAMMA;
/// Terms of the series for `x <= 2`: the terms fall as `x^k / (k k!)`, below `1e-17` of the sum by
/// `k = 24`.
const SERIES_TERMS: u32 = 30;
/// The largest `x` of the series.
const SERIES_LIMIT: f64 = 2.0;
/// Depth of the continued fraction for `x > 2`: it converges for every `x > 0` and faster for
/// larger `x`; its error falls as `exp(-4 sqrt(n x))`, below `1e-16` at `x = 2` by this depth.
const FRACTION_DEPTH: u32 = 48;

/// `E1(x) = integral from x to infinity of e^-t / t dt`, for `x > 0`; `+infinity` at 0 and for a
/// negative `x`, which has no real value of this function.
///
/// - `0 < x <= 2`: the power series `E1(x) = -gamma - ln x - sum_{k >= 1} (-x)^k / (k k!)`
///   (A&S 5.1.11).
/// - `x > 2`: the continued fraction `E1(x) = e^-x / (x + 1 - 1^2 / (x + 3 - 2^2 / (x + 5 - ...)))`
///   (A&S 5.1.22), evaluated from a fixed depth up; it is the asymptotic expansion's convergent
///   form, and for large `x` it tends to `e^-x / x`.
///
/// No allocation, and a bounded number of steps.
pub(super) fn exponential_integral(x: f64) -> f64 {
    if x.is_nan() || x <= 0.0 {
        return f64::INFINITY;
    }
    if x <= SERIES_LIMIT {
        let (mut term, mut sum) = (1.0, 0.0);
        for k in 1..=SERIES_TERMS {
            term *= -x / f64::from(k);
            sum += term / f64::from(k);
        }
        return -EULER_GAMMA - libm::log(x) - sum;
    }
    let mut tail = 0.0;
    for n in (1..=FRACTION_DEPTH).rev() {
        let n = f64::from(n);
        tail = n * n / (x + 2.0 * n + 1.0 - tail);
    }
    libm::exp(-x) / (x + 1.0 - tail)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `E1(x)` at abscissae of the A&S section 5.1 tables, to ten significant figures. The values
    /// are the handbook's as recalled, and each was reproduced by the series of A&S 5.1.11 summed
    /// in 40-digit decimal arithmetic.
    #[test]
    fn matches_the_tabulated_values() {
        let table = [
            (0.01, 4.037_929_576_5),
            (0.05, 2.467_898_488_5),
            (0.1, 1.822_923_958_4),
            (0.2, 1.222_650_544_2),
            (0.5, 0.559_773_594_78),
            (1.0, 0.219_383_934_40),
            (2.0, 0.048_900_510_708),
            (3.0, 0.013_048_381_094),
            (5.0, 0.001_148_295_591_3),
            (10.0, 4.156_968_929_7e-6),
        ];
        for (x, want) in table {
            let got = exponential_integral(x);
            assert!(
                (got - want).abs() <= 1e-10 * want,
                "E1({x}) = {got}, table {want}"
            );
        }
    }

    /// The two forms agree where they meet: the series just under 2 and the fraction just above.
    #[test]
    fn the_series_and_the_fraction_meet_at_2() {
        let (below, above) = (
            exponential_integral(2.0 - 1e-9),
            exponential_integral(2.0 + 1e-9),
        );
        // dE1/dx = -e^-x / x = -0.0676676 at 2: 2e-9 apart.
        assert!(
            (below - above - 2e-9 * 0.067_667_641_6).abs() < 1e-13,
            "{below} {above}"
        );
    }

    /// For large `x` the asymptotic expansion `e^-x / x (1 - 1/x + 2/x^2 - ...)`: at `x = 30`, to
    /// the term of order 6, within the next term's size.
    #[test]
    fn follows_the_asymptotic_expansion_for_large_x() {
        for x in [30.0f64, 100.0, 500.0] {
            let series = 1.0 - 1.0 / x + 2.0 / x.powi(2) - 6.0 / x.powi(3) + 24.0 / x.powi(4)
                - 120.0 / x.powi(5);
            let want = libm::exp(-x) / x * series;
            let got = exponential_integral(x);
            assert!(
                (got / want - 1.0).abs() < 720.0 / x.powi(6),
                "x = {x}: {got} {want}"
            );
        }
    }

    /// `E1` falls with `x`, is positive, and tends to 0 where `e^-x` underflows.
    #[test]
    fn is_positive_and_decreasing_to_zero() {
        let mut previous = f64::INFINITY;
        let mut x = 1e-6;
        while x < 700.0 {
            let e = exponential_integral(x);
            assert!(e > 0.0 && e < previous, "x = {x}");
            previous = e;
            x *= 1.37;
        }
        assert_eq!(exponential_integral(1e4), 0.0);
    }

    /// A&S 5.1.20: `1/2 e^-x ln(1 + 2/x) < E1(x) < e^-x ln(1 + 1/x)`, a check apart from the table.
    #[test]
    fn lies_between_the_bounds_of_5_1_20() {
        for x in [0.01, 0.3, 0.9, 1.1, 2.5, 7.0, 40.0] {
            let e = exponential_integral(x);
            assert!(
                e > 0.5 * libm::exp(-x) * libm::log(1.0 + 2.0 / x),
                "x = {x}"
            );
            assert!(e < libm::exp(-x) * libm::log(1.0 + 1.0 / x), "x = {x}");
        }
    }

    #[test]
    fn has_no_real_value_at_or_below_zero() {
        for x in [0.0, -1.0, f64::NAN] {
            assert_eq!(exponential_integral(x), f64::INFINITY);
        }
    }
}
