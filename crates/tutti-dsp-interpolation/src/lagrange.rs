//! Lagrange interpolation: the weights of the polynomial through `M` consecutive samples.

use tutti_units::Real;

/// Returns the weights `l_k(x)` of the Lagrange polynomial through `M` consecutive samples, which
/// sit at the nodes `0, 1, ..., M - 1`, evaluated at `x` (after Julius O. Smith, *Physical Audio
/// Signal Processing*, "Lagrange Interpolation"):
///
/// ```text
/// l_k(x) = prod_{j != k} (x - j) / (k - j)
/// ```
///
/// The value at `x` of the unique polynomial of degree `M - 1` through the samples `y_k` is
/// `sum_k l_k(x) y_k`. Every polynomial of degree at most `M - 1` is read back exactly (up to
/// rounding), the weights sum to 1, and `l_k(j)` is 1 for `k == j` and 0 otherwise, exactly: an
/// integer `x` gives the stored sample with no neighbour weighed. `M = 2` is linear interpolation.
///
/// `x` is measured from the first sample, so a read between the middle two of an even `M` has
/// `x = M / 2 - 1 + t` for `t` in `0..1`; a caller that wants the polynomial centred on the point
/// it reads (the best-behaved use, with `x` near `(M - 1) / 2`) chooses which samples it passes.
/// `M` is the order plus one.
///
/// ```
/// use tutti_dsp_interpolation::lagrange;
///
/// // Linear interpolation: the weights are `1 - x` and `x`.
/// assert_eq!(lagrange::<f64, 2>(0.25), [0.75, 0.25]);
/// // The parabola through (0, 0), (1, 1), (2, 4) is x^2: at 1.5 it is 2.25.
/// let w = lagrange::<f64, 3>(1.5);
/// assert_eq!(w[1] + 4.0 * w[2], 2.25);
/// ```
#[inline]
#[must_use]
pub fn lagrange<F: Real, const M: usize>(x: F) -> [F; M] {
    core::array::from_fn(|k| {
        let mut weight = F::ONE;
        for j in (0..M).filter(|&j| j != k) {
            let (j_f, k_f) = (F::lit(j as f64), F::lit(k as f64));
            weight *= (x - j_f) / (k_f - j_f);
        }
        weight
    })
}

#[cfg(test)]
mod tests;
