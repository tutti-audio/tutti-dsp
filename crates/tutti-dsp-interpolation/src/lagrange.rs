use tutti_units::Real;

/// Returns the weights that read between `M` samples along the polynomial through them.
///
/// Multiply each sample by its weight and add: that is the value at `x`, where the samples sit at
/// 0, 1, ..., `M - 1`. With `M = 2` this is linear interpolation. More samples follow a curve more
/// closely, and `M` is the polynomial's degree plus one.
///
/// The weights add to 1. At a whole `x` they pick that sample alone, exactly.
///
/// # Examples
///
/// Between two samples the weights are `1 - x` and `x`:
///
/// ```
/// use tutti_dsp_interpolation::lagrange;
///
/// assert_eq!(lagrange::<f64, 2>(0.25), [0.75, 0.25]);
/// ```
///
/// Three samples of `x * x` (0, 1 and 4) give it back at 1.5:
///
/// ```
/// use tutti_dsp_interpolation::lagrange;
///
/// let w = lagrange::<f64, 3>(1.5);
/// assert_eq!(w[1] + 4.0 * w[2], 2.25);
/// ```
///
/// # Which samples to pass
///
/// `x` is measured from the first sample. The result is best with `x` near the middle, so choose
/// the samples around the point you read. Between the middle two of an even `M`, `x` is
/// `M / 2 - 1 + t` with `t` from 0 to 1.
///
/// # Algorithm
///
/// Weight `k` is the product over `j != k` of `(x - j) / (k - j)` (Julius O. Smith, *Physical Audio
/// Signal Processing*, "Lagrange Interpolation"). Every polynomial of degree below `M` is read back
/// exactly, up to rounding.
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
