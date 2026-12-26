//! The helpers the tests of this crate share that are about statistics.

/// How many standard deviations a statistic of `n` values may stray before a test calls it a
/// difference: `1.5 sqrt(2 ln n)`, the width at which a Gaussian tail over `n` draws is under one
/// in a million, widened by half.
pub(crate) fn sigmas(n: usize) -> f64 {
    1.5 * f64::sqrt(2.0 * f64::ln(n as f64))
}

/// Asserts that the first two moments of `x` are `mean` and `var`, to the tolerance of a sample of
/// `x.len()` values: the sample mean has standard deviation `sqrt(var / n)` and the sample variance
/// `var sqrt((kurtosis - 1) / n)`, each allowed [`sigmas`] of it.
///
/// # Panics
///
/// When a moment is outside its tolerance.
#[track_caller]
pub(crate) fn assert_moments(x: &[f64], mean: f64, var: f64, kurtosis: f64) {
    let n = x.len() as f64;
    let k = sigmas(x.len());
    let (m, v) = tutti_dsp_fixtures::moments(x);
    let mean_bound = k * f64::sqrt(var / n);
    let var_bound = k * var * f64::sqrt((kurtosis - 1.0) / n);
    assert!(
        (m - mean).abs() <= mean_bound,
        "mean {m} vs {mean} +- {mean_bound}"
    );
    assert!(
        (v - var).abs() <= var_bound,
        "variance {v} vs {var} +- {var_bound}"
    );
}

/// The length of one segment of the Welch estimates of the spectral tests, a power of two.
pub(crate) const SEGMENT: usize = 1024;

/// `|NTF|^2` of the monic filter `1 + sum taps[k - 1] z^-k` at `hz`, at `rate` frames a second,
/// read from the response's DTFT.
pub(crate) fn ntf_power(taps: &[f64], hz: f64, rate: f64) -> f64 {
    let mut h = vec![1.0];
    h.extend_from_slice(taps);
    let m = tutti_dsp_fixtures::dtft_magnitude(&h, core::f64::consts::TAU * hz / rate);
    m * m
}
