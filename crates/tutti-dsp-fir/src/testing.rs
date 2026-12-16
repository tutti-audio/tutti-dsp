//! The helper the tests of this crate share that names no type of another crate.

use alloc::vec::Vec;

/// The convolution of `x` with `h` by its definition, `y[n] = sum_k h[k] x[n - k]`, as many frames as `x`.
pub(crate) fn direct(x: &[f64], h: &[f64]) -> Vec<f64> {
    (0..x.len())
        .map(|n| {
            h.iter()
                .enumerate()
                .filter(|&(k, _)| k <= n)
                .map(|(k, &h)| h * x[n - k])
                .sum()
        })
        .collect()
}
