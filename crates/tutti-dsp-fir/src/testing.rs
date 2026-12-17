//! The helper the tests of this crate share that names no type of another crate.

#[cfg(feature = "fft")]
use alloc::vec::Vec;

use tutti_units::Db;

use crate::Stopband;

#[cfg(feature = "fft")]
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

/// The stopband of `db` decibels, which the test knows is inside the range.
pub(crate) fn stopband(db: f64) -> Stopband {
    Stopband::new(Db::new(db)).unwrap()
}
