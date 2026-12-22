use alloc::vec;
use alloc::vec::Vec;

/// A window function, a function of position over one period: a weight for each position `t` in
/// `[0, 1)`.
///
/// Only [`value_at`](Self::value_at) is required. Sampling it gives the coefficients of a table, and two
/// facts a transform needs are derived from it: the [`coherent_gain`](Self::coherent_gain) (the
/// mean of the window) and the [`cola_overlap`](Self::cola_overlap) (the overlap at which the
/// squared windows add to a constant). A window with a closed form for either overrides it, as
/// [`CosineWindow`](crate::CosineWindow) does for both.
///
/// The trait is object safe, so a caller holding windows of several types can box them. A type
/// that must be `Copy + PartialEq` holds a [`CosineWindow`](crate::CosineWindow) by value instead.
///
/// # Examples
///
/// A triangle gives its mean from the default method, `1/2`:
///
/// ```
/// use tutti_dsp_window::Window;
///
/// struct Triangle;
///
/// impl Window for Triangle {
///     fn value_at(&self, t: f64) -> f64 {
///         1.0 - (2.0 * t - 1.0).abs()
///     }
/// }
///
/// assert_eq!(Triangle.value_at(0.5), 1.0);
/// assert!((Triangle.coherent_gain() - 0.5).abs() < 1e-6);
/// ```
///
/// # Real-time
///
/// [`value_at`](Self::value_at) of the windows in this crate does not allocate and runs a loop fixed by the
/// window. [`coefficients`](Self::coefficients) allocates, and so do the default
/// [`coherent_gain`](Self::coherent_gain) and [`cola_overlap`](Self::cola_overlap), which sample
/// the window into a vector: build a table on the control side.
pub trait Window {
    /// Returns the weight of the window at `t`, where `t` runs over `[0, 1)` across the window.
    ///
    /// A window that is periodic, like [`CosineWindow`](crate::CosineWindow), has different weights
    /// at `0.0` and just below `1.0`, so copies placed end to end repeat without duplicating a
    /// point. A symmetric window, like [`KaiserWindow`](crate::KaiserWindow), has the same weight at
    /// both ends; sampled at `i / size` by [`coefficients`](Self::coefficients) it gives a table
    /// whose weight at `i` equals the weight at `size - i`, so the table repeats without
    /// duplicating a point.
    ///
    /// A `t` that is NaN gives a NaN weight.
    fn value_at(&self, t: f64) -> f64;

    /// Returns `size` weights, the window sampled at `i / size` for `i` in `0..size`.
    ///
    /// `size == 0` gives an empty table. The window is designed in `f64`; a caller crosses each
    /// coefficient once into its own float with [`Real::from_design`](tutti_units::Real::from_design).
    ///
    /// # Real-time
    ///
    /// Allocates a vector of `size` values.
    fn coefficients(&self, size: usize) -> Vec<f64> {
        (0..size)
            .map(|i| self.value_at(i as f64 / size as f64))
            .collect()
    }

    /// Returns the mean of the window over one period, `∫₀¹ w(t) dt`.
    ///
    /// This is the factor by which the window scales a constant (DC) signal. The default sums
    /// 4096 samples; a window with a closed form overrides it.
    ///
    /// # Real-time
    ///
    /// The default allocates, through [`coefficients`](Self::coefficients).
    fn coherent_gain(&self) -> f64 {
        const SAMPLES: usize = 4096;
        self.coefficients(SAMPLES).iter().sum::<f64>() / SAMPLES as f64
    }

    /// Returns the smallest overlap `window length / hop` at which the squared window, added at
    /// that overlap, is constant.
    ///
    /// This is the constant-overlap-add (COLA) condition applied to `w²`, the condition that a
    /// window used for both analysis and synthesis must meet. The condition is usually stated for
    /// the window itself, `Σ w(n − mR)` constant, which is a different requirement.
    ///
    /// The overlap is a power of two from 1 to 16. The default tests each in turn at a window
    /// length of 64, accepts a ripple under `1e-9`, and returns 16 when none passes: a result of
    /// 16 from the default is not a proof that 16 is flat.
    ///
    /// # Real-time
    ///
    /// The default allocates, through [`coefficients`](Self::coefficients).
    fn cola_overlap(&self) -> usize {
        const N: usize = 64;
        [1usize, 2, 4, 8, 16]
            .into_iter()
            .find(|&r| cola_ripple(self, N, r) < 1e-9)
            .unwrap_or(16)
    }
}

/// The ripple of `Σ w²` across the steady-state interior, `(max - min) / max`, at `overlap` frames
/// per window: zero, to float precision, exactly when the window adds to a constant at that rate.
pub(crate) fn cola_ripple<W: Window + ?Sized>(window: &W, size: usize, overlap: usize) -> f64 {
    let hop = (size / overlap).max(1);
    let w = window.coefficients(size);
    let frames = 4 * overlap;
    let mut overlap_sum = vec![0.0f64; frames * hop + size];
    for f in 0..frames {
        for (i, &v) in w.iter().enumerate() {
            overlap_sum[f * hop + i] += v * v;
        }
    }

    let interior = &overlap_sum[size..frames * hop];
    if interior.is_empty() {
        return 0.0;
    }
    let (lo, hi) = interior
        .iter()
        .fold((f64::MAX, f64::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    (hi - lo) / hi.max(f64::MIN_POSITIVE)
}

#[cfg(test)]
mod tests;
