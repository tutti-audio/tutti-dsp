use alloc::vec;
use alloc::vec::Vec;

/// A set of weights over a block of samples, described as a curve from 0 to 1.
///
/// A window gives a weight for each position `t` in `[0, 1)`, where 0 is the start of the block and
/// 0.5 its middle. Multiply each sample by its weight before you take a spectrum. The crate page
/// says [which window to use](crate#which-window).
///
/// To write your own, implement [`value_at`](Self::value_at). The other methods sample it.
///
/// # Examples
///
/// A triangle of your own, with its mean supplied by the trait:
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
/// # Real-time use
///
/// [`value_at`](Self::value_at) of this crate's windows does not allocate, and its work does not
/// depend on `t`. [`coefficients`](Self::coefficients) allocates.
///
/// So do the default [`coherent_gain`](Self::coherent_gain) and
/// [`cola_overlap`](Self::cola_overlap), which sample the window into a vector.
///
/// The trait is object safe, so windows of different types can be boxed together. A type that must
/// be `Copy` can hold a [`CosineWindow`](crate::CosineWindow) by value instead.
pub trait Window {
    /// Returns the weight at position `t`, from 0 (the start of the block) to just below 1.
    ///
    /// A NaN `t` gives a NaN weight.
    ///
    /// A *periodic* window, such as [`CosineWindow`](crate::CosineWindow), has copies that fit end
    /// to end with no point repeated. A *symmetric* one, such as
    /// [`KaiserWindow`](crate::KaiserWindow), has the same weight at both ends. Both give tables
    /// where weight `i` matches weight `size - i`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_window::{CosineWindow, Window};
    ///
    /// // Silent at the start, full in the middle.
    /// assert_eq!(CosineWindow::HANN.value_at(0.0), 0.0);
    /// assert_eq!(CosineWindow::HANN.value_at(0.5), 1.0);
    /// ```
    fn value_at(&self, t: f64) -> f64;

    /// Returns `size` weights, ready to multiply a block of `size` samples with.
    ///
    /// Weight `i` is [`value_at`](Self::value_at) of `i / size`. A `size` of 0 gives an empty
    /// table.
    ///
    /// The weights are `f64`. To narrow one to the float of your audio, use
    /// [`Real::from_design`](tutti_units::Real::from_design).
    ///
    /// This allocates the table.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_window::{CosineWindow, Window};
    ///
    /// let hann = CosineWindow::HANN.coefficients(8);
    /// assert_eq!(hann.len(), 8);
    /// assert!(hann[0].abs() < 1e-15);
    /// assert!((hann[4] - 1.0).abs() < 1e-15);
    /// ```
    fn coefficients(&self, size: usize) -> Vec<f64> {
        (0..size)
            .map(|i| self.value_at(i as f64 / size as f64))
            .collect()
    }

    /// Returns the mean of the window: how much it scales the measured level of a signal.
    ///
    /// Divide a windowed measurement by this to get the true level back.
    ///
    /// The default averages 4096 samples, and so allocates. A window with an exact formula
    /// overrides it.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_window::{CosineWindow, Window};
    ///
    /// // A Hann window halves the level; no window leaves it alone.
    /// assert_eq!(CosineWindow::HANN.coherent_gain(), 0.5);
    /// assert_eq!(CosineWindow::RECTANGULAR.coherent_gain(), 1.0);
    /// ```
    fn coherent_gain(&self) -> f64 {
        const SAMPLES: usize = 4096;
        self.coefficients(SAMPLES).iter().sum::<f64>() / SAMPLES as f64
    }

    /// Returns how many blocks must overlap for the window, applied twice, to add up to a constant.
    ///
    /// Effects that process a spectrum window each block before and after, then add the overlapping
    /// blocks. This returns the overlap, block length divided by hop, at which that leaves the
    /// level steady.
    ///
    /// The condition is that the *squared* window sums to a constant (constant overlap-add, or
    /// COLA). It is often stated for the window itself, which is a different requirement.
    ///
    /// The overlap is a power of two. The default tries 1, 2, 4, 8 and 16 on a block of 64 and
    /// accepts a ripple under `1e-9`.
    ///
    /// It returns 16 when none passes, so a 16 from the default does not prove that 16 is flat. The
    /// default allocates.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_window::{CosineWindow, Window};
    ///
    /// // A Hann window needs a hop of a quarter of the block.
    /// assert_eq!(CosineWindow::HANN.cola_overlap(), 4);
    /// ```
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
