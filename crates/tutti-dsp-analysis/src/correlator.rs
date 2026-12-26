use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use tutti_spectrum::{Bin, Complex, FftFloat, SpectrumMut};

/// The reason a [`Correlator`] failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum CorrelatorError {
    /// The transform has fewer than two points.
    #[error("a correlation needs at least two points, not {0}")]
    TooShort(usize),
    /// An input is longer than the transform.
    #[error("an input of {len} points does not fit a transform of {size}")]
    InputTooLong {
        /// The input's length.
        len: usize,
        /// The transform size.
        size: usize,
    },
    /// The output is not as long as the transform.
    #[error("an output of {len} points is not the transform size {size}")]
    OutputLength {
        /// The output's length.
        len: usize,
        /// The transform size.
        size: usize,
    },
}

/// Compares two signals at every time shift at once: their *cross-correlation*.
///
/// Where the result is largest, the two line up best. It uses an FFT, so it takes `O(n log n)` time
/// where the direct sum takes `O(n * lags)`. The size is fixed when it is built, and correlating
/// does not allocate.
///
/// # Examples
///
/// `a` is `b` delayed by one sample, so the peak is at lag 1:
///
/// ```
/// use tutti_dsp_analysis::Correlator;
///
/// let mut correlator = Correlator::<f64>::new(8).unwrap();
/// let mut out = [0.0; 8];
/// correlator.correlate(&[0.0, 1.0, 2.0, 1.0], &[1.0, 2.0, 1.0], &mut out).unwrap();
/// let peak = (0..8).max_by(|&i, &j| out[i].total_cmp(&out[j])).unwrap();
/// assert_eq!(peak, 1);
/// ```
#[derive(Clone)]
pub struct Correlator<F: FftFloat> {
    size: usize,
    forward: Arc<dyn RealToComplex<F>>,
    inverse: Arc<dyn ComplexToReal<F>>,
    signal_a: Vec<F>,
    signal_b: Vec<F>,
    spectrum_a: Vec<Complex<F>>,
    spectrum_b: Vec<Complex<F>>,
    scratch: Vec<Complex<F>>,
}

impl<F: FftFloat> fmt::Debug for Correlator<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Correlator")
            .field("size", &self.size)
            .finish_non_exhaustive()
    }
}

impl<F: FftFloat> Correlator<F> {
    /// Creates a correlator with a transform of `size` points.
    ///
    /// This allocates. See [`Correlator`](Self#examples) for an example.
    ///
    /// # Errors
    ///
    /// Returns [`CorrelatorError::TooShort`] if `size` is 0 or 1.
    pub fn new(size: usize) -> Result<Self, CorrelatorError> {
        if size < 2 {
            return Err(CorrelatorError::TooShort(size));
        }
        let mut planner = RealFftPlanner::<F>::new();
        let forward = planner.plan_fft_forward(size);
        let inverse = planner.plan_fft_inverse(size);
        let zero = Complex::new(F::ZERO, F::ZERO);
        let scratch = forward.get_scratch_len().max(inverse.get_scratch_len());
        Ok(Self {
            size,
            forward,
            inverse,
            signal_a: vec![F::ZERO; size],
            signal_b: vec![F::ZERO; size],
            spectrum_a: vec![zero; size / 2 + 1],
            spectrum_b: vec![zero; size / 2 + 1],
            scratch: vec![zero; scratch],
        })
    }

    /// Returns the transform size, which is the length of an output.
    #[must_use]
    pub fn size(&self) -> usize {
        self.size
    }

    /// Writes the circular cross-correlation of `a` with `b`:
    /// `out[k mod size] = sum_n a[n + k] * b[n]`.
    ///
    /// A positive lag `k` means `a` is a delayed copy of `b`. Negative lags wrap to the end of
    /// `out`; [`LagView`](crate::LagView) reads them.
    ///
    /// With `size >= a.len() + b.len() - 1` no two lags share a place. A smaller size folds the
    /// lags past `size - b.len()` onto the negative ones, which is fine if you read only short
    /// lags.
    ///
    /// The result is not normalised: at lag 0 a signal with itself gives its energy. See
    /// [`Correlator`](Self#examples) for an example.
    ///
    /// # Errors
    ///
    /// [`CorrelatorError::InputTooLong`] if an input is longer than [`size`](Self::size), and
    /// [`CorrelatorError::OutputLength`] if `out` is not that long.
    pub fn correlate(&mut self, a: &[F], b: &[F], out: &mut [F]) -> Result<(), CorrelatorError> {
        self.correlate_weighted(a, b, out, |_| {})
    }

    /// As [`correlate`](Self::correlate), but lets `weight` change the cross-spectrum before the
    /// last step.
    ///
    /// The *cross-spectrum* is `A * conj(B)`, of `size / 2 + 1` bins. Weighting it gives a
    /// *generalized* cross-correlation, such as the phase transform of [`align`](crate::align()).
    ///
    /// # Errors
    ///
    /// As [`correlate`](Self::correlate).
    ///
    /// # Examples
    ///
    /// A weight of zero everywhere leaves nothing:
    ///
    /// ```
    /// use tutti_dsp_analysis::Correlator;
    /// use tutti_spectrum::Complex;
    ///
    /// let mut correlator = Correlator::<f64>::new(8)?;
    /// let mut out = [1.0; 8];
    /// correlator.correlate_weighted(&[1.0, 2.0], &[1.0, 2.0], &mut out, |mut bins| {
    ///     bins.fill(Complex::new(0.0, 0.0));
    /// })?;
    /// assert_eq!(out, [0.0; 8]);
    /// # Ok::<(), tutti_dsp_analysis::CorrelatorError>(())
    /// ```
    pub fn correlate_weighted(
        &mut self,
        a: &[F],
        b: &[F],
        out: &mut [F],
        weight: impl FnOnce(SpectrumMut<'_, Complex<F>, Bin>),
    ) -> Result<(), CorrelatorError> {
        let size = self.size;
        for len in [a.len(), b.len()] {
            if len > size {
                return Err(CorrelatorError::InputTooLong { len, size });
            }
        }
        if out.len() != size {
            return Err(CorrelatorError::OutputLength {
                len: out.len(),
                size,
            });
        }
        Self::spectrum(
            &*self.forward,
            &mut self.signal_a,
            &mut self.spectrum_a,
            a,
            &mut self.scratch,
        );
        Self::spectrum(
            &*self.forward,
            &mut self.signal_b,
            &mut self.spectrum_b,
            b,
            &mut self.scratch,
        );
        for (x, y) in self.spectrum_a.iter_mut().zip(&self.spectrum_b) {
            *x = *x * y.conj();
        }
        weight(SpectrumMut::new(&mut self.spectrum_a));
        // The inverse of a real signal's spectrum has no imaginary part at DC, or at Nyquist of an
        // even size; a weighting may have left one.
        let zero = F::ZERO;
        self.spectrum_a[0].im = zero;
        if size.is_multiple_of(2) {
            self.spectrum_a[size / 2].im = zero;
        }
        // Sizes and scratch are fixed by `new`, so the transform cannot refuse them.
        let done = self
            .inverse
            .process_with_scratch(&mut self.spectrum_a, out, &mut self.scratch);
        debug_assert!(done.is_ok(), "the sizes are the plan's");
        let scale = F::from_design(1.0 / size as f64);
        for v in out.iter_mut() {
            *v *= scale;
        }
        Ok(())
    }

    /// The spectrum of `signal` zero-padded to the size, in `spectrum`.
    fn spectrum(
        plan: &dyn RealToComplex<F>,
        padded: &mut [F],
        spectrum: &mut [Complex<F>],
        signal: &[F],
        scratch: &mut [Complex<F>],
    ) {
        let (head, tail) = padded.split_at_mut(signal.len());
        head.copy_from_slice(signal);
        tail.fill(F::ZERO);
        // Sizes and scratch are fixed by `new`, so the transform cannot refuse them.
        let done = plan.process_with_scratch(padded, spectrum, scratch);
        debug_assert!(done.is_ok(), "the sizes are the plan's");
    }
}

#[cfg(test)]
mod tests;
