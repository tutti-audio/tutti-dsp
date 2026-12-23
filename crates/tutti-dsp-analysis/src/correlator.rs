use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use tutti_spectrum::{Bin, Complex, FftFloat, SpectrumMut};

/// What a [`Correlator`] refuses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum CorrelatorError {
    /// A transform of fewer than two points (none, or one: a one-point real transform has no
    /// Nyquist bin).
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

/// The circular cross-correlation of two real signals through the FFT, at a transform size fixed
/// when it is built.
///
/// Both inputs are zero-padded to the size, one spectrum is multiplied by the conjugate of the
/// other and the product is transformed back: `O(n log n)` where the direct sum is
/// `O(n * lags)` (the autocorrelation is the correlation of a signal with itself). The
/// plans, the padded signals and both spectra are made in [`new`](Self::new), so a correlation
/// allocates nothing.
///
/// ```
/// use tutti_dsp_analysis::Correlator;
///
/// let mut correlator = Correlator::<f64>::new(8).unwrap();
/// let mut out = [0.0; 8];
/// // b delayed by one frame is a: the peak is at lag 1.
/// correlator
///     .correlate(&[0.0, 1.0, 2.0, 1.0], &[1.0, 2.0, 1.0], &mut out)
///     .unwrap();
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
    /// A correlator of transforms of `size` points.
    ///
    /// # Errors
    ///
    /// [`CorrelatorError::TooShort`] when `size` is 0 or 1.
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

    /// The transform size, which is the length of an output.
    #[must_use]
    pub fn size(&self) -> usize {
        self.size
    }

    /// The circular cross-correlation of `a` against `b` into `out`:
    /// `out[k mod size] = sum_n a[n + k] * b[n]`, so a **positive lag `k` means `a` is a delayed
    /// copy of `b`**. Negative lags wrap to the end of `out`.
    ///
    /// The result is linear, with no lag aliased onto another, when
    /// `size >= a.len() + b.len() - 1`; a smaller size aliases the lags past `size - b.len()` onto
    /// the negative ones, which a caller that reads only the short lags can accept. It is not
    /// normalised: the zero lag of a signal with itself is its energy.
    ///
    /// # Errors
    ///
    /// [`CorrelatorError::InputTooLong`] when an input is longer than [`size`](Self::size) and
    /// [`CorrelatorError::OutputLength`] when `out` is not that long.
    pub fn correlate(&mut self, a: &[F], b: &[F], out: &mut [F]) -> Result<(), CorrelatorError> {
        self.correlate_weighted(a, b, out, |_| {})
    }

    /// As [`correlate`](Self::correlate), with `weight` run on the cross-spectrum `A * conj(B)`
    /// (`size / 2 + 1` bins) before the inverse transform: a weighting of it makes a generalized
    /// cross-correlation, as the phase transform does.
    ///
    /// # Errors
    ///
    /// As [`correlate`](Self::correlate).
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
