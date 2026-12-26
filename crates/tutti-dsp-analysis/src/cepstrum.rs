use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use tutti_spectrum::{Coefficient, Complex, FftFloat, SpectrumMut};
use tutti_units::Unit;

/// The smallest magnitude, relative to the largest, that a logarithm reads.
const RELATIVE_MAGNITUDE_FLOOR: f64 = 1e-12;

/// The transform size of a [`Cepstrum`]: an even number, at least 2.
///
/// # Examples
///
/// ```
/// use tutti_dsp_analysis::CepstrumSize;
///
/// assert_eq!(CepstrumSize::new(512).map(CepstrumSize::get), Some(512));
/// assert_eq!(CepstrumSize::new(511), None);
/// assert_eq!(CepstrumSize::new(0), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(what = "an even count of at least 2", valid = |raw| raw >= 2 && raw.is_multiple_of(2)))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct CepstrumSize(usize);

/// The reason a [`Cepstrum`] failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum CepstrumError {
    /// The signal is longer than the transform.
    #[error("a signal of {len} points does not fit a transform of {size}")]
    InputTooLong {
        /// The signal's length.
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

/// Finds repeating patterns in a spectrum, such as echoes and pitch: the *cepstrum*.
///
/// It is the inverse transform of the logarithm of a signal's spectrum. An echo of `d` samples
/// shows as a peak at position `d`. These positions are called *quefrencies*, in samples.
///
/// The *real* cepstrum uses the size of the spectrum only. The *complex* cepstrum also uses its
/// phase. The real one is the even part of the complex one, `c[n] = (x^[n] + x^[-n]) / 2`. Negative
/// quefrencies wrap to the end of the output.
///
/// The size is fixed when it is built, and after that it does not allocate.
///
/// # Examples
///
/// An echo of half the level, 8 samples late, puts a line of `0.5 / 2` at quefrency 8:
///
/// ```
/// use tutti_dsp_analysis::{Cepstrum, CepstrumSize};
/// use tutti_spectrum::{Coefficient, SpectrumMut};
///
/// let mut cepstrum = Cepstrum::<f64>::new(CepstrumSize::new(64).unwrap());
/// let mut signal = [0.0; 64];
/// signal[0] = 1.0;
/// signal[8] = 0.5;
/// let mut out = [0.0; 64];
/// cepstrum.real(&signal, SpectrumMut::<f64, Coefficient>::new(&mut out)).unwrap();
/// assert!((out[8] - 0.25).abs() < 1e-3);
/// ```
///
/// # Echoes
///
/// A signal with one echo, `x[n] + a x[n - d]` with `|a| < 1`, has lines at every multiple of `d`:
/// `x^[kd] = (-1)^(k+1) a^k / k` in the complex cepstrum, and half of that in the real one. They
/// are exact if the size is a multiple of `d` and the later lines have died away.
///
/// A train of pulses of period `P`, each `a` times the last, has `x^[kP] = a^k / k`, so the period
/// is the first peak.
///
/// # The floor, delay and sign
///
/// A magnitude below `1e-12` of the largest counts as that much, so the logarithm stays finite. A
/// silent signal, or one with a NaN or an infinity, gives all zeros.
///
/// The complex cepstrum removes the signal's delay first and returns it. A signal whose level at 0
/// Hz is negative loses that sign, as a real cepstrum cannot carry it.
///
/// It follows Oppenheim and Schafer, *Discrete-Time Signal Processing*, "Homomorphic Signal
/// Processing".
#[derive(Clone)]
pub struct Cepstrum<F: FftFloat> {
    size: usize,
    forward: Arc<dyn RealToComplex<F>>,
    inverse: Arc<dyn ComplexToReal<F>>,
    padded: Vec<F>,
    spectrum: Vec<Complex<F>>,
    scratch: Vec<Complex<F>>,
}

impl<F: FftFloat> fmt::Debug for Cepstrum<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Cepstrum")
            .field("size", &self.size)
            .finish_non_exhaustive()
    }
}

impl<F: FftFloat> Cepstrum<F> {
    /// Creates a cepstrum with a transform of `size` points.
    ///
    /// This allocates. See [`Cepstrum`](Self#examples) for an example.
    #[must_use]
    pub fn new(size: CepstrumSize) -> Self {
        let size = size.get();
        let mut planner = RealFftPlanner::<F>::new();
        let forward = planner.plan_fft_forward(size);
        let inverse = planner.plan_fft_inverse(size);
        let zero = Complex::new(F::ZERO, F::ZERO);
        let scratch = forward.get_scratch_len().max(inverse.get_scratch_len());
        Self {
            size,
            forward,
            inverse,
            padded: vec![F::ZERO; size],
            spectrum: vec![zero; size / 2 + 1],
            scratch: vec![zero; scratch],
        }
    }

    /// Returns the transform size, which is the length of an output.
    #[must_use]
    pub fn size(&self) -> CepstrumSize {
        CepstrumSize(self.size)
    }

    /// Writes the real cepstrum of `signal`, padded with zeros to the size, to `out`.
    ///
    /// The result is symmetric: `out[size - n] = out[n]`. See [`Cepstrum`](Self#examples) for an
    /// example.
    ///
    /// # Errors
    ///
    /// [`CepstrumError::InputTooLong`] if `signal` is longer than [`size`](Self::size), and
    /// [`CepstrumError::OutputLength`] if `out` is not that long.
    pub fn real(
        &mut self,
        signal: &[F],
        mut out: SpectrumMut<'_, F, Coefficient>,
    ) -> Result<(), CepstrumError> {
        let out = out.as_mut_slice();
        let Some(floor) = self.analyse(signal, out)? else {
            return Ok(());
        };
        for bin in &mut self.spectrum {
            *bin = Complex::new(F::ln(magnitude(*bin).max(floor)), F::ZERO);
        }
        self.synthesise(out);
        Ok(())
    }

    /// Writes the complex cepstrum of `signal` to `out` and returns the signal's delay in samples.
    ///
    /// The phase is followed from bin to bin, which works only if it moves by less than half a turn
    /// between them. So choose a size well above the signal's length and delay.
    ///
    /// A silent signal, or one with a non-finite sample, gives all zeros and a delay of 0.
    ///
    /// # Errors
    ///
    /// As [`real`](Self::real).
    ///
    /// # Examples
    ///
    /// A click 3 samples late has the cepstrum of a click, and a delay of 3:
    ///
    /// ```
    /// use tutti_dsp_analysis::{Cepstrum, CepstrumSize};
    /// use tutti_spectrum::{Coefficient, SpectrumMut};
    ///
    /// let mut cepstrum = Cepstrum::<f64>::new(CepstrumSize::new(64).unwrap());
    /// let mut out = [1.0; 64];
    /// let delay = cepstrum.complex(&[0.0, 0.0, 0.0, 1.0], SpectrumMut::<f64, Coefficient>::new(&mut out))?;
    /// assert_eq!(delay, 3);
    /// assert!(out.iter().all(|c| c.abs() < 1e-9));
    /// # Ok::<(), tutti_dsp_analysis::CepstrumError>(())
    /// ```
    pub fn complex(
        &mut self,
        signal: &[F],
        mut out: SpectrumMut<'_, F, Coefficient>,
    ) -> Result<isize, CepstrumError> {
        let out = out.as_mut_slice();
        let Some(floor) = self.analyse(signal, out)? else {
            return Ok(0);
        };
        let pi = F::PI;
        let turn = F::TAU;
        // The phase unwrapped along the bins: each step is the principal difference.
        let mut previous = F::ZERO;
        let mut offset = F::ZERO;
        for bin in &mut self.spectrum {
            let wrapped = F::atan2(bin.im, bin.re);
            if wrapped - previous > pi {
                offset -= turn;
            } else if wrapped - previous < -pi {
                offset += turn;
            }
            previous = wrapped;
            *bin = Complex::new(F::ln(magnitude(*bin).max(floor)), wrapped + offset);
        }
        // A delay of `m` samples adds `-pi m` of phase at Nyquist; removing the line through it
        // leaves the phase of the undelayed signal.
        let half = self.size / 2;
        let turns: f64 = F::round(self.spectrum[half].im / pi).into();
        let delay = -(turns as isize);
        let step = F::from_design(turns) * pi / F::from_count(half as u32);
        for (k, bin) in self.spectrum.iter_mut().enumerate() {
            bin.im -= step * F::from_count(k as u32);
        }
        self.synthesise(out);
        Ok(delay)
    }

    /// The spectrum of `signal` in `self.spectrum`, and the floor of its logarithm; `None` when the
    /// signal is silent or not finite. `out` is zeroed.
    fn analyse(&mut self, signal: &[F], out: &mut [F]) -> Result<Option<F>, CepstrumError> {
        let size = self.size;
        if signal.len() > size {
            return Err(CepstrumError::InputTooLong {
                len: signal.len(),
                size,
            });
        }
        if out.len() != size {
            return Err(CepstrumError::OutputLength {
                len: out.len(),
                size,
            });
        }
        out.fill(F::ZERO);
        if !signal.iter().all(|x| x.is_finite()) {
            return Ok(None);
        }
        let (head, tail) = self.padded.split_at_mut(signal.len());
        head.copy_from_slice(signal);
        tail.fill(F::ZERO);
        // Sizes and scratch are fixed by `new`, so the transform cannot refuse them.
        let done = self.forward.process_with_scratch(
            &mut self.padded,
            &mut self.spectrum,
            &mut self.scratch,
        );
        debug_assert!(done.is_ok(), "the sizes are the plan's");
        let peak = self
            .spectrum
            .iter()
            .map(|&b| magnitude(b))
            .fold(F::ZERO, F::max);
        Ok((peak.is_finite() && peak > F::ZERO)
            .then(|| peak * F::from_design(RELATIVE_MAGNITUDE_FLOOR)))
    }

    /// The inverse transform of `self.spectrum` into `out`, scaled to the cepstrum.
    fn synthesise(&mut self, out: &mut [F]) {
        // The inverse of a real signal's spectrum has no imaginary part at DC or at Nyquist.
        self.spectrum[0].im = F::ZERO;
        self.spectrum[self.size / 2].im = F::ZERO;
        // Sizes and scratch are fixed by `new`, so the transform cannot refuse them.
        let done = self
            .inverse
            .process_with_scratch(&mut self.spectrum, out, &mut self.scratch);
        debug_assert!(done.is_ok(), "the sizes are the plan's");
        let scale = F::from_design(1.0 / self.size as f64);
        for v in out.iter_mut() {
            *v *= scale;
        }
    }
}

fn magnitude<F: FftFloat>(bin: Complex<F>) -> F {
    F::sqrt(bin.re * bin.re + bin.im * bin.im)
}

#[cfg(test)]
mod tests;
