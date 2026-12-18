//! The real and the complex cepstrum of a real signal, through the FFT.
//!
//! The **complex cepstrum** of `x` is the inverse transform of the complex logarithm of its
//! spectrum, `x^[n] = IDFT(ln X(w))`, with the phase of `X` unwrapped, and the **real cepstrum**
//! is the inverse transform of the log magnitude alone, `c[n] = IDFT(ln |X(w)|)` (Oppenheim and
//! Schafer, *Discrete-Time Signal Processing*, "Homomorphic Signal Processing"). The real cepstrum
//! is the even part of the complex one, `c[n] = (x^[n] + x^[-n]) / 2`. The independent variable is
//! the quefrency, in samples; the negative quefrencies of a result wrap to the end of the output.
//!
//! # Echoes
//!
//! A signal with one echo, `x[n] + a x[n - d]` for `|a| < 1`, has `ln X = ln X0 + ln(1 + a e^{-jwd})`
//! and the series of `ln(1 + z)` puts a line at every multiple of `d` in the complex cepstrum,
//! `x^[kd] = (-1)^(k+1) a^k / k`, and half of it in the real one. The lines are exact when the
//! transform size is a multiple of `d` and the echo's later lines have died away (the transform's
//! circular wrap aliases the rest). A pulse train of period `P` whose pulses decay by `a` has
//! `x^[kP] = a^k / k`, so the period shows as the first peak.
//!
//! # The floor and the delay
//!
//! A magnitude under `1e-12` of the spectrum's largest counts as that much, so a zero of the
//! spectrum does not send the logarithm to minus infinity. A silent signal, or one with a NaN or an
//! infinite sample, has no cepstrum and reads all zero (and a delay of zero), so a bad frame
//! leaves nothing behind in the next.
//!
//! The complex cepstrum removes the linear phase of the signal's delay before the transform, as
//! the unwrapped phase at Nyquist gives it, and reports that delay in samples: a signal delayed
//! by `m` has the cepstrum of the undelayed signal and delay `m`. A signal whose DC gain is
//! negative loses that sign, because a real cepstrum cannot carry it.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use tutti_spectrum::{Coefficient, Complex, FftFloat, SpectrumMut};

/// The smallest magnitude, relative to the largest, that a logarithm reads.
const RELATIVE_MAGNITUDE_FLOOR: f64 = 1e-12;

/// The transform size of a [`Cepstrum`]: an even count of at least 2, so the spectrum has a Nyquist
/// bin to read the signal's delay from.
///
/// ```
/// use tutti_dsp_analysis::CepstrumSize;
///
/// assert_eq!(CepstrumSize::new(512).map(CepstrumSize::get), Some(512));
/// assert_eq!(CepstrumSize::new(511), None);
/// assert_eq!(CepstrumSize::new(0), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CepstrumSize(usize);

impl CepstrumSize {
    /// The size `size`, or `None` when it is odd or under 2.
    #[must_use]
    pub const fn new(size: usize) -> Option<Self> {
        if size >= 2 && size.is_multiple_of(2) {
            Some(Self(size))
        } else {
            None
        }
    }

    /// The size as a count of points.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

impl TryFrom<usize> for CepstrumSize {
    type Error = usize;

    /// The size `size`; the count itself when it is odd or under 2.
    fn try_from(size: usize) -> Result<Self, usize> {
        Self::new(size).ok_or(size)
    }
}

impl From<CepstrumSize> for usize {
    fn from(size: CepstrumSize) -> usize {
        size.0
    }
}

/// Saves as the count, and reads it back through [`new`](Self::new): an odd size or one under 2 is refused.
#[cfg(feature = "serde")]
impl serde::Serialize for CepstrumSize {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for CepstrumSize {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = usize::deserialize(deserializer)?;
        Self::new(raw).ok_or_else(|| {
            serde::de::Error::custom(format_args!(
                "{raw} is not a cepstrum size, an even count of at least 2"
            ))
        })
    }
}

/// What a [`Cepstrum`] refuses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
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

/// The real and the complex cepstrum of a real signal, at a transform size fixed when it is
/// built (Oppenheim and Schafer, *Discrete-Time Signal Processing*).
///
/// The plans and the scratch are made in [`new`](Self::new), so a cepstrum allocates nothing.
///
/// ```
/// use tutti_dsp_analysis::{Cepstrum, CepstrumSize};
/// use tutti_spectrum::{Coefficient, SpectrumMut};
///
/// // One echo of gain 0.5 at 8 samples: the real cepstrum has a line of `a / 2` at quefrency 8.
/// let mut cepstrum = Cepstrum::<f64>::new(CepstrumSize::new(64).unwrap());
/// let mut signal = [0.0; 64];
/// signal[0] = 1.0;
/// signal[8] = 0.5;
/// let mut out = [0.0; 64];
/// cepstrum.real(&signal, SpectrumMut::<f64, Coefficient>::new(&mut out)).unwrap();
/// assert!((out[8] - 0.25).abs() < 1e-3);
/// ```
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
    /// A cepstrum of transforms of `size` points.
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

    /// The transform size, which is the length of an output.
    #[must_use]
    pub fn size(&self) -> CepstrumSize {
        CepstrumSize(self.size)
    }

    /// Writes the real cepstrum of `signal`, zero-padded to the size, into `out`:
    /// `out[n] = IDFT(ln |X|)[n]`. It is even in `n`, so `out[size - n] = out[n]`.
    ///
    /// A silent signal, or one with a non-finite sample, gives all zeros.
    ///
    /// # Errors
    ///
    /// [`CepstrumError::InputTooLong`] when `signal` is longer than [`size`](Self::size) and
    /// [`CepstrumError::OutputLength`] when `out` is not that long.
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

    /// Writes the complex cepstrum of `signal`, zero-padded to the size, into `out`, and returns
    /// the signal's delay in samples. Negative quefrencies wrap to the end of `out`.
    ///
    /// The phase of the spectrum is unwrapped along the bins, which needs a transform fine
    /// enough that the phase moves by under half a turn from one bin to the next: a size well
    /// above the signal's length and its delay.
    ///
    /// A silent signal, or one with a non-finite sample, gives all zeros and a delay of zero.
    ///
    /// # Errors
    ///
    /// As [`real`](Self::real).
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
