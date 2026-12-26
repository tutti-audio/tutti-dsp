use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use tutti_dsp_analysis::{Cepstrum, CepstrumSize};
use tutti_spectrum::{Bin, Coefficient, ColumnCount, Complex, FftFloat, Spectrum, SpectrumMut};
use tutti_units::Unit;

use crate::denoise::check_frames;
use crate::hpss::MaskError;

/// How smooth a spectral envelope is: a cutoff of at least 1, in samples.
///
/// A small cutoff gives a broad shape, the peaks that make a vowel. A large one follows finer
/// detail. For a repeating signal keep it under the period in samples, so the envelope does not
/// follow the harmonics.
///
/// ```
/// use tutti_dsp_spectral_mask::Lifter;
///
/// assert_eq!(Lifter::new(40).map(Lifter::get), Some(40));
/// assert_eq!(Lifter::new(0), None);
/// ```
///
/// This is the "quefrency cutoff" of the cepstrum, a transform of the log spectrum: it keeps
/// quefrencies `-n_c` to `n_c` (Smith, *Spectral Audio Signal Processing*, "Spectral Envelope by
/// the Cepstral Windowing Method").
///
/// With the `serde` feature it saves as the number, and loading refuses 0. A cutoff too long for a
/// transform is refused later, by [`EnvelopeTransfer::new`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(what = "a cutoff of at least 1", valid = |raw| raw >= 1))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct Lifter(usize);

/// A `Lifter` is stepped: the step is the cutoff less one.
#[cfg(feature = "param")]
mod param {
    use tutti_param::Stepped;

    use super::Lifter;

    /// A cutoff of up to `2^20`; a longer one is stored as that.
    impl Stepped for Lifter {
        const COUNT: u32 = 1 << 20;

        fn to_step(self) -> u32 {
            u32::try_from(self.0 - 1).map_or(Self::COUNT - 1, |step| step.min(Self::COUNT - 1))
        }

        fn from_step(index: u32) -> Self {
            Self(index.min(Self::COUNT - 1) as usize + 1)
        }
    }
}

/// Why a cross-synthesis could not be built.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum CrossSynthesisError {
    /// The transform is too small. The cepstrum needs an even size of at least 4, which is 3 bins.
    #[error("a transform of {bins} bins has no even size of at least 4")]
    Size {
        /// The bins of a frame.
        bins: usize,
    },
    /// The cutoff is not under half the transform size.
    #[error("a lifter of {lifter} is not under half the transform size {size}")]
    Lifter {
        /// The cutoff.
        lifter: usize,
        /// The transform size.
        size: usize,
    },
    /// The window length is odd, so a frame's bins are not those of an even transform.
    #[error("the window of {length} samples is odd")]
    OddWindow {
        /// The window length.
        length: usize,
    },
}

/// The cutoff keeps quefrencies `0..=n_c` and `size - n_c..size`, which must not meet.
fn check_lifter(lifter: Lifter, size: usize) -> Result<(), CrossSynthesisError> {
    if lifter.get() >= size / 2 {
        return Err(CrossSynthesisError::Lifter {
            lifter: lifter.get(),
            size,
        });
    }
    Ok(())
}

/// Turns `gains`, the log envelope differences `ln E_m - ln E_c`, into the gains: their `exp`,
/// times `min(1, |M| / |C exp(gains)|)`.
///
/// The norms are of the frame's one-sided spectrum, the first and last bins counted once and the
/// others twice. Each is formed over its peak, and the exponentials under their largest, so
/// nothing overflows however large the gains.
fn limit_to_energy<F: FftFloat>(gains: &mut [F], carrier: &[F], modulator: &[F]) {
    let peak = |x: &[F]| {
        x.iter()
            .fold(F::ZERO, |peak, &x| if x > peak { x } else { peak })
    };
    let largest = gains.iter().fold(
        gains[0],
        |largest, &d| if d > largest { d } else { largest },
    );
    for gain in gains.iter_mut() {
        *gain = F::exp(*gain - largest);
    }
    let carrier_peak = peak(carrier);
    let product_peak = carrier
        .iter()
        .zip(gains.iter())
        .fold(F::ZERO, |peak, (&c, &g)| {
            let p = c / carrier_peak * g;
            if p > peak { p } else { peak }
        });
    // The log of the factor on the gains under one; where the product is 0 as computed there is
    // nothing to limit.
    let mut limit = largest;
    if product_peak > F::ZERO {
        let modulator_peak = peak(modulator);
        let last = gains.len() - 1;
        let (mut product, mut target) = (F::ZERO, F::ZERO);
        for (k, ((&c, &m), &g)) in carrier.iter().zip(modulator).zip(gains.iter()).enumerate() {
            let weight = if k == 0 || k == last {
                F::ONE
            } else {
                F::ONE + F::ONE
            };
            let p = c / carrier_peak * g / product_peak;
            let m = m / modulator_peak;
            product += weight * p * p;
            target += weight * m * m;
        }
        limit = F::ln(modulator_peak) - F::ln(carrier_peak) - F::ln(product_peak)
            + F::from_design(0.5) * F::ln(target / product);
    }
    let scale = F::exp(largest.min(limit));
    for gain in gains {
        *gain *= scale;
    }
}

/// Computes the gains that give one frame the spectral envelope of another.
///
/// The envelope is the smooth outline of a spectrum, without the individual harmonics. Dividing a
/// carrier's frame by its own envelope flattens it, and multiplying by the modulator's shapes it.
/// [`CrossSynthesizer`](crate::CrossSynthesizer) does this on audio.
///
/// # Examples
///
/// ```
/// use tutti_dsp_spectral_mask::{EnvelopeTransfer, Lifter};
/// use tutti_spectrum::{Bin, ColumnCount, Spectrum, SpectrumMut};
///
/// let mut transfer = EnvelopeTransfer::<f64>::new(ColumnCount::<Bin>::new(65), Lifter::new(4).unwrap()).unwrap();
/// // A flat modulator against a flat carrier: the envelopes are the levels, so the gain is
/// // the ratio of the levels.
/// let (carrier, modulator) = ([2.0f64; 65], [6.0f64; 65]);
/// let mut gains = [0.0f64; 65];
/// transfer
///     .gains(Spectrum::new(&carrier), Spectrum::new(&modulator), SpectrumMut::new(&mut gains))
///     .unwrap();
/// assert!((gains[10] - 3.0).abs() < 1e-9);
/// ```
///
/// # How is the envelope found?
///
/// Take the log of the bin sizes, transform it (the "real cepstrum"), zero everything past the
/// [`Lifter`], and transform back. The result is a geometric mean of the spectrum around each bin.
///
/// The envelope of the result, `C * E_m / E_c`, is then exactly the modulator's, since the
/// smoothing is linear.
///
/// # Why can the output be quieter than the modulator?
///
/// A geometric mean sits far below the peaks of a peaky frame, so the gains alone could make a
/// frame tens of dB louder than the modulator. When a frame would have more energy than the
/// modulator's, all its gains are scaled down by one factor. See [`gains`](Self::gains).
///
/// A frame of all zeros has no envelope. A gain with a silent carrier or modulator is 0 in every
/// bin. A bin under `1e-12` of the frame's largest counts as that much.
///
/// # Background
///
/// J. O. Smith, *Spectral Audio Signal Processing*, "Cross-Synthesis" and "Spectral Envelope by the
/// Cepstral Windowing Method".
#[derive(Clone)]
pub struct EnvelopeTransfer<F: FftFloat> {
    bins: usize,
    size: usize,
    lifter: Lifter,
    cepstrum: Cepstrum<F>,
    forward: Arc<dyn RealToComplex<F>>,
    inverse: Arc<dyn ComplexToReal<F>>,
    spectrum: Vec<Complex<F>>,
    scratch: Vec<Complex<F>>,
    /// The zero-phase signal whose magnitude spectrum is the frame's.
    signal: Vec<F>,
    /// The cepstrum.
    quefrency: Vec<F>,
    carrier: Vec<F>,
    modulator: Vec<F>,
}

impl<F: FftFloat> fmt::Debug for EnvelopeTransfer<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EnvelopeTransfer")
            .field("bins", &self.bins)
            .field("lifter", &self.lifter)
            .finish_non_exhaustive()
    }
}

impl<F: FftFloat> EnvelopeTransfer<F> {
    /// Creates a transfer for frames of `bins` bins with the cutoff `lifter`.
    ///
    /// The bins are those of an even transform of `2 * (bins - 1)` points. It allocates.
    ///
    /// # Errors
    ///
    /// Returns [`CrossSynthesisError::Size`] for fewer than 3 bins, and
    /// [`CrossSynthesisError::Lifter`] when the cutoff is not under half the transform size.
    ///
    /// See [`EnvelopeTransfer`] for an example.
    pub fn new(bins: ColumnCount<Bin>, lifter: Lifter) -> Result<Self, CrossSynthesisError> {
        let bins = bins.get();
        let size = 2 * bins.saturating_sub(1);
        let Some(cepstrum_size) = CepstrumSize::new(size).filter(|_| bins >= 3) else {
            return Err(CrossSynthesisError::Size { bins });
        };
        check_lifter(lifter, size)?;
        let mut planner = RealFftPlanner::<F>::new();
        let forward = planner.plan_fft_forward(size);
        let inverse = planner.plan_fft_inverse(size);
        let zero = Complex::new(F::ZERO, F::ZERO);
        let scratch = forward.get_scratch_len().max(inverse.get_scratch_len());
        Ok(Self {
            bins,
            size,
            lifter,
            cepstrum: Cepstrum::new(cepstrum_size),
            forward,
            inverse,
            spectrum: vec![zero; bins],
            scratch: vec![zero; scratch],
            signal: vec![F::ZERO; size],
            quefrency: vec![F::ZERO; size],
            carrier: vec![F::ZERO; bins],
            modulator: vec![F::ZERO; bins],
        })
    }

    /// Returns the number of bins per frame.
    #[must_use]
    pub fn bins(&self) -> ColumnCount<Bin> {
        ColumnCount::new(self.bins)
    }

    /// Returns the envelope cutoff.
    #[must_use]
    pub fn lifter(&self) -> Lifter {
        self.lifter
    }

    /// Changes the envelope cutoff for later calls. It allocates nothing.
    ///
    /// # Errors
    ///
    /// Returns [`CrossSynthesisError::Lifter`] when the cutoff is not under half the transform
    /// size. Nothing changes then.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_spectral_mask::{EnvelopeTransfer, Lifter};
    /// use tutti_spectrum::{Bin, ColumnCount};
    ///
    /// let mut transfer = EnvelopeTransfer::<f64>::new(ColumnCount::<Bin>::new(65), Lifter::new(4).unwrap())?;
    /// transfer.set_lifter(Lifter::new(10).unwrap())?;
    /// assert_eq!(transfer.lifter().get(), 10);
    /// // The transform is 128 points, so a cutoff of 64 is too long.
    /// assert!(transfer.set_lifter(Lifter::new(64).unwrap()).is_err());
    /// # Ok::<(), tutti_dsp_spectral_mask::CrossSynthesisError>(())
    /// ```
    pub fn set_lifter(&mut self, lifter: Lifter) -> Result<(), CrossSynthesisError> {
        check_lifter(lifter, self.size)?;
        self.lifter = lifter;
        Ok(())
    }

    /// Writes the gain of each bin that turns the carrier's envelope into the modulator's. It
    /// allocates nothing.
    ///
    /// Each gain is `E_m / E_c`, the ratio of the two envelopes, times one factor for the frame,
    /// `min(1, |M| / |C * E_m / E_c|)`. So the scaled carrier frame never has more energy than the
    /// modulator's, to rounding. `|X|` is the root of a frame's energy over its one-sided spectrum,
    /// with every bin but the first and last counted twice.
    ///
    /// The factor is under 1 where the carrier has peaks far above its envelope, as a sine or
    /// sawtooth does. A single gain is not bounded: a bin the modulator has and the carrier's
    /// envelope lacks is boosted by their ratio. Every gain is 0 when either frame is silent.
    ///
    /// # Errors
    ///
    /// Returns [`MaskError::Shape`] when a frame is not [`bins`](Self::bins) wide, and
    /// [`MaskError::NotAMagnitude`] (frame 0) for a negative or non-finite value. Nothing is
    /// written then.
    ///
    /// See [`EnvelopeTransfer`] for an example.
    pub fn gains(
        &mut self,
        carrier: Spectrum<'_, F, Bin>,
        modulator: Spectrum<'_, F, Bin>,
        mut gains: SpectrumMut<'_, F, Bin>,
    ) -> Result<(), MaskError> {
        check_frames(self.bins, &carrier, &modulator, &gains)?;
        let mut log = core::mem::take(&mut self.carrier);
        let carrier_found = self.log_envelope(carrier.as_slice(), &mut log);
        self.carrier = log;
        let mut log = core::mem::take(&mut self.modulator);
        let modulator_found = self.log_envelope(modulator.as_slice(), &mut log);
        self.modulator = log;
        let gains = gains.as_mut_slice();
        if carrier_found && modulator_found {
            for ((gain, &c), &m) in gains.iter_mut().zip(&self.carrier).zip(&self.modulator) {
                *gain = m - c;
            }
            limit_to_energy(gains, carrier.as_slice(), modulator.as_slice());
        } else {
            gains.fill(F::ZERO);
        }
        Ok(())
    }

    /// Writes the spectral envelope of one frame. A silent frame gives zeros. It allocates nothing.
    ///
    /// # Errors
    ///
    /// As [`gains`](Self::gains).
    ///
    /// # Examples
    ///
    /// A flat spectrum is its own envelope:
    ///
    /// ```
    /// use tutti_dsp_spectral_mask::{EnvelopeTransfer, Lifter};
    /// use tutti_spectrum::{Bin, ColumnCount, Spectrum, SpectrumMut};
    ///
    /// let mut transfer = EnvelopeTransfer::<f64>::new(ColumnCount::<Bin>::new(65), Lifter::new(4).unwrap())?;
    /// let mut envelope = [0.0; 65];
    /// transfer.envelope(Spectrum::new(&[2.0; 65]), SpectrumMut::new(&mut envelope))?;
    /// assert!((envelope[10] - 2.0).abs() < 1e-9);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn envelope(
        &mut self,
        magnitudes: Spectrum<'_, F, Bin>,
        mut envelope: SpectrumMut<'_, F, Bin>,
    ) -> Result<(), MaskError> {
        check_frames(self.bins, &magnitudes, &magnitudes, &envelope)?;
        let mut log = core::mem::take(&mut self.carrier);
        let found = self.log_envelope(magnitudes.as_slice(), &mut log);
        let out = envelope.as_mut_slice();
        if found {
            for (out, &l) in out.iter_mut().zip(&log) {
                *out = F::exp(l);
            }
        } else {
            out.fill(F::ZERO);
        }
        self.carrier = log;
        Ok(())
    }

    /// Writes the log envelope of `magnitudes` into `out`; `false` when the frame is silent.
    fn log_envelope(&mut self, magnitudes: &[F], out: &mut [F]) -> bool {
        let peak = magnitudes.iter().fold(F::ZERO, |peak, &m| peak.max(m));
        if peak <= F::ZERO {
            return false;
        }
        // The frame is taken at unit peak, so its squares neither overflow nor vanish in the float
        // whatever its level; the level is added back to the log envelope after.
        // The spectrum `|X|` as a zero-phase signal: real and even, so its transform is `|X|`
        // again and the cepstrum of the signal is the real cepstrum of the frame.
        for (bin, &m) in self.spectrum.iter_mut().zip(magnitudes) {
            *bin = Complex::new(m / peak, F::ZERO);
        }
        self.spectrum[0].im = F::ZERO;
        self.spectrum[self.bins - 1].im = F::ZERO;
        let scale = F::from_design(1.0 / self.size as f64);
        // Sizes and scratch are fixed by `new`, so the transforms cannot refuse them.
        let done = self.inverse.process_with_scratch(
            &mut self.spectrum,
            &mut self.signal,
            &mut self.scratch,
        );
        debug_assert!(done.is_ok(), "the sizes are the plan's");
        for v in &mut self.signal {
            *v *= scale;
        }
        let done = self.cepstrum.real(
            &self.signal,
            SpectrumMut::<F, Coefficient>::new(&mut self.quefrency),
        );
        debug_assert!(done.is_ok(), "the sizes are the plan's");
        // The cepstrum is even: quefrencies `0..=n_c` and `size - n_c..size` stay.
        let log_peak = F::ln(peak);
        let cutoff = self.lifter.get();
        self.quefrency[cutoff + 1..self.size - cutoff].fill(F::ZERO);
        let done = self.forward.process_with_scratch(
            &mut self.quefrency,
            &mut self.spectrum,
            &mut self.scratch,
        );
        debug_assert!(done.is_ok(), "the sizes are the plan's");
        for (out, bin) in out.iter_mut().zip(&self.spectrum) {
            *out = bin.re + log_peak;
        }
        true
    }
}
