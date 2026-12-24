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

/// The quefrency cutoff of the cepstral envelope, in samples: the real cepstrum keeps its
/// quefrencies `-n_c` to `n_c` and drops the rest. At least 1.
///
/// A small cutoff gives a smooth envelope, the broad shape of the formants; a large one follows
/// finer structure. For a periodic signal the cutoff is under its period in samples, so the
/// envelope does not follow the harmonics (Smith, "Spectral Envelope by the Cepstral Windowing
/// Method").
///
/// ```
/// use tutti_dsp_spectral_mask::Lifter;
///
/// assert_eq!(Lifter::new(40).map(Lifter::get), Some(40));
/// assert_eq!(Lifter::new(0), None);
/// ```
///
/// With the `serde` feature it saves as the number and is read back through [`new`](Self::new),
/// which refuses 0. A cutoff that is too long for a transform is refused later, by
/// [`EnvelopeTransfer::new`].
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

/// What building a cross-synthesis refuses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum CrossSynthesisError {
    /// The transform has fewer than 3 bins, or an odd window: the cepstrum needs an even size of
    /// at least 4.
    #[error("a transform of {bins} bins has no even size of at least 4")]
    Size {
        /// The bins of a frame.
        bins: usize,
    },
    /// The cutoff reaches the other half of the cepstrum: the cutoff must be under half the
    /// transform size.
    #[error("a lifter of {lifter} is not under half the transform size {size}")]
    Lifter {
        /// The cutoff.
        lifter: usize,
        /// The transform size.
        size: usize,
    },
    /// The window of the geometry is odd, so a frame's bins are not those of an even transform.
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

/// The gain of each bin of a carrier frame that replaces the carrier's spectral envelope by a
/// modulator's: `E_m / E_c`, where `E` is the cepstrally smoothed magnitude of the frame.
///
/// The method is the one J. O. Smith, *Spectral Audio Signal Processing* ("Cross-Synthesis")
/// prints. Take the STFT of the carrier and the modulator, find the spectral envelope of each
/// frame, divide the carrier's frame by its own envelope (which flattens it) and multiply the
/// flattened frame by the modulator's envelope. A frame's bins are scaled by `E_m[k] / E_c[k]`,
/// the ratio of the two envelopes, which this type computes;
/// [`CrossSynthesizer`](crate::CrossSynthesizer) runs it on audio inside an
/// [`Stft`](tutti_dsp_stft::Stft).
///
/// The envelope of a magnitude spectrum is `exp` of the low-quefrency part of its log: the real
/// cepstrum `IDFT(ln |X|)` (a [`Cepstrum`]) with the quefrencies past the [`Lifter`] set to zero,
/// transformed back (Smith, *Spectral Audio Signal Processing*, "Spectral Envelope by the
/// Cepstral Windowing Method"). It is the geometric mean of the magnitude over the quefrency's
/// resolution, so the output level is the modulator's own. The envelope of the output frame is the
/// modulator's: the liftering is linear and keeps what it kept, so the log envelope of
/// `C E_m / E_c` is `ln E_m`.
///
/// A frame whose magnitudes are all zero has no envelope: it reads as silence, and a gain with
/// a silent carrier or a silent modulator is 0 in every bin. Every magnitude under `1e-12` of the
/// frame's largest counts as that much (the floor of the cepstrum's logarithm).
///
/// Built on the control side: the transforms and the scratch are sized there, and nothing after
/// allocates.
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
    /// The transfer for frames of `bins` bins (those of an even transform of `2 (bins - 1)`
    /// points) with the cutoff `lifter`. It allocates its transforms and scratch.
    ///
    /// # Errors
    ///
    /// [`CrossSynthesisError::Size`] for fewer than 3 bins, and [`CrossSynthesisError::Lifter`]
    /// when the cutoff is not under half the transform size.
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

    /// The bins of every frame.
    #[must_use]
    pub fn bins(&self) -> ColumnCount<Bin> {
        ColumnCount::new(self.bins)
    }

    /// The quefrency cutoff.
    #[must_use]
    pub fn lifter(&self) -> Lifter {
        self.lifter
    }

    /// Takes `lifter` as the quefrency cutoff of the envelopes from the next call on. Allocates
    /// nothing.
    ///
    /// # Errors
    ///
    /// [`CrossSynthesisError::Lifter`] when the cutoff is not under half the transform size.
    /// Nothing changes then.
    pub fn set_lifter(&mut self, lifter: Lifter) -> Result<(), CrossSynthesisError> {
        check_lifter(lifter, self.size)?;
        self.lifter = lifter;
        Ok(())
    }

    /// Writes to `gains` the gain `E_m / E_c` of each bin, from the carrier's magnitudes and the
    /// modulator's. The carrier's bins times the gains have the modulator's envelope. No
    /// allocation.
    ///
    /// The gain is 0 in every bin when either frame is silent. It is not bounded above: a bin the
    /// carrier's envelope lacks and the modulator's has is boosted by the ratio.
    ///
    /// # Errors
    ///
    /// [`MaskError::Shape`] when a frame is not [`bins`](Self::bins) wide, and
    /// [`MaskError::NotAMagnitude`] (frame 0) for a negative or non-finite magnitude. Nothing is
    /// written then.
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
                *gain = F::exp(m - c);
            }
        } else {
            gains.fill(F::ZERO);
        }
        Ok(())
    }

    /// Writes to `envelope` the spectral envelope of the frame whose magnitudes are `magnitudes`:
    /// `exp` of the liftered log magnitude. A silent frame gives zeros. Allocates nothing.
    ///
    /// # Errors
    ///
    /// As [`gains`](Self::gains).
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
