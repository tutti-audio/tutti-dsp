use tutti_dsp_analysis::{local_maxima, parabolic_peak};
use tutti_music::Note;
use tutti_spectrum::{Bin, ColumnCount, GridError, PitchClass, Spectrum, SpectrumMut};
use tutti_units::{Amplitude, Cents, Db, Hz, PositiveHz, Real, Semitones, Unit};

/// The smallest positive magnitude, standing in for an empty neighbour bin before its logarithm
/// is taken.
const TINY: f64 = 1e-30;

/// How many *harmonics* a peak may be, from 1 to 16.
///
/// A note sounds at its own frequency and at whole multiples of it, its harmonics. So a peak may be
/// a harmonic of a lower note, and it counts for that note too. 1 counts each peak as its own note
/// only.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(min = 1, max = 16))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct HarmonicCount(u8);

/// How much less a peak counts for each lower note it might be a harmonic of: from 0.01 to 1, 0.6
/// by default.
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.01, max = 1.0, neutral = 0.6))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct HarmonicDecay(f64);

/// How far below the strongest peak of a frame a peak still counts, in decibels: -120 to 0, -40 by
/// default.
///
/// A decibel (dB) measures a ratio of levels; -40 dB is a hundredth of the size.
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = -120.0, max = 0.0, neutral = -40.0))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct PeakFloor(f64);

impl From<PeakFloor> for Db {
    fn from(floor: PeakFloor) -> Self {
        Self::new(floor.0)
    }
}

/// The settings of a [`ChromaFolder`].
///
/// # Examples
///
/// ```
/// use tutti_dsp_tonal::ChromaConfig;
///
/// let config = ChromaConfig::default();
/// assert_eq!((config.band_min.get(), config.band_max.get()), (100.0, 5000.0));
/// ```
///
/// # Serde
///
/// With the `serde` feature a config saves as its fields, each read back through its own type. The
/// order of the band is checked by [`ChromaFolder::new`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ChromaConfig {
    /// The lowest frequency a peak may have, which is also the lowest note a peak counts for.
    pub band_min: PositiveHz,
    /// The highest frequency a peak may have.
    pub band_max: PositiveHz,
    /// How many harmonics a peak may be, itself included.
    pub harmonics: HarmonicCount,
    /// The weight of each further lower note.
    pub harmonic_decay: HarmonicDecay,
    /// Peaks this far below the frame's strongest are ignored.
    pub peak_floor: PeakFloor,
    /// A frame whose strongest peak in the band is below this has no pitch.
    ///
    /// It is in the units of the magnitudes you give. It is a fixed level, because a level relative
    /// to the frame would take the rounding noise of silence for a signal.
    pub silence: Amplitude,
}

impl Default for ChromaConfig {
    /// The band 100 Hz to 5 kHz, four partials weighted `0.6^(order - 1)`, peaks 40 dB under the
    /// strongest ignored, and a silence floor of -90 dB for magnitudes scaled so that a
    /// full-scale sine peaks at 1.
    fn default() -> Self {
        Self {
            band_min: PositiveHz::new(100.0).unwrap(),
            band_max: PositiveHz::new(5000.0).unwrap(),
            harmonics: HarmonicCount::new(4).unwrap(),
            harmonic_decay: HarmonicDecay::NEUTRAL,
            peak_floor: PeakFloor::NEUTRAL,
            silence: Db::new(-90.0).to_amplitude(),
        }
    }
}

/// The reason a [`ChromaFolder`] cannot be built.
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ChromaError {
    /// `band_min` is not below `band_max`.
    #[error("empty band: {min} to {max}")]
    EmptyBand {
        /// The lower edge.
        min: Hz,
        /// The upper edge.
        max: Hz,
    },
    /// The top of the band is above the spectrum's highest frequency, the *Nyquist* frequency.
    #[error("band top {max} is above Nyquist {nyquist}")]
    AboveNyquist {
        /// The upper edge.
        max: Hz,
        /// The frequency of the spectrum's last bin.
        nyquist: Hz,
    },
    /// The band is so narrow that no bin in it has a neighbour on both sides.
    #[error("the band holds no peak that has both neighbours inside the spectrum")]
    NarrowBand,
}

/// How far a recording is tuned above or below standard pitch, gathered over its frames.
///
/// Standard pitch puts A at 440 Hz. Give each frame's spectrum to [`ChromaFolder::observe`], then
/// pass [`cents`](Self::cents) to [`ChromaFolder::fold`] so that each note lands on its own name. A
/// *cent* is a hundredth of a semitone.
///
/// A new estimate reads 0.
///
/// # Examples
///
/// A tone 30 cents sharp of A:
///
/// ```
/// use tutti_dsp_tonal::{ChromaConfig, ChromaFolder, TuningEstimate};
/// use tutti_spectrum::{Bin, ColumnCount, Spectrum};
/// use tutti_units::PositiveHz;
///
/// let sharp = 440.0 * 2f64.powf(30.0 / 1200.0);
/// // Bins spaced so that the tone falls exactly on bin 100.
/// let width = PositiveHz::new(sharp / 100.0).unwrap();
/// let folder = ChromaFolder::new(ChromaConfig::default(), ColumnCount::<Bin>::new(2048), width)?;
///
/// let mut magnitudes = vec![0.0f64; 2048];
/// magnitudes[100] = 0.5;
/// let mut tuning = TuningEstimate::default();
/// folder.observe(Spectrum::new(&magnitudes), &mut tuning)?;
/// assert!((tuning.cents().get() - 30.0).abs() < 0.1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Limits
///
/// The tuning is within -50 to 50 cents. A sound tuned near a quarter tone, halfway between two
/// notes, is ambiguous whatever the estimate.
///
/// Some harmonics of a note do not lie on the twelve notes: the third is 2 cents sharp of its note
/// and the fifth 14 cents flat. So a rich tone reads a few cents off.
///
/// # Bad input
///
/// A frame with a NaN or an infinity resets the estimate.
///
/// # Algorithm
///
/// A peak at frequency `f` is `s = 12 log2(f / 440)` semitones from A4, so its distance to the
/// nearest note is `s - round(s)`. The tuning is the circular mean of that distance, weighted by
/// energy, with a full turn for each semitone.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TuningEstimate {
    cos: f64,
    sin: f64,
}

impl TuningEstimate {
    /// Forgets all frames, so that the estimate reads 0.
    ///
    /// See [`TuningEstimate`](Self#examples) for how one is filled.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Returns the tuning: positive for sharp, within -50 to 50 cents, and 0 if no peak was seen.
    #[must_use]
    pub fn cents(&self) -> Cents {
        Cents::new(Real::atan2(self.sin, self.cos) / core::f64::consts::TAU * 100.0)
    }

    fn add(&mut self, frequency: f64, energy: f64) {
        let Some(s) = semitones_from_a4(frequency) else {
            return;
        };
        let turn = (s - Real::round(s)) * core::f64::consts::TAU;
        self.cos += energy * Real::cos(turn);
        self.sin += energy * Real::sin(turn);
    }
}

/// `frequency`'s distance from A4 in semitones, `None` when it is not above zero.
fn semitones_from_a4(frequency: f64) -> Option<f64> {
    Hz::new(frequency)
        .ratio_to(Note::A4_HZ)
        .map(|ratio| Semitones::from_pitch_ratio(ratio).get())
}

/// The class of `frequency` once `tuning` semitones are taken out, as a column from C.
fn class_of(frequency: f64, tuning: f64) -> Option<usize> {
    let a = f64::from(tutti_music::PitchClass::A.semitones_above_c());
    let position = Real::round(a + semitones_from_a4(frequency)? - tuning);
    // `rem_euclid` keeps a position below C in `0..12`.
    Some((position as i64).rem_euclid(12) as usize)
}

/// What a scan of one frame found.
enum Scan {
    /// The peaks were visited.
    Peaks,
    /// No in-band peak reached the silence floor.
    Silent,
    /// A magnitude was NaN or infinite.
    NonFinite,
}

/// Turns a spectrum into a chroma: how strongly each of the twelve notes sounds.
///
/// It finds the peaks of the spectrum and adds each one's energy to its note, whatever the octave.
/// A peak also counts, more weakly, for the lower notes it could be a harmonic of.
///
/// # Examples
///
/// A tone at 330 Hz is an E. It could also be the third harmonic of 110 Hz, an A, which it counts
/// for more weakly:
///
/// ```
/// use tutti_dsp_tonal::{ChromaConfig, ChromaFolder, HarmonicCount};
/// use tutti_spectrum::{Bin, ColumnCount, PitchClass, Spectrum, SpectrumMut};
/// use tutti_units::{Cents, PositiveHz};
///
/// let config = ChromaConfig {
///     harmonics: HarmonicCount::new(3).unwrap(),
///     ..ChromaConfig::default()
/// };
/// // 1024 bins, 10 Hz apart.
/// let width = PositiveHz::new(10.0).unwrap();
/// let folder = ChromaFolder::new(config, ColumnCount::<Bin>::new(1024), width)?;
///
/// let mut magnitudes = [0.0f64; 1024];
/// magnitudes[33] = 0.5; // 330 Hz
/// let mut chroma = [0.0f64; 12];
/// folder.fold(
///     Spectrum::new(&magnitudes),
///     Cents::new(0.0),
///     SpectrumMut::<f64, PitchClass>::of_classes(&mut chroma),
/// )?;
/// assert_eq!(chroma[4], 1.0); // E: the peak and its octave
/// assert!((chroma[9] - 0.36 / 1.6).abs() < 1e-12); // A
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # What the numbers mean
///
/// Each frame is divided by its largest column, so the strongest note reads exactly 1. A frame with
/// no pitch, or with a NaN or an infinity, reads all zeros.
///
/// # Algorithm
///
/// This is the harmonic pitch class profile of E. Gómez and P. Herrera, "Estimating the tonality of
/// polyphonic audio files: cognitive versus machine learning modelling strategies", *ISMIR* 2004,
/// Sec. 3: the magnitudes of the peaks within a band are summed into the twelve pitch classes, the
/// tuning is taken into account, and each frame is normalized.
///
/// The rest is this crate's own choice. Peaks are placed between bins by parabolic interpolation of
/// the log magnitude. The energy (squared amplitude) of a peak at `f` is added to the class of `f`
/// and of `f/2 .. f/n`, weighted by the decay to the power of the order less one. A frequency below
/// the band does not count, and a peak is not spread over neighbouring classes.
///
/// The peak floor keeps the side lobes of the analysis window out.
///
/// # Real-time use
///
/// A folder holds no buffers. [`fold`](Self::fold) and [`observe`](Self::observe) do not allocate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChromaFolder {
    config: ChromaConfig,
    bins: ColumnCount<Bin>,
    bin_width: Hz,
    /// The first and last bin a peak may sit on, each with both neighbours in the spectrum.
    lowest_bin: usize,
    highest_bin: usize,
}

impl ChromaFolder {
    /// Creates a folder for spectra of `bins` bins, where bin `k` is at `k * bin_width`.
    ///
    /// # Errors
    ///
    /// - [`ChromaError::EmptyBand`] if `band_min` is not below `band_max`.
    /// - [`ChromaError::AboveNyquist`] if the band reaches above the last bin.
    /// - [`ChromaError::NarrowBand`] if no bin of the band has a neighbour on both sides.
    ///
    /// # Examples
    ///
    /// The default band reaches 5 kHz, which 256 bins of 10 Hz do not:
    ///
    /// ```
    /// use tutti_dsp_tonal::{ChromaConfig, ChromaError, ChromaFolder};
    /// use tutti_spectrum::{Bin, ColumnCount};
    /// use tutti_units::PositiveHz;
    ///
    /// let width = PositiveHz::new(10.0).unwrap();
    /// let refused = ChromaFolder::new(ChromaConfig::default(), ColumnCount::<Bin>::new(256), width);
    /// assert!(matches!(refused, Err(ChromaError::AboveNyquist { .. })));
    /// ```
    pub fn new(
        config: ChromaConfig,
        bins: ColumnCount<Bin>,
        bin_width: PositiveHz,
    ) -> Result<Self, ChromaError> {
        let width = bin_width.get();
        let (min, max) = (config.band_min.hz(), config.band_max.hz());
        if min >= max {
            return Err(ChromaError::EmptyBand { min, max });
        }
        let nyquist = Hz::new(width * bins.get().saturating_sub(1) as f64);
        if max > nyquist {
            return Err(ChromaError::AboveNyquist { max, nyquist });
        }
        let lo = (Real::ceil(min.get() / width) as usize).max(1);
        let hi = (Real::floor(max.get() / width) as usize).min(bins.get().saturating_sub(2));
        if hi < lo || bins.get() < 3 {
            return Err(ChromaError::NarrowBand);
        }
        Ok(Self {
            config,
            bins,
            bin_width: bin_width.hz(),
            lowest_bin: lo,
            highest_bin: hi,
        })
    }

    /// Returns the settings.
    #[must_use]
    pub fn config(&self) -> ChromaConfig {
        self.config
    }

    fn check<F: Real>(&self, magnitudes: Spectrum<'_, F, Bin>) -> Result<(), GridError> {
        if magnitudes.len() == self.bins {
            Ok(())
        } else {
            Err(GridError::Width {
                axis: "bin",
                expected: self.bins.get(),
                found: magnitudes.len().get(),
            })
        }
    }

    /// Calls `visit(frequency, energy)` for each peak of `magnitudes` that counts.
    fn scan<F: Real>(
        &self,
        magnitudes: Spectrum<'_, F, Bin>,
        mut visit: impl FnMut(f64, f64),
    ) -> Scan {
        let m = magnitudes.as_slice();
        if m.iter().any(|v| !v.is_finite()) {
            return Scan::NonFinite;
        }
        let magnitude = |i: usize| -> f64 { m[i].into() };
        let top = (self.lowest_bin..=self.highest_bin)
            .map(magnitude)
            .fold(0.0f64, f64::max);
        if top < self.config.silence.get() || top <= 0.0 {
            return Scan::Silent;
        }
        let floor = top * Db::from(self.config.peak_floor).to_amplitude().get();
        let (min, max) = (self.config.band_min.get(), self.config.band_max.get());
        for i in local_maxima(m, self.lowest_bin..self.highest_bin + 1)
            .filter(|&i| magnitude(i) >= floor)
        {
            let ln = |v: f64| Real::ln(v.max(TINY));
            let peak = parabolic_peak(ln(magnitude(i - 1)), ln(magnitude(i)), ln(magnitude(i + 1)));
            let amplitude = Real::exp(peak.value);
            let frequency = (i as f64 + peak.offset) * self.bin_width.get();
            if frequency >= min && frequency <= max {
                visit(frequency, amplitude * amplitude);
            }
        }
        Scan::Peaks
    }

    /// Adds the peaks of one frame to a [`TuningEstimate`].
    ///
    /// A frame with no pitch adds nothing, and one with a NaN or an infinity resets the estimate.
    ///
    /// See [`TuningEstimate`](TuningEstimate#examples) for an example.
    ///
    /// # Errors
    ///
    /// Returns [`GridError::Width`] if `magnitudes` does not have the folder's number of bins.
    pub fn observe<F: Real>(
        &self,
        magnitudes: Spectrum<'_, F, Bin>,
        estimate: &mut TuningEstimate,
    ) -> Result<(), GridError> {
        self.check(magnitudes)?;
        if let Scan::NonFinite = self.scan(magnitudes, |f, e| estimate.add(f, e)) {
            estimate.reset();
        }
        Ok(())
    }

    /// Writes the chroma of one frame to `out`.
    ///
    /// `magnitudes` is the size of each frequency in the frame. `tuning` is taken out first; pass
    /// 0, or what a [`TuningEstimate`] reads.
    ///
    /// See [`ChromaFolder`](Self#examples) for an example.
    ///
    /// # Errors
    ///
    /// Returns [`GridError::Width`] if `magnitudes` does not have the folder's number of bins.
    pub fn fold<F: Real>(
        &self,
        magnitudes: Spectrum<'_, F, Bin>,
        tuning: Cents,
        mut out: SpectrumMut<'_, F, PitchClass>,
    ) -> Result<(), GridError> {
        self.check(magnitudes)?;
        let tuning = tuning.to_semitones().get();
        let mut frame = [0.0f64; 12];
        let (min, decay) = (self.config.band_min.get(), self.config.harmonic_decay.get());
        let found = self.scan(magnitudes, |frequency, energy| {
            let mut weight = energy;
            for order in 1..=usize::from(self.config.harmonics.get()) {
                let sub = frequency / order as f64;
                if sub < min {
                    break;
                }
                if let Some(class) = class_of(sub, tuning) {
                    frame[class] += weight;
                }
                weight *= decay;
            }
        });
        let max = frame.iter().copied().fold(0.0f64, f64::max);
        let scale = if matches!(found, Scan::Peaks) && max > 0.0 {
            1.0 / max
        } else {
            0.0
        };
        for (slot, v) in out.as_mut_slice().iter_mut().zip(frame) {
            *slot = F::from_design(v * scale);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
