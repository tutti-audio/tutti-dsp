use tutti_dsp_analysis::{local_maxima, parabolic_peak};
use tutti_music::Note;
use tutti_spectrum::{Bin, ColumnCount, GridError, PitchClass, Spectrum, SpectrumMut};
use tutti_units::{Amplitude, Cents, Db, Hz, PositiveHz, Real, Semitones, Unit};

/// The smallest positive magnitude, standing in for an empty neighbour bin before its logarithm
/// is taken.
const TINY: f64 = 1e-30;

/// How many partials a peak may be, itself included: `1..=16`. 1 folds a peak to its own class
/// only.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(min = 1, max = 16))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct HarmonicCount(u8);

/// The weight of a subharmonic per order past the first: `0.01..=1`, 0.6 by default.
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.01, max = 1.0, neutral = 0.6))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct HarmonicDecay(f64);

/// How far under a frame's strongest peak a peak is still counted, in decibels: `-120..=0`, -40
/// by default. A peak a million times under the strongest is below any spectrum's resolution.
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = -120.0, max = 0.0, neutral = -40.0))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct PeakFloor(f64);

impl PeakFloor {
    /// The floor as a level.
    #[must_use]
    pub fn to_db(self) -> Db {
        Db::new(self.0)
    }
}

/// What a [`ChromaFolder`] folds with.
///
/// # Serde
///
/// With the `serde` feature a config saves as its fields, each read back through its own type. The
/// order of the band is checked by [`ChromaFolder::new`], as for a config built by hand.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ChromaConfig {
    /// The lower edge of the band a peak may sit in; also the lowest subharmonic that votes.
    pub band_min: PositiveHz,
    /// The upper edge of the band a peak may sit in.
    pub band_max: PositiveHz,
    /// How many partials a peak may be, itself included.
    pub harmonics: HarmonicCount,
    /// The weight of a subharmonic per order past the first.
    pub harmonic_decay: HarmonicDecay,
    /// Peaks this far under the frame's strongest are ignored.
    pub peak_floor: PeakFloor,
    /// The strongest in-band magnitude below which a frame has no pitch, in the units of the
    /// magnitudes read. The floor is absolute because a relative one would call the rounding
    /// noise of a silent buffer a signal.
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

/// What a [`ChromaFolder`] refuses at construction.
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
    /// The band's upper edge is above the spectrum's last bin.
    #[error("band top {max} is above Nyquist {nyquist}")]
    AboveNyquist {
        /// The upper edge.
        max: Hz,
        /// The frequency of the spectrum's last bin.
        nyquist: Hz,
    },
    /// The band holds fewer than three bins, so no bin has both neighbours to interpolate with.
    #[error("the band holds no peak that has both neighbours inside the spectrum")]
    NarrowBand,
}

/// The circular mean of the distances of peaks from the equal-tempered grid, kept as its two
/// components, so a recording's tuning accumulates over frames.
///
/// A frame with a NaN or an infinity resets the estimate, and the next frame starts it again. The
/// default is an estimate with no evidence: it reads 0 cents.
///
/// A peak `f` is `s = 12 log2(f / 440)` semitones from A4; its distance from the nearest
/// equal-tempered pitch is `s - round(s)`. The tuning is the energy-weighted circular mean of
/// that distance (a full turn per semitone), in [`Cents`] within `-50..=50`: a recording that
/// sits 30 cents sharp reads +30, and folding subtracts it, so its notes land on their own
/// classes. A `TuningEstimate` accumulates it over frames. A peak is folded to the nearest
/// class: a signal tuned near a quarter tone is ambiguous, whatever the estimate.
///
/// The partials of a harmonic tone are not all on the grid: the third sits 2 cents sharp of an
/// equal-tempered fifth, the fifth 14 cents flat of a major third, so the estimate of a tone rich
/// in partials is a few cents off, which only matters near the quarter-tone ambiguity.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TuningEstimate {
    cos: f64,
    sin: f64,
}

impl TuningEstimate {
    /// Forgets the peaks seen.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// The tuning, within `-50..=50` cents; 0 with no peak seen.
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

/// Folds one magnitude spectrum into the twelve pitch classes: the [`ChromaConfig`] checked
/// against the spectrum's width and the width of a bin, once.
///
/// The chroma is the energy of a magnitude spectrum folded into the twelve pitch classes. This
/// follows the harmonic pitch class profile of E. Gomez and P. Herrera, "Estimating the
/// tonality of polyphonic audio files: cognitive versus machine learning modelling strategies",
/// *ISMIR* 2004, Sec. 3: the magnitudes of the spectral peaks within a frequency band are summed
/// into the twelve pitch classes, a tuning is taken into account, and the vector is normalized in
/// each frame. The rest of this description is this crate's own choice, not the paper's: the
/// pitch class of a peak is not weighted over neighbouring classes, the peak positions and the
/// subharmonic votes below are this crate's. The local maxima of the magnitude spectrum inside a
/// band are placed to a fraction of a bin by parabolic
/// interpolation of the log magnitude, and each peak's energy (its squared amplitude) is added to
/// the pitch class of its frequency and of its subharmonics `f/2 .. f/n`, each weighted by the
/// decay to the power of its order less one. A peak thereby also votes for the notes it may be a
/// partial of. A subharmonic below the band's lower edge is not a candidate fundamental and does
/// not vote.
///
/// A frame is divided by its largest column, so each column reads `0..=1` with a maximum of
/// exactly 1. A frame whose strongest in-band peak is under the [`silence`](ChromaConfig::silence)
/// floor, or that holds a NaN or an infinity, has no pitch and reads all zero, never NaN. Within
/// a frame, a peak under [`peak_floor`](ChromaConfig::peak_floor) of the strongest is ignored,
/// which keeps window sidelobes out of the profile. The tuning a peak is folded by is that of a
/// [`TuningEstimate`].
///
/// It owns no buffer: [`fold`](Self::fold) and [`observe`](Self::observe) read a frame and write
/// into the caller's, so they allocate nothing and run on the audio thread.
///
/// # Examples
///
/// A tone at 330 Hz, with a subharmonic at 110 Hz (A) that votes at `0.6^2`:
///
/// ```
/// use tutti_dsp_tonal::{ChromaConfig, ChromaFolder};
/// use tutti_spectrum::{Bin, ColumnCount, PitchClass, Spectrum, SpectrumMut};
/// use tutti_dsp_tonal::HarmonicCount;
/// use tutti_units::{Cents, PositiveHz};
///
/// let config = ChromaConfig {
///     harmonics: HarmonicCount::new(3).unwrap(),
///     ..ChromaConfig::default()
/// };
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
/// assert!((chroma[9] - 0.36 / 1.6).abs() < 1e-12); // A: the third subharmonic
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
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
    /// A folder for spectra of `bins` bins, `bin_width` apart, with bin `k` at `k * bin_width`.
    ///
    /// # Errors
    ///
    /// [`ChromaError::EmptyBand`] when `band_min` is not below `band_max`,
    /// [`ChromaError::AboveNyquist`] when the band's top is above the last bin, and
    /// [`ChromaError::NarrowBand`] when no bin of the band has both neighbours.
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

    /// The configuration folded with.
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
        let floor = top * self.config.peak_floor.to_db().to_amplitude().get();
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

    /// Adds the peaks of `magnitudes` to `estimate`.
    ///
    /// A frame with no pitch adds nothing. A frame with a NaN or an infinity resets `estimate`.
    ///
    /// # Errors
    ///
    /// [`GridError::Width`] when `magnitudes` is not the width the folder was built for.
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

    /// Writes the chroma of `magnitudes` into `out`, folded with `tuning` taken out, each column
    /// in `0..=1` and the largest exactly 1; all zero for a frame with no pitch or with a NaN or
    /// an infinity.
    ///
    /// # Errors
    ///
    /// [`GridError::Width`] when `magnitudes` is not the width the folder was built for.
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
