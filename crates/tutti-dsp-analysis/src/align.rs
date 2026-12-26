use alloc::vec;
use alloc::vec::Vec;
use core::ops::RangeInclusive;

use tutti_spectrum::{Bin, Complex, FftFloat, SpectrumMut, magnitude};
use tutti_units::{Hz, NonNegativeHz, Normalized, SampleRate, Samples, Seconds};

use crate::finite::first_non_finite;
use crate::{Correlator, CorrelatorError, LagView, LagViewError, parabolic_peak};

/// A bin whose cross-spectrum magnitude is below this fraction of the strongest in-band bin is
/// damped rather than boosted to unit magnitude. Relative, so the weighting does not depend on the
/// inputs' level. The magnitude is a product of two amplitudes, so this is a ratio of
/// `sqrt(1e-4)`, 40 dB, per input. Lower, and the spectral leakage of a truncated sinusoid (about
/// 50 dB down) is whitened into the result and biases the sub-sample lag; higher, and a hum 40 dB
/// over the rest reduces the weighting to plain correlation.
const PHAT_FLOOR: f64 = 1e-4;

/// The share of the peak below which the peak's lobe is taken to have ended.
const LOBE_FRACTION: f64 = 0.5;

/// Which signal of [`align`] an error is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AlignInput {
    /// The signal the other is compared with.
    Reference,
    /// The signal whose delay is measured.
    Take,
}

/// The reason [`align`] failed.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum AlignError {
    /// A signal has no samples.
    #[error("the {0:?} signal is empty")]
    Empty(AlignInput),
    /// A signal holds a NaN or an infinity.
    #[error("the {input:?} signal is not finite at sample {index}")]
    NonFinite {
        /// The signal.
        input: AlignInput,
        /// The first such sample.
        index: usize,
    },
    /// The band reaches past half the sample rate.
    #[error("the band's top {top} is above the Nyquist frequency {nyquist}")]
    AboveNyquist {
        /// The band's upper edge.
        top: Hz,
        /// Half the sample rate.
        nyquist: Hz,
    },
    /// The band starts above its end.
    #[error("the band's start {start} is above its end {end}")]
    InvertedBand {
        /// The band's lower edge.
        start: Hz,
        /// The band's upper edge.
        end: Hz,
    },
    /// There is nothing to compare: a silent signal, or a band with no bin in it.
    #[error("no in-band bin carries energy")]
    NoSignal,
    /// The correlator refused its sizes.
    #[error(transparent)]
    Correlator(#[from] CorrelatorError),
    /// The lags did not fit the correlation.
    #[error(transparent)]
    Lags(#[from] LagViewError),
}

/// Where [`align`] looks for the delay.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AlignConfig {
    /// The longest delay searched for, either way, up to the overlap of the two signals.
    pub max_lag: Samples,
    /// The frequencies to compare, or `None` for all of them.
    ///
    /// Choose a band where both recordings carry the same sound, away from rumble or hiss. A band
    /// that starts above 0 Hz leaves out the 0 Hz bin.
    pub band: Option<RangeInclusive<NonNegativeHz>>,
}

impl AlignConfig {
    /// Creates a config that searches up to `max_lag` either way, over all frequencies.
    ///
    /// # Examples
    ///
    /// Listening only between 100 Hz and 8 kHz:
    ///
    /// ```
    /// use tutti_dsp_analysis::AlignConfig;
    /// use tutti_units::{NonNegativeHz, Samples};
    ///
    /// let mut config = AlignConfig::new(Samples::new(4_800));
    /// config.band = Some(NonNegativeHz::new(100.0).unwrap()..=NonNegativeHz::new(8_000.0).unwrap());
    /// ```
    #[must_use]
    pub const fn new(max_lag: Samples) -> Self {
        Self {
            max_lag,
            band: None,
        }
    }
}

/// How late a take is against its reference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Alignment {
    /// The delay in whole samples. Positive means the take is late, so move it that much earlier.
    pub lag: isize,
    /// The fraction of a sample to add to [`lag`](Self::lag), from -0.5 to 0.5.
    ///
    /// It is a parabolic fit, and 0 where a neighbour is outside the overlap or the three do not
    /// bend downwards.
    pub offset: f64,
    /// How clearly one delay wins over the others, from 0 to 1.
    ///
    /// It is `1 - second / peak`, with `second` the strongest value outside the peak's own lobe.
    /// The lobe is the part around the peak that stays above half its height, down to the next
    /// local minimum. It is near 1 for a sharp peak and near 0 for unrelated signals. It is 0 if
    /// there is no competitor, as for a search of 0 lags or a lobe that fills it. It is not a
    /// probability.
    pub confidence: Normalized,
}

impl Alignment {
    /// Returns the delay in samples, `lag + offset`.
    ///
    /// See [`align`] for an example.
    #[must_use]
    pub fn delay_samples(&self) -> f64 {
        self.lag as f64 + self.offset
    }

    /// Returns the delay in seconds at `rate`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_analysis::{AlignConfig, align};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let click = [1.0f64, 0.0, 0.0, 0.0];
    /// let late = [0.0f64, 0.0, 1.0, 0.0];
    /// let found = align(&click, &late, SampleRate::HZ_48000, &AlignConfig::new(Samples::new(3)))?;
    /// assert!((found.delay(SampleRate::HZ_48000).get() - 2.0 / 48_000.0).abs() < 1e-9);
    /// # Ok::<(), tutti_dsp_analysis::AlignError>(())
    /// ```
    #[must_use]
    pub fn delay(&self, rate: SampleRate) -> Seconds {
        Seconds::new(self.delay_samples() / rate.get())
    }
}

/// Finds how late `take` is against `reference`, to lay two recordings of one sound on top of each
/// other.
///
/// Both are one channel, sampled at `rate`. It looks at the timing of every frequency alike, so a
/// loud hum or a strong colour does not pull the answer off.
///
/// This works best on signals that fill the spectrum, such as noise, drums or dense music, where
/// the fraction of a sample is good to about a tenth. For a few steady tones, use plain
/// [`Correlator::correlate`].
///
/// It allocates on every call, so keep it off the audio thread.
///
/// # Errors
///
/// - [`AlignError::InvertedBand`] or [`AlignError::AboveNyquist`] for a band that is backwards or
///   too high.
/// - [`AlignError::Empty`] for a signal with no samples.
/// - [`AlignError::NonFinite`] for the first NaN or infinity, the reference being read first.
/// - [`AlignError::NoSignal`] for a silent input, or a band with no bin in it.
///
/// # Examples
///
/// A take 3 samples late:
///
/// ```
/// use tutti_dsp_analysis::{AlignConfig, align};
/// use tutti_units::{SampleRate, Samples};
///
/// let reference = [0.0f64, 1.0, -2.0, 0.5, 1.5, -1.0, 0.25, 0.0];
/// let mut take = [0.0f64; 11];
/// take[3..].copy_from_slice(&reference);
/// let config = AlignConfig::new(Samples::new(6));
/// let found = align(&reference, &take, SampleRate::HZ_48000, &config)?;
/// assert_eq!(found.lag, 3);
/// assert!((found.delay_samples() - 3.0).abs() < 0.1);
/// # Ok::<(), tutti_dsp_analysis::AlignError>(())
/// ```
///
/// # Algorithm
///
/// The generalized cross-correlation with the phase transform, GCC-PHAT (C. H. Knapp and G. C.
/// Carter, *IEEE Trans. Acoust. Speech Signal Process.* 24(4), 1976). The cross-spectrum
/// `A * conj(B)` is divided by its own magnitude, which leaves the phase, so a pure delay becomes a
/// single spike.
///
/// Bins more than about 40 dB per input below the strongest in the band are damped rather than
/// boosted. A hum stronger than that over everything else belongs outside the band.
///
/// Both signals are padded to a power of two that holds the whole correlation. The fraction of a
/// sample is a parabolic fit. It degrades as the signal narrows or noise rises: on exact tones, the
/// leakage from cutting them off is whitened as strongly as the tones, and it does not move with
/// the delay.
pub fn align<F: FftFloat>(
    reference: &[F],
    take: &[F],
    rate: SampleRate,
    config: &AlignConfig,
) -> Result<Alignment, AlignError> {
    let circular = phase_transform_correlation(reference, take, rate, config.band.as_ref())?;
    // The take is `a` and the reference `b`: a positive lag is a take delayed against it.
    let lags = LagView::new(
        &circular,
        Samples::new(reference.len() - 1),
        Samples::new(take.len() - 1),
    )?;
    // Two non-empty signals overlap at lag 0, so the window is never empty; a window of only NaNs
    // is a spectrum that was not finite, which the weighting would have left no energy in.
    let peak = lags
        .peak_within(config.max_lag)
        .ok_or(AlignError::NoSignal)?;
    let (below, mid, above) = (
        lags.get(peak.lag - 1),
        lags.get(peak.lag),
        lags.get(peak.lag + 1),
    );
    let offset = match (below, mid, above) {
        (Some(l), Some(c), Some(r)) => parabolic_peak(l, c, r).offset.into(),
        _ => 0.0,
    };
    let value = |lag: isize| lags.get(lag).map_or(f64::NEG_INFINITY, Into::into);
    Ok(Alignment {
        lag: peak.lag,
        offset,
        confidence: distinctness(
            value,
            peak.lag,
            peak.value.into(),
            lags.window(config.max_lag),
        ),
    })
}

/// The GCC-PHAT correlation of `take` against `reference` as the circular result of a correlator
/// large enough to hold every lag: `out[k mod size]` for lag `k`.
fn phase_transform_correlation<F: FftFloat>(
    reference: &[F],
    take: &[F],
    rate: SampleRate,
    band: Option<&RangeInclusive<NonNegativeHz>>,
) -> Result<Vec<F>, AlignError> {
    if let Some(band) = band {
        if band.start() > band.end() {
            return Err(AlignError::InvertedBand {
                start: band.start().hz(),
                end: band.end().hz(),
            });
        }
        let nyquist = Hz::new(rate.get() / 2.0);
        if band.end().hz() > nyquist {
            return Err(AlignError::AboveNyquist {
                top: band.end().hz(),
                nyquist,
            });
        }
    }
    for (input, signal) in [(AlignInput::Reference, reference), (AlignInput::Take, take)] {
        if signal.is_empty() {
            return Err(AlignError::Empty(input));
        }
        if let Some(index) = first_non_finite(signal) {
            return Err(AlignError::NonFinite { input, index });
        }
    }
    // At least 2: a one-point real transform has no distinct Nyquist bin.
    let size = (reference.len() + take.len() - 1)
        .next_power_of_two()
        .max(2);
    let mut correlator = Correlator::<F>::new(size)?;
    let mut circular = vec![F::ZERO; size];
    let mut signal = false;
    correlator.correlate_weighted(take, reference, &mut circular, |bins| {
        signal = phase_transform(bins, band, rate);
    })?;
    if signal {
        Ok(circular)
    } else {
        Err(AlignError::NoSignal)
    }
}

/// Whitens the in-band bins and zeroes the rest; `false` when no in-band bin carries energy.
///
/// Each in-band bin is divided by `|bin| + floor`, `floor` being [`PHAT_FLOOR`] of the strongest
/// **in-band** bin: out-of-band energy (a hum below the band) does not set the level. Bins more
/// than `PHAT_FLOOR` below the strongest are damped rather than boosted, so the whitening spans
/// the source's dynamic range down to that level.
fn phase_transform<F: FftFloat>(
    mut bins: SpectrumMut<'_, Complex<F>, Bin>,
    band: Option<&RangeInclusive<NonNegativeHz>>,
    rate: SampleRate,
) -> bool {
    // `bins` holds `size / 2 + 1` bins of a `size`-point transform.
    let size = (bins.len().get().saturating_sub(1) * 2).max(1);
    let in_band = |k: usize| {
        band.is_none_or(|b| {
            let hz = k as f64 * rate.get() / size as f64;
            hz >= b.start().get() && hz <= b.end().get()
        })
    };
    let strongest = bins
        .as_spectrum()
        .iter()
        .enumerate()
        .filter(|&(k, _)| in_band(k))
        .map(|(_, &b)| magnitude(b))
        .fold(0.0f64, f64::max);
    if strongest <= 0.0 {
        bins.fill(Complex::new(F::ZERO, F::ZERO));
        return false;
    }
    let floor = strongest * PHAT_FLOOR;
    for (k, bin) in bins.iter_mut().enumerate() {
        *bin = if in_band(k) {
            let divisor = F::from_design(magnitude(*bin) + floor);
            Complex::new(bin.re / divisor, bin.im / divisor)
        } else {
            Complex::new(F::ZERO, F::ZERO)
        };
    }
    true
}

/// `1 - second / peak` for the strongest value in `lo..=hi` outside the peak's own lobe; zero when
/// the window has no such competitor.
///
/// The lobe runs outward from `lag` while values stay at or above [`LOBE_FRACTION`] of the peak
/// (so ripple or an exact tie at the top stays inside), then on down to the next local minimum.
fn distinctness(
    value: impl Fn(isize) -> f64,
    lag: isize,
    peak: f64,
    (lo, hi): (isize, isize),
) -> Normalized {
    // A peak that is not above zero is no peak, and a NaN fails this too.
    if peak.is_nan() || peak <= 0.0 {
        return Normalized::clamped(0.0);
    }
    let edge = |step: isize, limit: isize| {
        let mut at = lag;
        while at != limit && value(at + step) >= LOBE_FRACTION * peak {
            at += step;
        }
        while at != limit && value(at + step) < value(at) {
            at += step;
        }
        at
    };
    let (left, right) = (edge(-1, lo), edge(1, hi));
    (lo..left)
        .chain(right + 1..=hi)
        .map(value)
        .reduce(f64::max)
        .map_or(Normalized::clamped(0.0), |second| {
            Normalized::clamped(1.0 - second / peak)
        })
}

#[cfg(test)]
mod tests;
