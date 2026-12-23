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

/// Which of the two signals of [`align`] an error names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AlignInput {
    /// The signal the take is compared with.
    Reference,
    /// The signal whose delay is measured.
    Take,
}

/// A refusal from [`align`].
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum AlignError {
    /// A signal has no samples.
    #[error("the {0:?} signal is empty")]
    Empty(AlignInput),
    /// A signal holds a NaN or an infinity at this sample.
    #[error("the {input:?} signal is not finite at sample {index}")]
    NonFinite {
        /// The signal.
        input: AlignInput,
        /// The first sample that is NaN or infinite.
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
    /// The band's start is above its end.
    #[error("the band's start {start} is above its end {end}")]
    InvertedBand {
        /// The band's lower edge.
        start: Hz,
        /// The band's upper edge.
        end: Hz,
    },
    /// There is nothing to correlate: a silent signal, or a band that holds no spectrum bin.
    #[error("no in-band bin carries energy")]
    NoSignal,
    /// The correlator refused its sizes.
    #[error(transparent)]
    Correlator(#[from] CorrelatorError),
    /// The lags did not fit the correlation.
    #[error(transparent)]
    Lags(#[from] LagViewError),
}

/// What [`align`] searches and weights.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AlignConfig {
    /// Lags `-max_lag..=max_lag` are searched, clamped to the overlap of the two signals.
    pub max_lag: Samples,
    /// Only bins inside the band are weighted; the rest are left out of the correlation: a band
    /// where both signals carry the same source, away from the rumble or hiss that does not. A
    /// band that starts above 0 Hz leaves the DC bin out. [`align`] refuses a band whose start is above its end or whose top exceeds half the sample rate.
    pub band: Option<RangeInclusive<NonNegativeHz>>,
}

impl AlignConfig {
    /// Search lags `-max_lag..=max_lag` over the whole spectrum.
    #[must_use]
    pub const fn new(max_lag: Samples) -> Self {
        Self {
            max_lag,
            band: None,
        }
    }
}

/// Where a take sits against its reference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Alignment {
    /// The whole-sample lag: positive means the take is a **delayed** copy of the reference, so
    /// shifting it earlier by this much aligns it. Signed, where [`Samples`] is a count.
    pub lag: isize,
    /// The sub-sample correction to [`lag`](Self::lag), in samples, within `-0.5..=0.5`: the
    /// vertex of a parabola through the peak and its two neighbours; zero when a neighbour is
    /// outside the overlap or the three do not bend down.
    pub offset: f64,
    /// How distinct the peak is: `1 - second / peak`, where `second` is the strongest value in the
    /// search window outside the peak's own lobe (the run around it that stays above half its
    /// height, down to the next local minimum). A reading of how clearly one lag wins, not a
    /// probability: near one for a sharp peak over a quiet floor, near zero for unrelated
    /// signals, and zero when the window holds no competitor (a bound of zero, or a lobe that
    /// fills it).
    pub confidence: Normalized,
}

impl Alignment {
    /// The delay in samples, `lag + offset`, summed in `f64` so a long lag keeps its sub-sample
    /// offset.
    #[must_use]
    pub fn delay_samples(&self) -> f64 {
        self.lag as f64 + self.offset
    }

    /// The delay in seconds at `rate`.
    #[must_use]
    pub fn delay(&self, rate: SampleRate) -> Seconds {
        Seconds::new(self.delay_samples() / rate.get())
    }
}

/// Finds how late `take` is against `reference`, by GCC-PHAT (Knapp and Carter, 1976), with signals
/// sampled at `rate`.
///
/// The method is the generalized cross-correlation with the phase transform (C. H. Knapp and
/// G. C. Carter, "The generalized correlation method for estimation of time delay", *IEEE Trans.
/// Acoust. Speech Signal Process.* 24(4), 320-327, 1976): the cross-spectrum `A * conj(B)` of the
/// two signals is divided by its own magnitude before the inverse transform, so every frequency
/// counts equally and only the phase, which carries the delay, is left. The phase of a pure delay
/// `d` is `e^{-j w d}`, so the result is a unit impulse at `d`. Plain cross-correlation weights
/// bins by their energy, so a loud hum or a strongly coloured source smears or displaces the
/// peak; the phase transform leaves a sharp one.
///
/// The weighting whitens across about 40 dB of per-input dynamic range below the strongest
/// in-band bin; bins under that are damped, not boosted. A hum stronger than that over the rest of
/// the spectrum belongs outside a band.
///
/// Both signals are zero-padded to a power of two that holds the whole linear correlation, and
/// the lags `-max_lag..=max_lag` of `config` are searched, clamped to the overlap. The sub-sample
/// [`Alignment::offset`] is a parabolic fit: on a signal that fills the band (about one partial
/// for every few bins of the spectrum, as noise or dense music does) it is good to about a tenth
/// of a sample, and it degrades as the signal narrows or noise rises. A few exact tones do not
/// fill it: the phase transform whitens their truncation leakage to the same weight as the tones,
/// and the leakage does not move with the delay; plain [`Correlator::correlate`] is the tool for
/// tonal material.
///
/// It allocates the padded signals, the spectra and the correlation on every call, so it is for
/// the control or offline side, not the audio thread.
///
/// ```
/// use tutti_dsp_analysis::{AlignConfig, align};
/// use tutti_units::{SampleRate, Samples};
///
/// // A reference of a few samples and a take 3 samples late.
/// let reference = [0.0f64, 1.0, -2.0, 0.5, 1.5, -1.0, 0.25, 0.0];
/// let mut take = [0.0f64; 11];
/// take[3..].copy_from_slice(&reference);
/// let config = AlignConfig::new(Samples::new(6));
/// let found = align(&reference, &take, SampleRate::HZ_48000, &config)?;
/// assert_eq!(found.lag, 3);
/// # Ok::<(), tutti_dsp_analysis::AlignError>(())
/// ```
///
/// # Errors
///
/// [`AlignError::InvertedBand`] when the band's start is above its end;
/// [`AlignError::AboveNyquist`] when the band's top exceeds half `rate`; [`AlignError::Empty`]
/// when a signal has no samples; [`AlignError::NonFinite`] naming the first NaN or infinite sample
/// (the reference is read first); [`AlignError::NoSignal`] when there is nothing to correlate: a
/// silent input, or a band that holds no spectrum bin.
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
