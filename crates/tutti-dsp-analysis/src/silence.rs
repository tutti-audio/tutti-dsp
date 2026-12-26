use alloc::vec::Vec;

use core::num::NonZeroUsize;

use tutti_units::{FiniteDb, Real, Samples};

/// The reason [`silence_regions`] failed.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum SilenceError {
    /// The signal holds a NaN or an infinity.
    #[error("the signal is not finite at sample {index}")]
    NonFinite {
        /// The first such sample.
        index: usize,
    },
}

/// A stretch of samples that holds sound, from `start` up to but not including `end`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Region {
    /// The first sample of the region.
    pub start: Samples,
    /// The sample after the last one of the region.
    pub end: Samples,
}

/// What counts as silence for [`silence_regions`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SilenceConfig {
    /// The level a sample must reach to count as sound, in decibels below full scale.
    ///
    /// A decibel (dB) measures a ratio of levels: -20 dB is a tenth of full scale.
    pub threshold: FiniteDb,
    /// The shortest stretch of quiet samples that splits two regions.
    ///
    /// 1 splits at every quiet sample.
    pub min_silence: NonZeroUsize,
    /// Samples kept before the first loud sample, so that the start of a note is not cut.
    pub pre_padding: Samples,
    /// Samples kept after the last loud sample, so that a fading note is not cut.
    pub post_padding: Samples,
}

impl SilenceConfig {
    /// Creates a config with no padding.
    ///
    /// # Examples
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use tutti_dsp_analysis::SilenceConfig;
    /// use tutti_units::{FiniteDb, Samples};
    ///
    /// let mut config = SilenceConfig::new(FiniteDb::new(-40.0).unwrap(), NonZeroUsize::new(4_800).unwrap());
    /// assert_eq!(config.pre_padding, Samples::ZERO);
    /// // 10 ms at 48 kHz.
    /// config.pre_padding = Samples::new(480);
    /// ```
    #[must_use]
    pub const fn new(threshold: FiniteDb, min_silence: NonZeroUsize) -> Self {
        Self {
            threshold,
            min_silence,
            pre_padding: Samples::ZERO,
            post_padding: Samples::ZERO,
        }
    }
}

/// Returns the stretches of a signal that hold sound, in order.
///
/// Use it to trim silence or to split a recording into takes. A sample is *loud* when its size
/// reaches the threshold. A quiet stretch shorter than [`min_silence`](SilenceConfig::min_silence),
/// such as where a wave crosses zero, stays inside its region.
///
/// Each region is then widened by the padding, and regions that touch are joined. Padding stops at
/// the ends of the signal. The regions are in order and do not overlap. The signal is one channel;
/// for several, mix them first or combine the results.
///
/// This allocates the list, so run it off the audio thread.
///
/// # Errors
///
/// Returns [`SilenceError::NonFinite`] for the first NaN or infinite sample.
///
/// # Examples
///
/// Two bursts of sound with 100 quiet samples between them:
///
/// ```
/// use core::num::NonZeroUsize;
/// use tutti_dsp_analysis::{SilenceConfig, silence_regions};
/// use tutti_units::FiniteDb;
///
/// let mut signal = [0.0f32; 160];
/// signal[20..30].fill(0.5);
/// signal[130..140].fill(0.5);
/// let config = SilenceConfig::new(FiniteDb::new(-20.0).unwrap(), NonZeroUsize::new(50).unwrap());
/// let regions = silence_regions(&signal, &config)?;
/// assert_eq!(regions.len(), 2);
/// assert_eq!((regions[0].start.get(), regions[0].end.get()), (20, 30));
/// # Ok::<(), tutti_dsp_analysis::SilenceError>(())
/// ```
pub fn silence_regions<F: Real>(
    signal: &[F],
    config: &SilenceConfig,
) -> Result<Vec<Region>, SilenceError> {
    if let Some(index) = crate::finite::first_non_finite(signal) {
        return Err(SilenceError::NonFinite { index });
    }
    let floor = config.threshold.db().to_amplitude().get();
    let min_silence = config.min_silence.get();
    // The runs of loud samples, as `(first loud, one past the last loud)`: a run is cut when the
    // gap to the next loud sample, `at - last - 1` quiet samples, reaches the minimum.
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut open: Option<(usize, usize)> = None;
    for (at, &sample) in signal.iter().enumerate() {
        let magnitude: f64 = sample.into();
        if magnitude.abs() < floor {
            continue;
        }
        open = match open {
            None => Some((at, at)),
            Some((first, last)) if at - last > min_silence => {
                runs.push((first, last + 1));
                Some((at, at))
            }
            Some((first, _)) => Some((first, at)),
        };
    }
    runs.extend(open.map(|(first, last)| (first, last + 1)));

    let mut regions: Vec<Region> = Vec::with_capacity(runs.len());
    for (first, end) in runs {
        let start = Samples::new(first).saturating_sub(config.pre_padding);
        let end = (Samples::new(end) + config.post_padding).min(Samples::new(signal.len()));
        match regions.last_mut() {
            Some(previous) if start <= previous.end => previous.end = previous.end.max(end),
            _ => regions.push(Region { start, end }),
        }
    }
    Ok(regions)
}

#[cfg(test)]
mod tests;
