//! Silence regions: the stretches of a signal that hold sound, found by a threshold scan.
//!
//! A sample is *loud* when its magnitude reaches the threshold. A run of quiet samples at least
//! `min_silence` long cuts the signal in two; a shorter run (a sine's zero crossings, a drum's
//! decay dipping under the line) stays inside its region. Each region is then widened by the
//! padding, and regions that touch after widening are joined.

use alloc::vec::Vec;

use core::num::NonZeroUsize;

use tutti_units::{Db, Real, Samples, Unit};

/// A level in dB that is a number: finite, so a threshold is never NaN or an infinity.
///
/// ```
/// use tutti_dsp_analysis::FiniteDb;
///
/// assert_eq!(FiniteDb::new(-20.0).map(FiniteDb::get), Some(-20.0));
/// assert_eq!(FiniteDb::new(f64::NAN), None);
/// assert_eq!(FiniteDb::new(f64::NEG_INFINITY), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(what = "finite", valid = |raw| raw.is_finite()))]
pub struct FiniteDb(f64);

impl FiniteDb {
    /// The level as a [`Db`].
    #[must_use]
    pub fn db(self) -> Db {
        Db::new(self.get())
    }
}

/// A refusal from [`silence_regions`].
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum SilenceError {
    /// The signal holds a NaN or an infinity at this sample.
    #[error("the signal is not finite at sample {index}")]
    NonFinite {
        /// The first sample that is NaN or infinite.
        index: usize,
    },
}

/// A half-open span of samples, `start..end`, that holds sound.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Region {
    /// The first sample of the region.
    pub start: Samples,
    /// One past the last sample of the region; at least `start`.
    pub end: Samples,
}

/// What [`silence_regions`] scans for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SilenceConfig {
    /// The level a sample's magnitude must reach to be loud, in dB of full scale.
    pub threshold: FiniteDb,
    /// The shortest run of quiet samples that cuts the signal; 1 is a cut at every quiet sample.
    pub min_silence: NonZeroUsize,
    /// The samples kept before the first loud sample of a region, so an attack is not clipped.
    pub pre_padding: Samples,
    /// The samples kept after the last loud sample of a region, so a tail is not clipped.
    pub post_padding: Samples,
}

impl SilenceConfig {
    /// A threshold and the shortest run of quiet samples that cuts the signal, with no padding.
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

/// The regions of `signal` that hold sound, ascending and disjoint, widened by the padding of
/// `config` and clamped to the signal.
///
/// A sample is loud when its magnitude is at least the threshold's amplitude, so a signal that
/// never reaches it has no regions, and one that always does has one region of the whole signal.
/// The signal is one channel: fold a multichannel one first, or take the union of the channels'
/// results. It allocates the list of regions, so it is for the control or offline side, not the
/// audio thread.
///
/// ```
/// use core::num::NonZeroUsize;
/// use tutti_dsp_analysis::{FiniteDb, SilenceConfig, silence_regions};
///
/// // Two bursts of sound, 100 quiet samples apart, in a signal of 160.
/// let mut signal = [0.0f32; 160];
/// signal[20..30].fill(0.5);
/// signal[130..140].fill(0.5);
/// let config = SilenceConfig::new(FiniteDb::new(-20.0).unwrap(), NonZeroUsize::new(50).unwrap());
/// let regions = silence_regions(&signal, &config)?;
/// assert_eq!(regions.len(), 2);
/// assert_eq!((regions[0].start.get(), regions[0].end.get()), (20, 30));
/// # Ok::<(), tutti_dsp_analysis::SilenceError>(())
/// ```
///
/// # Errors
///
/// [`SilenceError::NonFinite`] naming the first NaN or infinite sample.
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
