use alloc::vec::Vec;

use tutti_spectrum::{FrameCount, FrameIndex, Series};
use tutti_units::{Normalized, Real, Samples, Unit};

use crate::finite::first_non_finite;
use crate::local_maxima;

/// How far a peak must stand above the average to be an onset, in standard deviations.
///
/// 0 keeps every peak above the mean, and a larger value keeps fewer. It must be finite and at
/// least 0.
///
/// # Examples
///
/// ```
/// use tutti_dsp_analysis::Sigmas;
///
/// assert_eq!(Sigmas::new(2.0).map(Sigmas::get), Some(2.0));
/// assert_eq!(Sigmas::new(-0.5), None);
/// assert_eq!(Sigmas::new(f64::NAN), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.0, max = f64::MAX, neutral = 0.0))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct Sigmas(f64);

/// The reason [`pick_onsets`] failed.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum OnsetError {
    /// The curve holds a NaN or an infinity.
    #[error("the novelty at frame {frame:?} is not finite")]
    NonFinite {
        /// The first frame whose value is not finite.
        frame: FrameIndex,
    },
}

/// The start of a note or a hit, as found in a novelty curve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Onset {
    /// The frame of the peak.
    pub frame: FrameIndex,
    /// The peak's height as a share of the curve's largest value, so the strongest is 1.
    pub strength: Normalized,
}

/// Returns the onsets of a novelty curve, in order: the peaks that stand out.
///
/// An *onset* is where a note or a hit starts. A novelty curve, made with
/// [`spectral_flux`](crate::spectral_flux) or one of its relatives, has a peak there.
///
/// A peak counts if it is above `mean + multiplier * sigma`, the mean and (population) standard
/// deviation of the whole curve (Bello et al., "A Tutorial on Onset Detection in Music Signals",
/// *IEEE Trans. Speech Audio Process.* 13(5), 2005). A peak is above the value before and not below
/// the value after, so the first and last frames are never peaks.
///
/// A flat curve, or one shorter than three frames, has none. The whole curve must be there, so this
/// is not for live use. It allocates the result.
///
/// Use [`suppress_close_onsets`] to drop double hits, and [`onset_lag`] to turn a frame into a
/// time.
///
/// # Errors
///
/// Returns [`OnsetError::NonFinite`] for the first NaN or infinite value.
///
/// # Examples
///
/// A tall peak and a small one. Only the tall one stands two standard deviations above the mean:
///
/// ```
/// use tutti_dsp_analysis::{Sigmas, pick_onsets};
/// use tutti_spectrum::Series;
///
/// let mut novelty = [0.0f64; 40];
/// novelty[5] = 4.0;
/// novelty[25] = 1.0;
/// // The mean is 0.125 and the standard deviation 0.64.
/// let onsets = pick_onsets(Series::new(&novelty), Sigmas::new(2.0).unwrap())?;
/// assert_eq!(onsets.len(), 1);
/// assert_eq!(onsets[0].frame.get(), 5);
/// # Ok::<(), tutti_dsp_analysis::OnsetError>(())
/// ```
pub fn pick_onsets<F: Real>(
    novelty: Series<'_, F>,
    multiplier: Sigmas,
) -> Result<Vec<Onset>, OnsetError> {
    let curve = novelty.as_slice();
    if let Some(at) = first_non_finite(curve) {
        return Err(OnsetError::NonFinite {
            frame: FrameIndex::new(at),
        });
    }
    if curve.len() < 3 {
        return Ok(Vec::new());
    }
    let value = |i: usize| -> f64 { curve[i].into() };
    let count = curve.len() as f64;
    let max = (0..curve.len()).map(value).fold(0.0f64, f64::max);
    let mean = (0..curve.len()).map(value).sum::<f64>() / count;
    // Two passes: the squared deviations stay small at any level, where `mean(x^2) - mean^2`
    // cancels at a large one.
    let variance = (0..curve.len())
        .map(|i| {
            let d = value(i) - mean;
            d * d
        })
        .sum::<f64>()
        / count;
    let threshold = mean + multiplier.get() * Real::sqrt(variance);
    Ok(local_maxima(curve, 1..curve.len() - 1)
        .filter(|&i| value(i) > threshold)
        .map(|i| Onset {
            frame: FrameIndex::new(i),
            strength: Normalized::clamped(if max > 0.0 { value(i) / max } else { 0.0 }),
        })
        .collect())
}

/// Removes onsets that are closer than `min_gap` frames, keeping the stronger of each pair.
///
/// Of two equally strong ones the earlier stays. Each onset is compared with the last one kept. A
/// gap of 0 or 1 removes nothing.
///
/// # Examples
///
/// ```
/// use tutti_dsp_analysis::{Onset, suppress_close_onsets};
/// use tutti_spectrum::{FrameCount, FrameIndex};
/// use tutti_units::Normalized;
///
/// let onset = |frame, strength| Onset {
///     frame: FrameIndex::new(frame),
///     strength: Normalized::new(strength).unwrap(),
/// };
/// let mut onsets = vec![onset(10, 0.5), onset(12, 0.9), onset(30, 0.2)];
/// suppress_close_onsets(FrameCount::new(5), &mut onsets);
/// assert_eq!(onsets, [onset(12, 0.9), onset(30, 0.2)]);
/// ```
pub fn suppress_close_onsets(min_gap: FrameCount, onsets: &mut Vec<Onset>) {
    if onsets.len() < 2 {
        return;
    }
    // `onsets[..kept]` is the result so far and `onsets[kept - 1]` the last one kept.
    let mut kept = 1;
    for i in 1..onsets.len() {
        let next = onsets[i];
        let last = onsets[kept - 1];
        let close = next.frame.get().abs_diff(last.frame.get()) < min_gap.get();
        if !close {
            onsets[kept] = next;
            kept += 1;
        } else if next.strength.get() > last.strength.get() {
            onsets[kept - 1] = next;
        }
    }
    onsets.truncate(kept);
}

/// Returns how many samples into its frame an onset found by
/// [`spectral_flux`](crate::spectral_flux) lies.
///
/// `window` is the length of each frame and `hop` the distance from one frame to the next, in
/// samples. An onset in frame `frame` is near sample `frame * hop + onset_lag(window, hop)`.
///
/// The result is `3 * window / 4 - hop / 2`, right to within half a hop for frames weighted by a
/// Hann window.
///
/// # Examples
///
/// ```
/// use tutti_dsp_analysis::onset_lag;
/// use tutti_units::Samples;
///
/// assert_eq!(onset_lag(Samples::new(2048), Samples::new(512)), Samples::new(1280));
/// ```
#[must_use]
pub fn onset_lag(window: Samples, hop: Samples) -> Samples {
    // Flux is the rise of the Hann-weighted magnitude from one frame to the next. An onset at `p`
    // into a frame was at `p + hop` into the one before, so the rise is `w(p) - w(p + hop)`,
    // about `-hop * w'(p + hop / 2)`. The Hann slope `w'(p) = sin(2 pi p / window) * pi / window`
    // falls fastest at `3 * window / 4`, so the peak's frame holds the onset at
    // `p = 3 * window / 4 - hop / 2`.
    (window * 3 / 4).saturating_sub(hop / 2)
}

#[cfg(test)]
mod tests;
