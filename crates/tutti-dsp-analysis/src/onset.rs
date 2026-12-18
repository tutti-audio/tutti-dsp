//! Onset peak picking over a novelty curve: the peaks above an adaptive threshold, and the
//! suppression of onsets too close together.
//!
//! A novelty curve ([`spectral_flux`](crate::spectral_flux) and its relatives) rises where a note
//! begins. [`pick_onsets`] keeps the local maxima that stand out from the curve's own level: above
//! `mean + k * sigma` of the whole curve, the adaptive threshold of Bello et al., "A Tutorial on
//! Onset Detection in Music Signals", *IEEE Trans. Speech Audio Process.* 13(5), 2005.
//! [`suppress_close_onsets`] then keeps the stronger of two onsets closer than a gap, and
//! [`onset_lag`] is how far after a frame's start the instant a flux peak marks lies.

use alloc::vec::Vec;

use tutti_spectrum::{FrameCount, FrameIndex, Series};
use tutti_units::{Normalized, Real, Samples, Unit};

use crate::finite::first_non_finite;
use crate::local_maxima;

/// How many standard deviations above the mean of a novelty curve a peak must rise to be an
/// onset: finite and at least 0, where 0 keeps every peak above the mean.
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

/// A refusal from [`pick_onsets`].
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum OnsetError {
    /// The curve holds a NaN or an infinity at this frame.
    #[error("the novelty at frame {frame:?} is not finite")]
    NonFinite {
        /// The first frame whose value is not finite.
        frame: FrameIndex,
    },
}

/// A detected onset: the frame of a novelty peak and how strong the peak is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Onset {
    /// The frame of the peak in the novelty curve.
    pub frame: FrameIndex,
    /// The peak's value as a share of the curve's largest value, `1` for the strongest peak.
    pub strength: Normalized,
}

/// The onsets of a novelty curve: its local maxima above `mean + multiplier * sigma`, in
/// ascending frame order.
///
/// `mean` and `sigma` are the mean and the (population) standard deviation of the whole curve, so
/// the threshold follows the curve's own level and spread: a larger `multiplier` rejects more
/// peaks, and `0` keeps every peak above the mean. A peak is a value strictly above the one before
/// and not below the one after, as [`local_maxima`] reads it; the first and the last frame are
/// never peaks, since a peak needs both neighbours. A flat curve, and one of fewer than three
/// frames, has no onsets. The strength is the peak's value over the curve's largest value.
///
/// A causal picker would need the next frame, so an onset is known one frame after it happens;
/// this function reads a finished curve. The curve is read at `f64` whatever its float, and the
/// result is allocated, so it is for the control or offline side, not the audio thread.
///
/// ```
/// use tutti_dsp_analysis::{Sigmas, pick_onsets};
/// use tutti_spectrum::Series;
///
/// let mut novelty = [0.0f64; 40];
/// novelty[5] = 4.0;
/// novelty[25] = 1.0;
/// // mean 0.125, sigma 0.6; the peak of 4 clears mean + 2 sigma, the peak of 1 does not.
/// let onsets = pick_onsets(Series::new(&novelty), Sigmas::new(2.0).unwrap())?;
/// assert_eq!(onsets.len(), 1);
/// assert_eq!(onsets[0].frame.get(), 5);
/// # Ok::<(), tutti_dsp_analysis::OnsetError>(())
/// ```
///
/// # Errors
///
/// [`OnsetError::NonFinite`] naming the first frame of the curve that is NaN or infinite.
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

/// Drops onsets closer together than `min_gap`, keeping the stronger of a close pair (the earlier
/// on equal strengths).
///
/// One pass: each onset is compared with the last one kept and either replaces it (when stronger),
/// is dropped, or is kept after it. The gap is a distance, so an unsorted list is compared
/// correctly; [`pick_onsets`] returns ascending frames. A gap of 0 or 1 frame drops nothing.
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

/// How far after the start of its frame the instant a spectral-flux peak marks lies:
/// `3 * window / 4 - hop / 2`, for frames of `window` samples taken every `hop`.
///
/// Flux is the rise in the Hann-weighted magnitude from one frame to the next. An onset at `p`
/// into a frame was at `p + hop` into the one before, so the rise is `w(p) - w(p + hop)`, about
/// `-hop * w'(p + hop / 2)`; the Hann slope `w'(p) = sin(2 pi p / window) * pi / window` falls
/// fastest at `3 * window / 4`, which puts the onset at `3 * window / 4 - hop / 2` into the frame
/// of the peak, to within half a hop on the frame grid. For `hop = window / 2` that is
/// `window / 2`. A frame starting at `frame * hop` therefore marks an onset near
/// `frame * hop + onset_lag(window, hop)`.
///
/// ```
/// use tutti_dsp_analysis::onset_lag;
/// use tutti_units::Samples;
///
/// assert_eq!(onset_lag(Samples::new(2048), Samples::new(512)), Samples::new(1280));
/// ```
#[must_use]
pub fn onset_lag(window: Samples, hop: Samples) -> Samples {
    (window * 3 / 4).saturating_sub(hop / 2)
}

#[cfg(test)]
mod tests;
