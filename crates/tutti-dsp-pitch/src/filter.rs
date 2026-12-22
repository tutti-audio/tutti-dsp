use tutti_dsp_analysis::median;
use tutti_spectrum::{FrameCount, Series};
use tutti_units::{Hz, Normalized, Real};

use crate::PitchReading;

/// The widest step between frames a melodic line plausibly takes, the natural log of a major third,
/// `ln 2^(1/3)`.
const MAJOR_THIRD_LN: f64 = core::f64::consts::LN_2 / 3.0;

/// The frequency a reading counts as in a median: an unvoiced frame is 0 Hz, so a run of unvoiced
/// frames outvotes a lone voiced one and the reverse.
fn median_key(reading: PitchReading) -> f64 {
    reading.frequency().map_or(0.0, Hz::get)
}

/// A post-filter of a pitch track, a median filter over `window` frames: each frame takes the
/// reading, of the `2 * (window / 2) + 1` around it, whose frequency is the median of theirs.
/// [`penalize_jumps`] is the other post-filter, the penalty on implausible jumps.
///
/// The reading that has the median frequency is taken whole, so its certainty goes with it; an
/// unvoiced frame counts as 0 Hz. A one-frame octave error in a steady track is a lone outlier of
/// any window of 3 or more and is replaced by its neighbour, and a window of `w` removes an
/// outlier run shorter than `w / 2 + 1` frames. The first and last `window / 2` frames have no full
/// window and are kept. A window of 0 or 1 frame, or one longer than the track, returns the track
/// unchanged (it has no frame with a full window). An even window is one frame wider than it
/// says, to have a middle.
///
/// The count is in frames, not samples. It allocates the track it returns and one buffer for the
/// window, so it is for the control or offline side, not the audio thread.
///
/// ```
/// use tutti_dsp_pitch::{PitchReading, median_filter};
/// use tutti_spectrum::{FrameCount, Series};
/// use tutti_units::{Hz, Normalized};
///
/// let voiced = |hz: f64| PitchReading::Voiced {
///     frequency: Hz::new(hz),
///     certainty: Normalized::new(0.9).unwrap(),
/// };
/// // One frame jumps an octave.
/// let track = [voiced(220.0), voiced(220.0), voiced(440.0), voiced(220.0), voiced(220.0)];
/// let smooth = median_filter(FrameCount::new(3), Series::new(&track));
/// assert_eq!(smooth[2], voiced(220.0));
/// ```
#[must_use]
pub fn median_filter(window: FrameCount, readings: Series<'_, PitchReading>) -> Vec<PitchReading> {
    let track = readings.as_slice();
    let half = window.get() / 2;
    // A frame has a full window only when `2 * half < len`; past that the track is returned,
    // before the window buffer is sized.
    if half >= track.len() - track.len() / 2 {
        return track.to_vec();
    }
    let mut keys = Vec::with_capacity(2 * half + 1);
    (0..track.len())
        .map(|i| {
            if i < half || i + half >= track.len() {
                return track[i];
            }
            let span = &track[i - half..=i + half];
            keys.clear();
            keys.extend(span.iter().map(|&r| median_key(r)));
            // An odd count, so the median is the key of one of the readings.
            let middle = median(&mut keys).unwrap_or(0.0);
            span.iter()
                .copied()
                .find(|&r| median_key(r) == middle)
                .unwrap_or(track[i])
        })
        .collect()
}

/// A post-filter of a pitch track, the penalty on implausible jumps: it lowers the certainty of
/// each frame that jumps further from the one before it than a melodic line plausibly does, and
/// returns the track. [`median_filter`] is the other post-filter.
///
/// A line seldom leaps more than a major third between two frames, so a larger jump is usually an
/// octave error. The reading is kept and its certainty is multiplied by `exp(-penalty * cost)`,
/// where `cost = max(0, |ln(f / f_before)| / ln(2^(1/3)) - 1)`: 0 up to a major third either way,
/// 1 at a minor sixth (800 cents) and 2 at an octave, so an octave costs `exp(-2 * penalty)`. The
/// caller decides what certainty is enough. A frame next to an unvoiced one, and the first frame,
/// have no jump to judge. A penalty of 0 returns the track unchanged.
///
/// It allocates the track it returns, so it is for the control or offline side.
///
/// ```
/// use tutti_dsp_pitch::{PitchReading, penalize_jumps};
/// use tutti_spectrum::Series;
/// use tutti_units::{Hz, Normalized};
///
/// let voiced = |hz: f64| PitchReading::Voiced {
///     frequency: Hz::new(hz),
///     certainty: Normalized::new(1.0).unwrap(),
/// };
/// let track = [voiced(220.0), voiced(440.0)];
/// let out = penalize_jumps(Normalized::new(0.5).unwrap(), Series::new(&track));
/// // An octave: exp(-2 * 0.5).
/// assert!((out[1].certainty().get() - (-1.0f64).exp()).abs() < 1e-12);
/// assert_eq!(out[0], track[0]);
/// ```
#[must_use]
pub fn penalize_jumps(
    penalty: Normalized,
    readings: Series<'_, PitchReading>,
) -> Vec<PitchReading> {
    let mut track = readings.as_slice().to_vec();
    for i in 1..track.len() {
        let (
            PitchReading::Voiced {
                frequency,
                certainty,
            },
            Some(before),
        ) = (track[i], track[i - 1].frequency())
        else {
            continue;
        };
        let cost = (Real::ln(frequency / before).abs() / MAJOR_THIRD_LN - 1.0).max(0.0);
        let attenuation = Real::exp(-penalty.get() * cost);
        track[i] = PitchReading::Voiced {
            frequency,
            certainty: Normalized::clamped(certainty.get() * attenuation),
        };
    }
    track
}

#[cfg(test)]
mod tests;
