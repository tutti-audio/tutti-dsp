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

/// Smooths a pitch track: each frame takes the middle reading of those around it.
///
/// A single wrong reading in a steady note, such as an octave error, is replaced by its neighbours.
/// It takes the reading whose frequency is the *median* (the middle value) of a `window` of frames,
/// with its certainty. An unvoiced frame counts as 0 Hz.
///
/// A window of `w` frames removes a group of wrong readings shorter than `w / 2 + 1`. An even
/// window is widened by one frame, to have a middle.
///
/// The first and last `window / 2` frames are kept as they are. A window of 0 or 1 frame, or longer
/// than the track, changes nothing.
///
/// The window counts frames, not samples. This allocates, so run it off the audio thread.
///
/// # Examples
///
/// One frame jumps an octave:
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

/// Lowers the certainty of each reading that leaps far from the one before.
///
/// A melody seldom leaps more than a major third (4 semitones) between two frames, so a larger jump
/// is often a mistake. The frequency is kept, and the certainty is multiplied by
/// `exp(-penalty * cost)`.
///
/// The cost is 0 up to a major third up or down, 1 at a minor sixth (800 cents) and 2 at an octave.
/// In general it is `max(0, |ln(f / f_before)| / ln(2^(1/3)) - 1)`.
///
/// The first frame, and a frame next to an unvoiced one, are not changed. A penalty of 0 changes
/// nothing. This allocates, so run it off the audio thread.
///
/// # Examples
///
/// An octave up, at a penalty of 0.5:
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
