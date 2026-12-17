//! [`FrameProgress`], the share of a move of a set number of frames that is done.

use tutti_units::{Normalized, Real, SampleSpan, Samples};

/// Counts how far through a move of a set number of frames you are.
///
/// [`advance`](Self::advance) takes frames; [`get`](Self::get) returns the progress from 0 to 1.
/// The length may be fractional: a move of 1.5 frames arrives on the second frame. The move has
/// arrived once the frames taken reach the length, and [`get`](Self::get) is then 1.
///
/// # Examples
///
/// ```
/// use tutti_dsp_interpolation::FrameProgress;
/// use tutti_units::{Normalized, SampleSpan, Samples};
///
/// let mut progress = FrameProgress::new(SampleSpan::from_samples(Samples::new(4)));
/// assert_eq!(progress.advance(Samples::new(2)), Samples::new(2));
/// assert_eq!(progress.get(), Normalized::new(0.5).unwrap());
/// assert!(!progress.has_arrived());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameProgress {
    done: SampleSpan,
    length: SampleSpan,
}

impl FrameProgress {
    /// Creates a move of `length` that has not started. A length of no frames is taken as one
    /// frame.
    #[must_use]
    pub fn new(length: SampleSpan) -> Self {
        Self {
            done: SampleSpan::NEUTRAL,
            length: if length > SampleSpan::NEUTRAL {
                length
            } else {
                SampleSpan::from_samples(Samples::new(1))
            },
        }
    }

    /// Returns how much of the move is done, from 0 to 1.
    #[inline]
    #[must_use]
    pub fn get(self) -> Normalized {
        Normalized::clamped(self.done / self.length)
    }

    /// Returns whether the whole length of the move has been advanced through.
    #[inline]
    #[must_use]
    pub fn has_arrived(self) -> bool {
        self.done >= self.length
    }

    /// Advances by up to `frames` frames, stopping when the move arrives, and returns how many
    /// were taken: fewer than `frames` when the move arrived on the way.
    pub fn advance(&mut self, frames: Samples) -> Samples {
        let remaining =
            Samples::new(<f64 as Real>::ceil(self.length.saturating_sub(self.done).get()) as usize);
        let taken = frames.min(remaining);
        self.done += SampleSpan::from_samples(taken);
        taken
    }
}

#[cfg(test)]
mod tests;
