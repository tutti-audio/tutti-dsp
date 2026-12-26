use tutti_units::{Normalized, Real, SampleSpan, Samples};

/// How far through a move of a set number of frames you are, from 0 to 1.
///
/// Use it to drive a [`Law`](crate::Law) over time. Unlike a [`Ramp`](crate::Ramp), it holds no
/// value, and its length may be a fraction of a frame: a move of 1.5 frames arrives on the second.
///
/// # Examples
///
/// A four-frame move, two frames in:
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
    /// Creates a move of `length` that has not started. A length of 0 is taken as one frame.
    ///
    /// See [`FrameProgress`] for an example.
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
    ///
    /// See [`FrameProgress`] for an example.
    #[inline]
    #[must_use]
    pub fn get(self) -> Normalized {
        Normalized::clamped(self.done / self.length)
    }

    /// Returns `true` once the whole length has been advanced through.
    ///
    /// See [`FrameProgress`] for an example.
    #[inline]
    #[must_use]
    pub fn has_arrived(self) -> bool {
        self.done >= self.length
    }

    /// Advances by up to `frames` frames and returns how many were taken.
    ///
    /// It takes fewer than `frames` when the move arrives on the way.
    ///
    /// # Examples
    ///
    /// Asking for 10 frames of a move of 1.5 takes 2, and it has arrived:
    ///
    /// ```
    /// use tutti_dsp_interpolation::FrameProgress;
    /// use tutti_units::{SampleSpan, Samples};
    ///
    /// let mut progress = FrameProgress::new(SampleSpan::clamped(1.5));
    /// assert_eq!(progress.advance(Samples::new(10)), Samples::new(2));
    /// assert!(progress.has_arrived());
    /// ```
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
