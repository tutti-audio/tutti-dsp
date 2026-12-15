//! Positions and counts along the time axis of a grid: [`FrameIndex`] and [`FrameCount`]. An index
//! says where, a count says how many; they are separate types, as are the frame and column
//! versions of each, so `grid[(column, frame)]` does not compile and a count of frames cannot be
//! used as a count of samples.

use tutti_units::{Samples, Unit};

/// The position of a frame in a grid, counted from 0 in time order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(Counted)]
pub struct FrameIndex(usize);

/// How many frames a grid has: a count, not a position.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(Counted)]
pub struct FrameCount(usize);

impl FrameCount {
    /// Returns the number of whole analysis frames of `window` samples, spaced `hop` samples
    /// apart, that fit in `len` samples: `(len - window) / hop + 1` (rounded down), or 0 if
    /// `len < window` or either of `window` and `hop` is zero.
    ///
    /// ```
    /// use tutti_dsp_spectrum::FrameCount;
    /// use tutti_units::Samples;
    ///
    /// // Frames start at samples 0, 2 and 4.
    /// let frames = FrameCount::fitting(Samples::new(9), Samples::new(4), Samples::new(2));
    /// assert_eq!(frames, FrameCount::new(3));
    /// ```
    #[inline]
    #[must_use]
    pub fn fitting(len: Samples, window: Samples, hop: Samples) -> Self {
        if hop.is_zero() || window.is_zero() {
            return Self(0);
        }
        match len.checked_sub(window) {
            Some(spare) => Self(spare.get() / hop.get() + 1),
            None => Self(0),
        }
    }

    /// Returns an iterator over the indices `0..self`, in order.
    ///
    /// ```
    /// use tutti_dsp_spectrum::{FrameCount, FrameIndex};
    ///
    /// let all: Vec<FrameIndex> = FrameCount::new(3).indices().collect();
    /// assert_eq!(all, [FrameIndex::new(0), FrameIndex::new(1), FrameIndex::new(2)]);
    /// ```
    #[inline]
    pub fn indices(self) -> impl DoubleEndedIterator<Item = FrameIndex> + ExactSizeIterator {
        (0..self.0).map(FrameIndex)
    }
}

#[cfg(test)]
mod tests;
