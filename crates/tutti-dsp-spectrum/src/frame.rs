//! The frame axis of a grid: [`FrameIndex`] and [`FrameCount`].

use tutti_units::{Samples, Unit};

/// The position of one frame along the time axis of a grid: which analysis frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(Counted)]
pub struct FrameIndex(usize);

/// How many frames a grid has: a count, not a position.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(Counted)]
pub struct FrameCount(usize);

impl FrameCount {
    /// How many whole frames of `window` samples, one every `hop`, fit over `len` samples: none
    /// for a signal shorter than the window, otherwise `(len - window) / hop + 1`. A zero window
    /// or hop fits none.
    ///
    /// ```
    /// use tutti_dsp_spectrum::FrameCount;
    /// use tutti_units::Samples;
    ///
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

    /// Every frame index this count covers, in order.
    #[inline]
    pub fn indices(self) -> impl DoubleEndedIterator<Item = FrameIndex> + ExactSizeIterator {
        (0..self.0).map(FrameIndex)
    }
}

#[cfg(test)]
mod tests;
