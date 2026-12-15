//! The positions and counts of a grid: frames, and the columns of an [`Axis`].
//!
//! An index and a count are separate types, as [`ChannelIndex`](https://docs.rs/tutti-buffers) and
//! `ChannelCount` are in tutti-buffers: a position and an extent are different things, and only
//! one of them makes sense to add. The two axes are separate types too, so that `at(frame,
//! column)` cannot take its arguments transposed, and a count of frames cannot stand in for a
//! count of samples.

use core::marker::PhantomData;

use tutti_units::{Samples, Unit};

use crate::{Axis, Bin, GridError, Open, PitchClass};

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

/// The position of one column of a frame of the axis `C`.
///
/// Whether a column exists in a particular frame is checked where it is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ColumnIndex<C: Axis> {
    column: usize,
    axis: PhantomData<fn() -> C>,
}

impl<C: Axis> ColumnIndex<C> {
    /// The column `column`.
    #[inline]
    #[must_use]
    pub const fn new(column: usize) -> Self {
        Self {
            column,
            axis: PhantomData,
        }
    }

    /// The position as a number.
    #[inline]
    #[must_use]
    pub const fn get(self) -> usize {
        self.column
    }
}

impl<C: Axis> core::fmt::Display for ColumnIndex<C> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        core::fmt::Display::fmt(&self.column, f)
    }
}

/// How many columns a frame of the axis `C` has: a count, not a position.
///
/// A [`PitchClass`] frame has twelve and no other count of that axis can be made; every other
/// axis takes any count.
///
/// ```
/// use tutti_dsp_spectrum::{Bin, ColumnCount, PitchClass};
///
/// assert_eq!(ColumnCount::<Bin>::new(513).get(), 513);
/// assert_eq!(ColumnCount::<PitchClass>::TWELVE.get(), 12);
/// assert!(ColumnCount::<PitchClass>::try_new(11).is_err());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ColumnCount<C: Axis> {
    columns: usize,
    axis: PhantomData<fn() -> C>,
}

impl<C: Axis> ColumnCount<C> {
    /// `columns` columns, which the caller has checked is the axis's width.
    pub(crate) const fn of(columns: usize) -> Self {
        Self {
            columns,
            axis: PhantomData,
        }
    }

    /// `columns` columns, if the axis allows that count.
    ///
    /// # Errors
    ///
    /// [`GridError::Width`] when the axis fixes its width at another number.
    pub const fn try_new(columns: usize) -> Result<Self, GridError> {
        match C::WIDTH {
            Some(expected) if expected != columns => Err(GridError::Width {
                axis: C::NAME,
                expected,
                found: columns,
            }),
            _ => Ok(Self::of(columns)),
        }
    }

    /// The count as a number.
    #[inline]
    #[must_use]
    pub const fn get(self) -> usize {
        self.columns
    }

    /// Every column index this count covers, in order.
    #[inline]
    pub fn indices(self) -> impl DoubleEndedIterator<Item = ColumnIndex<C>> + ExactSizeIterator {
        (0..self.columns).map(ColumnIndex::new)
    }
}

impl<C: Open> ColumnCount<C> {
    /// No columns.
    pub const ZERO: Self = Self::of(0);

    /// `columns` columns: any count is one of an axis whose width is a figure of the data.
    #[inline]
    #[must_use]
    pub const fn new(columns: usize) -> Self {
        Self::of(columns)
    }
}

impl ColumnCount<PitchClass> {
    /// The twelve pitch classes.
    pub const TWELVE: Self = Self::of(12);
}

impl ColumnCount<Bin> {
    /// The bins of a discrete Fourier transform of a real signal of `size` samples: `size / 2 + 1`
    /// (the bins from 0 up to Nyquist, which the other half mirrors). No samples have no bins.
    ///
    /// This is the one place the figure is written.
    ///
    /// ```
    /// use tutti_dsp_spectrum::ColumnCount;
    /// use tutti_units::Samples;
    ///
    /// assert_eq!(ColumnCount::of_real_dft(Samples::new(2048)).get(), 1025);
    /// assert_eq!(ColumnCount::of_real_dft(Samples::new(7)).get(), 4);
    /// ```
    #[inline]
    #[must_use]
    pub const fn of_real_dft(size: Samples) -> Self {
        match size.get() {
            0 => Self::of(0),
            n => Self::of(n / 2 + 1),
        }
    }
}

impl<C: Axis> core::fmt::Display for ColumnCount<C> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        core::fmt::Display::fmt(&self.columns, f)
    }
}

impl<C: Open> Default for ColumnCount<C> {
    /// Returns [`ZERO`](Self::ZERO).
    fn default() -> Self {
        Self::ZERO
    }
}

#[cfg(test)]
mod tests;
