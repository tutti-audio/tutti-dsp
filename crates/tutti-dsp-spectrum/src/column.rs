//! Positions and counts along the column axis of a grid: [`ColumnIndex`] and [`ColumnCount`]. An
//! index says where, a count says how many; they are separate types, and the axis `C` is part of
//! each.

use core::marker::PhantomData;

use tutti_units::Samples;

use crate::{Axis, Bin, Dynamic, GridError, PitchClass};

/// The position of one column of a frame of the axis `C`.
///
/// A `ColumnIndex` is not checked against any frame's length; accessors such as
/// [`Spectrum::get`](crate::Spectrum::get) check it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ColumnIndex<C: Axis> {
    column: usize,
    axis: PhantomData<fn() -> C>,
}

impl<C: Axis> ColumnIndex<C> {
    /// Creates an index for column number `column`.
    #[inline]
    #[must_use]
    pub const fn new(column: usize) -> Self {
        Self {
            column,
            axis: PhantomData,
        }
    }

    /// Returns the position as a number.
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

    /// Creates a count of `columns` columns, if the axis allows that count.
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

    /// Returns the count as a number.
    #[inline]
    #[must_use]
    pub const fn get(self) -> usize {
        self.columns
    }

    /// Returns an iterator over the indices `0..self`, in order.
    ///
    /// ```
    /// use tutti_dsp_spectrum::{Bin, ColumnCount, ColumnIndex};
    ///
    /// let all: Vec<_> = ColumnCount::<Bin>::new(2).indices().collect();
    /// assert_eq!(all, [ColumnIndex::new(0), ColumnIndex::new(1)]);
    /// ```
    #[inline]
    pub fn indices(self) -> impl DoubleEndedIterator<Item = ColumnIndex<C>> + ExactSizeIterator {
        (0..self.columns).map(ColumnIndex::new)
    }
}

impl<C: Dynamic> ColumnCount<C> {
    /// No columns.
    pub const ZERO: Self = Self::of(0);

    /// Creates a count of `columns` columns. Only available for axes that allow any width
    /// ([`Dynamic`]); use [`try_new`](Self::try_new) otherwise.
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
    /// Returns the number of bins in the discrete Fourier transform (DFT) of a real signal of
    /// `size` samples: `size / 2 + 1`, for the frequencies from 0 up to Nyquist (the remaining
    /// bins mirror these). A `size` of 0 gives 0 bins.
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

impl<C: Dynamic> Default for ColumnCount<C> {
    /// Returns [`ZERO`](Self::ZERO).
    fn default() -> Self {
        Self::ZERO
    }
}

#[cfg(test)]
mod tests;
