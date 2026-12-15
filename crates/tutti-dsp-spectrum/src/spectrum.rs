//! [`Spectrum`] and [`SpectrumMut`]: one frame of spectral data, a run of columns of an axis.

use core::marker::PhantomData;
use core::ops::{Index, IndexMut, RangeBounds};

use crate::range::resolve;
use crate::{Axis, Bin, ColumnCount, ColumnIndex, GridError, Open, PitchClass};

/// One frame of spectral data: a borrowed run of columns of the axis `C`, read-only.
///
/// What a column holds is `T`: a bin of a transform is a [`Complex`](crate::Complex), a magnitude
/// or a power is a float. A view does not own its values and does not hold a sample rate; the
/// width of a bin in hertz stays an argument of whatever needs it.
///
/// ```
/// use tutti_dsp_spectrum::{Bin, ColumnIndex, Spectrum};
///
/// let magnitudes = [0.0f32, 0.5, 1.0, 0.25];
/// let frame = Spectrum::<f32, Bin>::new(&magnitudes);
/// assert_eq!(frame.len().get(), 4);
/// assert_eq!(frame.get(ColumnIndex::new(2)), Some(&1.0));
/// assert_eq!(frame.get(ColumnIndex::new(4)), None);
/// ```
#[derive(Debug, PartialEq, Eq)]
pub struct Spectrum<'a, T, C: Axis = Bin> {
    data: &'a [T],
    axis: PhantomData<fn() -> C>,
}

impl<T, C: Axis> Clone for Spectrum<'_, T, C> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T, C: Axis> Copy for Spectrum<'_, T, C> {}

impl<'a, T, C: Axis> Spectrum<'a, T, C> {
    /// A frame of `data`, which the caller has checked is `C`'s width.
    #[inline]
    pub(crate) const fn of_row(data: &'a [T]) -> Self {
        Self {
            data,
            axis: PhantomData,
        }
    }

    /// The frame `data`.
    ///
    /// # Errors
    ///
    /// [`GridError::Width`] when the axis fixes its width and `data` is not that long. A frame of
    /// an [`Open`] axis is made by the infallible [`new`](Self::new).
    pub fn try_new(data: &'a [T]) -> Result<Self, GridError> {
        ColumnCount::<C>::try_new(data.len())?;
        Ok(Self::of_row(data))
    }

    /// The number of columns.
    #[inline]
    #[must_use]
    pub fn len(&self) -> ColumnCount<C> {
        // The width is the axis's whenever the axis fixes it: the constructors check it.
        ColumnCount::of(self.data.len())
    }

    /// Whether the frame has no columns.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// The value at column `column`, or `None` past the last.
    #[inline]
    #[must_use]
    pub fn get(&self, column: ColumnIndex<C>) -> Option<&'a T> {
        self.data.get(column.get())
    }

    /// The values, in column order, as the slice they are: the way out to code that takes one.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &'a [T] {
        self.data
    }

    /// Iterates the values in column order.
    #[inline]
    pub fn iter(&self) -> core::slice::Iter<'a, T> {
        self.data.iter()
    }

    /// Iterates the values with their column indices, in order.
    #[inline]
    pub fn enumerate(
        &self,
    ) -> impl DoubleEndedIterator<Item = (ColumnIndex<C>, &'a T)> + ExactSizeIterator {
        self.data
            .iter()
            .enumerate()
            .map(|(column, value)| (ColumnIndex::new(column), value))
    }
}

impl<'a, T, C: Open> Spectrum<'a, T, C> {
    /// The frame `data`, of any length.
    #[inline]
    #[must_use]
    pub const fn new(data: &'a [T]) -> Self {
        Self::of_row(data)
    }

    /// The columns in `columns`, as a frame of the same axis: a band of a spectrum.
    ///
    /// Only an axis of any width has this: a part of twelve pitch classes is not twelve.
    ///
    /// # Panics
    ///
    /// If the range is out of bounds.
    #[must_use]
    #[track_caller]
    pub fn slice(&self, columns: impl RangeBounds<usize>) -> Spectrum<'a, T, C> {
        Spectrum::of_row(&self.data[resolve(&columns, self.data.len())])
    }
}

impl<'a, T> Spectrum<'a, T, PitchClass> {
    /// The frame of twelve values `classes`, the length of the axis shown by the type.
    #[inline]
    #[must_use]
    pub const fn of_classes(classes: &'a [T; 12]) -> Self {
        Self::of_row(classes.as_slice())
    }
}

impl<T, C: Axis> Index<ColumnIndex<C>> for Spectrum<'_, T, C> {
    type Output = T;

    /// # Panics
    ///
    /// If the column is past the last.
    #[inline]
    fn index(&self, column: ColumnIndex<C>) -> &T {
        &self.data[column.get()]
    }
}

impl<'a, T, C: Axis> IntoIterator for Spectrum<'a, T, C> {
    type Item = &'a T;
    type IntoIter = core::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.data.iter()
    }
}

/// One frame of spectral data, writable: a borrowed run of columns of the axis `C`.
///
/// ```
/// use tutti_dsp_spectrum::{Coefficient, ColumnIndex, SpectrumMut};
///
/// let mut out = [0.0f64; 13];
/// let mut frame = SpectrumMut::<f64, Coefficient>::new(&mut out);
/// frame[ColumnIndex::new(0)] = 2.0;
/// frame.fill(1.0);
/// assert_eq!(out, [1.0; 13]);
/// ```
#[derive(Debug, PartialEq, Eq)]
pub struct SpectrumMut<'a, T, C: Axis = Bin> {
    data: &'a mut [T],
    axis: PhantomData<fn() -> C>,
}

impl<'a, T, C: Axis> SpectrumMut<'a, T, C> {
    /// A frame of `data`, which the caller has checked is `C`'s width.
    #[inline]
    pub(crate) const fn of_row(data: &'a mut [T]) -> Self {
        Self {
            data,
            axis: PhantomData,
        }
    }

    /// The frame `data`.
    ///
    /// # Errors
    ///
    /// [`GridError::Width`] when the axis fixes its width and `data` is not that long.
    pub fn try_new(data: &'a mut [T]) -> Result<Self, GridError> {
        ColumnCount::<C>::try_new(data.len())?;
        Ok(Self::of_row(data))
    }

    /// The value at `column`, borrowed for as long as the frame is.
    #[inline]
    pub(crate) fn into_value(self, column: ColumnIndex<C>) -> Option<&'a mut T> {
        self.data.get_mut(column.get())
    }

    /// The frame as a read-only one.
    #[inline]
    #[must_use]
    pub fn as_spectrum(&self) -> Spectrum<'_, T, C> {
        Spectrum::of_row(self.data)
    }

    /// The same frame borrowed again for a shorter time, so that this one can be used after.
    #[inline]
    #[must_use]
    pub fn reborrow(&mut self) -> SpectrumMut<'_, T, C> {
        SpectrumMut::of_row(self.data)
    }

    /// The number of columns.
    #[inline]
    #[must_use]
    pub fn len(&self) -> ColumnCount<C> {
        self.as_spectrum().len()
    }

    /// Whether the frame has no columns.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// The value at column `column`, or `None` past the last.
    #[inline]
    #[must_use]
    pub fn get_mut(&mut self, column: ColumnIndex<C>) -> Option<&mut T> {
        self.data.get_mut(column.get())
    }

    /// The values as the slice they are, writable.
    #[inline]
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.data
    }

    /// Iterates the values in column order, writable.
    #[inline]
    pub fn iter_mut(&mut self) -> core::slice::IterMut<'_, T> {
        self.data.iter_mut()
    }

    /// Sets every column to `value`.
    pub fn fill(&mut self, value: T)
    where
        T: Clone,
    {
        self.data.fill(value);
    }

    /// Copies `from` over the frame.
    ///
    /// # Errors
    ///
    /// [`GridError::Width`] when the two have different numbers of columns. Nothing is copied
    /// then.
    pub fn copy_from(&mut self, from: Spectrum<'_, T, C>) -> Result<(), GridError>
    where
        T: Clone,
    {
        if from.as_slice().len() != self.data.len() {
            return Err(GridError::Width {
                axis: C::NAME,
                expected: self.data.len(),
                found: from.as_slice().len(),
            });
        }
        self.data.clone_from_slice(from.as_slice());
        Ok(())
    }
}

impl<'a, T, C: Open> SpectrumMut<'a, T, C> {
    /// The frame `data`, of any length.
    #[inline]
    #[must_use]
    pub const fn new(data: &'a mut [T]) -> Self {
        Self::of_row(data)
    }
}

impl<'a, T> SpectrumMut<'a, T, PitchClass> {
    /// The frame of twelve values `classes`.
    #[inline]
    #[must_use]
    pub const fn of_classes(classes: &'a mut [T; 12]) -> Self {
        Self::of_row(classes.as_mut_slice())
    }
}

impl<T, C: Axis> Index<ColumnIndex<C>> for SpectrumMut<'_, T, C> {
    type Output = T;

    /// # Panics
    ///
    /// If the column is past the last.
    #[inline]
    fn index(&self, column: ColumnIndex<C>) -> &T {
        &self.data[column.get()]
    }
}

impl<T, C: Axis> IndexMut<ColumnIndex<C>> for SpectrumMut<'_, T, C> {
    /// # Panics
    ///
    /// If the column is past the last.
    #[inline]
    fn index_mut(&mut self, column: ColumnIndex<C>) -> &mut T {
        &mut self.data[column.get()]
    }
}

#[cfg(test)]
mod tests;
