//! [`GridViewMut`], a writable view of a grid, and [`RowsMut`], its frames.

use core::marker::PhantomData;
use core::ops::{Index, IndexMut};

use super::{matches_shape, whole_frames};
use crate::{
    Axis, ColumnCount, ColumnIndex, FrameCount, FrameIndex, GridError, GridView, SpectrumMut,
};

/// A writable view of a grid: the same shape as a [`GridView`], with writable values. The shape is
/// fixed: writing changes values, never the length.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct GridViewMut<'a, T, C: Axis = crate::Bin> {
    pub(super) data: &'a mut [T],
    pub(super) frames: FrameCount,
    pub(super) columns: ColumnCount<C>,
}

impl<'a, T, C: Axis> GridViewMut<'a, T, C> {
    /// Views `data` as frames of `columns` values each: as many frames as fit exactly.
    ///
    /// # Errors
    ///
    /// [`GridError::PartialFrame`] if `data` is not a whole number of frames.
    pub fn new(data: &'a mut [T], columns: ColumnCount<C>) -> Result<Self, GridError> {
        let frames = FrameCount::new(whole_frames(data.len(), columns.get())?);
        Ok(Self {
            data,
            frames,
            columns,
        })
    }

    /// Views `data` as `frames` frames of `columns` values each.
    ///
    /// # Errors
    ///
    /// [`GridError::Shape`] unless `data.len() == frames * columns`.
    pub fn with_frames(
        data: &'a mut [T],
        frames: FrameCount,
        columns: ColumnCount<C>,
    ) -> Result<Self, GridError> {
        matches_shape(data.len(), frames.get(), columns.get())?;
        Ok(Self {
            data,
            frames,
            columns,
        })
    }

    /// The grid as a read-only view.
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> GridView<'_, T, C> {
        GridView {
            data: self.data,
            frames: self.frames,
            columns: self.columns,
        }
    }

    /// Reborrows the grid with a shorter lifetime, so that this one can be used again afterwards.
    #[inline]
    #[must_use]
    pub fn reborrow(&mut self) -> GridViewMut<'_, T, C> {
        GridViewMut {
            data: self.data,
            frames: self.frames,
            columns: self.columns,
        }
    }

    /// The number of frames.
    #[inline]
    #[must_use]
    pub fn frames(&self) -> FrameCount {
        self.frames
    }

    /// The number of columns of each frame.
    #[inline]
    #[must_use]
    pub fn columns(&self) -> ColumnCount<C> {
        self.columns
    }

    /// The values, row-major, as the slice they are, writable.
    #[inline]
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.data
    }

    /// The frame `frame`, writable.
    ///
    /// # Panics
    ///
    /// If `frame` is past the last.
    #[inline]
    #[must_use]
    #[track_caller]
    pub fn row_mut(&mut self, frame: FrameIndex) -> SpectrumMut<'_, T, C> {
        let frames = self.frames;
        match self.get_row_mut(frame) {
            Some(row) => row,
            None => panic!("frame {frame} is out of bounds for {frames} frames"),
        }
    }

    /// The frame `frame`, writable, or `None` past the last.
    #[inline]
    #[must_use]
    pub fn get_row_mut(&mut self, frame: FrameIndex) -> Option<SpectrumMut<'_, T, C>> {
        (frame.get() < self.frames.get()).then(|| {
            let start = frame.get() * self.columns.get();
            SpectrumMut::of_row(&mut self.data[start..start + self.columns.get()])
        })
    }

    /// The value at `(frame, column)`, writable, or `None` if either coordinate is out of range
    /// on its own axis.
    #[inline]
    #[must_use]
    pub fn get_mut(&mut self, frame: FrameIndex, column: ColumnIndex<C>) -> Option<&mut T> {
        self.get_row_mut(frame)?.into_value(column)
    }

    /// Every frame, writable, in order.
    #[inline]
    #[must_use]
    pub fn rows_mut(&mut self) -> RowsMut<'_, T, C> {
        RowsMut {
            rest: &mut *self.data,
            columns: self.columns.get(),
            frames: self.frames.get(),
            axis: PhantomData,
        }
    }
}

/// The frames of a grid, writable, in order, each a [`SpectrumMut`].
#[derive(Debug)]
pub struct RowsMut<'a, T, C: Axis> {
    pub(super) rest: &'a mut [T],
    pub(super) columns: usize,
    pub(super) frames: usize,
    pub(super) axis: PhantomData<fn() -> C>,
}

impl<'a, T, C: Axis> Iterator for RowsMut<'a, T, C> {
    type Item = SpectrumMut<'a, T, C>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.frames = self.frames.checked_sub(1)?;
        let (row, rest) = core::mem::take(&mut self.rest).split_at_mut(self.columns);
        self.rest = rest;
        Some(SpectrumMut::of_row(row))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.frames, Some(self.frames))
    }
}

impl<T, C: Axis> DoubleEndedIterator for RowsMut<'_, T, C> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.frames = self.frames.checked_sub(1)?;
        let at = self.rest.len() - self.columns;
        let (rest, row) = core::mem::take(&mut self.rest).split_at_mut(at);
        self.rest = rest;
        Some(SpectrumMut::of_row(row))
    }
}

impl<T, C: Axis> ExactSizeIterator for RowsMut<'_, T, C> {}

impl<T, C: Axis> Index<(FrameIndex, ColumnIndex<C>)> for GridViewMut<'_, T, C> {
    type Output = T;

    /// The value at `(frame, column)`.
    ///
    /// # Panics
    ///
    /// If either coordinate is out of range.
    #[inline]
    #[track_caller]
    fn index(&self, (frame, column): (FrameIndex, ColumnIndex<C>)) -> &T {
        if frame.get() >= self.frames.get() || column.get() >= self.columns.get() {
            panic!(
                "grid index ({frame}, {column}) is outside {}x{}",
                self.frames, self.columns
            );
        }
        &self.data[frame.get() * self.columns.get() + column.get()]
    }
}

impl<T, C: Axis> IndexMut<(FrameIndex, ColumnIndex<C>)> for GridViewMut<'_, T, C> {
    /// # Panics
    ///
    /// If either coordinate is out of range.
    #[inline]
    #[track_caller]
    fn index_mut(&mut self, (frame, column): (FrameIndex, ColumnIndex<C>)) -> &mut T {
        let (frames, columns) = (self.frames, self.columns);
        match self.get_mut(frame, column) {
            Some(value) => value,
            None => panic!("grid index ({frame}, {column}) is outside {frames}x{columns}"),
        }
    }
}

#[cfg(test)]
mod tests;
