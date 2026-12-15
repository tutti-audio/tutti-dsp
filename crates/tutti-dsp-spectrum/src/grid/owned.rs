//! [`Grid`], a grid that owns its values.

use alloc::vec::Vec;
use core::marker::PhantomData;

use super::{matches_shape, whole_frames};
use crate::{
    Axis, ColumnCount, ColumnIndex, FrameCount, FrameIndex, GridError, GridView, GridViewMut, Rows,
    RowsMut, Spectrum, SpectrumMut,
};

/// A frames by columns grid that owns its values: row-major in one `Vec`.
///
/// ```
/// use tutti_dsp_spectrum::{Band, ColumnCount, ColumnIndex, FrameCount, FrameIndex, Grid};
///
/// let mut mel = Grid::<f64, Band>::filled(0.0, FrameCount::new(3), ColumnCount::new(40));
/// *mel.get_mut(FrameIndex::new(1), ColumnIndex::new(7)).unwrap() = 0.5;
/// assert_eq!(mel.at(FrameIndex::new(1), ColumnIndex::new(7)), &0.5);
/// assert_eq!(mel.as_slice().len(), 120);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Grid<T, C: Axis = crate::Bin> {
    data: Vec<T>,
    frames: FrameCount,
    columns: ColumnCount<C>,
}

impl<T, C: Axis> Grid<T, C> {
    /// `data` as frames of `columns` columns: as many frames as fit exactly.
    ///
    /// # Errors
    ///
    /// [`GridError::PartialFrame`] if `data` is not a whole number of frames, which is any values
    /// at all for no columns. The data is not truncated.
    pub fn new(data: Vec<T>, columns: ColumnCount<C>) -> Result<Self, GridError> {
        let frames = FrameCount::new(whole_frames(data.len(), columns.get())?);
        Ok(Self {
            data,
            frames,
            columns,
        })
    }

    /// `data` as `frames` frames of `columns` columns, the way to say a grid of frames with no
    /// columns.
    ///
    /// # Errors
    ///
    /// [`GridError::Shape`] unless `data.len() == frames * columns`.
    pub fn with_frames(
        data: Vec<T>,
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

    /// A grid of `frames` frames of `columns` columns, every value a copy of `value`.
    ///
    /// # Panics
    ///
    /// If `frames * columns` does not fit in a `usize`, or on allocation failure.
    #[must_use]
    #[track_caller]
    pub fn filled(value: T, frames: FrameCount, columns: ColumnCount<C>) -> Self
    where
        T: Clone,
    {
        let len = frames
            .get()
            .checked_mul(columns.get())
            .expect("frames * columns fits in a usize");
        Self {
            data: alloc::vec![value; len],
            frames,
            columns,
        }
    }

    /// The grid as a read-only view.
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> GridView<'_, T, C> {
        GridView {
            data: &self.data,
            frames: self.frames,
            columns: self.columns,
        }
    }

    /// The grid as a writable view.
    #[inline]
    #[must_use]
    pub fn as_view_mut(&mut self) -> GridViewMut<'_, T, C> {
        GridViewMut {
            data: &mut self.data,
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

    /// Whether the grid holds no values at all.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// The values, row-major, as the one slice they are.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// The values, row-major, writable. The shape is fixed: this changes values, not the length.
    #[inline]
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// The frame `frame`.
    ///
    /// # Panics
    ///
    /// If `frame` is past the last.
    #[inline]
    #[must_use]
    #[track_caller]
    pub fn row(&self, frame: FrameIndex) -> Spectrum<'_, T, C> {
        self.as_view().row(frame)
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
        let frames = self.frames;
        let columns = self.columns.get();
        (frame.get() < frames.get()).then(move || {
            let start = frame.get() * columns;
            SpectrumMut::of_row(&mut self.data[start..start + columns])
        })
    }

    /// The value at `(frame, column)`.
    ///
    /// # Panics
    ///
    /// If either coordinate is out of range. [`get`](Self::get) checks instead.
    #[inline]
    #[must_use]
    #[track_caller]
    pub fn at(&self, frame: FrameIndex, column: ColumnIndex<C>) -> &T {
        self.as_view().at(frame, column)
    }

    /// The value at `(frame, column)`, or `None` if either coordinate is out of range on its own
    /// axis.
    #[inline]
    #[must_use]
    pub fn get(&self, frame: FrameIndex, column: ColumnIndex<C>) -> Option<&T> {
        self.as_view().get(frame, column)
    }

    /// The value at `(frame, column)`, writable, or `None` if either coordinate is out of range
    /// on its own axis.
    #[inline]
    #[must_use]
    pub fn get_mut(&mut self, frame: FrameIndex, column: ColumnIndex<C>) -> Option<&mut T> {
        self.get_row_mut(frame)?.into_value(column)
    }

    /// Every frame, in order.
    #[inline]
    #[must_use]
    pub fn rows(&self) -> Rows<'_, T, C> {
        self.as_view().rows()
    }

    /// Every frame, writable, in order.
    #[inline]
    #[must_use]
    pub fn rows_mut(&mut self) -> RowsMut<'_, T, C> {
        RowsMut {
            rest: &mut self.data[..],
            columns: self.columns.get(),
            frames: self.frames.get(),
            axis: PhantomData,
        }
    }

    /// A grid of this shape whose values are `f` of each of this one's, in order: the shape
    /// travels with the map.
    #[must_use]
    pub fn map<U>(&self, f: impl FnMut(&T) -> U) -> Grid<U, C> {
        Grid {
            data: self.data.iter().map(f).collect(),
            frames: self.frames,
            columns: self.columns,
        }
    }

    /// Appends `row` as one more frame.
    ///
    /// # Errors
    ///
    /// [`GridError::Width`] when `row` has another number of columns than the grid. Nothing is
    /// appended then.
    pub fn push_row(&mut self, row: Spectrum<'_, T, C>) -> Result<(), GridError>
    where
        T: Clone,
    {
        if row.as_slice().len() != self.columns.get() {
            return Err(GridError::Width {
                axis: C::NAME,
                expected: self.columns.get(),
                found: row.as_slice().len(),
            });
        }
        self.data.extend_from_slice(row.as_slice());
        self.frames = FrameCount::new(self.frames.get() + 1);
        Ok(())
    }

    /// The values, row-major, taken out of the grid: the shape is dropped with it.
    #[inline]
    #[must_use]
    pub fn into_vec(self) -> Vec<T> {
        self.data
    }

    /// Whether another grid has the same shape: the precondition of any elementwise work between
    /// the two.
    #[inline]
    #[must_use]
    pub fn has_same_shape<U>(&self, other: &Grid<U, C>) -> bool {
        self.frames == other.frames && self.columns == other.columns
    }
}

#[cfg(test)]
mod tests;
