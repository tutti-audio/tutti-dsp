//! [`Grid`], a grid that owns its values.

use alloc::vec::Vec;
use core::marker::PhantomData;
use core::ops::{Index, IndexMut};

use super::{matches_shape, whole_frames};
use crate::{
    Axis, ColumnCount, ColumnIndex, FrameCount, FrameIndex, GridError, GridView, GridViewMut, Rows,
    RowsMut, Spectrum, SpectrumMut,
};

/// A grid that owns its values: `frames * columns` values stored row-major in a `Vec`. Use
/// [`as_view`](Self::as_view) to pass it to code that takes a [`GridView`].
///
/// ```
/// use tutti_dsp_spectrum::{Band, ColumnCount, ColumnIndex, FrameCount, FrameIndex, Grid};
///
/// let mut mel = Grid::<f64, Band>::filled(0.0, FrameCount::new(3), ColumnCount::new(40));
/// *mel.get_mut(FrameIndex::new(1), ColumnIndex::new(7)).unwrap() = 0.5;
/// assert_eq!(mel[(FrameIndex::new(1), ColumnIndex::new(7))], 0.5);
/// assert_eq!(mel.as_slice().len(), 120);
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Grid<T, C: Axis = crate::Bin> {
    data: Vec<T>,
    frames: FrameCount,
    columns: ColumnCount<C>,
}

impl<T, C: Axis> Grid<T, C> {
    /// Makes a grid of `data` as frames of `columns` values each: as many frames as fit exactly.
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

    /// Makes a grid of `data` as `frames` frames of `columns` values each. This is the way to say
    /// frames with no columns.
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

    /// Creates a grid with every value a clone of `value`.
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

    /// Returns the grid as a read-only view.
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> GridView<'_, T, C> {
        GridView {
            data: &self.data,
            frames: self.frames,
            columns: self.columns,
        }
    }

    /// Returns the grid as a writable view.
    #[inline]
    #[must_use]
    pub fn as_view_mut(&mut self) -> GridViewMut<'_, T, C> {
        GridViewMut {
            data: &mut self.data,
            frames: self.frames,
            columns: self.columns,
        }
    }

    /// Returns the number of frames.
    #[inline]
    #[must_use]
    pub fn frames(&self) -> FrameCount {
        self.frames
    }

    /// Returns the number of columns of each frame.
    #[inline]
    #[must_use]
    pub fn columns(&self) -> ColumnCount<C> {
        self.columns
    }

    /// Returns `true` if the grid holds no values at all.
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

    /// Returns a grid of the same shape with each value replaced by `f` of it.
    #[must_use]
    pub fn map<U>(&self, f: impl FnMut(&T) -> U) -> Grid<U, C> {
        Grid {
            data: self.data.iter().map(f).collect(),
            frames: self.frames,
            columns: self.columns,
        }
    }

    /// Appends `row` as one more frame. May reallocate.
    ///
    /// ```
    /// use tutti_dsp_spectrum::{Bin, ColumnCount, FrameCount, Grid, Spectrum};
    ///
    /// let mut grid = Grid::<i32, Bin>::filled(0, FrameCount::new(0), ColumnCount::new(2));
    /// grid.push_row(Spectrum::new(&[1, 2]))?;
    /// grid.push_row(Spectrum::new(&[3, 4]))?;
    /// assert_eq!(grid.as_slice(), &[1, 2, 3, 4]);
    /// # Ok::<(), tutti_dsp_spectrum::GridError>(())
    /// ```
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

    /// Returns the values, row-major, discarding the shape.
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

impl<T, C: Axis> Index<(FrameIndex, ColumnIndex<C>)> for Grid<T, C> {
    type Output = T;

    /// The value at `(frame, column)`.
    ///
    /// # Panics
    ///
    /// If either coordinate is out of range. [`get`](Grid::get) checks instead.
    #[inline]
    #[track_caller]
    fn index(&self, (frame, column): (FrameIndex, ColumnIndex<C>)) -> &T {
        match self.get(frame, column) {
            Some(value) => value,
            None => panic!(
                "grid index ({frame}, {column}) is outside {}x{}",
                self.frames, self.columns
            ),
        }
    }
}

impl<T, C: Axis> IndexMut<(FrameIndex, ColumnIndex<C>)> for Grid<T, C> {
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

impl<'a, T, C: Axis> IntoIterator for &'a Grid<T, C> {
    type Item = Spectrum<'a, T, C>;
    type IntoIter = Rows<'a, T, C>;

    fn into_iter(self) -> Rows<'a, T, C> {
        self.rows()
    }
}

impl<'a, T, C: Axis> IntoIterator for &'a mut Grid<T, C> {
    type Item = SpectrumMut<'a, T, C>;
    type IntoIter = RowsMut<'a, T, C>;

    fn into_iter(self) -> RowsMut<'a, T, C> {
        self.rows_mut()
    }
}

#[cfg(test)]
mod tests;
