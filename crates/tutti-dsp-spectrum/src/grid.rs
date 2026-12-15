//! The grid: frames by columns of one axis, row-major in one slice. [`GridView`] and
//! [`GridViewMut`] borrow one, [`Grid`] owns one, and [`Rows`] and [`RowsMut`] walk its frames.
//!
//! A grid is not called a plane: a plane is one deinterleaved audio channel, a one-dimensional
//! series of samples, and a grid is a two-dimensional matrix of frames by columns.

use alloc::vec::Vec;
use core::marker::PhantomData;
use core::ops::RangeBounds;

use crate::range::resolve;
use crate::{
    Axis, ColumnCount, ColumnIndex, FrameCount, FrameIndex, GridError, Open, Spectrum, SpectrumMut,
};

/// The frames in `len` values of a grid `columns` wide, or the error if they are not whole frames.
fn whole_frames(len: usize, columns: usize) -> Result<usize, GridError> {
    match (len.checked_rem(columns), len.checked_div(columns)) {
        (Some(0), Some(frames)) => Ok(frames),
        (None, _) if len == 0 => Ok(0),
        _ => Err(GridError::PartialFrame { len, columns }),
    }
}

/// `frames * columns` if it is `len`.
fn matches_shape(len: usize, frames: usize, columns: usize) -> Result<(), GridError> {
    if frames.checked_mul(columns) == Some(len) {
        Ok(())
    } else {
        Err(GridError::Shape {
            len,
            frames,
            columns,
        })
    }
}

/// A frames by columns grid borrowed read-only: row-major in one slice, `frames * columns` values.
///
/// Rows are frames and columns are of the axis `C`, and the accessors take the matching index
/// types, so the transposition that `at(usize, usize)` silently accepts does not compile here.
///
/// ```
/// use tutti_dsp_spectrum::{Bin, ColumnCount, ColumnIndex, FrameIndex, GridView};
///
/// let values = [0, 1, 2, 3, 10, 11, 12, 13]; // two frames of four bins
/// let grid = GridView::<i32, Bin>::new(&values, ColumnCount::new(4))?;
/// assert_eq!(grid.frames().get(), 2);
/// assert_eq!(grid.at(FrameIndex::new(1), ColumnIndex::new(2)), &12);
/// assert_eq!(grid.row(FrameIndex::new(0)).as_slice(), &[0, 1, 2, 3]);
/// # Ok::<(), tutti_dsp_spectrum::GridError>(())
/// ```
#[derive(Debug, PartialEq, Eq)]
pub struct GridView<'a, T, C: Axis = crate::Bin> {
    data: &'a [T],
    frames: FrameCount,
    columns: ColumnCount<C>,
}

impl<T, C: Axis> Clone for GridView<'_, T, C> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T, C: Axis> Copy for GridView<'_, T, C> {}

impl<'a, T, C: Axis> GridView<'a, T, C> {
    /// `data` as frames of `columns` columns: as many frames as fit exactly.
    ///
    /// # Errors
    ///
    /// [`GridError::PartialFrame`] if `data` is not a whole number of frames, which is any values
    /// at all for no columns. Nothing is truncated.
    pub fn new(data: &'a [T], columns: ColumnCount<C>) -> Result<Self, GridError> {
        let frames = FrameCount::new(whole_frames(data.len(), columns.get())?);
        Ok(Self {
            data,
            frames,
            columns,
        })
    }

    /// `data` as `frames` frames of `columns` columns, for the shape a grid with no columns
    /// cannot say from its length.
    ///
    /// # Errors
    ///
    /// [`GridError::Shape`] unless `data.len() == frames * columns`.
    pub fn with_frames(
        data: &'a [T],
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

    /// The number of frames, the time axis.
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

    /// The values, row-major, as the one slice they are: for an upload that wants the whole grid
    /// or a flat `frame * columns + column` index.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &'a [T] {
        self.data
    }

    /// The frame `frame`.
    ///
    /// # Panics
    ///
    /// If `frame` is past the last.
    #[inline]
    #[must_use]
    #[track_caller]
    pub fn row(&self, frame: FrameIndex) -> Spectrum<'a, T, C> {
        match self.get_row(frame) {
            Some(row) => row,
            None => panic!("frame {frame} is out of bounds for {} frames", self.frames),
        }
    }

    /// The frame `frame`, or `None` past the last.
    #[inline]
    #[must_use]
    pub fn get_row(&self, frame: FrameIndex) -> Option<Spectrum<'a, T, C>> {
        (frame.get() < self.frames.get()).then(|| {
            let start = frame.get() * self.columns.get();
            Spectrum::of_row(&self.data[start..start + self.columns.get()])
        })
    }

    /// The value at `(frame, column)`.
    ///
    /// Both axes are checked, not just the flattened offset: a column past the end of its frame
    /// lands inside the slice, and a flat bounds check would hand back a neighbouring frame's
    /// value.
    ///
    /// # Panics
    ///
    /// If either coordinate is out of range. [`get`](Self::get) checks instead.
    #[inline]
    #[must_use]
    #[track_caller]
    pub fn at(&self, frame: FrameIndex, column: ColumnIndex<C>) -> &'a T {
        match self.get(frame, column) {
            Some(value) => value,
            None => panic!(
                "grid index ({frame}, {column}) is outside {}x{}",
                self.frames, self.columns
            ),
        }
    }

    /// The value at `(frame, column)`, or `None` if either coordinate is out of range on its own
    /// axis.
    #[inline]
    #[must_use]
    pub fn get(&self, frame: FrameIndex, column: ColumnIndex<C>) -> Option<&'a T> {
        self.get_row(frame)?.get(column)
    }

    /// Every frame, in order. Always yields [`frames`](Self::frames) rows, also for a grid with
    /// no columns.
    #[inline]
    #[must_use]
    pub fn rows(&self) -> Rows<'a, T, C> {
        Rows {
            data: self.data,
            columns: self.columns.get(),
            front: 0,
            back: self.frames.get(),
            axis: PhantomData,
        }
    }

    /// Whether another grid has the same shape: the precondition of any elementwise work between
    /// the two.
    #[inline]
    #[must_use]
    pub fn has_same_shape<U>(&self, other: GridView<'_, U, C>) -> bool {
        self.frames == other.frames && self.columns == other.columns
    }
}

impl<'a, T, C: Open> GridView<'a, T, C> {
    /// The frames in `frames`, as a grid of the same columns.
    ///
    /// # Panics
    ///
    /// If the range is out of bounds.
    #[must_use]
    #[track_caller]
    pub fn slice(&self, frames: impl RangeBounds<usize>) -> GridView<'a, T, C> {
        let range = resolve(&frames, self.frames.get());
        let columns = self.columns.get();
        GridView {
            data: &self.data[range.start * columns..range.end * columns],
            frames: FrameCount::new(range.len()),
            columns: self.columns,
        }
    }
}

/// The frames of a grid, in order, each a [`Spectrum`].
#[derive(Debug)]
pub struct Rows<'a, T, C: Axis> {
    data: &'a [T],
    columns: usize,
    front: usize,
    back: usize,
    axis: PhantomData<fn() -> C>,
}

impl<T, C: Axis> Clone for Rows<'_, T, C> {
    fn clone(&self) -> Self {
        Self {
            data: self.data,
            columns: self.columns,
            front: self.front,
            back: self.back,
            axis: PhantomData,
        }
    }
}

impl<'a, T, C: Axis> Rows<'a, T, C> {
    fn row(&self, frame: usize) -> Spectrum<'a, T, C> {
        let start = frame * self.columns;
        Spectrum::of_row(&self.data[start..start + self.columns])
    }
}

impl<'a, T, C: Axis> Iterator for Rows<'a, T, C> {
    type Item = Spectrum<'a, T, C>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        (self.front < self.back).then(|| {
            let row = self.row(self.front);
            self.front += 1;
            row
        })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let left = self.back - self.front;
        (left, Some(left))
    }
}

impl<T, C: Axis> DoubleEndedIterator for Rows<'_, T, C> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        (self.front < self.back).then(|| {
            self.back -= 1;
            self.row(self.back)
        })
    }
}

impl<T, C: Axis> ExactSizeIterator for Rows<'_, T, C> {}

/// A frames by columns grid borrowed writable: the same shape as [`GridView`], the values
/// writable. The shape is fixed; writing changes values, never the length.
#[derive(Debug, PartialEq, Eq)]
pub struct GridViewMut<'a, T, C: Axis = crate::Bin> {
    data: &'a mut [T],
    frames: FrameCount,
    columns: ColumnCount<C>,
}

impl<'a, T, C: Axis> GridViewMut<'a, T, C> {
    /// `data` as frames of `columns` columns: as many frames as fit exactly.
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

    /// `data` as `frames` frames of `columns` columns.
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

    /// The same grid borrowed again for a shorter time, so that this one can be used after.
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

impl<'a, T, C: Axis> SpectrumMut<'a, T, C> {
    /// The value at `column`, borrowed for as long as the frame is.
    fn into_value(self, column: ColumnIndex<C>) -> Option<&'a mut T> {
        self.into_slice().get_mut(column.get())
    }
}

/// The frames of a grid, writable, in order, each a [`SpectrumMut`].
#[derive(Debug)]
pub struct RowsMut<'a, T, C: Axis> {
    rest: &'a mut [T],
    columns: usize,
    frames: usize,
    axis: PhantomData<fn() -> C>,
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
    #[must_use]
    pub fn filled(value: T, frames: FrameCount, columns: ColumnCount<C>) -> Self
    where
        T: Clone,
    {
        Self {
            data: alloc::vec![value; frames.get() * columns.get()],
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
