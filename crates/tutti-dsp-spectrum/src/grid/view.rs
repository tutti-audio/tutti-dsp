//! [`GridView`], a read-only view of a grid, and [`Rows`], its frames.

use core::marker::PhantomData;
use core::ops::{Index, RangeBounds};

use super::{matches_shape, whole_frames};
use crate::range::resolve;
use crate::{Axis, ColumnCount, ColumnIndex, Dynamic, FrameCount, FrameIndex, GridError, Spectrum};

/// A read-only view of a grid: `frames * columns` values stored row-major (frame by frame) in one
/// slice. Rows are frames and columns are of the axis `C`. Indexing takes a [`FrameIndex`] and a
/// [`ColumnIndex`], so passing them in the wrong order does not compile.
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
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct GridView<'a, T, C: Axis = crate::Bin> {
    pub(super) data: &'a [T],
    pub(super) frames: FrameCount,
    pub(super) columns: ColumnCount<C>,
}

impl<T, C: Axis> Clone for GridView<'_, T, C> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T, C: Axis> Copy for GridView<'_, T, C> {}

impl<'a, T, C: Axis> GridView<'a, T, C> {
    /// Views `data` as frames of `columns` values each: as many frames as fit exactly.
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

    /// Views `data` as `frames` frames of `columns` values each. This is the only way to make a
    /// grid with zero columns (and so no values) but a number of frames.
    ///
    /// ```
    /// use tutti_dsp_spectrum::{Bin, ColumnCount, FrameCount, GridView};
    ///
    /// let grid = GridView::<f32, Bin>::with_frames(&[], FrameCount::new(5), ColumnCount::new(0))?;
    /// assert_eq!(grid.rows().count(), 5);
    /// # Ok::<(), tutti_dsp_spectrum::GridError>(())
    /// ```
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

    /// Returns the number of frames, the time axis.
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

    /// Returns `true` if the grid holds no values at all. A grid with frames but no columns is
    /// empty.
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
    /// The column is checked against its own frame, not only against the whole slice.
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

impl<'a, T, C: Dynamic> GridView<'a, T, C> {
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

impl<T, C: Axis> Index<(FrameIndex, ColumnIndex<C>)> for GridView<'_, T, C> {
    type Output = T;

    /// The value at `(frame, column)`.
    ///
    /// # Panics
    ///
    /// If either coordinate is out of range.
    #[inline]
    #[track_caller]
    fn index(&self, (frame, column): (FrameIndex, ColumnIndex<C>)) -> &T {
        self.at(frame, column)
    }
}

impl<'a, T, C: Axis> IntoIterator for &GridView<'a, T, C> {
    type Item = Spectrum<'a, T, C>;
    type IntoIter = Rows<'a, T, C>;

    fn into_iter(self) -> Rows<'a, T, C> {
        self.rows()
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

#[cfg(test)]
mod tests;
