//! Errors from building a grid or a frame.

/// The error from building a [`Grid`](crate::Grid), [`GridView`](crate::GridView),
/// [`Spectrum`](crate::Spectrum) or [`ColumnCount`](crate::ColumnCount) with a shape that does not
/// fit. The constructors return it rather than truncate or pad the data.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum GridError {
    /// The data's length is not `frames * columns`.
    #[error("{len} values do not make a grid of {frames} frames by {columns} columns")]
    Shape {
        /// The values given.
        len: usize,
        /// The frames asked for.
        frames: usize,
        /// The columns asked for.
        columns: usize,
    },
    /// The data is not a whole number of frames: its length is not a multiple of the columns (any
    /// data at all is a partial frame of zero columns).
    #[error("{len} values are not whole frames of {columns} columns")]
    PartialFrame {
        /// The values given.
        len: usize,
        /// The columns of a frame.
        columns: usize,
    },
    /// A frame has a different number of columns than the axis requires (a
    /// [`PitchClass`](crate::PitchClass) frame has twelve) or than the grid it is added to.
    #[error("a {axis} frame has {found} columns; {expected} are needed")]
    Width {
        /// The name of the axis.
        axis: &'static str,
        /// The columns needed.
        expected: usize,
        /// The columns the frame has.
        found: usize,
    },
}
