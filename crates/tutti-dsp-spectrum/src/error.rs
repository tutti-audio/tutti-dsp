//! [`GridError`], what a shape that does not fit its data is refused with.

/// A grid or a frame that does not have the shape asked for.
///
/// A constructor returns it instead of shortening or padding the data to make it fit.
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
    /// The data is not a whole number of frames: its length is not a multiple of the columns, or
    /// there are no columns and there are values.
    #[error("{len} values are not whole frames of {columns} columns")]
    PartialFrame {
        /// The values given.
        len: usize,
        /// The columns of a frame.
        columns: usize,
    },
    /// A frame has other columns than its axis or its grid takes.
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
