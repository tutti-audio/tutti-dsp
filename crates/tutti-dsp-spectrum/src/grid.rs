//! Two-dimensional spectral data: frames (rows, in time order) by columns (frequency bins, pitch
//! classes and so on), stored row-major in one slice. [`GridView`] and [`GridViewMut`] borrow one,
//! [`Grid`] owns one, and [`Rows`] and [`RowsMut`] walk its frames.

mod owned;
#[cfg(test)]
mod testing;
mod view;
mod view_mut;

use crate::GridError;

pub use owned::Grid;
pub use view::{GridView, Rows};
pub use view_mut::{GridViewMut, RowsMut};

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
