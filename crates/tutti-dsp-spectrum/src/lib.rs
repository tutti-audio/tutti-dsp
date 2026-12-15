//! Typed spectral data: the frames of a spectrogram, with the axis of their columns in the type,
//! as [`tutti-buffers`](https://docs.rs/tutti-buffers)' views are for audio.
//!
//! - A [`Spectrum`] (read-only) or [`SpectrumMut`] is one frame: a borrowed run of columns.
//! - A [`GridView`], [`GridViewMut`] or [`Grid`] is frames by columns, row-major in one slice,
//!   borrowed or owned, with [`Rows`] and [`RowsMut`] to walk its frames.
//! - The column axis is a type parameter: [`Bin`] (a frequency bin), [`PitchClass`] (twelve
//!   columns, so a chroma grid cannot be built with another width), [`Coefficient`] or [`Band`].
//!   A mel filterbank takes a `Spectrum<_, Bin>` and gives a `Spectrum<_, Band>`; a chroma grid
//!   cannot be passed to it.
//! - [`FrameIndex`] and [`FrameCount`], [`ColumnIndex`] and [`ColumnCount`] are the positions and
//!   counts, in the pairs of `ChannelIndex` and `ChannelCount`. `ColumnCount::<Bin>::of_real_dft`
//!   is the bins of a transform of a real signal.
//! - [`magnitude()`] and [`phase()`] read a [`Complex`] bin, with `libm`, the same on every platform.
//!
//! A view holds no sample rate: the width of a bin in hertz is an argument of whatever needs it.
//!
//! The crate is `no_std` and needs only `alloc`, for the owned [`Grid`].
//!
//! ```
//! use tutti_dsp_spectrum::{Bin, ColumnCount, ColumnIndex, FrameCount, FrameIndex, Grid};
//!
//! let mut grid = Grid::<f32, Bin>::filled(0.0, FrameCount::new(2), ColumnCount::new(4));
//! *grid.get_mut(FrameIndex::new(1), ColumnIndex::new(3)).unwrap() = 1.0;
//! let peaks: Vec<f32> = grid
//!     .rows()
//!     .map(|row| row.iter().copied().fold(0.0, f32::max))
//!     .collect();
//! assert_eq!(peaks, [0.0, 1.0]);
//! ```
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

extern crate alloc;

mod axis;
mod column;
mod error;
mod frame;
mod grid;
mod magnitude;
mod range;
mod spectrum;

pub use axis::{Axis, Band, Bin, Coefficient, Dynamic, PitchClass};
pub use column::{ColumnCount, ColumnIndex};
pub use error::GridError;
pub use frame::{FrameCount, FrameIndex};
pub use grid::{Grid, GridView, GridViewMut, Rows, RowsMut};
pub use magnitude::{magnitude, phase};
/// The complex number a bin of a transform is.
pub use num_complex::Complex;
pub use spectrum::{Spectrum, SpectrumMut};
