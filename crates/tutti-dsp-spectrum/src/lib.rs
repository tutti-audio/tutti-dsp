//! Types for spectrograms: a table of values with one row per time frame and one column per
//! frequency bin (or pitch class, cepstral coefficient or filterbank band). The kind of column is
//! part of the type, so a table of pitch classes cannot be passed where a table of frequency bins
//! is expected, and a frame index cannot be used as a column index. A row is one frame.
//!
//! - A [`Spectrum`] (read-only) or [`SpectrumMut`] is one frame: a borrowed run of columns.
//! - A [`GridView`], [`GridViewMut`] or [`Grid`] is frames by columns, row-major in one slice,
//!   borrowed or owned, with [`Rows`] and [`RowsMut`] to walk its frames.
//! - The column axis is a type parameter: [`Bin`] (a frequency bin), [`PitchClass`] (twelve
//!   columns, so a chroma grid cannot be built with another width), [`Coefficient`] or [`Band`].
//!   For example, a mel filterbank would take a `Spectrum<_, Bin>` and give a `Spectrum<_, Band>`,
//!   and a chroma grid could not be passed to it.
//! - Positions ([`FrameIndex`], [`ColumnIndex`]) and counts ([`FrameCount`], [`ColumnCount`]) are
//!   separate types, since a position and a length are different things.
//!   `ColumnCount::<Bin>::of_real_dft` is the number of bins of a transform of a real signal.
//! - [`magnitude()`] and [`phase()`] read a [`Complex`] bin, computed with `libm`.
//!
//! A view does not know the sample rate: functions that need the width of a bin in hertz take it as
//! an argument.
//!
//! The crate is `no_std` and needs only `alloc`, for the owned [`Grid`].
//!
//! # Examples
//!
//! The largest value of each frame:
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
/// A complex number (from the `num-complex` crate): the value of one bin of a Fourier transform.
pub use num_complex::Complex;

pub use spectrum::{Spectrum, SpectrumMut};

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
