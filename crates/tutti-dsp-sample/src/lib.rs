//! Reading a stored sample at a fractional position that moves by a rate.
//!
//! After Julius O. Smith, *Digital Audio Resampling Home Page*,
//! <https://ccrma.stanford.edu/~jos/resample/>. A *frame* is one sample of every channel.
//! [`ReadRate`] is how far the position moves for each output frame, in frames of the sample.
//!
//! It depends on `tutti-units`, is `no_std` and has no `unsafe`.
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

mod rate;

pub use rate::ReadRate;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
