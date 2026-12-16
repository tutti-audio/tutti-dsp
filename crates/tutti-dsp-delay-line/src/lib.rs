//! Delay lines, as in Julius O. Smith, *Physical Audio Signal Processing* (chapter 2, "Delay
//! Lines", "Comb Filters", "Allpass Filters"; chapter 4, "Delay-Line Interpolation").
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod line;
#[cfg(test)]
mod testing;

pub use line::{DelayLine, InterpolationMode};

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
