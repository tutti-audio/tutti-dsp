//! Monophonic pitch tracking: the fundamental frequency of one voice or instrument at a time.
//!
//! - [`Yin`] is the detector of de Cheveigne and Kawahara (2002), *J. Acoust. Soc. Am.* 111(4):
//!   the difference function by FFT, its cumulative mean normalized form, an absolute threshold
//!   and parabolic interpolation. It reads one frame, which the caller cuts, and returns a
//!   [`PitchReading`]: a frequency with a certainty, or unvoiced. It allocates nothing after
//!   [`Yin::new`].
//!
//! There is no framing driver: the caller cuts the frames, at the hop it wants.
//!
//! The crate needs `std`: the difference function is taken through the FFT of
//! `tutti-dsp-analysis`'s `fft` feature.
//!
//! # Examples
//!
//! ```
//! use tutti_dsp_pitch::{PitchReading, Yin, YinConfig};
//! use tutti_units::SampleRate;
//!
//! let rate = SampleRate::new(48_000.0).unwrap();
//! let mut yin = Yin::new(YinConfig::new(rate)).unwrap();
//! let silence = vec![0.0f32; yin.frame_len().get()];
//! assert_eq!(yin.process(&silence).unwrap(), PitchReading::Unvoiced);
//! ```
#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod reading;
mod yin;

pub use reading::PitchReading;
pub use yin::{MAX_PERIOD, Yin, YinConfig, YinError};

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
