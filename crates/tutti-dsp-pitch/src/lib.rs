//! Monophonic pitch tracking: the fundamental frequency of one voice or instrument at a time.
//!
//! - [`Yin`] is the detector of de Cheveigne and Kawahara (2002), *J. Acoust. Soc. Am.* 111(4):
//!   the difference function by FFT, its cumulative mean normalized form, an absolute threshold
//!   and parabolic interpolation. It reads one frame, which the caller cuts, and returns a
//!   [`PitchReading`]: a frequency with a certainty, or unvoiced. It allocates nothing after
//!   [`Yin::new`].
//! - [`Pyin`] is the tracker of Mauch and Dixon (2014): the same difference function read under a
//!   Beta prior on the threshold, which gives each frame pitch candidates with probabilities, and a
//!   two-layer (voiced and unvoiced) hidden Markov model decoded over the whole track by Viterbi.
//!   It is offline: it takes the frames of a track and returns a [`PitchReading`] for each.
//! - [`median_filter`] and [`penalize_jumps`] clean a track of readings, a
//!   [`Series`](tutti_spectrum::Series) with one per frame: the first removes a lone octave error
//!   by a median over neighbouring frames, the second lowers the certainty of a frame that leaps
//!   further than a melodic line does.
//!
//! There is no framing driver: the caller cuts the frames, at the hop it wants.
//!
//! The crate needs `std`: it computes the difference function with the FFT of `tutti-dsp-analysis`
//! (its `fft` feature). It has no `unsafe`, builds for `wasm32-unknown-unknown`, and depends on
//! `tutti-units`, `tutti-spectrum`, `tutti-dsp-analysis`, `libm` and `thiserror`.
//!
//! # Features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` of the settings of the two detectors and their range-checked values. The crate needs `std` with or without it.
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

mod filter;
mod pyin;
mod reading;
mod yin;

#[cfg(all(test, feature = "serde"))]
mod serde_tests;

pub use filter::{median_filter, penalize_jumps};
pub use pyin::{
    MAX_FRAMES, Pyin, PyinConfig, PyinError, SwitchProbability, ThresholdMean, TransitionWidth,
};
pub use reading::PitchReading;
pub use yin::{MAX_PERIOD, Yin, YinConfig, YinError, YinThreshold};

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
