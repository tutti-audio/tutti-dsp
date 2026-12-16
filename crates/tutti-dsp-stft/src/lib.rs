//! The short-time Fourier transform, as in Julius O. Smith, *Spectral Audio Signal Processing*,
//! chapters 8 to 11: "Time-Frequency Displays", "Overlap-Add (OLA) STFT Processing", "Filter Bank
//! View of the STFT" and the application "Time Scale Modification".
//!
//! - [`StftGeometry`] is the window length ([`WindowLength`]), the hop size ([`HopSize`]), the
//!   window and the sample rate of a transform, with the arithmetic of its frames and bins: the
//!   bin a frequency falls on, the frames over a signal, the gain a window leaves on a sinusoid.
//! - [`ColaGeometry`] is a geometry whose squared window is constant-overlap-add, which an
//!   overlap-add synthesis needs to return its input. The conversion refuses the others with a
//!   [`StftError`].
//! - [`PhaseVocoder`] is the streaming phase vocoder of the chapter's "Time Scale Modification":
//!   it lengthens or shortens its input by a [`StretchFactor`] without moving its pitch,
//!   over any number of channels, pulled by its output. [`StretchFactor`] is what it is
//!   retargeted with and [`StreamCounts`] what a call moved.
//!
//! A pitch shift is a time-scale modification followed by a resampling, and the resampling is the
//! caller's (a `rubato` resampler, or `tutti-dsp-interpolation` for a cubic read): the vocoder
//! changes the duration only.
//!
//! The crate needs `std`: the FFT of `realfft` does.
//!
//! # Examples
//!
//! A stream stretched to twice its length:
//!
//! ```
//! use tutti_buffers::{ChannelCount, Planes, PlanesMut};
//! use tutti_dsp_stft::{
//!     ColaGeometry, HopSize, PhaseVocoder, StftGeometry, StretchFactor, WindowLength,
//! };
//! use tutti_units::{SampleRate, Samples};
//!
//! let geometry = StftGeometry::new(
//!     SampleRate::new(48_000.0).unwrap(),
//!     WindowLength::new(Samples::new(1_024)).unwrap(),
//!     HopSize::new(Samples::new(256)).unwrap(),
//! );
//! let mut vocoder =
//!     PhaseVocoder::<f32>::new(ChannelCount::MONO, ColaGeometry::try_from(geometry).unwrap());
//! vocoder.retarget(StretchFactor::new(2.0).unwrap());
//!
//! // Ask what 512 output frames take, read that much of the source, and process.
//! let needed = vocoder.input_needed(Samples::new(512)).get();
//! let source = vec![0.25f32; needed];
//! let mut out = vec![0.0f32; 512];
//! let counts = vocoder.process(Planes::mono(&source), PlanesMut::mono(&mut out));
//! assert_eq!((counts.consumed.get(), counts.produced.get()), (needed, 512));
//! ```
#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod error;
mod geometry;
mod stretch;
mod vocoder;

pub use error::StftError;
pub use geometry::{ColaGeometry, HopSize, StftGeometry, WindowLength};
pub use stretch::StretchFactor;
pub use vocoder::{PhaseVocoder, StreamCounts};

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
