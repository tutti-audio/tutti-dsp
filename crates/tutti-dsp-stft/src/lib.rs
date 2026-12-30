//! Change a sound frequency by frequency, or change its speed or pitch.
//!
//! The short-time Fourier transform (STFT) cuts a signal into short overlapping pieces and measures
//! the frequencies in each one. You can edit those measurements and turn them back into sound. That
//! is how noise removal, spectral filters and time stretching work.
//!
//! # Four words
//!
//! Take a 1.5 kHz sine sampled at 48 kHz.
//!
//! - A **frame** is a run of samples transformed together, here 1024 of them, or 21 ms.
//! - The **hop** is how much later the next frame starts, here 256 samples, so frames overlap.
//! - A **bin** is one of the frequencies a frame is measured at. Bin `k` is at `k * 48000 / 1024`,
//!   so bins are 46.875 Hz apart and the sine is exactly on bin 32.
//! - A **mask** is one gain per bin, multiplied into every frame: 1 keeps a bin, 0 removes it.
//!
//! # Quick start
//!
//! Add a 6 kHz tone, which is on bin 128, then remove it with a mask:
//!
#![cfg_attr(feature = "fft", doc = "```")]
#![cfg_attr(not(feature = "fft"), doc = "```ignore")]
//! use std::f64::consts::TAU;
//! use tutti_dsp_stft::tutti_buffers::{ChannelCount, Planes, PlanesMut};
//! use tutti_dsp_stft::tutti_units::{SampleRate, Samples};
//! use tutti_dsp_stft::{ColaGeometry, HopSize, Stft, StftGeometry, WindowLength};
//!
//! let geometry = StftGeometry::new(
//!     SampleRate::new(48_000.0).unwrap(),
//!     WindowLength::new(Samples::new(1_024)).unwrap(),
//!     HopSize::new(Samples::new(256)).unwrap(),
//! );
//! let mut stft = Stft::<f64>::new(ChannelCount::MONO, ColaGeometry::try_from(geometry)?);
//!
//! let tone = |hz: f64, n: usize| (TAU * hz * n as f64 / 48_000.0).sin();
//! let input: Vec<f64> = (0..4_096).map(|n| tone(1_500.0, n) + tone(6_000.0, n)).collect();
//! let mask: Vec<f64> = (0..513).map(|bin| if bin < 100 { 1.0 } else { 0.0 }).collect();
//! let mut output = vec![0.0; 4_096];
//! stft.process(Planes::mono(&input), PlanesMut::mono(&mut output), |_, mut spectra| {
//!     for mut row in spectra.rows_mut() {
//!         for (value, gain) in row.as_mut_slice().iter_mut().zip(&mask) {
//!             *value *= *gain;
//!         }
//!     }
//! })?;
//!
//! // Past the start, the output is the 1.5 kHz tone alone, one window late.
//! for n in 2_048..4_096 {
//!     assert!((output[n] - tone(1_500.0, n - 1_024)).abs() < 1e-9);
//! }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Which type should you use?
//!
//! | You want to | Use |
//! |---|---|
//! | edit bins of a stream, at the same speed | [`Stft`] |
//! | look at the frequencies of a whole recording | [`analyze`] |
//! | make a sound longer or shorter at the same pitch | [`PhaseVocoder`] |
//! | make a sound higher or lower | [`PitchShifter`] |
//! | play a recording in memory along your own path | [`PlacedVocoder`] |
//! | find drum hits and other sharp attacks | [`TransientDetector`] |
//! | only work out bins, frames and buffer sizes | [`StftGeometry`] |
//!
//! Ready-made masks, for noise removal among others, are in `tutti-dsp-spectral-mask`. Audio graph
//! nodes built on this crate are in `tutti-nodes-spectral`.
//!
//! # Why must the window and hop fit together?
//!
//! Each frame is faded at both ends by a window before its transform, and again after the inverse.
//! Where frames overlap, those fades must add up to a constant, or the volume wobbles. This is
//! "constant overlap-add". The streaming types take a [`ColaGeometry`], which has checked it.
//!
//! With the default Hann window, the hop must divide the window length at least four times over. A
//! Kaiser window never adds up exactly, so you choose how much ripple to allow:
//!
//! ```
//! use tutti_dsp_stft::{HopSize, StftGeometry, WindowLength};
//! use tutti_dsp_window::{KaiserBeta, KaiserWindow};
//! use tutti_units::{Normalized, SampleRate, Samples};
//!
//! let geometry = StftGeometry::new(
//!     SampleRate::new(48_000.0).unwrap(),
//!     WindowLength::new(Samples::new(1_024)).unwrap(),
//!     HopSize::new(Samples::new(1_024)).unwrap(),
//! )
//! .with_window(KaiserWindow::new(KaiserBeta::new(8.0).unwrap()));
//! // Beta 8 leaves a ripple of 1e-2 at an overlap of 4 and 2e-6 at 8.
//! let hop = geometry.hop_within(Normalized::new(1e-3).unwrap()).unwrap();
//! assert_eq!(hop.get(), Samples::new(128));
//! ```
//!
//! # How do I change speed?
//!
//! A stretch of 2 gives a sound twice as long at the same pitch:
//!
#![cfg_attr(feature = "fft", doc = "```")]
#![cfg_attr(not(feature = "fft"), doc = "```ignore")]
//! use tutti_buffers::{ChannelCount, Planes, PlanesMut};
//! use tutti_dsp_stft::{ColaGeometry, HopSize, PhaseVocoder, StftGeometry, WindowLength};
//! use tutti_units::{SampleRate, Samples, StretchFactor};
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
//! let counts = vocoder.process(Planes::mono(&source), PlanesMut::mono(&mut out)).unwrap();
//! assert_eq!((counts.consumed.get(), counts.produced.get()), (needed, 512));
//! ```
//!
//! # What do the streaming types share?
//!
//! [`Stft`], [`PhaseVocoder`] and [`PitchShifter`] are pulled by their output. You say how much you
//! want, and they take the input that needs.
//!
//! - `process` fills an output block and reports how much input it took.
//! - `input_needed` says how much input the next block takes.
//! - `latency` is the delay from input to output. `tail` is how long output continues after it.
//! - `finish` brings out the last window of a stream.
//! - `start_at_history` and `discard` start in the middle of a signal you already have.
//!
//! A call returns counts as [`StreamCounts`]. None of these allocate after `new`, apart from what
//! your own hook does. A block with the wrong number of channels is an error and nothing changes.
//! [`FftFloat`] limits the sample type to `f32` or `f64`.
//!
//! # Background
//!
//! The methods follow Julius O. Smith, *Spectral Audio Signal Processing*: "Time-Frequency
//! Displays", "Overlap-Add (OLA) STFT Processing", "Filter Bank View of the STFT" and "Time Scale
//! Modification".
//!
//! # Features
//!
//! - `fft` (off by default): the transform and everything that runs audio: `Stft`, `analyze`,
//!   `PhaseVocoder`, `PlacedVocoder`, `TransientDetector` and `PitchShifter`. It needs `std`,
//!   because the FFT does. Without it the crate is `no_std` with `alloc`, and has the geometry and
//!   its error.
//! - `serde` (off by default): `Serialize` and `Deserialize` for the geometry, its window, the pitch
//!   shift and, with `fft`, `Transients`. It does not need `std`.
//!
//! The other crates whose types appear here are re-exported, such as [`tutti_units`], so your
//! `Cargo.toml` does not have to list them.
//!
#![cfg_attr(feature = "fft", doc = "[`Stft`]: Stft")]
#![cfg_attr(not(feature = "fft"), doc = "[`Stft`]: #features")]
#![cfg_attr(feature = "fft", doc = "[`analyze`]: analyze()")]
#![cfg_attr(not(feature = "fft"), doc = "[`analyze`]: #features")]
#![cfg_attr(feature = "fft", doc = "[`PhaseVocoder`]: PhaseVocoder")]
#![cfg_attr(not(feature = "fft"), doc = "[`PhaseVocoder`]: #features")]
#![cfg_attr(feature = "fft", doc = "[`PitchShifter`]: PitchShifter")]
#![cfg_attr(not(feature = "fft"), doc = "[`PitchShifter`]: #features")]
#![cfg_attr(feature = "fft", doc = "[`PlacedVocoder`]: PlacedVocoder")]
#![cfg_attr(not(feature = "fft"), doc = "[`PlacedVocoder`]: #features")]
#![cfg_attr(feature = "fft", doc = "[`TransientDetector`]: TransientDetector")]
#![cfg_attr(not(feature = "fft"), doc = "[`TransientDetector`]: #features")]
#![cfg_attr(feature = "fft", doc = "[`StreamCounts`]: tutti_buffers::StreamCounts")]
#![cfg_attr(not(feature = "fft"), doc = "[`StreamCounts`]: #features")]
#![cfg_attr(feature = "fft", doc = "[`FftFloat`]: FftFloat")]
#![cfg_attr(not(feature = "fft"), doc = "[`FftFloat`]: #features")]
#![forbid(unsafe_code)]
#![cfg_attr(not(any(test, feature = "fft")), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod error;
mod geometry;
#[cfg(feature = "fft")]
mod pitch;
#[cfg(feature = "fft")]
mod placed;
#[cfg(all(test, feature = "serde"))]
mod serde_tests;
#[cfg(feature = "fft")]
mod stft;
#[cfg(all(test, feature = "fft"))]
mod testing;
#[cfg(feature = "fft")]
mod transient;
#[cfg(feature = "fft")]
mod vocoder;

pub use error::StftError;
pub use geometry::{ColaGeometry, HopSize, StftGeometry, StftWindow, WindowLength};
#[cfg(feature = "fft")]
pub use pitch::{PitchShift, PitchShifter};
#[cfg(feature = "fft")]
pub use placed::{
    Frame, HopOffset, PlaceError, Placed, PlacedReads, PlacedVocoder, TransientError, Transients,
};
#[cfg(feature = "fft")]
pub use stft::{Stft, analyze};
#[cfg(feature = "fft")]
pub use transient::{Scan, TransientDetector};
#[cfg(feature = "fft")]
pub use tutti_spectrum::FftFloat;
#[cfg(feature = "fft")]
pub use vocoder::PhaseVocoder;

/// The channel counts and sample views this crate takes, re-exported.
#[cfg(feature = "fft")]
pub use tutti_buffers;

/// The window shapes a transform takes, re-exported.
pub use tutti_dsp_window;

/// The spectrum grids and frame counts this crate reads and writes, re-exported.
pub use tutti_spectrum;

/// The units this crate's methods take and return, re-exported.
pub use tutti_units;

/// [`StatefulProcessor`](tutti_dsp_processor::StatefulProcessor), how a runner skips the silence of
/// a processor, re-exported.
#[cfg(feature = "fft")]
pub use tutti_dsp_processor;

// The README's examples are compiled as tests.
#[cfg(all(doctest, feature = "fft"))]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
