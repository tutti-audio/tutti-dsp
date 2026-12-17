//! The short-time Fourier transform, as in Julius O. Smith, *Spectral Audio Signal Processing*,
//! after the chapters "Time-Frequency Displays", "Overlap-Add (OLA) STFT Processing", "Filter Bank
//! View of the STFT" and the application "Time Scale Modification".
//!
//! - [`StftGeometry`] is the window length ([`WindowLength`]), the hop size ([`HopSize`]), the
//!   window and the sample rate of a transform, with the arithmetic of its frames and bins: the
//!   bin a frequency falls on, the frames over a signal, the gain a window leaves on a sinusoid.
//! - [`ColaGeometry`] is a geometry whose squared window is constant-overlap-add, which an
//!   overlap-add synthesis needs to return its input. The conversion refuses the others with a
//!   [`StftError`]. A Kaiser window ([`StftWindow`]) is not exactly constant-overlap-add at any hop:
//!   [`StftGeometry::hop_within`] finds the widest hop whose [`ripple`](StftGeometry::ripple) is under
//!   a bound, and [`ColaGeometry::within`] converts under it.
//! - [`Stft`] is the streaming transform: analysis, a hook over the bins of each frame, and
//!   synthesis, over any number of channels, which takes the input it needs for the output asked of it
//!   ([`Stft::input_needed`] gives the count). A hook that leaves the bins alone
//!   returns the input one window late; a hook that changes them is a spectral effect (a gate, a
//!   freeze, a denoiser, a channel vocoder). [`analyze`] is its one-shot form: the transform of
//!   every frame of a signal, as a [`Grid`](tutti_spectrum::Grid) of the spectral views of
//!   `tutti-spectrum`.
//! - [`PhaseVocoder`] is the transform and a phase handling, the streaming phase vocoder of the
//!   chapter's "Time Scale Modification": it lengthens or shortens its input by a
//!   [`StretchFactor`](tutti_units::StretchFactor) without moving its pitch, with one phase
//!   solution (identity phase locking, Laroche and Dolson) shared between the channels.
//! - [`PitchShifter`] is a phase vocoder and a cubic read of its output
//!   ([`cubic_hermite`](tutti_dsp_interpolation::cubic_hermite)): a shift by a [`PitchShift`] of up
//!   to two octaves either way, independent of the stretch, so the two combine. It keeps `n` frames
//!   in giving `n` out at any shift, with a fixed lead, and reports a total
//!   [`latency`](PitchShifter::latency).
//! - [`FftFloat`] is the one float bound of the generic types: `f32` or `f64`, sealed.
//!
//! [`StreamCounts`] is what a call of a stream moved. Each stream ends at the last input frame:
//! `finish` brings out the last window of it, and `start_at_history` and `discard` start a stream on a signal's
//! own history without the silence that leads a fresh one.
//!
//! [`Stft`], [`PhaseVocoder`] and [`PitchShifter`] report their ring-out as a [`Tail`](tutti_units::Tail)
//! (`tail`), beside the `latency` of the window: after an input impulse has come out at its
//! latency, the response a hook can give lasts a window less one frame (exactly, for [`Stft`]; a
//! ceiling that follows the stretch and the shift for the other two), then the output is exactly
//! silent.
//!
//! The crate needs `std`: the FFT of `realfft` does.
//!
//! # Examples
//!
//! A stream stretched to twice its length:
//!
//! ```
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
#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod error;
mod geometry;
mod pitch;
mod stft;
#[cfg(test)]
mod testing;
mod vocoder;

pub use error::StftError;
pub use geometry::{ColaGeometry, HopSize, StftGeometry, StftWindow, WindowLength};
pub use pitch::{PitchShift, PitchShifter};
pub use stft::{Stft, StreamCounts, analyze};
pub use tutti_spectrum::FftFloat;
pub use vocoder::PhaseVocoder;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
