//! The short-time Fourier transform, as in Julius O. Smith, *Spectral Audio Signal Processing*,
//! after the chapters "Time-Frequency Displays", "Overlap-Add (OLA) STFT Processing", "Filter Bank
//! View of the STFT" and the application "Time Scale Modification".
//!
//! - [`StftGeometry`] is the window length ([`WindowLength`]), the hop size ([`HopSize`]), the
//!   window and the sample rate of a transform, with the arithmetic of its frames and bins: the
//!   bin a frequency falls on, the frames over a signal, the gain a window leaves on a sinusoid.
//! - [`ColaGeometry`] is a geometry whose squared window is constant-overlap-add, which an
//!   overlap-add synthesis needs to return its input. The conversion refuses the others with a
//!   [`StftError`]. A Kaiser window ([`StftWindow`]) is not exactly constant-overlap-add at any
//!   hop: [`StftGeometry::hop_within`] finds the widest hop whose [`ripple`](StftGeometry::ripple)
//!   is under a bound, and [`ColaGeometry::within`] converts under it.
#![cfg_attr(
    feature = "fft",
    doc = " - [`Stft`] is the streaming transform: analysis, a hook over the bins of each frame, and\n   synthesis, over any number of channels, which takes the input it needs for the output asked of it\n   ([`Stft::input_needed`] gives the count). A hook that leaves the bins alone\n   returns the input one window late; a hook that changes them is a spectral effect (a gate, a\n   freeze, a denoiser, a channel vocoder). [`analyze`] is its one-shot form: the transform of\n   every frame of a signal, as a [`Grid`](tutti_spectrum::Grid) of the spectral views of\n   `tutti-spectrum`."
)]
#![cfg_attr(
    not(feature = "fft"),
    doc = " - `Stft` is the streaming transform: analysis, a hook over the bins of each frame, and\n   synthesis, over any number of channels, which takes the input it needs for the output asked of it\n   (`Stft::input_needed` gives the count). A hook that leaves the bins alone\n   returns the input one window late; a hook that changes them is a spectral effect (a gate, a\n   freeze, a denoiser, a channel vocoder). `analyze` is its one-shot form: the transform of\n   every frame of a signal, as a `Grid` of the spectral views of\n   `tutti-spectrum`."
)]
#![cfg_attr(
    feature = "fft",
    doc = " - [`PhaseVocoder`] is the transform and a phase handling, the streaming phase vocoder of the\n   chapter's \"Time Scale Modification\": it lengthens or shortens its input by a\n   [`StretchFactor`](tutti_units::StretchFactor) without moving its pitch, with one phase\n   solution (identity phase locking, Laroche and Dolson) shared between the channels."
)]
#![cfg_attr(
    not(feature = "fft"),
    doc = " - `PhaseVocoder` is the transform and a phase handling, the streaming phase vocoder of the\n   chapter's \"Time Scale Modification\": it lengthens or shortens its input by a\n   `StretchFactor` without moving its pitch, with one phase\n   solution (identity phase locking, Laroche and Dolson) shared between the channels."
)]
#![cfg_attr(
    feature = "fft",
    doc = " - [`PlacedVocoder`] is the phase vocoder for a signal at random access: the caller places\n   every analysis frame, so its path through the signal is its own, and primes a start so that the\n   first output frame wanted is as full as any."
)]
#![cfg_attr(
    not(feature = "fft"),
    doc = " - `PlacedVocoder` is the phase vocoder for a signal at random access: the caller places\n   every analysis frame, so its path through the signal is its own, and primes a start so that the\n   first output frame wanted is as full as any."
)]
#![cfg_attr(
    feature = "fft",
    doc = " - [`TransientDetector`] finds the attacks of a signal ahead of the frames, and a `PlacedVocoder`\n   told of one keeps it whole: one copy, where the path puts it (phase reset, after Röbel)."
)]
#![cfg_attr(
    not(feature = "fft"),
    doc = " - `TransientDetector` finds the attacks of a signal ahead of the frames, and a `PlacedVocoder`\n   told of one keeps it whole: one copy, where the path puts it (phase reset, after Röbel)."
)]
#![cfg_attr(
    feature = "fft",
    doc = " - [`PitchShifter`] is a phase vocoder and a cubic read of its output\n   ([`cubic_hermite`](tutti_dsp_interpolation::cubic_hermite)): a shift by a [`PitchShift`] of up\n   to two octaves either way, independent of the stretch, so the two combine. It keeps `n` frames\n   in giving `n` out at any shift, with a fixed lead, and reports a total\n   [`latency`](PitchShifter::latency)."
)]
#![cfg_attr(
    not(feature = "fft"),
    doc = " - `PitchShifter` is a phase vocoder and a cubic read of its output\n   (`cubic_hermite`): a shift by a `PitchShift` of up\n   to two octaves either way, independent of the stretch, so the two combine. It keeps `n` frames\n   in giving `n` out at any shift, with a fixed lead, and reports a total\n   `latency`."
)]
#![cfg_attr(
    feature = "fft",
    doc = " - [`FftFloat`] is the one float bound of the generic types: `f32` or `f64`, sealed."
)]
#![cfg_attr(
    not(feature = "fft"),
    doc = " - `FftFloat` is the one float bound of the generic types: `f32` or `f64`, sealed."
)]
//!
#![cfg_attr(
    feature = "fft",
    doc = " [`StreamCounts`](tutti_buffers::StreamCounts) is what a call of a stream moved. Each stream ends at the last input frame:\n `finish` brings out the last window of it, and `start_at_history` and `discard` start a stream on a signal's\n own history without the silence that leads a fresh one."
)]
#![cfg_attr(
    not(feature = "fft"),
    doc = " `StreamCounts` is what a call of a stream moved. Each stream ends at the last input frame:\n `finish` brings out the last window of it, and `start_at_history` and `discard` start a stream on a signal's\n own history without the silence that leads a fresh one."
)]
//!
#![cfg_attr(
    feature = "fft",
    doc = " [`Stft`], [`PhaseVocoder`] and [`PitchShifter`] report their ring-out as a [`Tail`](tutti_units::Tail)\n (`tail`), beside the `latency` of the window: after an input impulse has come out at its\n latency, the response a hook can give lasts a window less one frame (exactly, for [`Stft`]; a\n ceiling that follows the stretch and the shift for the other two), then the output is exactly\n silent."
)]
#![cfg_attr(
    not(feature = "fft"),
    doc = " `Stft`, `PhaseVocoder` and `PitchShifter` report their ring-out as a `Tail`\n (`tail`), beside the `latency` of the window: after an input impulse has come out at its\n latency, the response a hook can give lasts a window less one frame (exactly, for `Stft`; a\n ceiling that follows the stretch and the shift for the other two), then the output is exactly\n silent."
)]
//!
//! The crate is `no_std` and needs only `alloc`, for the window table of a geometry. The `fft`
//! feature adds the transform, the phase vocoder and the pitch shifter and makes the crate `std`,
//! because the FFT is.
//!
//! # Features
//!
//! - `fft` (off by default): `Stft`, `analyze`, `PhaseVocoder`, `PlacedVocoder`,
//!   `TransientDetector` and `PitchShifter`. The real FFT needs `std`, so the feature makes the
//!   crate `std`; without it the crate is the `no_std` geometry (`StftGeometry`, `ColaGeometry`)
//!   and its error.
//! - `serde` (off by default): `Serialize` and `Deserialize` of the geometry, its window, the pitch
//!   shift and, with `fft`, `Transients`. It enables no `std`.
//!
//! # Examples
//!
//! The overlap of a Kaiser window, which no hop makes exactly constant-overlap-add, found by the
//! ripple it leaves:
//!
//! ```
//! use tutti_dsp_stft::{ColaGeometry, HopSize, StftGeometry, WindowLength};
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
#![cfg_attr(
    feature = "fft",
    doc = "A stream stretched to twice its length:\n\n```\nuse tutti_buffers::{ChannelCount, Planes, PlanesMut};\nuse tutti_dsp_stft::{ColaGeometry, HopSize, PhaseVocoder, StftGeometry, WindowLength};\nuse tutti_units::{SampleRate, Samples, StretchFactor};\n\nlet geometry = StftGeometry::new(\n    SampleRate::new(48_000.0).unwrap(),\n    WindowLength::new(Samples::new(1_024)).unwrap(),\n    HopSize::new(Samples::new(256)).unwrap(),\n);\nlet mut vocoder =\n    PhaseVocoder::<f32>::new(ChannelCount::MONO, ColaGeometry::try_from(geometry).unwrap());\nvocoder.retarget(StretchFactor::new(2.0).unwrap());\n\n// Ask what 512 output frames take, read that much of the source, and process.\nlet needed = vocoder.input_needed(Samples::new(512)).get();\nlet source = vec![0.25f32; needed];\nlet mut out = vec![0.0f32; 512];\nlet counts = vocoder.process(Planes::mono(&source), PlanesMut::mono(&mut out)).unwrap();\nassert_eq!((counts.consumed.get(), counts.produced.get()), (needed, 512));\n```"
)]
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
pub use placed::{Frame, HopOffset, PlaceError, Placed, PlacedVocoder, TransientError, Transients};
#[cfg(feature = "fft")]
pub use stft::{Stft, analyze};
#[cfg(feature = "fft")]
pub use transient::{Scan, TransientDetector};
#[cfg(feature = "fft")]
pub use tutti_spectrum::FftFloat;
#[cfg(feature = "fft")]
pub use vocoder::PhaseVocoder;

// The README's examples are compiled as tests.
#[cfg(all(doctest, feature = "fft"))]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
