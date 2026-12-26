//! Finds the key and the chords of a piece of music.
//!
//! Music is built from twelve notes, C to B, which repeat in every octave. Which of them sound
//! tells you the chord being played, and over a whole piece, the *key*: the home note and whether
//! it is major or minor.
//!
//! # Quick start
//!
//! The notes of a scale are enough to name a key. A *chroma* is a list of twelve numbers, one for
//! each note from C, saying how strongly it sounds:
//!
//! ```
//! use tutti_dsp_tonal::tutti_music::{Key, Mode, PitchClass};
//! use tutti_dsp_tonal::tutti_spectrum::Spectrum;
//! use tutti_dsp_tonal::{KeyProfile, estimate_key};
//!
//! //           C    C#   D    D#   E    F    F#   G    G#   A    A#   B
//! let scale = [1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0f64];
//! let estimate = estimate_key(KeyProfile::Krumhansl, Spectrum::of_classes(&scale))?;
//! assert_eq!(estimate.key, Key { tonic: PitchClass::C, mode: Mode::Major });
//! # Ok::<(), tutti_dsp_tonal::KeyError>(())
//! ```
//!
//! # From sound to chords and keys
//!
//! You start with a *spectrum*: how strong each frequency is in one short frame of audio. You
//! compute it with an FFT, for instance with `tutti-dsp-stft`.
//!
//! - To turn a spectrum into a chroma, use a [`ChromaFolder`].
//! - To correct for an instrument tuned a little high or low, gather a [`TuningEstimate`] first.
//! - To name the key of a piece, average its chromas with [`mean_chroma`] and give the result to
//!   [`estimate_key`].
//! - To name the chord of each frame, give all chromas to [`decode_chords`] with a table of
//!   [`ChordTemplates`].
//!
//! A chroma for each frame, in order, is a *chromagram*. Keys and chords are the
//! [`Key`](tutti_music::Key) and [`Chord`](tutti_music::Chord) types of `tutti-music`.
//!
//! # The chroma type
//!
//! A chroma is a [`Spectrum`](tutti_spectrum::Spectrum) on the
//! [`PitchClass`](tutti_spectrum::PitchClass) axis, so it always has twelve columns. Column 0 is C,
//! in the order of [`tutti_music::PitchClass::ALL`].
//!
//! A *pitch class* is a note name in any octave. The axis marker and the `tutti-music` enum share
//! the name `PitchClass`.
//!
//! # Crate features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` for the key profile, the chord table
//!   and the two configs, with their range-checked values. It does not turn on `std`.
//!
//! The other crates whose types appear here are re-exported, such as [`tutti_units`], so your
//! `Cargo.toml` does not have to list them.
//!
//! The crate is `no_std`, needs `alloc` and builds for `wasm32-unknown-unknown`.
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod chord;
mod chroma;
mod key;
#[cfg(all(test, feature = "serde"))]
mod serde_tests;

pub use chord::{
    ChordConfig, ChordError, ChordTemplates, SelfTransition, Sharpness, decode_chords,
};
pub use chroma::{
    ChromaConfig, ChromaError, ChromaFolder, HarmonicCount, HarmonicDecay, PeakFloor,
    TuningEstimate,
};
pub use key::{KeyError, KeyEstimate, KeyProfile, estimate_key, mean_chroma};

/// The keys, chords and pitch class sets this crate returns, re-exported.
pub use tutti_music;

/// The spectra and grids this crate reads, re-exported.
pub use tutti_spectrum;

/// The units this crate's methods take and return, re-exported.
pub use tutti_units;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
