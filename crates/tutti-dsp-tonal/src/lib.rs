//! Tonal analysis: the pitch classes of a spectrum, the key they point to and the chords they
//! spell. The readings are given as [`tutti_music`] values ([`Key`](tutti_music::Key),
//! [`Chord`](tutti_music::Chord)), so no type of their own stands beside them.
//!
//! - **Chroma**: a [`ChromaFolder`] folds the peaks of one magnitude spectrum into the twelve
//!   pitch classes, a harmonic pitch class profile after Gomez and Herrera (2004). A [`TuningEstimate`]
//!   carries the tuning of a recording across frames.
//! - **Key**: [`estimate_key`] correlates a chroma with the major and minor profiles of
//!   Krumhansl and Kessler or of Temperley, rotated to each tonic; [`mean_chroma`] averages a
//!   chromagram's frames first.
//! - **Chord**: a [`ChordTemplates`] table of chord shapes scores each frame by cosine
//!   similarity, and [`decode_chords`] smooths the readings with a Viterbi search.
//!
//! A chroma frame is a [`Spectrum`](tutti_spectrum::Spectrum) on the
//! [`PitchClass`](tutti_spectrum::PitchClass) axis, whose twelve columns the type enforces:
//! column `k` is [`tutti_music::PitchClass::ALL`]`[k]`, so column 0 is C. The axis marker and the
//! enum share a name; this crate writes the enum as `tutti_music::PitchClass`.
//!
//! The crate is `no_std` and needs only `alloc`, for the chord table and the decoder's path.
//!
//! # Features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` of the key profile, the chord table and the two configs, with their range-checked values. It enables no `std`.
//!
//! # Examples
//!
//! A peak at 440 Hz folds into the pitch class A:
//!
//! ```
//! use tutti_dsp_tonal::{ChromaConfig, ChromaFolder, HarmonicCount};
//! use tutti_spectrum::{Bin, ColumnCount, PitchClass, Spectrum, SpectrumMut};
//! use tutti_units::{Cents, PositiveHz};
//!
//! let config = ChromaConfig {
//!     harmonics: HarmonicCount::new(1).unwrap(),
//!     ..ChromaConfig::default()
//! };
//! let width = PositiveHz::new(10.0).unwrap();
//! let folder = ChromaFolder::new(config, ColumnCount::<Bin>::new(1024), width).unwrap();
//!
//! let mut magnitudes = [0.0f64; 1024];
//! magnitudes[44] = 0.5; // 440 Hz
//! let mut chroma = [0.0f64; 12];
//! folder
//!     .fold(
//!         Spectrum::new(&magnitudes),
//!         Cents::new(0.0),
//!         SpectrumMut::<f64, PitchClass>::of_classes(&mut chroma),
//!     )
//!     .unwrap();
//! assert_eq!(chroma[9], 1.0); // A
//! ```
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

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
