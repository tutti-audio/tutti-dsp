//! Tonal analysis: the pitch classes of a spectrum, the key they point to and the chords they
//! spell. The readings are given as [`tutti_music`] values ([`Key`](tutti_music::Key),
//! [`Chord`](tutti_music::Chord)), so no type of their own stands beside them.
//!
//! - **Chroma**: a [`ChromaFolder`] folds the peaks of one magnitude spectrum into the twelve
//!   pitch classes, the harmonic pitch class profile of Gomez (2006). A [`TuningEstimate`]
//!   carries the tuning of a recording across frames.
//! - **Key**: [`estimate_key`] correlates a chroma with the major and minor profiles of
//!   Krumhansl and Kessler or of Temperley, rotated to each tonic; [`mean_chroma`] averages a
//!   chromagram's frames first.
//!
//! A chroma frame is a [`Spectrum`](tutti_spectrum::Spectrum) on the
//! [`PitchClass`](tutti_spectrum::PitchClass) axis, whose twelve columns the type enforces:
//! column `k` is [`tutti_music::PitchClass::ALL`]`[k]`, so column 0 is C. The axis marker and the
//! enum share a name; this crate writes the enum as `tutti_music::PitchClass`.
//!
//! The crate is `no_std`.
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod chroma;
mod key;

pub use chroma::{ChromaConfig, ChromaError, ChromaFolder, TuningEstimate};
pub use key::{KeyError, KeyEstimate, KeyProfile, estimate_key, mean_chroma};

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
