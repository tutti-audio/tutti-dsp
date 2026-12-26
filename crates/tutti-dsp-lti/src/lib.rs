//! Ask a filter what it does to each frequency: how much it boosts or cuts, its delay and ring.
//!
//! A *frequency* is how fast a wave repeats, in hertz (Hz): low ones are bass, high ones treble. A
//! filter changes each by its own amount. That set of amounts is its *frequency response*, the
//! curve an equalizer draws.
//!
//! This crate is the trait, [`Lti`]. A filter implements it, and code that draws curves or checks
//! levels works with any such filter. "LTI" means *linear time-invariant*: two sounds through the
//! filter add up as they would alone, and it acts the same at any moment.
//!
//! It contains no filter. `Fir` and `MinimumPhaseFir` in `tutti-dsp-fir`, and `Sos` and
//! `CrossoverDesign` in `tutti-dsp-recursive-design`, implement the trait.
//!
//! # Quick start
//!
//! See [`Lti`] for a filter that darkens a sound and the response it reports.
//!
//! # What you can ask
//!
//! - [`frequency_response`](Lti::frequency_response): the change of level and phase at each
//!   frequency.
//! - [`hinf_norm`](Lti::hinf_norm) and [`l1_norm`](Lti::l1_norm): how much louder it can make a
//!   sound.
//! - [`is_stable`](Lti::is_stable): whether it can never grow without end.
//! - [`latency`](Lti::latency): how late the output is.
//! - [`tail`](Lti::tail): how long it rings after the input stops, usually to [`TAIL_FLOOR`].
//!
//! A filter that saturates or compresses has no frequency response. It can implement the trait for
//! how it acts on quiet signals.
//!
//! # Background
//!
//! The frequency response follows Julius O. Smith, *Introduction to Digital Filters*. The norms
//! follow Doyle, Francis and Tannenbaum, *Feedback Control Theory*.
//!
//! The other crates whose types appear here are re-exported, such as [`tutti_units`], so your
//! `Cargo.toml` does not have to list them.
//!
//! The crate is `no_std`.
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

mod lti;

pub use lti::{Lti, OutputOutOfRange, ResponseError, TAIL_FLOOR};

/// The complex numbers this crate's frequency responses are given in, re-exported.
pub use num_complex;

/// The channel counts and sample views this crate takes, re-exported.
pub use tutti_buffers;

/// The units this crate's methods take and return, re-exported.
pub use tutti_units;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
