//! A band-limited oscillator: [`Oscillator`] reads a phase accumulator through a sine, or through
//! a saw, square or triangle ([`OscillatorWave`]) corrected at its discontinuities by PolyBLEP and
//! PolyBLAMP.
//!
//! The phase is exact (a 64-bit count of `2^-64` cycles), so a long render does not drift and a
//! 0.01 Hz rate is exact. [`OscillatorStep`] is one sample's advance at a frequency, built once
//! per block for a frequency that holds and per sample for one that moves.
//!
//! The crate is `no_std` and depends only on `tutti-units` and `tutti-buffers`.
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

mod oscillator;

pub use oscillator::{Oscillator, OscillatorStep, OscillatorWave};
