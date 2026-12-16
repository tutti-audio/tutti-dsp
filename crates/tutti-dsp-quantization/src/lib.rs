//! Quantization of audio, as in Udo Zölzer, *Digital Audio Signal Processing* (chapter 2,
//! "Quantization": the uniform quantizer, dither, and spectral shaping of the quantization error)
//! and Zölzer (ed.), *DAFX* (word-length and sampling-rate reduction).
//!
//! - [`quantize`] rounds a value to a word length: the uniform mid-tread quantizer of step
//!   `Δ = 2^(1-b)` for a signal that peaks at 1, whose error is within `Δ/2`
//!   ([`quantization_step`] is `Δ`).
//! - [`DitherNoise`] draws the noise added before quantizing, of one [`DitherShape`]: RPDF (a
//!   rectangular density of width `Δ`: the mean of the error is zero) or TPDF (a triangular density
//!   of width `2Δ`: the mean and variance of the error are zero and `Δ²/4` whatever the signal is).
//! - [`Quantizer`] turns floats into an integer [`Sample`](tutti_buffers::Sample) format: dither,
//!   then the conversion, optionally through the error feedback of a [`NoiseShaping`], which gives
//!   the error the spectrum of its noise transfer function.
//! - [`BitCrusher`] is the sample-rate reducer (a sample-and-hold of an integer [`hold_frames`]
//!   factor, with no filter before it) followed by [`quantize`].
//!
//! The crate is `no_std` and uses `alloc` for the per-channel states. Nothing allocates after a
//! value is built.
//!
//! # Examples
//!
//! A signal with TPDF dither, quantized to `i16`:
//!
//! ```
//! use tutti_buffers::{ChannelCount, Interleaved, InterleavedMut};
//! use tutti_dsp_quantization::{DitherShape, Quantizer};
//!
//! let mut quantizer = Quantizer::<f32>::new(ChannelCount::MONO, Some(DitherShape::Triangular), 1);
//! let silence = [0.0f32; 64];
//! let mut out = [0i16; 64];
//! let clipped = quantizer
//!     .process(
//!         Interleaved::mono(&silence),
//!         InterleavedMut::mono(&mut out),
//!     )
//!     .unwrap();
//! assert_eq!(clipped.get(), 0);
//! // Silence plus TPDF dither of one step rounds to -1, 0 or 1.
//! assert!(out.iter().all(|y| y.abs() <= 1));
//! ```
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod bit_crusher;
mod dither;
mod noise_shaping;
mod quantizer;
#[cfg(test)]
mod testing;
mod uniform;

pub use bit_crusher::{BitCrusher, BitCrusherControls};
pub use dither::{DitherNoise, DitherShape};
pub use noise_shaping::{NoiseShaping, NoiseShapingError};
pub use quantizer::{Quantizer, QuantizerMismatch};
pub use uniform::{hold_frames, quantization_step, quantize};

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
