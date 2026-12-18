//! Quantization of audio, after Udo Zölzer, *Digital Audio Signal Processing* (the uniform
//! quantizer, dither, and spectral shaping of the quantization error) and Zölzer (ed.), *DAFX*
//! (word-length and sampling-rate reduction).
//!
//! - [`quantize`] rounds a value to a word length: the uniform mid-tread quantizer of step
//!   `Δ = 2^(1-b)` for a signal that peaks at 1, whose error is within `Δ/2`
//!   ([`quantization_step`] is `Δ`).
//! - [`DitherNoise`] draws the noise added before quantizing, of one [`DitherShape`]: RPDF
//!   (rectangular probability density, width `Δ`: the mean of the error is zero) or TPDF
//!   (triangular probability density, width `2Δ`: the mean of the error is zero and its variance
//!   is `Δ²/4` whatever the signal is), or high-pass TPDF (the difference of two successive RPDF
//!   draws: the same moments, with the dither's own spectrum raised at high frequencies).
//! - [`Quantizer`] turns floats into an integer [`Sample`](tutti_buffers::Sample) format: dither,
//!   then the conversion, optionally through the error feedback of a [`NoiseShaping`], which
//!   shapes the spectrum of the quantization error.
//! - [`BitCrusher`] is the sample-rate reducer (a sample-and-hold of an integer [`hold_frames`]
//!   factor, with no filter before it) followed by [`quantize`].
//!
//! The float `F` of these types is `f32` or `f64`, the type of the samples. A [`NoiseShaping`] is
//! designed in `f64` and each tap crosses once into `F`.
//!
//! The crate is `no_std` and uses `alloc` for the per-channel states, which are allocated when a
//! value is built; the processing methods allocate nothing. Every state is a finite history of
//! errors or a captured sample: a NaN or an infinity in the input does not stay in it, and a
//! denormal in it can come only from a denormal in the input, so denormal control is the caller's.
//!
//! # Features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` of `DitherShape`, `SigmaDeltaOrder`, the noise shaper's settings and the controls of the bit crusher. It enables no `std`.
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

pub use bit_crusher::{BitCrusher, BitCrusherControls, hold_frames};
pub use dither::{DitherNoise, DitherShape};
pub use noise_shaping::{NoiseShaping, NoiseShapingError, SigmaDeltaOrder};
pub use quantizer::Quantizer;
pub use uniform::{quantization_step, quantize};

#[cfg(all(test, feature = "serde"))]
mod serde_tests;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
