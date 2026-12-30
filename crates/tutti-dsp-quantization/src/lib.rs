//! Save audio with fewer bits, with dither and noise shaping, or crush it on purpose.
//!
//! A sample is stored with a number of bits, and fewer bits mean a coarser scale. Rounding each
//! sample to that scale is called *quantization*, and the rounding is heard as noise or, on quiet
//! sounds, as distortion. *Dither*, a little random noise added before rounding, turns that
//! distortion into a steady faint hiss. *Noise shaping* then moves the hiss to frequencies the ear
//! hears less.
//!
//! # Examples
//!
//! Exporting a block of audio to 16-bit integers with dither:
//!
//! ```
//! use tutti_dsp_quantization::tutti_buffers::{ChannelCount, Interleaved, InterleavedMut};
//! use tutti_dsp_quantization::{DitherShape, Quantizer};
//!
//! let mut quantizer = Quantizer::<f32>::new(ChannelCount::MONO, Some(DitherShape::Triangular), 1);
//! let silence = [0.0f32; 64];
//! let mut out = [0i16; 64];
//! let clipped = quantizer
//!     .process(Interleaved::mono(&silence), InterleavedMut::mono(&mut out))
//!     .unwrap();
//! assert_eq!(clipped, 0);
//! // Silence plus dither rounds to -1, 0 or 1 steps of the 16-bit scale.
//! assert!(out.iter().all(|y| y.abs() <= 1));
//! ```
//!
//! Crushing a sound to 3 bits, where the scale has steps of 0.25:
//!
//! ```
//! use tutti_dsp_quantization::quantize;
//! use tutti_units::BitDepth;
//!
//! let three_bits = BitDepth::new(3.0).unwrap();
//! let crushed: Vec<f32> = [0.1f32, 0.3, -0.6].map(|x| quantize(x, three_bits)).into();
//! assert_eq!(crushed, [0.0, 0.25, -0.5]);
//! ```
//!
//! # What should you use?
//!
//! To convert audio to an integer format:
//!
//! - [`Quantizer`]: dither, then convert, and count the values that clipped.
//! - [`DitherShape`]: which kind of dither.
//! - [`NoiseShaping`]: where the hiss goes.
//!
//! For the lo-fi sound of old samplers:
//!
//! - [`BitCrusher`]: fewer bits and a lower sample rate, as an effect.
//!
//! To work on the values yourself:
//!
//! - [`quantize`]: round one value to a number of bits.
//! - [`quantization_step`]: the size of one step of that scale.
//! - [`DitherNoise`]: draw the dither noise.
//! - [`hold_frames`]: how many frames a sample-rate reducer repeats a value.
//!
//! # Sample types and real-time use
//!
//! Where a type parameter `F` appears, it is `f32` or `f64`, the type of the samples. A
//! [`NoiseShaping`] is designed in `f64`, and each of its taps is converted once into `F`.
//!
//! Only building a value allocates, and the processing methods allocate nothing.
//!
//! A NaN or an infinity in the input does not stay in any state. A denormal (a tiny number that is
//! slow to compute with) can only come from one in the input, so flushing them is up to you.
//!
//! # Background
//!
//! Udo Zölzer, *Digital Audio Signal Processing* (the uniform quantizer, dither and shaping of the
//! error), and Zölzer (ed.), *DAFX* (reducing word length and sample rate).
//!
//! # Crate features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` of [`DitherShape`],
//!   [`SigmaDeltaOrder`], [`NoiseShaping`] and [`BitCrusherControls`]. It does not turn on `std`.
//!
//! The other crates whose types appear here are re-exported, such as [`tutti_units`], so your
//! `Cargo.toml` does not have to list them.
//!
//! The crate is `no_std` (with `alloc`) and has no `unsafe` code.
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

/// [`StatefulProcessor`](tutti_dsp_processor::StatefulProcessor), how a runner skips the silence of
/// a processor, re-exported.
pub use tutti_dsp_processor;

/// The channel counts and sample views this crate takes, re-exported.
pub use tutti_buffers;

/// The units this crate's methods take and return, re-exported.
pub use tutti_units;

#[cfg(all(test, feature = "serde"))]
mod serde_tests;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
