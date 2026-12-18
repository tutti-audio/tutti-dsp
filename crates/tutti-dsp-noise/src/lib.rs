//! Coloured noise: [`Noise`] is a source of white, pink, brown, blue or violet noise generated from a
//! seed. The
//! same seed gives the same samples, and the samples continue unbroken from one block to the next.
//!
//! White is uniform in `[-1, 1)`. Pink falls 3 dB an octave and is white through a filter
//! published by Paul Kellet; brown falls 6 dB an octave and is white through a leaky integrator; blue and violet rise 3 and 6 dB
//! an octave and are the first difference of pink and of white.
//! See [`NoiseColour`], whose frequencies are for a sample rate of 48 kHz and scale with it. Where
//! a type parameter `F` appears it is `f32` or `f64`, the type of the samples.
//!
//! No method allocates, locks or waits. The crate is `no_std` and depends on `tutti-units`,
//! `rand_xoshiro` and `rand_core`.
//!
//! # Features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` of `NoiseColour`. It enables no `std`.
//!
//! # Examples
//!
//! ```
//! use tutti_dsp_noise::{Noise, NoiseColour};
//!
//! let mut noise = Noise::<f32>::new(NoiseColour::Pink, 7);
//! let mut block = [0.0f32; 64];
//! noise.process(&mut block);
//! assert!(block.iter().all(|y| y.is_finite()));
//! ```
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

mod noise;

pub use noise::{Noise, NoiseColour};

#[cfg(all(test, feature = "serde"))]
mod serde_tests;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
