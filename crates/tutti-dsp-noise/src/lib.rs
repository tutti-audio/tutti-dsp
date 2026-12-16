//! Coloured noise: [`Noise`] is a seeded white, pink or brown source, one generator word a
//! sample, so a stream is continuous across blocks and the same seed gives the same samples.
//!
//! White is uniform in `[-1, 1)`. Pink falls 3 dB an octave and is white through Paul Kellet's
//! refined filter; brown falls 6 dB an octave and is white through a leaky integrator. See
//! [`NoiseColour`].
//!
//! The crate is `no_std` and depends on `tutti-units`, `rand_xoshiro` and `rand_core`.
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

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
