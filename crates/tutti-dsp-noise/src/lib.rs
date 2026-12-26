//! Make noise: the hiss of drums, wind and surf, in five colours.
//!
//! *Noise* is random sound with no pitch. It is what a snare drum, a cymbal or the wind is made of.
//! You get it as *samples*, the numbers a sound card plays; the *sample rate* says how many make
//! one second.
//!
//! # Quick start
//!
//! A snare-like hit: white noise that fades to a thousandth of its height in 100 ms.
//!
//! ```
//! use tutti_dsp_noise::{Noise, NoiseColour};
//!
//! let mut noise = Noise::<f32>::new(NoiseColour::White, 7);
//! let mut hit = vec![0.0f32; 4_800]; // 100 ms at 48 000 samples a second
//! noise.process(&mut hit);
//!
//! // The fade: each sample is a little quieter than the one before.
//! let step = 0.001f32.powf(1.0 / 4_800.0);
//! let mut volume = 1.0f32;
//! for sample in &mut hit {
//!     *sample *= volume;
//!     volume *= step;
//! }
//! assert!(hit[..100].iter().any(|y| y.abs() > 0.5));
//! assert!(hit[4_700..].iter().all(|y| y.abs() < 0.002));
//! ```
//!
//! A volume curve like that fade is an *envelope*. `Envelope` of `tutti-dsp-synthesis` makes richer
//! ones.
//!
//! # Which colour?
//!
//! The colour says how the energy is spread over low and high pitches. An *octave* is a doubling of
//! frequency.
//!
//! - [`NoiseColour::White`]: equal at every frequency. A bright hiss.
//! - [`NoiseColour::Pink`]: 3 dB quieter each octave. Sounds even to the ear.
//! - [`NoiseColour::Brown`]: 6 dB quieter each octave. A deep rumble.
//! - [`NoiseColour::Blue`] and [`NoiseColour::Violet`]: 3 and 6 dB louder each octave. A thin hiss.
//!
//! # Repeatable randomness
//!
//! A *seed* picks the sequence. The same seed gives the same samples every time, however the stream
//! is cut into blocks. Give each voice its own seed so that they do not sound identical.
//!
//! No method allocates, locks or waits, so it is safe in an audio callback. Inside an audio graph,
//! `tutti-nodes-oscillator` has a noise source.
//!
//! # Crate features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` of [`NoiseColour`]. It does not turn
//!   on `std`.
//!
//! The other crates whose types appear here are re-exported, such as [`tutti_units`], so your
//! `Cargo.toml` does not have to list them.
//!
//! The crate is `no_std`, has no `unsafe` code and builds for `wasm32-unknown-unknown`.
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

mod noise;

pub use noise::{Noise, NoiseColour};

/// The units this crate's methods take and return, re-exported.
pub use tutti_units;

#[cfg(all(test, feature = "serde"))]
mod serde_tests;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
