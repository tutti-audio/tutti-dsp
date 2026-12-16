//! Strings as digital waveguides (Julius O. Smith, *Physical Audio Signal Processing*, chapter 6,
//! "Digital Waveguide Models"), tuned by an all-pass (Jaffe and Smith, "Extensions of the
//! Karplus-Strong Plucked-String Algorithm", 1983).
//!
//! - [`KarplusStrong`] is the plucked string of Karplus and Strong (1983): one delay loop with a
//!   two-point-average loss filter, excited by the signal summed into it.
//! - [`WaveguideString`] is a string as two traveling waves between two reflecting ends, excited
//!   and read at a position along it.
//! - [`LowestPitch`] sizes the lines of either, and [`StringTuning`] is how a loop of one period is
//!   split into whole frames of delay and a first-order all-pass.
//!
//! Both strings are [`DelayLine`](tutti_dsp_delay_line::DelayLine)s and a
//! [`DelayFilter`](tutti_dsp_delay_line::DelayFilter) all-pass in a loop, whose period is
//! `fs / f0` to the precision of the tuning: the whole delay, the phase delay of the loss filter
//! at the fundamental and the phase delay of the all-pass add up to it. A pitch is held between
//! the string's lowest and the highest its tuning designs (`fs / 6` and `fs / 8`).
//!
//! A string takes one channel, frame by frame ([`KarplusStrong::tick`]) or as a slice
//! ([`KarplusStrong::process`]). Excitation is the caller's: a burst of noise, an impulse, or a
//! signal driven through a comb for the position of a pick (a feedforward `DelayFilter`).
//!
//! The crate is `no_std` and uses `alloc` for the lines.
//!
//! # Examples
//!
//! A string at 220 Hz that rings for two seconds, plucked by a short noise burst:
//!
//! ```
//! use tutti_dsp_waveguide::{KarplusStrong, KarplusStrongControls, LowestPitch};
//! use tutti_units::{Hz, SampleRate, Seconds};
//!
//! let rate = SampleRate::HZ_48000;
//! let mut string = KarplusStrong::<f32>::new(LowestPitch::DEFAULT, rate);
//! string.retarget(&KarplusStrongControls {
//!     frequency: Hz::new(220.0),
//!     decay: Seconds::new(2.0),
//! });
//! let mut block = vec![0.0f32; 4_800];
//! for (i, x) in block.iter_mut().take(218).enumerate() {
//!     *x = if i % 3 == 0 { 1.0 } else { -0.5 };
//! }
//! string.process(&mut block);
//! assert!(block.iter().all(|y| y.is_finite()) && block[1_000..].iter().any(|&y| y != 0.0));
//! ```
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod karplus_strong;
#[cfg(test)]
mod testing;
mod tuning;
mod waveguide_string;

pub use karplus_strong::{KarplusStrong, KarplusStrongControls};
pub use tuning::{LowestPitch, StringTuning};
pub use waveguide_string::{WaveguideControls, WaveguideString};

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
