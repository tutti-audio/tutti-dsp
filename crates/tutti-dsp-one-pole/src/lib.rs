//! One-pole low-pass filtering, also called exponential smoothing: each step moves a value a
//! fixed fraction of the way to its target.
//!
//! A [`Pole`] holds that fraction, built from a time constant, a cutoff frequency or a
//! coefficient. A [`Smoothed`] is the value being moved; it also carries the rounding error of each
//! step into the next, so even a time constant of minutes converges in `f32`, and it ignores a
//! target that is not finite. A [`Follower`] uses one pole when the target is above the value and
//! another when it is below, as a level meter or a compressor's detector does. [`ring_frames`] is
//! how many frames a pole takes to ring down to a level.
//!
//! The crate is `no_std` and depends only on `tutti-units`.
//!
//! # Examples
//!
//! A level meter that rises quickly and falls slowly:
//!
//! ```
//! use tutti_dsp_one_pole::{Follower, Smoothed};
//! use tutti_units::{Ballistics, SampleRate, Seconds};
//!
//! let times = Ballistics::new(Seconds::new(0.001), Seconds::new(0.1)).unwrap();
//! let follower = Follower::<f32>::new(times, SampleRate::HZ_48000);
//! let mut level = Smoothed::ZERO;
//! let up = follower.step(&mut level, 1.0);
//! let down = follower.step(&mut level, 0.0);
//! assert!(up > 0.0 && down < up);
//! ```
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

mod follower;
mod pole;
mod ring;
#[cfg(test)]
mod testing;

pub use follower::Follower;
pub use pole::{Pole, Smoothed};
pub use ring::ring_frames;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
