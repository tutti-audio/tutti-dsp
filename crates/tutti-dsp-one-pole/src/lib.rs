//! One-pole smoothing: [`Pole`] is the coefficient of a one-pole low-pass step (an exponential
//! moving average) and [`Smoothed`] the value it moves, with error feedback so that a long time
//! constant does not freeze the value at the float's precision; [`Follower`] is two poles, an
//! attack for a rising target and a release for a falling one, the ballistics of a level meter or
//! a compressor's detector.
//!
//! [`cutoff_pole`] and [`cutoff_complement`] are the pole of a cutoff frequency and its
//! complement, and [`ring_frames`] is how many frames a pole takes to ring down to a level.
//!
//! The crate is `no_std` and depends only on `tutti-units` and `libm`.
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

mod decay;
mod follower;
mod pole;
#[cfg(test)]
mod testing;

pub use decay::{cutoff_complement, cutoff_pole, ring_frames};
pub use follower::Follower;
pub use pole::{Pole, Smoothed};
