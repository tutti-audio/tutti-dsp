//! The queries of a linear time-invariant (LTI) system, as in Julius O. Smith, *Introduction to
//! Digital Filters*: [`Lti`] answers a frequency response, a spectral radius, the l1 and
//! H-infinity norms and stability, and the [`latency`](Lti::latency) and [`tail`](Lti::tail) a
//! processor reports. [`TAIL_FLOOR`] is the level (-60 dB) a tail is measured to.
//!
//! A response exists only for a system that is linear and commutes with the unit delay; a
//! nonlinear processor implements `Lti` for its small-signal model. The trait is implemented by
//! the filter and reverb models of the crates above this one.
//!
//! The crate is `no_std`.
//!
//! # Examples
//!
//! See [`Lti`].
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

mod lti;

pub use lti::{Lti, OutputOutOfRange, TAIL_FLOOR};

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
