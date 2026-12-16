//! The queries of a linear time-invariant (LTI) system. [`Lti`] answers the frequency response
//! (after Julius O. Smith, *Introduction to Digital Filters*), a bound on the spectral radius, the
//! l1 and H-infinity norms (after Doyle, Francis and Tannenbaum, *Feedback Control Theory*) and
//! stability, and reports the [`latency`](Lti::latency) and [`tail`](Lti::tail) of a processor,
//! which are facts of the processor and not properties of its response. [`TAIL_FLOOR`] is the
//! level (-60 dB) a tail is measured to.
//!
//! A response exists only for a system that is linear and commutes with the unit delay; a
//! nonlinear processor implements `Lti` for its small-signal model. The filters and reverbs of the
//! other `tutti-dsp-*` crates implement it.
//!
//! The crate holds no state and no processing loop, so there is nothing for a denormal to
//! accumulate in. It is `no_std`.
//!
//! # Examples
//!
//! See [`Lti`].
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

mod lti;

pub use lti::{Lti, OutputOutOfRange, ResponseError, TAIL_FLOOR};

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
