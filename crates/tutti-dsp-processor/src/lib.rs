//! What a runner asks of a signal processor that keeps a past.
//!
//! A *runner* is whatever calls a processor block by block: an audio graph, a plugin, an offline
//! render. To stop calling a processor whose sound has died away, and to take it up again later,
//! it needs the answers of [`StatefulProcessor`]: how long the sound goes on, whether there is
//! anything left, and how to move on over frames it did not run. [`SilenceSkipper`] puts them to
//! use.
//!
//! The trait does not process audio. Each processor takes its own signals, controls and sidechains,
//! so you call its own `process`.
//!
//! # Examples
//!
//! [`SilenceSkipper`] owns a processor, counts the silence and says which blocks to skip:
//!
//! ```
//! use tutti_dsp_processor::{Input, Ran, SilenceSkipper, StatefulProcessor};
//! use tutti_dsp_processor::tutti_units::Samples;
//!
//! /// Runs one block, or writes its silence.
//! fn block<P: StatefulProcessor>(
//!     skipper: &mut SilenceSkipper<P>,
//!     input: &[f32],
//!     output: &mut [f32],
//!     process: impl FnOnce(&mut P, &[f32], &mut [f32]),
//! ) {
//!     let silent = if input.iter().all(|&x| x == 0.0) {
//!         Input::Silent
//!     } else {
//!         Input::Sound
//!     };
//!     let ran = skipper.run(Samples::new(input.len()), silent, |processor| {
//!         process(processor, input, output)
//!     });
//!     if ran == Ran::Skipped {
//!         output.fill(0.0);
//!     }
//! }
//! ```
//!
//! # Testing an implementation
//!
//! With the `check` feature, `check_stateful_processor` runs a processor on noise and silence and
//! says which of its answers is not true. Run it in the tests of each implementation.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

extern crate alloc;

#[cfg(feature = "check")]
mod check;
mod processor;
mod skip;

#[cfg(feature = "check")]
#[cfg_attr(docsrs, doc(cfg(feature = "check")))]
pub use check::{Failure, ProcessorCheck, ResetsTo, check_stateful_processor};
pub use processor::StatefulProcessor;
pub use skip::{Input, Ran, SilenceSkipper};

/// The units of the trait's arguments and answers.
pub use tutti_units;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
