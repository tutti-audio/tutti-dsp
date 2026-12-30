//! What a runner asks of a signal processor that keeps a past.
//!
//! A *runner* is whatever calls a processor block by block: an audio graph, a plugin, an offline
//! render. To stop calling a processor whose sound has died away, and to take it up again later,
//! it needs the answers of [`StatefulProcessor`]: how long the sound goes on, whether there is
//! anything left, and how to move on over frames it did not run.
//!
//! The trait does not process audio. Each processor takes its own signals, controls and sidechains,
//! so you call its own `process`.
//!
//! # Examples
//!
//! A runner that skips silent blocks once the tail has run out:
//!
//! ```
//! use tutti_dsp_processor::StatefulProcessor;
//! use tutti_dsp_processor::tutti_units::{Db, Samples};
//!
//! /// Counts silent frames, and says whether this silent block may be skipped.
//! fn may_skip(processor: &mut dyn StatefulProcessor, silent: &mut usize, block: usize) -> bool {
//!     if processor.is_ramping() {
//!         return false;
//!     }
//!     let died = processor.is_at_rest()
//!         || processor.tail(Db::new(-120.0)).samples().is_some_and(|tail| *silent >= tail.get());
//!     *silent += block;
//!     if died {
//!         processor.advance(Samples::new(block)); // what is left is below the floor
//!     }
//!     died
//! }
//! ```
//!
//! # Testing an implementation
//!
//! With the `check` feature, `check_stateful_processor` runs a processor on noise and silence and
//! panics where one of the answers is not true. Run it in the tests of each implementation.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

#[cfg(feature = "check")]
extern crate alloc;

#[cfg(feature = "check")]
mod check;
mod processor;

#[cfg(feature = "check")]
#[cfg_attr(docsrs, doc(cfg(feature = "check")))]
pub use check::{ResetsTo, check_stateful_processor};
pub use processor::StatefulProcessor;

/// The units of the trait's arguments and answers.
pub use tutti_units;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
