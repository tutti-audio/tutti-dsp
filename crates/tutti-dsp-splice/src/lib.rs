//! Declicking a jump in a signal. Where what plays changes at once (a seek, a loop's wrap, an edit,
//! a source that goes missing), the old signal runs on for [`FADE_LENGTH`] frames as a fading tail
//! and the new one takes what the tail leaves. A *frame* is one sample of every channel.
//!
//! The one type is [`Splice`]. It knows nothing of what the signals are: a caller renders the old
//! side on past the jump, hands it over with [`jump`](Splice::jump), and passes the new side
//! through [`compose`](Splice::compose).
//!
//! It is not a user's fade, an envelope or a crossfade of a loop's seam.
//!
//! [`Splice::new`] allocates. No other call allocates, locks or waits, and the work of a frame is
//! fixed by the channel count. The crate is `no_std` (with `alloc`), has no `unsafe`, and depends
//! on `tutti-units` and `tutti-buffers`.
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod splice;

pub use splice::{Entry, FADE_LENGTH, Splice};

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
