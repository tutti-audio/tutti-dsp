//! Removes the click when playback jumps from one place in a sound to another.
//!
//! A player that seeks, wraps round a loop or reaches an edit changes from one stretch of audio to
//! another at once. The waveform then steps, and a step is heard as a click. [`Splice`] lets the
//! old sound carry on for a moment and fade out while the new one fades in.
//!
//! A *frame* is one time step of audio: one sample for each channel.
//!
//! # Quick start
//!
//! Playback jumps from a signal at 1 to one at -1, the worst step there can be. Halfway through the
//! fade the two cancel, and after 64 frames only the new one is left:
//!
//! ```
//! use tutti_dsp_splice::tutti_buffers::{ChannelCount, Planes, PlanesMut};
//! use tutti_dsp_splice::{Entry, Splice};
//!
//! let mut splice = Splice::<f32>::new(ChannelCount::MONO);
//! // The old sound, as it would have gone on for 64 more frames.
//! splice.jump(Planes::mono(&[1.0; 64]), Entry::Faded)?;
//!
//! // The new sound goes through `compose`, which mixes the fading old one into it.
//! let mut out = [0.0f32; 96];
//! splice.compose(Planes::mono(&[-1.0; 96]), &mut PlanesMut::mono(&mut out))?;
//! assert_eq!((out[0], out[32], out[64]), (1.0, 0.0, -1.0));
//! # Ok::<(), tutti_dsp_splice::tutti_buffers::BlockMismatch>(())
//! ```
//!
//! # How to use it
//!
//! - Pass all audio you play through [`compose`](Splice::compose). With no jump going on, it comes
//!   out unchanged.
//! - At a jump, produce [`fade_length`](Splice::fade_length) more frames of the old sound
//!   and give them to [`jump`](Splice::jump).
//! - For a longer or shorter fade, make the splice with
//!   [`with_fade_length`](Splice::with_fade_length).
//! - Where the new sound is already in the output buffer, use
//!   [`compose_in_place`](Splice::compose_in_place).
//! - If the new sound starts with a drum hit or another sharp start, pass [`Entry::Full`] so the
//!   fade does not soften it.
//!
//! This is only for hiding jumps, also the one to silence when a sound is stopped at once. You
//! choose how long the fade is, not its shape or its level. It is not a volume envelope or a loop's
//! crossfade.
//!
//! [`Splice::new`] and [`Splice::with_fade_length`] allocate. No other call allocates, locks or
//! waits, so they can run in an audio callback. The work for each frame depends only on the number
//! of channels.
//!
//! The other crates whose types appear here are re-exported, such as [`tutti_units`], so your
//! `Cargo.toml` does not have to list them.
//!
//! The crate is `no_std`, needs `alloc` and builds for `wasm32-unknown-unknown`.
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod splice;

pub use splice::{Entry, FADE_LENGTH, Splice};

/// The channel counts and sample views this crate takes, re-exported.
pub use tutti_buffers;

/// The units this crate's methods take and return, re-exported.
pub use tutti_units;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
