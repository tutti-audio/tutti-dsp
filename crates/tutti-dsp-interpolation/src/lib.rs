//! Smooth changes and in-between values: ramps, curves, crossfades and reading between samples.
//!
//! *Interpolation* is working out a value that lies between two known ones. It is how a volume
//! change glides instead of clicking, and how a recording is read between two of its samples.
//!
//! # Examples
//!
//! A gain that jumps from 0 to 1 is heard as a click. A [`Ramp`] spreads the change over some
//! frames (a *frame* is one time step of audio):
//!
//! ```
//! use tutti_dsp_interpolation::Ramp;
//! use tutti_dsp_interpolation::tutti_units::Samples;
//!
//! let mut gain = Ramp::new(0.0f32).with_steps(Samples::new(4));
//! gain.retarget(1.0);
//! let values: Vec<f32> = gain.block(Samples::new(6)).collect();
//! assert_eq!(values, [0.25, 0.5, 0.75, 1.0, 1.0, 1.0]);
//! ```
//!
//! A real gain would take a few hundred frames, not four.
//!
//! # What should you use?
//!
//! To change a setting without a click:
//!
//! - [`Ramp`]: a straight line to each new target.
//! - [`Steps`]: how long a ramp takes, as a count or as a speed limit.
//!
//! To read a signal between its samples:
//!
//! - [`lerp()`]: a straight line between two samples.
//! - [`cubic_hermite`]: a smooth curve through four.
//! - [`lagrange()`]: the polynomial through any number of them.
//! - [`WindowedSinc`]: the most faithful, for changing a sample rate.
//!
//! To shape a change over time:
//!
//! - [`Law`]: linear, ease-in, ease-out, S-curve and other shapes.
//! - [`BreakpointCurve`]: automation drawn on a timeline of beats.
//! - [`FadeLaw`]: the two volumes of a crossfade (one sound out while another comes in).
//! - [`FrameProgress`]: how far through a move of so many frames you are.
//!
//! To let one signal move a setting:
//!
//! - [`Modulation`]: one offset for each frame, such as vibrato on a pitch.
//! - [`Offset`]: whether the offset is added, or is in octaves or decibels.
//!
//! [`db_to_gain`] turns a level in decibels into the number to multiply by.
//!
//! # Real-time use
//!
//! Reading never allocates, locks or waits, so all of it is safe in an audio callback. Building,
//! simplifying and dropping a [`BreakpointCurve`] use the allocator.
//!
//! Where a type parameter `F` appears, it is `f32` or `f64`.
//!
//! # Crate features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` of [`Law`] and its parameters,
//!   [`Offset`], [`FadeLaw`], [`BreakpointCurve`], [`Breakpoint`], [`Steps`] and [`WindowedSinc`].
//!   It does not turn on `std`.
//!
//! The other crates whose types appear here are re-exported, such as [`tutti_units`], so your
//! `Cargo.toml` does not have to list them.
//!
//! The crate is `no_std` (with `alloc`) and has no `unsafe` code.
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod breakpoint;
mod fade;
mod gain;
mod hermite;
mod lagrange;
mod law;
mod lerp;
mod modulation;
mod offset;
mod parameter;
mod progress;
mod ramp;
mod windowed_sinc;

pub use breakpoint::{Breakpoint, BreakpointCurve, BreakpointError};
pub use fade::FadeLaw;
pub use gain::db_to_gain;
pub use hermite::cubic_hermite;
pub use lagrange::lagrange;
pub use law::Law;
pub use lerp::{Lerp, Position, lerp, lerp_step, step_distance};
pub use modulation::Modulation;
pub use offset::Offset;
pub use parameter::{Curvature, Decades, Exponent};
pub use progress::FrameProgress;
pub use ramp::{Ramp, RampBlock, Steps};
pub use windowed_sinc::WindowedSinc;

/// The channel counts and sample views this crate takes, re-exported.
pub use tutti_buffers;

/// The cosine windows this crate takes, re-exported.
pub use tutti_dsp_window;

/// The units this crate's methods take and return, re-exported.
pub use tutti_units;

#[cfg(all(test, feature = "serde"))]
mod serde_tests;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
