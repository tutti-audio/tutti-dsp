//! Linear interpolation of a value over a number of steps, for smoothing a parameter change so that
//! it does not click.
//!
//! A [`Ramp`] moves from its current value to a new target in a fixed number of steps, reaches the
//! target exactly, and produces the same values however the steps are split into blocks. It is
//! read a block at a time with [`Ramp::block`], which returns a [`RampBlock`], the value of each
//! frame. The value ramped is anything that implements [`Lerp`]: a float, a
//! [`Position`] (a read position), or a set of coefficients. [`Steps`] says how long a
//! ramp takes: a number of steps, or as many as keep its speed under a limit.
//!
//! [`lerp()`] and [`cubic_hermite`] interpolate between neighbouring samples, for reading a signal
//! at a fractional position, and [`lagrange()`] is the weights of the polynomial through any number
//! of them. [`lerp_step`] and [`step_distance`] are the two methods of [`Lerp`] for any float width, so a set of
//! coefficients generic over `F: Real` implements `Lerp` without asking `F` for it. Where a type parameter `F` appears it is `f32` or `f64`.
//!
//! [`FrameProgress`] counts a move of a possibly fractional number of frames from 0 to 1, where a
//! [`Ramp`] takes a whole number of steps.
//!
//! [`Law`] is the shape of a move from one value to another: linear, a hold, a power curve, an
//! exponential, a logarithmic curve or a smoothstep S-curve, read at a progress from 0 to 1.
//! [`Exponent`], [`Curvature`] and [`Decades`] are the range-checked parameters of its power,
//! exponential and logarithmic variants.
//!
//! [`BreakpointCurve`] is a curve over musical time: breakpoints ([`Breakpoint`]) on the beat
//! timeline with a [`Law`] from each to the next, read at a beat.
//!
//! [`Offset`] is how a control signal moves a control (added, in octaves or in decibels), and a
//! [`Modulation`] is such a signal, one offset per frame, that a runner adds to a control after its own
//! smoothing: zero is the control's value exactly, and a frame that is not finite is zero.
//!
//! [`FadeLaw`] is the two gains of a crossfade over the fade's position: equal-amplitude or equal-power
//! after a smootherstep of it, or the raised cosine of it.
//!
//! [`WindowedSinc`] is the kernel of band-limited interpolation: a sinc low-pass tapered by a
//! [`CosineWindow`](tutti_dsp_window::CosineWindow), evaluated at any fractional offset.
//!
//! Nothing read here allocates, locks or waits: a ramp is read, retargeted and advanced on the audio
//! thread, each interpolation is a fixed number of operations, and a [`BreakpointCurve`]
//! is read in at most a binary search of its points (building and simplifying one allocate). The crate
//! is `no_std`, with `alloc`, and depends on `tutti-units`, `tutti-buffers` and `tutti-dsp-window`.
//!
//! # Features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` of `Law`, `Offset`, `Exponent`, `Curvature`, `Decades`,
//!   `FadeLaw`,
//!   `BreakpointCurve` and `Breakpoint` (checked as they are read back), the range-checked `Steps` and the settings of
//!   the windowed-sinc kernel. It enables no `std`.
//!
//! # Examples
//!
//! A gain that rises from 0 to 1 over four frames and then stays at 1:
//!
//! ```
//! use tutti_dsp_interpolation::Ramp;
//! use tutti_units::Samples;
//!
//! let mut gain = Ramp::new(0.0f32).with_steps(Samples::new(4));
//! gain.retarget(1.0);
//! let values: Vec<f32> = gain.block(Samples::new(6)).collect();
//! assert_eq!(values, [0.25, 0.5, 0.75, 1.0, 1.0, 1.0]);
//! ```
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

#[cfg(all(test, feature = "serde"))]
mod serde_tests;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
