//! A linear ramp for a control that changes: [`Ramp`] moves a value to a new target in a set
//! number of steps, lands on it exactly, and gives the same values whatever the block size.
//!
//! A [`Ramp`] is read a block at a time with [`Ramp::block`], which returns a [`RampBlock`], the
//! value of each frame. The value ramped is anything that implements [`Lerp`]: a float, a
//! [`ReadPosition`](tutti_units::ReadPosition), or a set of coefficients. [`Steps`] says how long a
//! ramp takes: a number of steps, or a rate. [`lerp`] and [`cubic_hermite`] are the interpolation
//! a delay line or a sampler reads between taps with.
//!
//! The crate is `no_std` and depends only on `tutti-units` and `libm`.
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

mod hermite;
mod lerp;
mod ramp;

pub use hermite::cubic_hermite;
pub use lerp::{Lerp, lerp};
pub use ramp::{Ramp, RampBlock, Steps};
