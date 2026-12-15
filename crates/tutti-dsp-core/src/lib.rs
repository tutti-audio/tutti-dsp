//! The pieces the tutti-dsp crates share: the check a processor makes on its block, a linear ramp
//! for a control that changes, one-pole smoothing and followers for a level that is tracked,
//! interpolation, a fixed-count Newton solve and a band-limited oscillator.
//!
//! These are what a processor is built from, not processors themselves: no filter, delay or
//! effect is here. The crates above this one (filters, delays, dynamics, reverbs, and the rest)
//! take their smoothing, their block checks and their oscillator from it.
//!
//! # What is in the crate
//!
//! - **Blocks.** [`BlockMismatch`] and the checks [`expect_widths`], [`expect_output`] and
//!   [`expect_key`], which a processor makes before it writes a sample, and [`tick_channels`],
//!   which runs a per-sample function over every channel. [`all_finite`] is the test of a
//!   recursive state after a block that may have carried a NaN.
//! - **Systems.** [`Lti`], the queries of a linear time-invariant system (its response, its norms,
//!   its latency and tail), and [`TAIL_FLOOR`].
//! - **Control smoothing.** [`Ramp`] is a linear approach to a target in a fixed number of steps,
//!   read in closed form, for a control the host changes once a block; [`RampBlock`] is its values
//!   over one block. [`Pole`], [`Smoothed`] and [`Follower`] are the exponential one-pole step, for
//!   a value tracked frame by frame, with attack and release. [`COEFF_INTERVAL`] and [`GAIN_RAMP`]
//!   are the control rate.
//! - **Numerics.** [`lerp`], [`cubic_hermite`] and [`parabolic_peak`] interpolate;
//!   [`newton()`] and [`newton_warm`] solve with a fixed count of steps; [`rms`] measures a level;
//!   [`key_levels`] is a sidechain key's level; [`channel_weights`] are the ITU-R BS.1770 weights of
//!   a channel map.
//! - **Oscillator.** [`Oscillator`] is a sine, saw, square or triangle, band-limited by PolyBLEP
//!   and PolyBLAMP.
//!
//! Every processor is generic over the float it computes in, `f32` or `f64` ([`Float`]), and its
//! controls are units ([`tutti_units`]); the crate is `no_std` and needs only `alloc`.
//!
//! [`Float`]: tutti_buffers::Float
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

extern crate alloc;

mod block;
mod control_rate;
mod follower;
mod interp;
mod key;
mod level;
mod loudness;
mod model;
mod newton;
mod one_pole;
mod oscillator;
mod ramp;

pub use block::{
    BlockMismatch, all_finite, expect_key, expect_output, expect_widths, tick_channels,
};
pub use control_rate::{COEFF_INTERVAL, GAIN_RAMP};
pub use follower::Follower;
pub use interp::{ParabolicPeak, cubic_hermite, lerp, parabolic_peak};
pub use key::key_levels;
pub use level::rms;
pub use loudness::{ChannelWeight, ChannelWeightError, ChannelWeights, channel_weights};
pub use model::{Lti, TAIL_FLOOR};
pub use newton::{NEWTON_CAP, newton, newton_warm};
/// The complex number `Lti::frequency_response` returns.
pub use num_complex::Complex64;
pub use one_pole::{Pole, Smoothed, cutoff_complement, cutoff_pole, ring_frames};
pub use oscillator::{Oscillator, OscillatorStep, OscillatorWave};
pub use ramp::{Lerp, Ramp, RampBlock, Steps};
