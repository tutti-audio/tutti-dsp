//! The control rate: [`COEFF_INTERVAL`], the grid a moving parameter's coefficients are solved on,
//! and [`GAIN_RAMP`], how long a gain that moves takes to arrive.
//!
//! A control rate (k-rate in Csound and SuperCollider) is a rate lower than the audio rate at which
//! a value that changes slowly is computed, so that its cost is not paid every frame.

use tutti_units::{Samples, Seconds};

/// Frames between coefficient solves on a parameter that moves inside a block.
///
/// A swept filter solves its coefficients (a `tan` each) on a grid of `COEFF_INTERVAL` frames of
/// the stream, not from a block's start, and interpolates them linearly between solves; a control
/// is therefore in the render up to `COEFF_INTERVAL` frames after it was sampled, wherever the
/// blocks fall. 16 frames are 0.33 ms at 48 kHz.
pub const COEFF_INTERVAL: Samples = Samples::new(16);

/// How long a gain (a makeup, a gate's range, a stereo width, a drive) that moves takes to arrive:
/// 5 ms, counted on the stream, so the de-zipper does not depend on the block.
///
/// `GAIN_RAMP.to_samples_ceil(rate)` is the number of steps for a `Ramp`.
pub const GAIN_RAMP: Seconds = Seconds::new(0.005);

#[cfg(test)]
mod tests;
