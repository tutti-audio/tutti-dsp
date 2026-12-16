//! Nonlinear processing, after Vadim Zavalishin, *The Art of VA Filter Design*, chapter 6
//! ("Nonlinearities": 6.1 "Waveshaping", 6.2 "Saturators", 6.4 "Nonlinear zero-delay feedback
//! equation", 6.5 "Iterative methods", 6.13 "Antialiasing of waveshaping"), and the circuit models
//! of the literature named at each type.
//!
//! - [`Curve`] is a memoryless waveshaping curve (`tanh`, `atan`, softsign, the hard clip, the
//!   triangle fold, two staircases). [`Waveshape`] is a curve with the order of
//!   [`Antialiasing`] it is shaped with: the antiderivative antialiasing of Parker, Zavalishin and
//!   Le Bivic (DAFx 2016) replaces the curve at a sample by its mean over the segment from the
//!   input before, to the second order for the two curves that have an elementary second
//!   antiderivative ([`SecondOrderCurve`]). [`Waveshaper`] runs a [`Waveshape`] over a block, at a
//!   drive it ramps. Shaping at a higher rate between the half-band
//!   [`Oversampler`](tutti_dsp_fir::Oversampler) of `tutti-dsp-fir` keeps the harmonics from
//!   folding; [`Antialiasing::latency`] and [`Antialiasing::tail`] count the delay and the
//!   ring-out of the antialiasing at that rate.
//! - [`newton()`] and [`newton_warm`] solve `f(u) = 0` with exactly [`NEWTON_CAP`] Newton steps, and
//!   [`wright_omega()`] is the closed form of `a u + b e^u = q`; a nonlinear feedback loop that
//!   cannot be solved in closed form (a ladder stage, a circuit) takes its solve from them.
//! - [`DiodeClipper`] (an RC-loaded antiparallel diode pair, Yeh, Abel and Smith 2007),
//!   [`TubeStage`] (a 12AX7 gain stage after Koren 1996, with its coupling capacitor as the
//!   [`FirstOrder::dc_blocker`](tutti_dsp_section::FirstOrder::dc_blocker)) and [`Hysteresis`]
//!   (the Jiles-Atherton model of magnetic hysteresis, Jiles and Atherton 1986) are circuits solved
//!   by the trapezoidal rule with a capped Newton step per sample.
//!
//! Every runner takes a [`Block`](tutti_buffers::Block) of its width, owns the ramp of its drive
//! (and the diode clipper's cutoff), renders the same bits however the stream is cut into blocks,
//! and resets a channel whose state holds a NaN or an infinity after the block that wrote it. The
//! crate is `no_std` and uses `alloc` for the per-channel states. Nothing allocates after a value
//! is built.
//!
//! # Examples
//!
//! The aliasing a curve makes, and what the antiderivative form takes out of it: a sine at 5 kHz
//! through the hard clip at drive 3, at 44.1 kHz, at the naive rate and at first order.
//!
//! ```
//! use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
//! use tutti_dsp_nonlinear::{Curve, Waveshape, Waveshaper, WaveshaperControls};
//! use tutti_units::{Drive, Samples};
//!
//! let sine: Vec<f32> = (0..441 * 9)
//!     .map(|i| (0.9 * (core::f64::consts::TAU * 5_000.0 * i as f64 / 44_100.0).sin()) as f32)
//!     .collect();
//! let render = |shape: Waveshape| {
//!     let mut shaper = Waveshaper::<f32>::new(ChannelCount::MONO, shape, Samples::new(240));
//!     shaper.retarget(&WaveshaperControls { drive: Drive::new(3.0) });
//!     shaper.jump_to_target();
//!     let mut out = vec![0.0f32; sine.len()];
//!     let mut block = Block::new(
//!         Planes::new(&sine, ChannelCount::MONO).unwrap(),
//!         PlanesMut::new(&mut out, ChannelCount::MONO).unwrap(),
//!     )
//!     .unwrap();
//!     shaper.process(None, &mut block).unwrap();
//!     out
//! };
//! let naive = render(Waveshape::new(Curve::HardClip));
//! let averaged = render(Waveshape::new(Curve::HardClip).first_order());
//! // The antiderivative form is the curve's mean over each segment: it is not the naive curve.
//! assert_ne!(naive, averaged);
//! ```
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod curve;
mod diode_clipper;
mod hysteresis;
mod solver;
#[cfg(test)]
mod testing;
mod tube_stage;
mod waveshape;
mod waveshaper;
mod wright;

pub use curve::Curve;
pub use diode_clipper::{ClipperDrive, DiodeClipper, DiodeClipperControls};
pub use hysteresis::{Hysteresis, HysteresisControls, HysteresisDrive};
pub use solver::{NEWTON_CAP, newton, newton_warm};
pub use tube_stage::{COUPLING_CORNER, TubeDrive, TubeStage, TubeStageControls};
pub use waveshape::{Antialiasing, SecondOrderCurve, Waveshape};
pub use waveshaper::{Waveshaper, WaveshaperControls};
pub use wright::wright_omega;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
