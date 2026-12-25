//! Nonlinear processing, after Vadim Zavalishin, *The Art of VA Filter Design*, chapter 6
//! ("Nonlinearities": 6.1 "Waveshaping", 6.2 "Saturators", 6.4 "Nonlinear zero-delay feedback
//! equation", 6.5 "Iterative methods", 6.13 "Antialiasing of waveshaping"), and the circuit models
//! of the literature named at each type.
//!
//! - [`Curve`] is a memoryless waveshaping curve (`tanh`, `atan`, softsign, the hard clip, the
//!   triangle fold, two staircases, and the asymmetric `TanhClip`, whose sine has even harmonics
//!   and a DC offset that [`FirstOrder::dc_blocker`](tutti_dsp_section::FirstOrder::dc_blocker)
//!   removes). [`Waveshape`] is a curve with the order of
//!   [`Antialiasing`] it is shaped with: the antiderivative antialiasing of Parker, Zavalishin and
//!   Le Bivic (DAFx 2016) replaces the curve at a sample by its mean over the segment from the
//!   input before, to the second order for the two curves that have an elementary second
//!   antiderivative ([`SecondOrderCurve`]). [`Waveshaper`] runs a [`Waveshape`] over a block, at a
//!   drive it ramps. Shaping at a higher rate between the half-band
//!   [`Oversampler`](tutti_dsp_fir::Oversampler) of `tutti-dsp-fir` keeps the harmonics from
//!   folding; [`Antialiasing::latency`] and [`Antialiasing::tail`] count the delay and the
//!   ring-out of the antialiasing at that rate.
//! - [`ChebyshevShaper`] applies a [`ChebyshevCurve`], a weight for each harmonic over the Chebyshev
//!   polynomials, so a full-scale sine comes out as exactly those harmonics. [`Wavefolder`] applies
//!   the [`LockhartFold`], the Lockhart wavefolder's transfer function in closed form on
//!   [`wright_omega`] (Esqueda, Pöntynen, Parker and Bilbao 2017). Both take the first order of
//!   [`Antialiasing`], from the closed-form antiderivative, and the drive of a [`Waveshaper`].
//! - [`newton`] and [`newton_warm`] find a root of `f` with a fixed number `CAP` of Newton steps,
//!   a count you pass as a const generic ([`NEWTON_CAP`], 2, is the count that suffices when you
//!   start from a close closed-form guess), and [`wright_omega`] is the closed form of
//!   `a u + b e^u = q`; a nonlinear feedback loop that cannot be solved in closed form (a ladder
//!   stage, a circuit) takes its solve from them.
//! - [`DiodeClipper`] (an RC-loaded antiparallel diode pair, Yeh, Abel and Smith 2007) and
//!   [`TubeStage`] (a 12AX7 gain stage after Koren 1996, with its coupling capacitor as the
//!   [`FirstOrder::dc_blocker`](tutti_dsp_section::FirstOrder::dc_blocker)) are circuits solved
//!   by the trapezoidal rule with a capped Newton step per sample. [`Hysteresis`] (the
//!   Jiles-Atherton model of magnetic hysteresis, Jiles and Atherton 1986) is solved along the
//!   effective field in a bounded number of steps.
//!
//! - [`rectify`] is the half-wave to full-wave rectifier as a function of one sample and an amount.
//!
//! Every processor here takes a [`Block`](tutti_buffers::Block) of its width, owns the ramp of its
//! drive (and the diode clipper's cutoff), gives the same output however the signal is split into
//! blocks, and resets a channel whose state holds a NaN or an infinity after the block that wrote it.
//! A control that is not a finite number is refused when it is given ([`NonFiniteControl`]). The
//! crate is `no_std` and uses `alloc` for the per-channel states. Nothing allocates after a value
//! is built.
//!
//! The tube stage and the diode clipper run through the subnormals on their way to zero in `f32`
//! (after a short burst a 192 kHz tube stage's output was subnormal for about a third of the next
//! 400 000 frames), so a caller that cannot afford the cost wraps the render in
//! `flush_denormals::with_no_denormals`, as the filters of `tutti-dsp-section` ask.
//!
//! # Features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` of the curves and shapes, the controls, the material and the range-checked values. It enables no `std`.
//! - `param` (off by default): `ClipperDrive`, `TubeDrive` and `HysteresisDrive` are each a `tutti_param::ParamValue` that holds the drive's decibels, so each can be a `tutti_param::Param`. It enables no `std`.
//!
//! # Examples
//!
//! A step from 0 to 1 through the hard clip at drive 1: the curve at each sample jumps to 1 at the
//! step, and the antiderivative form of first order gives the mean of the curve over the segment
//! the input crossed, `(1/2 - 0) / (1 - 0)`, which is half.
//!
//! ```
//! use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
//! use tutti_dsp_nonlinear::{Curve, Waveshape, Waveshaper, WaveshaperControls};
//! use tutti_units::Samples;
//!
//! let step = [0.0f32, 0.0, 1.0, 1.0, 1.0];
//! let render = |shape: Waveshape| {
//!     let mut shaper = Waveshaper::<f32>::new(ChannelCount::MONO, shape, Samples::new(240));
//!     shaper.retarget(&WaveshaperControls::default()).unwrap();
//!     shaper.jump_to_target();
//!     let mut out = [0.0f32; 5];
//!     let mut block = Block::new(
//!         Planes::new(&step, ChannelCount::MONO).unwrap(),
//!         PlanesMut::new(&mut out, ChannelCount::MONO).unwrap(),
//!     )
//!     .unwrap();
//!     shaper.process(None, &mut block).unwrap();
//!     out
//! };
//! assert_eq!(render(Waveshape::new(Curve::HardClip))[2], 1.0);
//! assert_eq!(render(Waveshape::new(Curve::HardClip).with_first_order_antialiasing())[2], 0.5);
//! ```
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod chebyshev;
mod curve;
mod diode_clipper;
mod drive_units;
mod error;
mod hysteresis;
mod rectifier;
#[cfg(all(test, feature = "serde"))]
mod serde_tests;
mod shaped;
mod solver;
#[cfg(test)]
mod testing;
mod tube_stage;
mod wavefolder;
mod waveshape;
mod waveshaper;
mod wright;

pub use chebyshev::{ChebyshevCurve, ChebyshevShaper, HarmonicCount, MAX_HARMONICS};
pub use curve::Curve;
pub use diode_clipper::{ClipperDrive, DiodeClipper, DiodeClipperControls};
pub use error::NonFiniteControl;
pub use hysteresis::{Hysteresis, HysteresisControls, HysteresisDrive, HysteresisMaterial};
pub use rectifier::rectify;
pub use solver::{NEWTON_CAP, newton, newton_warm};
pub use tube_stage::{COUPLING_CORNER, TubeDrive, TubeStage, TubeStageControls};
pub use wavefolder::{FoldLoad, LockhartFold, Wavefolder};
pub use waveshape::{Antialiasing, SecondOrderCurve, Waveshape};
pub use waveshaper::{Waveshaper, WaveshaperControls};
pub use wright::wright_omega;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
