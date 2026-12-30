//! Warmth and distortion for audio: waveshapers, a diode pedal, a tube stage and tape-like
//! saturation.
//!
//! All of these bend the samples of a sound. A *sample* is one number of the sound, between -1 and
//! 1 at full scale. A straight line leaves the sound alone. A bent one adds *harmonics*: new tones
//! at multiples of each note's frequency, heard as warmth when there are few and as distortion when
//! there are many. The *drive* is a gain on the way in: the louder the signal gets there, the more
//! it is bent.
//!
//! In an audio graph, the nodes of `tutti-nodes-distortion` wrap these processors.
//!
//! # Examples
//!
//! A `tanh` waveshaper leaves a quiet sample nearly alone and squashes a loud one:
//!
//! ```
//! use tutti_dsp_nonlinear::tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
//! use tutti_dsp_nonlinear::tutti_units::Samples;
//! use tutti_dsp_nonlinear::{Curve, Waveshape, Waveshaper};
//!
//! let glide = Samples::new(240); // a new drive glides over 240 frames
//! let mut shaper = Waveshaper::<f32>::new(ChannelCount::MONO, Waveshape::new(Curve::Tanh), glide);
//!
//! let input = [0.01f32, 2.0]; // quiet, then loud
//! let mut output = [0.0f32; 2];
//! let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
//! shaper.process(None, &mut block).unwrap(); // `None`: no per-sample drive
//!
//! assert!((output[0] - 0.01).abs() < 1e-6); // quiet: unchanged
//! assert!(output[1] > 0.96 && output[1] < 1.0); // loud: bent toward 1
//! ```
//!
//! # What is here
//!
//! For a simple distortion curve:
//!
//! - [`Waveshaper`] bends every sample through a [`Curve`].
//! - [`Wavefolder`] turns loud signals back on themselves.
//! - [`ChebyshevShaper`] adds exactly the harmonics you choose.
//! - [`rectify`] flips or silences the negative half of a wave.
//!
//! For the sound of a circuit or a material:
//!
//! - [`DiodeClipper`] is the clipping of a guitar pedal.
//! - [`TubeStage`] is a vacuum tube amplifier stage.
//! - [`Hysteresis`] is the saturation of tape and transformers.
//!
//! To build your own circuit model, [`newton`] solves an equation in a fixed number of steps and
//! [`wright_omega`] solves a diode's in closed form.
//!
//! # Aliasing
//!
//! The *sample rate* is how many samples there are in a second. It can only store tones below half
//! of that, the *Nyquist frequency*. Harmonics above it do not vanish: they fold back as false,
//! out-of-tune tones, called *aliasing*.
//!
//! There are two ways to reduce it:
//!
//! - Antialiasing in the shaper itself ([`Antialiasing`]).
//! - Running the processor at a higher rate, with an
//!   [`Oversampler`](tutti_dsp_fir::Oversampler) around it.
//!
//! Antialiasing replaces the curve by its average between two inputs. For a step from 0 to 1
//! through the hard clip, that gives one half instead of a jump:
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
//!
//! # Using a processor
//!
//! A processor is made with its number of channels, and `retarget` changes its settings. A setting
//! that is not a finite number is refused ([`NonFiniteControl`]). New settings glide, so they do
//! not click. Cutting a sound into blocks differently does not change the output.
//!
//! Only constructing and cloning allocate, so `process` and `retarget` are safe on an audio thread.
//! A channel that holds a NaN or an infinity after a block starts from rest at the next one.
//!
//! In `f32`, the tube stage and the diode clipper fade through *subnormal* numbers, which are very
//! slow on some CPUs. After a short burst, a 192 kHz tube stage's output was subnormal for about a
//! third of the next 400 000 frames. Where that matters, render inside
//! `flush_denormals::with_no_denormals`.
//!
//! For the theory, see Vadim Zavalishin, *The Art of VA Filter Design*, chapter 6.
//!
//! # Crate features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` for the curves, settings, material and
//!   drive types.
//! - `param` (off by default): `ClipperDrive`, `TubeDrive` and `HysteresisDrive` are each a
//!   `tutti_param::ParamValue`, so each can be a `tutti_param::Param`.
//!
//! The other crates whose types appear here are re-exported, such as [`tutti_units`], so your
//! `Cargo.toml` does not have to list them.
//!
//! The crate is `no_std`, and uses `alloc`.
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

/// [`StatefulProcessor`](tutti_dsp_processor::StatefulProcessor), how a runner skips the silence of
/// a processor, re-exported.
pub use tutti_dsp_processor;

/// The channel counts and sample views this crate takes, re-exported.
pub use tutti_buffers;

/// The oversampling factors this crate takes, re-exported.
pub use tutti_dsp_fir;

/// [`Param`](tutti_param::Param) and the traits that let it hold this crate's settings,
/// re-exported.
#[cfg(feature = "param")]
pub use tutti_param;

/// The units this crate's methods take and return, re-exported.
pub use tutti_units;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
