//! Artificial reverberation, as in Julius O. Smith, *Physical Audio Signal Processing*, chapter 3
//! ("Artificial Reverberation": early reflections, Schroeder reverberators, Freeverb, feedback
//! delay network reverberation), built on the delay lines of `tutti-dsp-delay-line`.
//!
//! - [`Network`] is a reverb as a value: [`Stage`]s in series, [`Tap`]s (early reflections),
//!   [`AllPass`]es (diffusers) and an [`Fdn`] of [`Line`]s through a [`Matrix`] with an
//!   [`Absorption`] each. It says how a reverb decays ([`rt60`](Network::rt60),
//!   [`is_lossless`](Network::is_lossless)) and how long it rings ([`tail`](Network::tail)) without
//!   running it. [`Freeverb`], [`FdnReverb`], [`PlateReverb`] and [`SpringReverb`] each give theirs
//!   (`network`), and a test renders each and compares the decay of the render with the network's.
//! - [`Absorption`] is Jot's loop filter: from the decay times at DC and at Nyquist (a one-pole), or of
//!   three bands (a gain and two shelves), it makes each line of an [`FdnReverb`] fall at the same
//!   rate, whatever its length. [`MaxDecay`] is the longest decay a control may ask for, the ceiling of
//!   a reverb's tail.
//! - [`Freeverb`] (eight damped feedback combs and four all-passes a channel), [`FdnReverb`] (a
//!   feedback delay network of any number of lines through a [`Matrix`]), [`PlateReverb`] (Dattorro's
//!   figure-eight tank) and [`SpringReverb`] (a dispersive loop) process a [`Block`](tutti_buffers::Block).
//! - [`EarlyReflections`] is a tapped delay line; [`ShoeboxRoom`] makes the taps of a rectangular room
//!   by the image-source method. [`VelvetNoise`] is a sparse sequence and [`Decorrelator`] a velvet
//!   filter on each channel.
//!
//! **Controls and ramps.** A reverb's controls move on ramps it owns, 20 ms long, and take a step at
//! the start of each chunk of 32 frames counted from the last reset, so the render is the same for
//! any cut of the stream into blocks. A control that cannot be asked for is refused at the call with a
//! named error and the reverb is left as it was; one past its range is held to it.
//!
//! **Tail.** Each reverb's `tail` is where its controls are aimed (the longer of the aimed and the
//! present figure while a ramp moves), erring long. `tail_at(&controls)` is the tail at controls not
//! yet taken, which a node asks for the longest value of a control it drives: the reverb is untouched,
//! and it does not fall as a decay rises. `tail_ceiling` is the longest any controls make: the
//! ceiling a node declares and narrows per block. A lossless loop is [`Tail::Unbounded`], so an
//! [`FdnReverb`], which takes infinite decays, has [`Tail::Unbounded`] for a ceiling and
//! [`finite_tail_ceiling`](FdnReverb::finite_tail_ceiling) for the decays it holds to [`MaxDecay`].
//!
//! **Features of a node.** What a node adds in front of or behind a reverb (the pre-delay, the stereo
//! width, the wet level) is the node's: a [`Delay`](tutti_dsp_delay_line::Delay) before it, a
//! mid/side gain after it. What changes what [`process`](FdnReverb::process) reads is the reverb's: the
//! three decay bands, the size, the diffusion and the modulation of [`FdnReverb`], and the diffusion
//! and the modulation of [`PlateReverb`].
//!
//! **Non-finite values.** A NaN or an infinity that reaches a loop is passed on in the block that
//! wrote it and the loop is reset after that block; early reflections and the decorrelator have no loop
//! and the value leaves after their longest delay.
//!
//! The crate is `no_std` and uses `alloc` for the lines.
//!
//! [`Tail::Unbounded`]: tutti_units::Tail::Unbounded
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod absorption;
mod chunk;
mod decorrelator;
mod early_reflections;
mod fdn_reverb;
mod freeverb;
mod matrix;
mod max_decay;
mod network;
mod plate_reverb;
mod shoebox;
mod spring_reverb;
mod velvet;

pub use absorption::{Absorption, AbsorptionError};
pub use chunk::CHUNK;
pub use decorrelator::Decorrelator;
pub use early_reflections::{EarlyReflections, EarlyReflectionsError, MAX_TAP_DELAY};
pub use fdn_reverb::{FdnControlError, FdnControls, FdnError, FdnLayout, FdnReverb, MAX_LINES};
pub use freeverb::{Freeverb, FreeverbControls};
pub use matrix::{Matrix, MatrixError};
pub use max_decay::MaxDecay;
pub use network::{AllPass, Fdn, Line, Network, Stage, Tap};
pub use plate_reverb::{PlateControls, PlateError, PlateLayout, PlateReverb};
pub use shoebox::{ReflectionOrder, ShoeboxError, ShoeboxRoom, Wall};
pub use spring_reverb::{
    MAX_STAGES, SpringControlError, SpringControls, SpringError, SpringLayout, SpringReverb,
};
pub use velvet::{VelvetDensity, VelvetLength, VelvetNoise, VelvetNoiseError, VelvetPulse};

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
