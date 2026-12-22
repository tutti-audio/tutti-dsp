//! Modulators, as in Udo Zölzer (ed.), *DAFX* (chapter "Modulators and demodulators") and the
//! "Frequency shifter" of Vadim Zavalishin, *The Art of VA Filter Design*: a signal changed by a
//! second one.
//!
//! - [`Tremolo`] multiplies the input by a gain that an LFO moves between unity and `1 - |depth|`; a
//!   negative depth swings it the other way.
//! - [`AutoPan`] places a stereo pair between left and right by an LFO, under the equal-power law of
//!   `tutti-dsp-spatial`, so a source in both channels keeps its power across the sweep.
//! - [`RingModulator`] multiplies the input by a sine carrier. A sine in gives its sum and difference
//!   frequencies, with neither the carrier nor the input.
//! - [`FrequencyShifter`] moves every frequency of the input by a shift in hertz, up or down, by
//!   single-sideband modulation of the quadrature pair of
//!   [`PhaseSplitter`](tutti_dsp_recursive_design::PhaseSplitter). Within
//!   [`quadrature_band`](tutti_dsp_recursive_design::quadrature_band) the sideband it should not make
//!   is at most `tan(QUADRATURE_ERROR / 2)` of the wanted one (-44 dB), where
//!   [`QUADRATURE_ERROR`](tutti_dsp_recursive_design::QUADRATURE_ERROR) is the splitter's phase error.
//!
//! A tremolo's and an auto-pan's LFO is the closed form of its wave at each frame, and a carrier's phase
//! is an exact integer count, so with the same controls any cut of the stream into blocks renders the
//! same bits. A depth that [`retarget`](Tremolo::retarget) moves is ramped over the `steps` the effect
//! was built with; a carrier's or a shift's frequency is not ramped, because a change of frequency
//! bends the phase's slope and never jumps it.
//!
//! Each effect takes per-frame offsets of the controls a signal moves: the [`Tremolo`] and the
//! [`AutoPan`] of their rate and depth, the [`RingModulator`] of its frequency and the
//! [`FrequencyShifter`] of its shift. `process` is given a signals struct of required
//! [`Modulation`](tutti_dsp_interpolation::Modulation)s, added frame by frame to the control's
//! value by their law and clamped into the control's range. A signal of zeros is the control alone,
//! bit for bit.
//!
//! The frequency shifter's two all-pass chains are direct-form sections: in `f32` their output can
//! stay in the subnormal range long after the input stops, which is slow on many CPUs. Wrap the
//! render in `flush_denormals::with_no_denormals`, as the filters of `tutti-dsp-section` ask. The
//! tremolo, the auto-pan and the ring modulator have no state that decays.
//!
//! The crate is `no_std` and uses `alloc` for the per-channel states.
//!
//! # Features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` of the controls of the tremolo, auto-pan, ring modulator and frequency shifter. It enables no `std`.
//!
//! # Examples
//!
//! A tremolo at half depth scales a block of 0.5 by a gain that starts at three quarters:
//!
//! ```
//! use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
//! use tutti_dsp_interpolation::{Modulation, Offset};
//! use tutti_dsp_modulator::{Tremolo, TremoloControls, TremoloSignals};
//! use tutti_dsp_oscillator::LfoWave;
//! use tutti_units::{SampleRate, Samples};
//!
//! let mut tremolo = Tremolo::new(
//!     ChannelCount::STEREO,
//!     SampleRate::HZ_48000,
//!     LfoWave::Sine,
//!     &TremoloControls::DEFAULT,
//!     Samples::new(240),
//! );
//!
//! let input = [0.5f32; 2 * 64];
//! let mut output = [0.0f32; 2 * 64];
//! let mut block = Block::new(
//!     Planes::new(&input, ChannelCount::STEREO).unwrap(),
//!     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
//! )
//! .unwrap();
//! // Nothing drives the rate or the depth: both signals are zeros.
//! let zeros = [0.0f32; 64];
//! let rate = Modulation { law: Offset::Octaves, frames: &zeros };
//! let depth = Modulation { law: Offset::Linear, frames: &zeros };
//! tremolo.process(TremoloSignals { rate, depth }, &mut block).unwrap();
//! // The wave starts at zero, so the gain starts at `1 - depth / 2`: three quarters at half depth.
//! assert!((output[0] - 0.375).abs() < 1e-6);
//! ```
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod auto_pan;
mod frequency_shifter;
mod lfo_depth;
mod per_frame;
mod ring_modulator;
#[cfg(all(test, feature = "serde"))]
mod serde_tests;
mod tremolo;

pub use auto_pan::{AutoPan, AutoPanControls, AutoPanSignals};
pub use frequency_shifter::{FrequencyShifter, FrequencyShifterControls, FrequencyShifterSignals};
pub use ring_modulator::{RingModulator, RingModulatorControls, RingModulatorSignals};
pub use tremolo::{Tremolo, TremoloControls, TremoloSignals};

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
