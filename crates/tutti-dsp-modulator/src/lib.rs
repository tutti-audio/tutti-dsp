//! Wobble and reshape a sound: tremolo, auto-pan, ring modulation and frequency shifting.
//!
//! These effects take *samples* (the numbers a sound card plays) and change them with a second,
//! simpler signal. To *modulate* means to change one thing by another.
//!
//! # Quick start
//!
//! A *tremolo* makes the volume rise and fall. Here it wobbles one second of A4, the 440 Hz note,
//! five times a second:
//!
//! ```
//! use tutti_dsp_modulator::tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
//! use tutti_dsp_modulator::tutti_dsp_interpolation::{Modulation, Offset};
//! use tutti_dsp_modulator::tutti_dsp_oscillator::{
//!     LfoWave, Oscillator, OscillatorStep, OscillatorWave,
//! };
//! use tutti_dsp_modulator::tutti_units::{Hz, SampleRate, Samples};
//! use tutti_dsp_modulator::{Tremolo, TremoloControls, TremoloSignals};
//!
//! let rate = SampleRate::HZ_48000;
//! let mut tone = Oscillator::new(OscillatorWave::Sine);
//! let step = OscillatorStep::<f32>::new(Hz::new(440.0), rate);
//! let input: Vec<f32> = (0..48_000).map(|_| tone.tick(step)).collect();
//!
//! // The default controls: 5 Hz, half depth.
//! let mut tremolo = Tremolo::new(
//!     ChannelCount::MONO,
//!     rate,
//!     LfoWave::Sine,
//!     &TremoloControls::DEFAULT,
//!     Samples::new(240),
//! );
//! let mut output = vec![0.0f32; 48_000];
//! let mut block = Block::new(
//!     Planes::new(&input, ChannelCount::MONO).unwrap(),
//!     PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
//! )
//! .unwrap();
//! // Signals of zeros: nothing else moves the rate or the depth.
//! let zeros = vec![0.0f32; 48_000];
//! let signals = TremoloSignals {
//!     rate: Modulation { law: Offset::Octaves, frames: &zeros },
//!     depth: Modulation { law: Offset::Linear, frames: &zeros },
//! };
//! tremolo.process(signals, &mut block).unwrap();
//!
//! // The pitch is unchanged: still 440 cycles.
//! let cycles = output.windows(2).filter(|w| w[0] > 0.0 && w[1] <= 0.0).count();
//! assert_eq!(cycles, 440);
//! // The volume swings between full and half.
//! let peak = |at: usize| output[at - 60..at + 60].iter().fold(0.0f32, |m, y| m.max(y.abs()));
//! assert!(peak(2_400) > 0.99 && peak(7_200) < 0.51);
//! ```
//!
//! The slow wave that moves the volume is a *low-frequency oscillator* (LFO): too slow to hear,
//! fast enough to feel.
//!
//! # Which should you use?
//!
//! - [`Tremolo`]: the volume rises and falls.
//! - [`AutoPan`]: the sound travels between the left and right speakers.
//! - [`RingModulator`]: multiplies by a tone, for metallic and robot sounds. Both new pitches are
//!   sums and differences; the originals vanish.
//! - [`FrequencyShifter`]: moves every frequency up or down by the same number of hertz.
//!
//! Inside an audio graph, the nodes of `tutti-nodes-modulator` wrap these.
//!
//! # What the effects share
//!
//! **Controls and signals.** Controls (such as [`TremoloControls`]) are set with `retarget`. Each
//! `process` also takes *signals*: one value per sample added to a control, for changes faster than
//! a block. A signal of zeros leaves the control exactly as it is.
//!
//! **Adding a signal.** Each signal is a [`Modulation`](tutti_dsp_interpolation::Modulation): the
//! values and whether they add in units or octaves. The sum is kept in the control's range.
//!
//! **Splitting into blocks.** The output does not depend on how the stream is cut into blocks.
//!
//! **Ramps.** A new depth moves there in a straight line over the `steps` given to the constructor.
//! A new carrier frequency or shift needs no ramp: the phase carries on, so nothing jumps.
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
//!
//! # Denormals
//!
//! The frequency shifter's filters compute in `f64` and set a decayed state to 0. Wrap the
//! processing in `flush_denormals::with_no_denormals`, as the filters of `tutti-dsp-section` ask,
//! so that tiny numbers do not slow the processor. The other effects have no state that decays.
//!
//! # Crate features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` of the four control types. It does
//!   not turn on `std`.
//!
//! The other crates whose types appear here are re-exported, such as [`tutti_units`], so your
//! `Cargo.toml` does not have to list them.
//!
//! The crate is `no_std` (with `alloc`), has no `unsafe` code and builds for
//! `wasm32-unknown-unknown`.
//!
//! # Background
//!
//! Udo Zölzer (ed.), *DAFX*, chapter "Modulators and demodulators"; and the "Frequency shifter" of
//! Vadim Zavalishin, *The Art of VA Filter Design*.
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

/// The channel counts and sample views this crate takes, re-exported.
pub use tutti_buffers;

/// [`Modulation`](tutti_dsp_interpolation::Modulation), how a signal moves a setting of this crate,
/// re-exported.
pub use tutti_dsp_interpolation;

/// [`StatefulProcessor`](tutti_dsp_processor::StatefulProcessor), how a runner skips the silence of
/// a modulator, re-exported.
pub use tutti_dsp_processor;

/// The LFO shapes this crate takes, re-exported.
pub use tutti_dsp_oscillator;

/// The units this crate's methods take and return, re-exported.
pub use tutti_units;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
