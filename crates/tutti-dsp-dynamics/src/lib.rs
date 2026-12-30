//! Compressors, limiters, gates and loudness meters for audio.
//!
//! These processors change the volume of a sound by how loud it is. They work on blocks of samples,
//! on any number of channels. A *sample* is one number of the sound, between -1 and 1 at full
//! scale. The *sample rate* is how many there are per second, here 48 000.
//!
//! Levels are in *decibels* (dB): 0 dB is full scale, and every -6 dB halves the size. A *gain* is
//! a factor on the samples, and it too is given in dB.
//!
//! In an audio graph, the nodes of `tutti-nodes-dynamics` wrap these processors.
//!
//! # Examples
//!
//! A *compressor* turns loud parts down, to even out a voice. The *threshold* is the level where it
//! starts, and the *ratio* how much it holds back. Here 4:1 over -20 dB:
//!
//! ```
//! use tutti_dsp_dynamics::tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
//! use tutti_dsp_dynamics::tutti_dsp_interpolation::{Modulation, Offset};
//! use tutti_dsp_dynamics::tutti_units::{CompressionRatio, Db, SampleRate};
//! use tutti_dsp_dynamics::{CompressorCurve, Dynamics, DynamicsSignals, GAIN_RAMP};
//!
//! let rate = SampleRate::HZ_48000;
//! let ratio = Some(CompressionRatio::new(4.0).unwrap());
//! let curve = CompressorCurve::new(Db::new(-20.0), ratio, Db::new(0.0)).unwrap();
//! let ramp = GAIN_RAMP.to_samples_ceil(rate);
//! let mut compressor = Dynamics::<f32, _>::new(ChannelCount::MONO, rate, ramp, curve);
//!
//! // 32 loud samples at 0 dB, then 32 quiet ones at -26 dB.
//! let mut input = [1.0f32; 64];
//! input[32..].fill(0.05);
//! let mut output = [0.0f32; 64];
//! let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
//! // Nothing moves the settings while this block plays.
//! let zeros = [0.0f32; 64];
//! let still = Modulation { law: Offset::Linear, frames: &zeros };
//! let signals = DynamicsSignals { threshold: still, makeup: still, attack: still, release: still };
//! // The compressor listens to the sound it compresses.
//! compressor.process(signals, block.input(), &mut block).unwrap();
//!
//! // Loud is 20 dB over the threshold: 4:1 leaves 5 dB, a cut of 15 dB.
//! let want = 10f32.powf(-15.0 / 20.0);
//! assert!((output[0] - want).abs() < 1e-5);
//! // Quiet is under the threshold: unchanged.
//! assert_eq!(output[63], 0.05);
//! ```
//!
//! # What is here
//!
//! To even out or shape loudness:
//!
//! - [`Dynamics`] is a compressor, or with another [curve](GainCurve) an upward compressor or
//!   expander.
//! - [`Leveller`] turns a signal up or down toward a target loudness.
//! - [`Multiband`] compresses low, middle and high parts separately.
//!
//! To stop peaks:
//!
//! - [`Limiter`] turns the gain down before a peak arrives.
//! - [`Brickwall`] cuts off whatever is over a ceiling.
//!
//! To silence noise between words, use [`Gate`].
//!
//! To change the character of a sound:
//!
//! - [`TransientShaper`] makes the hit at the start of each note stronger or softer.
//! - [`DynamicEq`] turns one frequency band up or down as it gets loud.
//! - [`EnvelopeFilter`] moves a filter's cutoff with the loudness ("auto-wah").
//!
//! To measure:
//!
//! - [`LoudnessMeter`] reads loudness as broadcasters do (LUFS).
//! - [`TruePeakMeter`] reads peaks, including those between samples.
//! - [`TransientDetector`] finds the sample where each note starts.
//! - [`Follower`], [`PeakDetector`] and [`MeanSquareDetector`] track a level, to build your own.
//!
//! # Using a processor
//!
//! A processor is made with its number of channels and the sample rate. `retarget` changes its
//! settings, and changes nothing if one is refused ([`ControlsError`]). `process` runs one block.
//!
//! Settings that change the output's volume glide over a few milliseconds ([`GAIN_RAMP`]), so they
//! do not click. Cutting a sound into blocks differently does not change the output.
//!
//! `process` also takes a `*Signals` struct, which can move a setting sample by sample. A setting
//! that nothing moves takes a slice of zeros, as above.
//!
//! The *key* is the signal a processor listens to. It is usually the input itself. Another signal,
//! a *side-chain*, ducks music under a voice.
//!
//! # Attack, release and look-ahead
//!
//! A processor does not change its gain at once. The *attack* time is how fast it reacts when the
//! sound gets loud, and the *release* how fast it recovers. Short times follow each wave and can
//! distort, and long ones let the start of a note through.
//!
//! A limiter cannot wait for an attack. It delays the sound by a few milliseconds, its
//! *look-ahead*, and turns down before the peak plays.
//!
//! # Real-time use
//!
//! Only constructing and cloning allocate, so `process` and `retarget` are safe on an audio thread.
//!
//! Bad input does not stick. A NaN or infinity in the key reads as quiet. In a processor with a
//! filter, a bad sample in the signal resets that channel's filter after the block.
//!
//! In `f32`, a processor with a filter fades through *subnormal* numbers, which are very slow on
//! some CPUs. After a burst, most of the next 200 000 outputs of an envelope filter or multiband
//! compressor were subnormal. Where that matters, render inside
//! `flush_denormals::with_no_denormals`.
//!
//! # Crate features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` for the settings, curves and designs.
//!
//! The other crates whose types appear here are re-exported, such as [`tutti_units`], so your
//! `Cargo.toml` does not have to list them.
//!
//! The crate is `no_std`, and uses `alloc`.
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod brickwall;
mod common;
mod curve;
mod dynamic_eq;
mod dynamics;
mod envelope_filter;
mod error;
mod follower;
mod gain_ramp;
mod gate;
mod k_weighting;
mod key;
mod key_filter;
mod leveller;
mod limiter;
mod loudness_meter;
mod multiband;
#[cfg(all(test, feature = "serde"))]
mod serde_tests;
mod sliding_min;
#[cfg(test)]
mod testing;
mod transient;
mod transient_detector;
mod true_peak_meter;
mod weights;

pub use brickwall::{Brickwall, BrickwallControls, BrickwallSignals};
pub use common::{GAIN_RAMP, MAX_KNEE, MAX_MAKEUP, MAX_RANGE, MAX_THRESHOLD};
pub use curve::{
    CompressorCurve, GainCurve, LimiterCurve, UpwardCompressorCurve, UpwardExpanderCurve,
};
pub use dynamic_eq::{DynamicEq, DynamicEqControls, DynamicEqSignals, DynamicMode};
pub use dynamics::{Dynamics, DynamicsControls, DynamicsSignals};
pub use envelope_filter::{
    EnvelopeFilter, EnvelopeFilterControls, EnvelopeFilterSignals, FilterResponse,
};
pub use error::ControlsError;
pub use follower::{
    Detector, Follower, MeanSquare, MeanSquareDetector, Measure, Peak, PeakDetector,
};
pub use gate::{Gate, GateControls, GateSignals};
pub use k_weighting::KWeighting;
pub use key::{expect_key, key_levels};
pub use key_filter::KeyFilter;
pub use leveller::{Leveller, LevellerControls, LevellerSignals};
pub use limiter::{Limiter, LimiterControls, LimiterSignals, Lookahead};
pub use loudness_meter::LoudnessMeter;
pub use multiband::{
    BandControls, BandReductions, Multiband, MultibandControls, MultibandError, MultibandSignals,
};
pub use transient::{TransientControls, TransientShaper, TransientSignals};
pub use transient_detector::{
    TransientDetector, TransientDetectorDesign, TransientThreshold, TransientTime, TransientTimes,
    TransientTimesError,
};
pub use true_peak_meter::TruePeakMeter;
pub use weights::{ChannelWeight, ChannelWeightError, ChannelWeights, channel_weights};

/// The complex numbers this crate's frequency responses are given in, re-exported.
pub use num_complex;

/// The channel counts and sample views this crate takes, re-exported.
pub use tutti_buffers;

/// The errors of the FIR filters this crate builds, re-exported.
pub use tutti_dsp_fir;

/// [`Modulation`](tutti_dsp_interpolation::Modulation), how a signal moves a setting of this crate,
/// re-exported.
pub use tutti_dsp_interpolation;

/// The crossover designs this crate's multiband processors take, re-exported.
pub use tutti_dsp_recursive_design;

/// The filters and filter errors this crate's side chains use, re-exported.
pub use tutti_dsp_section;

/// [`StatefulProcessor`](tutti_dsp_processor::StatefulProcessor), how a runner skips the silence of
/// a processor, re-exported.
pub use tutti_dsp_processor;

/// The units this crate's methods take and return, re-exported.
pub use tutti_units;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
