//! Dynamics: the envelope follower and level detector, the processors that shape a signal by its
//! level, and the loudness of ITU-R BS.1770.
//!
//! **The level.** [`Follower`] is a one-pole smoother whose pole is chosen by the state, the attack
//! while its target is above the value and the release below it, so it is not a filter section
//! ([`OnePole`](tutti_dsp_section::OnePole) is the pole). [`Detector`] follows the [`Measure`] of each
//! sample, [`Peak`] (`|x|`) or [`MeanSquare`] (`x * x`), as a level meter does. The key of a
//! processor, the signal its detector listens to, is read by [`key_levels`] as the loudest channel
//! at each frame; [`expect_key`] is the check a keyed processor makes of it, and a key with no
//! channels is not connected and reads as silence.
//!
//! **The curves.** [`CompressorCurve`] is the static curve of a compressor, the output level against
//! the input for a threshold, a ratio and a knee (a straight line below the knee, the ratio's line
//! above it, a parabola between), after Giannoulis, Massberg and Reiss (2012), "Digital Dynamic Range
//! Compressor Design: A Tutorial and Analysis"; [`LimiterCurve`] is the limiter's.
//!
//! **The processors**, each over a [`Block`](tutti_buffers::Block) of any width with one gain linked
//! across its channels:
//!
//! - [`Compressor`], feed-forward, with a [`KeyFilter`] on the detector's side;
//! - [`Gate`], a noise gate with a hold, and with a finite ratio a downward expander;
//! - [`Limiter`], a lookahead peak limiter over a sliding minimum, whose ceiling is a guarantee about
//!   samples, or about the true peak between them with [`Limiter::true_peak`] (the oversampler of
//!   `tutti-dsp-fir`, its `up_delay` the lookahead's floor);
//! - [`Brickwall`], a hard clip at a ceiling;
//! - [`TransientShaper`], the gain from a fast and a slow envelope of the same signal, and
//!   [`TransientDetector`], the position of each attack in them to the sample;
//! - [`Leveller`], a gain to a target short-term loudness;
//! - [`DynamicEq`], a bell filter whose gain follows the level of its own band;
//! - [`Multiband`], a [`Compressor`] per band of a Linkwitz-Riley crossover;
//! - [`EnvelopeFilter`], a state-variable filter whose cutoff follows the level.
//!
//! **Loudness** (ITU-R BS.1770-5, not a book): [`KWeighting`] is the pre-filter, a shelf and a
//! high-pass as state-variable sections; [`ChannelWeights`] and [`channel_weights`] are what each
//! speaker counts for; [`LoudnessMeter`] is the momentary, short-term and gated integrated loudness in
//! LKFS; [`TruePeakMeter`] is Annex 2's true-peak meter.
//!
//! **Controls and ramps.** A processor is built with its width and rate and takes plain controls
//! structs with `retarget`, which checks every control and changes nothing when one is refused
//! ([`ControlsError`]). A control that multiplies the output (a makeup, a range, a bypass) ramps over
//! the steps the processor was built with ([`GAIN_RAMP`], 5 ms, is the default length), counted on
//! the stream, so any cut of the stream into blocks renders the same bits. A control that the
//! algorithm reads at audio rate (a threshold, a ceiling; each band's threshold on a
//! [`Multiband`]) is also an optional per-frame signal of `process`.
//!
//! A processor is sized when it is built and nothing after that allocates or grows. A NaN or an
//! infinity in a key reads as quiet or as the largest `f32` level; one in the signal of a recursive
//! processor resets that channel's state after the block that had it, so nothing latches. The crate
//! is `no_std` and uses `alloc` for the delay lines and per-channel states.
//! Dynamics: the envelope follower and level detector, the processors that shape a signal by its
//! level, and BS.1770 loudness.
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod brickwall;
mod common;
mod compressor;
mod curve;
mod dynamic_eq;
mod envelope_filter;
mod error;
mod follower;
mod gate;
mod k_weighting;
mod key;
mod key_filter;
mod leveller;
mod limiter;
mod loudness_meter;
mod multiband;
mod sliding_min;
#[cfg(test)]
mod testing;
mod transient;
mod transient_detector;
mod true_peak_meter;
mod weights;

pub use brickwall::{Brickwall, BrickwallControls, BrickwallSignals};
pub use common::GAIN_RAMP;
pub use compressor::{Compressor, CompressorControls, CompressorSignals};
pub use curve::{CompressorCurve, LimiterCurve};
pub use dynamic_eq::{DynamicEq, DynamicEqControls, DynamicMode};
pub use envelope_filter::{EnvelopeFilter, EnvelopeFilterControls, FilterResponse};
pub use error::ControlsError;
pub use follower::{
    Detector, Follower, MeanSquare, MeanSquareDetector, Measure, Peak, PeakDetector,
};
pub use gate::{Gate, GateControls, GateSignals};
pub use k_weighting::KWeighting;
pub use key::{expect_key, key_levels};
pub use key_filter::KeyFilter;
pub use leveller::{Leveller, LevellerControls};
pub use limiter::{Limiter, LimiterControls, LimiterSignals, Lookahead};
pub use loudness_meter::LoudnessMeter;
pub use multiband::{
    BandControls, BandReductions, Multiband, MultibandControls, MultibandError, MultibandSignals,
};
pub use transient::{TransientControls, TransientShaper};
pub use transient_detector::{
    TransientDetector, TransientDetectorControls, TransientThreshold, TransientTime,
    TransientTimes, TransientTimesError,
};
pub use true_peak_meter::TruePeakMeter;
pub use weights::{ChannelWeight, ChannelWeightError, ChannelWeights, channel_weights};

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
