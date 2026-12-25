//! Dynamics: the envelope follower and level detector, the processors that shape a signal by its
//! level, and the loudness of ITU-R BS.1770.
//!
//! A *key* (a side-chain) is the signal a processor measures to decide how much gain to apply; by
//! default it is the processor's own input.
//!
//! **The level.** [`Follower`] is a one-pole smoother whose pole is chosen by the state, the attack
//! while its target is above the value and the release below it, so it is not a filter section
//! ([`OnePole`](tutti_dsp_section::OnePole) is the pole). [`Detector`] follows the [`Measure`] of each
//! sample, [`Peak`] (`|x|`) or [`MeanSquare`] (`x * x`), as a level meter does. The key of a
//! processor is read by [`key_levels`] as the loudest channel at each frame; [`expect_key`] is the
//! check a keyed processor makes of it, and a key with no channels is not connected and reads as
//! silence. A key sample that is not finite reads as silence too.
//!
//! **The curves.** A [`GainCurve`] is a static gain computer: a level in dB maps to a gain change in
//! dB. [`CompressorCurve`] is the static curve of a compressor, the output level against the input for
//! a threshold, a ratio and a knee (a straight line below the knee, the ratio's line above it, a
//! parabola between; the knee is the parabola that joins the two lines with the slope continuous);
//! [`UpwardCompressorCurve`] and [`UpwardExpanderCurve`] are its
//! upward counterparts (the levels under the threshold lifted toward it, the levels over it lifted
//! away, each by at most a range), derived here; [`LimiterCurve`] is the limiter's, this crate's own.
//!
//! **The processors**, each over a [`Block`](tutti_buffers::Block) of any width with one gain linked
//! across its channels:
//!
//! - [`Dynamics`], feed-forward, in three stages (a detector, the static curve, the smoothing of the
//!   gain change) and generic over its curve: a [`CompressorCurve`] makes a compressor, an
//!   [`UpwardCompressorCurve`] an upward compressor and an [`UpwardExpanderCurve`] an upward expander,
//!   with a [`KeyFilter`] on the detector's side;
//! - [`Gate`], a noise gate with a hold, and with a ratio (not `None`) a downward expander;
//! - [`Limiter`], a lookahead peak limiter: no output sample is over its ceiling, and with
//!   [`Limiter::true_peak`] the peaks between samples are limited too, measured on a copy of the
//!   signal oversampled four times by [`tutti_dsp_fir::Oversampler`] (how close they come to the
//!   ceiling is [`Limiter::TRUE_PEAK_MARGIN`]);
//! - [`Brickwall`], a hard clip at a ceiling;
//! - [`TransientShaper`], the gain from a fast and a slow envelope of the same signal, and
//!   [`TransientDetector`], the position of each attack in them to the sample;
//! - [`Leveller`], a gain to a target short-term loudness;
//! - [`DynamicEq`], a bell filter whose gain follows the level of its own band;
//! - [`Multiband`], a compressor per band of a Linkwitz-Riley crossover;
//! - [`EnvelopeFilter`], a state-variable filter whose cutoff follows the level.
//!
//! **Loudness.** [`KWeighting`] is the pre-filter of ITU-R BS.1770-5 (Annex 1), a shelf and a
//! high-pass as state-variable sections; [`ChannelWeights`] and [`channel_weights`] are what each
//! speaker counts for there. [`LoudnessMeter`] measures the gated integrated loudness of BS.1770-5
//! (Annex 1, eq. 5 to 7) in LKFS, and the momentary (400 ms) and short-term (3 s) loudness over the
//! windows of EBU Tech 3341 (V4, November 2023), and the loudness range of EBU Tech 3342 (V4,
//! November 2023). Its memory is fixed: the integrated loudness and the range are read from
//! histograms. [`TruePeakMeter`] is the true-peak meter of Annex 2, a reading for each channel.
//!
//! **Controls and ramps.** A processor is built with its width and rate and takes plain controls
//! structs with `retarget`, which checks every control and changes nothing when one is refused
//! ([`ControlsError`]). A control that multiplies the output (a makeup, a range, a bypass) ramps over
//! the `steps` the processor was built with ([`GAIN_RAMP`], 5 ms, is the default length), counted on
//! the stream, so the output is the same however the signal is split into blocks. A control that can
//! be driven at audio rate (a threshold, a time; each band's on a [`Multiband`]) also takes a
//! per-frame offset at `process`, added to the control's value at each frame and never smoothed.
//! The offsets of a filter's own controls (the cutoff and `Q` of an [`EnvelopeFilter`], the centre
//! and `Q` of a [`DynamicEq`]) are read once a stride of
//! [`ModulatedSvf::STRIDE`](tutti_dsp_section::ModulatedSvf::STRIDE) frames.
//!
//! **Non-finite and denormal values.** A processor is sized when it is built and nothing after that
//! allocates or grows. A key sample that is not finite reads as quiet, so one NaN or infinity cannot
//! hold a detector; one in the signal of a recursive processor resets that channel's state after the
//! block that had it, so nothing latches. A processor with a filter in it (the envelope filter, the
//! multiband compressor, the true-peak limiter) runs through the subnormals on its way to zero in
//! `f32`: after a burst, most of the next 200 000 outputs of an `f32` envelope filter or multiband
//! compressor were subnormal. The processors do not flush them; a caller that cannot afford the
//! cost wraps the render in `flush_denormals::with_no_denormals`, as the filters of
//! `tutti-dsp-section` ask.
//!
//! The crate is `no_std` and uses `alloc` for the delay lines and per-channel states.
//!
//! # Features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` of the controls and curves of the compressor, gate, limiter, leveller and the other processors, the multiband and dynamic equalizer designs, the K-weighting and the channel weights. It enables no `std`.
//!
//! # Examples
//!
//! A compressor takes a signal 20 dB over its threshold down by 15 dB:
//!
//! ```
//! use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
//! use tutti_dsp_dynamics::{CompressorCurve, Dynamics, DynamicsSignals, GAIN_RAMP};
//! use tutti_dsp_interpolation::{Modulation, Offset};
//! use tutti_units::{CompressionRatio, Db, SampleRate};
//!
//! let rate = SampleRate::HZ_48000;
//! let curve = CompressorCurve::new(Db::new(-20.0), Some(CompressionRatio::new(4.0).unwrap()), Db::new(0.0)).unwrap();
//! let mut compressor =
//!     Dynamics::<f32, _>::new(ChannelCount::MONO, rate, GAIN_RAMP.to_samples_ceil(rate), curve);
//!
//! let input = [1.0f32; 64]; // 20 dB over the threshold
//! let mut output = [0.0f32; 64];
//! let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
//! // A compressor on its own signal listens to its input.
//! // Nothing drives the controls.
//! let zeros = [0.0f32; 64];
//! let still = Modulation { law: Offset::Linear, frames: &zeros };
//! let signals = DynamicsSignals { threshold: still, makeup: still, attack: still, release: still };
//! compressor.process(signals, block.input(), &mut block).unwrap();
//! // 4:1 over -20 dB takes 20 dB over to 5 dB over: a reduction of 15 dB.
//! assert!((output[0] - 10f32.powf(-15.0 / 20.0)).abs() < 1e-5);
//! ```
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

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
