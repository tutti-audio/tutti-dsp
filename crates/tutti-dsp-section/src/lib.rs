//! Filters that make a sound darker, brighter or fuller: low-pass, high-pass, EQ and more.
//!
//! A *filter* makes some frequencies louder or quieter than others. The *cutoff* is the frequency
//! where it starts to act, in hertz.
//!
//! You design a filter from a cutoff and the *sample rate* (samples per second). Then you run audio
//! through it, `f32` or `f64`, on any number of channels.
//!
//! # Quick start
//!
//! A low-pass that dulls a bright tone:
//!
//! ```
//! use tutti_dsp_section::tutti_buffers::{ChannelCount, PlanesMut};
//! use tutti_dsp_section::tutti_units::{Hz, Q, SampleRate, Samples};
//! use tutti_dsp_section::{Filter, SecondOrder};
//!
//! let rate = SampleRate::HZ_48000;
//! // `Q` says how sharp the corner is. `BUTTERWORTH` is the flattest one, with no bump.
//! let dull = SecondOrder::lowpass(Hz::new(1_000.0), Q::BUTTERWORTH, rate)?;
//! // Later changes of design are spread over 64 samples, so they do not click.
//! let mut filter = Filter::new(ChannelCount::MONO, dull, Samples::new(64));
//!
//! // A bright 12 kHz tone: four samples a cycle.
//! let mut audio: Vec<f32> = [0.0, 1.0, 0.0, -1.0].repeat(120);
//! filter.process_in_place(&mut PlanesMut::mono(&mut audio))?;
//!
//! // Far above the cutoff, less than 1 % of the tone is left.
//! assert!(audio[240..].iter().all(|y| y.abs() < 0.01));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! Inside an audio graph, the crate `tutti-nodes-filter` has ready-made filter nodes.
//!
//! # Which filter should you take?
//!
//! For a tone control (bass, treble, one band of an equalizer):
//!
//! - [`SecondOrder`] in a [`Filter`]: [`low_shelf`](SecondOrder::low_shelf),
//!   [`high_shelf`](SecondOrder::high_shelf) and [`peaking`](SecondOrder::peaking), with a gain in
//!   decibels.
//! - [`FirstOrder`]: the same jobs with a gentler slope, and a DC blocker.
//!
//! For a cutoff that moves:
//!
//! - [`ModulatedSvf`]: a signal drives the cutoff, such as a slow oscillator or an envelope.
//! - [`Svf`] in a [`Filter`]: a knob that moves now and then.
//! - [`TptFirstOrder`]: a gentle filter you redesign as often as every sample.
//!
//! For the sound of an analog synthesizer, take the Moog ladder or one of its neighbors from the
//! crate `tutti-dsp-analog-filter`.
//!
//! For other jobs:
//!
//! - [`Series`] and [`SeriesFilter`]: several filters one after another, for a steeper slope.
//! - [`Parallel`]: several filters side by side, summed.
//! - [`pinking`]: turns white noise into pink noise.
//! - [`OnePole`]: smooths a control value, such as a volume.
//! - [`OrthogonalAllPass`]: the stage of a phaser.
//!
//! # What a section is
//!
//! A *section* is one small filter: a few coefficients (the numbers of its formula) and a state per
//! channel. The state is what it remembers of past samples.
//!
//! *First-order* and *second-order* say how far back it remembers. A second-order section is also
//! called a *biquad*.
//!
//! Every section has a `tick` method that filters one sample. The [`Section`] trait is what generic
//! code needs.
//!
//! Calling `tick` yourself, one voice at a time:
//!
//! ```
//! use tutti_dsp_section::{FirstOrder, FirstOrderState};
//! use tutti_units::{Hz, SampleRate};
//!
//! let lowpass = FirstOrder::<f64>::lowpass(Hz::new(1_000.0), SampleRate::HZ_48000)?;
//! let mut state = FirstOrderState::default(); // one per voice or channel
//! let first = lowpass.tick(&mut state, 1.0);
//! let second = lowpass.tick(&mut state, 1.0);
//! // A sudden step arrives gradually.
//! assert!(0.0 < first && first < second && second < 1.0);
//! # Ok::<(), tutti_dsp_section::DesignError>(())
//! ```
//!
//! # Changing a filter while it plays
//!
//! [`Filter::retarget`] glides to a new design. A fast or repeated change can make some filter
//! forms grow without limit. See [moving coefficients](Filter#moving-coefficients).
//!
//! # Tails
//!
//! The *tail* is how long a filter keeps sounding after its input stops. See [`Filter::tail`].
//!
//! # Tiny numbers
//!
//! Run audio code with *flush-to-zero* on, which turns numbers very close to zero into zero.
//! Without it, a filter fading out can become much more expensive on many processors.
//!
//! In a real-time callback, wrap the work in `flush_denormals::with_no_denormals`. With it on, a
//! filter fed silence ends at exactly zero.
//!
//! # `f32` or `f64`
//!
//! A filter at a low cutoff needs more precision. [`SecondOrder`] therefore always computes in
//! `f64`, whatever the audio is.
//!
//! [`FirstOrder`] and [`Svf`] compute in the type you give them. See
//! [accuracy in `f32`](FirstOrder#accuracy-in-f32).
//!
//! # Background
//!
//! The crate follows Julius O. Smith, *Introduction to Digital Filters*, and Vadim Zavalishin, *The
//! Art of VA Filter Design* (chapters 3 and 4).
//!
//! # Crate features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` for the designs, [`IntegratorGain`],
//!   [`Pole`], [`Series`] and [`Parallel`]. It does not turn on `std`.
//!
//! The other crates whose types appear here are re-exported, such as [`tutti_units`], so your
//! `Cargo.toml` does not have to list them.
//!
//! The crate is `no_std` and needs `alloc`.
// Without flush-to-zero an `f32` first-order direct-form section ends in a subnormal limit cycle:
// a low-pass at 100 Hz still gives 3.9e-44 after 20 million frames of silence, and a 5 Hz DC
// blocker -1.07e-42 after 30 million. Under flush-to-zero a `FirstOrder` and an `OrthogonalAllPass`
// fall to the smallest normal float and are flushed; an `Svf`, a `SecondOrder` and a `OnePole`
// headed for 0 are set to 0 once under `negligible()`, because a recursion that adds a step to its
// state stops where the step is under the smallest normal float, with the state still normal.

// A direct form's error at a low cutoff grows as rate / frequency for one pole and as its square
// for two, so a second-order one computes in `f64`; the state-variable form keeps its accuracy.
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;

#[cfg(test)]
mod accuracy_tests;
mod carried;
mod cascade;
mod decay;
mod design;
mod filter;
mod first_order;
mod groups;
mod modulated_svf;
mod negligible;
mod one_pole;
mod orthogonal_all_pass;
mod pink;
mod pole;
#[cfg(test)]
mod rest_tests;
mod ring;
mod second_order;
mod section;
#[cfg(all(test, feature = "serde"))]
mod serde_tests;
mod series;
mod series_filter;
mod states;
mod svf;
#[cfg(test)]
mod testing;
mod tpt_first_order;

pub use carried::Carried;
pub use cascade::{Cascade, cascade_tail};
pub use decay::{Decay, bound_tail};
pub use design::{
    DesignError, MAX_CUTOFF_OF_RATE, MAX_GAIN, MAX_Q, MIN_CUTOFF, MIN_Q, clamp_cutoff, clamp_gain,
    cutoff_range, prewarp, prewarp_clamped, q_from_bandwidth, q_from_cutoff_gain,
};
pub use filter::Filter;
pub use first_order::{FirstOrder, FirstOrderState};
pub use modulated_svf::{ModulatedSvf, ModulatedSvfSignals};
pub use negligible::negligible;
pub use one_pole::{OnePole, OnePoleState};
pub use orthogonal_all_pass::{OrthogonalAllPass, OrthogonalAllPassState};
pub use pink::{PINKING_SECTIONS, pinking};
pub use pole::Pole;
pub use ring::{ring, ring_summed};
pub use second_order::{SecondOrder, SecondOrderState};
pub use section::Section;
pub use series::{Parallel, Series};
pub use series_filter::SeriesFilter;
pub use states::SectionStates;
pub use svf::{IntegratorGain, Svf, SvfCoefficients, SvfControls, SvfParts, SvfShape, SvfState};
pub use tpt_first_order::{TptFirstOrder, TptFirstOrderState};

/// The complex numbers this crate's frequency responses are given in, re-exported.
pub use num_complex;

/// [`StatefulProcessor`](tutti_dsp_processor::StatefulProcessor), how a runner skips the silence of
/// a processor, re-exported.
pub use tutti_dsp_processor;

/// The channel counts and sample views this crate takes, re-exported.
pub use tutti_buffers;

/// [`Modulation`](tutti_dsp_interpolation::Modulation), how a signal moves a setting of this crate,
/// re-exported.
pub use tutti_dsp_interpolation;

/// The units this crate's methods take and return, re-exported.
pub use tutti_units;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
