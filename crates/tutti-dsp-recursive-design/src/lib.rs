//! Designs recursive (IIR) filters from a specification: given a filter type (low-pass or
//! high-pass), an order and a cutoff, [`Butterworth`], [`ChebyshevI`], [`ChebyshevII`],
//! [`Elliptic`] and [`LinkwitzRiley`] return the coefficients as a [`Sos`], a cascade of
//! second-order sections. After Julius O. Smith, *Introduction to Digital Filters* ("Recursive
//! Digital Filter Design") and Vadim Zavalishin, *The Art of VA Filter Design* (chapters 8 to 10).
//! A design processes no audio: `tutti-dsp-section` runs the sections it computes. [`Crossover`]
//! is the one runner here, built from this crate's designs; [`PhaseSplitter`] is a pair of
//! chains of sections that a `Filter` runs.
//!
//! A design starts from an analog prototype in zero-pole-gain form (the poles of a
//! [`Butterworth`] filter on the unit circle, the Chebyshev and elliptic poles from `sinh`, `cosh`
//! and the Jacobi functions), maps it through the bilinear transform with prewarping at the cutoff
//! ([`prewarp()`](tutti_dsp_section::prewarp())), and pairs the poles into second-order sections: a [`Sos`].
//!
//! - [`Butterworth`], [`ChebyshevI`], [`ChebyshevII`], [`Elliptic`] and [`LinkwitzRiley`]: lowpass
//!   and highpass filters ([`FilterType`]) of an [`Order`] (a [`LinkwitzRiley`] one of a
//!   [`LinkwitzRileyOrder`], LR4 being 4).
//! - [`Bessel`]: lowpass and highpass filters of a [`BesselOrder`] with the flattest delay, the
//!   edge at the delay or at -3 dB ([`NormalizedBy`]).
//! - [`AnalogFilter`] and [`AnalogFilter::matched_z`]: an analog filter in zero-pole-gain form,
//!   and its digital image by the pole-zero mapping `z = e^{sT}`.
//! - [`PolyphaseHalfBand`]: the two all-pass branches of an elliptic IIR half-band filter, for a
//!   [`HalfBandOrder`] and a [`TransitionWidth`] or a stopband attenuation.
//! - [`IirOversampling`] and [`IirOversampler`]: the runner of a [`PolyphaseHalfBand`], a cascade of
//!   2x stages that oversamples by 2, 4 or 8.
//! - [`MatchedBell`], [`Tilt`] and [`GraphicBands`]: the equalizer designs the sections of
//!   `tutti-dsp-section` do not make (its Cookbook filters, [`SecondOrder`](tutti_dsp_section::SecondOrder)
//!   and [`Svf`](tutti_dsp_section::Svf), are not repeated here).
//! - [`Crossover`] and [`CrossoverDesign`]: a Linkwitz-Riley band tree of up to six bands.
//! - [`PhaseSplitter`]: a pair of allpass chains whose outputs are 90 degrees apart, the named
//!   sections [`InPhase`] and [`Quadrature`].
//! - [`CutDesign`]: the family and order of a lowpass or a highpass, as a value.
//!
//! A [`Sos`] holds each section in direct form and in state-variable form, and hands a filter the
//! [`Series`](tutti_dsp_section::Series) it runs ([`Sos::to_second_order`], [`Sos::to_svf`]); it is an
//! [`Lti`](tutti_dsp_lti::Lti), so its response, poles, norms and tail are asked of the design. The
//! [`Tail`](tutti_units::Tail) is how long the filter keeps producing output after its input has
//! gone silent; it may be longer than the true ring-out but never shorter. A
//! cascade is not a type of its own: it is `SeriesFilter` of `tutti-dsp-section` over a `Series`.
//!
//! The crate is `no_std`; a design allocates nothing.
//!
//! # Features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` of the filter designs (as the arguments that make them, remade on read), of a `Sos` (its coefficients, checked on read), and of the range-checked values and vocabularies. It enables no `std`.
//!
//! # Examples
//!
//! A fourth-order Butterworth lowpass over a stereo block, run as state-variable sections:
//!
//! ```
//! use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
//! use tutti_dsp_recursive_design::{Butterworth, Order, FilterType};
//! use tutti_dsp_section::SeriesFilter;
//! use tutti_units::{Hz, SampleRate, Samples};
//!
//! let rate = SampleRate::HZ_48000;
//! let design = Butterworth::new(FilterType::LowPass, Order::new(4).unwrap())
//!     .design(Hz::new(2_000.0), rate)
//!     .unwrap();
//! let sections = design.to_svf::<f32>();
//! let mut filter = SeriesFilter::new(ChannelCount::STEREO, &sections, Samples::new(16));
//!
//! let input = [0.5f32; 2 * 64];
//! let mut output = [0.0f32; 2 * 64];
//! let mut block = Block::new(
//!     Planes::new(&input, ChannelCount::STEREO).unwrap(),
//!     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
//! )
//! .unwrap();
//! filter.process(&mut block).unwrap();
//! ```
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod analog;
mod analog_filter;
mod bell;
mod bessel;
mod butterworth;
mod chebyshev;
mod crossover;
mod cut;
mod elliptic;
mod filter_type;
mod graphic;
mod half_band;
mod jacobi;
mod matched_z;
mod order;
mod oversampler;
mod phase_splitter;
#[cfg(all(test, feature = "serde"))]
mod serde_tests;
mod sos;
mod stage;
#[cfg(test)]
mod testing;
mod tilt;
mod tolerance;

pub use analog_filter::{AnalogFilter, AnalogFilterError, MAX_POLES};
pub use bell::{BellError, BellGain, MatchedBell};
pub use bessel::{Bessel, BesselOrder, NormalizedBy};
pub use butterworth::{Butterworth, LinkwitzRiley, LinkwitzRileyOrder};
pub use chebyshev::{ChebyshevI, ChebyshevII};
pub use crossover::{
    Crossover, CrossoverDesign, CrossoverError, CrossoverSignals, MAX_INTERVAL, MAX_SPLITS,
};
pub use cut::{CutAlignment, CutDesign};
pub use elliptic::{Elliptic, EllipticTolerances};
pub use filter_type::FilterType;
pub use graphic::GraphicBands;
pub use half_band::{Branch, HalfBandError, HalfBandOrder, PolyphaseHalfBand, TransitionWidth};
pub use matched_z::{InfiniteZeros, MatchAt, MatchedZError};
pub use order::Order;
pub use oversampler::{
    IirBlockLengthMismatch, IirBlockTooLong, IirOversampler, IirOversamplerError, IirOversampling,
    IirOversamplingFactor, IirOversamplingPlan, IirPassband,
};
pub use phase_splitter::{InPhase, PhaseSplitter, QUADRATURE_ERROR, Quadrature, quadrature_band};
pub use sos::{MAX_SECTIONS, Sos};
pub use tilt::Tilt;
pub use tolerance::{PassbandRipple, StopbandAttenuation};

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
