//! Recursive (IIR) filter design: turn "cut everything below 80 Hz" into the numbers a filter runs
//! with.
//!
//! A *recursive* filter feeds its output back into itself, so a few numbers give a steep cut. This
//! crate designs those numbers from a frequency in hertz. The `tutti-dsp-section` crate runs them.
//!
//! # Examples
//!
//! Cut everything below 80 Hz, as for the rumble on a microphone:
//!
//! ```
//! use core::f64::consts::TAU;
//! use tutti_dsp_recursive_design::tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
//! use tutti_dsp_recursive_design::tutti_dsp_section::SeriesFilter;
//! use tutti_dsp_recursive_design::tutti_units::{Hz, SampleRate, Samples};
//! use tutti_dsp_recursive_design::{Butterworth, FilterType, Order};
//!
//! // A fourth-order high-pass: 24 dB down for each halving of the frequency.
//! let high_pass = Butterworth::new(FilterType::HighPass, Order::new(4).unwrap())
//!     .design(Hz::new(80.0), SampleRate::HZ_48000)
//!     .unwrap();
//! let sections = high_pass.to_svf::<f64>();
//! let mut filter = SeriesFilter::new(ChannelCount::MONO, &sections, Samples::new(16));
//!
//! // Half a second of a 20 Hz rumble under a 1 kHz tone.
//! let tone = |hz: f64, n: usize| (TAU * hz * n as f64 / 48_000.0).sin();
//! let input: Vec<f64> = (0..24_000).map(|n| tone(20.0, n) + tone(1_000.0, n)).collect();
//! let mut output = vec![0.0; input.len()];
//! let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
//! filter.process(&mut block).unwrap();
//!
//! // Once the filter has started up, the rumble is gone and the tone is as loud as before.
//! let peak = output[12_000..].iter().fold(0.0f64, |p, x| p.max(x.abs()));
//! assert!((peak - 1.0).abs() < 0.01);
//! ```
//!
//! # Recursive or FIR?
//!
//! A *finite impulse response* (FIR) filter, from the `tutti-dsp-fir` crate, is a weighted sum of
//! the latest inputs.
//!
//! Choose a recursive filter, from this crate, when:
//!
//! - cost matters, above all for low cutoffs (the filter above is two sections);
//! - delay matters: it adds no block delay;
//! - the cutoff moves while the sound plays.
//!
//! Choose an FIR filter when the wave must keep its shape. A recursive filter delays some
//! frequencies more than others (it has no *linear phase*), which smears sharp attacks.
//!
//! # Which filter should you use?
//!
//! Every design takes a [`FilterType`] (low-pass or high-pass), an [`Order`] (how steep) and a
//! cutoff.
//!
//! - [`Butterworth`]: the usual choice. Flat in the passed band, no ripple.
//! - [`ChebyshevI`], [`ChebyshevII`]: steeper, with a ripple in the passed or the removed band.
//! - [`Elliptic`]: the steepest for its order, with ripple in both.
//! - [`Bessel`]: keeps the shape of a transient best, and is the least steep.
//! - [`LinkwitzRiley`]: two Butterworth filters, for splitting a signal into bands.
//! - [`CutDesign`]: any of these families as one value, to store a user's choice.
//!
//! For other jobs:
//!
//! - To split into up to six bands that add back together, use [`Crossover`].
//! - To boost or cut around a frequency, use [`MatchedBell`]; to tilt, [`Tilt`]; for a graphic
//!   equalizer, [`GraphicBands`].
//! - To run part of your processing at 2, 4 or 8 times the rate, use [`IirOversampling`].
//! - For two copies of a signal 90 degrees apart, as frequency shifting needs, use
//!   [`PhaseSplitter`].
//! - To turn an analog filter into a digital one, use [`AnalogFilter::matched_z`].
//!
//! In an audio graph, `tutti-nodes-filter` wraps these as ready nodes.
//!
//! # What a design returns
//!
//! A design gives a [`Sos`]: a chain of *second-order sections*, each a small filter of two poles.
//! Ask it for its sections ([`Sos::to_svf`], [`Sos::to_second_order`]) and run them with
//! `SeriesFilter` from `tutti-dsp-section`.
//!
//! A `Sos` is also an [`Lti`](tutti_dsp_lti::Lti), so you can ask it for its gain at any frequency,
//! its stability and its tail (how long it sounds after the input stops). The
//! [`Tail`](tutti_units::Tail) it gives may be longer than the real one, never shorter.
//!
//! The equalizer designs here are those that `tutti-dsp-section` does not have; it has the Audio EQ
//! Cookbook filters.
//!
//! # Background
//!
//! Julius O. Smith, *Introduction to Digital Filters*, "Recursive Digital Filter Design", and Vadim
//! Zavalishin, *The Art of VA Filter Design*, chapters 8 to 10.
//!
//! A design starts from an analog prototype, maps it with the bilinear transform *prewarped* so the
//! cutoff lands exactly ([`prewarp()`](tutti_dsp_section::prewarp())), and pairs the poles into
//! sections.
//!
//! # Crate features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` for the designs, saved as the
//!   arguments that make them; for a [`Sos`], saved as its coefficients; and for the range-checked
//!   values. It does not turn on `std`.
//!
//! The other crates whose types appear here are re-exported, such as [`tutti_units`], so your
//! `Cargo.toml` does not have to list them.
//!
//! The crate is `no_std` with `alloc`, and has no `unsafe` code.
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

/// The frequency response and latency trait this crate's filters implement, re-exported.
pub use tutti_dsp_lti;

/// The filter sections this crate's designs produce, re-exported.
pub use tutti_dsp_section;

/// The units this crate's methods take and return, re-exported.
pub use tutti_units;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
