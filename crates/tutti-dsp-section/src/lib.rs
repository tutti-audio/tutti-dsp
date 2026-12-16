//! Filter sections, as in Julius O. Smith, *Introduction to Digital Filters* ("Implementation
//! Structures", "Elementary Audio Digital Filters") and Vadim Zavalishin, *The Art of VA Filter
//! Design* (chapters 3 and 4).
//!
//! A section is plain coefficient data, one small state per channel and a `tick` that runs one
//! frame. A response is a constructor on the section it is a special case of:
//!
//! - [`FirstOrder`]: the lowpass, highpass, allpass, DC blocker and shelves.
//! - [`SecondOrder`]: the Cookbook's lowpass, highpass, bandpass, notch, allpass, peaking and
//!   shelving filters, and the two-pole resonator.
//! - [`Svf`] and [`SvfCoefficients`]: the trapezoidal state-variable filter, with the same
//!   responses, for a low cutoff and a fast sweep.
//! - [`OnePole`] and [`OnePoleState`]: the smoother. It is its own type, not a [`FirstOrder`]: its
//!   coefficient is `0 <= c <= 1`, so it is monotone and never overshoots, its state carries the
//!   rounding of each step, its step ignores a NaN target, and it stores `1 - c` at the precision
//!   of `c`. A `FirstOrder` built from the same pole loses all of that (in `f32` at 60 s and 48
//!   kHz its DC gain is 0.973). [`ring()`] is how many frames a decay takes to fall to a level.
//!
//! A filter whose coefficients are modulated (a retarget every few frames) or whose `Q` is high
//! uses [`SvfCoefficients`]: every blend of two stable sets ([`Lerp`](tutti_dsp_interpolation::Lerp))
//! is stable as a frozen filter, but a direct-form [`FirstOrder`] or [`SecondOrder`] whose
//! coefficients move every few frames can still diverge.
//!
//! [`Section`] is the one trait that generic code needs. [`Runner`] applies a section to the
//! channels of a [`Block`](tutti_buffers::Block), carries the coefficients from one design to the
//! next on a [`Ramp`](tutti_dsp_interpolation::Ramp) it owns, and resets a channel whose state a
//! NaN or an infinity has reached. [`Series`] and [`Parallel`] are sections made of sections. A
//! design that cannot exist (a cutoff at or above Nyquist, a gain that is not finite) is a
//! [`DesignError`].
//!
//! The crate is `no_std` and uses `alloc` for the per-channel states of a [`Runner`].
//!
//! # Examples
//!
//! A peaking equalizer over a stereo block, moving to a new gain without a click:
//!
//! ```
//! use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
//! use tutti_dsp_section::{Runner, SecondOrder};
//! use tutti_units::{Db, Hz, Q, SampleRate, Samples};
//!
//! let rate = SampleRate::HZ_48000;
//! let design = |gain: f64| {
//!     SecondOrder::<f32>::peaking(Hz::new(1_000.0), Q::BUTTERWORTH, Db::new(gain), rate).unwrap()
//! };
//! let mut eq = Runner::new(ChannelCount::STEREO, design(0.0), Samples::new(16));
//! eq.retarget(design(6.0));
//!
//! let input = [0.5f32; 2 * 64];
//! let mut output = [0.0f32; 2 * 64];
//! let mut block = Block::new(
//!     Planes::new(&input, ChannelCount::STEREO).unwrap(),
//!     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
//! )
//! .unwrap();
//! eq.process(&mut block).unwrap();
//! ```
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod design;
mod first_order;
mod one_pole;
mod ring;
mod runner;
mod second_order;
mod section;
mod series;
mod states;
mod svf;
mod tail;
#[cfg(test)]
mod testing;

pub use design::{DesignError, MAX_GAIN};
pub use first_order::{FirstOrder, FirstOrderState};
pub use one_pole::{OnePole, OnePoleState};
pub use ring::ring;
pub use runner::Runner;
pub use second_order::{SecondOrder, SecondOrderState};
pub use section::Section;
pub use series::{Parallel, Series};
pub use states::SectionStates;
pub use svf::{Svf, SvfCoefficients, SvfState};

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
