//! The one-pole smoother, as in Julius O. Smith, *Introduction to Digital Filters* ("Pole-Zero
//! Analysis": the time constant and the bandwidth of one pole).
//!
//! [`OnePole`] is the coefficient of one-pole low-pass filtering (exponential smoothing), and
//! [`OnePoleState`] is the value it moves, carrying the rounding error of each step into the
//! next. [`ring()`] is how many frames a decay takes to fall to a level.
//!
//! The crate is `no_std` and uses `alloc` for the per-channel states of a [`Runner`].
//!
//! # Examples
//!
//! ```
//! use tutti_dsp_section::{OnePole, OnePoleState};
//! use tutti_units::{SampleRate, Seconds};
//!
//! let pole = OnePole::<f32>::from_time_constant(Seconds::new(0.01), SampleRate::HZ_48000);
//! let mut value = OnePoleState::ZERO;
//! let first = pole.step(&mut value, 1.0);
//! assert!(first > 0.0 && first < 1.0);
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
