//! Nonlinear two-pole analog filter models, after Vadim Zavalishin, *The Art of VA Filter Design*:
//! the Sallen-Key filter and the state-variable filter, each a zero-delay feedback loop of trapezoidal
//! integrators with its nonlinearity solved within the frame.
//!
//! - [`SallenKeyCoefficients`] is the Sallen-Key filter (section 5.8, "Sallen-Key filters"): a two-pole
//!   ladder whose resonance is a positive feedback of gain `k` that self-oscillates at `k = 2`, with the
//!   asymptotically linear saturator `a x + (1 - a) asinh x` of section 6.3 (Fig. 6.10) in the
//!   feedback path, which keeps it from exploding past `k = 2`. The input enters as a low-pass,
//!   band-pass or high-pass ([`SallenKeyMode`]).
//! - [`SemCoefficients`] is a state-variable filter (chapter 4) with the antisaturator of section 6.11
//!   (Fig. 6.52) in its damping path and a morph from low-pass through notch to high-pass, or a
//!   band-pass ([`SemOutput`]), the multimode of the Oberheim SEM (the filter's name and its morph are
//!   the synthesizer's; the book names neither: they are from memory).
//!
//! Both are [`Section`](tutti_dsp_section::Section)s: a [`Filter`](tutti_dsp_section::Filter) applies one to a block,
//! carrying its coefficients from one design to the next on a ramp it owns, resets a channel a NaN or an
//! infinity reached after the block, and reports the tail. A voice calls `tick` itself. Each section's small-signal
//! response is the bilinear image of its analog transfer function with the cutoff prewarped (section 3.8),
//! and its nonlinear model is solved by a fixed number of Newton steps, so the cost of a frame does not
//! depend on the signal. Nothing allocates after a `Filter` is built. The crate is `no_std`.
//!
//! The Korg 35 filter of the MS-20 is a Sallen-Key filter (from memory: the book names neither
//! synthesizer); [`SallenKeyCoefficients`] is the lowpass SKF of Fig. 5.29.
//!
//! # Examples
//!
//! A Sallen-Key low-pass at resonance 0 is `1 / (1 + s)^2`, 6 dB down at the cutoff:
//!
//! ```
//! use tutti_dsp_section::Section;
//! use tutti_dsp_two_pole::{
//!     SallenKeyControls, SallenKeyCoefficients, SallenKeyMode, SallenKeySaturation,
//! };
//! use tutti_units::{Drive, Hz, Resonance, SampleRate};
//!
//! let controls = SallenKeyControls {
//!     mode: SallenKeyMode::LowPass,
//!     cutoff: Hz::new(1_000.0),
//!     resonance: Resonance::MIN,
//!     drive: Drive::UNITY,
//!     saturation: SallenKeySaturation::Linear,
//! };
//! let filter = SallenKeyCoefficients::<f64>::new(&controls, SampleRate::HZ_48000).unwrap();
//! let mut state = Default::default();
//! // A constant input settles at the DC gain, 1.
//! let last = (0..4_000).map(|_| filter.tick(&mut state, 1.0)).last().unwrap();
//! assert!((last - 1.0).abs() < 1e-9);
//! ```
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

mod sallen_key;
mod sem;
#[cfg(test)]
mod testing;

pub use sallen_key::{
    SallenKeyCoefficients, SallenKeyControls, SallenKeyMode, SallenKeySaturation, SallenKeyState,
};
pub use sem::{SemCoefficients, SemControls, SemOutput, SemSaturation, SemState};

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
