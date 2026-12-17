//! A model of the Moog transistor-ladder filter: a four-pole resonant low-pass or high-pass whose
//! cutoff and resonance can change every sample without clicks. After Vadim Zavalishin, *The Art of
//! VA Filter Design*, chapter 5 ("Ladder filter"), with the zero-delay feedback of section 3.9
//! and the nonlinear loop of sections 6.4 and 6.5.
//!
//! - [`Ladder`] applies a ladder to the channels of a block, carrying its coefficients from one
//!   design to the next on a ramp it owns. [`LadderControls`] says what to design: the tap
//!   ([`LadderType`], the 12 and 24 dB low-pass and high-pass), the cutoff, the resonance, the drive
//!   and where the saturators sit ([`LadderSaturation`]).
//! - [`LadderCoefficients`] and [`LadderState`] are what a [`tick`](LadderCoefficients::tick) runs
//!   on, public so that a polyphonic synthesizer can keep one ladder per voice: the coefficients
//!   are `Copy`, cheap to build with [`LadderCoefficients::new`], and the state is four floats.
//!
//! Four trapezoidal one-pole stages are closed in a loop of gain `k = 4 resonance` with no unit
//! delay, so the filter is the bilinear image, prewarped at the cutoff, of the analog ladder `1 /
//! ((1 + s)^4 + k)`: its poles leave the unit circle exactly at a resonance of 1, where the analog
//! ladder oscillates by itself at the cutoff. Three models of the loop share that small-signal
//! response and differ for a loud signal: [`Linear`](LadderSaturation::Linear) has no saturator,
//! [`Input`](LadderSaturation::Input) one `tanh` on the loop's input, and
//! [`PerStage`](LadderSaturation::PerStage) a `tanh` at every stage, the implicit loop solved by
//! `tutti-dsp-nonlinear`'s capped Newton iteration.
//!
//! [`DiodeLadderCoefficients`] is the diode ladder (section 5.10, "Diode ladder"): four one-pole
//! elements with interleaved feedforward and feedback connections in the same loop, a transfer function
//! `1 / (8 (1 + s)^4 - 8 (1 + s)^2 + 1 + k)` that self-oscillates at `k = 17`, and a `tanh` model
//! (sections 6.9 and 6.10) whose four-dimensional zero-delay equation is solved by Newton steps. It is a
//! [`Section`](tutti_dsp_section::Section), run over a block by a [`Filter`](tutti_dsp_section::Filter).
//!
//! A [`Ladder`] renders the same bits however the stream is cut into blocks, resets a channel whose
//! state a NaN or an infinity has reached, and allocates nothing after it is built. An `f32`
//! ladder settles in a subnormal limit cycle and relies on the caller's flush-to-zero (the
//! `flush_denormals` crate's `with_no_denormals`), as the filters of `tutti-dsp-section` do. The
//! crate is `no_std`, and uses `alloc` for the per-channel states.
//!
//! # Examples
//!
//! At resonance 0 the 24 dB low-pass is `1 / (1 + j)^4 = -1/4` at the cutoff, 12 dB down:
//!
//! ```
//! use tutti_dsp_ladder::{LadderCoefficients, LadderControls, LadderSaturation, LadderType};
//! use tutti_units::{Drive, Hz, Resonance, SampleRate};
//!
//! let rate = SampleRate::HZ_48000;
//! let controls = LadderControls {
//!     ty: LadderType::LP24,
//!     cutoff: Hz::new(1_000.0),
//!     resonance: Resonance::MIN,
//!     drive: Drive::UNITY,
//!     saturation: LadderSaturation::Linear,
//! };
//! let ladder = LadderCoefficients::<f64>::new(&controls, rate).unwrap();
//! let h = ladder.response(Hz::new(1_000.0), rate);
//! assert!((h.re + 0.25).abs() < 1e-12 && h.im.abs() < 1e-12);
//! ```
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod coefficients;
mod controls;
mod diode;
mod ladder;
#[cfg(test)]
mod testing;

pub use coefficients::{LadderCoefficients, LadderState};
pub use controls::{LadderControls, LadderSaturation, LadderType};
pub use diode::{DiodeLadderCoefficients, DiodeLadderControls, DiodeLadderState, DiodeSaturation};
pub use ladder::Ladder;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
