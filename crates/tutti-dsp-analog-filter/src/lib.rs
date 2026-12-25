//! Zero-delay-feedback models of analog filter circuits, after Vadim Zavalishin, *The Art of VA
//! Filter Design*: each filter is a loop of trapezoidal integrators with the cutoff prewarped (section
//! 3.8) and no unit delay in the feedback (section 3.9), so its small-signal response is the bilinear
//! image of the analog transfer function and its cutoff and resonance can change every sample without
//! clicks. The crate holds four models:
//!
//! | Model | Book | Types |
//! | --- | --- | --- |
//! | Moog ladder | chapter 5, "Ladder filter"; the nonlinear loop of sections 6.4 and 6.5 | [`Ladder`], [`LadderCoefficients`], [`LadderControls`] |
//! | Diode ladder | section 5.10, "Diode ladder"; its `tanh` model of sections 6.9 and 6.10 | [`DiodeLadderCoefficients`], [`DiodeLadderControls`] |
//! | Sallen-Key filter | section 5.8, "Sallen-Key filters"; the saturator of section 6.3 | [`SallenKeyCoefficients`], [`SallenKeyControls`] |
//! | State-variable filter | chapter 4; the antisaturator of section 6.11 | [`SaturatedSvfCoefficients`], [`SaturatedSvfControls`] |
//!
//! # The Moog ladder
//!
//! A four-pole resonant low-pass or high-pass.
//!
//! - [`Ladder`] applies a ladder to the channels of a block, carrying its coefficients from one
//!   design to the next on a ramp it owns. [`LadderControls`] says what to design: the tap
//!   ([`LadderType`], the 12 and 24 dB low-pass and high-pass), the cutoff, the resonance, the drive
//!   and where the saturators sit ([`LadderSaturation`]).
//! - [`LadderCoefficients`] and [`LadderState`] are what a [`tick`](LadderCoefficients::tick) runs
//!   on, public so that a polyphonic synthesizer can keep one ladder per voice: the coefficients
//!   are `Copy`, cheap to build with [`LadderCoefficients::new`], and the state is four floats.
//!
//! Four trapezoidal one-pole stages are closed in a loop of gain `k = 4 resonance`, so the filter is
//! the bilinear image of the analog ladder `1 / ((1 + s)^4 + k)`: its poles leave the unit circle
//! exactly at a resonance of 1, where the analog ladder oscillates by itself at the cutoff. Three
//! models of the loop share that small-signal response and differ for a loud signal:
//! [`Linear`](LadderSaturation::Linear) has no saturator, [`Input`](LadderSaturation::Input) one `tanh`
//! on the loop's input, and [`PerStage`](LadderSaturation::PerStage) a `tanh` at every stage, the
//! implicit loop solved by `tutti-dsp-nonlinear`'s capped Newton iteration.
//!
//! # The diode ladder
//!
//! [`DiodeLadderCoefficients`] has four one-pole elements with interleaved feedforward and feedback
//! connections in the same loop, a transfer function `1 / (8 (1 + s)^4 - 8 (1 + s)^2 + 1 + k)` that
//! self-oscillates at `k = 17`, and a `tanh` model whose four-dimensional zero-delay equation is solved
//! by Newton steps. It is a [`Section`](tutti_dsp_section::Section), run over a block by a
//! [`Filter`](tutti_dsp_section::Filter).
//!
//! # The Sallen-Key filter
//!
//! [`SallenKeyCoefficients`] is the lowpass SKF of section 5.8 of Zavalishin's book: a two-pole ladder whose resonance is a
//! positive feedback of gain `k` that self-oscillates at `k = 2`, with the asymptotically linear
//! saturator `a x + (1 - a) asinh x` of its section 6.3 in the feedback path, which keeps it
//! from exploding past `k = 2`. The input enters as a low-pass, band-pass or high-pass
//! ([`SallenKeyMode`]). This is the Sallen-Key filter of Zavalishin, *The Art of VA Filter Design*;
//! it makes no claim about the Korg 35 or the MS-20.
//!
//! # The state-variable filter
//!
//! [`SaturatedSvfCoefficients`] is a state-variable filter (chapter 4) with the antisaturator of its section 6.11
//! in its damping path and a morph from low-pass through notch to high-pass, or a
//! band-pass ([`SaturatedSvfOutput`]). The morph is this crate's. `tutti_dsp_section::Svf` is the linear state-variable filter
//! (a design with no saturator); [`SaturatedSvfCoefficients`] is the one with the `sinh` antisaturator in its damping.
//!
//! # What they share
//!
//! The diode ladder, the Sallen-Key filter and the state-variable filter are [`Section`](tutti_dsp_section::Section)s:
//! a [`Filter`](tutti_dsp_section::Filter) applies one to a block, carrying its coefficients from one
//! design to the next on a ramp it owns, resets a channel a NaN or an infinity reached after the
//! block, and reports the [`Tail`](tutti_units::Tail): how long the filter keeps producing output after
//! its input has gone silent, as the sum of the response past it: output stays under the floor of the input's peak for every input. The figure holds for the filter with no saturator and, for a model with one, for a signal small against its knees. A voice calls `tick` itself. A nonlinear model is solved by a fixed
//! number of Newton steps, so the cost of a frame does not depend on the signal. A [`Ladder`]
//! renders the same bits however the stream is cut into blocks, resets a channel whose state a NaN or an
//! infinity has reached, and allocates nothing after it is built. A ring ends at exactly 0: every
//! filter here sets its state to 0 once it is under
//! [`negligible()`](tutti_dsp_section::negligible), as the sections of `tutti-dsp-section` do, and
//! relies on the caller's flush-to-zero (the `flush_denormals` crate's `with_no_denormals`) to keep
//! the way there fast. The crate is `no_std`, and uses
//! `alloc` for the per-channel states.
//!
//! Each coefficient set has a fallible `new`, which refuses a cutoff outside `(0, Nyquist)`, and an
//! infallible `new_clamped`, which moves the cutoff into [`cutoff_range`](tutti_dsp_section::cutoff_range)
//! and is `new`'s set, bit for bit, inside that range. Both move the drive into [`MIN_DRIVE`] up to
//! [`MAX_DRIVE`] ([`clamp_drive`]).
//!
//! # Features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` of the controls of the ladders, the Sallen-Key filter and the saturated state-variable filter, and the vocabularies they name. It enables no `std`.
//!
//! # Examples
//!
//! At resonance 0 the 24 dB low-pass is `1 / (1 + j)^4 = -1/4` at the cutoff, 12 dB down:
//!
//! ```
//! use tutti_dsp_analog_filter::{LadderCoefficients, LadderControls, LadderSaturation, LadderType};
//! use tutti_units::{Drive, Hz, Resonance, SampleRate};
//!
//! let rate = SampleRate::HZ_48000;
//! let controls = LadderControls {
//!     ladder_type: LadderType::LP24,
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

#[cfg(test)]
mod burst_tests;
#[cfg(test)]
mod carried_tests;
#[cfg(test)]
mod clamped_tests;
mod coefficients;
mod controls;
mod decay;
mod diode;
mod ladder;
mod range;
#[cfg(test)]
mod recovery_tests;
mod rest;
#[cfg(test)]
mod rest_tests;
mod sallen_key;
mod saturated_svf;
#[cfg(all(test, feature = "serde"))]
mod serde_tests;
#[cfg(test)]
mod testing;

pub use coefficients::{LadderCoefficients, LadderState};
pub use controls::{LadderControls, LadderSaturation, LadderType};
pub use diode::{DiodeLadderCoefficients, DiodeLadderControls, DiodeLadderState, DiodeSaturation};
pub use ladder::Ladder;
pub use range::{MAX_DRIVE, MIN_DRIVE, clamp_drive};
pub use sallen_key::{
    SallenKeyCoefficients, SallenKeyControls, SallenKeyMode, SallenKeySaturation, SallenKeyState,
};
pub use saturated_svf::{
    SaturatedSvfCoefficients, SaturatedSvfControls, SaturatedSvfDamping, SaturatedSvfOutput,
    SaturatedSvfState,
};

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
