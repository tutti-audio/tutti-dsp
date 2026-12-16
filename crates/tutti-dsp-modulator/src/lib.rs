//! Modulators, as in Udo Zölzer (ed.), *DAFX* (chapter "Modulators and demodulators") and Vadim
//! Zavalishin, *The Art of VA Filter Design* (section 10.12, "Frequency shifter"): a signal changed
//! by a second one.
//!
//! - [`Tremolo`] multiplies the input by a gain that an LFO moves between unity and `1 - |depth|`; a
//!   negative depth swings it the other way.
//! - [`AutoPan`] places a stereo pair between left and right by an LFO, under the equal-power law of
//!   `tutti-dsp-spatial`, so a source in both channels keeps its power across the sweep.
//! - [`RingModulator`] multiplies the input by a sine carrier. A sine in gives its sum and difference
//!   frequencies, with neither the carrier nor the input.
//! - [`FrequencyShifter`] moves every frequency of the input by a shift in hertz, up or down, by
//!   single-sideband modulation of the quadrature pair of
//!   [`PhaseSplitter`](tutti_dsp_recursive_design::PhaseSplitter). Within
//!   [`quadrature_band`](tutti_dsp_recursive_design::quadrature_band) the sideband it should not make
//!   is at most `sin(QUADRATURE_ERROR / 2)` of the wanted one (-44 dB), where
//!   [`QUADRATURE_ERROR`](tutti_dsp_recursive_design::QUADRATURE_ERROR) is the splitter's phase error.
//!
//! A tremolo's and an auto-pan's LFO is the closed form of its wave at each frame, and a carrier's phase
//! is an exact integer count, so with the same controls any cut of the stream into blocks renders the
//! same bits. A depth that [`retarget`](Tremolo::retarget) moves is ramped over the `steps` the effect
//! was built with; a carrier's or a shift's frequency is not ramped, because a change of frequency
//! bends the phase's slope and never jumps it.
//!
//! The crate is `no_std` and uses `alloc` for the per-channel states.
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod auto_pan;
mod frequency_shifter;
mod ring_modulator;
#[cfg(test)]
mod testing;
mod tremolo;

pub use auto_pan::{AutoPan, AutoPanControls};
pub use frequency_shifter::{FrequencyShifter, FrequencyShifterControls};
pub use ring_modulator::{RingModulator, RingModulatorControls};
pub use tremolo::{Tremolo, TremoloControls};

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
