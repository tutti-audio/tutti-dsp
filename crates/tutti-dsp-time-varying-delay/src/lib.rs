//! Time-varying delay effects, as in Julius O. Smith, *Physical Audio Signal Processing* (chapter 5,
//! "Time-Varying Delay Effects": "Flanging", "Phasing", "Vibrato", "Chorus"), and Udo Zölzer (ed.),
//! *DAFX* (second edition, 2011; the chapter that holds these effects is not checked).
//!
//! - [`ModulatedDelay`] is a delay line of any width read at a delay an LFO sweeps, with
//!   recirculation. Flanging, chorus and vibrato are one structure with different numbers, so they
//!   are values of [`Sweep`] and not types: [`Sweep::FLANGER`], [`Sweep::CHORUS`] and
//!   [`Sweep::vibrato`].
//! - [`Phaser`] is a chain of first-order all-pass sections whose break frequency an LFO sweeps across
//!   a [`SweepRange`], with recirculation. Added to the direct signal it has a notch for every two
//!   stages, where a flanger has a comb of them.
//!
//! Both output the **wet** signal: the sum with the direct signal, which is what makes notches, is
//! the caller's mix.
//!
//! A delay or an all-pass that moves is a time-varying system. The delay's own moves are the effect
//! and are read in closed form from an LFO, so any cut of the stream into blocks renders the same bits;
//! a move the caller asks for ([`ModulatedDelay::retarget`]) is held to [`DELAY_SLEW`](tutti_dsp_delay_line::DELAY_SLEW) frames of
//! delay per frame, because a delay that moves is a pitch bend (the Doppler effect, `1 - d(delay)/dt`).
//!
//! **The phaser's stage is [`OrthogonalAllPass`](tutti_dsp_section::OrthogonalAllPass)**, the orthogonal form of the
//! first-order all-pass, with the transfer function of
//! [`FirstOrder::allpass`](tutti_dsp_section::FirstOrder::allpass) and a coefficient solved
//! again every frame. A direct-form first-order section is bounded under a sweep but not lossless, and
//! in a feedback loop at an audio-rate sweep it overflows; the orthogonal form keeps the energy of its
//! input and state whatever the coefficient does, so the loop's gain is at most the feedback.
//! (A modulated second-order filter is a state-variable filter,
//! [`SvfCoefficients`](tutti_dsp_section::SvfCoefficients).)
//!
//! **The limits of a control are the node's.** A [`Sweep`] and a [`PhaserControls`] are settings, not
//! limits: the crate clamps a delay to the line and a feedback to `0..0.99` ([`Feedback`](tutti_units::Feedback)),
//! and nothing else. A rate of 0 stands the LFO still and a negative one runs it backwards; a depth floor
//! or a rate floor belongs to the node that wants one, which clamps before it retargets. The one limit the
//! crate holds is the phaser's top: a [`PhaserLayout`] refuses a [`SweepRange`] above
//! [`SweepRange::ceiling`] (90 percent of Nyquist), because the tail grows without bound as the top
//! nears Nyquist (the docs of [`SweepRange`] give the figures). For
//! the tail a node declares, [`ModulatedDelay::tail_ceiling`] and [`Phaser::tail_ceiling`] give the figure
//! over the limits the node chose, and `tail` narrows it as the controls move.
//!
//! **What an effect is built to is a layout**: a [`ModulatedDelayLayout`] and a [`PhaserLayout`] hold
//! the width, the rate and the rest of the build, so a parameter added later is a method of the layout
//! and not a new argument. A [`Sweep`] is the setting of a delay effect and a [`PhaserControls`] the
//! controls of a phaser; [`SweepRange`] is the band a phaser's break frequency crosses, not a setting.
//!
//! A line or a chain is sized when it is built and nothing after that allocates or grows. A channel
//! that a NaN or an infinity reached is reset after the block that wrote it.
//!
//! A feedback loop with silent input decays toward subnormal numbers in `f32`, which are slow on many CPUs: a
//! node runs it under `flush_denormals::with_no_denormals`, and a caller outside a node does the same.
//!
//! The crate is `no_std` and uses `alloc` for the lines and the per-channel states.
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod layout;
mod modulated_delay;
mod phaser;
mod sweep;
#[cfg(test)]
mod testing;

pub use layout::{ModulatedDelayLayout, PhaserLayout};
pub use modulated_delay::ModulatedDelay;
pub use phaser::{Phaser, PhaserControls, SweepRange, SweepRangeError};
pub use sweep::Sweep;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
