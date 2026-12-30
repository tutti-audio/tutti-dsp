//! Filters that sound like an analog synthesizer: the Moog ladder, the diode ladder and more.
//!
//! A *low-pass* filter removes the high frequencies, so a sound gets darker. Its *cutoff* is where
//! that starts. *Resonance* feeds the output back in, which makes a peak at the cutoff.
//!
//! Sweep the cutoff of such a filter and you have the classic synthesizer sound. These models can
//! also saturate: loud signals are rounded off, as in the circuits.
//!
//! # Quick start
//!
//! A Moog ladder that darkens a bright tone:
//!
//! ```
//! use tutti_dsp_analog_filter::tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
//! use tutti_dsp_analog_filter::tutti_units::{Drive, Hz, Resonance, SampleRate, Samples};
//! use tutti_dsp_analog_filter::{Ladder, LadderControls, LadderSaturation, LadderType};
//!
//! let controls = LadderControls {
//!     ladder_type: LadderType::LP24, // low-pass, 24 dB per octave
//!     cutoff: Hz::new(1_000.0),
//!     resonance: Resonance::MIN, // no peak
//!     drive: Drive::UNITY,       // input level unchanged
//!     saturation: LadderSaturation::PerStage,
//! };
//! let mut ladder =
//!     Ladder::<f32>::new(ChannelCount::MONO, SampleRate::HZ_48000, &controls, Samples::new(64))?;
//!
//! // A bright 12 kHz tone: four samples a cycle.
//! let input: Vec<f32> = [0.0, 0.5, 0.0, -0.5].repeat(120);
//! let mut output = vec![0.0f32; input.len()];
//! let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output))?;
//! ladder.process(&mut block)?;
//! // Far above the cutoff, almost nothing is left.
//! assert!(output[240..].iter().all(|y| y.abs() < 0.001));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! Inside an audio graph, the crate `tutti-nodes-filter` has ready-made nodes for these.
//!
//! # Which filter should you take?
//!
//! For the sound of a synthesizer:
//!
//! - [`Ladder`]: the Moog ladder, the one to try first. It is a low-pass or a high-pass, 12 or 24
//!   dB per octave.
//! - [`DiodeLadderCoefficients`]: the diode ladder, a 24 dB low-pass of a different character.
//! - [`SallenKeyCoefficients`]: a two-pole low-pass, band-pass or high-pass.
//! - [`SaturatedSvfCoefficients`]: morphs from low-pass through notch to high-pass, or gives a
//!   band-pass.
//!
//! "24 dB per octave" means that each doubling of the frequency above the cutoff makes the sound 24
//! decibels quieter.
//!
//! For a plain tone control, such as bass and treble, take `SecondOrder` from the crate
//! `tutti-dsp-section`. For a clean swept filter with no saturation, take its `ModulatedSvf`.
//!
//! # Moving the cutoff
//!
//! [`Ladder::retarget`] glides to new controls while the sound plays, without clicks.
//!
//! The last three filters are [`Section`](tutti_dsp_section::Section)s. A
//! [`Filter`](tutti_dsp_section::Filter) runs one over blocks and glides it the same way.
//!
//! One ladder per voice, with no `Filter` around it, is [`LadderCoefficients::tick`].
//!
//! # Out-of-range values
//!
//! `new` returns an error for a cutoff that is not above 0 Hz and below half the sample rate.
//! `new_clamped` moves it into [`cutoff_range`](tutti_dsp_section::cutoff_range) and never fails.
//! Inside that range both give the same filter. Both keep the drive within [`MIN_DRIVE`] to
//! [`MAX_DRIVE`].
//!
//! # Tails
//!
//! The *tail* is how long a filter keeps sounding after its input stops. See each filter's `tail`.
//! With saturation it is measured or unknown, not proven.
//!
//! # Real-time use
//!
//! Nothing allocates after a filter is built. A saturating filter does a fixed number of solving
//! steps per sample (the diode ladder has a [fallback](DiodeSaturation::Tanh) for hard cases).
//!
//! Run it with *flush-to-zero* on (`flush_denormals::with_no_denormals`), which turns numbers very
//! close to zero into zero. A fading filter then ends at exactly zero.
//!
//! # Background
//!
//! Each model is a loop of integrators solved within the sample, after Vadim Zavalishin, *The Art
//! of VA Filter Design*. So the cutoff lands exactly and can change at every sample.
//!
//! | Model | Book |
//! | --- | --- |
//! | Moog ladder | chapter 5, "Ladder filter"; saturation in sections 6.4 and 6.5 |
//! | Diode ladder | section 5.10; saturation in sections 6.9 and 6.10 |
//! | Sallen-Key | section 5.8; saturation in section 6.3 |
//! | State-variable | chapter 4; saturation in section 6.11 |
//!
//! # Crate features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` for the controls of the four filters
//!   and the enums they name. It does not turn on `std`.
//!
//! The other crates whose types appear here are re-exported, such as [`tutti_units`], so your
//! `Cargo.toml` does not have to list them.
//!
//! The crate is `no_std` and needs `alloc`.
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

/// The complex numbers this crate's frequency responses are given in, re-exported.
pub use num_complex;

/// [`StatefulProcessor`](tutti_dsp_processor::StatefulProcessor), how a runner skips the silence of
/// a processor, re-exported.
pub use tutti_dsp_processor;

/// The channel counts and sample views this crate takes, re-exported.
pub use tutti_buffers;

/// The interpolation trait this crate's coefficients implement, re-exported.
pub use tutti_dsp_interpolation;

/// The filter section trait and the types this crate's filters share with other filters,
/// re-exported.
pub use tutti_dsp_section;

/// The units this crate's methods take and return, re-exported.
pub use tutti_units;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
