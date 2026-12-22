//! Flanger, chorus, vibrato and phaser effects: a delay line read at a delay that an oscillator
//! sweeps, and a chain of swept all-pass filters.
//!
//! After Julius O. Smith, *Physical Audio Signal Processing* (cited as *PASP*, at
//! <https://ccrma.stanford.edu/~jos/pasp/>), on the Doppler effect of a moving delay. A *frame* is
//! one sample of every channel, and [`Tail`](tutti_units::Tail) is how long a processor keeps
//! producing output after its input has gone silent; a `tail` here may be longer than the true
//! ring-out but never shorter, and is [`Tail::Unknown`](tutti_units::Tail::Unknown) where no length is
//! proven (the phaser's, and a moving read that may keep its whole peak). `tail(floor)` is to `floor` below the level the effect rang at (-60 dB
//! or -120 dB, as the caller asks), and `tail_at(&controls, floor)` is what it would return after
//! `retarget` with those controls. `retarget` sets the target of a control, which is reached by a ramp, and
//! `jump_to_target` skips the ramp.
//!
//! The *wet* signal is an effect's own output; mixing it with the unprocessed *dry* signal is up to
//! the caller.
//!
//! - [`ModulatedDelay`] is a delay line of any width read at a delay an LFO sweeps, with
//!   recirculation. Flanging, chorus and vibrato are one structure with different numbers, so they
//!   are values of [`Sweep`] and not types: [`Sweep::FLANGER`], [`Sweep::CHORUS`] and
//!   [`Sweep::vibrato`].
//!   [`ModulatedDelaySignals`] move its centre, depth, rate and feedback at every frame.
//! - [`Vibrato`] is a [`ModulatedDelay`] told a pitch swing in cents, which [`VibratoSignals`] move
//!   with its centre and rate at every frame.
//! - [`Phaser`] is a chain of first-order all-pass sections whose break frequency an LFO sweeps across
//!   a [`SweepRange`], with recirculation. Added to the direct signal it has a notch for every two
//!   stages, where a flanger has a comb of them.
//!
//! A delay or an all-pass that moves is a time-varying system. The delay's own moves are the effect
//! and are read in closed form from an LFO, so any cut of the stream into blocks renders the same bits;
//! a move the caller asks for ([`ModulatedDelay::retarget`]) is limited to
//! [`DELAY_SLEW`](tutti_dsp_delay_line::DELAY_SLEW) frames of delay per frame, because a delay that moves is a pitch bend (the Doppler effect, `1 - d(delay)/dt`).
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
//! **Limits.** Settings are not limited here beyond what the effect needs to stay safe: a delay is
//! clamped to the length of the line, feedback to `0..=0.99` ([`Feedback`](tutti_units::Feedback)),
//! and a phaser's top frequency must be at most 90% of Nyquist ([`SweepRange::ceiling`]; the
//! docs of [`SweepRange`] give the reason and the figures). A rate of 0 stands the LFO still and a
//! negative one runs it backwards. Anything else, such as a minimum rate or a minimum depth, is yours
//! to impose. [`ModulatedDelay::tail_ceiling`] and [`Phaser::tail_ceiling`] give an upper bound on
//! the tail for a host that must report the longest ring-out before any control is known. Every
//! feedback runner has `is_at_rest`: true when every state the next frame reads is exactly 0, so
//! that silent input gives exactly 0 for ever; a host that skips silence skips it from there, and
//! moves the sweep by `advance`.
//!
//! **What an effect is built to is a layout**: a [`ModulatedDelayLayout`] and a [`PhaserLayout`] hold
//! the width, the rate and the rest of the build, so a parameter added later is a method of the layout
//! and not a new argument. A [`Sweep`] is the setting of a delay effect and a [`PhaserControls`] the
//! controls of a phaser; [`SweepRange`] is the band a phaser's break frequency crosses, not a setting.
//!
//! Only the constructors allocate; every other method is allocation-free and safe to call from a
//! real-time audio callback. A channel that a NaN or an infinity reached is reset after the block that
//! wrote it.
//!
//! A feedback loop with silent input decays toward subnormal numbers in `f32`, which are slow on many
//! CPUs: run the render under `flush_denormals::with_no_denormals`.
//!
//! The crate is `no_std` and uses `alloc` for the lines and the per-channel states.
//!
//! # Features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` of the sweep and phaser controls, the sweep range and the two layouts. It enables no `std`.
//!
//! # Examples
//!
//! A stereo flanger over a block; its wet signal starts silent:
//!
//! ```
//! use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
//! use tutti_dsp_delay_line::DelayTime;
//! use tutti_dsp_interpolation::{Modulation, Offset};
//! use tutti_dsp_time_varying_delay::{
//!     ModulatedDelay, ModulatedDelayLayout, ModulatedDelaySignals, Sweep,
//! };
//! use tutti_units::{Phase, SampleRate, Samples, Seconds};
//!
//! // A stereo flanger, the channels half a cycle apart.
//! let layout = ModulatedDelayLayout::new(
//!     ChannelCount::STEREO,
//!     SampleRate::HZ_48000,
//!     DelayTime::new(Seconds::new(0.02)).unwrap(),
//!     Samples::new(240),
//! )
//! .with_spread(Phase::new(0.5).unwrap());
//! let mut flanger = ModulatedDelay::<f32>::new(&layout, &Sweep::FLANGER);
//!
//! let input = [0.25f32; 2 * 64];
//! let mut output = [0.0f32; 2 * 64];
//! let mut block = Block::new(
//!     Planes::new(&input, ChannelCount::STEREO).unwrap(),
//!     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
//! )
//! .unwrap();
//! // Nothing drives the controls.
//! let zeros = [0.0f32; 64];
//! let still = Modulation { law: Offset::Linear, frames: &zeros };
//! let signals = ModulatedDelaySignals { centre: still, depth: still, rate: still, feedback: still };
//! flanger.process(signals, &mut block).unwrap();
//! // The wet signal starts silent: it is the input delayed by about a millisecond.
//! assert_eq!(output[0], 0.0);
//! ```
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod layout;
mod modulated_delay;
mod phaser;
#[cfg(all(test, feature = "serde"))]
mod serde_tests;
mod sweep;
mod vibrato;

pub use layout::{ModulatedDelayLayout, PhaserLayout, PhaserLayoutError};
pub use modulated_delay::{ModulatedDelay, ModulatedDelaySignals};
pub use phaser::{Phaser, PhaserControls, SweepRange, SweepRangeError};
pub use sweep::{Sweep, VibratoError};
pub use vibrato::{Vibrato, VibratoSignals};

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
