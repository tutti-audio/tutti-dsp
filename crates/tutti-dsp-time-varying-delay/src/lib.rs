//! Chorus, flanger, vibrato and phaser: effects made by a delay or a filter that keeps moving.
//!
//! Play a sound again after a short delay, and let that delay slowly grow and shrink. The copy
//! drifts in pitch and timing, which gives a chorus, a flanger or a vibrato.
//!
//! The swing is driven by an *LFO* (low-frequency oscillator), a slow wave. Its *depth* is how far
//! the delay moves either way, and its *rate* how many times a second it goes round.
//!
//! An effect here gives only the *wet* signal, the moved copy. The *dry* signal is the original,
//! and you mix the two yourself. Each effect works on any number of channels.
//!
//! # Quick start
//!
//! A chorus on a 440 Hz tone, mixed half and half with the original:
//!
//! ```
//! use tutti_dsp_time_varying_delay::tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
//! use tutti_dsp_time_varying_delay::tutti_dsp_delay_line::DelayTime;
//! use tutti_dsp_time_varying_delay::tutti_dsp_interpolation::{Modulation, Offset};
//! use tutti_dsp_time_varying_delay::tutti_units::{SampleRate, Samples, Seconds};
//! use tutti_dsp_time_varying_delay::{
//!     ModulatedDelay, ModulatedDelayLayout, ModulatedDelaySignals, Sweep,
//! };
//!
//! // Mono at 48 kHz, delays of up to 50 ms. A new feedback takes 240 frames to arrive.
//! let layout = ModulatedDelayLayout::new(
//!     ChannelCount::MONO,
//!     SampleRate::HZ_48000,
//!     DelayTime::new(Seconds::new(0.05)).unwrap(),
//!     Samples::new(240),
//! );
//! // A 10 ms delay, moving 5 ms either way once a second.
//! let mut chorus = ModulatedDelay::<f32>::new(&layout, &Sweep::CHORUS);
//!
//! let dry: Vec<f32> = (0..960)
//!     .map(|n| (std::f32::consts::TAU * 440.0 * n as f32 / 48_000.0).sin())
//!     .collect();
//! let mut wet = [0.0f32; 960];
//! let mut block = Block::new(
//!     Planes::mono(&dry),
//!     PlanesMut::new(&mut wet, ChannelCount::MONO).unwrap(),
//! )
//! .unwrap();
//! // `process` also takes per-frame changes to the settings. Zeros change nothing.
//! let zeros = [0.0f32; 960];
//! let none = Modulation { law: Offset::Linear, frames: &zeros };
//! let signals = ModulatedDelaySignals { centre: none, depth: none, rate: none, feedback: none };
//! chorus.process(signals, &mut block).unwrap();
//!
//! // The copy arrives 10 ms (480 frames) late, or later.
//! assert!(wet[..480].iter().all(|&y| y == 0.0));
//! assert!(wet[480..].iter().any(|&y| y != 0.0));
//!
//! let mix: Vec<f32> = dry.iter().zip(&wet).map(|(d, w)| 0.5 * (d + w)).collect();
//! assert_eq!(mix[100], 0.5 * dry[100]);
//! ```
//!
//! # Which effect should you use?
//!
//! | You want | Use | Settings |
//! |---|---|---|
//! | A thicker, wider voice, as of two players | [`ModulatedDelay`] | [`Sweep::CHORUS`] |
//! | A jet-like whoosh | [`ModulatedDelay`] | [`Sweep::FLANGER`] |
//! | A wavering pitch | [`Vibrato`], or [`ModulatedDelay`] | [`Sweep::vibrato`] |
//! | A softer, swirling sweep | [`Phaser`] | [`PhaserControls`] |
//!
//! Chorus, flanger and vibrato are one machine with different numbers, so they are [`Sweep`]
//! values and not separate types. [`Vibrato`] is the one to pick when the pitch swing, in cents,
//! changes while it plays. A *cent* is a hundredth of a semitone.
//!
//! A [`Phaser`] does not delay. It passes the sound through a chain of all-pass filters, which
//! change the timing of some frequencies; mixed with the original this cuts a few moving notches.
//!
//! In an audio graph, `tutti-nodes-delay` offers these effects as nodes.
//!
//! # What the effects share
//!
//! - **Feedback** is how much of the output goes back into the input. More of it gives a sharper,
//!   more resonant sound. It is capped at 0.99, and the loop cannot grow without limit.
//! - **Set once, then change.** A *layout* ([`ModulatedDelayLayout`], [`PhaserLayout`]) holds what
//!   is chosen once. A [`Sweep`] or [`PhaserControls`] holds what changes while playing.
//! - **Changing settings.** `retarget` sets new values, reached by a glide so that nothing clicks.
//!   `jump_to_target` skips it.
//! - **Blocks.** The output does not depend on how you split the stream into blocks.
//! - **Tails.** The *tail* is how long an effect keeps sounding after its input stops. It may be
//!   longer than the truth, never shorter; see [`Tail`](tutti_units::Tail).
//! - **Skipping silence.** `is_at_rest` says that silence in now gives silence out; `advance`
//!   then moves the sweep on without processing.
//! - **Song position.** `locate` and `follow` line the sweep up with a position in a song.
//! - **Bad input.** A NaN or an infinity resets its channel after the block that has it.
//! - **Real time.** Only constructors and cloning allocate. Turn on *flush-to-zero* while
//!   rendering, so that fading echoes do not become slow "subnormal" numbers.
//!
//! Settings are limited only as far as safety needs: a delay to the length of the line, feedback
//! to `0..=0.99`, and a phaser's highest frequency to 90% of Nyquist (half the sample rate). A
//! rate of 0 stops the LFO and a negative one runs it backwards.
//!
//! # Background
//!
//! The crate follows Julius O. Smith, *Physical Audio Signal Processing*, at
//! <https://ccrma.stanford.edu/~jos/pasp/>. A moving delay is a change of pitch (the Doppler
//! effect).
//!
//! # Crate features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` for the sweep and phaser settings, the
//!   sweep range and the two layouts.
//!
//! The other crates whose types appear here are re-exported, such as [`tutti_units`], so your
//! `Cargo.toml` does not have to list them.
//!
//! The crate is `no_std`, needs `alloc`, has no `unsafe` code and builds for
//! `wasm32-unknown-unknown`.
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

/// [`StatefulProcessor`](tutti_dsp_processor::StatefulProcessor), how a runner skips the silence of
/// a processor, re-exported.
pub use tutti_dsp_processor;

/// The channel counts and sample views this crate takes, re-exported.
pub use tutti_buffers;

/// The delay times and interpolation modes this crate takes, re-exported.
pub use tutti_dsp_delay_line;

/// [`Modulation`](tutti_dsp_interpolation::Modulation), how a signal moves a setting of this crate,
/// re-exported.
pub use tutti_dsp_interpolation;

/// The units this crate's methods take and return, re-exported.
pub use tutti_units;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
