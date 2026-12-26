//! Make tones and wobbles: sine, saw, square and triangle oscillators, and slow ones to move a
//! setting.
//!
//! An *oscillator* repeats one shape, over and over. How often it repeats is its *frequency* in
//! hertz, which you hear as pitch. It gives you *samples*, the numbers a sound card plays, and the
//! *sample rate* says how many make one second.
//!
//! # Quick start
//!
//! One second of A4, the 440 Hz note, at 48 000 samples a second:
//!
//! ```
//! use tutti_dsp_oscillator::tutti_units::{Hz, SampleRate};
//! use tutti_dsp_oscillator::{Oscillator, OscillatorStep, OscillatorWave};
//!
//! let mut tone = Oscillator::new(OscillatorWave::Sine);
//! let step = OscillatorStep::<f32>::new(Hz::new(440.0), SampleRate::HZ_48000);
//! let second: Vec<f32> = (0..48_000).map(|_| tone.tick(step)).collect();
//!
//! // Each cycle goes down through zero once.
//! let cycles = second.windows(2).filter(|w| w[0] > 0.0 && w[1] <= 0.0).count();
//! assert_eq!(cycles, 440);
//! ```
//!
//! An [`Lfo`] is a *low-frequency oscillator*: one too slow to hear, used to wobble a setting. Here
//! it sways the pitch 5 Hz up and down, five times a second (*vibrato*):
//!
//! ```
//! use tutti_dsp_oscillator::{Lfo, LfoWave, Oscillator, OscillatorStep, OscillatorWave};
//! use tutti_units::{Hz, SampleRate, Samples};
//!
//! let rate = SampleRate::HZ_48000;
//! let mut tone = Oscillator::new(OscillatorWave::Sine);
//! let mut wobble = Lfo::new(LfoWave::Sine, Hz::new(5.0), rate);
//! let second: Vec<f32> = (0..48_000)
//!     .map(|_| {
//!         let frequency = Hz::new(440.0 + 5.0 * wobble.value().get());
//!         wobble.advance(Samples::new(1));
//!         tone.tick(OscillatorStep::new(frequency, rate))
//!     })
//!     .collect();
//! // It goes up as much as down, so there are still 440 cycles.
//! let cycles = second.windows(2).filter(|w| w[0] > 0.0 && w[1] <= 0.0).count();
//! assert_eq!(cycles, 440);
//! ```
//!
//! To give a note a soft start and end, multiply it by an envelope, such as `Envelope` of
//! `tutti-dsp-synthesis`.
//!
//! # Which should you use?
//!
//! - [`Oscillator`]: a sine, saw, square or triangle. Start here.
//! - [`PulseOscillator`]: a square whose high part you can widen or narrow.
//! - [`SyncedOscillator`]: *hard sync*, one oscillator restarting another, a sharp vintage sound.
//! - [`Blit`]: a train of clicks, all harmonics equally loud.
//! - [`MinBlepOscillator`] and [`MinBlepSynced`]: saw and square with another antialiasing method,
//!   from a table.
//! - [`UnisonOscillator`]: up to eight slightly detuned copies at once, for a wide, thick sound.
//!   [`Unison`] works out their settings.
//! - [`Lfo`]: vibrato, tremolo and other slow movement.
//!
//! Inside an audio graph, the source nodes of `tutti-nodes-oscillator` wrap several of these.
//!
//! # Aliasing
//!
//! A digital signal can only hold frequencies below half the sample rate, the *Nyquist frequency*.
//! A sharp edge, as in a saw or square, contains harmonics far above it. They come back as wrong
//! pitches, called *aliasing*.
//!
//! A *band-limited* oscillator rounds each edge so that most of that never appears. [`Oscillator`]
//! does it with a small correction on the samples next to each edge. So a corrected saw or square
//! can go a little past -1 or 1 there.
//!
//! # Phase
//!
//! The *phase* is where in its cycle an oscillator is, counted in cycles from 0 to 1. Changing the
//! frequency changes how fast the phase moves, never where it is, so a pitch change does not click.
//!
//! Phase is stored as a whole number of `2^-64` cycles, so it does not drift however long it runs.
//! No oscillator has a `reset`: `restart` goes back to phase 0.
//!
//! # Real-time use
//!
//! Making a [`MinBlepTable`] or a [`MinBlep`] allocates. Nothing else here allocates, locks or
//! waits, so it is all safe in an audio callback. A frequency that is NaN or infinite stops the
//! phase.
//!
//! # Crate features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` for the wave choices, [`Unison`] and
//!   [`MinBlepTable`]. It does not turn on `std`.
//!
//! The other crates whose types appear here are re-exported, such as [`tutti_units`], so your
//! `Cargo.toml` does not have to list them.
//!
//! The crate is `no_std` (with `alloc`), has no `unsafe` code and builds for
//! `wasm32-unknown-unknown`.
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod blit;
mod lfo;
mod minblep;
mod minblep_oscillator;
mod oscillator;
mod pulse;
mod sync;
mod unison;
mod unison_oscillator;

pub use blit::Blit;
pub use lfo::{Lfo, LfoWave, PulseWidth, SubWave};
pub use minblep::{MinBlep, MinBlepError, MinBlepTable};
pub use minblep_oscillator::{MinBlepOscillator, MinBlepSynced, MinBlepWave};
pub use oscillator::{Oscillator, OscillatorStep, OscillatorWave};
pub use pulse::PulseOscillator;
pub use sync::SyncedOscillator;
pub use unison::{Unison, UnisonCopies, UnisonCopy};
pub use unison_oscillator::{UnisonOscillator, UnisonTarget, UnisonWave};

/// The units this crate's methods take and return, re-exported.
pub use tutti_units;

#[cfg(all(test, feature = "serde"))]
mod serde_tests;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
