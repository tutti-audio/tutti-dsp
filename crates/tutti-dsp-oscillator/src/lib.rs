//! A band-limited oscillator that generates a sine, saw, square or triangle wave, and a
//! low-frequency oscillator for modulating parameters.
//!
//! The saw, square and triangle are corrected near each jump with PolyBLEP, the polynomial
//! band-limited step, after V. Välimäki and A. Huovilainen, "Antialiasing Oscillators in
//! Subtractive Synthesis", IEEE Signal Processing Magazine, 2007; the triangle's corners, where
//! the slope jumps, take the same polynomial approach one integral up, PolyBLAMP (the polynomial
//! band-limited ramp, after F. Esqueda, V. Välimäki and S. Bilbao, "Rounding Corners with BLAMP",
//! DAFx-16, 2016). The correction removes most of the aliasing that a plain waveform has.
//!
//! An [`Oscillator`] produces one sample at a time with [`Oscillator::tick`], in `-1..=1` (a
//! corrected wave leaves it by a little near a jump). Each call takes an [`OscillatorStep`], how
//! far the phase moves for one frequency and sample rate, so the frequency can change on every
//! sample. The phase is a 64-bit integer count of `2^-64` cycles, so it does not accumulate
//! floating-point drift however long the oscillator runs. Where a type parameter `F` appears it is
//! `f32` or `f64`, the type of the samples.
//!
//! [`OscillatorStep::signed`] takes a frequency below 0 Hz, which runs the phase backwards, as
//! linear FM through 0 Hz asks, and [`Oscillator::tick_modulated`] reads the wave at an offset
//! from its phase, which is phase modulation. [`Oscillator`] and [`PulseOscillator`] run either
//! way; the others run forwards, and a step backwards stops them.
//!
//! A phase is a position on the timeline and not signal state, so no oscillator here has a
//! `reset`: `restart` goes back to the start, with whatever the wave keeps of its own past.
//!
//! A [`PulseOscillator`] is a pulse wave whose width, the duty cycle, is an argument of each
//! sample and whose two edges are corrected the same way. A [`SyncedOscillator`] is hard sync: a
//! master phase resets the phase of the wave, and the reset, a jump and a change of slope, is
//! corrected with PolyBLEP and PolyBLAMP.
//!
//! A [`Blit`] is a band-limited impulse train, the sum of every harmonic below Nyquist at equal
//! amplitude, after T. Stilson and J. Smith, "Alias-Free Digital Synthesis of Classic Analog
//! Waveforms", ICMC 1996.
//!
//! A [`MinBlepOscillator`] is a saw or square ([`MinBlepWave`]) whose jumps are corrected with a
//! minBLEP, the minimum-phase band-limited step of E. Brandt, "Hard Sync Without Aliasing", ICMC
//! 2001: a [`MinBlepTable`] holds the step, a [`MinBlep`] adds it at each jump, and a
//! [`MinBlepSynced`] corrects the reset of hard sync the same way. The correction is causal, so
//! the wave keeps the naive wave's phase. A table is any step given to [`MinBlepTable::new`];
//! `min_blep_step` of `tutti-dsp-fir` (its `fft` feature, which needs `std`) designs the standard
//! one from a windowed sinc.
//!
//! An [`Lfo`] is a low-frequency oscillator for modulating parameters: a sine, triangle, square,
//! pulse, saw or random wave ([`LfoWave`]; sample and hold, once or twice a cycle, and smooth random,
//! take their values from a seed with no state) at a rate in hertz, with an optional delay, fade-in
//! and count of cycles. On the same clock it reads a step sequence ([`Lfo::stepped`]) and a sum of
//! waves at ratios of the rate ([`Lfo::mix`], [`SubWave`]). Advance it by a
//! block of frames with [`advance`](Lfo::advance) and read it with [`value`](Lfo::value), in
//! `-1..=1`. The jumps of a square or a saw are smoothed with PolyBLEP when read with
//! [`value`](Lfo::value); [`LfoWave::value_at`] gives the ideal curve.
//!
//! [`Unison`] is the law of unison: from a detune, a spread and a blend it gives each copy of a note
//! a frequency ratio, a pan position and a gain, evenly spaced or as the supersaw.
//! A [`UnisonOscillator`] is the oscillator of those copies: up to eight phases read side by side
//! as one [`UnisonWave`] into a stereo pair, in `f32` from 32-bit phases.
//!
//! Nothing here allocates, locks or waits, and no loop depends on the input, so every method is
//! safe to call on the audio thread. A frequency or rate that is NaN or infinite stops the phase.
//! The crate is `no_std` (with `alloc` for a minBLEP table and ring) and depends only on
//! `tutti-units`.
//!
//! # Features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` of the wave choices, of the unison law and of the minBLEP table. It enables no `std`.
//!
//! # Examples
//!
//! A sine at 12 kHz and 48 kHz advances a quarter cycle per sample, so it is 0 and then 1:
//!
//! ```
//! use tutti_dsp_oscillator::{Oscillator, OscillatorStep, OscillatorWave};
//! use tutti_units::{Hz, SampleRate};
//!
//! let mut osc = Oscillator::new(OscillatorWave::Sine);
//! let step = OscillatorStep::<f32>::new(Hz::new(12_000.0), SampleRate::HZ_48000);
//! assert_eq!(osc.tick(step), 0.0);
//! assert!((osc.tick(step) - 1.0).abs() < 1e-6);
//! ```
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

#[cfg(all(test, feature = "serde"))]
mod serde_tests;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
