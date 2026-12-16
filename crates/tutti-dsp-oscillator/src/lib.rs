//! A band-limited oscillator that generates a sine, saw, square or triangle wave.
//!
//! The saw, square and triangle are computed with PolyBLEP or PolyBLAMP correction (V. Välimäki and
//! A. Huovilainen, "Antialiasing Oscillators in Subtractive Synthesis", IEEE Signal Processing
//! Magazine, 2007), which removes most of the aliasing that a plain waveform has. PolyBLEP is the
//! polynomial band-limited step and PolyBLAMP the polynomial band-limited ramp, for a change of
//! slope.
//!
//! An [`Oscillator`] produces one sample at a time with [`Oscillator::tick`]. Each call takes an
//! [`OscillatorStep`], how far the phase moves for one frequency and sample rate, so the frequency
//! can change on every sample. The phase is a 64-bit integer count of `2^-64` cycles, so it does
//! not accumulate floating-point drift however long the oscillator runs.
//!
//! An [`Lfo`] is the control-rate sibling: a sine, triangle, square or saw ([`LfoWave`]) at a rate in hertz,
//! after a delay and with a fade-in, moved on a chunk of frames at a time with
//! [`advance`](Lfo::advance) and read with [`value`](Lfo::value). It is a control signal, so its waves
//! are the ideal curves; the jumps of a square or a saw are band-limited by PolyBLEP when read with
//! [`value`](Lfo::value).
//!
//! The crate is `no_std` and depends only on `tutti-units`.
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

mod lfo;
mod oscillator;

pub use lfo::{Lfo, LfoWave};
pub use oscillator::{Oscillator, OscillatorStep, OscillatorWave};

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
