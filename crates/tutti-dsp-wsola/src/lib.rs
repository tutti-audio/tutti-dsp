//! Makes audio play faster or slower without changing its pitch.
//!
//! Playing a recording at half speed also lowers it by an octave. This crate changes only the
//! length: a song gets slower for practice, or a loop fits another tempo, and every note stays
//! where it was. This is called *time-stretching*.
//!
//! # Quick start
//!
//! A 480 Hz tone, made twice as long. It is still 480 Hz, which at 48,000 samples a second is one
//! wave every 100 frames:
//!
//! ```
//! use tutti_dsp_wsola::tutti_buffers::{ChannelCount, Planes, PlanesMut};
//! use tutti_dsp_wsola::tutti_units::{Samples, StretchFactor};
//! use tutti_dsp_wsola::{GrainLength, Wsola, WsolaLayout};
//!
//! // The stretcher works on pieces of 512 frames, and may shift each by 64 to make them fit.
//! let layout = WsolaLayout::new(GrainLength::new(512).unwrap(), Samples::new(64)).unwrap();
//! let mut stretcher = Wsola::<f64>::new(ChannelCount::MONO, &layout);
//! stretcher.retarget(StretchFactor::new(2.0).unwrap()); // twice as long
//!
//! let tone: Vec<f64> = (0..4_800).map(|n| (std::f64::consts::TAU * n as f64 / 100.0).sin()).collect();
//! let mut output = vec![0.0; 12_000];
//! let counts = stretcher.process(Planes::mono(&tone), PlanesMut::mono(&mut output)).unwrap();
//! assert_eq!(counts.consumed.get(), 4_800);
//! assert!((9_000..10_500).contains(&counts.produced.get()));
//!
//! // Count the waves in 4,800 frames of the output: still one every 100.
//! let waves = output[2_000..6_800].windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0).count();
//! assert!((47..=49).contains(&waves));
//! ```
//!
//! At a stretch of 1 the output is the input, [`latency`](Wsola::latency) frames late. A *frame* is
//! one sample for each channel.
//!
//! # The types
//!
//! - [`Wsola`] stretches a stream. Its [`StretchFactor`](tutti_units::StretchFactor) may change
//!   while it runs.
//! - [`GrainLength`] is the length of the pieces the sound is cut into.
//! - [`WsolaLayout`] adds how far each piece may be shifted. It sets the quality and the cost, and
//!   its page has measured times.
//!
//! # What it sounds like
//!
//! Sharp sounds, such as drum hits, can be heard more than once when the sound is made longer. See
//! [`Wsola`](Wsola#sharp-sounds). For a stretch in the frequency domain, which smears them instead,
//! see the phase vocoder of `tutti-dsp-stft`.
//!
//! # Algorithm
//!
//! The method is waveform-similarity overlap-add (WSOLA): W. Verhelst and M. Roelands, "An
//! overlap-add technique based on waveform similarity (WSOLA) for high quality time-scale
//! modification of speech", *Proc. IEEE ICASSP* 1993, as presented in S. Roelands and W. Verhelst,
//! "Waveform similarity based overlap-add (WSOLA) for time-scale modification of speech: structures
//! and evaluation", *Proc. Eurospeech* 1993, Sec. 4 and Fig. 3.
//!
//! # Crate features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` for [`WsolaLayout`] and
//!   [`GrainLength`]. It does not turn on `std`.
//!
//! The other crates whose types appear here are re-exported, such as [`tutti_units`], so your
//! `Cargo.toml` does not have to list them.
//!
//! The crate is `no_std`, needs `alloc` and no FFT, and builds for `wasm32-unknown-unknown`.
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod wsola;

pub use wsola::{GrainLength, Wsola, WsolaError, WsolaLayout};

/// The channel counts and sample views this crate takes, re-exported.
pub use tutti_buffers;

/// The units this crate's methods take and return, re-exported.
pub use tutti_units;

#[cfg(all(test, feature = "serde"))]
mod serde_tests;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
