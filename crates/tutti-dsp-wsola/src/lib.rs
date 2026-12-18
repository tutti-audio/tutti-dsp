//! Time-domain time-stretch: waveform-similarity overlap-add (WSOLA), after Werner Verhelst and Marc
//! Roelands, "An overlap-add technique based on waveform similarity (WSOLA) for high quality
//! time-scale modification of speech", *Proc. IEEE ICASSP* 1993, as presented in S. Roelands and
//! W. Verhelst, "Waveform similarity based overlap-add (WSOLA) for time-scale modification of
//! speech: structures and evaluation", *Proc. Eurospeech* 1993, Sec. 4 and Fig. 3: a Hann-windowed
//! segment is added at a fixed place in the output and cut from the input within a tolerance of
//! the place the stretch gives, at the offset that best matches the continuation of the last segment.
//!
//! [`Wsola`] stretches a stream by a [`StretchFactor`](tutti_units::StretchFactor) and keeps its pitch. Grains of a [`GrainLength`]
//! are cut from the input, weighted by a Hann window and added to the output half a grain apart. The
//! input advances `1 / stretch` frames for each output frame, but each grain is not cut at exactly the
//! place that gives: the stretcher searches a tolerance of [`WsolaLayout::tolerance`] frames either
//! side for the cut whose waveform best continues the last grain's natural continuation (the largest
//! normalized cross-correlation), so the joins are in phase and the pitch does not waver. A
//! time-domain stretcher keeps a click a click where a phase vocoder smears it, and costs
//! `(2 tolerance + 1) * grain` multiplications a grain whatever the signal, fixed when it is built.
//!
//! # Transients
//!
//! At a stretch other than one, a transient is repeated once for each grain that covers it: a click
//! in the overlap of several grains sounds several times, each copy sharp and in the window's weight,
//! at most `ceil(2 * stretch) + 1` copies (the bound the crate's transient test pins), and a stretch
//! under one can instead attenuate a click that falls in the gap between two grains' windows. This is
//! how a time-domain stretcher with grains this long behaves, not a defect of this implementation:
//! Driedger, Mueller and Ewert, "Improving time-scale modification of music signals using
//! harmonic-percussive separation", *IEEE Signal Processing Letters* 21(1), 2014, Sec. III, name
//! stuttering artifacts at transients as the mark of time-domain algorithms like WSOLA that rely on
//! larger frames, and handle transients by a harmonic/percussive separation, stretching the two
//! parts differently (their abstract); this crate does not separate.
//!
//! The stretcher is built on the control side, where it allocates; [`process`](Wsola::process) and
//! everything after allocates nothing. It has no `unsafe`, needs no FFT, and is `no_std` with `alloc`.
//! It depends on `tutti-units`, `tutti-buffers`, `tutti-dsp-window` (the Hann grain) and `thiserror`.
//!
//! # Features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` of the stretcher's layout and the range-checked `GrainLength`. It enables no `std`.
//!
//! # Examples
//!
//! At [`StretchFactor::UNITY`](tutti_units::StretchFactor::UNITY) the output is the input, [`latency`](Wsola::latency) frames late:
//!
//! ```
//! use tutti_buffers::{ChannelCount, Planes, PlanesMut};
//! use tutti_dsp_wsola::{GrainLength, Wsola, WsolaLayout};
//! use tutti_units::Samples;
//!
//! let layout = WsolaLayout::new(GrainLength::new(256).unwrap(), Samples::new(32)).unwrap();
//! let mut stretcher = Wsola::<f64>::new(ChannelCount::MONO, &layout);
//! let latency = stretcher.latency().samples().get();
//!
//! let input: Vec<f64> = (0..2_048).map(|n| (n as f64 * 0.05).sin()).collect();
//! let mut output = vec![0.0; 2_048];
//! let counts = stretcher
//!     .process(Planes::mono(&input), PlanesMut::mono(&mut output))
//!     .unwrap();
//! assert_eq!(counts.produced.get(), 2_048);
//! assert!((output[latency + 500] - input[500]).abs() < 1e-12);
//! ```
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod wsola;

pub use wsola::{GrainLength, StreamCounts, Wsola, WsolaError, WsolaLayout};

#[cfg(all(test, feature = "serde"))]
mod serde_tests;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
